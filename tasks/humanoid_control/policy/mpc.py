"""Training-free sampling MPC (CEM over spline knots of target offsets) with
mujoco-warp as the exact internal model of the evaluated env.

No learned components. One code + one params file. Never branches on clip / class.

Conventions
- "u" = actuator setpoint in the plant (= returned target - encoder_bias), in ACTION joint order.
- At act(): s = cmd.time_steps (frame scored after this step); robot state ~ reference frame s-1.
  After planned control step j (0-based) the state is compared with reference frame s+j.
"""
from __future__ import annotations

import gc
import math

import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp


def _qmul(a, b):
  aw, ax, ay, az = a.unbind(-1)
  bw, bx, by, bz = b.unbind(-1)
  return torch.stack((aw * bw - ax * bx - ay * by - az * bz,
                      aw * bx + ax * bw + ay * bz - az * by,
                      aw * by - ax * bz + ay * bw + az * bx,
                      aw * bz + ax * by - ay * bx + az * bw), -1)


def _qconj(q):
  return torch.cat([q[..., :1], -q[..., 1:]], -1)


def _qrot(q, v):
  """Rotate v by unit quaternion q (wxyz)."""
  w, u = q[..., :1], q[..., 1:]
  t = 2 * torch.cross(u, v, dim=-1)
  return v + w * t + torch.cross(u, t, dim=-1)


class SamplingMPC:
  def __init__(self, params: dict, device: str):
    self.p = dict(params)
    self.device = device
    self.planner_ready = False

  # ------------------------------------------------------------------ setup
  def setup(self, env):
    p = self.p
    u = env.unwrapped
    dev = self.device
    self.E = E = env.num_envs
    self.K = K = int(p["samples"])
    self.N = N = E * K
    rob = u.scene["robot"]
    cmd = u.command_manager.get_term("motion")
    self.cmd = cmd
    mjm = u.sim.mj_model

    # --- index maps
    jq = rob.indexing.joint_q_adr.long().tolist()
    jv = rob.indexing.joint_v_adr.long().tolist()
    self.nj = nj = len(jq)
    assert jq == list(range(jq[0], jq[0] + nj)) and jv == list(range(jv[0], jv[0] + nj))
    self.q0, self.v0 = jq[0], jv[0]
    fq = rob.indexing.free_joint_q_adr.long().tolist()
    fv = rob.indexing.free_joint_v_adr.long().tolist()
    self.fq0, self.fv0 = fq[0], fv[0]
    act2j = []
    for a in range(mjm.nu):
      jid = int(mjm.actuator_trnid[a, 0])
      act2j.append(jq.index(int(mjm.jnt_qposadr[jid])))
    self.act2j = torch.tensor(act2j, device=dev, dtype=torch.long)
    kp = torch.zeros(nj, device=dev)
    kp[self.act2j] = torch.tensor(mjm.actuator_gainprm[:, 0], device=dev, dtype=torch.float32)
    self.kp = kp
    term = u.action_manager.get_term("joint_pos")
    sc = term.scale
    self.act_scale = (torch.full((nj,), float(sc), device=dev) if isinstance(sc, float)
                      else sc[0].clone().float())
    # tracked bodies -> MjModel body ids
    self.bid = rob.indexing.body_ids[cmd.body_indexes].long()
    self.nb = len(cmd.cfg.body_names)
    self.torso_i = next((i for i, n in enumerate(cmd.cfg.body_names) if "torso" in n), 0)
    ee_pat = p.get("ee_bodies", ["ankle_roll", "wrist_yaw"])
    self.ee_idx = torch.tensor([i for i, n in enumerate(cmd.cfg.body_names) if any(t in n for t in ee_pat)],
                               device=dev, dtype=torch.long)
    self.anc = cmd.motion_anchor_body_index
    assert self.anc == 0

    # --- reference tables (all frames)
    mot = cmd.motion
    T = mot.time_step_total
    with torch.no_grad():
      bp, bq, bl, ba = [], [], [], []
      for i in range(0, T, 8192):
        fr = torch.arange(i, min(T, i + 8192), device=dev)
        a, b, c, d = mot.body_state(fr)
        bp.append(a); bq.append(b); bl.append(c); ba.append(d)
    self.ref_bpos = torch.cat(bp)    # (T, nb, 3) without env origins
    self.ref_bquat = torch.cat(bq)
    self.ref_blin = torch.cat(bl)
    self.ref_bang = torch.cat(ba)
    self.ref_jpos = mot.joint_pos
    self.ref_jvel = mot.joint_vel
    self.motion_ends = mot.motion_ends
    # optional free box in the scene (BOX tasks): track its reference too (scene capability, not clip name)
    self.has_box = False
    try:
      box = u.scene["box"]
      if hasattr(cmd, "box_pos_ref"):
        self.has_box = True
        self.bid_box = int(box.indexing.body_ids[0])
        self.box_pos_ref = cmd.box_pos_ref
        self.box_quat_ref = cmd.box_quat_ref
        self.box_angv_ref = getattr(cmd, "box_ang_vel_ref", None)
        self.box_linv_ref = getattr(cmd, "box_lin_vel_ref", None)
        self.box_v_adr = int(box.indexing.free_joint_v_adr[0])
        # hold gate per frame: reference box lifted above its clip-start height
        z = cmd.box_pos_ref[:, 2]
        ends = cmd.motion.motion_ends
        starts = torch.cat([ends.new_zeros(1), ends[:-1]])
        cid = torch.searchsorted(ends, torch.arange(z.shape[0], device=z.device), right=True)
        z0 = z[starts[cid]]
        self.box_hold = ((z - z0 - float(p.get("box_hold_z0", 0.01))) / float(p.get("box_hold_dz", 0.03))).clamp(0, 1)
    except (KeyError, AttributeError):
      pass
    self.ref_uff = None
    self.ref_uff1 = None
    if float(p.get("w_ff", 0.0)) != 0.0:
      self.ref_uff = self._compute_tau_ff(u, cmd) / self.kp           # (T, nj) setpoint offsets

    # --- horizon / knots
    self.H = H = int(p["horizon"])
    kd = int(p["knot_dt"])
    self.nk = nk = int(math.ceil((H - 1) / kd)) + 1
    interp = p.get("interp", "linear")

    def basis(t):
      """Row of spline weights (nk,) at knot-time t (clamped to [0, nk-1])."""
      row = torch.zeros(nk, device=dev)
      t = min(max(t, 0.0), nk - 1.0)
      k0 = min(int(math.floor(t)), nk - 1)
      u = t - k0
      if interp == "cubic" and nk >= 2:   # Catmull-Rom (interpolating, C1), end points duplicated
        cw = (0.5 * (-u ** 3 + 2 * u ** 2 - u), 0.5 * (3 * u ** 3 - 5 * u ** 2 + 2),
              0.5 * (-3 * u ** 3 + 4 * u ** 2 + u), 0.5 * (u ** 3 - u ** 2))
        for off, wv in zip((-1, 0, 1, 2), cw):
          row[min(max(k0 + off, 0), nk - 1)] += wv
      else:
        row[k0] += 1 - u
        if u > 0:
          row[min(k0 + 1, nk - 1)] += u
      return row

    self.Wi = torch.stack([basis(j / kd) for j in range(H)])
    self.shift = {}
    for r in range(1, int(p.get("replan_every", 1)) + 1):
      # new knot k = old spline evaluated at k + r/kd (beyond the end: hold the last value)
      self.shift[r] = torch.stack([basis(k + r / kd) for k in range(nk)])
    ramp = torch.linspace(1.0, float(p["sigma_ramp"]), nk, device=dev)
    ramp[0] = ramp[0] * float(p.get("sigma_first", 1.0))
    jmult = torch.ones(self.nj, device=dev)
    import re as _re
    for pat, mlt in p.get("sigma_joint_mult", []) or []:
      for i, n in enumerate(rob.joint_names):
        if _re.search(pat, n):
          jmult[i] = float(mlt)
    self.act_scale_s = self.act_scale * jmult                                      # sampling scale
    jvw = torch.ones(self.nj, device=dev)
    for pat, mlt in p.get("jvel_joint_mult", []) or []:
      for i, n in enumerate(rob.joint_names):
        if _re.search(pat, n):
          jvw[i] = float(mlt)
    self.jv_w = jvw                                                                 # per-joint JV cost weight
    self.sig0 = float(p["sigma"]) * ramp[:, None] * self.act_scale_s[None, :]     # (nk, nj)
    self.sigmin = float(p["sigma_min"]) * ramp[:, None] * self.act_scale_s[None, :]

    # --- planner model / data
    nconmax = max(int(p.get("nconmax", 96)), int(getattr(u.cfg.sim, "nconmax", 0) or 0))
    njmax = max(int(p.get("njmax", 300)), int(getattr(u.cfg.sim, "njmax", 0) or 0))
    self.expanded = [f for f in getattr(u.sim, "expanded_fields", [])]
    bs = {f: N for f in self.expanded}
    self.m = mjw.put_model(mjm, batch_sizes=bs if bs else None)
    self._copy_opt(u.sim.wp_model.opt, self.m.opt)
    self.m.opt.warn_overflow = 0  # device printf serialises kernels; dynamics unaffected
    if p.get("plan_iterations"):     # optional approximate planner (fewer solver iterations than the plant)
      self.m.opt.iterations = int(p["plan_iterations"])
    if p.get("plan_ls_iterations"):
      self.m.opt.ls_iterations = int(p["plan_ls_iterations"])
    self.d = mjw.make_data(mjm, nworld=N, nconmax=nconmax, njmax=njmax)
    tt = wp.to_torch
    self.t_qpos = tt(self.d.qpos)
    self.t_qvel = tt(self.d.qvel)
    self.t_ctrl = tt(self.d.ctrl)
    self.t_act = tt(self.d.act) if self.d.act.shape[-1] > 0 else None
    self.t_warm = tt(self.d.qacc_warmstart)
    self.t_time = tt(self.d.time)
    self.t_xpos = tt(self.d.xpos)
    self.t_xquat = tt(self.d.xquat)
    self.t_scom = tt(self.d.subtree_com)
    pd = u.sim.wp_data
    self.p_qpos = tt(pd.qpos)
    self.p_qvel = tt(pd.qvel)
    self.p_ctrl = tt(pd.ctrl)
    self.p_act = tt(pd.act) if pd.act.shape[-1] > 0 else None
    self.p_warm = tt(pd.qacc_warmstart)
    self.p_time = tt(pd.time)
    self.p_xpos = tt(pd.xpos)
    self.p_xquat = tt(pd.xquat)
    self.dt_ctrl = float(p.get("substeps", 4)) * float(mjm.opt.timestep)
    self.tstream = torch.cuda.Stream(device=dev)
    self.stream = wp.stream_from_torch(self.tstream)
    torch.cuda.synchronize(dev)
    with torch.cuda.stream(self.tstream):
      self._capture()
    torch.cuda.synchronize(dev)
    self.planner_ready = True
    print(f"[mpc] E={E} K={K} N={N} H={H} nk={nk} expanded={self.expanded} "
          f"nconmax={nconmax} njmax={njmax}", flush=True)

  # ------------------------------------------------------------------ feed-forward
  def _compute_tau_ff(self, u, cmd):
    """Contact-consistent inverse dynamics on the reference (computed at run time from the
    reference + exact model; nothing is fitted). Returns tau (T, nj) in action order.
    1) CPU MuJoCo mj_inverse with constraints disabled -> M qacc + c - passive (35)
    2) GPU batched NNLS: sole-corner contact forces in a friction pyramid that cancel the 6-D
       root residual (only corners below a height threshold are active)
    3) tau = joint rows of (M qacc + c - J_c^T f), clipped to the effort limits."""
    import copy
    import time as _t

    import mujoco
    p = self.p
    dev = self.device
    t0 = _t.time()
    mjm = copy.deepcopy(u.sim.mj_model)
    mjm.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
    md = mujoco.MjData(mjm)
    mot = cmd.motion
    T = mot.time_step_total
    nq, nv = mjm.nq, mjm.nv
    dt = 1.0 / float(mot.fps)
    rp = mot.root_pos_w.double().cpu().numpy()
    rq = mot.root_quat_w.double().cpu().numpy()
    jp = mot.joint_pos.double().cpu().numpy()
    jv = mot.joint_vel.double().cpu().numpy()
    rlv = mot.root_lin_vel_w.double().cpu().numpy()
    rav = mot.root_ang_vel_w.double().cpu().numpy()
    w, x, y, z = rq.T
    Rm = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                   np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                   np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)
    ang_l = np.einsum("tji,tj->ti", Rm, rav)
    qpos = np.zeros((T, nq))
    qvel = np.zeros((T, nv))
    qpos[:, self.fq0:self.fq0 + 3] = rp
    qpos[:, self.fq0 + 3:self.fq0 + 7] = rq
    qpos[:, self.q0:self.q0 + self.nj] = jp
    qvel[:, self.fv0:self.fv0 + 3] = rlv
    qvel[:, self.fv0 + 3:self.fv0 + 6] = ang_l
    qvel[:, self.v0:self.v0 + self.nj] = jv
    qacc = np.zeros_like(qvel)
    ends = mot.motion_ends.cpu().numpy().tolist()
    a = 0
    sm = int(p.get("ff_smooth", 1))
    for b in ends:
      if b - a >= 3:
        acc = np.gradient(qvel[a:b], dt, axis=0)
        if sm > 1:
          ker = np.ones(sm) / sm
          pad = np.pad(acc, ((sm // 2, sm - 1 - sm // 2), (0, 0)), mode="edge")
          acc = np.stack([np.convolve(pad[:, i], ker, mode="valid") for i in range(nv)], -1)
        qacc[a:b] = acc
      a = b
    bnames = [mjm.body(i).name for i in range(mjm.nbody)]
    feet = [next(i for i, n in enumerate(bnames) if n.split("/")[-1] == f"{s}_ankle_roll_link")
            for s in ("left", "right")]
    qfrc = np.zeros((T, nv), dtype=np.float32)
    com = np.zeros((T, 3), dtype=np.float32)
    pelvis = next(i for i, n in enumerate(bnames) if n.split("/")[-1] == "pelvis")
    Jf = np.zeros((T, 2, 6, nv), dtype=np.float32)
    xf = np.zeros((T, 2, 3), dtype=np.float32)
    Rf = np.zeros((T, 2, 3, 3), dtype=np.float32)
    jacp = np.zeros((3, nv))
    jacr = np.zeros((3, nv))
    if self.has_box:
      hands = [next(i for i, n in enumerate(bnames) if n.split("/")[-1] == f"{s_}_wrist_yaw_link")
               for s_ in ("left", "right")]
      Jh = np.zeros((T, 2, 3, nv), dtype=np.float32)
      xh = np.zeros((T, 2, 3))
    for t in range(T):
      md.qpos[:] = qpos[t]
      md.qvel[:] = qvel[t]
      md.qacc[:] = qacc[t]
      mujoco.mj_inverse(mjm, md)
      qfrc[t] = md.qfrc_inverse
      com[t] = md.subtree_com[pelvis]
      for i, b in enumerate(feet):
        mujoco.mj_jacBody(mjm, md, jacp, jacr, b)
        Jf[t, i, :3] = jacp
        Jf[t, i, 3:] = jacr
        xf[t, i] = md.xpos[b]
        Rf[t, i] = md.xmat[b].reshape(3, 3)
      if self.has_box:
        for i, b in enumerate(hands):
          mujoco.mj_jacBody(mjm, md, jacp, jacr, b)
          Jh[t, i] = jacp
          xh[t, i] = md.xpos[b]
    t1 = _t.time()
    # --- GPU NNLS for contact forces
    qfrc_t = torch.tensor(qfrc, device=dev)
    Jf_t = torch.tensor(Jf, device=dev)
    xf_t = torch.tensor(xf, device=dev)
    Rf_t = torch.tensor(Rf, device=dev)
    xs, ys, zs = p.get("ff_sole", [[-0.054, 0.132], [-0.026, 0.026], -0.035])
    pl = torch.tensor([[xs[0], ys[0], zs], [xs[0], ys[1], zs], [xs[1], ys[0], zs], [xs[1], ys[1], zs]],
                      device=dev)                                    # (4, 3) local
    pw = xf_t[:, :, None] + torch.einsum("tfij,pj->tfpi", Rf_t, pl)  # (T, 2, 4, 3)
    active = pw[..., 2] < float(p.get("ff_contact_h", 0.03))         # (T, 2, 4)
    mu = float(p.get("ff_mu", 0.5))
    edges = torch.tensor([[mu, 0, 1], [-mu, 0, 1], [0, mu, 1], [0, -mu, 1]], device=dev)  # (4,3)
    r = pw - xf_t[:, :, None]                                        # (T, 2, 4, 3)
    tq = torch.cross(r[:, :, :, None].expand(-1, -1, -1, 4, -1),
                     edges[None, None, None].expand(T, 2, 4, 4, 3), dim=-1)
    wr = torch.cat([edges[None, None, None].expand(T, 2, 4, 4, 3), tq], -1)   # (T, 2, 4, 4, 6)
    gen = torch.einsum("tfdv,tfpkd->tfpkv", Jf_t, wr)                 # (T, 2, 4, 4, nv)
    gen = gen * active[..., None, None]
    m_ = 2 * 4 * 4
    gen = gen.reshape(T, m_, nv)
    rs = slice(self.fv0, self.fv0 + 6)
    A = gen[:, :, rs].transpose(1, 2)                                 # (T, 6, m)
    G = A.transpose(1, 2) @ A
    eps = float(p.get("ff_reg", 1e-6)) * G.diagonal(dim1=1, dim2=2).mean(-1).clamp(min=1e-9)
    G = G + eps[:, None, None] * torch.eye(m_, device=dev)
    L = G.flatten(1).norm(dim=1).clamp(min=1e-9)[:, None]
    mask = active[..., None].expand(T, 2, 4, 4).reshape(T, m_).float()
    eff = torch.zeros(self.nj, device=dev)
    eff[self.act2j] = torch.tensor(u.sim.mj_model.actuator_forcerange[:, 1], device=dev,
                                   dtype=torch.float32)

    def solve(qf):
      bvec = qf[:, rs]
      c = (A.transpose(1, 2) @ bvec[..., None])[..., 0]
      beta = torch.zeros(T, m_, device=dev)
      yv = beta.clone()
      tk = 1.0
      for _ in range(int(p.get("ff_iters", 400))):
        grad = (G @ yv[..., None])[..., 0] - c
        bn = (yv - grad / L).clamp(min=0) * mask
        tk1 = (1 + math.sqrt(1 + 4 * tk * tk)) / 2
        yv = bn + ((tk - 1) / tk1) * (bn - beta)
        beta, tk = bn, tk1
      fgen = (gen * beta[..., None]).sum(1)                           # (T, nv)
      tau_ = (qf - fgen)[:, self.v0:self.v0 + self.nj]
      res_ = (A @ beta[..., None])[..., 0] - bvec
      return torch.maximum(torch.minimum(tau_, eff), -eff), res_, bvec

    tau, res, bvec = solve(qfrc_t)
    if self.has_box and p.get("box_ff", True):
      # box carried by the hands: external force on the robot = -m (a_box + g) * hold(t), half per hand
      mnom = float(p.get("box_mass_nom", 2.0))
      bp = self.box_pos_ref.double().cpu().numpy()
      ab = np.zeros_like(bp)
      hold = np.zeros(T)
      a = 0
      for b in ends:
        if b - a >= 3:
          ab[a:b] = np.gradient(np.gradient(bp[a:b], dt, axis=0), dt, axis=0)
          if sm > 1:
            ker = np.ones(sm) / sm
            pad = np.pad(ab[a:b], ((sm // 2, sm - 1 - sm // 2), (0, 0)), mode="edge")
            ab[a:b] = np.stack([np.convolve(pad[:, i], ker, mode="valid") for i in range(3)], -1)
          hold[a:b] = np.clip((bp[a:b, 2] - bp[a, 2] - float(p.get("box_hold_z0", 0.01)))
                              / float(p.get("box_hold_dz", 0.03)), 0.0, 1.0)
        a = b
      fext = -mnom * hold[:, None] * (ab + np.array([0.0, 0.0, 9.81]))    # (T, 3) on the robot
      Jh_t = torch.tensor(Jh, device=dev)
      fe = torch.tensor(fext, device=dev, dtype=torch.float32)
      qfrc_box = qfrc_t - 0.5 * torch.einsum("thdv,td->tv", Jh_t, fe)
      s_sq = float(p.get("box_squeeze", 0.0))
      if s_sq > 0:
        # internal squeeze: equal and opposite forces along the hand-to-hand line (no net wrench on the robot),
        # N = s * m g / (2 mu_eff), active while the box is held (hold gate dilated by box_squeeze_pad frames)
        W = int(p.get("box_squeeze_pad", 12))
        gsq = np.zeros(T)
        a = 0
        for b in ends:
          hseg = hold[a:b]
          pad = np.pad(hseg, (W, W), mode="edge")
          gsq[a:b] = np.max(np.lib.stride_tricks.sliding_window_view(pad, 2 * W + 1), axis=-1)
          a = b
        nlr = xh[:, 1] - xh[:, 0]
        nlr = nlr / np.maximum(np.linalg.norm(nlr, axis=-1, keepdims=True), 1e-6)
        Nsq = s_sq * mnom * 9.81 / (2 * float(p.get("box_mu_eff", 0.4))) * gsq        # (T,)
        n_t = torch.tensor(nlr * Nsq[:, None], device=dev, dtype=torch.float32)       # (T, 3)
        qfrc_box = qfrc_box + torch.einsum("tdv,td->tv", Jh_t[:, 0] - Jh_t[:, 1], n_t)
        print(f"[mpc] box squeeze: frames {float((gsq > 0.5).mean()):.2f}, N at nominal mass "
              f"{float(Nsq.max()):.1f} N", flush=True)
      tau_m, _, _ = solve(qfrc_box)
      self.ref_uff1 = (tau_m - tau) / mnom / self.kp                     # setpoint offset per kg of box
      print(f"[mpc] box ff: hold frames {float((hold > 0.5).mean()):.2f}, |d tau|/kg mean "
            f"{float(((tau_m - tau) / mnom).abs().mean()):.2f} Nm", flush=True)
    rel = float(res.norm(dim=1).mean() / bvec.norm(dim=1).mean().clamp(min=1e-9))
    print(f"[mpc] tau_ff: T={T} cpu {t1 - t0:.1f}s gpu {_t.time() - t1:.1f}s; root residual rel "
          f"{rel:.3f}; active corners mean {float(active.float().mean()):.2f}; |tau| mean "
          f"{float(tau.abs().mean()):.1f} Nm, max {float(tau.abs().max()):.0f}", flush=True)
    comv = np.zeros_like(com)
    a = 0
    for b in ends:
      if b - a >= 3:
        comv[a:b] = np.gradient(com[a:b], dt, axis=0)
      a = b
    self.ref_com = torch.tensor(com, device=dev)
    self.ref_comv = torch.tensor(comv, device=dev)
    self.pelvis_mj = pelvis
    return tau

  def _copy_opt(self, src, dst):
    """Copy scalar solver options the plant's Simulation may have changed after put_model."""
    diffs = []
    for name in dir(src):
      if name.startswith("_"):
        continue
      try:
        v = getattr(src, name)
      except Exception:  # noqa: BLE001  (removed/deprecated properties)
        continue
      if isinstance(v, (bool, int, float)) or type(v).__name__ in ("IntEnum", "IntFlag") \
          or hasattr(v, "value") and isinstance(getattr(v, "value"), int):
        try:
          w = getattr(dst, name, None)
        except Exception:  # noqa: BLE001
          continue
        if w != v:
          diffs.append((name, w, v))
          try:
            setattr(dst, name, v)
          except Exception as e:  # noqa: BLE001
            print(f"[mpc] cannot set opt.{name}: {e}")
    print(f"[mpc] opt fields copied from plant: {diffs}", flush=True)

  def _capture(self):
    sub = int(self.p.get("substeps", 4))
    fresh = bool(self.p.get("fresh_kin", True))

    def ctrl_step():
      for _ in range(sub):
        mjw.step(self.m, self.d)
      if fresh:
        mjw.kinematics(self.m, self.d)

    with wp.ScopedStream(self.stream):
      ctrl_step()  # warm-up / compile
      gc_was = gc.isenabled()
      gc.disable()
      try:
        with wp.ScopedCapture(stream=self.stream) as cap:
          ctrl_step()
      finally:
        if gc_was:
          gc.enable()
    self.graph = cap.graph

  # ------------------------------------------------------------------ episode
  def reset(self, env, eps):
    u = env.unwrapped
    E, K = self.E, self.K
    self._plant_model = u.sim.model
    if self.has_box:
      bm = u.sim.model.body_mass
      self.box_mass = (bm[:, self.bid_box] if bm.dim() == 2 else bm[self.bid_box].expand(self.E)).float().clone()
    self.eps = eps
    self.rows_id = torch.arange(E, device=self.device)
    with torch.no_grad():
      self._set_fields(self.rows_id)
      s = self.cmd.time_steps
      idx = torch.searchsorted(self.motion_ends, s, right=True)
      self.clip_last = self.motion_ends[idx] - 1
    self.mean = torch.zeros(E, self.nk, self.nj, device=self.device)
    self.plan_U = None
    self.prev_elites = None
    self._rows = None
    self.n_rescue = [0, 0, 0]   # steps with rescue, envs rescued (attempted), envs fixed
    self.since = 0
    self.first = True
    self.stats = {"cost": [], "fallen_frac": []}
    self.nsteps = 0
    import time as _t
    self._t0 = _t.time()

  # ------------------------------------------------------------------ helpers
  def _lpf(self, U, u_prev):
    """Applied setpoints = first-order low-pass of the planned ones (beta = 1: identity).
    U: (..., H, nj), u_prev: (..., nj) broadcastable. Used identically in rollouts and execution."""
    b = float(self.p.get("u_lpf", 1.0))
    if b >= 1.0:
      return U
    out = torch.empty_like(U)
    uf = u_prev.expand_as(U[..., 0, :]).clone()
    for j in range(U.shape[-2]):
      uf = uf + b * (U[..., j, :] - uf)
      out[..., j, :] = uf
    return out

  def _set_fields(self, rows):
    """Planner world (e, k) gets the randomised model fields of plant env rows[e]."""
    E, K = self.E, self.K
    for f in self.expanded:
      src = getattr(self._plant_model, f)[rows]
      dst = wp.to_torch(getattr(self.m, f))
      dst.view(E, K, *dst.shape[1:]).copy_(src[:, None].expand(E, K, *src.shape[1:]))

  def _ref(self, env):
    """Reference over the horizon: frames f[e, j] = min(s+j, clip_last)."""
    H = self.H
    s = self.cmd.time_steps
    j = torch.arange(H, device=self.device)
    fr = s[:, None] + j[None, :]
    f = torch.minimum(fr, self.clip_last[:, None])
    valid = (fr <= self.clip_last[:, None]).float()      # horizon steps that still have a reference frame
    org = env.unwrapped.scene.env_origins
    Rp = self.ref_bpos[f] + org[:, None, None, :]
    Rq = self.ref_bquat[f]
    Rqd = self.ref_jvel[f]
    lead = int(self.p.get("nom_lead", 0))
    fn = torch.minimum(f + lead, self.clip_last[:, None])
    Unom = self.ref_jpos[fn] + float(self.p["c_vel"]) * self.ref_jvel[fn]
    if self.ref_uff is not None:
      Unom = Unom + float(self.p["w_ff"]) * self.ref_uff[fn]
      if self.ref_uff1 is not None:
        Unom = Unom + float(self.p["w_ff"]) * self.box_mass[:, None, None] * self.ref_uff1[fn]
    Rlin = self.ref_blin[f][:, :, 0]
    out = {"Rp": Rp, "Rq": Rq, "Rqd": Rqd, "Unom": Unom, "Rlin": Rlin, "Rjp": self.ref_jpos[f], "valid": valid}
    if float(self.p.get("w_bvel", 0.0)) > 0 or float(self.p.get("w_bangvel", 0.0)) > 0:
      out["Bl"] = self.ref_blin[f]          # (E, H, nb, 3) reference body linear velocities (world)
      out["Ba"] = self.ref_bang[f]          # (E, H, nb, 3) reference body angular velocities (world)
    if float(self.p.get("w_cp", 0.0)) > 0:
      fl = f[:, -1]
      om = float(self.p.get("cp_omega", 3.7))
      out["cpr"] = self.ref_com[fl, :2] + self.ref_comv[fl, :2] / om + org[:, :2]
    if self.has_box:
      out["Bp"] = self.box_pos_ref[f] + org[:, None, :]
      out["Bq"] = self.box_quat_ref[f]
      out["Bh"] = self.box_hold[f]
      if self.box_angv_ref is not None:
        out["Bw"] = self.box_angv_ref[f]
      if self.box_linv_ref is not None:
        out["Bv"] = self.box_linv_ref[f]
    return out

  def _plant_body_rows(self):
    """Tracked-body world poses of the plant (current state), repeated for the K samples: (E,K,nb,3), (E,K,nb,4)."""
    E, K, nb = self.E, self.K, self.nb
    r = self._rows
    xp = self.p_xpos[:, self.bid] if r is None else self.p_xpos[r][:, self.bid]
    xq = self.p_xquat[:, self.bid] if r is None else self.p_xquat[r][:, self.bid]
    return xp[:, None].expand(E, K, nb, 3), xq[:, None].expand(E, K, nb, 4)

  def _load_state(self):
    K = self.K
    r = self._rows
    for dst, src in ((self.t_qpos, self.p_qpos), (self.t_qvel, self.p_qvel), (self.t_ctrl, self.p_ctrl),
                     (self.t_act, self.p_act), (self.t_warm, self.p_warm), (self.t_time, self.p_time)):
      if dst is None:
        continue
      sv = src if r is None else src[r]
      dst.copy_(sv.repeat_interleave(K, 0))

  def _rollout(self, U, ref, u_prev):
    """U: (E, K, H, nj) setpoints (action order). Returns cost (E, K)."""
    p = self.p
    E, K, H, nb = self.E, self.K, self.H, self.nb
    Rp, Rq, Rqd, Rlin = ref["Rp"], ref["Rq"], ref["Rqd"], ref["Rlin"]
    w_bp, w_bo = float(p.get("w_box_pos", 1.0)), float(p.get("w_box_ori", 0.5))
    box_mode = int(p.get("box_cost_mode", 0))
    w_bw = float(p.get("w_box_world", 1.0))
    bws2 = float(p.get("box_world_scale", 0.05)) ** 2
    w_bt, w_bto = float(p.get("w_box_torso", 2.0)), float(p.get("w_box_torso_ori", 1.0))
    w_bang = float(p.get("w_box_angvel", 0.25))
    w_bv, sbv2 = float(p.get("w_box_vel", 0.0)), float(p.get("box_vel_scale", 0.2)) ** 2
    w_bw0 = float(p.get("w_box_w", 0.0))

    w_eo, w_jp = float(p.get("w_ee_ori", 0.0)), float(p.get("w_jpos", 0.0))
    sjp2 = float(p.get("jpos_scale", 0.1)) ** 2
    w_cp = float(p.get("w_cp", 0.0))
    gs2 = float(p.get("glob_scale", 0.0)) ** 2
    com_prev = None
    sp2 = float(p["pos_scale"]) ** 2
    sq2 = float(p["ori_scale"]) ** 2
    sv2 = float(p["jvel_scale"]) ** 2
    sl2 = float(p["linvel_scale"]) ** 2
    w_g, w_r, w_o = float(p["w_pos_global"]), float(p["w_pos_rel"]), float(p["w_ori"])
    w_a, w_v, w_l = float(p["w_anchor"]), float(p["w_jvel"]), float(p["w_linvel"])
    zt, gt, wf = float(p["fall_z"]), float(p["fall_g"]), float(p["w_fall"])
    w_mg = float(p.get("w_margin", 0.0))
    mask_end = p.get("ref_end_mode", "clamp") == "mask"
    mz0, mg0 = float(p.get("margin_z", 0.1)), float(p.get("margin_g", 0.3))
    disc = float(p.get("discount", 1.0))
    term_w = float(p.get("terminal_mult", 1.0))
    # smoothness on setpoints (normalised by action scale), incl. the jump from u_prev
    U = self._lpf(U, u_prev[:, None])
    Uc = torch.cat([u_prev[:, None, None].expand(E, K, 1, self.nj), U], 2)
    du = (Uc[:, :, 1:] - Uc[:, :, :-1]) / self.act_scale
    du2 = (du ** 2).mean(-1)                                   # (E, K, H)
    cost = float(p["w_du"]) * du2.sum(-1) + float(p.get("w_du0", 0.0)) * du2[:, :, 0]
    terms = {"du": cost.clone(), "g": 0, "r": 0, "o": 0, "a": 0, "v": 0, "l": 0, "b": 0}
    fallen = torch.zeros(E, K, dtype=torch.bool, device=self.device)
    w_bvl, w_bva = float(p.get("w_bvel", 0.0)), float(p.get("w_bangvel", 0.0))
    sbl2, sba2 = float(p.get("bvel_scale", 0.5)) ** 2, float(p.get("bangvel_scale", 2.0)) ** 2
    if w_bvl > 0 or w_bva > 0:   # body poses before the first planned step (finite-difference velocities)
      pb_prev, qb_prev = self._plant_body_rows()
    fstep = torch.full((E, K), H, dtype=torch.long, device=self.device)
    self._load_state()
    ctrl = self.t_ctrl
    for j in range(H):
      ctrl.copy_(U[:, :, j].reshape(self.N, self.nj)[:, self.act2j])
      wp.capture_launch(self.graph, stream=self.stream)
      pb = self.t_xpos[:, self.bid].view(E, K, nb, 3)
      qb = self.t_xquat[:, self.bid].view(E, K, nb, 4)
      e_bv = 0.0
      if w_bvl > 0 or w_bva > 0:
        if w_bvl > 0:
          vfd = (pb - pb_prev) / self.dt_ctrl
          e_bv = e_bv + w_bvl * ((vfd - ref["Bl"][:, None, j]) ** 2).sum(-1).mean(-1) / sbl2
        if w_bva > 0:
          dq = _qmul(qb, _qconj(qb_prev))
          dq = dq * torch.sign(dq[..., :1] + 1e-12)
          wfd = 2.0 * dq[..., 1:] / self.dt_ctrl
          e_bv = e_bv + w_bva * ((wfd - ref["Ba"][:, None, j]) ** 2).sum(-1).mean(-1) / sba2
        pb_prev, qb_prev = pb.clone(), qb.clone()
      dp = pb - Rp[:, None, j]
      d2 = (dp * dp).sum(-1)                                   # (E, K, nb)
      if gs2 > 0:   # pseudo-Huber on the global terms: ~quadratic below glob_scale, ~linear above
        e_g = (2 * gs2 * (torch.sqrt(1 + d2 / gs2) - 1)).mean(-1)
        a2 = (dp[:, :, 0, :2] ** 2).sum(-1)
        e_a = 2 * gs2 * (torch.sqrt(1 + a2 / gs2) - 1) + dp[:, :, 0, 2] ** 2
      else:
        e_g = d2.mean(-1)
        e_a = (dp[:, :, 0] ** 2).sum(-1)
      dr = dp - dp[:, :, :1]
      e_r = (dr * dr).sum(-1).mean(-1)
      dq = (qb * Rq[:, None, j]).sum(-1)
      oe = 4.0 * (1.0 - dq * dq)                               # (E, K, nb) ~ angle^2
      e_o = oe.mean(-1)
      e_eo = oe[:, :, self.ee_idx].mean(-1) if w_eo > 0 else 0.0
      if w_jp > 0:
        qj = self.t_qpos[:, self.q0:self.q0 + self.nj].view(E, K, self.nj)
        e_jp = ((qj - ref["Rjp"][:, None, j]) ** 2).mean(-1)
      else:
        e_jp = 0.0
      qd = self.t_qvel[:, self.v0:self.v0 + self.nj].view(E, K, self.nj)
      e_v = (self.jv_w * (qd - Rqd[:, None, j]) ** 2).mean(-1)
      lv = self.t_qvel[:, self.fv0:self.fv0 + 3].view(E, K, 3)
      e_l = ((lv - Rlin[:, None, j]) ** 2).sum(-1)
      qa = qb[:, :, 0]
      Qa = Rq[:, None, j, 0]
      rzz = 1 - 2 * (qa[..., 1] ** 2 + qa[..., 2] ** 2)
      Rzz = 1 - 2 * (Qa[..., 1] ** 2 + Qa[..., 2] ** 2)
      dz_abs = dp[:, :, 0, 2].abs()
      dg_abs = (rzz - Rzz).abs()
      fallen |= (dz_abs > zt) | (dg_abs > gt)
      fstep = torch.where(fallen & (fstep == H), j, fstep)
      c = e_bv + (w_g * e_g + w_r * e_r) / sp2 + w_o * e_o / sq2 + w_a * e_a / sp2 \
          + w_v * e_v / sv2 + w_l * e_l / sl2 + w_eo * e_eo / sq2 + w_jp * e_jp / sjp2
      if self.has_box:
        bpw = self.t_xpos[:, self.bid_box].view(E, K, 3)
        bqw = self.t_xquat[:, self.bid_box].view(E, K, 4)
        Bp, Bq = ref["Bp"][:, None, j], ref["Bq"][:, None, j]
        e_bp = ((bpw - Bp) ** 2).sum(-1)
        dqb = (bqw * Bq).sum(-1)
        e_bo = 4.0 * (1.0 - dqb * dqb)
        if box_mode == 0:
          c_box = w_bp * e_bp / sp2 + w_bo * e_bo / sq2
          if w_bw0 > 0 and "Bw" in ref:   # box angular velocity tracking (damps the pivot about the hand axis)
            wv0 = self.t_qvel[:, self.box_v_adr + 3:self.box_v_adr + 6].view(E, K, 3)
            c_box = c_box + w_bw0 * ((_qrot(bqw, wv0) - ref["Bw"][:, None, j]) ** 2).sum(-1)
          if w_bv > 0 and "Bv" in ref:   # track the reference box velocity (linear, world frame)
            vbw = self.t_qvel[:, self.box_v_adr:self.box_v_adr + 3].view(E, K, 3)
            c_box = c_box + w_bv * ((vbw - ref["Bv"][:, None, j]) ** 2).sum(-1) / sbv2
        else:
          # (1) world term saturated, (2) box pose in the torso frame while held, (3) pivot damping
          e_bw = 2 * bws2 * (torch.sqrt(1 + e_bp / bws2) - 1)
          h = ref["Bh"][:, None, j]
          ti = self.torso_i
          pT, qT = pb[:, :, ti], qb[:, :, ti]
          pTr, qTr = Rp[:, None, j, ti], Rq[:, None, j, ti]
          rel = _qrot(_qconj(qT), bpw - pT)
          relr = _qrot(_qconj(qTr), Bp - pTr)
          e_bt = ((rel - relr) ** 2).sum(-1)
          dqt = (_qmul(_qconj(qT), bqw) * _qmul(_qconj(qTr), Bq)).sum(-1)
          e_bto = 4.0 * (1.0 - dqt * dqt)
          c_hold = w_bt * e_bt / sp2 + w_bto * e_bto / sq2
          if w_bang > 0 and "Bw" in ref:
            wv = self.t_qvel[:, self.box_v_adr + 3:self.box_v_adr + 6].view(E, K, 3)
            ww = _qrot(bqw, wv)
            c_hold = c_hold + w_bang * ((ww - ref["Bw"][:, None, j]) ** 2).sum(-1)
          c_box = w_bw * e_bw / sp2 + h * c_hold + (1 - h) * w_bo * e_bo / sq2
        c = c + c_box
      wj = disc ** j * (term_w if j == H - 1 else 1.0)
      if mask_end:   # beyond the end of the reference: no tracking terms (only the fall barrier)
        wj = wj * ref["valid"][:, None, j]
      cost += torch.where(fallen, wf, c * wj)
      if w_mg > 0:   # soft margin before the hard barrier (termination at 0.25 / 0.8)
        mz = torch.relu(dz_abs - mz0) / (zt - mz0)
        mgv = torch.relu(dg_abs - mg0) / (gt - mg0)
        cost += torch.where(fallen, 0.0, w_mg * (mz * mz + mgv * mgv))
      if w_cp > 0 and j >= H - 2:
        cm = self.t_scom[:, self.pelvis_mj].view(E, K, 3)
        if j == H - 2:
          com_prev = cm.clone()
        else:
          om = float(p.get("cp_omega", 3.7))
          cp = cm[..., :2] + (cm[..., :2] - com_prev[..., :2]) / (0.02 * om)
          cpr = ref["cpr"][:, None]
          e_cp = ((cp - cpr) ** 2).sum(-1)
          cost += torch.where(fallen, 0.0, w_cp * e_cp / sp2)
      live = (~fallen).float() * wj
      terms["g"] = terms["g"] + live * w_g * e_g / sp2
      terms["r"] = terms["r"] + live * w_r * e_r / sp2
      terms["o"] = terms["o"] + live * w_o * e_o / sq2
      terms["a"] = terms["a"] + live * w_a * e_a / sp2
      terms["v"] = terms["v"] + live * w_v * e_v / sv2
      terms["l"] = terms["l"] + live * w_l * e_l / sl2
      if self.has_box:
        terms["b"] = terms["b"] + live * c_box
    cost = torch.nan_to_num(cost, nan=1e9, posinf=1e9)
    self._last_fallen = fallen
    self._last_fstep = fstep
    self._last_terms = terms
    return cost

  # ------------------------------------------------------------------ act
  def _rescue(self, best_k, best_c, best_f, mean, ref, u_prev, n_iter):
    """Re-assign ALL planner worlds to the envs whose best plan still falls: each gets E//n independent
    CEM chains (boosted sigma) for n_iter iterations; adopt the best plan found if it is better."""
    p = self.p
    E, K, nk, nj = self.E, self.K, self.nk, self.nj
    dev = self.device
    tr = best_f.nonzero().flatten()[: int(p.get("rescue_max", 16))]
    n = tr.numel()
    M = E // n
    rows = tr.repeat_interleave(M)
    rows = torch.cat([rows, tr[: E - rows.numel()].new_full((E - rows.numel(),), int(tr[0]))])
    self._set_fields(rows)
    self._rows = rows
    refr = {k: v[rows] for k, v in ref.items()}
    Unom = refr["Unom"]
    up = u_prev[rows]
    boost = float(p.get("rescue_sigma", 1.5))
    m_ = torch.where(torch.rand(E, 1, 1, device=dev) < 0.5, best_k[rows], mean[rows])
    std = (self.sig0 * boost).expand(E, nk, nj).clone()
    n_el = max(2, int(round(float(p["elite_frac"]) * K)))
    rb_c = torch.full((E,), float("inf"), device=dev)
    rb_k = m_.clone()
    rb_f = torch.ones(E, dtype=torch.bool, device=dev)
    ar = torch.arange(E, device=dev)
    for it in range(n_iter):
      knots = m_[:, None] + std[:, None] * torch.randn(E, K, nk, nj, device=dev)
      knots[:, 0] = m_
      U = Unom[:, None] + torch.einsum("hk,eskd->eshd", self.Wi, knots)
      cost = self._rollout(U, refr, up)
      cmin, imin = cost.min(1)
      better = cmin < rb_c
      rb_f = torch.where(better, self._last_fstep[ar, imin] < int(p.get("rescue_within", self.H)), rb_f)
      rb_c = torch.where(better, cmin, rb_c)
      rb_k = torch.where(better[:, None, None], knots[ar, imin], rb_k)
      el = cost.topk(n_el, dim=1, largest=False).indices
      ek = knots[ar[:, None], el]
      m_ = ek.mean(1)
      std = torch.maximum(ek.std(1), self.sigmin)
    self._rows = None
    self._set_fields(self.rows_id)
    # per troubled env: best virtual row
    big = torch.full((self.E,), float("inf"), device=dev)
    big = big.scatter_reduce(0, rows, rb_c, reduce="amin")
    win = (rb_c == big[rows])
    best_k = best_k.clone(); best_c = best_c.clone(); best_f = best_f.clone()
    fixed = 0
    for e in tr.tolist():
      cand = (win & (rows == e)).nonzero().flatten()
      if cand.numel() == 0:
        continue
      i = int(cand[0])
      if float(rb_c[i]) < float(best_c[e]):
        best_k[e] = rb_k[i]; best_c[e] = rb_c[i]; best_f[e] = rb_f[i]
        fixed += int(not bool(rb_f[i]))
    self.n_rescue[0] += 1; self.n_rescue[1] += n; self.n_rescue[2] += fixed
    return best_k, best_c, best_f

  def act(self, env, obs):
    torch.cuda.synchronize(self.device)
    with torch.cuda.stream(self.tstream):
      out = self._act_impl(env, obs)
    torch.cuda.synchronize(self.device)
    return out

  def _act_impl(self, env, obs):
    p = self.p
    u = env.unwrapped
    rob = u.scene["robot"]
    E, K, nk, nj = self.E, self.K, self.nk, self.nj
    R = int(p.get("replan_every", 1))
    with torch.no_grad():
      bias = rob.data.encoder_bias
      if self.plan_U is not None and self.since < R and not self.first:
        u_exec = self.plan_U[:, self.since]
        self.n_commit = getattr(self, "n_commit", 0) + 1
        self.since += 1
        self.u_prev = u_exec
        return u_exec + bias
      ref = self._ref(env)
      Unom = ref["Unom"]
      if self.first:
        u_prev = Unom[:, 0]
        iters = int(p.get("init_iters", 3 * int(p["iters"])))
      else:
        u_prev = self.u_prev
        iters = int(p["iters"])
        self.mean = torch.einsum("kl,eld->ekd", self.shift[self.since], self.mean)
        if self.prev_elites is not None:
          self.prev_elites = torch.einsum("kl,eqld->eqkd", self.shift[self.since], self.prev_elites)
      mean = self.mean
      mean0 = mean.clone()
      std = self.sig0.expand(E, nk, nj).clone()
      n_el = max(2, int(round(float(p["elite_frac"]) * K)))
      n_exp = int(round(float(p.get("explore_frac", 0.0)) * K))
      best_c = torch.full((E,), float("inf"), device=self.device)
      best_k = mean.clone()
      best_f = torch.zeros(E, dtype=torch.bool, device=self.device)
      f_within = int(p.get("rescue_within", self.H))
      alpha = float(p.get("cem_alpha", 1.0))
      for it in range(iters):
        eps = torch.randn(E, K, nk, nj, device=self.device)
        rho = float(p.get("noise_rho", 0.0))
        if rho > 0:   # colored (AR(1)) noise across knots: smoother sampled plans, same marginal sigma
          c = math.sqrt(1.0 - rho * rho)
          for k in range(1, nk):
            eps[:, :, k] = rho * eps[:, :, k - 1] + c * eps[:, :, k]
        if p.get("antithetic", False):
          h2 = K // 2
          eps[:, h2:2 * h2] = -eps[:, :h2]
        sd = std[:, None].expand(E, K, nk, nj).clone()
        if it > 0 and n_exp > 0:
          sd[:, -n_exp:] = self.sig0
        knots = mean[:, None] + sd * eps
        knots[:, 0] = mean
        if it == 0 and p.get("include_zero", True):
          knots[:, 1] = 0.0
        knots[:, 2] = best_k if it > 0 else knots[:, 2]
        nkeep = int(p.get("keep_elites", 0))
        if it == 0 and nkeep > 0 and self.prev_elites is not None:
          nkeep = min(nkeep, self.prev_elites.shape[1], K - 3)
          knots[:, 3:3 + nkeep] = self.prev_elites[:, :nkeep]
        U = Unom[:, None] + torch.einsum("hk,eskd->eshd", self.Wi, knots)
        cost = self._rollout(U, ref, u_prev)
        last_mean_k, last_mean_c = knots[:, 0], cost[:, 0]
        if it == 0:
          prev_k, prev_c = knots[:, 0].clone(), cost[:, 0].clone()   # shifted previous plan, re-evaluated now
        w_pr = float(p.get("w_prior", 0.0))
        if w_pr > 0:   # trust region around the warm start: penalise noise in directions the task ignores
          cost = cost + w_pr * (((knots - mean0[:, None]) / self.sig0) ** 2).mean((-1, -2))
        cmin, imin = cost.min(1)
        ar = torch.arange(E, device=self.device)
        if it == iters - 1 or True:
          tb = {k: (v[ar, imin] if torch.is_tensor(v) else v) for k, v in self._last_terms.items()}
          fb = self._last_fallen[ar, imin]
        better = cmin < best_c
        best_f = torch.where(better, self._last_fstep[ar, imin] < f_within, best_f)
        best_c = torch.where(better, cmin, best_c)
        bk = knots[torch.arange(E, device=self.device), imin]
        best_k = torch.where(better[:, None, None], bk, best_k)
        el = cost.topk(n_el, dim=1, largest=False).indices
        ek = knots[torch.arange(E, device=self.device)[:, None], el]
        mean = (1 - alpha) * mean + alpha * ek.mean(1)
        std = torch.maximum(ek.std(1), self.sigmin)
      self.prev_elites = ek
      n_resc = int(p.get("rescue_iters", 0))
      if n_resc > 0:
        act_mask = torch.tensor([bool(e.active) for e in self.eps], device=self.device)
        best_f = best_f & act_mask
      if n_resc > 0 and bool(best_f.any()):
        best_k, best_c, best_f = self._rescue(best_k, best_c, best_f, mean, ref, u_prev, n_resc)
      hyst = float(p.get("plan_hyst", 0.0))
      if hyst > 0 and not self.first:   # keep the previous plan unless the new one is clearly better
        keep = best_c > prev_c - hyst * prev_c.abs().clamp(min=1.0)
        best_k = torch.where(keep[:, None, None], prev_k, best_k)
        best_c = torch.where(keep, prev_c, best_c)
        self.n_keep = getattr(self, "n_keep", 0) + int(keep.sum())
      tol = float(p.get("exec_mean_tol", 0.0))
      if tol > 0:   # execute the (evaluated) CEM mean of the last iteration when it is nearly as good: smoother
        use_m = last_mean_c <= best_c + tol * best_c.abs().clamp(min=1.0)
        best_k = torch.where(use_m[:, None, None], last_mean_k, best_k)
        self.n_exec_mean = getattr(self, "n_exec_mean", 0) + int(use_m.sum())
      warm = p.get("warm", "best")
      self.mean = best_k if warm == "best" else mean
      Ubest = self._lpf(Unom + torch.einsum("hk,ekd->ehd", self.Wi, best_k), u_prev)
      self.plan_U = Ubest
      self.since = 1
      self.first = False
      u_exec = Ubest[:, 0]
      self.u_prev = u_exec
      self.stats["cost"].append(float(best_c.mean()))
      self._diag = (tb, fb)
      self.nsteps += 1
      if self.nsteps % 50 == 0:
        import time as _t
        tb, fb = self._diag
        parts = " ".join(f"{k}:{float(v.mean()) if torch.is_tensor(v) else 0:.1f}" for k, v in tb.items())
        print(f"[mpc] step {self.nsteps} best_cost {self.stats['cost'][-1]:.1f} [{parts}] "
              f"pred_fall {float(fb.float().mean()):.2f} rescue {self.n_rescue} "
              f"elapsed {_t.time() - self._t0:.0f}s", flush=True)
      return u_exec + bias
