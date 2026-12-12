"""BOX evaluation harness (BOX-OR v1; frozen with box.json / box_env.py / box_or_clips.json).

Usage (same conventions as eval/run_eval.py; HELD needs HUM_EVAL_OFFICIAL=1):
  run_box_eval.py --arm ARM --params FILE --clips BOX-OR-DEV|BOX-OR-HELD|BOX-OR|name1,name2 [--seeds 2]
                  [--num-envs 128] [--shard i/n] [--task SuperMimic-GenCoord-G1] [--out DIR] [--video K]
  run_box_eval.py --summarize DIR

Episodes: every selected clip x `seeds` DR seeds (default 2), from frame 0 (robot AND box on their reference
state) to 2 frames before the clip end. DR = the LOCO events + box mass (pseudo-inertia alpha, mass 1-3 kg),
seeded per episode. Robot metrics exactly as run_eval.py (mjlab metrics, same pairing); box metrics in box.json.
The controller interface is unchanged (controller_api.py); the box reference is on the motion command
(BoxMotionCommand: box_pos_ref / box_quat_ref / box_lin_vel_ref / box_ang_vel_ref, box_ref_pos_w / box_ref_quat_w)
and the box state in env.unwrapped.scene["box"].data.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HUM = Path(os.environ.get("HUMANOID_ROOT", Path(__file__).resolve().parents[2]))  # package root
BOXD = HUM / "eval" / "box"
sys.path.insert(0, str(HUM / "eval"))
sys.path.insert(0, str(BOXD))

import run_eval as R  # noqa: E402  (frozen LOCO harness: helpers, metrics pairing, guard, video)
from controller_api import EpisodeSpec, joint_names, motion_command  # noqa: E402

BOX_FILES = ("box/run_box_eval.py", "box/box_env.py", "box/box.json", "box/box_or_clips.json",
             "box/convert_omniretarget.py", "box/box_s_clips.json")
BOX_METRICS = ("box_pos_error", "box_ori_error")
LIFT_REF = 0.05
HOLD_TOL = 0.15
DROP_TOL = 0.20
PLACE_POS = 0.10
PLACE_ORI = math.radians(20.0)
PLACE_SPEED = 0.1   # v1.3: bound on |v_box - v_ref| at the last step (was |v_box|)
REST_SPEED = 0.05   # reference "ends at rest": |v_ref(last)| < REST_SPEED and z_ref(last) < z0_ref + 0.03
# 180-degree rotations about the box axes (wxyz): a box with distinct extents is identical under them (v1.3)
BOX_SYM = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))


def box_fingerprint() -> dict:
  fp = R.harness_fingerprint()
  fp.update({f: R.sha256_file(HUM / "eval" / f)[:16] for f in BOX_FILES if (HUM / "eval" / f).exists()})
  return fp


SETS = {"box_or": ("BOX-OR", "box_or_clips.json"), "box_s": ("BOX-S", "box_s_clips.json")}


def infer_set(spec: str) -> str:
  if spec.startswith("BOX-S"):
    return "box_s"
  if spec.startswith("BOX-OR"):
    return "box_or"
  return "box_s" if spec.split(",")[0].strip().startswith("box_s_") else "box_or"


def load_box_clips(kind: str = "box_or") -> dict:
  return json.loads((BOXD / SETS[kind][1]).read_text())


def select(spec: str, meta: dict) -> list[str]:
  c = meta["clips"]
  for name in ("BOX-OR", "BOX-S"):
    if spec in (name, name + "-DEV", name + "-HELD"):
      split = spec[len(name) + 1:]
      return [n for n in sorted(c) if not split or c[n]["split"] == split]
  names = [n.strip() for n in spec.split(",") if n.strip()]
  for n in names:
    if n not in c:
      raise ValueError(f"unknown box clip {n}")
  return names


def build_box_env(task_id, files, num_envs, device, kind="box_or"):
  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper

  import supermimic.tasks  # noqa: F401
  from box_env import box_env_cfg

  cfg = box_env_cfg(base_task=task_id, play=True, kind=kind)
  cfg.scene.num_envs = num_envs
  mc = cfg.commands["motion"]
  mc.motion_file = files
  mc.pose_range = {}
  mc.velocity_range = {}
  mc.joint_position_range = (0.0, 0.0)
  mc.sampling_mode = "start"
  extra = {"box_mass", "box_size"} if kind == "box_s" else {"box_mass"}
  assert set(cfg.events) == set(R.DR_EVENTS) | extra, cfg.events.keys()
  assert set(cfg.terminations) == {"time_out", "motion_end", "anchor_pos", "anchor_ori"}
  return RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))


class BoxFrameResetter(R.FrameResetter):
  def _resample(self, env_ids):
    super()._resample(env_ids)
    self.cmd.write_box_state(env_ids)


def dr_hashes_box(env, n, kind="box_or"):
  base = R.dr_param_hashes(env, n)
  u = env.unwrapped
  bid = u.scene["box"].indexing.body_ids
  mass = u.sim.model.body_mass[:, bid].detach().cpu().numpy()
  inert = u.sim.model.body_inertia[:, bid].detach().cpu().numpy()
  if kind == "box_s":
    gid = int(u.scene["box"].indexing.geom_ids[0])
    size = u.sim.model.geom_size[:, gid].detach().cpu().numpy()
  out = []
  for i in range(n):
    blob = base[i].encode() + np.round(mass[i].ravel(), 6).tobytes() + np.round(inert[i].ravel(), 8).tobytes()
    if kind == "box_s":
      blob += np.round(size[i].ravel(), 6).tobytes()
    out.append(hashlib.sha256(blob).hexdigest()[:16])
  return out


class BoxVideo(R.VideoRecorder):
  def __init__(self, env, rows, out_dir, tag):
    super().__init__(env, rows, out_dir, tag)
    box = env.unwrapped.scene["box"]
    self.box_q = int(box.indexing.free_joint_q_adr[0])
    self.box_gid = int(box.indexing.geom_ids[0])

  def capture(self, env, active):
    cmd = motion_command(env)
    ref_p = cmd.box_ref_pos_w.detach().cpu().numpy()
    ref_q = cmd.box_ref_quat_w.detach().cpu().numpy()
    mj = self.mujoco
    u = env.unwrapped
    qpos = u.sim.data.qpos[:].detach().cpu().numpy()
    rp = cmd.body_pos_w[:, 0].detach().cpu().numpy()
    rq = cmd.body_quat_w[:, 0].detach().cpu().numpy()
    rj = cmd.joint_pos.detach().cpu().numpy()
    gsize = u.sim.model.geom_size[:, self.box_gid].detach().cpu().numpy()
    for i in self.rows:
      if not bool(active[i]):
        continue
      self.m.geom_size[self.box_gid] = gsize[i]
      self.d.qpos[:] = qpos[i]
      mj.mj_forward(self.m, self.d)
      self.g.qpos[:] = qpos[i]
      self.g.qpos[self.free_q[:3]] = rp[i]
      self.g.qpos[self.free_q[3:7]] = rq[i]
      self.g.qpos[self.joint_q] = rj[i]
      self.g.qpos[self.box_q:self.box_q + 3] = ref_p[i]
      self.g.qpos[self.box_q + 3:self.box_q + 7] = ref_q[i]
      mj.mj_forward(self.m, self.g)
      self.r.update_scene(self.d, camera=self.cam, scene_option=self.opt)
      scn = self.r.scene
      n0 = scn.ngeom
      mj.mjv_addGeoms(self.m, self.g, self.opt, self.pert, mj.mjtCatBit.mjCAT_DYNAMIC.value, scn)
      for k in range(n0, scn.ngeom):
        scn.geoms[k].rgba[:] = (0.45, 0.85, 0.45, 0.30)
      self.frames[i].append(self.r.render().copy())


def run_batch(env, ctrl, eps, resetter, guard, ee_names, n_real, video=None, kind="box_or"):
  from mjlab.tasks.tracking.mdp.metrics import (
    compute_ee_orientation_error,
    compute_ee_position_error,
    compute_joint_velocity_error,
    compute_mpkpe,
    compute_root_relative_mpkpe,
  )
  from mjlab.utils.lab_api.math import quat_error_magnitude, quat_mul

  sym = torch.tensor(BOX_SYM, device=env.unwrapped.device)

  def box_ori_err(qb, qr):
    errs = [quat_error_magnitude(quat_mul(qb, sym[k].expand_as(qb)), qr) for k in range(sym.shape[0])]
    return torch.stack(errs, 0).min(0).values

  u = env.unwrapped
  dev = u.device
  E = env.num_envs
  cmd = motion_command(env)
  tm = u.termination_manager
  box = u.scene["box"]

  if kind == "box_s":
    cmd.box_half_env[:] = torch.tensor([[0.5 * x for x in e.extra["box_size"]] for e in eps], device=dev)
  R.apply_seeded_dr(env, [e.seed for e in eps])
  resetter.frames[:] = torch.tensor([e.global_start for e in eps], device=dev)
  u.reset(env_ids=torch.arange(E, device=dev))
  dr_hash = dr_hashes_box(env, E, kind)
  torch.manual_seed(R.episode_seed("ctrl-box", ",".join(str(e.seed) for e in eps[:n_real]), 0))
  obs = env.get_observations()

  lengths = torch.tensor([e.length for e in eps], device=dev)
  gs = torch.tensor([e.global_start for e in eps], device=dev)
  z0_ref = cmd.box_pos_ref[gs, 2]
  max_lift_ref = torch.stack([
    (cmd.box_pos_ref[int(gs[i]):int(gs[i]) + int(lengths[i]) + 2, 2] - z0_ref[i]).max() for i in range(E)])
  # frames scored at steps 1..length are gs+1..gs+length; hold ratio denominator = all ref-lifted ones
  ref_lift_total = torch.stack([
    (cmd.box_pos_ref[int(gs[i]) + 1:int(gs[i]) + int(lengths[i]) + 1, 2] > z0_ref[i] + LIFT_REF).sum()
    for i in range(E)]).float()
  z0_box = (box.data.root_link_pos_w[:, 2] - u.scene.env_origins[:, 2]).clone()
  active = torch.zeros(E, dtype=torch.bool, device=dev)
  active[:n_real] = True
  for i, e in enumerate(eps):
    e.active = bool(active[i])
  steps = torch.zeros(E, dtype=torch.long, device=dev)
  scored = torch.zeros(E, device=dev)
  sums = {m: torch.zeros(E, device=dev) for m in R.METRICS + BOX_METRICS}
  fell_any = torch.zeros(E, dtype=torch.bool, device=dev)
  success = torch.zeros(E, dtype=torch.bool, device=dev)
  reason = [""] * E
  ref_lift_steps = torch.zeros(E, device=dev)
  hold_steps = torch.zeros(E, device=dev)
  lifted = torch.zeros(E, dtype=torch.bool, device=dev)
  dropped = torch.zeros(E, dtype=torch.bool, device=dev)
  placed = torch.zeros(E, dtype=torch.bool, device=dev)
  final = {k: torch.full((E,), float("nan"), device=dev) for k in ("pos", "ori", "speed", "vel_err", "ref_speed", "ref_dz")}
  timeout_bug = torch.zeros(E, dtype=torch.bool, device=dev)

  t0r = time.time()
  ctrl.reset(env, eps)
  torch.cuda.synchronize(dev)
  reset_s = time.time() - t0r
  act_s = env_s = 0.0
  n_steps = 0
  for _ in range(int(lengths[:n_real].max())):
    ref = SimpleNamespace(
      num_envs=cmd.num_envs, device=cmd.device, cfg=cmd.cfg,
      body_pos_w=cmd.body_pos_w.clone(), body_pos_relative_w=cmd.body_pos_relative_w.clone(),
      body_quat_relative_w=cmd.body_quat_relative_w.clone(), joint_vel=cmd.joint_vel.clone())
    bref_p = cmd.box_ref_pos_w.clone()
    bref_q = cmd.box_ref_quat_w.clone()
    bref_v = cmd.box_lin_vel_ref[cmd.time_steps].clone()
    guard.before()
    torch.cuda.synchronize(dev)
    t0 = time.time()
    targets = ctrl.act(env, obs)
    torch.cuda.synchronize(dev)
    t1 = time.time()
    guard.after()
    actions = R.targets_to_actions(env, targets.detach())
    with torch.no_grad():
      obs, _, dones, _ = env.step(actions)
    torch.cuda.synchronize(dev)
    act_s += t1 - t0
    env_s += time.time() - t1
    n_steps += 1
    if video is not None:
      video.capture(env, active & ~dones.bool())
    with torch.no_grad():
      ref.robot_body_pos_w = cmd.robot_body_pos_w
      ref.robot_body_quat_w = cmd.robot_body_quat_w
      ref.robot_joint_vel = cmd.robot_joint_vel
      dones = dones.bool()
      term = tm.terminated.bool()
      tout = tm.time_outs.bool()
      live = active & ~dones
      bp = box.data.root_link_pos_w
      bq = box.data.root_link_quat_w
      vals = {
        "mpkpe": compute_mpkpe(ref), "r_mpkpe": compute_root_relative_mpkpe(ref),
        "joint_vel_error": compute_joint_velocity_error(ref),
        "ee_pos_error": compute_ee_position_error(ref, ee_names),
        "ee_ori_error": compute_ee_orientation_error(ref, ee_names),
        "box_pos_error": torch.norm(bp - bref_p, dim=-1),
        "box_ori_error": box_ori_err(bq, bref_q),
      }
      for m in sums:
        sums[m] += torch.where(live, vals[m], 0.0)
      scored += live.float()
      steps += active.long()
      rlift = (bref_p[:, 2] - u.scene.env_origins[:, 2]) > z0_ref + LIFT_REF
      ref_lift_steps += (live & rlift).float()
      hold_steps += (live & rlift & (vals["box_pos_error"] < HOLD_TOL)).float()
      zb = bp[:, 2] - u.scene.env_origins[:, 2]
      lifted |= live & ((zb - z0_box) >= 0.5 * max_lift_ref)
      dropped |= live & lifted & rlift & (zb < bref_p[:, 2] - u.scene.env_origins[:, 2] - DROP_TOL)
      fell = active & term
      timeout_bug |= active & tout & ~term
      for i in fell.nonzero().flatten().tolist():
        reason[i] = "+".join(n for n in ("anchor_pos", "anchor_ori") if bool(tm.get_term(n)[i]))
      fell_any |= fell
      done_ok = active & ~dones & (steps >= lengths)
      if done_ok.any():
        bv = box.data.root_link_lin_vel_w
        sp = torch.norm(bv, dim=-1)
        verr = torch.norm(bv - bref_v, dim=-1)
        final["pos"] = torch.where(done_ok, vals["box_pos_error"], final["pos"])
        final["ori"] = torch.where(done_ok, vals["box_ori_error"], final["ori"])
        final["speed"] = torch.where(done_ok, sp, final["speed"])
        final["vel_err"] = torch.where(done_ok, verr, final["vel_err"])
        final["ref_speed"] = torch.where(done_ok, torch.norm(bref_v, dim=-1), final["ref_speed"])
        final["ref_dz"] = torch.where(done_ok, bref_p[:, 2] - u.scene.env_origins[:, 2] - z0_ref, final["ref_dz"])
        placed |= done_ok & (vals["box_pos_error"] < PLACE_POS) & (vals["box_ori_error"] < PLACE_ORI) \
          & (verr < PLACE_SPEED)
      success |= done_ok
      finished = active & (dones | (steps >= lengths))
      active &= ~finished
      for i in finished.nonzero().flatten().tolist():
        eps[i].active = False
    if not active.any():
      break
  if timeout_bug.any():
    raise RuntimeError(f"unexpected time-out in envs {timeout_bug.nonzero().flatten().tolist()}")
  recs = []
  for i in range(n_real):
    e = eps[i]
    n = float(scored[i])
    rec = {"clip": e.clip, "class": kind, "split": e.split, "start": e.start_frame, "length": e.length,
           "steps": int(steps[i]), "scored_steps": int(n), "success": bool(success[i]),
           "terminated": bool(fell_any[i]), "term_reason": reason[i], "seed": e.seed, "dr_hash": dr_hash[i],
           "dr": {**R.dr_values(env, i),
                  "box_mass": round(float(u.sim.model.body_mass[i, box.indexing.body_ids[0]]), 4),
                  "box_size": [round(2 * float(x), 4) for x in u.sim.model.geom_size[i, int(box.indexing.geom_ids[0])]]},
           "lifted": bool(lifted[i]), "dropped": bool(dropped[i]), "placed": bool(placed[i]),
           "hold_ratio": float(hold_steps[i] / ref_lift_total[i]) if ref_lift_total[i] > 0 else None,
           "task_success": bool(success[i] and lifted[i] and not dropped[i] and placed[i]),
           "final_box_pos_error": float(final["pos"][i]), "final_box_ori_error": float(final["ori"][i]),
           "final_box_speed": float(final["speed"][i]), "final_box_vel_error": float(final["vel_err"][i]),
           "ref_final_speed": float(final["ref_speed"][i]),
           "ref_ends_at_rest": bool(final["ref_speed"][i] < REST_SPEED and final["ref_dz"][i] < 0.03),
           "ref_max_lift": float(max_lift_ref[i])}
    for m in sums:
      rec[m] = float(sums[m][i] / n) if n > 0 else None
    if video is not None and i in video.rows:
      oc = ("task-success" if rec["task_success"] else
            ("success-noplace" if rec["success"] else f"fall{rec['steps'] / R.FPS:.1f}s"))
      rec["video"] = video.write(i, f"{video.tag}_{e.clip}_s{e.extra.get('seed_idx', 0)}_{oc}"
                                    f"_box{(rec['box_pos_error'] or float('nan')):.3f}.mp4")
    recs.append(rec)
  return recs, {"act_s": act_s, "env_s": env_s, "steps": n_steps, "reset_s": reset_s, "num_envs": E,
                "n_real": n_real}


def agg(recs):
  out = {"n": len(recs)}
  if not recs:
    return out
  mean = lambda xs: float(np.mean(xs)) if len(xs) else None  # noqa: E731
  for k in ("success", "terminated", "lifted", "dropped", "placed", "task_success"):
    out[k + "_rate"] = mean([float(r[k]) for r in recs])
  out["fall_rate"] = out.pop("terminated_rate")
  out["hold_ratio"] = mean([r["hold_ratio"] for r in recs if r["hold_ratio"] is not None])
  for m in R.METRICS + BOX_METRICS:
    out[m] = mean([r[m] for r in recs if r[m] is not None])
  out["final_box_pos_error_succ"] = mean([r["final_box_pos_error"] for r in recs if r["success"]])
  rest = [r for r in recs if r.get("ref_ends_at_rest")]
  out["n_ref_at_rest"] = len(rest)
  out["placed_rate_ref_at_rest"] = mean([float(r["placed"]) for r in rest])
  out["task_success_rate_ref_at_rest"] = mean([float(r["task_success"]) for r in rest])
  return out


def summarize(out_dir):
  out_dir = Path(out_dir)
  recs, metas = [], []
  for p in sorted(out_dir.glob("episodes*.jsonl")):
    recs += [json.loads(x) for x in open(p) if x.strip()]
  for p in sorted(out_dir.glob("meta*.json")):
    metas.append(json.load(open(p)))
  groups = {}
  for r in recs:
    gname = SETS[r.get("class", "box_or")][0]
    for key in (f"clip/{r['clip']}", f"group/{gname}/{r['split']}", f"group/{gname}/ALL"):
      groups.setdefault(key, []).append(r)
  s = {"protocol": metas[0].get("protocol", "box_or"), "arm": metas[0]["arm"], "params_sha256": metas[0]["params_sha256"],
       "harness": metas[0]["harness"], "n_records": len(recs),
       "n_expected": sum(m["n_episodes"] for m in metas),
       "complete": len(recs) == sum(m["n_episodes"] for m in metas) and all(m.get("finished") for m in metas),
       "act_ms_per_step": float(np.mean([m["timing"]["act_ms_per_step"] for m in metas])),
       "act_ms_per_env_step": float(np.mean([m["timing"]["act_ms_per_env_step"] for m in metas])),
       "ctrl_ms_per_step_incl_reset": float(np.mean([m["timing"].get("ctrl_ms_per_step_incl_reset", float("nan"))
                                                      for m in metas])),
       "gpu_mem": metas[0].get("gpu_mem", {}),
       "groups": {k: agg(v) for k, v in sorted(groups.items())}}
  (out_dir / "summary.json").write_text(json.dumps(s, indent=1))
  return s


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  ap.add_argument("--arm")
  ap.add_argument("--params", default=None)
  ap.add_argument("--clips", default="BOX-OR-DEV", help="BOX-OR[-DEV|-HELD], BOX-S[-DEV|-HELD] or names")
  ap.add_argument("--seeds", type=int, default=2)
  ap.add_argument("--num-envs", type=int, default=128)
  ap.add_argument("--max-episodes", type=int, default=0)
  ap.add_argument("--shard", default="0/1")
  ap.add_argument("--task", default=R.DEFAULT_TASK)
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--out", default=None)
  ap.add_argument("--summarize", default=None)
  ap.add_argument("--video", type=int, default=0)
  ap.add_argument("--video-tag", default=None)
  a = ap.parse_args()
  if a.summarize:
    s = summarize(a.summarize)
    for k, v in s["groups"].items():
      if k.startswith("group/"):
        print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()})
    return
  kind = infer_set(a.clips)
  meta_c = load_box_clips(kind)
  names = select(a.clips, meta_c)
  held = [n for n in names if meta_c["clips"][n]["split"] == "HELD"]
  if held and os.environ.get("HUM_EVAL_OFFICIAL") != "1":
    raise PermissionError("BOX HELD (held-out) clips require HUM_EVAL_OFFICIAL=1")
  eps_all = []
  for n in names:
    for s in range(a.seeds):
      eps_all.append({"clip": n, "start": 0, "length": meta_c["clips"][n]["frames"] - R.END_MARGIN,
                      "seed": R.episode_seed(f"box{s}", n, 0), "seed_idx": s})
  if a.max_episodes:
    eps_all = eps_all[:a.max_episodes]
  k_sh, n_sh = (int(x) for x in a.shard.split("/"))
  eps_all = eps_all[k_sh::n_sh]
  print(f"[box] {len(names)} clips, {len(eps_all)} episodes (shard {a.shard})")
  out_dir = Path(a.out or HUM / "eval/results/scratch" / ("box_" + datetime.datetime.now().strftime("%m%d_%H%M%S")))
  out_dir.mkdir(parents=True, exist_ok=True)
  tag = f"_s{k_sh}of{n_sh}"
  ep_path = out_dir / f"episodes{tag}.jsonl"
  if ep_path.exists():
    ep_path.unlink()
  Cls, arm_path = R.load_arm(a.arm)
  params = R.load_params(a.params)
  torch.cuda.set_device(a.device)
  files = [str(HUM / meta_c["clips"][n]["file"]) for n in names]
  offsets, acc = {}, 0
  for n in names:
    offsets[n] = acc
    acc += meta_c["clips"][n]["frames"]
  E = min(a.num_envs, max(1, len(eps_all)))
  env = build_box_env(a.task, files, E, a.device, kind)
  resetter = BoxFrameResetter(env)
  guard = R.IntegrityGuard(env)
  ee_names = R.ee_body_names()
  term_fp = R.term_cfg_fingerprint(env)
  ctrl = Cls(params=params, device=a.device)
  if hasattr(ctrl, "setup"):
    ctrl.setup(env)
  meta = {"arm": a.arm, "arm_file": arm_path, "arm_sha256": R.sha256_file(arm_path), "params": a.params,
          "params_sha256": R.sha256_file(a.params) if a.params else None, "harness": box_fingerprint(),
          "term_cfg": term_fp, "task": a.task, "protocol": kind, "clips": a.clips, "seeds": a.seeds,
          "shard": a.shard, "num_envs": E, "n_episodes": len(eps_all), "device": a.device,
          "gpu": torch.cuda.get_device_name(a.device), "host": socket.gethostname(), "cmdline": " ".join(sys.argv),
          "started": datetime.datetime.now().isoformat(timespec="seconds"), "joint_names": joint_names(env),
          "finished": False}
  meta_path = out_dir / f"meta{tag}.json"
  meta_path.write_text(json.dumps(meta, indent=1))
  tot = {"act_s": 0.0, "steps": 0, "env_steps": 0, "env_s": 0.0, "reset_s": 0.0}
  order = sorted(range(len(eps_all)), key=lambda i: -eps_all[i]["length"])
  t_start = time.time()
  for b0 in range(0, len(order), E):
    idx = order[b0:b0 + E]
    n_real = len(idx)
    eps = []
    for j in range(E):
      w = eps_all[idx[j % n_real]]
      c = meta_c["clips"][w["clip"]]
      ex = {"seed_idx": w["seed_idx"], "task": SETS[kind][0]}
      if kind == "box_s":
        ex["box_size"] = list(c["box_size"])
      eps.append(EpisodeSpec(clip=w["clip"], cls=kind, split=c["split"], start_frame=0, length=w["length"],
                             global_start=offsets[w["clip"]], seed=w["seed"], env_id=j, extra=ex))
    video = None
    if a.video and b0 == 0:
      (out_dir / "videos").mkdir(exist_ok=True)
      video = BoxVideo(env, list(range(min(a.video, n_real))), out_dir / "videos",
                       a.video_tag or Path(a.arm.split(":")[0]).stem)
    recs, timing = run_batch(env, ctrl, eps, resetter, guard, ee_names, n_real, video, kind)
    if R.term_cfg_fingerprint(env) != term_fp:
      raise RuntimeError("INTEGRITY VIOLATION: termination config changed")
    with open(ep_path, "a") as f:
      for r in recs:
        f.write(json.dumps(r) + "\n")
    tot["act_s"] += timing["act_s"]
    tot["env_s"] += timing["env_s"]
    tot["steps"] += timing["steps"]
    tot["env_steps"] += timing["steps"] * n_real
    tot["reset_s"] += timing["reset_s"]
    print(f"[box] {min(b0 + E, len(order))}/{len(order)} episodes, task success "
          f"{np.mean([r['task_success'] for r in recs]):.3f}, robot success {np.mean([r['success'] for r in recs]):.3f},"
          f" act {1000 * timing['act_s'] / max(timing['steps'], 1):.1f} ms/step, elapsed {time.time() - t_start:.0f}s",
          flush=True)
  meta["finished"] = True
  meta["ended"] = datetime.datetime.now().isoformat(timespec="seconds")
  meta["timing"] = {"act_ms_per_step": 1000 * tot["act_s"] / max(tot["steps"], 1),
                    "act_ms_per_env_step": 1000 * tot["act_s"] / max(tot["env_steps"], 1),
                    "env_ms_per_step": 1000 * tot["env_s"] / max(tot["steps"], 1),
                    "ctrl_reset_s_total": tot["reset_s"],
                    "ctrl_ms_per_step_incl_reset": 1000 * (tot["act_s"] + tot["reset_s"]) / max(tot["steps"], 1),
                    "wall_s": time.time() - t_start}
  meta["gpu_mem"] = R.gpu_mem_mb(a.device)
  meta_path.write_text(json.dumps(meta, indent=1))
  if n_sh == 1:
    s = summarize(out_dir)
    for k, v in s["groups"].items():
      if k.startswith("group/"):
        print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()})
  env.close()


if __name__ == "__main__":
  main()
