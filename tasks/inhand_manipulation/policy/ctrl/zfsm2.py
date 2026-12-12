"""xa_zrot controller ZFsm2: event-driven FSM over contact states, per-finger swing phases, closure-guarded removal,
1 or 2 fingers in the air (scheduled on m*g/mu).  No NN, no MPC, no online optimisation.  Reads privileged sim state.

Per finger:  PRESSED -> (REMOVE guard) -> LIFT -> (tip off the surface) -> TRANSFER -> (tip above the landing azimuth) -> DESCEND
             -> (contact force >= f_land: ADD) -> PRESSED.   Timeouts on LIFT / TRANSFER / DESCEND.
Per object:  CATCH (start contacts squeeze) -> SETTLE(4) recorded -> regrasp (index, middle, ring, thumb, one at a time, to the
             staggered spread grasp of v0) -> gait.
Gait REMOVE guard for the most trailing pressed finger f (u_f <= -stroke/2; u = azimuth offset from HOME along the rotation):
             dwell since f landed >= T_dw, fingers in the air < max_air, object not sagging, and the pressed set without f still closes
             the plane: largest angular gap between their contact azimuths <= pi + gap_tol.
max_air = 2 if m g / mu < w2 else 1 (pairs mode).  Pairs mode: the regrasp ends pair-aligned (index+ring at -stroke/2, middle+thumb at 0),
             and an opposite pair (index-ring, middle-thumb) is removed together when its trailing member is due and the other, antipodal
             pair alone still closes the plane (2-finger rotate state); both land at the leading end.  Walk: one finger at a time; the
             removed finger is the most trailing one whose removal keeps closure.  Speed bound: walk omega <= stroke / (3 t_swing),
             pairs omega <= stroke / t_swing.
Forces:      balanced in-plane normal squeeze over the pressed set (landing fingers have full balance weight, only their preload ramps),
             preload n_base + n_w m g / mu (cap n_max); while fingers are in the air the pressed ones get boost and at least
             k_sup m g / (mu n_pressed) (friction support).  Weight share w_ff along the object axis.  J^T f feed-forward on a joint-space anchor."""
import math
import torch
from ctrl.hand import Hand, qrot
from ctrl.spec import Spec

G = 9.81
I_, M_, R_, T_ = 0, 1, 2, 3
HOME = (math.pi, 0.5 * math.pi, 0., -0.5 * math.pi)
PARTNER = (R_, T_, I_, M_)
RG_ORDER = (I_, M_, R_, T_)
RG_PHASE = {R_: -0.5, M_: -1 / 6, I_: 1 / 6, T_: 0.5}
PAIR_PHASE = {R_: -0.5, I_: -0.5, M_: 0., T_: 0.}     # pairs mode: every regrasp step keeps planar closure (checked for the pdr start grasp)
PRESSED, LIFT, TRANSFER, DESCEND = 0, 1, 2, 3
TWO_PI = 2 * math.pi


def wrap(x): return torch.remainder(x + math.pi, TWO_PI) - math.pi


def smooth(x):
    x = x.clamp(0, 1); return x * x * (3 - 2 * x)


def yaw_of(q):
    return torch.atan2(2 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]), 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))


def max_gap(az, mask):
    """largest angular gap (rad) between the azimuths az (n,F) selected by mask (n,F); 2 pi if fewer than 2 are selected."""
    a = torch.where(mask, torch.remainder(az, TWO_PI), torch.full_like(az, 1e3))
    s, _ = a.sort(-1); k = mask.sum(-1)
    d = s[:, 1:] - s[:, :-1]
    valid = torch.arange(az.shape[1] - 1, device=az.device)[None] < (k - 1)[:, None]
    inner = torch.where(valid, d, torch.zeros_like(d)).amax(-1)
    last = s.gather(1, (k - 1).clamp(min=0)[:, None]).squeeze(1)
    g = torch.maximum(inner, s[:, 0] + TWO_PI - last)
    return torch.where(k >= 2, g, torch.full_like(g, TWO_PI))


class ZFsm2:
    SPEC = Spec([
        ('omega', 0.05, 2.0, 0.9),         # rad/s, virtual frame rate while carrying
        ('stroke', 0.3, 1.4, 1.0),         # rad
        ('d_az', 0.04, 0.4, 0.15),         # rad/step, TRANSFER rate of the desired azimuth
        ('clear', 0.002, 0.015, 0.006), ('dive', 0.0, 0.008, 0.003),
        ('g_lift', 0.1, 1.0, 0.5), ('T_lift', 1., 8., 3.),     # LIFT ends when gap >= g_lift * clear (or timeout)
        ('tol_az', 0.02, 0.4, 0.12), ('T_tr', 3., 30., 14.),   # TRANSFER ends when |az_tip - az_land| < tol_az (or timeout)
        ('T_desc', 1., 10., 4.),           # DESCEND timeout
        ('f_land', 0.05, 2., 0.3),
        ('T_dw', 0., 20., 1.), ('T_rd', 0., 20., 3.), ('T_ramp', 1., 10., 2.), ('start', 1., 30., 5.),
        ('lead_max', 0.02, 0.6, 0.3), ('lim', 0.0, 0.4, 0.15),
        ('h_gain', 0., 1., 0.), ('h_land', -0.008, 0.014, 0.004),
        ('n_base', 0.2, 3., 1.0), ('n_w', 0., 3., 1.3), ('n_max', 1.5, 8., 4.5), ('boost', 1., 2.5, 1.5),
        ('k_sup', 0., 3., 1.2),            # friction support while fingers are in the air
        ('w2', 0., 12., 0.),               # N: 2 fingers may be in the air if m g / mu < w2
        ('gap_tol', 0., 0.6, 0.15),        # rad, closure margin of the REMOVE guard
        ('w_ff', 0., 1.5, 0.25), ('kc', 0., 1.5, 0.6), ('kz', 0., 1.5, 0.1),
        ('dz_ref', -0.01, 0.01, 0.), ('dz_lift', 0.002, 0.03, 0.012),
        ('k_null', 0., 0.3, 0.1), ('g_ik', 0.2, 1., 0.8), ('v_max', 0.004, 0.016, 0.01),
        ('daz_i', -0.6, 0.6, 0.), ('daz_m', -0.6, 0.6, 0.), ('daz_r', -0.6, 0.6, 0.), ('daz_t', -0.6, 0.6, 0.),
    ])
    DIM = SPEC.DIM

    def __init__(self, fx, priv, theta=None):
        self.fx = fx; self.priv = priv; d = self.d = priv.device; n = self.n = priv.n
        self.hand = Hand(fx['hand_urdf'], priv.dof_names, priv.body_names, d)
        self.p = p = self.SPEC.decode(theta, n, d); self.dt = priv.dt
        self.R = float(fx['radius']); self.sgn = -1. if sum(fx['target_axis']) < 0 else 1.
        nd = len(priv.dof_names); self.lo = priv.lower.reshape(-1, nd)[:1]; self.hi = priv.upper.reshape(-1, nd)[:1]
        self.home = torch.tensor(HOME, device=d)[None] + torch.stack([p['daz_i'], p['daz_m'], p['daz_r'], p['daz_t']], 1)
        self.rg_order = torch.tensor(RG_ORDER, device=d); self.partner = torch.tensor(PARTNER, device=d)
        m = priv.mass; mu = priv.mu
        self.max_air = 1 + (m * G / mu < p['w2']).long()
        u_walk = torch.stack([p['stroke'] * RG_PHASE[f] for f in range(4)], 1)
        u_pair = torch.stack([p['stroke'] * PAIR_PHASE[f] for f in range(4)], 1)      # (index, ring) trailing pair, (middle, thumb) at 0
        self.u_rg = torch.where((self.max_air >= 2)[:, None], u_pair, u_walk)
        self.ar = torch.arange(n, device=d)
        self.eye3 = torch.eye(3, device=d); self.eye4 = torch.eye(4, device=d); self.zup = torch.tensor([0., 0., 1.], device=d)
        self.init = False

    def setup(self, obs):
        n, d, p = self.n, self.d, self.p
        self.a = obs['q'].clone(); self.q_ref = obs['q'].clone()
        c = obs['obj_pos']; self.c_ref = c.clone()
        self.th_v = torch.zeros(n, device=d); self.th_obj = torch.zeros(n, device=d); self.y_prev = yaw_of(obs['obj_quat'])
        self.ph = torch.zeros(n, 4, dtype=torch.long, device=d); self.s = torch.zeros(n, 4, device=d)
        self.since = torch.full((n, 4), 99., device=d); self.dwell = torch.zeros(n, device=d)
        self.az1 = torch.zeros(n, 4, device=d); self.az_tr0 = torch.zeros(n, 4, device=d); self.trk = torch.zeros(n, 4, dtype=torch.bool, device=d)
        self.cnt = torch.zeros(n, dtype=torch.long, device=d); self.n_rm = torch.zeros(n, dtype=torch.long, device=d)
        rel = self.hand.tips(obs) - c[:, None]
        self.psi = torch.atan2(rel[..., 1], rel[..., 0]); self.hf = rel[..., 2].clone()
        self.caught = torch.zeros(n, dtype=torch.bool, device=d)
        self.n_adv = torch.zeros(n, device=d); self.n_past = torch.zeros(n, device=d); self.n_to = torch.zeros(n, device=d)
        self.n_two = torch.zeros(n, device=d)
        self.init = True

    def act(self, obs, step):
        if not self.init: self.setup(obs)
        p = self.p; h = self.hand; n = self.n; ar = self.ar; dt = self.dt; d = self.d
        c = obs['obj_pos']; tips = h.tips(obs); rel = tips - c[:, None]
        az = torch.atan2(rel[..., 1], rel[..., 0])
        y = yaw_of(obs['obj_quat']); self.th_obj = self.th_obj + wrap(y - self.y_prev); self.y_prev = y
        cf = h.cforce(obs).norm(dim=-1)
        S = p['stroke']; half = 0.5 * S
        K = torch.stack([p['kc'], p['kc'], p['kz']], 1)
        ta, Ja = h.fk(obs, self.a); rel_a = ta - c[:, None]; az_a = torch.atan2(rel_a[..., 1], rel_a[..., 0])
        rho = self.R + h.r[None]
        gap = rel[..., :2].norm(dim=-1) - rho
        # ---------------- CATCH -> SETTLE(4)
        sett = (~self.caught) & (step >= p['start'])
        if sett.any():
            self.c_ref[sett] = c[sett]; self.c_ref[sett, 2] -= p['dz_ref'][sett]
            cv = self.c_ref + K * (self.c_ref - c)
            self.psi[sett] = az_a[sett] - self.th_v[sett, None]; self.hf[sett] = (ta[..., 2] - cv[:, 2:3])[sett]; self.caught |= sett
        cv = self.c_ref + K * (self.c_ref - c)
        gait = self.cnt >= 4
        ph = self.ph; s = self.s
        # ---------------- swing phase events
        to_tr = (ph == LIFT) & ((gap >= p['g_lift'][:, None] * p['clear'][:, None]) | (s >= p['T_lift'][:, None]))
        to_de = (ph == TRANSFER) & ((wrap(az - self.az1).abs() < p['tol_az'][:, None]) | (s >= p['T_tr'][:, None]))
        land = (ph == DESCEND) & ((cf >= p['f_land'][:, None]) | (s >= p['T_desc'][:, None]))
        self.n_to += (land & (cf < p['f_land'][:, None])).float().sum(1)
        if land.any():
            self.psi = torch.where(land, az_a - self.th_v[:, None], self.psi)
            self.hf = torch.where(land, self.hf + p['h_gain'][:, None] * (p['h_land'][:, None] - self.hf), self.hf)
            self.since = torch.where(land, torch.zeros_like(self.since), self.since)
            self.cnt = self.cnt + land.long().sum(1); self.dwell = torch.where(land.any(1), torch.zeros_like(self.dwell), self.dwell)
            gait = self.cnt >= 4
        self.az_tr0 = torch.where(to_tr, az_a, self.az_tr0)
        nph = torch.where(to_tr, torch.full_like(ph, TRANSFER), ph); nph = torch.where(to_de, torch.full_like(ph, DESCEND), nph)
        nph = torch.where(land, torch.full_like(ph, PRESSED), nph)
        s = torch.where(nph != ph, torch.zeros_like(s), s); ph = nph
        pressed = ph == PRESSED; n_air = (~pressed).sum(1)
        u = wrap(self.psi + self.th_v[:, None] - self.home)
        # ---------------- REMOVE
        cand = pressed & (self.since >= p['T_dw'][:, None])
        pairs = self.max_air >= 2
        # set removed together with f: f alone (walk) or f + its opposite partner (pairs)
        eye = torch.eye(4, dtype=torch.bool, device=d)
        grp = eye[None].expand(n, -1, -1).clone()                                   # (n, f, g): g removed with f
        grp[:, torch.arange(4, device=d), self.partner] |= pairs[:, None]
        ok_grp = (cand[:, None, :] | ~grp).all(-1)                                  # every member pressed and past its dwell
        rest = pressed[:, None, :] & ~grp                                           # (n, f, g)
        closed_f = max_gap(az[:, None, :].expand(-1, 4, -1).reshape(-1, 4), rest.reshape(-1, 4)).reshape(n, 4) <= math.pi + p['gap_tol'][:, None]
        due_f = cand & ok_grp & closed_f & (u <= -half[:, None] + 0.02) & ((n_air == 0) | ~pairs)[:, None]
        nxt_g = torch.where(due_f, u, torch.full_like(u, 9.)).argmin(1)
        nxt_r = self.rg_order[self.n_rm.clamp(max=3)]
        nxt = torch.where(gait, nxt_g, nxt_r)
        due_g = due_f[ar, nxt] & (n_air < self.max_air)
        due_r = (self.n_rm < 4) & (n_air == 0) & (self.dwell >= p['T_rd']) & (self.n_rm == self.cnt)
        ok_h = c[:, 2] >= self.c_ref[:, 2] - p['dz_lift']
        start = torch.where(gait, due_g, due_r) & ok_h & self.caught & (step >= p['start'])
        if start.any():
            rm = torch.where(gait[:, None], grp[ar, nxt], eye[nxt]) & start[:, None]   # (n, F) fingers removed now
            ph = torch.where(rm, torch.full_like(ph, LIFT), ph); s = torch.where(rm, torch.zeros_like(s), s)
            self.n_rm = self.n_rm + (start & ~gait).long()
            # landing target: regrasp -> staggered grasp (walk) / pair-aligned grasp (pairs); gait -> leading end of the range
            u_land = torch.where(gait[:, None], half[:, None].expand(-1, 4), self.u_rg)
            self.az1 = torch.where(rm, self.home + u_land, self.az1)
            pressed = ph == PRESSED; n_air = (~pressed).sum(1)
        self.ph = ph
        # ---------------- ROTATE: carry the virtual frame
        past = ((u < -half[:, None] - p['lim'][:, None]) & pressed).any(1)
        lead = self.sgn * (self.th_v - self.th_obj)
        adv = gait & (step >= p['start']) & (lead < p['lead_max']) & ~past
        self.th_v = self.th_v + self.sgn * p['omega'] * dt * adv.float()
        self.n_adv += adv.float(); self.n_past += (gait & past).float(); self.n_two += (n_air >= 2).float()
        # ---------------- desired tip points
        ang = self.psi + self.th_v[:, None]
        des = torch.stack([cv[:, :1] + rho * torch.cos(ang), cv[:, 1:2] + rho * torch.sin(ang), cv[:, 2:3] + self.hf], -1)
        tot = wrap(self.az1 - self.az_tr0)
        prog = torch.where(ph == TRANSFER, 1 - (wrap(self.az1 - az_a).abs() / tot.abs().clamp(min=1e-3)).clamp(0, 1),
                           (ph == DESCEND).float())
        az_tr = torch.where(wrap(self.az1 - az_a).abs() <= p['d_az'][:, None], self.az1, az_a + torch.sign(wrap(self.az1 - az_a)) * p['d_az'][:, None])
        az_sw = torch.where(ph == LIFT, az_a, torch.where(ph == TRANSFER, az_tr, self.az1))
        r_sw = rho + torch.where(ph == DESCEND, -p['dive'][:, None], p['clear'][:, None].expand(-1, 4))
        h_sw = cv[:, 2:3] + self.hf + p['h_gain'][:, None] * (p['h_land'][:, None] - self.hf) * prog
        sw = torch.stack([c[:, :1] + r_sw * torch.cos(az_sw), c[:, 1:2] + r_sw * torch.sin(az_sw), h_sw], -1)
        des = torch.where(pressed[..., None], des, sw)
        # ---------------- contact forces
        m = self.priv.mass; mu = self.priv.mu
        axis = qrot(obs['obj_quat'], self.zup[None]); axis = torch.where(axis[:, 2:3] < 0, -axis, axis)
        radv = rel - (rel * axis[:, None]).sum(-1, keepdim=True) * axis[:, None]
        nh = radv / radv.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        pf_ = pressed.float(); n_p = pf_.sum(1).clamp(min=1)
        nb = (p['n_base'] + p['n_w'] * m * G / mu).clamp(max=p['n_max'])
        air = (n_air > 0)[:, None]
        nb_air = torch.maximum(nb * p['boost'], p['k_sup'] * m * G / (mu * n_p))
        n0 = torch.where(air, nb_air[:, None], nb[:, None]) * pf_ * smooth((self.since + 1) / p['T_ramp'][:, None])
        n0 = torch.minimum(n0, p['n_max'][:, None])
        A = nh[..., :2]; W = pf_ + 1e-3
        M2 = (A * W[..., None]).transpose(1, 2) @ A + 1e-4 * self.eye3[:2, :2]
        lam = torch.linalg.solve(M2, (A * n0[..., None]).sum(1)[..., None]).squeeze(-1)
        Nn = (n0 - W * (A @ lam[..., None]).squeeze(-1)).clamp(min=0) * pf_
        Nn = torch.where((n_p <= 2)[:, None], n0, Nn)      # 2-finger state: no exact in-plane balance (friction takes the rest), keep the squeeze
        Nn = torch.minimum(Nn, p['n_max'][:, None])
        fz = p['w_ff'][:, None] * (m * G)[:, None] * Nn / Nn.sum(1, keepdim=True).clamp(min=1e-6)
        f = -Nn[..., None] * nh + fz[..., None] * axis[:, None]
        Jc = h.jac(obs, tips - h.r[None, :, None] * nh)
        tau = (Jc.transpose(-1, -2) @ f[..., None]).squeeze(-1)
        # ---------------- anchors
        e = des - ta; e = e * (p['v_max'][:, None, None] / e.norm(dim=-1, keepdim=True).clamp(min=1e-9)).clamp(max=1)
        Jt = Ja.transpose(-1, -2)
        Jp = Jt @ torch.linalg.inv(Ja @ Jt + 2e-5 * self.eye3)
        af = self.a[:, h.dofs]; qf = obs['q'][:, h.dofs]
        da = p['g_ik'][:, None, None] * (Jp @ e[..., None]).squeeze(-1) \
            + ((self.eye4 - Jp @ Ja) @ (p['k_null'][:, None, None] * (self.q_ref[:, h.dofs] - af))[..., None]).squeeze(-1)
        af = torch.maximum(torch.minimum(af + da, qf + 0.35), qf - 0.35)
        self.a[:, h.dofs.reshape(-1)] = af.reshape(n, -1); self.a = torch.maximum(torch.minimum(self.a, self.hi), self.lo)
        tgt = self.a.clone(); idx = h.dofs.reshape(-1)
        tgt[:, idx] = tgt[:, idx] + (tau / self.priv.kp[:, h.dofs]).reshape(n, -1)
        tgt = torch.maximum(torch.minimum(tgt, self.hi), self.lo)
        # ---------------- clocks / debug
        self.s = s + 1; self.since = self.since + 1; self.dwell = self.dwell + (n_air == 0).float()
        fsw = (~pressed).float().argmax(1)
        self.dbg = dict(swing=n_air > 0, f_sw=fsw, cnt=self.cnt.clone(), N=Nn, cf=cf, u=u, lead=lead, adv=adv, past=past, ph=ph.clone(),
                        gap=gap, hz=rel[..., 2], err=(des - tips).norm(dim=-1), az=az,
                        des_az=torch.atan2(des[..., 1] - c[:, 1:2], des[..., 0] - c[:, 0:1]),
                        des_r=(des[..., :2] - c[:, None, :2]).norm(dim=-1) - rho, des_h=des[..., 2] - c[:, 2:3])
        return (24 * (tgt - obs['tgt'])).clamp(-1, 1)
