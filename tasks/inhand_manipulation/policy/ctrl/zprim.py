"""ZPrim = ZGen (the zrot carry/return gait on the tip-centre offset surface of the object's convex hull)
+ three generic changes for non-circular sections.  The controller reads only privileged state + fx['hull_v'] (object-frame hull vertices);
no shape names.  On a circle every addition is exactly zero / inactive, i.e. ZPrim = ZGen = ZFsm2.
 1. TANGENTIAL FEED-FORWARD (k_tff, mu_tff, k_drive).  On a polygon the squeeze normals have a moment about the axis, N_i t_i (t_i = offset of
    contact i from its face's foot point); ZGen balances only their in-plane force.  When the trailing finger lifts, the remaining normals'
    net moment turns the object back (box trace: 0.35 rad springback in 3 steps -> LEAD deadlock).  Here horizontal tangential
    forces T_i along each contact's horizontal tangent cancel k_tff x (the normals' moment about the vertical through the CoM, and their
    in-plane force residual), plus a drive moment k_drive * lead in the rotation direction: weighted least norm (weights N_i), each
    |T_i| <= mu_tff mu N_i.  Circle: moment 0, residual 0 -> T = 0.
 2. FRAME REBASE (T_rb).  If the gait is blocked by LEAD (object behind the virtual frame by >= lead_max) for T_rb steps, the virtual frame
    is rebased to the measured rotation (theta_v <- theta_obj, psi += delta: every pressed target unchanged, u unchanged, lead 0) instead
    of waiting forever: on a polygon the ray-cast targets give no drag once the object has sprung back.
 3. CORNER-AWARE LANDING (a_corner, w_land).  Section corners = vertices of the hull's top-view polygon whose turning angle >= 20 deg
    (box, pyramid, prism edges; a 96-gon cylinder or an icosphere has none).  While a finger is in the air its landing azimuth is the
    nominal one (HOME + u_land) shifted by the smallest |delta| <= w_land that keeps it >= a_corner from every corner of the object's
    current orientation (else the shift with the largest clearance).  Applies to regrasp and gait landings."""
import math
import torch
from ctrl.spec import Spec
from ctrl.zfsm2 import ZFsm2, wrap, smooth, max_gap, G, PRESSED, LIFT, TRANSFER, DESCEND
from ctrl.zgen import ZGen, q2m_xyzw, gfo
from ctrl.zsph2 import rotvec_xyzw

EXTRA = [
    ('k_tff', 0., 1.5, 1.0), ('mu_tff', 0.1, 1.0, 0.5), ('k_drive', 0., 0.05, 0.0),
    ('T_rb', 1., 60., 12.), ('a_corner', 0., 0.6, 0.25), ('w_land', 0., 0.6, 0.0),
    ('z_safe', 0.60, 0.66, 0.632), ('lift_T', 1., 60., 15.),
    ('k_lc', 0., 4., 0.0),
]


def corner_dirs(V, min_turn=math.radians(20.)):
    """object-frame unit horizontal directions (K,3) of the top-view hull polygon's sharp corners."""
    import numpy as np
    from scipy.spatial import ConvexHull
    P = np.asarray(V, dtype=np.float64)[:, :2]
    P = P[np.linalg.norm(P, axis=1) > 1e-4]
    if len(P) < 3: return np.zeros((0, 3))
    H = ConvexHull(P); idx = list(H.vertices)                                 # counter-clockwise
    Q = P[idx]; K = len(Q); out = []
    for i in range(K):
        a, b, c = Q[i - 1], Q[i], Q[(i + 1) % K]
        u, v = b - a, c - b
        turn = math.atan2(u[0] * v[1] - u[1] * v[0], float(u @ v))
        if turn >= min_turn:
            r = b / np.linalg.norm(b); out.append([r[0], r[1], 0.])
    return np.asarray(out, dtype=np.float64).reshape(-1, 3)


# Widened search bounds.
WIDEN = dict(v_max=(0.004, 0.024), f_land=(0.02, 2.0))
_BASE = [(k, *WIDEN.get(k, (lo, hi)), ZFsm2.SPEC.default[k]) for k, lo, hi in zip(ZFsm2.SPEC.names, ZFsm2.SPEC.lo.tolist(), ZFsm2.SPEC.hi.tolist())]


class ZPrim(ZGen):
    SPEC = Spec(_BASE + EXTRA)
    DIM = SPEC.DIM
    NA_LAND = 13

    def __init__(self, fx, priv, theta=None):
        super().__init__(fx, priv, theta)
        self.cdir = torch.as_tensor(corner_dirs(fx['hull_v']), dtype=torch.float32, device=self.d)     # (Kc,3)
        self.n_lb = torch.zeros(self.n, device=self.d); self.n_rb = torch.zeros(self.n, device=self.d)
        self.az_nom = torch.zeros(self.n, 4, device=self.d)
        self.z_set = torch.zeros(self.n, device=self.d); self.t_set = torch.zeros(self.n, device=self.d)

    def setup(self, obs):
        super().setup(obs)
        # Anchors start at the COMMANDED joint targets (bumpless start): with pre-squeeze fixtures (joint_targets inside the
        # object) the squeeze of the reset is kept instead of being released in the first steps; targets = positions -> ~ unchanged.
        self.a = obs['tgt'].clone()

    def land_az(self, Rm, az_nom):
        """corner-aware landing azimuth (n,4) from the nominal one."""
        p = self.p
        if self.cdir.shape[0] == 0: return az_nom
        cw = Rm @ self.cdir.T                                                  # (n,3,Kc)
        azc = torch.atan2(cw[:, 1], cw[:, 0])                                  # (n,Kc)
        k = torch.linspace(-1., 1., self.NA_LAND, device=self.d)
        k = k[torch.argsort(k.abs(), stable=True)]                             # 0, -1/6, +1/6, ...
        cand = az_nom[..., None] + p['w_land'][:, None, None] * k[None, None]  # (n,4,A)
        clr = wrap(cand[..., None] - azc[:, None, None, :]).abs().amin(-1)      # (n,4,A)
        ok = clr >= p['a_corner'][:, None, None]
        first_ok = torch.where(ok.any(-1), ok.float().argmax(-1), clr.argmax(-1))
        return cand.gather(-1, first_ok[..., None]).squeeze(-1)

    def act(self, obs, step):
        if not self.init:
            self.setup(obs); self.az_nom = self.az1.clone()
        p = self.p; h = self.hand; n = self.n; ar = self.ar; dt = self.dt; d = self.d
        c = obs['obj_pos']; Rm = q2m_xyzw(obs['obj_quat']); tips = h.tips(obs); rel = tips - c[:, None]
        az = torch.atan2(rel[..., 1], rel[..., 0])
        qn = obs['obj_quat']; rv = rotvec_xyzw(self.q_prev, qn)
        self.th_obj = self.th_obj + rv[:, 2]; self.q_prev = qn.clone()
        cf = h.cforce(obs).norm(dim=-1)
        S = p['stroke']; half = 0.5 * S
        K = torch.stack([p['kc'], p['kc'], p['kz']], 1)
        ta, Ja = h.fk(obs, self.a); rel_a = ta - c[:, None]; az_a = torch.atan2(rel_a[..., 1], rel_a[..., 0])
        r_t = h.r[None]
        gap, nh = self.geo(Rm, c, tips)
        rho_fb = self.rho_fb
        # ---------------- CATCH -> SETTLE(4)
        sett = (~self.caught) & (step >= p['start'])
        if sett.any():
            self.c_ref[sett] = c[sett]; self.c_ref[sett, 2] -= p['dz_ref'][sett]
            self.z_set[sett] = self.c_ref[sett, 2]; self.t_set[sett] = float(step)
            cv = self.c_ref + K * (self.c_ref - c)
            self.psi[sett] = (az_a - self.th_v[:, None])[sett]; self.hf[sett] = (ta[..., 2] - cv[:, 2:3])[sett]; self.caught |= sett
        # LIFT: after the catch the reference centre rises from the settled height to max(settled, z_safe) (smoothstep over
        # lift_T steps): objects that slid low in the catch get their drop margin back; the fingers carry the object up (hf fixed).
        lz = self.z_set + (p['z_safe'] - self.z_set).clamp(min=0) * smooth((step - self.t_set) / p['lift_T'])
        self.c_ref[:, 2] = torch.where(self.caught, lz, self.c_ref[:, 2])
        cv = self.c_ref + K * (self.c_ref - c)
        h_rel = cv[:, 2:3] + self.hf - c[:, 2:3]
        gait = self.cnt >= 4
        ph = self.ph; s = self.s
        # ---------------- landing azimuth of fingers in the air: corner-aware, re-evaluated every step
        air0 = ph != PRESSED
        if air0.any():
            self.az1 = torch.where(air0, self.land_az(Rm, self.az_nom), self.az1)
        # ---------------- swing phase events
        P1, N1, _ = self.cast(Rm, c, h_rel, self.az1, rho_fb)
        T1 = P1 + p['clear'][:, None, None] * N1 - c[:, None]
        az_T1 = torch.atan2(T1[..., 1], T1[..., 0])
        clr = p['clear'][:, None] + self.clr_x
        to_tr = (ph == LIFT) & ((gap >= p['g_lift'][:, None] * clr) | (s >= p['T_lift'][:, None]))
        to_de = (ph == TRANSFER) & ((wrap(az - az_T1).abs() < p['tol_az'][:, None]) | (s >= p['T_tr'][:, None]))
        land = (ph == DESCEND) & ((cf >= p['f_land'][:, None]) | (s >= p['T_desc'][:, None]))
        self.n_to += (land & (cf < p['f_land'][:, None])).float().sum(1)
        if land.any():
            self.psi = torch.where(land, az_a - self.th_v[:, None], self.psi)
            self.since = torch.where(land, torch.zeros_like(self.since), self.since)
            self.cnt = self.cnt + land.long().sum(1); self.dwell = torch.where(land.any(1), torch.zeros_like(self.dwell), self.dwell)
            gait = self.cnt >= 4
        self.az_tr0 = torch.where(to_tr, az_a, self.az_tr0)
        nph = torch.where(to_tr, torch.full_like(ph, TRANSFER), ph); nph = torch.where(to_de, torch.full_like(ph, DESCEND), nph)
        nph = torch.where(land, torch.full_like(ph, PRESSED), nph)
        s = torch.where(nph != ph, torch.zeros_like(s), s); ph = nph
        pressed = ph == PRESSED; n_air = (~pressed).sum(1)
        u = wrap(self.psi + self.th_v[:, None] - self.home)
        v = u if self.sm > 0 else -u
        # ---------------- REMOVE (ZGen: horizontal closure of the contact normals)
        azn = torch.atan2(nh[..., 1], nh[..., 0])
        cand = pressed & (self.since >= p['T_dw'][:, None])
        eye = torch.eye(4, dtype=torch.bool, device=d)
        rest = pressed[:, None, :] & ~eye[None]
        mg = max_gap(azn[:, None, :].expand(-1, 4, -1).reshape(-1, 4), rest.reshape(-1, 4)).reshape(n, 4)
        closed_f = mg <= math.pi + p['gap_tol'][:, None]
        m = self.priv.mass; mu = self.priv.mu
        due_f = cand & closed_f & (v <= -half[:, None] + 0.02)
        nxt_g = torch.where(due_f, v, torch.full_like(v, 9.)).argmin(1)
        rank = torch.where(self.done_rg, 100., torch.where(closed_f, 0., 10.)) + 0.01 * self.rg_pos
        nxt_r = rank.argmin(1)
        nxt = torch.where(gait, nxt_g, nxt_r)
        due_g = due_f[ar, nxt] & (n_air == 0)
        due_r = (self.n_rm < 4) & (n_air == 0) & (self.dwell >= p['T_rd']) & (self.n_rm == self.cnt)
        ok_h = c[:, 2] >= self.c_ref[:, 2] - p['dz_lift']
        start = torch.where(gait, due_g, due_r) & ok_h & self.caught & (step >= p['start']) & ~self.stop
        if start.any():
            rm = eye[nxt] & start[:, None]
            ph = torch.where(rm, torch.full_like(ph, LIFT), ph); s = torch.where(rm, torch.zeros_like(s), s)
            self.n_rm = self.n_rm + (start & ~gait).long()
            self.done_rg |= rm & ~gait[:, None]
            u_land = torch.where(gait[:, None], (self.sm * half)[:, None].expand(-1, 4), self.u_rg)
            self.az_nom = torch.where(rm, self.home + u_land, self.az_nom)
            self.az1 = torch.where(rm, self.land_az(Rm, self.az_nom), self.az1)
            pressed = ph == PRESSED; n_air = (~pressed).sum(1)
        self.ph = ph
        # ---------------- ROTATE: carry the virtual frame; rebase after T_rb steps blocked by LEAD
        past = ((v < -half[:, None] - p['lim'][:, None]) & pressed).any(1)
        lead = self.sgn * (self.th_v - self.th_obj)
        blk = gait & (step >= p['start']) & (lead >= p['lead_max']) & ~past & ~self.stop
        self.n_lb = torch.where(blk, self.n_lb + 1, torch.zeros_like(self.n_lb))
        rb = self.n_lb >= p['T_rb']
        if rb.any():
            dl = torch.where(rb, self.th_v - self.th_obj, torch.zeros_like(self.th_v))
            self.th_v = self.th_v - dl; self.psi = self.psi + dl[:, None]
            self.n_lb = torch.where(rb, torch.zeros_like(self.n_lb), self.n_lb); self.n_rb += rb.float()
            lead = self.sgn * (self.th_v - self.th_obj)
        adv = gait & (step >= p['start']) & (lead < p['lead_max']) & ~past & ~self.stop
        self.th_v = self.th_v + self.sgn * p['omega'] * dt * adv.float()
        self.n_adv += adv.float(); self.n_past += (gait & past).float(); self.n_two += (n_air >= 2).float()
        # ---------------- desired tip points
        des, _, _ = self.cast(Rm, cv, self.hf, self.psi + self.th_v[:, None], rho_fb)
        az_tr = torch.where(wrap(self.az1 - az_a).abs() <= p['d_az'][:, None], self.az1, az_a + torch.sign(wrap(self.az1 - az_a)) * p['d_az'][:, None])
        az_sw = torch.where(ph == LIFT, az_a, torch.where(ph == TRANSFER, az_tr, self.az1))
        Ps, Ns, _ = self.cast(Rm, c, h_rel, az_sw, rho_fb)
        off = torch.where(ph == DESCEND, -p['dive'][:, None], clr)
        sw = Ps + off[..., None] * Ns
        des = torch.where(pressed[..., None], des, sw)
        # ---------------- contact forces: ZGen normals + vertical feed-forward, + tangential feed-forward (moment / residual)
        pf_ = pressed.float(); n_p = pf_.sum(1).clamp(min=1)
        nb = (p['n_base'] + p['n_w'] * m * G / mu).clamp(max=p['n_max'])
        air = (n_air > 0)[:, None]
        nb_air = torch.maximum(nb * p['boost'], p['k_sup'] * m * G / (mu * n_p))
        n0 = torch.where(air, nb_air[:, None], nb[:, None]) * pf_ * smooth((self.since + 1) / p['T_ramp'][:, None])
        n0 = torch.minimum(n0, p['n_max'][:, None])
        A = nh[..., :2]; Wb = pf_ + 1e-3
        M2 = (A * Wb[..., None]).transpose(1, 2) @ A + 1e-4 * self.eye3[:2, :2]
        lam = torch.linalg.solve(M2, (A * n0[..., None]).sum(1)[..., None]).squeeze(-1)
        Nn = (n0 - Wb * (A @ lam[..., None]).squeeze(-1)).clamp(min=0) * pf_
        Nn = torch.where((n_p <= 2)[:, None], n0, Nn)
        Nn = torch.minimum(Nn, p['n_max'][:, None])
        # LIFT CAP: on downward-facing contacts (apex-down faces, sphere below the equator) the squeeze's
        # upward components can exceed m g many times for light objects -> the vertical FF pulls down through friction (clamped, abrupt
        # release at lift-off). Scale the squeeze so the normals' net lift <= k_lc m g (k_lc 0 = off; vertical faces: lift 0, no effect).
        wn0 = (Nn * (-nh[..., 2])).sum(1)
        lc = p['k_lc'] * m * G
        Nn = Nn * torch.where((p['k_lc'] > 0) & (wn0 > lc), lc / wn0.clamp(min=1e-6), torch.ones_like(wn0))[:, None]
        wn = (Nn * (-nh[..., 2])).sum(1, keepdim=True)
        fz = (p['w_ff'][:, None] * (m * G)[:, None] - wn) * Nn / Nn.sum(1, keepdim=True).clamp(min=1e-6)
        f = -Nn[..., None] * nh + fz[..., None] * self.zup[None, None]
        rc = tips - r_t[..., None] * nh - c[:, None]                                   # contact points - CoM
        nhh = torch.nn.functional.normalize(nh[..., :2], dim=-1)
        e = torch.stack([-nhh[..., 1], nhh[..., 0]], -1)                                # horizontal CCW tangent (n,F,2)
        me = rc[..., 0] * e[..., 1] - rc[..., 1] * e[..., 0]                            # moment of a unit tangential force (n,F)
        fN = -Nn[..., None] * nh                                                         # normal forces on the object
        M_N = (rc[..., 0] * fN[..., 1] - rc[..., 1] * fN[..., 0]).sum(1)
        F_N = fN[..., :2].sum(1)
        M_des = self.sgn * p['k_drive'] * lead.clamp(min=0) * gait.float()
        Ls = 0.03
        Bm = torch.stack([e[..., 0], e[..., 1], me / Ls], 1)                            # (n,3,F)
        b = torch.stack([-p['k_tff'] * F_N[:, 0], -p['k_tff'] * F_N[:, 1], (-p['k_tff'] * M_N + M_des) / Ls], 1)
        Wt = Nn * pf_ + 1e-4
        Mt = (Bm * Wt[:, None]) @ Bm.transpose(1, 2) + 1e-6 * self.eye3
        yv = torch.linalg.solve(Mt, b[..., None]).squeeze(-1)
        Tt = Wt * (Bm.transpose(1, 2) @ yv[..., None]).squeeze(-1)
        cap = p['mu_tff'][:, None] * mu[:, None] * Nn
        Tt = torch.maximum(torch.minimum(Tt, cap), -cap) * pf_
        f = f + Tt[..., None] * torch.cat([e, torch.zeros_like(e[..., :1])], -1)
        Jc = h.jac(obs, tips - r_t[..., None] * nh)
        tau = (Jc.transpose(-1, -2) @ f[..., None]).squeeze(-1)
        # ---------------- anchors
        ee = des - ta; ee = ee * (p['v_max'][:, None, None] / ee.norm(dim=-1, keepdim=True).clamp(min=1e-9)).clamp(max=1)
        Jt = Ja.transpose(-1, -2)
        Jp = Jt @ torch.linalg.inv(Ja @ Jt + 2e-5 * self.eye3)
        af = self.a[:, h.dofs]; qf = obs['q'][:, h.dofs]
        da = p['g_ik'][:, None, None] * (Jp @ ee[..., None]).squeeze(-1) \
            + ((self.eye4 - Jp @ Ja) @ (p['k_null'][:, None, None] * (self.q_ref[:, h.dofs] - af))[..., None]).squeeze(-1)
        af = torch.maximum(torch.minimum(af + da, qf + 0.35), qf - 0.35)
        self.a[:, h.dofs.reshape(-1)] = af.reshape(n, -1); self.a = torch.maximum(torch.minimum(self.a, self.hi), self.lo)
        tgt = self.a.clone(); idx = h.dofs.reshape(-1)
        tgt[:, idx] = tgt[:, idx] + (tau / self.priv.kp[:, h.dofs]).reshape(n, -1)
        tgt = torch.maximum(torch.minimum(tgt, self.hi), self.lo)
        # ---------------- clocks / debug
        self.s = s + 1; self.since = self.since + 1; self.dwell = self.dwell + (n_air == 0).float()
        fsw = (~pressed).float().argmax(1)
        self.dbg = dict(swing=n_air > 0, f_sw=fsw, cnt=self.cnt.clone(), N=Nn, T=Tt, M_N=M_N, cf=cf, u=u, lead=lead, adv=adv, past=past, ph=ph.clone(),
                        v=v, closed=closed_f, okh=ok_h, azn=azn, gait=gait, stop=self.stop.clone(), frozen=self.frozen.clone(),
                        gap=gap, hz=rel[..., 2], err=(des - tips).norm(dim=-1), az=az, az1=self.az1.clone(),
                        des_az=torch.atan2(des[..., 1] - c[:, 1:2], des[..., 0] - c[:, 0:1]),
                        des_r=(des[..., :2] - c[:, None, :2]).norm(dim=-1) - rho_fb, des_h=des[..., 2] - c[:, 2:3])
        act = (24 * (tgt - obs['tgt'])).clamp(-1, 1)
        return act
