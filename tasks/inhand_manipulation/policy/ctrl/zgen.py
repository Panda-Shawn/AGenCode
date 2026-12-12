"""ZGen = the zrot gait (ZFsm2: three pressed fingers carry the object, one finger returns through the air)
about the world vertical, for ANY convex object held from a settle-graph state.  ZFsm2's circle of tip centres (radius R + r_tip
about the cylinder axis) is replaced by the OFFSET SURFACE of the object's convex hull (v4): the surface of tip-sphere centres touching
the hull = conv(hull vertices + r_tip * sphere), as planes in the object frame (offset_hull; flat faces exact, rounded edges and
corners within ~0.1 mm; for a circle it is the circle of radius R + r_tip):
  - gap / contact normal of a tip: signed distance of its centre to the offset surface and that plane's normal (object -> world);
  - CARRY: as ZFsm2, a pressed finger keeps (psi, hf) = anchor azimuth in the virtual frame at landing and its height above the
    virtual centre cv; target = the offset-surface point (object's current orientation, centred at cv) on the horizontal ray from
    cv + hf z toward psi + th_v (circle: cv + (R + r_tip)(cos, sin) at hf = ZFsm2).  v2 carried the landing tip centre rigidly
    about cv: the object's offset at landing is baked into the target and a finger whose side the object later moves away from
    loses contact while 'pressed' (trace: index gap 10 mm -> next removal -> drop).  v3 cast the bare hull and added
    r_tip * face normal: on the 20-gon the target jumps ~4 mm sideways at every facet edge (pressed fingers shake; worse);
  - swing / landing points: the same ray from the vertical through the object centre, at the finger's own height, toward the swing
    azimuth, + clear (or - dive) along the normal (LIFT: at the anchor azimuth; TRANSFER: d_az steps toward the landing azimuth;
    DESCEND: at the landing azimuth).  TRANSFER ends when the tip azimuth is within tol_az of the swing target's azimuth;
  - REMOVE guard: closure of the remaining pressed set in the horizontal plane = largest gap between the horizontal azimuths of
    their contact normals <= pi + gap_tol (circle: normal azimuth = tip azimuth = ZFsm2);
  - HOME = the hand's nominal layout of ZFsm2 (I pi, M pi/2, R 0, T -pi/2 in the bundle frame = 90 deg spread in the fingers' cyclic
    order) expressed in this world frame (fx['home_yaw'] = yaw of the bundle frame in it) + daz_*; staggered regrasp phases RG_PHASE
    (mirrored for +Z); v1 used the entry azimuths as HOME: the pdr grasp (I 156, M 123, R 35, T -80 deg) then has no closed removal
    for the trailing finger (trace 01:02, gait deadlock).  Regrasp order: closure-preserving (first finger, in ZFsm2's order
    I, M, R, T, whose removal keeps horizontal closure), each finger once; each finger keeps its entry contact height (h_gain unused);
  - forces: ZFsm2's balanced in-plane squeeze on the contact normals; vertical feed-forward w_ff m g minus the normals' lift (ZSph2);
  - direction: target_axis = (0, 0, +-1); th_v grows along sgn = sign(axis z) (ZFsm2: -1 for -Z), progress mirror as ZAx;
  - STOP (settle-graph edge "rotate about the vertical by delta"): once sgn * th_obj >= fx['delta'] the frame stops and no finger is
    removed; fingers in the air finish their swing; after fx['hold'] steps with all four pressed the joint targets freeze (the
    landing is then checked with the line's stillness test under constant targets).
Walk mode only (one finger in the air; w2 is ignored)."""
import math
import torch
from ctrl.zfsm2 import ZFsm2, wrap, smooth, max_gap, G, PRESSED, LIFT, TRANSFER, DESCEND, RG_PHASE
from ctrl.zsph2 import rotvec_xyzw


def q2m_xyzw(q):
    x, y, z, w = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).view(*q.shape[:-1], 3, 3)


def rotz(v, th):
    """rotate vectors v (n,F,3) about world z by th (n,1) or (n,F)."""
    c, s = torch.cos(th), torch.sin(th)
    return torch.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1], v[..., 2]], -1)


def offset_hull(V, r, extra_dirs=None, n_s=192):
    """planes (n, d) of conv(V + r * sphere): the surface of tip-sphere CENTRES touching the convex hull of V (object frame); the
    sphere is sampled with n_s Fibonacci directions plus the hull's own face normals (flat faces exact; rounded edges / corners
    within r (1 - cos(spacing / 2)) ~ 0.1 mm)."""
    import numpy as np
    from scipy.spatial import ConvexHull
    V = np.asarray(V, dtype=np.float64)
    i = np.arange(n_s) + 0.5; ph = np.arccos(1 - 2 * i / n_s); th = np.pi * (1 + 5 ** 0.5) * i
    S = np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], 1)
    if extra_dirs is not None:
        S = np.concatenate([S, np.asarray(extra_dirs, dtype=np.float64)], 0)
    H = ConvexHull((V[:, None, :] + r * S[None]).reshape(-1, 3))
    n = H.equations[:, :3]; d = -H.equations[:, 3]
    key = np.round(np.concatenate([n, d[:, None] * 50], 1), 5)
    _, idx = np.unique(key, axis=0, return_index=True)
    return n[idx], d[idx]



def gfo(nh, r, mask, base, w_up, mu_eff, Ls, iters=200, K=8, rho=1e-3, rho_b=0.3):
    """batched grasp-force optimisation (v5).  nh (B,F,3) outward object normals at the contacts, r (B,F,3) contact points minus
    the CoM (world), mask (B,F) pressed, base (B,F) desired minimum normal force (soft, one-sided), w_up (B,) vertical support (N).
    Forces in K-edge friction pyramids (coefficient mu_eff (B,)), edge weights lambda >= 0 by FISTA on
    0.5 |W lambda - w|^2 + 0.5 rho_b sum_i min(0, N_i - base_i)^2 + 0.5 rho |lambda|^2, w = (0, 0, w_up, 0, 0, 0), torque rows
    scaled by 1 / Ls, N_i = sum_k lambda_ik = normal force of contact i.  The squeeze is soft: it never breaks equilibrium (a
    hard minimum squeeze is not internal for 3 contacts at mixed heights; unit test 01:58).
    -> f (B,F,3) contact forces ON the object, residual (B,) |W lambda - w| (N), normal forces (B,F)."""
    B, F, _ = nh.shape; d = nh.device
    n_in = -nh
    ref = torch.where(n_in[..., 2:3].abs() < 0.9, torch.tensor([0., 0., 1.], device=d).expand_as(n_in), torch.tensor([1., 0., 0.], device=d).expand_as(n_in))
    t1 = torch.nn.functional.normalize(torch.linalg.cross(n_in, ref), dim=-1); t2 = torch.linalg.cross(n_in, t1)
    th = torch.arange(K, device=d) * (2 * math.pi / K)
    E = n_in[..., None, :] + mu_eff[:, None, None, None] * (torch.cos(th)[None, None, :, None] * t1[..., None, :]
                                                           + torch.sin(th)[None, None, :, None] * t2[..., None, :])      # (B,F,K,3)
    Tq = torch.linalg.cross(r[..., None, :].expand_as(E), E) / Ls
    mk = mask.float()
    Wm = (torch.cat([E, Tq], -1) * mk[..., None, None]).reshape(B, F * K, 6).transpose(1, 2)                           # (B,6,FK)
    w = torch.zeros(B, 6, device=d); w[:, 2] = w_up
    WtW = Wm.transpose(1, 2) @ Wm; Wtw = (Wm.transpose(1, 2) @ w[..., None]).squeeze(-1)
    # Lipschitz bound = Frobenius norm of WtW (>= lambda_max for any PSD matrix).  The old 8-step power iteration from an
    # all-ones start underestimated lambda_max on symmetric box normals (start vector ~orthogonal to the top eigenvector) -> FISTA
    # diverged -> NaN actions on boxes.
    L = (WtW.flatten(1).norm(dim=-1) + rho + rho_b * K).clamp(min=1e-6)
    mkk = mk[..., None].expand(B, F, K).reshape(B, F * K)
    bm = base * mk
    lam = torch.zeros(B, F * K, device=d); y = lam.clone(); t = 1.
    for _ in range(iters):
        Ny = y.view(B, F, K).sum(-1)
        gb = (Ny - bm).clamp(max=0)[..., None].expand(B, F, K).reshape(B, F * K)
        g = (WtW @ y[..., None]).squeeze(-1) - Wtw + rho_b * gb + rho * y
        ln = ((y - g / L[:, None]).clamp(min=0)) * mkk
        t2_ = (1 + math.sqrt(1 + 4 * t * t)) / 2
        y = ln + ((t - 1) / t2_) * (ln - lam); lam = ln; t = t2_
    res = ((Wm @ lam[..., None]).squeeze(-1) - w).norm(dim=-1)
    lam = lam.view(B, F, K)
    return (lam[..., None] * E).sum(2), res, lam.sum(-1)


class ZGen(ZFsm2):
    SPEC = ZFsm2.SPEC
    DIM = SPEC.DIM
    NEEDS_HULL = True
    GFO = False          # v5 (ZGen2): 3D grasp-force optimisation for the feed-forward and the removal guard
    REACH_HOME = False   # v6 (ZGen3): per-entry 90 deg layout in the entry's cyclic finger order, rotated for reachability
    SAFE_RG = False      # v6: regrasp lifts only a finger whose removal is safe and whose swing passes no other finger; else abort
    CLR_ADAPT = False    # v6: a swinging finger that still touches the object raises its clearance
    NO_LIFT = False      # ZTwist: never remove a finger
    MU_FF, MU_RM, RES_TOL = 0.8, 0.6, 0.1

    def __init__(self, fx, priv, theta=None):
        super().__init__(fx, priv, theta)
        d = self.d
        r_t = self.hand.r.float(); assert float(r_t.max() - r_t.min()) < 1e-6, 'one tip radius expected'
        on, od = offset_hull(fx['hull_v'], float(r_t[0]), fx.get('hull_n'))
        self.hn = torch.as_tensor(on, dtype=torch.float32, device=d)                   # (F,3) outward unit normals, object frame
        self.hd = torch.as_tensor(od, dtype=torch.float32, device=d)                   # (F,) of the tip-centre offset surface
        tz = float(fx['target_axis'][2]); assert abs(abs(tz) - 1) < 1e-6, 'ZGen v1: vertical axes only'
        self.sgn = 1. if tz > 0 else -1.
        self.sm = -self.sgn
        self.delta = fx.get('delta'); self.hold = int(fx.get('hold', 10))
        self.max_air = torch.ones(self.n, dtype=torch.long, device=d)
        self.Ls = float(torch.as_tensor(fx['hull_v']).norm(dim=-1).max())     # torque scale (object radius)
        self.res_now = torch.zeros(self.n, device=d)

    # ---------------------------------------------------------------- geometry on the tip-centre offset surface (hull + ball r_tip)
    def geo(self, Rm, c, pts):
        """tip centres pts (n,F,3) world -> gap = signed distance to the offset surface (n,F), its outward normal (world) (n,F,3)."""
        loc = (pts - c[:, None]) @ Rm
        sd, j = (loc @ self.hn.T - self.hd).max(-1)
        return sd, self.hn[j] @ Rm.transpose(-1, -2)

    def cast(self, Rm, c, h, az, rho_fb):
        """tip-centre point of the offset surface on the horizontal ray from c + h z toward azimuth az (all (n,F)) -> point (n,F,3),
        normal (n,F,3), ok (n,F).  Where the ray origin is outside (the vertical line through the centre does not reach height h)
        the point falls back to the circle of radius rho_fb (normal radial)."""
        u = torch.stack([torch.cos(az), torch.sin(az), torch.zeros_like(az)], -1)
        o = torch.zeros_like(u); o[..., 2] = h
        ol = o @ Rm; ul = u @ Rm
        no = ol @ self.hn.T - self.hd; nu = ul @ self.hn.T
        t = torch.where(nu > 1e-6, -no / nu.clamp(min=1e-6), torch.full_like(nu, 1e3))
        tmin, j = t.min(-1)
        ok = (no < 0).all(-1) & (tmin < 0.3)
        pt = torch.where(ok[..., None], c[:, None] + o + tmin[..., None] * u, c[:, None] + o + rho_fb[..., None] * u)
        nw = torch.where(ok[..., None], self.hn[j] @ Rm.transpose(-1, -2), u)
        return pt, nw, ok

    def setup(self, obs):
        ZFsm2.setup(self, obs)
        n, d, p = self.n, self.d, self.p
        c = obs['obj_pos']; Rm = q2m_xyzw(obs['obj_quat']); tips = self.hand.tips(obs); r_t = self.hand.r[None]
        sd, nw = self.geo(Rm, c, tips)
        x = tips - sd[..., None] * nw                                          # tip centres projected onto the offset surface
        rel = x - c[:, None]
        self.rho_fb = rel[..., :2].norm(dim=-1).clamp(min=0.01)               # radius fallback (ray origin outside the offset hull)
        self.psi = torch.atan2(rel[..., 1], rel[..., 0]); self.hf = rel[..., 2].clone()
        self.home = wrap(self.home - float(self.fx.get('home_yaw', 0.0)))     # ZFsm2 HOME + daz (bundle frame) -> this frame
        u_walk = torch.stack([p['stroke'] * RG_PHASE[f] for f in range(4)], 1)
        self.u_rg = u_walk * (1. if self.sm > 0 else -1.)
        self.done_rg = torch.zeros(n, 4, dtype=torch.bool, device=d)
        self.rg_pos = torch.argsort(self.rg_order).float()[None]               # position of each finger in ZFsm2's order I, M, R, T
        self.q_prev = obs['obj_quat'].clone()
        self.stop = torch.zeros(n, dtype=torch.bool, device=d); self.frozen = torch.zeros(n, dtype=torch.bool, device=d)
        self.t_stop = torch.full((n,), -1, dtype=torch.long, device=d); self.t_frz = torch.full((n,), -1, dtype=torch.long, device=d)
        # entry diagnostics: geometry valid (ray origins inside the hull at every contact height), entry closure margins
        _, _, ok = self.cast(Rm, c, self.hf, self.psi, rel[..., :2].norm(dim=-1))
        azn = torch.atan2(nw[..., 1], nw[..., 0]); allp = torch.ones(n, 4, dtype=torch.bool, device=d)
        eye = torch.eye(4, dtype=torch.bool, device=d)
        g3 = max_gap(azn[:, None, :].expand(-1, 4, -1).reshape(-1, 4), (allp[:, None, :] & ~eye[None]).reshape(-1, 4)).reshape(n, 4)
        self.clr_x = torch.zeros(n, 4, device=d); self.rg_wait = torch.zeros(n, device=d)
        self.t_abort = torch.full((n,), -1, dtype=torch.long, device=d)
        self.n_ok = torch.full((n,), 4, dtype=torch.long, device=d); self.travel = torch.zeros(n, device=d)
        if self.REACH_HOME:
            self.reach_slots(obs, Rm, c, p)
        self.entry = dict(geo_ok=ok.all(1), gap4=max_gap(azn, allp), gap3_min=g3.min(1).values, gap3_max=g3.max(1).values,
                          sd_mm=sd * 1000, nz=nw[..., 2], h=self.hf.clone(), rho=rel[..., :2].norm(dim=-1),
                          nz_max=nw[..., 2].abs().amax(1), h_spread=self.hf.amax(1) - self.hf.amin(1),
                          dev_home=wrap(self.psi - self.home).abs().amax(1))


    T_ABORT = 30
    NA = 72

    def reach(self, obs, pts, rep, iters=150, tol=1.5e-3):
        """pts (B,4,3) world tip-centre targets, B = n_env * rep (env-major) -> (B,4) reachable (DLS IK from each env's current joints,
        joint limits, error < tol).  Collisions are not checked."""
        B = pts.shape[0]; h = self.hand; d = self.d
        ob = {'link_pos': obs['link_pos'].repeat_interleave(rep, 0), 'link_quat': obs['link_quat'].repeat_interleave(rep, 0)}
        q = obs['q'].repeat_interleave(rep, 0).clone(); lo = self.lo[0] + 0.01; hi = self.hi[0] - 0.01
        I3 = torch.eye(3, device=d)
        for it in range(iters):
            tw, Jw = h.fk(ob, q)
            e = pts - tw
            dq = (Jw.transpose(-1, -2) @ torch.linalg.solve(Jw @ Jw.transpose(-1, -2) + 1e-4 * I3, e[..., None])).squeeze(-1)   # (B,4,4)
            q[:, h.dofs.reshape(-1)] += dq.clamp(-0.05, 0.05).reshape(B, -1)
            q = torch.minimum(torch.maximum(q, lo), hi)
        tw, _ = h.fk(ob, q)
        return (pts - tw).norm(dim=-1) < tol

    def reach_slots(self, obs, Rm, c, p, chunk=96):
        """v6: per env, a 90 deg layout in the entry's cyclic finger order (decreasing azimuth), rotated by phi0 (5 deg grid) to
        maximise the number of fingers whose whole walking arc (slot +- (stroke/2 + lim)) is reachable at the finger's entry height on
        the offset surface, ties -> least regrasp travel.  Phase (u_rg) of a slot = that of ZFsm2's nominal finger nearest to it."""
        n, d = self.n, self.d; NA = self.NA
        phi = torch.arange(NA, device=d) * (2 * math.pi / NA) - math.pi
        okr = torch.zeros(n, NA, 4, dtype=torch.bool, device=d)
        for i0 in range(0, n, chunk):
            sl = slice(i0, min(n, i0 + chunk)); m = sl.stop - sl.start
            hh = self.hf[sl][:, None, :].expand(m, NA, 4).reshape(m * NA, 4)
            az = phi[None, :, None].expand(m, NA, 4).reshape(m * NA, 4)
            pts, _, okc = self.cast(Rm[sl].repeat_interleave(NA, 0), c[sl].repeat_interleave(NA, 0), hh, az,
                                    self.rho_fb[sl].repeat_interleave(NA, 0))
            ob = {k: obs[k][sl] for k in ('link_pos', 'link_quat', 'q')}
            okr[sl] = (self.reach(ob, pts, NA) & okc).view(m, NA, 4)
        wdt = float((0.5 * p['stroke'] + p['lim']).max())
        kk = int(math.ceil(wdt / (2 * math.pi / NA)))
        arc = torch.stack([okr.roll(-j, 1) for j in range(-kk, kk + 1)]).all(0)                    # (n,NA,4)
        rank = torch.argsort(torch.argsort(-self.psi, dim=1), dim=1)                               # (n,4) position in decreasing azimuth
        q4 = NA // 4
        home_I = float(wrap(torch.tensor(math.pi - float(self.fx.get('home_yaw', 0.0)))))
        PH = torch.tensor([RG_PHASE[0], RG_PHASE[1], RG_PHASE[2], RG_PHASE[3]], device=d)         # I, M, R, T
        best = torch.full((n,), -1e9, device=d); bi = torch.zeros(n, dtype=torch.long, device=d)
        bh = torch.zeros(n, 4, device=d); bu = torch.zeros(n, 4, device=d); bok = torch.zeros(n, dtype=torch.long, device=d)
        bt = torch.zeros(n, device=d)
        mir = 1. if self.sm > 0 else -1.
        for i0 in range(NA):
            bins = (i0 - q4 * rank) % NA                                                           # (n,4)
            slot = phi[bins]
            k0 = int(round(-float(wrap(torch.tensor(float(phi[i0]) - home_I))) / (math.pi / 2))) % 4
            ph = PH[(k0 + rank) % 4]
            u_rg = p['stroke'][:, None] * ph * mir
            nok = arc.gather(1, bins[:, None, :]).squeeze(1).sum(-1)
            trav = wrap(slot + u_rg - self.psi).abs().amax(1)
            sc = 10. * nok.float() - trav
            better = sc > best
            best = torch.where(better, sc, best); bi = torch.where(better, torch.full_like(bi, i0), bi)
            bh = torch.where(better[:, None], slot, bh); bu = torch.where(better[:, None], u_rg, bu)
            bok = torch.where(better, nok, bok); bt = torch.where(better, trav, bt)
        self.home = bh; self.u_rg = bu; self.n_ok = bok; self.travel = bt
        self.reach_n = okr.sum(1)                                                                  # (n,4) reachable bins per finger

    def act(self, obs, step):
        if not self.init: self.setup(obs)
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
            cv = self.c_ref + K * (self.c_ref - c)
            self.psi[sett] = (az_a - self.th_v[:, None])[sett]; self.hf[sett] = (ta[..., 2] - cv[:, 2:3])[sett]; self.caught |= sett
        cv = self.c_ref + K * (self.c_ref - c)
        h_rel = cv[:, 2:3] + self.hf - c[:, 2:3]                              # finger heights relative to the actual centre
        gait = self.cnt >= 4
        ph = self.ph; s = self.s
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
        if self.CLR_ADAPT:
            fm = obs.get('fmag', cf)
            touch = ((nph == LIFT) | (nph == TRANSFER)) & (fm > 0.3)
            self.clr_x = torch.where(land, torch.zeros_like(self.clr_x), torch.where(touch, (self.clr_x + 0.002).clamp(max=0.015), self.clr_x))
            clr = p['clear'][:, None] + self.clr_x
        s = torch.where(nph != ph, torch.zeros_like(s), s); ph = nph
        pressed = ph == PRESSED; n_air = (~pressed).sum(1)
        u = wrap(self.psi + self.th_v[:, None] - self.home)
        v = u if self.sm > 0 else -u
        # ---------------- STOP (edge end)
        if self.delta is not None:
            self.stop |= gait & (self.sgn * self.th_obj >= float(self.delta))
            self.t_stop = torch.where(self.stop & (self.t_stop < 0), torch.full_like(self.t_stop, step), self.t_stop)
        # ---------------- REMOVE
        azn = torch.atan2(nh[..., 1], nh[..., 0])                               # horizontal azimuths of the contact normals
        cand = pressed & (self.since >= p['T_dw'][:, None])
        eye = torch.eye(4, dtype=torch.bool, device=d)
        rest = pressed[:, None, :] & ~eye[None]
        mg = max_gap(azn[:, None, :].expand(-1, 4, -1).reshape(-1, 4), rest.reshape(-1, 4)).reshape(n, 4)
        closed_f = mg <= math.pi + p['gap_tol'][:, None]
        m = self.priv.mass; mu = self.priv.mu
        if self.GFO and not self.NO_LIFT:   # v5: removal allowed if the other pressed fingers can hold the object statically
            # (3D, friction margin); skipped for ZTwist (never removes: closed_f only feeds due_f / rank / dbg) (speed-up)
            nb_ = (p['n_base'] + p['n_w'] * m * G / mu).clamp(max=p['n_max'])
            rest4 = (pressed[:, None, :] & ~eye[None]).reshape(-1, 4)
            n_r = rest4.float().sum(1).clamp(min=1)
            base_r = (torch.maximum(nb_ * p['boost'], p['k_sup'] * m * G / (mu * 3.))[:, None].expand(-1, 4).reshape(-1)[:, None]
                      .expand(-1, 4) * rest4.float())
            rc = (tips - r_t[..., None] * nh - c[:, None])
            _, res_r, nr_r = gfo(nh.repeat_interleave(4, 0), rc.repeat_interleave(4, 0), rest4, base_r * 0,
                                 (p['w_ff'] * m * G).repeat_interleave(4, 0), (self.MU_RM * mu).repeat_interleave(4, 0), self.Ls)
            ok_n = (nr_r <= p['n_max'].repeat_interleave(4, 0)[:, None] * 1.05).all(1)
            closed_f = ((res_r <= self.RES_TOL * (m * G).repeat_interleave(4, 0) + 0.02) & ok_n & (n_r >= 2)).view(n, 4)
        due_f = cand & closed_f & (v <= -half[:, None] + 0.02)
        nxt_g = torch.where(due_f, v, torch.full_like(v, 9.)).argmin(1)
        rank = torch.where(self.done_rg, 100., torch.where(closed_f, 0., 10.)) + 0.01 * self.rg_pos
        if self.SAFE_RG:   # the swing (short way to home + u_rg) must not pass another finger's contact azimuth
            dmov = wrap(self.home + self.u_rg - az)
            e = wrap(az[:, None, :] - az[:, :, None])                               # (n,k,j): finger j seen from finger k
            blk = ((torch.sign(e) == torch.sign(dmov)[..., None]) & (e.abs() < dmov.abs()[..., None] + 0.15)
                   & ~torch.eye(4, dtype=torch.bool, device=d)[None]).any(-1)
            rank = rank + 10. * (blk & ~self.done_rg).float()
        nxt_r = rank.argmin(1)
        nxt = torch.where(gait, nxt_g, nxt_r)
        due_g = due_f[ar, nxt] & (n_air == 0)
        due_r = (self.n_rm < 4) & (n_air == 0) & (self.dwell >= p['T_rd']) & (self.n_rm == self.cnt)
        if self.SAFE_RG:
            safe_r = rank.gather(1, rank.argmin(1, keepdim=True)).squeeze(1) < 10.
            wait = due_r & ~safe_r & ~gait & self.caught & (step >= p['start']) & ~self.stop
            self.rg_wait = torch.where(wait, self.rg_wait + 1, torch.zeros_like(self.rg_wait))
            ab = (self.rg_wait >= self.T_ABORT) | ((self.n_ok < 4) & self.caught & (step >= p['start']))
            if self.delta is not None:
                self.t_abort = torch.where(ab & ~self.stop & (self.t_abort < 0), torch.full_like(self.t_abort, step), self.t_abort)
                self.stop |= ab
            due_r = due_r & safe_r
        ok_h = c[:, 2] >= self.c_ref[:, 2] - p['dz_lift']
        start = torch.where(gait, due_g, due_r) & ok_h & self.caught & (step >= p['start']) & ~self.stop
        if self.NO_LIFT: start = start & False
        if start.any():
            rm = eye[nxt] & start[:, None]
            ph = torch.where(rm, torch.full_like(ph, LIFT), ph); s = torch.where(rm, torch.zeros_like(s), s)
            self.n_rm = self.n_rm + (start & ~gait).long()
            self.done_rg |= rm & ~gait[:, None]
            u_land = torch.where(gait[:, None], (self.sm * half)[:, None].expand(-1, 4), self.u_rg)
            self.az1 = torch.where(rm, self.home + u_land, self.az1)
            pressed = ph == PRESSED; n_air = (~pressed).sum(1)
        self.ph = ph
        # ---------------- ROTATE: carry the virtual frame
        past = ((v < -half[:, None] - p['lim'][:, None]) & pressed).any(1)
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
        # ---------------- contact forces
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
        Nn = torch.where((n_p <= 2)[:, None], n0, Nn)
        Nn = torch.minimum(Nn, p['n_max'][:, None])
        wn = (Nn * (-nh[..., 2])).sum(1, keepdim=True)
        fz = (p['w_ff'][:, None] * (m * G)[:, None] - wn) * Nn / Nn.sum(1, keepdim=True).clamp(min=1e-6)
        f = -Nn[..., None] * nh + fz[..., None] * self.zup[None, None]
        if self.GFO:   # v5: 3D force distribution (support w_ff m g, zero net torque about the CoM), squeeze Nn as the base
            rc = (tips - r_t[..., None] * nh - c[:, None])
            f3, self.res_now, Nn3 = gfo(nh, rc, pressed, Nn, p['w_ff'] * m * G, self.MU_FF * mu, self.Ls, rho_b=0.05)
            sc = (p['n_max'][:, None] / Nn3.clamp(min=1e-6)).clamp(max=1)
            f = f3 * sc[..., None]; Nn = Nn3 * sc
        Jc = h.jac(obs, tips - r_t[..., None] * nh)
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
        # ---------------- clocks / freeze / debug
        self.s = s + 1; self.since = self.since + 1; self.dwell = self.dwell + (n_air == 0).float()
        if self.delta is not None:
            frz = self.stop & (n_air == 0) & (self.dwell >= self.hold) & ~self.frozen
            self.t_frz = torch.where(frz, torch.full_like(self.t_frz, step), self.t_frz); self.frozen |= frz
        fsw = (~pressed).float().argmax(1)
        self.dbg = dict(swing=n_air > 0, f_sw=fsw, cnt=self.cnt.clone(), N=Nn, cf=cf, u=u, lead=lead, adv=adv, past=past, ph=ph.clone(),
                        v=v, closed=closed_f, okh=ok_h, azn=azn, gait=gait, stop=self.stop.clone(), frozen=self.frozen.clone(),
                        gap=gap, hz=rel[..., 2], err=(des - tips).norm(dim=-1), az=az,
                        des_az=torch.atan2(des[..., 1] - c[:, 1:2], des[..., 0] - c[:, 0:1]),
                        des_r=(des[..., :2] - c[:, None, :2]).norm(dim=-1) - rho_fb, des_h=des[..., 2] - c[:, 2:3])
        act = (24 * (tgt - obs['tgt'])).clamp(-1, 1)
        return torch.where(self.frozen[:, None], torch.zeros_like(act), act)


class ZGen2(ZGen):
    """ZGen + 3D grasp-force optimisation (v5): the feed-forward forces support w_ff m g with zero net torque about
    the CoM inside friction pyramids (0.8 mu) on top of ZFsm2's squeeze; a finger may be removed (regrasp and gait) only if the
    other pressed fingers can hold the object statically (same optimisation with 0.6 mu and the boosted squeeze: residual
    <= 0.1 m g + 0.02 N, normal forces <= n_max).  Replaces ZFsm2's horizontal-closure guard (G1-2: 42-58% of the settle-state
    entries dropped during the regrasp with it)."""
    GFO = True


class ZGen3(ZGen2):
    """ZGen2 + v6: per-entry reachable 90 deg layout in the entry's cyclic finger order (42-61% of the
    settle entries have a non-nominal cyclic order; the nominal HOME then makes a finger swing past another one and drag the
    object), regrasp only with a safe removal and a swing that passes no finger (else abort the edge after T_ABORT steps: the
    object stays held), contact-aware swing clearance.  An entry whose best layout is not fully reachable is refused (edge not
    applicable; the object stays held)."""
    REACH_HOME = True
    SAFE_RG = True
    CLR_ADAPT = True


class ZTwist(ZGen2):
    """TWIST(delta): the carry part of the gait alone - all four fingers stay pressed and carry the object about the
    vertical through the virtual frame (ZGen2 forces: 3D grasp-force optimisation; targets on the offset surface), no finger is
    ever removed; HOME = the entry contact azimuths, so 'past' (a finger beyond stroke/2 + lim from its entry azimuth) bounds the
    rotation.  Stops at delta (or when blocked for T_ABORT steps), freezes after hold.  Edge of the settle graph between two
    4-finger settle states one or two orientation cells apart about the vertical."""

    NO_LIFT = True

    def setup(self, obs):
        super().setup(obs)
        self.home = self.psi.clone()
        self.cnt[:] = 4; self.n_rm[:] = 4
        self.done_rg[:] = True
        self.blocked = torch.zeros(self.n, device=self.d)

    def act(self, obs, step):
        if not self.init: self.setup(obs)
        self.since = torch.maximum(self.since, torch.zeros_like(self.since))
        a = super().act(obs, step)
        # removals are impossible (all done_rg, cnt 4 -> gait; due_f needs v <= -stroke/2: blocked by the 'past' bound first)
        blk = self.dbg['gait'] & self.dbg['past'] & ~self.stop
        self.blocked = torch.where(blk, self.blocked + 1, torch.zeros_like(self.blocked))
        if self.delta is not None:
            ab = self.blocked >= self.T_ABORT
            self.t_abort = torch.where(ab & ~self.stop & (self.t_abort < 0), torch.full_like(self.t_abort, step), self.t_abort)
            self.stop |= ab
        return a
