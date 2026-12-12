"""SIZE-AWARE DIRECTION-AFFINE ARC PLACEMENT: shift = a_f * x * g(geometry), g computed from the contact radius / reach window (no
per-size parameters, at most one shared scale), x = 0 on -Z so -Z stays bit-identical.
ZPrimG = ZPrimX (unchanged) with the same json keys as ZPrimD (dir_daz_i/m/r/t = a_f, rad) but the +Z arc shift applied at
setup, per env and finger:
        home_f <- home_f + a_f * x * g_f,     x = (1 + t_z) / 2 (ctrl.zprimd.direction_x; -Z -> 0 exactly -> block skipped)
        g_f = share of the finger's UNSHIFTED walking arc home_f +- (stroke/2 + lim) (9 equally spaced azimuths, the finger's entry
              height on the offset surface) that the finger can NOT reach (ZGen.cast + ZGen.reach = DLS IK from the entry joints,
              joint limits, err < 1.5 mm; the same test as ZPrimX K5 / reach_slots).  No parameter.
Kinematic reason: the walking arc is placed for -Z (landing end inside the reach, carry end at its edge); for +Z the landing end is the
one at the edge.  How much of the arc lies outside the finger's reach depends on the object (contact radius, faces vs round): the
reach probe gives the thumb a window of -62..+12 deg around its entry azimuth on a 37 mm sphere (whole arc inside ->
g = 0) but -2..+5 deg on a 36 mm cube (arc almost entirely outside -> g ~ 1).  The shift is therefore applied in proportion to the arc
share that does not fit, instead of a fixed angle for every object.
g == 1 everywhere reproduces ZPrimD's daz route (home = HOME + daz + a x) up to wrap() of the home azimuth."""
import torch
from ctrl.zprimx import ZPrimX
from ctrl.zprimd import ZPrimD, direction_x, SWITCHES
from ctrl.zgen import q2m_xyzw

A_KEYS = ['daz_i', 'daz_m', 'daz_r', 'daz_t']
NK = 9


class ZPrimG(ZPrimX):
    SPEC = ZPrimD.SPEC
    DIM = SPEC.DIM
    G_FORCE = None          # test hook: a float forces g_f to that value (g = 1 -> ZPrimD's daz route)

    def __init__(self, fx, priv, theta=None):
        S = self.SPEC
        if theta is None or isinstance(theta, dict): theta = S.encode(theta)
        th = torch.as_tensor(theta, dtype=torch.float32)
        lo, hi = S.lo.to(th.device).double(), S.hi.to(th.device).double()
        v = lo + th.double().clamp(0, 1) * (hi - lo)
        for k in SWITCHES:
            i = S.names.index(k); assert bool((v[..., i] == S.default[k]).all()), f'{k} is a +Z-only switch: keep it at {S.default[k]}'
        self.x_dir = direction_x(fx['target_axis'])
        super().__init__(fx, priv, th)

    def setup(self, obs):
        ZPrimX.setup(self, obs)
        x = self.x_dir
        if x == 0.0: return
        a = torch.stack([self.p['dir_' + k] for k in A_KEYS], 1)                                   # (n,4) rad
        if not bool((a != 0).any()): return
        n, d = self.n, self.d
        if self.G_FORCE is not None:
            g = torch.full((n, 4), float(self.G_FORCE), device=d)
        else:
            Rq = q2m_xyzw(obs['obj_quat']); c0 = obs['obj_pos']
            half = 0.5 * self.p['stroke'] + self.p['lim']                                           # (n,)
            t = torch.linspace(-1., 1., NK, device=d)
            az = (self.home[:, None, :] + t[None, :, None] * half[:, None, None]).reshape(n * NK, 4)
            hh = self.hf[:, None, :].expand(n, NK, 4).reshape(-1, 4)
            pts, _, okc = self.cast(Rq.repeat_interleave(NK, 0), c0.repeat_interleave(NK, 0), hh, az, self.rho_fb.repeat_interleave(NK, 0))
            ok = (self.reach(obs, pts, NK) & okc).view(n, NK, 4).float()
            g = 1. - ok.mean(1)                                                                     # (n,4) unreachable share
        self.g_arc = g
        self.home = self.home + a * x * g
        if __import__('os').environ.get('PRIM_DBG_G'): print('ZPrimG g mean I,M,R,T', [round(float(v), 3) for v in g.mean(0)], flush=True)


# ---- CONTACT-RADIUS form (contact radius instead of reach window; ONE shared scale).
# The reach-window g above is ~0 on every round object (+Z, thumb g_conn sph .02, cyl .00-.05, box .25-.62),
# but a fixed +Z shift helps on large contact circles and hurts on SMALL ones
# (small spheres R 26-27 mm: tip-centre contact radius rho_T 31-32 mm, fall 17 %; pyramids rho 25-29 mm).  Kinematic reason: the
# arc shift is an ANGLE on the contact circle; a fingertip covers 2 asin(r_tip / rho) of it (47 deg at rho 31 mm, 29 deg at 50 mm), so
# on small circles the same angle eats the clearance to the neighbouring finger's arc (stroke 46 deg, HOME spacing 90 deg).
#     g_f = clamp((rho_f - g_rho0) / R_TIP, 0, 1),   rho_f = the finger's entry tip-centre contact radius (ZGen rho_fb),
#     R_TIP = 12.35 mm (the fingertip radius, a fixed hand constant) sets the transition width; g_rho0 = ONE shared scale (json key).
# g_rho0 = 0 -> g = 1 for every rho >= 12.35 mm -> ZPrimD's route (fixed shift).
R_TIP = 0.01235
_GR_ROWS = [(k, float(lo), float(hi), ZPrimD.SPEC.default[k]) for k, lo, hi in zip(ZPrimD.SPEC.names, ZPrimD.SPEC.lo.tolist(), ZPrimD.SPEC.hi.tolist())]
_GR_ROWS += [('g_rho0', 0.0, 0.06, 0.0)]


class ZPrimGr(ZPrimG):
    from ctrl.spec import Spec as _Spec
    SPEC = _Spec(_GR_ROWS)
    DIM = SPEC.DIM

    def setup(self, obs):
        ZPrimX.setup(self, obs)
        x = self.x_dir
        if x == 0.0: return
        a = torch.stack([self.p['dir_' + k] for k in A_KEYS], 1)
        if not bool((a != 0).any()): return
        g = ((self.rho_fb - self.p['g_rho0'][:, None]) / R_TIP).clamp(0., 1.) if self.G_FORCE is None else torch.full_like(self.rho_fb, float(self.G_FORCE))
        self.g_arc = g
        self.home = self.home + a * x * g


# ---- DIRECTION VARIABLE FROM GEOMETRY (turning direction computed from the commanded axis and the contact geometry), optional
# variant of ZPrimGr: the shift uses x_s = (1 - s) / 2 per env instead of x = (1 + t_z) / 2, with
#     s = ((t x r_T) . e_T) / |r_T|      t = commanded axis (unit, world), r_T = thumb tip centre - object centre at entry, part
#                                        perpendicular to t;  e_T = the thumb's REACHABLE tangential side = SIGMA_T * (z_h x r_h) / |..|,
#                                        z_h = the hand's up axis (world +z, the hand is mounted identically in every fixture),
#                                        r_h = horizontal part of the thumb offset, SIGMA_T = -1 (decreasing azimuth: the thumb's reach
#                                        window at entry is -62..+12 deg on a sphere) = a FIXED hand property.
# e_T must NOT come from the per-scene reach window: on a large cube the window is -2..+5 deg (other side) -> s would flip on -Z.
# -Z: s = +1, x_s = 0 (block skipped, -Z bit-identical); +Z: s = -1, x_s = 1 (== ZPrimGr); horizontal axes: |s| < 1 (the shift
# follows how much the rotation carries the object along the thumb's reachable side).  s is computed in float64 and rounded to 1e-9
# (so +-Z give exactly +-1); x_s is applied in float32 (== ZPrimGr's arithmetic at x = 1).
class ZPrimGs(ZPrimGr):
    SIGMA_T = -1.0
    T_IDX = 3                       # finger order I, M, R, T

    @staticmethod
    def s_of(t, tip, c, sigma=-1.0):
        """t (3,) axis; tip (n,3) thumb tip centres; c (n,3) object centres (world) -> s (n,) float64 in [-1, 1], rounded to 1e-9."""
        t = torch.as_tensor(t, dtype=torch.float64, device=tip.device); t = t / t.norm()
        r = tip.double() - c.double(); rp = r - (r @ t)[:, None] * t[None]
        z = torch.zeros_like(r); z[:, 2] = 1.
        rh = r.clone(); rh[:, 2] = 0.
        e = sigma * torch.cross(z, rh, dim=1); e = e / e.norm(dim=1, keepdim=True).clamp(min=1e-12)
        s = (torch.cross(t.expand_as(rp), rp, dim=1) * e).sum(1) / rp.norm(dim=1).clamp(min=1e-12)
        return torch.round(s.clamp(-1., 1.) * 1e9) / 1e9

    def setup(self, obs):
        ZPrimX.setup(self, obs)
        s = self.s_of(self.fx['target_axis'], self.hand.tips(obs)[:, self.T_IDX], obs['obj_pos'], self.SIGMA_T)
        self.s_dir = s; xs = ((1. - s) / 2.).float()
        if not bool((xs != 0).any()): return
        a = torch.stack([self.p['dir_' + k] for k in A_KEYS], 1)
        if not bool((a != 0).any()): return
        g = ((self.rho_fb - self.p['g_rho0'][:, None]) / R_TIP).clamp(0., 1.) if self.G_FORCE is None else torch.full_like(self.rho_fb, float(self.G_FORCE))
        self.g_arc = g
        self.home = self.home + a * xs[:, None] * g


# ---- TILT-MARGIN REMOVAL GUARD (a geometric REMOVE guard, shared, direction-agnostic, OFF = current behaviour).
# Squat-large +Z falls follow lifts whose remaining 3-finger closure gap is ~175-185
# deg; the frozen guard admits up to pi + gap_tol = 192 deg whatever the object, but on squat objects the contacts sit ~18 mm BELOW the
# CoM (6-8 mm above the bottom edge): tipping about the support line of the gap-bounding contacts moves the CoM out by H * theta.
# Support-line margin (contacts on a circle of radius rho around the CoM vertical, largest gap g between the rest set's normals):
#     CoM beyond the support line by s = -rho cos(g/2); friction extends the support region by kappa rho, kappa = sin(gap_tol / 2)
#     (so H = 0 gives back exactly the frozen pi + gap_tol);  tilt tolerance theta_t = k_H (rad, ONE shared parameter):
#         admit the removal of finger f  iff  s + H theta_t <= kappa rho   <=>   g <= 2 acos(k_H H / rho - kappa)
#     H = mean depth below the CoM where the rest set's contact normal lines cross the CoM vertical (HEFF; world up; clamped >= 0 =
#     ONE-SIDED, never looser than the frozen guard),
#     rho = their mean horizontal distance from the CoM.  Gait removals only (regrasp order unchanged); K3 sees the same closure.
# k_H = 0 -> block skipped -> bit-identical to ZPrimGr.  -Z changes too (shared).
import math
from ctrl.zfsm2 import max_gap
_GC_ROWS = _GR_ROWS + [('k_H', 0.0, 1.5, 0.0)]


class ZPrimGc(ZPrimGr):
    from ctrl.spec import Spec as _Spec
    SPEC = _Spec(_GC_ROWS)
    DIM = SPEC.DIM
    HEFF = True             # H = depth below the CoM where the contact NORMAL LINE crosses the CoM vertical (not the contact
                            # point): normal forces whose lines pass through the CoM (spheres) give no tipping lever; vertical walls
                            # (cylinders, boxes) -> the contact depth itself; plain contact depth blocked small spheres (H/rho .68).

    def act(self, obs, step):
        self._obs_c = obs
        return super().act(obs, step)

    def due_hook(self, due_f, cand, closed_f, v, half, pressed, n_air, gait):
        kH = self.p['k_H']
        if bool((kH > 0).any()):
            safe = self.tilt_safe(pressed, kH)
            self.n_tblk = getattr(self, 'n_tblk', 0) + (due_f & ~safe).float().sum(0)
            due_f = due_f & safe; closed_f = closed_f & safe
        return super().due_hook(due_f, cand, closed_f, v, half, pressed, n_air, gait)

    def tilt_safe(self, pressed, kH):
        obs = self._obs_c; c = obs['obj_pos']; Rm = q2m_xyzw(obs['obj_quat']); tips = self.hand.tips(obs)
        _, nh = self.geo(Rm, c, tips)
        pc = tips - self.hand.r[None][..., None] * nh - c[:, None]              # contact points - CoM (world)
        H = -pc[..., 2]; rho = pc[..., :2].norm(dim=-1).clamp(min=1e-3)
        if self.HEFF:           # depth of the NORMAL LINE's crossing with the CoM vertical (sphere: 0 = normals through the CoM; wall: H)
            nr = ((nh[..., :2] * pc[..., :2]).sum(-1) / rho).clamp(min=0.3)
            H = H + rho * nh[..., 2] / nr
        azn = torch.atan2(nh[..., 1], nh[..., 0])
        n = self.n; eye = torch.eye(4, dtype=torch.bool, device=self.d)
        rest = pressed[:, None, :] & ~eye[None]
        mg = max_gap(azn[:, None, :].expand(-1, 4, -1).reshape(-1, 4), rest.reshape(-1, 4)).reshape(n, 4)
        w = rest.float(); k = w.sum(-1).clamp(min=1.)
        Hr = (w * H[:, None, :]).sum(-1) / k; Rr = (w * rho[:, None, :]).sum(-1) / k
        kap = torch.sin(0.5 * self.p['gap_tol'])[:, None]
        thr = 2. * torch.acos((kH[:, None] * Hr.clamp(min=0.) / Rr - kap).clamp(-1., 1.))   # one-sided: never looser than pi + gap_tol
        self.dbg_tilt = dict(mg=mg, thr=thr, H=Hr, rho=Rr)
        return (mg <= thr) | (kH <= 0)[:, None]
