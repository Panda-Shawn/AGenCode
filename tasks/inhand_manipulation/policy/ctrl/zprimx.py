"""Generic fixes for pens about their own vertical axis; one code + one parameter set for both turning directions.
ZPrimX = ZPrimAx (= ZPrim + the generic axis frame; bit-identical to ZPrim on +-Z) + generic additions, each OFF at its default value
(defaults -> ZPrimX == ZPrimAx == ZPrim bit-for-bit):

 A1 ATTITUDE HOLD (k_att, d_att, mu_att).  Pen diagnosis: thin tall cylinders TIP (tilt 1.2-2.0 rad at the drop,
    mean max tilt 1-2 rad for r 8-15 mm): every contact sits in one horizontal ring (contact heights within +-4 mm), so the grasp
    resists tipping only through differences of the friction forces ALONG the axis k at contacts on opposite sides, whose lever arm
    is the object's radius (pen: 4-15 mm), and ZPrim never asks for such differences (its vertical feed-forward is proportional to the
    normal forces).  Here, forces f_k,i along k at the pressed contacts make the moment
        M = m g (k_att (a x k) - d_att w_perp)        a = the object's reference axis direction (the direction that was k at the
                                                      catch, carried by the object), w_perp = object angular velocity normal to k,
    with zero net force (sum f_k,i = 0): weighted least norm (weights N_i) in the plane normal to k, each |f_k,i| <= mu_att mu N_i.
    On any object it only acts on a tilt; k_att = d_att = 0 -> off.
 A2 TRANSFER ANGLES AS ARC LENGTHS (rho_ref).  The transfer's arrival tolerance tol_az and its azimuth step per control step d_az are
    angles about the axis, tuned on objects whose tip-centre contact radius rho (axis -> tip centre) is ~ 37-60 mm.  On a pen (rho
    17-28 mm) the same angle is a much shorter arc, while the object's centre wanders 4-7 mm (= 0.2-0.3 rad of azimuth at rho 22 mm):
    22-29 % of the transfers time out and the late finger rubs the pen backwards.  Here both are floored at the arc
    they span at rho_ref: per finger x_eff = x * max(1, rho_ref / rho_f) (rho_f = the finger's entry contact radius).  rho_ref = 0 ->
    off; rho_ref below the smallest rho of an object -> no change for that object.
 A3 SUPPORT AFTER BALANCING (k_sup2).  ZPrim sizes the squeeze before the horizontal balance; with HOME a 90 deg cross, a lifted
    finger's opposite partner is balanced to 0 and two fingers carry the weight (pens r 5-6: vertical slip while a finger transfers).
    Here the balanced normal forces are scaled up uniformly (net horizontal force stays 0) until mu sum N >= k_sup2 m g (each <= n_max).
    k_sup2 = 0 -> off.
 B1 +-Z: THE STAGGERED REGRASP LAYOUT IS NOT MIRRORED (no parameter; bug fix).  ZGen mirrored the initial-regrasp landing offsets for
    +Z (u_rg = -stroke RG_PHASE) together with the progress v = -u.  RG_PHASE (R -1/2, M -1/6, I +1/6, T +1/2 of the stroke) grows along
    the fingers' counter-clockwise order, so the gait's due order is the order of increasing v: for -Z R, M, I, T = counter-clockwise
    = AGAINST the rotation (each finger is due right after its clockwise neighbour, and the trailing finger's removal stays closed).
    Mirroring the offsets keeps the due order R, M, I, T for +Z, which is now WITH the rotation: removals of the trailing finger are
    open (88 % of alive time all fingers pressed, 'past & trailing-OPEN'; drops at step ~45 with the thumb in the
    air; v2 0 % on every family).  Here the layout is the same for both directions (u_rg = stroke RG_PHASE): with v = -u the due order
    for +Z is T, I, M, R = clockwise = against the +Z rotation, and the initial regrasp (order I, M, R, T, same targets) is identical
    to -Z's.  -Z: unchanged (bit-identical).
 B2 +Z WALKING-ARC PLACEMENT (dzp_i, dzp_m, dzp_r, dzp_t; default 0 = off; act ONLY for +Z, so -Z is bit-identical for ANY value).
    The walking arc of finger f is home_f +- stroke/2 and a gait landing is at the arc's end AHEAD of the rotation: -Z lands at
    home + stroke/2 and carries to home - stroke/2, +Z the reverse.  The HOME offsets daz_* were tuned for -Z: the -Z landing ends
    sit inside the reachable arcs while the carry ends sit at their edges (thumb: lands -83 deg, carried to -130 deg; reachable
    arc ~ -130..-75 deg).  For +Z the same arcs put the LANDINGS on those edges (thumb lands at -129.6 deg; zp2
    box_tr_00 trace: thumb landing error 53-69 mm -> it sits next to the ring, the index's removal is open -> 'past & trailing-open'
    stall).  Here home_f += dzp_f for +Z only: the commanded direction selects the arc placement, as it selects the frame direction.
    One code, one parameter set (the json holds dzp_* next to daz_*)."""
import math
import torch
from ctrl.spec import Spec
from ctrl.zfsm2 import G, RG_PHASE
from ctrl.zprim import ZPrim
from ctrl.zprimax import ZPrimAx
from ctrl.zgen import q2m_xyzw

X_EXTRA = [('k_att', 0., 0.3, 0.0), ('d_att', 0., 0.05, 0.0), ('mu_att', 0.05, 1.0, 0.5), ('rho_ref', 0., 0.08, 0.0), ('k_sup2', 0., 6., 0.0)]
X_EXTRA += [('dzp_i', -0.6, 0.6, 0.0), ('dzp_m', -0.6, 0.6, 0.0), ('dzp_r', -0.6, 0.6, 0.0), ('dzp_t', -0.6, 0.6, 0.0)]
# K1 adaptive swing clearance, K2 clearance-gated transfer, K3 deadlock breaker (shared, OFF at 0);
# +Z-only staggered-layout rotation pz_rot (0 = B1: T first due; 1 = I, 2 = M, 3 = R first) and initial-regrasp order mirror pz_rgo.
X_EXTRA += [('clr_ad', 0., 0.004, 0.0), ('clr_mx', 0.002, 0.02, 0.015), ('f_rub', 0.05, 1.0, 0.3), ('g_tr', 0., 1.5, 0.0), ('T_dl', 0., 60., 0.0),
            ('pz_rot', 0., 3.99, 0.0), ('pz_rgo', 0., 1., 0.0)]
# K4 direction-aware moment cancellation k_mo (OFF at 0)
X_EXTRA += [('k_mo', 0., 1.5, 0.0)]
# K5 reach-limited +Z arc shift dzp_rl (OFF at 0)
X_EXTRA += [('dzp_rl', 0., 1., 0.0)]
# +Z staggered layout u_rg / stroke (I, M, R, T) per rotation: the cyclic due order for +Z is T -> I -> M -> R; 'X first' = v_X = -1/2
PZ_TAB = [[1 / 6, -1 / 6, -0.5, 0.5],      # 0 T first (= B1: u = RG_PHASE)
          [0.5, 1 / 6, -1 / 6, -0.5],      # 1 I first (mirror of -Z's R first)
          [-0.5, 0.5, 1 / 6, -1 / 6],      # 2 M first
          [-1 / 6, -0.5, 0.5, 1 / 6]]      # 3 R first


class ZPrimX(ZPrimAx):
    SPEC = Spec([(k, lo, hi, ZPrim.SPEC.default[k]) for k, lo, hi in zip(ZPrim.SPEC.names, ZPrim.SPEC.lo.tolist(), ZPrim.SPEC.hi.tolist())] + X_EXTRA)
    DIM = SPEC.DIM

    def setup(self, obs):
        ZPrimAx.setup(self, obs)
        if self.ident and self.sm < 0: self.u_rg = -self.u_rg                         # B1: same staggered layout for +Z as for -Z
        if self.ident and self.sm < 0:                                                  # +Z layout rotation / regrasp order (OFF at 0)
            rot = self.p['pz_rot'].floor().long().clamp(0, 3)
            if bool((rot > 0).any()):
                tab = torch.tensor(PZ_TAB, device=self.d)
                self.u_rg = torch.where((rot > 0)[:, None], self.p['stroke'][:, None] * tab[rot], self.u_rg)
            if bool((self.p['pz_rgo'] >= 0.5).any()):
                mir = torch.tensor([2., 1., 0., 3.], device=self.d)[None].expand(self.n, 4)        # order R, M, I, T
                self.rg_pos = torch.where((self.p['pz_rgo'] >= 0.5)[:, None], mir, self.rg_pos.expand(self.n, 4))
        if self.sm < 0:                                                                 # B2: +Z only
            dzp = torch.stack([self.p['dzp_i'], self.p['dzp_m'], self.p['dzp_r'], self.p['dzp_t']], 1)
            if bool((dzp != 0).any()): self.home = self.home + dzp
            if self.ident and bool((dzp != 0).any()) and bool((self.p['dzp_rl'] > 0).any()):
                # K5: a +Z arc shift may not REDUCE the number of reachable arc ends (home +- (stroke/2 + lim) at the finger's entry
                # height on the offset surface, DLS IK from the entry joints = ZGen.reach): per env and finger the largest fraction
                # s in {1, .75, .5, .25} of dzp_f that keeps at least as many reachable ends as no shift (else s = 0).  Small objects
                # (+Z spheres r 22 mm lost 8-35 % with dzp_t -.2/-.25 -> 'drop') get a shorter shift; arcs already at the edge keep theirs.
                h0 = self.home - dzp
                Rq = q2m_xyzw(obs['obj_quat']); c0 = obs['obj_pos']
                fr = torch.tensor([1., .75, .5, .25, 0.], device=self.d); NF = fr.numel(); rep = 2 * NF
                half = 0.5 * self.p['stroke'] + self.p['lim']
                hc = h0[:, None, :] + fr[None, :, None] * dzp[:, None, :]                                     # (n,NF,4)
                ends = torch.stack([hc - half[:, None, None], hc + half[:, None, None]], 2).reshape(self.n * rep, 4)
                hh = self.hf[:, None, :].expand(self.n, rep, 4).reshape(-1, 4)
                pts, _, okc = self.cast(Rq.repeat_interleave(rep, 0), c0.repeat_interleave(rep, 0), hh, ends, self.rho_fb.repeat_interleave(rep, 0))
                ok = (self.reach(obs, pts, rep) & okc).view(self.n, NF, 2, 4).sum(2)                            # (n,NF,4)
                s = fr[(ok >= ok[:, -1:, :]).float().argmax(1)]                                               # (n,4)
                s = torch.where((self.p['dzp_rl'] > 0)[:, None], s, torch.ones_like(s))
                self.home = h0 + s * dzp; self.dzp_frac = s
                if __import__('os').environ.get('PRIM_DBG_K5'): print('K5 frac mean I,M,R,T', [round(float(x), 3) for x in s.mean(0)], 'ends ok(s=1,s=0)', ok[:, 0].float().mean(0).tolist(), ok[:, -1].float().mean(0).tolist(), flush=True)
        Rm0 = q2m_xyzw(obs['obj_quat'])
        self.a0 = (Rm0.transpose(-1, -2) @ self.kw[:, None]).squeeze(-1)               # (n,3) object-frame direction of k at entry
        self.att_on = bool(((self.p['k_att'] > 0) | (self.p['d_att'] > 0)).any())
        self.sup_on = bool((self.p['k_sup2'] > 0).any())
        self.ca_on = bool((self.p['clr_ad'] > 0).any()); self.gt_on = bool((self.p['g_tr'] > 0).any())
        self.dl_on = bool((self.p['T_dl'] > 0).any()); self.n_dl = torch.zeros(self.n, device=self.d)
        self.mo_on = bool((self.p['k_mo'] > 0).any())
        if bool((self.p['rho_ref'] > 0).any()):
            sc = (self.p['rho_ref'][:, None] / self.rho_fb.clamp(min=1e-3)).clamp(min=1.)
            self.tol_f = self.p['tol_az'][:, None] * sc; self.daz_f = self.p['d_az'][:, None] * sc

    def normal_hook(self, Nn, pf, m, mu):
        if not self.sup_on: return Nn
        from ctrl.zfsm2 import G as G_
        sup = mu * Nn.sum(1); need = self.p['k_sup2'] * m * G_
        sc = torch.where(sup > 1e-6, (need / sup.clamp(min=1e-6)).clamp(min=1.), torch.ones_like(sup))
        return torch.minimum(Nn * sc[:, None], self.p['n_max'][:, None]) * pf

    def force_hook(self, f, L):
        if not self.att_on: return f
        p = self.p; k = self.kw; n = self.n
        Rm, rc, Nn, pf, m, mu = L['Rm'], L['rc'], L['Nn'], L['pf'], L['m'], L['mu']
        a = (Rm @ self.a0[..., None]).squeeze(-1)                                        # reference axis, world
        tv = torch.linalg.cross(a, k.expand_as(a), dim=-1)                               # rotation that brings a back onto k
        w = L['obs']['obj_angvel']; wp = w - (w @ k)[:, None] * k
        M = (m * G)[:, None] * (p['k_att'][:, None] * tv - p['d_att'][:, None] * wp)       # (n,3), normal to k
        B = torch.linalg.cross(rc, k.expand_as(rc), dim=-1)                              # (n,4,3) moment of a unit force along k
        e1, e2 = self.Rf[0], self.Rf[1]
        A = torch.stack([B @ e1, B @ e2, torch.ones_like(B[..., 0])], 1)                 # (n,3,4)
        b = torch.stack([M @ e1, M @ e2, torch.zeros_like(M[:, 0])], 1)                  # (n,3)
        W = Nn * pf + 1e-4
        AW = A * W[:, None, :]
        S = AW @ A.transpose(1, 2) + 1e-9 * torch.eye(3, device=self.d)
        y = torch.linalg.solve(S, b[..., None]).squeeze(-1)
        fk = (AW.transpose(1, 2) @ y[..., None]).squeeze(-1)                             # (n,4)
        cap = p['mu_att'][:, None] * mu[:, None] * Nn
        fk = torch.maximum(torch.minimum(fk, cap), -cap) * pf
        self.dbg_att = dict(tilt=torch.asin(tv.norm(dim=-1).clamp(max=1.)), fk=fk)
        return f + fk[..., None] * k

    def clr_hook(self, nph, cf, land, clr):
        """K1: a finger in LIFT / TRANSFER that still touches the object (|f_c| > f_rub) raises its swing clearance by clr_ad per step (up to
        clr_mx); reset at its landing (as ZGen v6 CLR_ADAPT).  Swinging fingers that rub drag the object against the rotation (friction ~ mu)."""
        if not self.ca_on: return clr
        from ctrl.zfsm2 import LIFT as L_, TRANSFER as T_
        p = self.p
        touch = ((nph == L_) | (nph == T_)) & (cf > p['f_rub'][:, None]) & (p['clr_ad'] > 0)[:, None]
        self.clr_x = torch.where(land, torch.zeros_like(self.clr_x),
                                 torch.where(touch, torch.minimum(self.clr_x + p['clr_ad'][:, None], p['clr_mx'][:, None]), self.clr_x))
        return p['clear'][:, None] + self.clr_x

    def tr_hook(self, gap, clr):
        """K2: the transfer's azimuth step scales with the finger's gap to the surface, smooth up to g_tr * clearance: no sliding along
        the surface while touching (the finger first leaves it)."""
        if not self.gt_on: return self.daz_f
        g = self.p['g_tr'][:, None]
        sc = torch.where(g > 0, (gap / (g * clr).clamp(min=1e-4)).clamp(0., 1.), torch.ones_like(gap))
        return self.daz_f * sc

    def mn_hook(self, M_N, M_des, gait):
        """K4: the tangential feed-forward cancels only k_tff (frozen .135) of the moment M_N of the commanded normal forces about the axis.
        On round sections M_N ~ 0; on flat faces the normals miss the axis and M_N can oppose the commanded rotation (a brake that the
        pressed fingers must hold through their stiffness).  Here the OPPOSING part of M_N (sgn * min(0, sgn M_N)) is additionally
        cancelled with weight k_mo while the gait runs (k_mo = 1 - k_tff -> fully); the assisting part is left as is."""
        if not self.mo_on: return M_des
        opp = self.sgn * (self.sgn * M_N).clamp(max=0.)
        return M_des - self.p['k_mo'] * opp * gait.float()

    def due_hook(self, due_f, cand, closed_f, v, half, pressed, n_air, gait):
        """K3: DEADLOCK BREAKER.  All fingers pressed, a finger past its arc end (frame blocked) and the most trailing finger's removal
        open for T_dl consecutive steps -> any pressed finger whose removal is closed may be removed (the most trailing of them is
        chosen; it lands at its landing end).  The new contact may close the trailing finger's removal."""
        if not self.dl_on: return due_f
        p = self.p
        past = ((v < -half[:, None] - p['lim'][:, None]) & pressed).any(1)
        tr = torch.where(pressed, v, torch.full_like(v, 9.)).argmin(1)
        dl = gait & (n_air == 0) & past & ~closed_f[self.ar, tr] & (p['T_dl'] > 0)
        self.n_dl = torch.where(dl, self.n_dl + 1, torch.zeros_like(self.n_dl))
        brk = dl & (self.n_dl >= p['T_dl'])
        return due_f | (brk[:, None] & cand & closed_f)
