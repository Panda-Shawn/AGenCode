"""Horizontal-axis variant.  ZPrimAx = ZPrim (the same code, same 47 parameters, no new
parameter) about an ARBITRARY fixed world axis, with a generic axis frame:
  frame   axis_frame(target_axis) : k = sgn * target axis, sgn chosen so that k points up (horizontal axes: sgn =
          sign(sum(axis))); e1 = unit projection of world x (world y if k ~ x) onto the plane normal to k, e2 = k x e1.  th_v grows
          along sgn (as ZGen), progress mirror sm = -sgn.  For the vertical axes the frame is the identity and every transform below
          is skipped: ZPrimAx == ZPrim bit-for-bit (actions checked step by step).
  KINEMATICS in (e1, e2, k): tip / anchor azimuths and heights (psi, hf, az, az_a, h_rel), measured rotation th_obj (rotation vector
          . k), the virtual frame th_v about k, the offset-surface ray casts (ray from c + h k toward e1 cos az + e2 sin az; fallback
          circle rho_fb where the ray origin is outside), swing paths, corner-aware landing (corner directions in the frame), and the
          tangential feed-forward (tangents in the frame plane, moment about k; its force residual is the normals' frame-plane
          residual WITHOUT its vertical part, so the tangential forces add no net vertical force to the vertical feed-forward).
  HOLDING / GRAVITY in the world frame (ZAx v2): reference centre c_ref and the post-catch lift (world z), sag guard ok_h, centre
          gains (kc, kc, kz), REMOVE closure on the HORIZONTAL azimuths of the contact normals, squeeze balanced in the horizontal
          plane, vertical feed-forward w_ff m g minus the normals' lift, lift cap.
  HOME    vertical axes: ZPrim (ZFsm2 constants + daz_* - home_yaw).  Non-vertical axes: ZAx's near-horizontal rule = the reset contact
          azimuths in the frame + daz_*, staggered regrasp phases (RG_PHASE values) assigned in increasing frame-azimuth order,
          mirrored for sm < 0.
Known limitation (not fixed): a contact on a face perpendicular to k (cylinder end cap / box end face lying along
k) has no ray from the axis that ends on it; its carry target follows ZGen's ray rule (inside the cap plane the ray ends on the rim)."""
import math
import torch
from ctrl.zfsm2 import wrap, smooth, max_gap, G, PRESSED, LIFT, TRANSFER, DESCEND, RG_PHASE
from ctrl.zgen import ZGen, q2m_xyzw
from ctrl.zprim import ZPrim
from ctrl.zsph2 import rotvec_xyzw


def axis_frame(t):
    """Axis frame: -> sgn, Rf (rows e1, e2, k)."""
    t = torch.tensor([float(x) for x in t], dtype=torch.float64); t = t / t.norm()
    if t[2] > 1e-3: sgn = 1.
    elif t[2] < -1e-3: sgn = -1.
    else: sgn = -1. if float(t.sum()) < 0 else 1.
    k = sgn * t
    r = torch.tensor([1., 0., 0.], dtype=torch.float64) if abs(float(k[0])) < 0.9 else torch.tensor([0., 1., 0.], dtype=torch.float64)
    e1 = r - (r @ k) * k; e1 = e1 / e1.norm(); e2 = torch.linalg.cross(k, e1)
    return sgn, torch.stack([e1, e2, k]).float()


class ZPrimAx(ZPrim):
    SPEC = ZPrim.SPEC
    DIM = SPEC.DIM

    def __init__(self, fx, priv, theta=None):
        sgn, Rf = axis_frame(fx['target_axis'])
        super().__init__(dict(fx, target_axis=[0., 0., -1.]), priv, theta)      # ZGen v1 asserts a vertical axis; sgn / frame below
        self.fx = fx; d = self.d
        self.sgn = sgn; self.sm = -sgn
        self.Rf = Rf.to(d); self.kw = self.Rf[2].clone()
        self.ident = bool(torch.allclose(Rf, torch.eye(3), atol=1e-7))
        self.vert = abs(float(Rf[2, 2])) > 0.999

    def force_hook(self, f, L):         # extra contact forces of subclasses (ZPrimX); identity here
        return f

    def normal_hook(self, Nn, pf, m, mu):  # balanced normal forces -> subclasses (ZPrimX); identity here
        return Nn

    def clr_hook(self, nph, cf, land, clr):  # swing clearance after the phase events (ZPrimX K1); identity here
        return clr

    def tr_hook(self, gap, clr):            # per-finger transfer azimuth step (ZPrimX K2); identity here
        return self.daz_f

    def mn_hook(self, M_N, M_des, gait):   # target moment of the tangential feed-forward -> subclasses (ZPrimX K4); identity here
        return M_des

    def due_hook(self, due_f, cand, closed_f, v, half, pressed, n_air, gait):   # gait removal candidates (ZPrimX K3); identity
        return due_f

    def tf(self, v):                    # world -> frame (row vectors)
        return v if self.ident else v @ self.Rf.T

    def cast(self, Rm, c, h, az, rho_fb):
        if self.ident: return ZGen.cast(self, Rm, c, h, az, rho_fb)
        u = torch.stack([torch.cos(az), torch.sin(az), torch.zeros_like(az)], -1) @ self.Rf     # frame -> world
        o = h[..., None] * self.kw
        ol = o @ Rm; ul = u @ Rm
        no = ol @ self.hn.T - self.hd; nu = ul @ self.hn.T
        t = torch.where(nu > 1e-6, -no / nu.clamp(min=1e-6), torch.full_like(nu, 1e3))
        tmin, j = t.min(-1)
        ok = (no < 0).all(-1) & (tmin < 0.3)
        pt = torch.where(ok[..., None], c[:, None] + o + tmin[..., None] * u, c[:, None] + o + rho_fb[..., None] * u)
        nw = torch.where(ok[..., None], self.hn[j] @ Rm.transpose(-1, -2), u)
        return pt, nw, ok

    def land_az(self, Rm, az_nom):
        if self.ident: return ZPrim.land_az(self, Rm, az_nom)
        p = self.p
        if self.cdir.shape[0] == 0: return az_nom
        cw = self.Rf @ (Rm @ self.cdir.T)                                       # (n,3,Kc) corner directions in the frame
        azc = torch.atan2(cw[:, 1], cw[:, 0])
        k = torch.linspace(-1., 1., self.NA_LAND, device=self.d)
        k = k[torch.argsort(k.abs(), stable=True)]
        cand = az_nom[..., None] + p['w_land'][:, None, None] * k[None, None]
        clr = wrap(cand[..., None] - azc[:, None, None, :]).abs().amin(-1)
        ok = clr >= p['a_corner'][:, None, None]
        first_ok = torch.where(ok.any(-1), ok.float().argmax(-1), clr.argmax(-1))
        return cand.gather(-1, first_ok[..., None]).squeeze(-1)

    def setup(self, obs):
        ZPrim.setup(self, obs)                                                  # identity frame: exactly ZPrim
        self.tol_f = self.p['tol_az'][:, None].expand(self.n, 4); self.daz_f = self.p['d_az'][:, None].expand(self.n, 4)   # per finger (ZPrimX)
        if self.ident: return
        n, d, p = self.n, self.d, self.p
        c = obs['obj_pos']; Rm = q2m_xyzw(obs['obj_quat']); tips = self.hand.tips(obs)
        sd, nw = self.geo(Rm, c, tips)
        rel = self.tf(tips - sd[..., None] * nw - c[:, None])                   # tip centres on the offset surface, frame
        self.rho_fb = rel[..., :2].norm(dim=-1).clamp(min=0.01)
        self.psi = torch.atan2(rel[..., 1], rel[..., 0]); self.hf = rel[..., 2].clone()
        if self.vert:
            self.home = wrap(self.home - float(self.fx.get('home_yaw', 0.0)))   # (only +-Z are vertical: identity, never reached)
            u_walk = torch.stack([p['stroke'] * RG_PHASE[f] for f in range(4)], 1)
        else:                                                                   # ZAx near-horizontal rule
            daz = torch.stack([p['daz_i'], p['daz_m'], p['daz_r'], p['daz_t']], 1)
            self.home = self.psi.clone() + daz
            order = torch.remainder(self.psi, 2 * math.pi).argsort(1)
            ph = torch.tensor(sorted(RG_PHASE.values()), device=d)
            u_walk = torch.zeros(n, 4, device=d).scatter_(1, order, ph[None].expand(n, -1).contiguous()) * p['stroke'][:, None]
        self.u_rg = u_walk * (1. if self.sm > 0 else -1.)
        _, _, ok = self.cast(Rm, c, self.hf, self.psi, self.rho_fb)
        azn = torch.atan2(nw[..., 1], nw[..., 0]); allp = torch.ones(n, 4, dtype=torch.bool, device=d)
        eye = torch.eye(4, dtype=torch.bool, device=d)
        g3 = max_gap(azn[:, None, :].expand(-1, 4, -1).reshape(-1, 4), (allp[:, None, :] & ~eye[None]).reshape(-1, 4)).reshape(n, 4)
        nk = (nw @ self.kw)                                                     # contact normals . k (end-cap contacts ~ +-1)
        self.entry = dict(geo_ok=ok.all(1), gap4=max_gap(azn, allp), gap3_min=g3.min(1).values, gap3_max=g3.max(1).values,
                          sd_mm=sd * 1000, nz=nw[..., 2], h=self.hf.clone(), rho=self.rho_fb.clone(), nk=nk,
                          cap=(nk.abs() > 0.9), dev_home=wrap(self.psi - self.home).abs().amax(1))

    def act(self, obs, step):
        if not self.init:
            self.setup(obs); self.az_nom = self.az1.clone()
        p = self.p; h = self.hand; n = self.n; ar = self.ar; dt = self.dt; d = self.d
        c = obs['obj_pos']; Rm = q2m_xyzw(obs['obj_quat']); tips = h.tips(obs); rel = tips - c[:, None]
        relf = self.tf(rel)
        az = torch.atan2(relf[..., 1], relf[..., 0])
        qn = obs['obj_quat']; rv = rotvec_xyzw(self.q_prev, qn)
        self.th_obj = self.th_obj + (rv[:, 2] if self.ident else rv @ self.kw); self.q_prev = qn.clone()
        cf = h.cforce(obs).norm(dim=-1)
        S = p['stroke']; half = 0.5 * S
        K = torch.stack([p['kc'], p['kc'], p['kz']], 1)
        ta, Ja = h.fk(obs, self.a); rel_a = self.tf(ta - c[:, None]); az_a = torch.atan2(rel_a[..., 1], rel_a[..., 0])
        r_t = h.r[None]
        gap, nh = self.geo(Rm, c, tips)
        rho_fb = self.rho_fb
        # ---------------- CATCH -> SETTLE(4)
        sett = (~self.caught) & (step >= p['start'])
        if sett.any():
            self.c_ref[sett] = c[sett]; self.c_ref[sett, 2] -= p['dz_ref'][sett]
            self.z_set[sett] = self.c_ref[sett, 2]; self.t_set[sett] = float(step)
            cv = self.c_ref + K * (self.c_ref - c)
            self.psi[sett] = (az_a - self.th_v[:, None])[sett]
            self.hf[sett] = ((ta[..., 2] - cv[:, 2:3]) if self.ident else self.tf(ta - cv[:, None])[..., 2])[sett]; self.caught |= sett
        lz = self.z_set + (p['z_safe'] - self.z_set).clamp(min=0) * smooth((step - self.t_set) / p['lift_T'])
        self.c_ref[:, 2] = torch.where(self.caught, lz, self.c_ref[:, 2])
        cv = self.c_ref + K * (self.c_ref - c)
        cvf = self.tf(cv); cf_ = self.tf(c)
        h_rel = cvf[:, 2:3] + self.hf - cf_[:, 2:3]
        gait = self.cnt >= 4
        ph = self.ph; s = self.s
        # ---------------- landing azimuth of fingers in the air (corner-aware)
        air0 = ph != PRESSED
        if air0.any():
            self.az1 = torch.where(air0, self.land_az(Rm, self.az_nom), self.az1)
        # ---------------- swing phase events
        P1, N1, _ = self.cast(Rm, c, h_rel, self.az1, rho_fb)
        T1 = self.tf(P1 + p['clear'][:, None, None] * N1 - c[:, None])
        az_T1 = torch.atan2(T1[..., 1], T1[..., 0])
        clr = p['clear'][:, None] + self.clr_x
        to_tr = (ph == LIFT) & ((gap >= p['g_lift'][:, None] * clr) | (s >= p['T_lift'][:, None]))
        to_de = (ph == TRANSFER) & ((wrap(az - az_T1).abs() < self.tol_f) | (s >= p['T_tr'][:, None]))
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
        clr = self.clr_hook(nph, cf, land, clr)
        s = torch.where(nph != ph, torch.zeros_like(s), s); ph = nph
        pressed = ph == PRESSED; n_air = (~pressed).sum(1)
        u = wrap(self.psi + self.th_v[:, None] - self.home)
        v = u if self.sm > 0 else -u
        # ---------------- REMOVE (world: horizontal closure of the contact normals)
        azn = torch.atan2(nh[..., 1], nh[..., 0])
        cand = pressed & (self.since >= p['T_dw'][:, None])
        eye = torch.eye(4, dtype=torch.bool, device=d)
        rest = pressed[:, None, :] & ~eye[None]
        mg = max_gap(azn[:, None, :].expand(-1, 4, -1).reshape(-1, 4), rest.reshape(-1, 4)).reshape(n, 4)
        closed_f = mg <= math.pi + p['gap_tol'][:, None]
        m = self.priv.mass; mu = self.priv.mu
        due_f = cand & closed_f & (v <= -half[:, None] + 0.02)
        due_f = self.due_hook(due_f, cand, closed_f, v, half, pressed, n_air, gait)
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
        dzf = self.tr_hook(gap, clr)
        az_tr = torch.where(wrap(self.az1 - az_a).abs() <= dzf, self.az1, az_a + torch.sign(wrap(self.az1 - az_a)) * dzf)
        az_sw = torch.where(ph == LIFT, az_a, torch.where(ph == TRANSFER, az_tr, self.az1))
        Ps, Ns, _ = self.cast(Rm, c, h_rel, az_sw, rho_fb)
        off = torch.where(ph == DESCEND, -p['dive'][:, None], clr)
        sw = Ps + off[..., None] * Ns
        des = torch.where(pressed[..., None], des, sw)
        # ---------------- contact forces (world): squeeze balanced in the horizontal plane + vertical feed-forward + lift cap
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
        Nn = self.normal_hook(Nn, pf_, m, mu)
        wn0 = (Nn * (-nh[..., 2])).sum(1)
        lc = p['k_lc'] * m * G
        Nn = Nn * torch.where((p['k_lc'] > 0) & (wn0 > lc), lc / wn0.clamp(min=1e-6), torch.ones_like(wn0))[:, None]
        wn = (Nn * (-nh[..., 2])).sum(1, keepdim=True)
        fz = (p['w_ff'][:, None] * (m * G)[:, None] - wn) * Nn / Nn.sum(1, keepdim=True).clamp(min=1e-6)
        f = -Nn[..., None] * nh + fz[..., None] * self.zup[None, None]
        rc = tips - r_t[..., None] * nh - c[:, None]                                   # contact points - CoM
        M_des = self.sgn * p['k_drive'] * lead.clamp(min=0) * gait.float()
        Ls = 0.03
        if self.ident:          # = ZPrim (vertical axis)
            nhh = torch.nn.functional.normalize(nh[..., :2], dim=-1)
            e = torch.stack([-nhh[..., 1], nhh[..., 0]], -1)
            me = rc[..., 0] * e[..., 1] - rc[..., 1] * e[..., 0]
            fN = -Nn[..., None] * nh
            M_N = (rc[..., 0] * fN[..., 1] - rc[..., 1] * fN[..., 0]).sum(1)
            F_N = fN[..., :2].sum(1)
            Bm = torch.stack([e[..., 0], e[..., 1], me / Ls], 1)
            e3 = torch.cat([e, torch.zeros_like(e[..., :1])], -1)
        else:                   # frame plane: tangents normal to k, moment about k, residual without its vertical part
            kk = self.kw
            nper = nh - (nh @ kk)[..., None] * kk
            nhh = torch.nn.functional.normalize(nper, dim=-1)
            e3 = torch.linalg.cross(kk.expand_as(nhh), nhh, dim=-1)
            me = torch.linalg.cross(rc, e3, dim=-1) @ kk
            fN = -Nn[..., None] * nh
            M_N = (torch.linalg.cross(rc, fN, dim=-1) @ kk).sum(1)
            FNw = fN.sum(1); FNw = FNw - FNw[:, 2:3] * self.zup[None]
            F_N = self.tf(FNw)[:, :2]
            Bm = torch.stack([e3 @ self.Rf[0], e3 @ self.Rf[1], me / Ls], 1)
        M_des = self.mn_hook(M_N, M_des, gait)
        b = torch.stack([-p['k_tff'] * F_N[:, 0], -p['k_tff'] * F_N[:, 1], (-p['k_tff'] * M_N + M_des) / Ls], 1)
        Wt = Nn * pf_ + 1e-4
        Mt = (Bm * Wt[:, None]) @ Bm.transpose(1, 2) + 1e-6 * self.eye3
        yv = torch.linalg.solve(Mt, b[..., None]).squeeze(-1)
        Tt = Wt * (Bm.transpose(1, 2) @ yv[..., None]).squeeze(-1)
        cap = p['mu_tff'][:, None] * mu[:, None] * Nn
        Tt = torch.maximum(torch.minimum(Tt, cap), -cap) * pf_
        f = f + Tt[..., None] * e3
        f = self.force_hook(f, dict(obs=obs, Rm=Rm, c=c, rc=rc, nh=nh, Nn=Nn, pf=pf_, m=m, mu=mu, gait=gait, step=step, n_air=n_air))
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
        # ---------------- clocks / debug (frame quantities)
        self.s = s + 1; self.since = self.since + 1; self.dwell = self.dwell + (n_air == 0).float()
        fsw = (~pressed).float().argmax(1)
        desf = self.tf(des - c[:, None])
        self.dbg = dict(swing=n_air > 0, f_sw=fsw, cnt=self.cnt.clone(), N=Nn, T=Tt, M_N=M_N, cf=cf, u=u, lead=lead, adv=adv, past=past, ph=ph.clone(),
                        v=v, closed=closed_f, okh=ok_h, azn=azn, gait=gait, stop=self.stop.clone(), frozen=self.frozen.clone(),
                        gap=gap, hz=relf[..., 2], err=(des - tips).norm(dim=-1), az=az, az1=self.az1.clone(),
                        des_az=torch.atan2(desf[..., 1], desf[..., 0]), des_r=desf[..., :2].norm(dim=-1) - rho_fb, des_h=desf[..., 2],
                        th_obj=self.th_obj.clone(), nk=nh @ self.kw)
        act = (24 * (tgt - obs['tgt'])).clamp(-1, 1)
        return act
