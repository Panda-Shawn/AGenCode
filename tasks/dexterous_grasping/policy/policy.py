"""Scripted closed-loop grasp policy for the XHand (no learning).

Planner: voxelised kinematic closing sweeps.
  * Every digit (thumb + 4 fingers) has a precomputed joint grid; the hand-frame
    voxels occupied by each grid configuration are stored as bitsets.
  * For a candidate wrist pose (yaw, tilt, translation) the object is column
    filled (solid), dilated (descent clearance) and the clutter/table are
    voxelised; one bitwise OR per digit yields the colliding configurations.
  * Each digit closes along straight joint-space paths: pre-shape (outside the
    descent-dilated object), first contact, and squeeze beyond contact.
  * Grasps are scored by friction-cone opposition of thumb vs finger contacts,
    the number of finger contacts, contact heights, centre-of-mass offset and
    clearance from clutter and table.
Controller: rise / rotate / translate above the grasp pose, pre-shape, descend,
synchronised closing, squeeze, lift with xy correction, hold; re-plan when the
object moved before closing or did not follow the lift.
"""
import math
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

VOX = 0.005
GLO = np.array([-0.12, -0.05, -0.28])
GN = np.array([48, 56, 84])
NCELL = int(GN[0] * GN[1] * GN[2])
STEP = 0.1
THUMB_LINKS = ['right_hand_thumb_rota_link1', 'right_hand_thumb_rota_link2', 'right_hand_thumb_rota_tip']
FINGERS = [('right_hand_index_rota_link1', 'right_hand_index_rota_link2', 10, 11),
           ('right_hand_mid_link1', 'right_hand_mid_link2', 12, 13),
           ('right_hand_ring_link1', 'right_hand_ring_link2', 14, 15),
           ('right_hand_pinky_link1', 'right_hand_pinky_link2', 16, 17)]
THUMB_BEND = 1.83
TILTS = (0.0, 0.3)
CACHE = {}


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def rot_x(b):
    c, s = math.cos(b), math.sin(b)
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def hand_R(yaw, tilt=0.0):
    """world_from_hand rotation: palm down, yaw about world z, tilt about hand x."""
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[-c, 0.0, s], [-s, 0.0, -c], [0.0, -1.0, 0.0]])
    return R @ rot_x(tilt)


def lin_ids(pts):
    ijk = np.floor((pts - GLO) / VOX).astype(np.int64)
    ok = np.all((ijk >= 0) & (ijk < GN), axis=1)
    ijk = ijk[ok]
    return (ijk[:, 0] * GN[1] + ijk[:, 1]) * GN[2] + ijk[:, 2]


class Model:
    """Hand-frame digit occupancy bitsets and paths (built once per process)."""

    def __init__(self, geometry):
        self.g = geometry
        desc = geometry.description
        q0 = np.zeros(18)
        q0[3] = math.pi / 2
        q0[6] = THUMB_BEND
        T0 = geometry.transforms(q0)
        self.Hinv = np.linalg.inv(T0['right_hand_link'])
        surf = {k: np.asarray(v, float) for k, v in desc['surface'].items()}
        self.surf = surf
        # fixed parts: palm + thumb bend link at the fixed bend angle
        fixed = []
        for n in ['right_hand_link', 'right_hand_thumb_bend_link']:
            M = self.Hinv @ T0[n]
            fixed.append(surf[n][::2] @ M[:3, :3].T + M[:3, 3])
        self.fixed = np.concatenate(fixed)
        self.fixed_ids = np.unique(lin_ids(self.fixed))
        self.fixed_low = [float(np.min(-math.cos(b) * self.fixed[:, 1] + math.sin(b) * self.fixed[:, 2])) for b in TILTS]
        self.digits = []
        # thumb grid
        r1 = np.round(np.arange(-1.05, 1.5701, STEP), 4)
        r2 = np.round(np.arange(-0.175, 1.8301, STEP), 4)
        cfg = np.array([(a, b) for a in r1 for b in r2])
        self.digits.append(self.build_digit('thumb', [7, 8], cfg, (len(r1), len(r2)), THUMB_LINKS,
                                       [(1, 0), (1, 1), (2, 1), (1, 2)]))
        jj = np.round(np.arange(0.0, 1.9201, STEP), 4)
        cfg = np.array([(a, b) for a in jj for b in jj])
        for l1, l2, a, b in FINGERS:
            self.digits.append(self.build_digit(l1, [a, b], cfg, (len(jj), len(jj)), [l1, l2],
                                           [(1, 0), (1, 1), (2, 1), (1, 2)]))

    def build_digit(self, name, joints, cfg, shape, links, dirs):
        n = len(cfg)
        pts_all = []
        for c in cfg:
            q = np.zeros(18)
            q[3] = math.pi / 2
            q[6] = THUMB_BEND
            q[joints[0]] = c[0]
            q[joints[1]] = c[1]
            T = self.g.transforms(q)
            ps = []
            for l in links:
                M = self.Hinv @ T[l]
                sub = self.surf[l][::4] if len(self.surf[l]) > 64 else self.surf[l]
                ps.append(sub @ M[:3, :3].T + M[:3, 3])
            pts_all.append(np.concatenate(ps))
        pts_all = np.array(pts_all)  # n, k, 3
        k = pts_all.shape[1]
        ids = np.full((n, k), -1, np.int64)
        ijk = np.floor((pts_all - GLO) / VOX).astype(np.int64)
        ok = np.all((ijk >= 0) & (ijk < GN), axis=2)
        lin = (ijk[..., 0] * GN[1] + ijk[..., 1]) * GN[2] + ijk[..., 2]
        ids[ok] = lin[ok]
        cfg_idx = np.repeat(np.arange(n), k)
        flat = ids.ravel()
        m = flat >= 0
        pairs = np.unique(np.stack([flat[m], cfg_idx[m]], 1), axis=0)
        used, inv = np.unique(pairs[:, 0], return_inverse=True)
        mat = np.zeros((len(used), n), bool)
        mat[inv, pairs[:, 1]] = True
        bits = np.packbits(mat, axis=1)
        lut = np.full(NCELL, -1, np.int32)
        lut[used] = np.arange(len(used), dtype=np.int32)
        # paths over the grid
        A, B = shape
        paths = []
        for d in dirs:
            for i in range(A):
                for j in range(B):
                    if 0 <= i - d[0] < A and 0 <= j - d[1] < B:
                        continue
                    seq = []
                    a, b = i, j
                    while a < A and b < B:
                        seq.append(a * B + b)
                        a += d[0]
                        b += d[1]
                    if len(seq) >= 4:
                        paths.append(seq)
        L = max(len(p) for p in paths)
        P = np.full((len(paths), L), -1, np.int64)
        for r, p in enumerate(paths):
            P[r, :len(p)] = p
        low = [np.min(-math.cos(b) * pts_all[:, :, 1] + math.sin(b) * pts_all[:, :, 2], axis=1) for b in TILTS]
        return dict(name=name, joints=joints, cfg=cfg, n=n, bits=bits, lut=lut, pts=pts_all, ids=ids,
                    paths=P, valid=P >= 0, pc=np.where(P >= 0, P, 0), plen=np.array([len(p) for p in paths]),
                    shape=shape, low=low)

    @staticmethod
    def mask(dg, cells):
        r = dg['lut'][cells]
        r = r[r >= 0]
        if len(r) == 0:
            return np.zeros(dg['n'], bool)
        m = np.bitwise_or.reduce(dg['bits'][r], axis=0)
        return np.unpackbits(m)[:dg['n']].astype(bool)


def grid_shell(P, cell, dil=0, up=0.0, zfloor=None, thick=2):
    """Column-filled occupancy of a point set (world frame); centres of the outer shell voxels."""
    if len(P) == 0:
        return np.zeros((0, 3))
    lo = np.r_[P[:, :2].min(0) - (dil + 2) * cell]
    ij = np.floor((P[:, :2] - lo) / cell).astype(int)
    shp = ij.max(0) + dil + 3
    top = np.full(shp, -np.inf)
    bot = np.full(shp, np.inf)
    np.maximum.at(top, (ij[:, 0], ij[:, 1]), P[:, 2])
    np.minimum.at(bot, (ij[:, 0], ij[:, 1]), P[:, 2])
    if dil > 0:
        t2, b2 = top.copy(), bot.copy()
        for di in range(-dil, dil + 1):
            for dj in range(-dil, dil + 1):
                if di * di + dj * dj > dil * dil + 0.5:
                    continue
                sh_t = np.full(shp, -np.inf)
                sh_b = np.full(shp, np.inf)
                a0, a1 = max(0, di), shp[0] + min(0, di)
                b0, b1 = max(0, dj), shp[1] + min(0, dj)
                sh_t[a0:a1, b0:b1] = top[a0 - di:a1 - di, b0 - dj:b1 - dj]
                sh_b[a0:a1, b0:b1] = bot[a0 - di:a1 - di, b0 - dj:b1 - dj]
                t2 = np.maximum(t2, sh_t)
                b2 = np.minimum(b2, sh_b)
        top, bot = t2, b2
    top = top + up
    if zfloor is not None:
        bot = np.where(np.isfinite(bot), np.minimum(bot, zfloor), bot)
    z0 = float(np.min(bot[np.isfinite(bot)]))
    z1 = float(np.max(top[np.isfinite(top)]))
    nz = int(math.floor((z1 - z0) / cell)) + 1
    zs = z0 + np.arange(nz) * cell
    occ = (zs[None, None, :] >= bot[:, :, None] - 1e-9) & (zs[None, None, :] <= top[:, :, None] + 1e-9)
    inner = occ.copy()
    for _ in range(thick):
        e = inner.copy()
        e[1:] &= inner[:-1]
        e[:-1] &= inner[1:]
        e[:, 1:] &= inner[:, :-1]
        e[:, :-1] &= inner[:, 1:]
        e[:, :, 1:] &= inner[:, :, :-1]
        e[:, :, :-1] &= inner[:, :, 1:]
        e[0] = False
        e[-1] = False
        e[:, 0] = False
        e[:, -1] = False
        e[:, :, -1] = False
        inner = e
    I, J, K = np.nonzero(occ & ~inner)
    return np.stack([lo[0] + (I + 0.5) * cell, lo[1] + (J + 0.5) * cell, zs[K]], 1)


def normals(P, k=10):
    tree = cKDTree(P)
    _, nb = tree.query(P, k=min(k, len(P)))
    Q = P[nb] - P[nb].mean(1, keepdims=True)
    C = np.einsum('nki,nkj->nij', Q, Q)
    w, V = np.linalg.eigh(C)
    n = V[:, :, 0]
    c = P.mean(0)
    s = np.sign(np.sum(n * (P - c), 1))
    s[s == 0] = 1
    n = n * s[:, None]
    bottom = P[:, 2] < P[:, 2].min() + 0.004
    n[bottom] = np.array([0, 0, -1.0])
    return n, tree


def cell_ids(F):
    ijk = np.floor(F).astype(np.int64)
    ok = np.all((ijk >= 0) & (ijk < GN), axis=1)
    ijk = ijk[ok]
    return (ijk[:, 0] * GN[1] + ijk[:, 1]) * GN[2] + ijk[:, 2]


class Planner:
    def __init__(self, model):
        self.m = model

    def plan(self, P, E, q):
        top = float(P[:, 2].max())
        bot = float(P[:, 2].min())
        ztab = float(np.percentile(E[:, 2], 2)) if len(E) else 0.0
        ztab = min(ztab, bot + 0.005)
        nrm, tree = normals(P)
        solid = grid_shell(P, VOX)
        pre = grid_shell(P, VOX, dil=2, up=0.008, zfloor=ztab)
        com = P.mean(0)
        clutter = E[E[:, 2] > ztab + 0.006] if len(E) else E
        near = clutter[np.linalg.norm(clutter[:, :2] - com[:2], axis=1) < 0.35] if len(clutter) else clutter
        envc = grid_shell(near, VOX, dil=1, up=0.004, zfloor=ztab) if len(near) else np.zeros((0, 3))
        ctx = dict(P=P, nrm=nrm, tree=tree, top=top, ztab=ztab, com=com)
        xy = P[:, :2] - P[:, :2].mean(0)
        w, V = np.linalg.eigh(np.cov(xy.T) + 1e-9 * np.eye(2))
        yaws = list(np.linspace(-math.pi, math.pi, 12, endpoint=False))
        for v in (V[:, 0], -V[:, 0], V[:, 1], -V[:, 1]):
            yaws.append(math.atan2(-v[0], v[1]))
        w0 = np.array([com[0], com[1], top])
        best = None
        self.n_eval = 0
        for ti, tilt in enumerate(TILTS):
            for yaw in yaws:
                R = hand_R(yaw, tilt)
                Rv = R @ np.array([[-1.0, 0, 0], [0, -1.0, 0], [0, 0, 1.0]])
                if abs(Rv[0, 2]) > 0.96:
                    continue  # virtual pitch near +-pi/2: wrist gimbal lock
                res = self.eval_rotation(R, yaw, ti, w0, solid, pre, envc, ctx, q)
                if res is not None and (best is None or res['score'] > best['score']):
                    best = res
            if best is not None and best['score'] > 1.5:
                break
        return best

    def eval_rotation(self, R, yaw, ti, w0, solid, pre, envc, ctx, q):
        tilt = TILTS[ti]
        Sh = (solid - w0) @ R
        Fs = (Sh - GLO) / VOX
        Fp = ((pre - w0) @ R - GLO) / VOX
        Fe = ((envc - w0) @ R - GLO) / VOX
        comh = (ctx['com'] - w0) @ R
        xlo, xhi = np.percentile(Sh[:, 0], [2, 98])
        ulo, uhi = np.percentile(-Sh[:, 2], [1, 99])
        ytop = Sh[:, 1].min()
        xc = 0.5 * (xlo + xhi)
        xs = [xc + 0.004]
        if xhi - xlo > 0.07:
            xs += [xc - 0.02, xc + 0.025]
        width = uhi - ulo
        us = [0.5 * (ulo + uhi) - uc for uc in (0.05, 0.065, 0.08, 0.095)]
        if width > 0.07:
            us += [ulo - un for un in (-0.005, 0.015, 0.035)]
        best = None
        for tx in xs:
            for tu in us:
                for yt in (0.026, 0.04, 0.056, 0.075):
                    t = np.array([tx, ytop - yt, -tu])
                    wpos = w0 + R @ t
                    r = self.eval_pose(R, ti, t, wpos, Fs, Fp, Fe, comh, ctx)
                    self.n_eval += 1
                    if r is None:
                        continue
                    r['score'] -= 0.03 * abs(wrap(yaw - q[4])) + 0.3 * tilt
                    if best is None or r['score'] > best['score']:
                        r.update(yaw=yaw, tilt=tilt, R=R, wpos=wpos)
                        best = r
        return best

    def eval_pose(self, R, ti, t, wpos, Fs, Fp, Fe, comh, ctx):
        m = self.m
        tv = t / VOX
        sid = cell_ids(Fs - tv)
        pid = cell_ids(Fp - tv)
        eid = cell_ids(Fe - tv)
        ztab = ctx['ztab']
        if wpos[2] + m.fixed_low[ti] < ztab + 0.004:
            return None
        occ = np.zeros(NCELL, bool)
        occ[pid] = True
        if occ[m.fixed_ids].sum() > 2:
            return None
        occ[:] = False
        if len(eid):
            occ[eid] = True
            if occ[m.fixed_ids].any():
                return None
            occ[:] = False
        occ[sid] = True
        res = []
        for k, dg in enumerate(m.digits):
            ms = Model.mask(dg, sid)
            mp = Model.mask(dg, pid) | ms
            me = Model.mask(dg, eid) if len(eid) else np.zeros(dg['n'], bool)
            me |= wpos[2] + dg['low'][ti] < ztab + 0.004
            r = self.digit_paths(k, dg, ms, mp, me, occ, R, wpos, ctx)
            if r is None:
                return None
            res.append(r)
        thumb = res[0]
        if not thumb['contact']:
            return None
        fc = [r for r in res[1:] if r['contact']]
        if not fc:
            return None
        ct = thumb['cp']
        F = np.mean([r['cp'] for r in fc], 0)
        ax = F - ct
        L = np.linalg.norm(ax)
        if L < 1e-3:
            return None
        ax /= L
        cos_t = -float(thumb['n'] @ ax)
        cos_f = float(np.mean([r['n'] @ ax for r in fc]))
        qfc = min(cos_t, cos_f)
        if qfc < 0.2:
            return None
        d = comh - t - ct
        perp = d - (d @ ax) * ax
        dcom = float(np.linalg.norm(perp))
        nidx = int(res[1]['contact']) + int(res[2]['contact'])
        score = 2.0 * qfc + 0.35 * len(fc) + 0.3 * nidx - 6.0 * max(0.0, dcom - 0.01) \
            + thumb['hs'] + np.mean([r['hs'] for r in fc]) - 0.02 * sum(r['close_len'] for r in res)
        return dict(score=score, qfc=qfc, nf=len(fc), dcom=dcom, digits=res, t=t)

    def digit_paths(self, k, dg, ms, mp, me, occ, R, wpos, ctx):
        P = dg['paths']
        valid = dg['valid']
        Pc = dg['pc']
        hit_s = ms[Pc] & valid
        hit_p = mp[Pc] & valid
        hit_e = me[Pc] & valid
        L = P.shape[1]
        first_s = np.where(hit_s.any(1), hit_s.argmax(1), L)
        first_p = np.where(hit_p.any(1), hit_p.argmax(1), L)
        first_e = np.where(hit_e.any(1), hit_e.argmax(1), L)
        plen = dg['plen']
        ip = first_p - 1
        has_contact = first_s < plen
        okpre = (ip >= 0) & (first_e > ip)
        cand_c = has_contact & okpre & (first_e >= first_s) & (first_s - ip <= 14)
        idx = np.nonzero(cand_c)[0]
        if len(idx):
            fs = first_s[idx]
            cells = P[idx, fs]
            prev = P[idx, fs - 1]
            ids = dg['ids'][cells]
            inside = (ids >= 0) & occ[np.maximum(ids, 0)]
            cnt = inside.sum(1)
            keep = cnt > 0
            if keep.any():
                idx, fs, prev, inside, cnt = idx[keep], fs[keep], prev[keep], inside[keep], cnt[keep]
                cp = np.einsum('nk,nkj->nj', inside.astype(float), dg['pts'][prev]) / cnt[:, None]
                cw = wpos + cp @ R.T
                _, ni = ctx['tree'].query(cw)
                n_h = ctx['nrm'][ni] @ R
                hz = cw[:, 2] - ctx['ztab']
                below = ctx['top'] - cw[:, 2]
                hs = -2.0 * np.maximum(0.0, 0.008 - hz) / 0.008 - 1.0 * np.maximum(0.0, 0.006 - below) / 0.006
                align = n_h[:, 2] if k == 0 else -n_h[:, 2]
                s = align + hs
                jb = int(np.argmax(s))
                pi = idx[jb]
                f = fs[jb]
                return dict(contact=True, pre=dg['cfg'][P[pi, ip[pi]]], cont=dg['cfg'][P[pi, f - 1]],
                            sq=self.extend(dg, P[pi], f, plen[pi]), cp=cp[jb], n=n_h[jb], hs=float(hs[jb]),
                            cw=cw[jb], close_len=int(f - ip[pi]), path=int(pi))
        if k == 0:
            return dict(contact=False)
        cand = okpre & (first_e >= plen) & ~has_contact
        idx = np.nonzero(cand)[0]
        if not len(idx):
            if not mp[0] and not me[0]:
                return dict(contact=False, pre=np.zeros(2), cont=np.zeros(2), sq=np.zeros(2), close_len=0, hs=0.0)
            return None
        pi = idx[np.argmax(plen[idx] - ip[idx])]
        last = dg['cfg'][P[pi, plen[pi] - 1]]
        return dict(contact=False, pre=dg['cfg'][P[pi, ip[pi]]], cont=last, sq=last, close_len=0, hs=0.0)

    @staticmethod
    def extend(dg, path, fs, plen):
        """Squeeze target: continue the path direction ~0.45 rad past the contact."""
        a = dg['cfg'][path[max(fs - 1, 0)]]
        b = dg['cfg'][path[min(fs, plen - 1)]]
        d = b - a
        n = np.linalg.norm(d)
        if n < 1e-6:
            return b
        return a + d / n * 0.45


def euler_from_R(Rh, ref):
    """virtual base intrinsic XYZ angles for hand rotation Rh, close to ref."""
    Rv = Rh @ np.array([[-1.0, 0, 0], [0, -1.0, 0], [0, 0, 1.0]]).T
    e = Rotation.from_matrix(Rv).as_euler('XYZ')
    alts = [e, np.array([e[0] + math.pi, math.pi - e[1], e[2] + math.pi])]
    best = None
    for a in alts:
        a = ref + np.array([wrap(x - r) for x, r in zip(a, ref)])
        d = np.sum(np.abs(a - ref))
        if best is None or d < best[0]:
            best = (d, a)
    return best[1]


class Policy:
    def __init__(self, references, geometry, config):
        if 'model' not in CACHE:
            CACHE['model'] = Model(geometry)
        self.model = CACHE['model']
        self.planner = Planner(self.model)
        self.lo = np.asarray(config['joint_lower_limits'], float)
        self.hi = np.asarray(config['joint_upper_limits'], float)
        self.stage = 'plan'
        self.t0 = 0
        self.attempt = 0
        self.plan = None
        self.obj0 = None

    def fingers(self, key, pl):
        f = np.zeros(12)
        f[0] = THUMB_BEND
        d = pl['digits']
        f[1:3] = d[0][key]
        for k, (_, _, a, b) in enumerate(FINGERS):
            f[a - 6] = d[k + 1][key][0]
            f[b - 6] = d[k + 1][key][1]
        return f

    def make_plan(self, P, E, q):
        pl = self.planner.plan(P, E, q)
        if pl is None:
            yaw = q[4]
            R = hand_R(yaw)
            c = P.mean(0)
            pl = dict(score=-99, yaw=yaw, tilt=0.0, R=R, wpos=np.r_[c[:2] - 0.075 * (R[:, 2] * -1)[:2], P[:, 2].max() + 0.04],
                      pre_f=np.r_[THUMB_BEND, -0.5, 0.0, 0, np.full(8, 0.3)],
                      cont_f=np.r_[THUMB_BEND, 0.5, 0.6, 0, np.full(8, 1.0)],
                      sq_f=np.r_[THUMB_BEND, 0.9, 1.0, 0, np.full(8, 1.5)])
            pl['sq_f'][3] = 0.0
            pl['pre_f'][3] = 0.0
            pl['cont_f'][3] = 0.0
        else:
            pl['pre_f'] = self.fingers('pre', pl)
            pl['cont_f'] = self.fingers('cont', pl)
            pl['sq_f'] = self.fingers('sq', pl)
        pl['sq_f'] = np.clip(pl['sq_f'], self.lo[6:], self.hi[6:])
        pl['euler'] = euler_from_R(pl['R'], np.array([math.pi / 2, wrap(pl['yaw']), 0.0]))
        return pl

    def xy_correct(self, prev, objc):
        err = objc[:2] - self.obj0[:2]
        if np.linalg.norm(err) < 0.008:
            return prev[:2]
        return prev[:2] - 0.6 * err

    def act(self, obs):
        step = int(obs['step'])
        q = np.asarray(obs['q'], float)
        P = np.asarray(obs['object_points'], float)
        E = np.asarray(obs['environment_points'], float)
        prev = np.asarray(obs['previous_target'], float).copy()
        objc = P.mean(axis=0)
        if self.obj0 is None:
            self.obj0 = objc.copy()
        if self.stage == 'plan':
            self.plan = self.make_plan(P, E, q)
            self.plan_obj = objc.copy()
            self.t_al = None
            self.stage = 'approach'
            self.t0 = step
        pl = self.plan
        target = prev.copy()
        phase = 'approach'
        if self.stage == 'approach':
            base = pl['wpos']
            hover = base + np.array([0., 0., 0.08])
            eul = pl['euler'].copy()
            eul = prev[3:6] + np.array([wrap(e - p) for e, p in zip(eul, prev[3:6])])
            aligned = np.max(np.abs([wrap(e - c) for e, c in zip(pl['euler'], q[3:6])])) < 0.05 and \
                np.linalg.norm(q[:2] - hover[:2]) < 0.008
            if aligned and self.t_al is None:
                self.t_al = step
            if self.t_al is not None:
                aligned = True
            if not aligned:
                goal = np.array([hover[0], hover[1], max(prev[2], hover[2])])
            else:
                goal = base.copy()
            target[:3] = goal
            target[3:6] = eul
            target[6:] = pl['pre_f']
            if np.linalg.norm(objc[:2] - self.plan_obj[:2]) > 0.015 and self.attempt < 3:
                self.attempt += 1
                self.stage = 'plan'
            elif aligned and ((np.linalg.norm(prev[:3] - base) < 0.002 and np.linalg.norm(q[:3] - base) < 0.006
                               and np.max(np.abs(q[6:] - pl['pre_f'])) < 0.1) or step - self.t_al > 16):
                self.stage = 'close'
                self.t0 = step
        if self.stage == 'close':
            k = step - self.t0
            phase = 'close'
            if k < 4:
                a = (k + 1) / 4.0
                target[6:] = (1 - a) * pl['pre_f'] + a * pl['cont_f']
            else:
                a = min(1.0, (k - 3) / 3.0)
                target[6:] = (1 - a) * pl['cont_f'] + a * pl['sq_f']
            if k >= 9:
                self.stage = 'lift'
                self.t0 = step
                self.lift_base = prev[:3].copy()
                self.lift_obj = objc.copy()
        if self.stage == 'lift':
            k = step - self.t0
            phase = 'lift'
            target[6:] = pl['sq_f']
            target[2] = self.lift_base[2] + min(0.15, 0.01 * (k + 1))
            dz = objc[2] - self.lift_obj[2]
            if dz > 0.01:
                target[:2] = self.xy_correct(prev, objc)
            if k >= 6 and (q[2] - self.lift_base[2]) > 0.05 and dz < 0.015 and step < 140 and self.attempt < 3:
                self.stage = 'release'
                self.t0 = step
            elif k > 20:
                self.stage = 'hold'
        if self.stage == 'release':
            phase = 'lift'
            target[6:] = pl['pre_f']
            target[2] = prev[2] + 0.015
            if step - self.t0 >= 4:
                self.attempt += 1
                self.stage = 'plan'
        if self.stage == 'hold':
            phase = 'hold'
            target[6:] = pl['sq_f']
            target[:2] = self.xy_correct(prev, objc)
        target = np.clip(target, self.lo, self.hi)
        return {'target': target, 'phase': phase}
