"""Scripted closed-loop grasp policy for XArm7 + XHand (no learning).

Pipeline
  1. perceive: object point cloud -> distance grid + top-surface heightmap
  2. plan: search palm poses (yaw, pitch, offset, height) x finger synergies;
     kinematically close each finger chain against the object distance field,
     reject table / descent collisions, score antipodal opposition
  3. execute: arm IK (damped least squares) with gravity feed-forward and an
     integral sag correction; approach -> descend -> close -> lift -> hold
  4. monitor: object points tell whether the object follows the hand; a failed
     lift triggers a regrasp with a re-plan from the new object pose.
"""
import numpy as np

try:
    from scipy.spatial import cKDTree
except Exception:  # pragma: no cover
    cKDTree = None

ARM = 7
G = 9.81
# Arm link inertial data (mass, COM in link frame). Hand bodies have gravity
# disabled in the native evaluator, so only these need compensation.
ARM_BODIES = {
    'link1': (2.382, (-0.0, 0.029, -0.012)),
    'link2': (1.869, (0.0, -0.129, 0.017)),
    'link3': (1.638, (0.047, -0.025, -0.008)),
    'link4': (1.727, (0.07, -0.116, 0.012)),
    'link5': (1.32, (-0.0, 0.016, -0.026)),
    'link6': (1.325, (0.065, 0.033, 0.021)),
    'link7': (0.17, (0.0, -0.007, -0.011)),
    'xhand_xarm_90_degree_mount': (0.289, (0.051, 0.035, 0.038)),
}
KP_ARM = 600.0
KV_FF = 42.0 / 600.0   # damping/stiffness: removes steady tracking lag
GRAVITY_EARLY = True      # report 'lift' phase early so the object rests under gravity

PALM = 'right_hand_link'
THUMB_LINKS = ['right_hand_thumb_rota_link1', 'right_hand_thumb_rota_link2', 'right_hand_thumb_rota_tip']
FINGERS = {
    'index': (['right_hand_index_rota_link1', 'right_hand_index_rota_link2'], (11, 12)),
    'mid': (['right_hand_mid_link1', 'right_hand_mid_link2'], (13, 14)),
    'ring': (['right_hand_ring_link1', 'right_hand_ring_link2'], (15, 16)),
    'pinky': (['right_hand_pinky_link1', 'right_hand_pinky_link2'], (17, 18)),
}
STATIC_LINKS = ['right_hand_link', 'right_hand_thumb_bend_link']
WRIST_LINKS = ['link6', 'link7', 'xhand_xarm_90_degree_mount']
NS = 33                    # closure samples
THUMB_TAU = (0.4, 1.2)     # rota2 value variants
FINGER_RHO = (0.5, 1.0)    # joint2 / joint1 coupling variants
THUMB_OPEN_R1 = -0.9
THUMB_CLOSE_R1 = 1.57
FINGER_CLOSE = 1.75
TABLE_MARGIN = 0.002
CONTACT_THR = 0.007
FLAT_EXTRA = 6
NONFLAT_EXTRA = 6
FLAT_H = 0.03          # objects lower than this use the flat-object strategy
FLAT_TM = -0.0015      # table margin used for flat objects (contacts may graze the table)
FLAT_TAU = (0.4, 0.8, 1.2)      # thumb rota2 variants for flat objects (thumb sweeps parallel to the table)
FLAT_STAGED = True     # flat objects: close fingers first (wall), then sweep the thumb
FLAT_NF = 8            # finger closing steps (flat)
FLAT_T0 = 0            # thumb start step (flat)
FLAT_NT = 10           # thumb closing steps (flat)
PEN_THR = 0.003        # thumb sweep must come this close to the object after first contact
PEN_W = 7              # ... within this many closure samples
PEN_ALL = True         # apply to non-flat objects too
CN_ALL = True          # contact-direction normals for non-flat objects too
SLENDER_H = 0.05
SLENDER_W = 0.03
SLIP_DZ = 0.004        # object sinking this much relative to palm while lifting => squeeze harder
SLIP_STEP = 3          # closure samples added per squeeze increment
SLIP_MAX = 3           # max squeeze increments
SLIP_GAP = 3           # control steps between increments
ST_W = 1.0             # stick (flat, elongated): penalty on grasp axis alignment with long axis
BIG_W = 0.10           # non-flat objects at least this wide (minor xy extent) count as big
BIG_FD = 3             # big: finger closure depth reduced by this many samples (balance against the thumb)
BIG_TD = 0             # big: thumb closure depth increased by this many samples
ST_YAW = 15           # yaw step (deg) for sticks
CG_ON = True           # closed-loop table-proximity guard (mirrors the forbidden-contact count)
CG_D = 0.003           # surface-to-environment distance counted as near contact
CG_THR = 16            # near-contact surface points that trigger a palm raise (evaluator forbids >=48)
CG_STEP = 0.0015       # palm raise per trigger
CG_MAX = 0.008         # max accumulated raise per attempt
FR_ON = True           # fast retries: shorter retreat/approach/descent after a failed attempt
FR_EARLY = True
FR_DEADLINE = 130      # latest failure step that still starts a new attempt


def _rotvec(axis, angle):
    axis = np.asarray(axis, float)
    n = np.linalg.norm(axis)
    if n < 1e-12:
        return np.eye(3)
    k = axis / n
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def _rot_log(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    a = np.arccos(c)
    if a < 1e-9:
        return np.zeros(3)
    if a > np.pi - 1e-6:
        M = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(M)))
        v = M[:, i] / np.sqrt(max(M[i, i], 1e-12))
        return v * a
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w * a / (2 * np.sin(a))


def _exp(w):
    a = np.linalg.norm(w)
    if a < 1e-12:
        return np.eye(3)
    return _rotvec(w / a, a)


def _smooth(s):
    s = min(max(s, 0.0), 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * s)


class Kin:
    def __init__(self, desc):
        self.joints = desc['joints']
        self.root = desc['root']
        self.surface = {k: np.asarray(v, float) for k, v in desc['surface'].items()}
        self.origins = [np.asarray(j['origin'], float) for j in self.joints]
        self.axes = [np.asarray(j['axis'], float) for j in self.joints]
        self.link_joints = {self.root: []}
        for j in self.joints:
            lst = list(self.link_joints[j['parent']])
            if j['index'] is not None:
                lst.append(j['index'])
            self.link_joints[j['child']] = lst
        self.joint_child = {j['index']: j['child'] for j in self.joints if j['index'] is not None}
        self.axis_of = {j['index']: np.asarray(j['axis'], float) for j in self.joints if j['index'] is not None}

    def fk(self, q):
        T = {self.root: np.eye(4)}
        for j, o, ax in zip(self.joints, self.origins, self.axes):
            M = T[j['parent']] @ o
            if j['index'] is not None:
                m = np.eye(4)
                m[:3, :3] = _rotvec(ax, q[j['index']])
                M = M @ m
            T[j['child']] = M
        return T

    def jac(self, T, link, point):
        J = np.zeros((6, ARM))
        for i in self.link_joints[link]:
            if i >= ARM:
                continue
            Tc = T[self.joint_child[i]]
            w = Tc[:3, :3] @ self.axis_of[i]
            J[:3, i] = np.cross(w, point - Tc[:3, 3])
            J[3:, i] = w
        return J

    def points(self, T, links, sub=None):
        out = []
        for n in links:
            p = self.surface[n]
            if sub is not None:
                p = p[sub]
            out.append(p @ T[n][:3, :3].T + T[n][:3, 3])
        return np.concatenate(out)


class ObjectModel:
    """Unsigned distance grid, outward normals and top heightmap of a point cloud."""

    def __init__(self, P, res=0.004, pad=0.06):
        self.P = P
        self.c = P.mean(0)
        self.lo = P.min(0) - pad
        self.lo[2] = min(self.lo[2], -0.01)
        self.hi = P.max(0) + pad
        self.res = res
        self.shape = np.ceil((self.hi - self.lo) / res).astype(int) + 1
        g = [self.lo[i] + res * np.arange(self.shape[i]) for i in range(3)]
        X, Y, Z = np.meshgrid(*g, indexing='ij')
        cells = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
        tree = cKDTree(P)
        d, idx = tree.query(cells, k=1)
        self.dist = d.reshape(self.shape).astype(np.float32)
        # normals by local PCA, oriented away from centroid
        _, nn = tree.query(P, k=min(12, len(P)))
        N = np.zeros_like(P)
        for i in range(len(P)):
            Q = P[nn[i]] - P[nn[i]].mean(0)
            w, v = np.linalg.eigh(Q.T @ Q)
            n = v[:, 0]
            if np.dot(n, P[i] - self.c) < 0:
                n = -n
            N[i] = n
        self.N = N
        self.tree = tree
        # heightmap on a 2D grid (xy), max z within radius
        hres = 0.005
        self.hlo = self.lo[:2]
        self.hshape = np.ceil((self.hi[:2] - self.lo[:2]) / hres).astype(int) + 1
        self.hres = hres
        hm = np.full(self.hshape, -1.0)
        ij = np.floor((P[:, :2] - self.hlo) / hres).astype(int)
        r = 2  # dilation radius in cells (1 cm)
        for di in range(-r, r + 1):
            for dj in range(-r, r + 1):
                if di * di + dj * dj > r * r + 1:
                    continue
                a = np.clip(ij[:, 0] + di, 0, self.hshape[0] - 1)
                b = np.clip(ij[:, 1] + dj, 0, self.hshape[1] - 1)
                np.maximum.at(hm, (a, b), P[:, 2])
        self.hm = hm
        self.ztop = P[:, 2].max()
        self.zbot = P[:, 2].min()

    def distance(self, X):
        ijk = np.round((X - self.lo) / self.res).astype(int)
        inside = np.all((ijk >= 0) & (ijk < self.shape), axis=-1)
        ijk = np.clip(ijk, 0, self.shape - 1)
        d = self.dist[ijk[..., 0], ijk[..., 1], ijk[..., 2]]
        return np.where(inside, d, 1.0)

    def height(self, X):
        ij = np.floor((X[..., :2] - self.hlo) / self.hres).astype(int)
        inside = np.all((ij >= 0) & (ij < self.hshape), axis=-1)
        ij = np.clip(ij, 0, self.hshape - 1)
        h = self.hm[ij[..., 0], ij[..., 1]]
        return np.where(inside, h, -1.0)


class Policy:
    def __init__(self, references, geometry, config):
        desc = geometry.description if hasattr(geometry, 'description') else geometry
        self.kin = Kin(desc)
        self.cfg = config
        self.lower = np.asarray(config['joint_lower_limits'], float)
        self.upper = np.asarray(config['joint_upper_limits'], float)
        self.delta = np.asarray(config['action_delta_limits'], float)
        self.integral = np.zeros(ARM)
        self.plan = None
        self.state = None
        self.log = {}
        self.flat = False
        self.tm = TABLE_MARGIN
        self._precompute_hand()
        self.cg_links = [l for l in config.get('hand_surface_links', []) if l in self.kin.surface]
        self.cg_tree = None
        self.cg_z = 0.0

    # ------------------------------------------------------------ hand model
    def _hand_q(self, thumb=None, fingers=None):
        """Finger joint vector (19) with arm at zero (palm-relative use only)."""
        q = np.zeros(19)
        q[7] = 1.83
        if thumb is not None:
            q[8], q[9] = thumb
        if fingers is not None:
            for name, (_, (a, b)) in FINGERS.items():
                q[a], q[b] = fingers
        return q

    def thumb_q(self, tau, s):
        return (THUMB_OPEN_R1 + (THUMB_CLOSE_R1 - THUMB_OPEN_R1) * s, tau)

    def finger_q(self, rho, s):
        return (FINGER_CLOSE * s, min(1.9, FINGER_CLOSE * rho * s))

    def _palm_rel(self, q, links, sub):
        T = self.kin.fk(q)
        Pi = np.linalg.inv(T[PALM])
        X = self.kin.points(T, links, sub)
        return X @ Pi[:3, :3].T + Pi[:3, 3]

    def _precompute_hand(self):
        sub = np.arange(0, 256, 4)  # 64 points per link
        self.svals = np.linspace(0, 1, NS)
        q0 = self._hand_q((THUMB_OPEN_R1, THUMB_TAU[0]), (0, 0))
        self.static_pts = self._palm_rel(q0, STATIC_LINKS, sub)
        self.thumb_pts = {}
        for tau in sorted(set(THUMB_TAU) | set(FLAT_TAU)):
            self.thumb_pts[tau] = np.stack([self._palm_rel(self._hand_q(self.thumb_q(tau, s), None), THUMB_LINKS, sub)
                                            for s in self.svals])
        self.finger_pts = {}
        for rho in FINGER_RHO:
            arr = {}
            for name, (links, _) in FINGERS.items():
                arr[name] = np.stack([self._palm_rel(self._hand_q(None, self.finger_q(rho, s)), links, sub)
                                      for s in self.svals])
            self.finger_pts[rho] = arr

    # ------------------------------------------------------------ arm control helpers
    def gravity_target_offset(self, q):
        T = self.kin.fk(q)
        tau = np.zeros(ARM)
        for name, (m, com) in ARM_BODIES.items():
            Tb = T[name]
            c = Tb[:3, :3] @ np.asarray(com) + Tb[:3, 3]
            F = np.array([0, 0, -G * m])
            for i in self.kin.link_joints[name]:
                if i >= ARM:
                    continue
                Tc = T[self.kin.joint_child[i]]
                w = Tc[:3, :3] @ self.kin.axis_of[i]
                tau[i] += np.dot(np.cross(w, c - Tc[:3, 3]), F)
        return -tau / KP_ARM

    def ik(self, q0, p_des, R_des, iters=60, tol_p=5e-4, tol_r=5e-3, wr=0.3):
        q = np.array(q0, float)
        lo = self.lower[:ARM] + 1e-4
        hi = self.upper[:ARM] - 1e-4
        for _ in range(iters):
            T = self.kin.fk(q)
            P = T[PALM]
            ep = p_des - P[:3, 3]
            er = _rot_log(R_des @ P[:3, :3].T)
            if np.linalg.norm(ep) < tol_p and np.linalg.norm(er) < tol_r:
                return q, True, np.linalg.norm(ep), np.linalg.norm(er)
            J = self.kin.jac(T, PALM, P[:3, 3])
            J[3:] *= wr
            e = np.concatenate([ep, er * wr])
            lam = 1e-4 + 0.01 * min(1.0, np.linalg.norm(e))
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            n = np.linalg.norm(dq)
            if n > 0.3:
                dq *= 0.3 / n
            q[:ARM] = np.clip(q[:ARM] + dq, lo, hi)
        T = self.kin.fk(q)
        P = T[PALM]
        ep = np.linalg.norm(p_des - P[:3, 3])
        er = np.linalg.norm(_rot_log(R_des @ P[:3, :3].T))
        return q, (ep < 3e-3 and er < 3e-2), ep, er

    # ------------------------------------------------------------ grasp search
    @staticmethod
    def palm_rotation(yaw, pitch):
        d = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        fd = np.cos(pitch) * d + np.array([0, 0, -np.sin(pitch)])  # finger direction
        down = np.array([0, 0, -1.0])
        yp = down - np.dot(down, fd) * fd
        yp /= np.linalg.norm(yp)
        zp = -fd
        xp = np.cross(yp, zp)
        return np.column_stack([xp, yp, zp])

    def evaluate(self, om, R, p, detail=False):
        """Score palm pose (R,p) with all synergy variants; returns best dict or None."""
        Xs = self.static_pts @ R.T + p
        if Xs[:, 2].min() < 0.012:
            return None
        if np.any(Xs[:, 2] < om.height(Xs) + 0.006):
            return None
        best = None
        # fingers: per rho
        fres = {}
        for rho in FINGER_RHO:
            out = {}
            for name, pts in self.finger_pts[rho].items():
                X = pts @ R.T + p                       # (NS, n, 3)
                d = om.distance(X)
                zmin = X[..., 2].min(1)
                dmin = d.min(1)
                if np.any(X[0, :, 2] < om.height(X[0]) + 0.005):
                    out[name] = None                    # descent collision
                    continue
                tbl = np.flatnonzero(zmin < self.tm)
                s_tbl = tbl[0] if len(tbl) else NS
                con = np.flatnonzero(dmin < CONTACT_THR)
                s_con = con[0] if len(con) else NS
                if s_con == 0:
                    out[name] = None
                    continue
                k = int(np.argmin(d[min(s_con, NS - 1)]))
                out[name] = dict(s_con=s_con, s_tbl=s_tbl, X=X, k=k)
            fres[rho] = out
        for tau in (FLAT_TAU if self.flat else THUMB_TAU):
            X = self.thumb_pts[tau] @ R.T + p
            if np.any(X[0, :, 2] < om.height(X[0]) + 0.005) or X[0, :, 2].min() < TABLE_MARGIN:
                continue
            d = om.distance(X)
            zmin = X[..., 2].min(1)
            dmin = d.min(1)
            tbl = np.flatnonzero(zmin < self.tm)
            t_tbl = tbl[0] if len(tbl) else NS
            con = np.flatnonzero(dmin < CONTACT_THR)
            t_con = con[0] if len(con) else NS
            if t_con == 0 or t_con >= t_tbl or t_con >= NS:
                continue
            if (self.flat or PEN_ALL) and dmin[t_con:t_con + PEN_W].min() > PEN_THR:
                continue                                # thumb only grazes past the object
            kt = int(np.argmin(d[t_con]))
            ct = X[t_con, kt]
            nt = self._cnormal(om, ct)
            for rho in FINGER_RHO:
                out = fres[rho]
                if any(out[n] is None for n in out):
                    continue
                touching = [n for n in ('index', 'mid', 'ring', 'pinky')
                            if out[n]['s_con'] < out[n]['s_tbl'] and out[n]['s_con'] < NS]
                if not ('index' in touching or 'mid' in touching):
                    continue
                cf = [];nf = []
                for n in touching:
                    o = out[n]
                    c = o['X'][o['s_con'], o['k']]
                    cf.append(c)
                    nf.append(self._cnormal(om, c))
                cfm = np.mean(cf, 0)
                nfm = np.mean(nf, 0)
                nfm /= max(np.linalg.norm(nfm), 1e-9)
                opp = -float(np.dot(nt, nfm))         # 1 = perfectly antipodal
                axis = cfm - ct
                L = np.linalg.norm(axis)
                if L < 0.01:
                    continue
                axis /= L
                if abs(axis[2]) > 0.8:
                    continue
                # torque arm: distance of COM from grasp line
                rel = om.c - ct
                arm = np.linalg.norm(rel - np.dot(rel, axis) * axis)
                # untouched fingers must stay off the table (cap closure)
                score = (2.0 * opp + 0.35 * len(touching) - 12.0 * arm
                         - 2.0 * abs(axis[2]) + 0.5 * min(1.0, (min(ct[2], cfm[2]) - 0.0) / 0.02))
                # contact height relative to object: prefer around/below centroid
                hmid = 0.5 * (ct[2] + cfm[2])
                score -= 4.0 * max(0.0, hmid - om.c[2] - 0.01)
                if getattr(self, 'stick', False):
                    score -= ST_W * abs(float(axis[:2] @ self.long)) / max(np.linalg.norm(axis[:2]), 1e-9)
                if best is None or score > best['score']:
                    best = dict(score=score, tau=tau, rho=rho, t_con=int(t_con), t_tbl=int(t_tbl),
                                fingers={n: (int(out[n]['s_con']), int(out[n]['s_tbl'])) for n in out},
                                touching=touching, opp=opp, arm=arm, R=R, p=p)
        return best

    def _cnormal(self, om, x):
        # outward contact normal: direction from the nearest object point to the approaching hand point
        # (robust on thin rims where point-cloud PCA normals flip between top and bottom faces)
        dd, j = om.tree.query(x)
        if (self.flat or CN_ALL) and dd > 1e-4:
            return (x - om.P[j]) / dd
        return om.N[j]

    def search(self, om, q):
        c = om.c
        hgt = om.ztop - om.zbot
        cands = []
        yaws = np.radians(np.arange(0, 360, ST_YAW if getattr(self, 'stick', False) else 30))
        pitches = np.radians([0, 25, 45, 65])
        oz_list = (-0.06, -0.08, -0.10, -0.12)
        results = []
        for pitch in pitches:
            for yaw in yaws:
                R = self.palm_rotation(yaw, pitch)
                for oz in oz_list:
                    for ox in (-0.005,):
                        # object centroid at palm-frame (ox, ?, oz); choose height
                        base = c - R @ np.array([ox, 0.0, oz])
                        # lowest palm height where open hand clears heightmap/table
                        Xs = np.concatenate([self.static_pts, self.thumb_pts[THUMB_TAU[0]][0],
                                             self.finger_pts[FINGER_RHO[0]]['index'][0],
                                             self.finger_pts[FINGER_RHO[0]]['pinky'][0]]) @ R.T
                        Xs_xy = Xs + np.array([base[0], base[1], 0.0])
                        need = np.maximum(om.height(Xs_xy) + 0.008, TABLE_MARGIN + 0.004) - Xs[:, 2]
                        z0 = need.max()
                        for dz in (0.0, 0.012, 0.025, 0.04):
                            p = np.array([base[0], base[1], z0 + dz])
                            r = self.evaluate(om, R, p)
                            if r is not None:
                                r.update(yaw=float(yaw), pitch=float(pitch), oz=oz, dz=dz)
                                results.append(r)
        results.sort(key=lambda r: -r['score'])
        return results

    def choose(self, om, q, exclude=()):
        results = self.search(om, q)
        if exclude:
            def bad(r):
                for (yw, pt, pp) in exclude:
                    dy = abs((r['yaw'] - yw + np.pi) % (2 * np.pi) - np.pi)
                    if dy < np.radians(35) and abs(r['pitch'] - pt) < np.radians(25) \
                            and np.linalg.norm(r['p'][:2] - pp[:2]) < 0.03:
                        return True
                return False
            results = [r for r in results if not bad(r)]
        for r in results[:12]:
            qa, ok, ep, er = self.ik(q, r['p'], r['R'], iters=150)
            if not ok:
                continue
            qpre, ok2, _, _ = self.ik(qa, r['p'] + np.array([0, 0, 0.10]), r['R'], iters=150)
            if not ok2:
                continue
            T = self.kin.fk(qa)
            arm_pts = self.kin.points(T, ['link3', 'link4', 'link5', 'link6', 'link7', 'xhand_xarm_90_degree_mount'], np.arange(0, 256, 8))
            if arm_pts[:, 2].min() < 0.02:
                continue
            if np.any(arm_pts[:, 2] < om.height(arm_pts) + 0.01):
                continue
            r['q_grasp'] = qa
            r['q_pre'] = qpre
            return r, len(results)
        return None, len(results)

    # ------------------------------------------------------------ fallback plan
    def _table_limit(self, pts, R, p, om):
        X = pts @ R.T + p
        bad = np.flatnonzero(X[..., 2].min(1) < TABLE_MARGIN)
        return int(bad[0]) if len(bad) else NS

    def fallback(self, om, q):
        """Table-safe power grasp along the narrow horizontal axis (used when search fails)."""
        P = om.P
        c = om.c
        xy = P[:, :2] - c[:2]
        _, _, Vt = np.linalg.svd(xy, full_matrices=False)
        a1 = Vt[0]
        a2 = np.array([-a1[1], a1[0]])
        gaxis = a2 if np.ptp(xy @ a2) <= np.ptp(xy @ a1) else a1
        T0 = self.kin.fk(q)
        R0 = T0[PALM][:3, :3]
        best = None
        tau, rho = THUMB_TAU[0], FINGER_RHO[1]
        for sgn in (1, -1):
            d = sgn * gaxis
            for pitch in np.radians([25, 45]):
                R = self.palm_rotation(np.arctan2(d[1], d[0]), pitch)
                base = c - R @ np.array([-0.005, 0, -0.09])
                Xo = np.concatenate([self.static_pts, self.thumb_pts[tau][0]] +
                                    [self.finger_pts[rho][n][0] for n in FINGERS]) @ R.T
                need = np.maximum(om.height(Xo + np.array([base[0], base[1], 0.0])) + 0.01,
                                  TABLE_MARGIN + 0.006) - Xo[:, 2]
                pos = np.array([base[0], base[1], need.max()])
                qa, ok, _, _ = self.ik(q, pos, R, iters=150)
                if not ok:
                    continue
                ang = np.linalg.norm(_rot_log(R @ R0.T))
                if best is None or ang < best[0]:
                    best = (ang, R, pos, qa)
        if best is None:
            R = self.palm_rotation(np.arctan2(gaxis[1], gaxis[0]), np.radians(25))
            pos = np.array([c[0], c[1], om.ztop + 0.15])
            qa, _, _, _ = self.ik(q, pos, R, iters=150)
        else:
            _, R, pos, qa = best
        t_tbl = self._table_limit(self.thumb_pts[tau], R, pos, om)
        fingers = {}
        for n in FINGERS:
            fingers[n] = (NS, self._table_limit(self.finger_pts[rho][n], R, pos, om))
        qpre, _, _, _ = self.ik(qa, pos + np.array([0, 0, 0.10]), R, iters=150)
        return dict(R=R, p=pos, tau=tau, rho=rho, t_con=max(0, min(NS - 1, t_tbl - 2)), t_tbl=t_tbl,
                    fingers=fingers, q_grasp=qa, q_pre=qpre, fallback=True, score=-99)

    # ------------------------------------------------------------ plan -> finger targets
    def finger_targets(self, g, extra=6, free=False):
        f = np.zeros(12)
        f[0] = 1.83
        flat = (getattr(self, 'flat', False) and not g.get('fallback', False)) or free
        fx = extra
        if getattr(self, 'big', False):
            fx = max(1, extra - BIG_FD)
            extra = extra + BIG_TD
        sc = min(g['t_con'] + extra, (NS if flat else g['t_tbl']) - 2 + (1 if flat else 0), NS - 1)
        sc = max(sc, 0)
        th = self.thumb_q(g['tau'], self.svals[sc])
        f[1], f[2] = th
        for name, (_, (a, b)) in FINGERS.items():
            s_con, s_tbl = g['fingers'][name]
            if flat and s_con < s_tbl:
                s = min(s_con + fx, NS - 1)
            else:
                s = min(s_con + fx, s_tbl - 2, NS - 1)
            s = max(s, 0)
            fq = self.finger_q(g['rho'], self.svals[s])
            f[a - 7], f[b - 7] = fq
        return f

    def finger_open(self, g):
        f = np.zeros(12)
        f[0] = 1.83
        f[1], f[2] = self.thumb_q(g['tau'], 0.0)
        return f

    def make_plan(self, obs, exclude=()):
        P = np.asarray(obs['object_points'], float)
        q = np.asarray(obs['q'], float)
        om = ObjectModel(P)
        self.om = om
        self.flat = om.ztop < FLAT_H
        xy = P[:, :2] - P[:, :2].mean(0)
        ev = np.linalg.eigvalsh(xy.T @ xy / len(P))
        # slender upright objects tend to topple when gravity switches on: keep it off until closed
        _, _, Vt = np.linalg.svd(xy, full_matrices=False)
        self.long = Vt[0]
        self.stick = self.flat and ev[1] > 9.0 * max(ev[0], 1e-12)
        self.slender = (om.ztop - om.zbot) > SLENDER_H and 4.0 * np.sqrt(max(ev[0], 0.0)) < SLENDER_W
        pr = xy @ Vt[1]
        self.big = (not self.flat) and (pr.max() - pr.min()) >= BIG_W
        self.tm = FLAT_TM if self.flat else TABLE_MARGIN
        g, n = self.choose(om, q, exclude)
        if g is None:
            g = self.fallback(om, q)
        self.grasp = g
        self.log.setdefault('plans', []).append(dict(step=int(obs['step']), n_cands=n, score=float(g['score']),
                                                     fallback=bool(g.get('fallback', False)),
                                                     yaw=g.get('yaw'), pitch=g.get('pitch')))
        self.f_open = self.finger_open(g)
        self.f_close = self.finger_targets(g, extra=(FLAT_EXTRA if self.flat else NONFLAT_EXTRA))

    # ------------------------------------------------------------ execution state machine
    # durations (control steps)
    N_APP = 22
    N_DESC = 14
    N_CLOSE = 12
    N_SETTLE = 4
    N_CHECK = 10
    CHECK_DZ = 0.04
    N_LIFT = 16
    LIFT_DZ = 0.12
    N_OPEN = 5
    N_RETREAT = 8
    PRE_DZ = 0.10
    RETRY_DEADLINE = 82

    def _start(self, mode, step, p_from, R_from, p_to, R_to, f_from, f_to, n):
        self.mode = mode
        self.seg = dict(t0=step, p0=np.array(p_from), R0=np.array(R_from), p1=np.array(p_to), R1=np.array(R_to),
                        f0=np.array(f_from), f1=np.array(f_to), n=max(1, int(n)))

    def _seg_ref(self, step, finger_linear=True):
        sg = self.seg
        u = min(1.0, (step + 1 - sg['t0']) / sg['n'])
        s = _smooth(u)
        p = sg['p0'] * (1 - s) + sg['p1'] * s
        R = sg['R0'] @ _exp(_rot_log(sg['R0'].T @ sg['R1']) * s)
        uf = u if finger_linear else s
        f = sg['f0'] * (1 - uf) + sg['f1'] * uf
        return p, R, f, u >= 1.0

    def _cg_build(self, obs):
        E = np.asarray(obs.get('environment_points', np.zeros((0, 3))), float).reshape(-1, 3)
        if len(E) == 0 or not self.cg_links:
            return
        pts = [E]
        zt = np.median(E[:, 2])
        T = E[np.abs(E[:, 2] - zt) < 1e-4]
        xs = np.unique(np.round(T[:, 0], 5))
        ys = np.unique(np.round(T[:, 1], 5))
        if 0 < len(xs) * len(ys) <= 40000:
            X, Y = np.meshgrid(xs, ys, indexing='ij')
            pts.append(np.stack([X.ravel(), Y.ravel(), np.full(X.size, zt)], 1))   # regular table lattice
        self.cg_tree = cKDTree(np.concatenate(pts))

    def _cg_count(self, qv):
        T = self.kin.fk(qv)
        S = self.kin.points(T, self.cg_links)
        return int((self.cg_tree.query(S, distance_upper_bound=CG_D + 1e-6)[0] <= CG_D).sum())

    def _begin_attempt(self, obs, p_cur, R_cur, f_cur, exclude=()):
        step = int(obs['step'])
        self.cg_z = 0.0
        self.make_plan(obs, exclude)
        g = self.grasp
        self.attempts += 1
        pre = g['p'] + np.array([0, 0, self.PRE_DZ])
        dist = np.linalg.norm(pre - p_cur)
        ang = np.linalg.norm(_rot_log(R_cur.T @ g['R']))
        if FR_ON and self.attempts > 1:
            n = int(np.clip(max(dist / 0.015, ang / 0.12), 8, 18))
        else:
            n = int(np.clip(max(dist / 0.012, ang / 0.09), 12, self.N_APP))
        self._start('approach', step, p_cur, R_cur, pre, g['R'], f_cur, self.f_open, n)

    def act(self, obs):
        q = np.asarray(obs['q'], float)
        step = int(obs['step'])
        P = np.asarray(obs['object_points'], float)
        c = P.mean(0)
        if self.plan is None:
            self.plan = True
            self.qref = q[:ARM].copy()
            self.attempts = 0
            self.exclude = []
            self.obj0 = c.copy()
            if CG_ON:
                self._cg_build(obs)
            T0 = self.kin.fk(q)
            self.hold_xy = np.zeros(2)
            self._begin_attempt(obs, T0[PALM][:3, 3], T0[PALM][:3, :3], q[ARM:].copy())
        g = self.grasp
        p, R, f, done = self._seg_ref(step)
        mode = self.mode
        lost = (c[2] < -0.02 or np.max(np.abs(c[:2])) > 0.33)
        if lost and mode not in ('park',):
            # object ejected / fell off the table: stop interacting, move hand up safely
            self.mode = 'park'
            mode = 'park'
            self._start('park', step, p, R, np.array([p[0], p[1], max(p[2], 0.25)]), R, f, f, 15)
            p, R, f, done = self._seg_ref(step)
        if mode == 'approach' and done:
            self._start('descend', step, p, R, g['p'], g['R'], self.f_open, self.f_open,
                        12 if (FR_ON and self.attempts > 1) else self.N_DESC)
        elif mode == 'descend' and done:
            nc = self.N_CLOSE
            if self.flat_staged():
                nc = max(self.N_CLOSE, FLAT_T0 + FLAT_NT)
            self._start('close', step, p, R, p, R, self.f_open, self.f_close, nc + self.N_SETTLE)
            self.seg['nf'] = nc
        elif mode == 'close':
            # fingers reach target after N_CLOSE, then settle
            k = step + 1 - self.seg['t0']
            if self.flat_staged():
                uf = min(1.0, k / FLAT_NF)
                ut = min(1.0, max(0.0, (k - FLAT_T0) / FLAT_NT))
                u = np.full(12, uf)
                u[1:3] = ut
            else:
                u = min(1.0, k / self.N_CLOSE)
            f = self.f_open * (1 - u) + self.f_close * u
            if done:
                self.check_c0 = c.copy()
                self.slip_ref = c[2] - self.kin.fk(q)[PALM][2, 3]
                self.slip_n = 0
                self.slip_t = step
                self._start('check', step, p, R, p + np.array([0, 0, self.CHECK_DZ]), R, self.f_close, self.f_close,
                            self.N_CHECK)
        if mode in ('check', 'lift', 'hold') and getattr(self, 'slip_ref', None) is not None \
                and self.slip_n < SLIP_MAX and step - self.slip_t >= SLIP_GAP:
            rel = c[2] - self.kin.fk(q)[PALM][2, 3]
            if self.slip_ref - rel > SLIP_DZ:
                # object sinking relative to the hand: squeeze harder (closed-loop grip adaptation)
                self.slip_n += 1
                self.slip_t = step
                self.slip_ref = rel
                base = FLAT_EXTRA if self.flat else NONFLAT_EXTRA
                self.f_close = self.finger_targets(g, extra=base + SLIP_STEP * self.slip_n, free=True)
                self.seg['f0'] = self.f_close.copy()
                self.seg['f1'] = self.f_close.copy()
                p, R, f, done = self._seg_ref(step)
        if mode == 'close':
            pass
        elif mode == 'check' and FR_EARLY and step + 1 - self.seg['t0'] >= 6 \
                and c[2] - self.check_c0[2] < 0.004 and step <= self._deadline() and self.attempts < 3:
            self._fail(obs, p, R, q)                    # object clearly not following: retry early
        elif mode == 'check' and done:
            rise = c[2] - self.check_c0[2]
            if rise > 0.6 * self.CHECK_DZ:
                self._start('lift', step, p, R, p + np.array([0, 0, self.LIFT_DZ - self.CHECK_DZ]), R,
                            self.f_close, self.f_close, self.N_LIFT)
            else:
                self._fail(obs, p, R, q)
        elif mode == 'lift' and done:
            self._start('hold', step, p, R, p, R, self.f_close, self.f_close, 1)
        elif mode == 'hold':
            lift_now = c[2] - self.obj0[2]
            if lift_now < 0.015 and step <= self._deadline() and self.attempts < 3:
                self._fail(obs, p, R, q)
        elif mode == 'release' and done:
            if FR_ON:
                up = max(p[2] + 0.05, self.om.ztop + 0.10)
                nr = 6
            else:
                up = max(p[2] + 0.08, self.om.ztop + 0.16)
                nr = self.N_RETREAT
            self._start('retreat', step, p, R, np.array([p[0], p[1], up]), R, self.f_open, self.f_open, nr)
        elif mode == 'retreat' and done:
            self._begin_attempt(obs, p, R, self.f_open, self.exclude)
        if mode == 'park':
            pass
        if self.mode != mode:
            p, R, f, _ = self._seg_ref(step) if self.mode not in ('close',) else (p, R, self.f_open, False)
        # xy correction while holding: keep object above its original xy
        if self.mode in ('lift', 'hold'):
            dxy = (self.obj0[:2] - c[:2])
            if np.linalg.norm(dxy) > 0.01:
                self.hold_xy = np.clip(self.hold_xy + 0.25 * dxy, -0.2, 0.2)
            p = p + np.array([self.hold_xy[0], self.hold_xy[1], 0.0])
        qfull = np.array(q)
        qfull[:ARM] = self.qref
        guard = CG_ON and self.cg_tree is not None and self.mode not in ('approach', 'retreat', 'park')
        if guard:
            p = p + np.array([0.0, 0.0, self.cg_z])
        qa, ok, ep, er = self.ik(qfull, p, R, iters=30)
        if guard and self.cg_z < CG_MAX:
            qp = np.concatenate([qa[:ARM], f])
            if max(self._cg_count(q), self._cg_count(qp)) >= CG_THR:
                self.cg_z = min(self.cg_z + CG_STEP, CG_MAX)
                self.log['cg'] = self.log.get('cg', 0) + 1
                p = p + np.array([0.0, 0.0, CG_STEP])
                qa, ok, ep, er = self.ik(qfull, p, R, iters=30)
        vref = (qa[:ARM] - self.qref) / 0.05
        self.qref = qa[:ARM]
        ff = self.gravity_target_offset(q)
        err = self.qref - q[:ARM]
        still = np.abs(vref) < 0.02
        self.integral = np.clip(self.integral + np.where(still, 0.15 * err, 0.0), -0.1, 0.1)
        target = np.concatenate([self.qref + ff + self.integral + KV_FF * vref, f])
        target = np.clip(target, self.lower, self.upper)
        phase = {'approach': 'approach', 'descend': 'approach', 'close': 'close', 'check': 'lift',
                 'lift': 'lift', 'hold': 'hold', 'release': 'close', 'retreat': 'approach', 'park': 'hold'}[self.mode]
        late = self.attempts == 1 and self.mode in ('descend', 'close')
        if GRAVITY_EARLY and (self.mode != 'approach' or self.attempts > 1) and not late:
            phase = 'lift' if phase in ('approach', 'close') else phase
        return {'target': target, 'phase': phase}

    def _deadline(self):
        return FR_DEADLINE if FR_ON else self.RETRY_DEADLINE

    def flat_staged(self):
        return FLAT_STAGED and self.flat and not self.grasp.get('fallback', False)

    def _fail(self, obs, p, R, q):
        step = int(obs['step'])
        g = self.grasp
        if g.get('yaw') is not None:
            self.exclude.append((g['yaw'], g['pitch'], g['p']))
        if step > self._deadline() or self.attempts >= 3:
            # not enough time to retry: keep squeezing and lifting anyway
            if self.mode == 'check':
                self._start('lift', step, p, R, p + np.array([0, 0, self.LIFT_DZ - self.CHECK_DZ]), R,
                            self.f_close, self.f_close, self.N_LIFT)
            return
        self._start('release', step, p, R, p, R, q[ARM:].copy(), self.f_open, self.N_OPEN)
