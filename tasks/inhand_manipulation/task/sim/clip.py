"""Distal-phalanx CLIP audit (pure observer; actions unchanged):
the distal phalanges (link_3/7/11/15) collide only through the tip sphere in the bundle URDF, so the object can pass through them.
Each distal phalanx = capsule axis from its joint (distal link origin) to 60 % of the way to the tip-sphere centre, 9 points; a step CLIPS
for a finger when any of its points is closer than CLIP_R - 2 mm = 7.8 mm to the object surface (or inside the object).
Per env (active steps only): clip finger-steps per finger, and the minimum signed distance (m) of the capsule axis to the surface per finger.
Shapes from the fixture: prim['type'] sph (R) / box (x, y, z) / cyl (r, h, axis = object z) exact; pyr (and anything else with hull_v) =
exact distance to the convex hull of hull_v (triangles: projection inside, else nearest edge; sign from the face planes)."""
import xml.etree.ElementTree as ET
import torch

CLIP_R = 0.0098
CLIP_TH = CLIP_R - 0.002
URDF0 = __import__('os').environ['IH_B'] + '/runtime/hora/repo/assets/allegro/allegro_internal.urdf'
DISTAL_J = ('joint_3.0', 'joint_7.0', 'joint_11.0', 'joint_15.0')     # index, middle, ring, thumb


def qrot(q, v):
    sh = torch.broadcast_shapes(q.shape[:-1], v.shape[:-1]); q = q.expand(*sh, 4); v = v.expand(*sh, 3)
    u, w = q[..., :3], q[..., 3:]; t = 2 * torch.linalg.cross(u, v, dim=-1)
    return v + w * t + torch.linalg.cross(u, t, dim=-1)


def qconj(q):
    return torch.cat([-q[..., :3], q[..., 3:]], -1)


class _Hand:
    """distal link body index + tip-sphere centre offset in the distal frame per finger (same URDF reading as ctrl/hand.py)."""
    def __init__(self, urdf, body_names, d):
        r = ET.parse(urdf).getroot(); J = {j.get('name'): j for j in r.findall('joint')}; L = {l.get('name'): l for l in r.findall('link')}
        vec = lambda s: [float(x) for x in (s or '0 0 0').split()]; bodies, offs = [], []
        for jn in DISTAL_J:
            distal = J[jn].find('child').get('link'); bodies.append(list(body_names).index(distal))
            tj = next(j for j in r.findall('joint') if j.get('type') == 'fixed' and j.find('parent').get('link') == distal)
            o = L[tj.find('child').get('link')].find('collision').find('origin')
            offs.append([a + b for a, b in zip(vec(tj.find('origin').get('xyz')), vec(o.get('xyz') if o is not None else None))])
        self.F = 4; self.distal = torch.tensor(bodies, dtype=torch.long, device=d); self.off = torch.tensor(offs, dtype=torch.float32, device=d)

    def tips(self, o):
        return o['link_pos'][:, self.distal] + qrot(o['link_quat'][:, self.distal], self.off[None])


class Clip:
    def __init__(self, priv, fx):
        self.priv = priv; d = priv.device; n = priv.n
        self.hand = _Hand(fx.get('hand_urdf') or URDF0, priv.body_names, d)
        pr = fx.get('prim') or {}; t = pr.get('type')
        if t is None and fx.get('sphere'): t, pr = 'sph', dict(R=fx['radius'])
        self.t = t
        if t == 'sph': self.R = float(pr['R'])
        elif t == 'box': self.half = torch.tensor([pr['x'], pr['y'], pr['z']], device=d) / 2
        elif t == 'cyl': self.r = float(pr['r']); self.hh = float(pr['h']) / 2
        else:
            import numpy as np
            from scipy.spatial import ConvexHull
            V = np.asarray(fx['hull_v'], dtype=np.float64); H = ConvexHull(V); self.t = 'hull'
            self.pn = torch.tensor(H.equations[:, :3], dtype=torch.float32, device=d)
            self.pd = torch.tensor(H.equations[:, 3], dtype=torch.float32, device=d)
            T = torch.tensor(V[H.simplices], dtype=torch.float32, device=d)                   # (T,3,3) triangles
            self.ta, self.tb, self.tc = T[:, 0], T[:, 1], T[:, 2]
            nn = torch.linalg.cross(self.tb - self.ta, self.tc - self.ta, dim=-1); self.tn = nn / nn.norm(dim=-1, keepdim=True)
        self.tt = torch.linspace(0, 1, 9, device=d)
        self.steps = torch.zeros(n, self.hand.F, device=d); self.min_sd = torch.full((n, self.hand.F), 9.0, device=d)

    def sdf(self, p):
        if self.t == 'sph': return p.norm(dim=-1) - self.R
        if self.t == 'box':
            q = p.abs() - self.half
            return q.clamp(min=0).norm(dim=-1) + q.amax(-1).clamp(max=0)
        if self.t == 'cyl':
            dx = p[..., :2].norm(dim=-1) - self.r; dz = p[..., 2].abs() - self.hh
            return torch.stack([dx, dz], -1).clamp(min=0).norm(dim=-1) + torch.maximum(dx, dz).clamp(max=0)
        P = p[..., None, :]                                                                    # (...,1,3) vs (T,3)
        a, b, c, nrm = self.ta, self.tb, self.tc, self.tn
        h = ((P - a) * nrm).sum(-1)                                                            # signed height over each triangle plane
        x = P - h[..., None] * nrm                                                             # projection
        def side(u, v): return (torch.linalg.cross((v - u).expand_as(x), x - u, dim=-1) * nrm).sum(-1) >= 0
        inside = side(a, b) & side(b, c) & side(c, a)
        def seg(u, v):
            e = v - u; s = (((P - u) * e).sum(-1) / (e * e).sum(-1).clamp(min=1e-12)).clamp(0, 1)
            return (P - (u + s[..., None] * e)).norm(dim=-1)
        dist = torch.where(inside, h.abs(), torch.minimum(torch.minimum(seg(a, b), seg(b, c)), seg(c, a))).amin(-1)
        ins = ((p @ self.pn.T + self.pd) <= 0).all(-1)
        return torch.where(ins, -dist, dist)

    def update(self, active):
        o = self.priv.obs(); h = self.hand
        j0 = o['link_pos'][:, h.distal]; tip = h.tips(o)                                       # (n,F,3)
        seg = j0[:, :, None] + 0.6 * (tip - j0)[:, :, None] * self.tt[None, None, :, None]     # (n,F,9,3)
        q = o['obj_quat'][:, None, None]
        po = qrot(qconj(q), seg - o['obj_pos'][:, None, None])
        dmin = self.sdf(po).amin(-1)                                                           # (n,F)
        a = active[:, None]
        self.steps += (a & (dmin < CLIP_TH)).float()
        self.min_sd = torch.where(a, torch.minimum(self.min_sd, dmin), self.min_sd)

    def result(self):
        fs = self.steps.sum(1)
        return dict(clip=(fs > 0), clip_fsteps=fs, clip_steps_f=self.steps, clip_min_sd_f=self.min_sd, clip_min_sd=self.min_sd.amin(1))
