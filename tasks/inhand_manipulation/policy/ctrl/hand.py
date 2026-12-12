"""Allegro finger chains (xa_zrot, own implementation): URDF constants + privileged link poses ->
fingertip sphere centres, finger Jacobians, distal contact forces, and URDF forward kinematics of a joint-space anchor.
Finger order here: index, middle, ring, thumb."""
import math
import xml.etree.ElementTree as ET
import torch

FINGERS = (('index', 'joint_3.0'), ('middle', 'joint_7.0'), ('ring', 'joint_11.0'), ('thumb', 'joint_15.0'))


def qrot(q, v):
    """rotate v by xyzw quaternion q, broadcasting leading dims."""
    sh = torch.broadcast_shapes(q.shape[:-1], v.shape[:-1])
    q = q.expand(*sh, 4); v = v.expand(*sh, 3)
    u, w = q[..., :3], q[..., 3:]
    t = 2 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr]]


def _axis_rot(a, q):
    """(n,3,3) rotations about the unit axis a (3,) by angles q (n,)."""
    K = torch.zeros(3, 3, device=q.device)
    K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -a[2], a[1], a[2], -a[0], -a[1], a[0]
    s, c = torch.sin(q)[:, None, None], torch.cos(q)[:, None, None]
    return torch.eye(3, device=q.device) + s * K + (1 - c) * (K @ K)


class Hand:
    def __init__(self, urdf, dof_names, body_names, device):
        r = ET.parse(urdf).getroot()
        joints = {j.get('name'): j for j in r.findall('joint')}
        by_child = {j.find('child').get('link'): j for j in r.findall('joint')}
        links = {l.get('name'): l for l in r.findall('link')}
        vec = lambda s: [float(x) for x in (s or '0 0 0').split()]
        dofs, bodies, axes, offs, rads, chains, roots = [], [], [], [], [], [], set()
        for _, jd in FINGERS:
            chain = [joints[jd]]
            while chain[0].find('parent').get('link') in by_child and by_child[chain[0].find('parent').get('link')].get('type') == 'revolute':
                chain.insert(0, by_child[chain[0].find('parent').get('link')])
            assert len(chain) == 4, jd
            roots.add(chain[0].find('parent').get('link'))
            dofs.append([list(dof_names).index(j.get('name')) for j in chain])
            bodies.append([list(body_names).index(j.find('child').get('link')) for j in chain])
            axes.append([vec(j.find('axis').get('xyz')) for j in chain])
            distal = chain[-1].find('child').get('link')
            tipj = next(j for j in r.findall('joint') if j.get('type') == 'fixed' and j.find('parent').get('link') == distal)
            col = links[tipj.find('child').get('link')].find('collision'); geo = col.find('geometry')[0]
            assert geo.tag == 'sphere'
            o = col.find('origin')
            offs.append([a + b for a, b in zip(vec(tipj.find('origin').get('xyz')), vec(o.get('xyz') if o is not None else None))])
            rads.append(float(geo.get('radius')))
            chains.append([(vec(j.find('origin').get('xyz')), _rpy(*vec(j.find('origin').get('rpy'))), vec(j.find('axis').get('xyz'))) for j in chain])
        assert len(roots) == 1, roots
        T = lambda x, dt=torch.float32: torch.tensor(x, dtype=dt, device=device)
        self.F = 4; self.device = device
        self.base = list(body_names).index(roots.pop())
        self.dofs = T(dofs, torch.long)          # (F,4) sim dof index per finger joint
        self.bodies = T(bodies, torch.long)      # (F,4) child link body index per joint
        self.axes = T(axes)                      # (F,4,3) joint axes in child frames
        self.off = T(offs)                       # (F,3) tip sphere centre in the distal frame
        self.r = T(rads)                         # (F,) tip sphere radius
        self.chain = [[(T(x), T(R), T(a)) for x, R, a in ch] for ch in chains]

    def tips(self, obs):
        b = self.bodies[:, 3]
        return obs['link_pos'][:, b] + qrot(obs['link_quat'][:, b], self.off[None])

    def jac(self, obs, pts):
        """(n,F,3,4): d pts / d q_finger for points pts (n,F,3) rigidly attached to the distal links."""
        o = obs['link_pos'][:, self.bodies]                                    # (n,F,4,3)
        a = qrot(obs['link_quat'][:, self.bodies], self.axes[None])
        return torch.cross(a, pts[:, :, None] - o, dim=-1).transpose(-1, -2)

    def cforce(self, obs):
        return obs['cforce'][:, self.bodies[:, 3]]                            # (n,F,3)

    def fk(self, obs, qa):
        """Anchor kinematics: joint configuration qa (n,16) -> tip sphere centres (n,F,3) and Jacobians (n,F,3,4), world frame,
        using the measured base pose (the hand base is fixed)."""
        bp = obs['link_pos'][:, self.base]; bq = obs['link_quat'][:, self.base]; n = len(bp)
        tips, jacs = [], []
        for k in range(self.F):
            q = qa[:, self.dofs[k]]
            R = torch.eye(3, device=qa.device).expand(n, 3, 3); p = torch.zeros(n, 3, device=qa.device); org, axw = [], []
            for j, (xyz, R0, ax) in enumerate(self.chain[k]):
                p = p + R @ xyz; R = R @ R0
                org.append(p); axw.append(R @ ax)
                R = R @ _axis_rot(ax, q[:, j])
            tip = p + R @ self.off[k]
            J = torch.stack([torch.cross(axw[j], tip - org[j], dim=-1) for j in range(4)], -1)   # (n,3,4) base frame
            tips.append(tip); jacs.append(J)
        tips = torch.stack(tips, 1); jacs = torch.stack(jacs, 1)
        tw = bp[:, None] + qrot(bq[:, None], tips)
        Jw = qrot(bq[:, None, None], jacs.transpose(-1, -2)).transpose(-1, -2)
        return tw, Jw
