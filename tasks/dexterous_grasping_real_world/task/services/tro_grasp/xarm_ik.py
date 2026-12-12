"""Offline, joint-limited arm reachability checks; no hardware or simulator I/O.

URDF origins use extrinsic xyz; the script-policy virtual wrist uses intrinsic
XYZ. A failed local numerical solve is reported as no_solution_found, not a
proof of unreachability.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def transform(xyz=(0., 0., 0.), rpy=(0., 0., 0.), order='xyz'):
    out = np.eye(4)
    out[:3, :3] = Rotation.from_euler(order, rpy).as_matrix()
    out[:3, 3] = xyz
    return out


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def log_left_inverse(v):
    theta = np.linalg.norm(v)
    a = skew(v)
    coefficient = (1./12. + theta**2/720. if theta < 1e-4 else
                   (1. - .5*theta/np.tan(.5*theta))/theta**2)
    return np.eye(3) - .5*a + coefficient*(a@a)


class ArmKinematics:
    def __init__(self, urdf, joint_names=None, tip='right_hand_palm_link'):
        self.path = Path(urdf)
        root = ET.parse(self.path).getroot()
        self.joint_names = tuple(joint_names or ['joint%d' % i for i in range(1, 8)])
        by_child = {}
        for node in root.findall('joint'):
            origin = node.find('origin')
            xyz = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
            rpy = np.fromstring(origin.get('rpy', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
            axis = node.find('axis')
            axis = np.fromstring(axis.get('xyz'), sep=' ') if axis is not None else np.array([0., 0., 1.])
            limit = node.find('limit')
            by_child[node.find('child').get('link')] = dict(
                name=node.get('name'), kind=node.get('type'), parent=node.find('parent').get('link'),
                child=node.find('child').get('link'), origin=transform(xyz, rpy), axis=axis,
                lower=float(limit.get('lower', '-6.283185307179586')) if limit is not None else 0.,
                upper=float(limit.get('upper', '6.283185307179586')) if limit is not None else 0.,
                velocity=float(limit.get('velocity', 'inf')) if limit is not None else 0.)
        chain = []
        current = tip
        while current in by_child:
            joint = by_child[current]
            chain.append(joint)
            current = joint['parent']
        self.base = current
        self.tip = tip
        self.chain = list(reversed(chain))
        active = [j for j in self.chain if j['kind'] != 'fixed']
        if [j['name'] for j in active] != list(self.joint_names):
            raise ValueError('Unexpected arm chain / joint order')
        self.lower = np.array([j['lower'] for j in active])
        self.upper = np.array([j['upper'] for j in active])
        self.velocity = np.array([j['velocity'] for j in active])
        self.mount = np.eye(4)
        last_active = max(i for i,j in enumerate(self.chain) if j['kind'] != 'fixed')
        for joint in self.chain[last_active+1:]:
            self.mount = self.mount @ joint['origin']
        self.shoulder = self.chain[0]['origin'][:3, 3].copy()
        self.flange_radius_bound = sum(np.linalg.norm(j['origin'][:3, 3])
                                      for j in self.chain[1:last_active+1])

    def frames(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (len(self.joint_names),) or not np.isfinite(q).all():
            raise ValueError('Invalid arm state')
        frame = np.eye(4)
        frames = {self.base: frame.copy()}
        axes, origins = [], []
        i = 0
        for joint in self.chain:
            frame = frame @ joint['origin']
            if joint['kind'] != 'fixed':
                axes.append(frame[:3,:3] @ joint['axis'])
                origins.append(frame[:3,3].copy())
                motion = np.eye(4)
                motion[:3,:3] = Rotation.from_rotvec(joint['axis']*q[i]).as_matrix()
                frame = frame @ motion
                i += 1
            frames[joint['child']] = frame.copy()
        return frames, np.asarray(axes), np.asarray(origins)

    def fk(self, q):
        return self.frames(q)[0][self.tip]

    def jacobian(self, q):
        frames, axes, origins = self.frames(q)
        tip = frames[self.tip][:3,3]
        return np.vstack((np.cross(axes, tip-origins).T, axes.T))

    @staticmethod
    def errors(actual, desired):
        return (float(np.linalg.norm(actual[:3,3]-desired[:3,3])),
                float(Rotation.from_matrix(desired[:3,:3].T@actual[:3,:3]).magnitude()))

    def solve(self, desired, seed, *, starts=1, position_tolerance=.001,
              rotation_tolerance=np.deg2rad(1.), max_nfev=100, rng_seed=0,
              bounds=None):
        desired = np.asarray(desired, dtype=float)
        if desired.shape != (4,4) or not np.isfinite(desired).all():
            raise ValueError('Invalid target transform')
        lo, hi = (self.lower, self.upper) if bounds is None else bounds
        lo, hi = np.maximum(lo,self.lower), np.minimum(hi,self.upper)
        if np.any(hi<=lo):raise ValueError('Empty IK bounds')
        seed = np.clip(np.asarray(seed), lo+1e-9, hi-1e-9)
        flange = desired @ np.linalg.inv(self.mount)
        distance = float(np.linalg.norm(flange[:3,3]-self.shoulder))
        # A permitted palm rotation also moves the inferred flange. Include
        # that lever-arm allowance before declaring the pose unreachable.
        reach_slack = position_tolerance + 2*np.linalg.norm(self.mount[:3,3])*np.sin(rotation_tolerance/2)
        beyond = distance > self.flange_radius_bound + reach_slack
        rotation_weight = .15
        cache = {}
        def evaluate(q):
            if 'q' not in cache or not np.array_equal(cache['q'],q):
                frames, axes, origins = self.frames(q)
                actual = frames[self.tip]
                angle = Rotation.from_matrix(desired[:3,:3].T@actual[:3,:3]).as_rotvec()
                j = np.vstack((np.cross(axes,actual[:3,3]-origins).T,
                     rotation_weight*log_left_inverse(angle)@desired[:3,:3].T@axes.T))
                cache.update(q=q.copy(), residual=np.r_[actual[:3,3]-desired[:3,3],rotation_weight*angle], jacobian=j)
            return cache['residual'],cache['jacobian']
        guesses = [seed]
        rng = np.random.default_rng(rng_seed)
        for _ in range(max(0,starts-1)):
            sample_lo, sample_hi = (np.maximum(lo,-np.pi),np.minimum(hi,np.pi)) if bounds is None else (lo,hi)
            guesses.append(rng.uniform(sample_lo,sample_hi))
        best = None
        for i,guess in enumerate(guesses):
            fit = least_squares(lambda q:evaluate(q)[0], guess,
                    jac=lambda q:evaluate(q)[1], bounds=(lo,hi), max_nfev=max_nfev,
                    ftol=1e-9,xtol=1e-9,gtol=1e-9)
            position,angle = self.errors(self.fk(fit.x),desired)
            ok = position<=position_tolerance and angle<=rotation_tolerance
            row = dict(success=bool(ok),status='solved' if ok else 'no_solution_found',
                       q=fit.x.tolist(),position_error_m=position,orientation_error_deg=float(np.rad2deg(angle)),
                       attempts=i+1,nfev=int(fit.nfev),flange_shoulder_distance_m=distance,
                       flange_radius_upper_bound_m=float(self.flange_radius_bound),
                       reach_tolerance_allowance_m=float(reach_slack),
                       outside_geometric_reach_bound=bool(beyond),
                       minimum_joint_margin_rad=float(np.min(np.minimum(fit.x-self.lower,self.upper-fit.x))))
            objective=position/position_tolerance+angle/rotation_tolerance
            if best is None or objective<best[0]:best=(objective,row)
            if ok:return row
        best[1]['attempts']=len(guesses)
        # Translation-only sphere test is conservative; no assertion of global
        # infeasibility is made for targets inside it.
        return best[1]

