"""Hand kinematics and surface sampling, with no action or grasp heuristics."""
import numpy as np
from scipy.spatial.transform import Rotation

class Geometry:
    def __init__(self,description):self.description=description

    def transforms(self,q):
        transforms={self.description['root']:np.eye(4)}
        for joint in self.description['joints']:
            motion=np.eye(4)
            if joint['index'] is not None:
                value=q[joint['index']];axis=np.asarray(joint['axis'])
                if joint['type']=='prismatic':motion[:3,3]=value*axis
                else:motion[:3,:3]=Rotation.from_rotvec(value*axis).as_matrix()
            transforms[joint['child']]=transforms[joint['parent']]@np.asarray(joint['origin'])@motion
        return transforms

    def surface(self,q):
        transforms=self.transforms(q)
        return np.concatenate([np.asarray(points)@transforms[name][:3,:3].T+transforms[name][:3,3]
            for name,points in self.description['surface'].items()])
