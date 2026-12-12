"""Read-only numerical hand geometry, shared with the generated policy."""
import numpy as np
from scipy.spatial.transform import Rotation

class Geometry:

    def __init__(self, description):
        self.description = description

    def transforms(self, q):
        q = np.asarray(q)
        transforms = {self.description['root']: np.eye(4)}
        for j in self.description['joints']:
            motion = np.eye(4)
            if j['index'] is not None:
                value = q[j['index']]
                axis = np.asarray(j['axis'])
                if j['type'] == 'prismatic':
                    motion[:3, 3] = value * axis
                else:
                    motion[:3, :3] = Rotation.from_rotvec(value * axis).as_matrix()
            transforms[j['child']] = transforms[j['parent']] @ np.asarray(j['origin']) @ motion
        return transforms

    def surface(self, q):
        ts = self.transforms(q)
        return np.concatenate([np.asarray(points) @ ts[name][:3, :3].T + ts[name][:3, 3] for (name, points) in self.description['surface'].items()])
