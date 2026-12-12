"""Reachable scene-conditioned XArm reset plus the existing bounded joint noise."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .xarm_original_initialization import Initializer as ReachableInitializer
from .kinematics import Geometry


class Initializer:
    def __init__(self,protocol,config,description,split):
        self.native=ReachableInitializer(Path(protocol['dataset'])/config['evaluation_urdf'],config)
        self.config=config;self.geometry=Geometry(description)
        self.lower=np.asarray(config['joint_lower_limits'][:7])+1e-7
        self.upper=np.asarray(config['joint_upper_limits'][:7])-1e-7
        self.amplitude=np.deg2rad(protocol['arm_joint_randomization_deg'])

    def reset(self,index,sample_id,draw,points,environment):
        nominal_draw=dict(draw,initial_wrist_translation_m=[0.,0.,0.],initial_world_z_yaw_rad=0.)
        q,nominal_audit=self.native.reset(points,environment,nominal_draw)
        nominal=q[:7].copy()
        low=np.maximum(-self.amplitude,self.lower-nominal)
        high=np.minimum(self.amplitude,self.upper-nominal)
        if np.any(low>high):raise ValueError('Invalid nominal arm configuration')
        delta=low+(np.asarray(draw['arm_joint_uniform'])+1.)*.5*(high-low)
        if not draw['enabled']:delta=np.zeros(7)
        before=self.geometry.transforms(q)['right_hand_link'];q[:7]+=delta
        after=self.geometry.transforms(q)['right_hand_link']
        if not np.array_equal(q[7:],np.r_[1.83,np.zeros(11)]):raise ValueError('Finger initial angles changed')
        return q,dict(version='native_scaling_xarm_reachable_joint_reset_v1',sample_id=sample_id,
            nominal_arm_q=nominal.tolist(),arm_joint_delta_rad=delta.tolist(),
            arm_joint_limits_respected=bool(np.all(q[:7]>=self.lower)&np.all(q[:7]<=self.upper)),
            nominal_palm=before.tolist(),actual=after.tolist(),
            wrist_translation_m=(after[:3,3]-before[:3,3]).tolist(),
            wrist_rotation_deg=float(np.rad2deg(Rotation.from_matrix(after[:3,:3]@before[:3,:3].T).magnitude())),
            finger_q=q[7:].tolist(),reachable_reset=nominal_audit)
