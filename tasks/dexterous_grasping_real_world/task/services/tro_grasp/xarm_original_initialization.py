"""Operator-only reachable reset and paired wrist randomization; no finger changes."""
import numpy as np
from scipy.spatial.transform import Rotation
from .xarm_ik import ArmKinematics, transform

class Initializer:
    def __init__(self, urdf, config):
        self.config=config
        self.arm=ArmKinematics(urdf,tip='right_hand_link')
        self.base=np.asarray(config['base_transform'])
        self.inverse=np.linalg.inv(self.base)

    def reset(self, points, environment, draw):
        q=np.asarray(self.config['initial_q']).copy()
        xyz=np.median(points,axis=0)
        xyz[2]=max(np.max(points[:,2]),np.max(environment[:,2]))+.25
        requested=transform(xyz,[np.pi/2,0,np.pi],order='XYZ')
        # A finite arm replaces the virtual wrist. Deterministic workspace
        # adjustment affects the nominal wrist only; fingers and DR are exact.
        adjusted=requested.copy()
        adjusted[:2,3]=np.clip(adjusted[:2,3],-.15,.15)
        adjusted[2,3]=np.clip(adjusted[2,3],.32,.55)
        nominal=self.arm.solve(self.inverse@adjusted,q[:7],starts=3,max_nfev=120,
                              position_tolerance=1e-5,rotation_tolerance=1e-4)
        if not nominal['success']:
            adjusted=np.asarray(self.config['initial_palm_transform']).copy()
            nominal=self.arm.solve(self.inverse@adjusted,q[:7],position_tolerance=1e-5,rotation_tolerance=1e-4)
        if not nominal['success']:raise ValueError('Nominal arm reset IK failed')
        randomized=adjusted.copy()
        randomized[:3,3]+=draw['initial_wrist_translation_m']
        randomized[:3,:3]=Rotation.from_rotvec([0,0,draw['initial_world_z_yaw_rad']]).as_matrix()@adjusted[:3,:3]
        solved=self.arm.solve(self.inverse@randomized,nominal['q'],starts=3,max_nfev=120,
                             position_tolerance=1e-5,rotation_tolerance=1e-4)
        recovery=None
        if not solved['success']:
            # A nominal pose can solve while its randomized neighbour does not.
            # Reuse the existing reachable-reset fallback, retaining the SAME
            # sampled perturbation rather than clipping or resampling DR.
            recovery=dict(reason='randomized_reset_ik_no_solution',
                          original_nominal=adjusted.tolist(),failed_solve=solved)
            adjusted=np.asarray(self.config['initial_palm_transform']).copy()
            randomized=adjusted.copy()
            randomized[:3,3]+=draw['initial_wrist_translation_m']
            randomized[:3,:3]=Rotation.from_rotvec([0,0,draw['initial_world_z_yaw_rad']]).as_matrix()@adjusted[:3,:3]
            solved=self.arm.solve(self.inverse@randomized,q[:7],starts=3,max_nfev=180,
                                 position_tolerance=1e-5,rotation_tolerance=1e-4)
        if not solved['success']:raise ValueError('Randomized arm reset IK failed: '+str(solved))
        q[:7]=solved['q']
        assert np.array_equal(q[7:],np.r_[1.83,np.zeros(11)])
        return q,dict(requested_nominal=requested.tolist(),reachable_nominal=adjusted.tolist(),
                      randomized_desired=randomized.tolist(),actual=(self.base@self.arm.fk(q[:7])).tolist(),
                      wrist_adjustment_m=(adjusted[:3,3]-requested[:3,3]).tolist(),
                      position_error_m=solved['position_error_m'],orientation_error_deg=solved['orientation_error_deg'],
                      finger_q=q[7:].tolist(),initialization_recovery=recovery)
