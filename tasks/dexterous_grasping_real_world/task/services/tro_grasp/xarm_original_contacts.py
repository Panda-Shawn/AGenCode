"""Native PhysX contact scoring for the complete arm and hand, every physics step."""
import re
import numpy as np

class XArmContacts:
    def __init__(self,sim,stage,n,max_clutter):
        import torch
        import omni.physics.tensors as physics_tensors
        from pxr import Usd,UsdPhysics
        self.torch=torch;self.n=n;self.hold=[];self.collisions=[];self.support=[];self.table_support=[];self.clutter_support=[]
        self.view=physics_tensors.create_simulation_view('torch');self.view.set_subspace_roots('/')
        paths=[str(p.GetPath()).replace('/World/env_00000','/World/env_*') for p in Usd.PrimRange(stage.GetPrimAtPath('/World/env_00000/Hand')) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        thumb=[p for p in paths if 'thumb' in p];fingers=[p for p in paths if any(x in p for x in ('index','middle','mid_','ring','pinky'))]
        arm=[p for p in paths if not p.rsplit('/',1)[1].startswith('right_hand_')]
        assert thumb and fingers and arm
        self.target=self.view.create_rigid_contact_view('/World/env_*/Target',thumb+fingers+arm,max_contact_data_count=n*512)
        self.thumb_count=len(thumb);self.finger_count=len(fingers)
        assert self.target.sensor_count==n and self.target.filter_count==len(thumb+fingers+arm)
        assert list(self.target.sensor_paths)==['/World/env_%05d/Target'%i for i in range(n)]
        env=['/World/env_*/Table']+['/World/env_*/Clutter_%d'%j for j in range(max_clutter)]
        self.robot_env=self.view.create_rigid_contact_view(paths,[env for _ in paths],max_contact_data_count=n*1024)
        self.target_env=self.view.create_rigid_contact_view('/World/env_*/Target',env,max_contact_data_count=n*512)
        assert self.target_env.sensor_count==n and self.target_env.filter_count==1+max_clutter
        assert self.robot_env.filter_count==1+max_clutter
        self.slots=torch.tensor([int(re.search(r'env_(\d+)',p).group(1)) for p in self.robot_env.sensor_paths],device='cuda:0',dtype=torch.long)
        self.audit=dict(target_sensor_count=n,thumb_filters=thumb,finger_filters=fingers,arm_filters=arm,environment_filters=env,robot_environment_sensor_count=self.robot_env.sensor_count,force_threshold_n=1e-5,per_physics_step=True,self_collision_enabled=True,source_self_collision_setting='original XHand palm/finger exclusions; other self collisions enabled',environment_actors='kinematic rigid; absent slots have collision disabled',clutter_slots=max_clutter,contact_revision='kinematic_environment_v2')
        self.sensor_names=[p.rsplit("/",1)[-1] for p in self.robot_env.sensor_paths]
        self.sensor_hit_substeps=torch.zeros(len(self.sensor_names),device="cuda:0",dtype=torch.int32)
        self.begin()
    def begin(self):
        t=self.torch;self.thumb=t.zeros(self.n,device='cuda:0',dtype=t.bool);self.fingers=self.thumb.clone();self.bad=self.thumb.clone();self.supported=self.thumb.clone();self.table_supported=self.thumb.clone();self.clutter_supported=self.thumb.clone()
    def update(self):
        t=self.torch
        active=t.linalg.vector_norm(self.target.get_contact_force_matrix(.0025),dim=-1)>1e-5
        k=self.thumb_count;j=k+self.finger_count
        self.thumb|=active[:,:k].any(dim=1);self.fingers|=active[:,k:j].any(dim=1);self.bad|=active[:,j:].any(dim=1)
        hit=(t.linalg.vector_norm(self.robot_env.get_contact_force_matrix(.0025),dim=-1)>1e-5).any(dim=1)
        self.sensor_hit_substeps+=hit.to(t.int32)
        counts=t.zeros(self.n,device='cuda:0',dtype=t.int32);counts.scatter_add_(0,self.slots,hit.to(t.int32));self.bad|=counts>0
        support=t.linalg.vector_norm(self.target_env.get_contact_force_matrix(.0025),dim=-1)>1e-5
        self.supported|=support.any(dim=1);self.table_supported|=support[:,0];self.clutter_supported|=support[:,1:].any(dim=1)
    def end(self):
        self.hold.append((self.thumb&self.fingers).cpu().numpy().copy());self.collisions.append(self.bad.cpu().numpy().copy());self.support.append(self.supported.cpu().numpy().copy());self.table_support.append(self.table_supported.cpu().numpy().copy());self.clutter_support.append(self.clutter_supported.cpu().numpy().copy())
    def result(self,slot):
        h=np.asarray(self.hold);b=np.asarray(self.collisions);s=np.asarray(self.support)
        counts=self.sensor_hit_substeps.cpu().numpy();slots=self.slots.cpu().numpy()
        bodies={self.sensor_names[i]:int(counts[i]) for i in np.flatnonzero((slots==slot)&(counts>0))}
        return dict(target_table_support_steps=int(np.asarray(self.table_support)[:,slot].sum()),target_clutter_support_steps=int(np.asarray(self.clutter_support)[:,slot].sum()),robot_environment_contact_body_substeps=bodies,opposition_contact_fraction_final_second=float(h[-20:,slot].mean()),path_collision=bool(b[:,slot].any()),target_supported_final_second=bool(s[-20:,slot].any()),opposition_contact_steps=int(h[:,slot].sum()),contact_force_threshold_n=1e-5)
