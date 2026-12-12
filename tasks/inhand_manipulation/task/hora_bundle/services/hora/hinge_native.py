"""Common-reset rotor tasks: constrained variants and an opt-in true free body."""
import os
import sys
from pathlib import Path
import numpy as np


class HingeNative:
    def __init__(self, scenes, *, camera_enabled=False):
        repo = Path(__file__).resolve().parents[2] / 'runtime/hora/repo'
        sys.path.insert(0, str(repo)); os.chdir(repo)
        import isaacgym
        from isaacgym import gymapi, gymtorch
        import torch
        from hora.utils.misc import set_seed
        from hydra import initialize_config_dir, compose
        from omegaconf import OmegaConf, open_dict
        from hora.tasks.allegro_hand_hora import AllegroHandHora, quat_to_axis_angle
        from isaacgym.torch_utils import unscale, tensor_clamp, quat_mul, quat_conjugate, quat_apply
        # Resolvers used by the HORA task config (registered by HORA's train.py upstream).
        for key, fn in (('eq', lambda x, y: x.lower() == y.lower()), ('contains', lambda x, y: x.lower() in y.lower()),
                        ('if', lambda pred, a, b: a if pred else b), ('resolve_default', lambda default, arg: default if arg == '' else arg)):
            if not OmegaConf.has_resolver(key): OmegaConf.register_new_resolver(key, fn)
        set_seed(20261124); torch.set_num_threads(4)
        import json
        setup_path = Path(scenes[0]["hinge_setup"])
        setup = json.loads(setup_path.read_text())
        measure_tripod = bool(scenes[0].get('measure_tripod_contacts', False))
        tensor_pipeline = scenes[0].get('tensor_pipeline', 'gpu')
        assert tensor_pipeline in ('gpu', 'cpu')
        assert all(s.get('tensor_pipeline', 'gpu') == tensor_pipeline and bool(s.get('measure_tripod_contacts', False)) == measure_tripod for s in scenes)
        if measure_tripod:
            assert tensor_pipeline == 'cpu' and setup.get('hand_model') == 'leap_tro_v1' and setup.get('translation_mode') in ('spherical','free_body') and setup.get('object_shape') == 'sphere'
            from .tripod_contact import pair_normal_loads, BODY_GROUPS
        measure_lateral_force = bool(scenes[0].get('measure_lateral_force', False))
        assert all(bool(s.get('measure_lateral_force', False)) == measure_lateral_force for s in scenes)
        measure_fingertip_gap = bool(scenes[0].get('measure_fingertip_gap', False))
        assert all(bool(s.get('measure_fingertip_gap', False)) == measure_fingertip_gap for s in scenes)
        mode = setup.get('translation_mode', 'fixed')
        free_body = mode == 'free_body'
        spherical = mode == 'spherical'
        target_axis = np.asarray(setup.get('target_axis', [0., 0., -1.]), dtype=float)
        if target_axis.shape != (3,) or not np.isfinite(target_axis).all() or abs(np.linalg.norm(target_axis)-1.) > 1e-6:
            raise ValueError('Target axis must be a unit world vector')
        self.target_axis = target_axis
        self.spherical = spherical
        self.sphere_object = sphere_object = setup.get('object_shape') == 'sphere'
        if spherical and setup.get('object_shape') != 'sphere':
            raise ValueError('Spherical fixture requires sphere geometry')
        custom_hand = setup.get('hand_model') == 'leap_tro_v1'
        if custom_hand:
            import hashlib
            hand_asset_path = Path(setup['hand_asset_path'])
            if hashlib.sha256(hand_asset_path.read_bytes()).hexdigest() != setup['hand_asset_sha256']:
                raise ValueError('Frozen LEAP Hand asset changed')
        hand_base = setup.get('hand_base_pose')
        if hand_base is not None:
            if not free_body and not custom_hand: raise ValueError('Custom hand base requires a free rigid-body task or explicit LEAP fixture')
            for key,size in [('position',3),('quaternion_wxyz',4)]:
                value=np.asarray(hand_base[key],dtype=float)
                if value.shape!=(size,) or not np.isfinite(value).all():raise ValueError('Invalid hand base '+key)
            if abs(np.linalg.norm(hand_base['quaternion_wxyz'])-1.)>1e-6:raise ValueError('Hand base quaternion must be unit length')
        hand_base_position = hand_base['position'] if hand_base else [0,0,.5]
        object_quaternion = setup['initialization'].get('object_quaternion_wxyz',[1.,0.,0.,0.])
        if (np.asarray(object_quaternion).shape!=(4,) or not np.isfinite(object_quaternion).all()
                or abs(np.linalg.norm(object_quaternion)-1.)>1e-6):raise ValueError('Invalid object reset quaternion')
        if not free_body and object_quaternion!=[1.,0.,0.,0.]:raise ValueError('Custom object rotation requires free body')
        self.free_body = free_body
        slide_axes = {'fixed': (), 'passive_z': ('z',), 'passive_xyz': ('x','y','z'), 'free_body': (), 'spherical': ()}[mode]
        slide_z = free_body or 'z' in slide_axes
        object_dofs = 0 if free_body else 3 if spherical else 1 + len(slide_axes)
        object_bodies = 1 if free_body else 2 + len(slide_axes)
        rotor_local_body = 0 if free_body else 1 + len(slide_axes)
        yaw_dof = None if free_body or spherical else 16 + len(slide_axes)
        total_dofs = 16 + object_dofs
        self.slide_z = slide_z
        self.total_dofs = total_dofs
        self.yaw_dof = yaw_dof
        n = len(scenes)
        if not 1 <= n <= 256: raise ValueError('Batch must contain 1..256 scenes')
        for s in scenes:
            if not 0 <= s['grasp_index'] < 50000: raise ValueError('Bad cache index')

        class GymProxy:
            def __init__(self, gym): self.original = gym; self.next = 0
            def __getattr__(self, name): return getattr(self.original, name)
            def create_env(self, *args):
                # The source creates/randomizes actors immediately after create_env.
                np.random.seed(scenes[self.next]['seed']); self.next += 1
                return self.original.create_env(*args)
            def set_actor_scale(self, env, actor, scale):
                return self.original.set_actor_scale(env, actor, .8)

        class FixedBatch(AllegroHandHora):
            recording = False
            def render(self, *args, **kwargs):
                # CPU contact queries must observe the just-completed simulation tick.
                if tensor_pipeline == 'cpu': self.gym.fetch_results(self.sim, True)
                result = super().render(*args, **kwargs)
                if measure_tripod and hasattr(self, 'tripod_ticks'):
                    loads = [pair_normal_loads(self.gym.get_env_rigid_contacts(env), self.rotor_body, self.finger_body_ids) for env in self.envs]
                    self.tripod_ticks.append(np.stack([v[0] for v in loads]))
                    self.distal_ticks.append(np.stack([v[1] for v in loads]))
                    self.other_contact_ticks.append(np.array([v[2] for v in loads]))
                # VecTask calls render after EACH simulate, including headless runs.
                # Read contact loads only: joint/bearing reactions must not cancel
                # the hand's horizontal load in this constrained training stage.
                if measure_lateral_force and hasattr(self, 'lateral_force_ticks'):
                    self.gym.refresh_net_contact_force_tensor(self.sim)
                    self.lateral_force_ticks.append(self.contact_forces[:, self.rotor_body].clone())
                if measure_fingertip_gap and hasattr(self, 'fingertip_gap_ticks'):
                    self.gym.refresh_rigid_body_state_tensor(self.sim)
                    state=self.rigid_body_states[:,self.terminal_body_indices]
                    quat=state[:,:,None,3:7].expand(n,4,2,4).reshape(-1,4)
                    offsets=self.terminal_local_centers[None].expand(n,4,2,3).reshape(-1,3)
                    centers=quat_apply(quat,offsets).reshape(n,4,2,3)+state[:,:,None,:3]
                    gaps=[]
                    for a,b in terminal['pairs']:
                        gap=(centers[:,a,:,None]-centers[:,b,None]).norm(dim=-1)
                        gap-=self.terminal_radii[a,:,None]+self.terminal_radii[b,None,:]
                        gaps.append(gap.reshape(n,-1).min(dim=1).values)
                    self.fingertip_gap_ticks.append(torch.stack(gaps,dim=1).clone())
                return result
            def _setup_object_info(self, config):
                self.object_type = 'cylinder_default'; self.object_type_list = ['cylinder_fixed']
                self.object_type_prob = [1.]
                self.asset_files_dict = {'cylinder_fixed': 'assets/cylinder/default/0000.urdf'}
            def _update_priv_buf(self, env_id, name, value, lower=None, upper=None):
                return super()._update_priv_buf(env_id, name, .8 if name == 'obj_scale' else value, lower, upper)
            def _create_object_asset(self):
                if not custom_hand:
                    return super()._create_object_asset()
                # Isaac Gym concatenates its root and file arguments literally.
                # Load the frozen alternate hand with a real parent + basename.
                options=gymapi.AssetOptions()
                options.fix_base_link=True;options.collapse_fixed_joints=True
                options.disable_gravity=True;options.flip_visual_attachments=False
                options.thickness=.001;options.angular_damping=.01
                options.default_dof_drive_mode=gymapi.DOF_MODE_EFFORT
                self.hand_asset=self.gym.load_asset(self.sim,str(hand_asset_path.parent),hand_asset_path.name,options)
                if self.gym.get_asset_dof_count(self.hand_asset)!=16:
                    raise ValueError('LEAP asset must expose exactly sixteen finger joints')
                self.object_asset_list=[]  # _create_envs loads the actual passive fixture.
            def _create_envs(self, num_envs, spacing, num_per_row):
                self._create_ground_plane(); self._create_object_asset()
                opt=gymapi.AssetOptions();opt.fix_base_link=not free_body;opt.collapse_fixed_joints=False
                opt.disable_gravity=False;opt.default_dof_drive_mode=gymapi.DOF_MODE_NONE
                opt.angular_damping=0.;opt.linear_damping=0.
                opt.use_mesh_materials = sphere_object
                rotor=self.gym.load_asset(self.sim,str(setup_path.parent),'rotor.urdf',opt)
                assert self.gym.get_asset_dof_count(rotor)==object_dofs
                assert self.gym.get_asset_rigid_body_count(rotor)==object_bodies
                if spherical:
                    assert all(self.gym.get_asset_dof_type(rotor, i) == gymapi.DOF_ROTATION for i in range(3))
                else:
                    assert self.gym.get_asset_dof_names(rotor)==([] if free_body else ['passive_'+axis+'_slide' for axis in slide_axes]+['passive_z'])
                assert self.gym.get_asset_rigid_body_names(rotor)[rotor_local_body]=='rotor'
                self.num_allegro_hand_dofs=16
                props=self.gym.get_asset_dof_properties(self.hand_asset)
                self.allegro_hand_dof_lower_limits=torch.tensor(props['lower'].copy(),device=self.device)
                self.allegro_hand_dof_upper_limits=torch.tensor(props['upper'].copy(),device=self.device)
                props['effort']=.5;props['stiffness']=0.;props['damping']=0.
                props['driveMode']=gymapi.DOF_MODE_EFFORT;props['friction']=.01;props['armature']=.001
                rotor_props=self.gym.get_asset_dof_properties(rotor)
                rotor_props['driveMode']=gymapi.DOF_MODE_NONE;rotor_props['stiffness']=0.;rotor_props['damping']=0.;rotor_props['friction']=0.;rotor_props['armature']=0.
                hand_pose,_=self._init_object_pose();obj_pose=gymapi.Transform();obj_pose.p=gymapi.Vec3(*setup['initialization']['center'])
                if hand_base is not None:
                    hand_pose.p=gymapi.Vec3(*hand_base_position)
                    w,x,y,z=hand_base['quaternion_wxyz'];hand_pose.r=gymapi.Quat(x,y,z,w)
                if free_body:
                    w,x,y,z=object_quaternion;obj_pose.r=gymapi.Quat(x,y,z,w)
                self.envs=[];self.hand_indices=[];self.object_indices=[];self.object_init_state=[]
                self.num_allegro_hand_bodies=self.gym.get_asset_rigid_body_count(self.hand_asset)
                self.num_allegro_hand_shapes=self.gym.get_asset_rigid_shape_count(self.hand_asset)
                for i in range(num_envs):
                    rng=np.random.default_rng([scenes[i]['seed'],1947])
                    env=self.gym.create_env(self.sim,gymapi.Vec3(-spacing,-spacing,0),gymapi.Vec3(spacing,spacing,spacing),num_per_row)
                    # Preserve the original Allegro aggregate path. LEAP has 71
                    # hand shapes; the inherited aggregate path corrupts native
                    # allocations in this fixture. Use the validated nonaggregate
                    # broad phase for LEAP, retaining collision groups and filters.
                    if not custom_hand:
                        self.gym.begin_aggregate(env,(self.num_allegro_hand_bodies+object_bodies)*20,(self.num_allegro_hand_shapes+2)*20,True)
                    hand=self.gym.create_actor(env,self.hand_asset,hand_pose,'hand',i,-1,0)
                    self.gym.set_actor_dof_properties(env,hand,props)
                    obj=self.gym.create_actor(env,rotor,obj_pose,'object',i,0,0)
                    if not free_body:self.gym.set_actor_dof_properties(env,obj,rotor_props)
                    self.hand_indices.append(self.gym.get_actor_index(env,hand,gymapi.DOMAIN_SIM));self.object_indices.append(self.gym.get_actor_index(env,obj,gymapi.DOMAIN_SIM))
                    if measure_fingertip_gap:
                        terminal_indices=[self.gym.find_actor_rigid_body_index(env,hand,name,gymapi.DOMAIN_ENV) for name in terminal['body_names']]
                        assert all(x>=0 for x in terminal_indices), terminal_indices
                        if i==0:
                            self.terminal_body_indices=terminal_indices
                            self.terminal_local_centers=torch.tensor(terminal['centers'],dtype=torch.float32,device=self.device)
                            self.terminal_radii=torch.tensor(terminal['radii'],dtype=torch.float32,device=self.device)
                        assert terminal_indices==self.terminal_body_indices
                    body=self.gym.find_actor_rigid_body_index(env,obj,'rotor',gymapi.DOMAIN_ENV)
                    if i==0:self.rotor_body=body
                    assert body==self.rotor_body
                    if measure_tripod:
                        body_ids = [[self.gym.find_actor_rigid_body_index(env,hand,name,gymapi.DOMAIN_ENV) for name in group] for group in BODY_GROUPS]
                        assert all(b >= 0 for group in body_ids for b in group)
                        if i == 0: self.finger_body_ids = body_ids
                        assert body_ids == self.finger_body_ids
                    mass=float(rng.uniform(self.randomize_mass_lower,self.randomize_mass_upper))
                    bp=self.gym.get_actor_rigid_body_properties(env,obj);ratio=mass/bp[rotor_local_body].mass
                    bp[rotor_local_body].mass=mass
                    for row in ('x','y','z'):
                        v=getattr(bp[rotor_local_body].inertia,row);v.x*=ratio;v.y*=ratio;v.z*=ratio
                    self.gym.set_actor_rigid_body_properties(env,obj,bp,False)
                    mu=float(rng.uniform(self.randomize_friction_lower,self.randomize_friction_upper))
                    for actor in (hand,obj):
                        shapes=self.gym.get_actor_rigid_shape_properties(env,actor)
                        for shape in shapes:shape.friction=mu
                        self.gym.set_actor_rigid_shape_properties(env,actor,shapes)
                    self._update_priv_buf(i,'obj_mass',mass);self._update_priv_buf(i,'obj_friction',mu)
                    self._update_priv_buf(i,'obj_scale',.8);self._update_priv_buf(i,'obj_com',[0,0,0])
                    if not custom_hand:self.gym.end_aggregate(env)
                    w,x,y,z=object_quaternion
                    self.envs.append(env);self.object_init_state.append([*setup['initialization']['center'],x,y,z,w,0,0,0,0,0,0])
                self.hand_indices=torch.tensor(self.hand_indices,dtype=torch.long,device=self.device)
                self.object_indices=torch.tensor(self.object_indices,dtype=torch.long,device=self.device)
                self.object_rb_handles=torch.tensor([self.rotor_body],dtype=torch.long,device=self.device)
                self.object_init_state=torch.tensor(self.object_init_state,dtype=torch.float32,device=self.device)
            def _refresh_gym(self):
                self.gym.refresh_dof_state_tensor(self.sim);self.gym.refresh_actor_root_state_tensor(self.sim)
                self.gym.refresh_rigid_body_state_tensor(self.sim);self.gym.refresh_net_contact_force_tensor(self.sim)
                offset=self.root_state_tensor[self.hand_indices,:3]-torch.tensor(hand_base_position,device=self.device)
                body=self.rigid_body_states[:,self.rotor_body]
                self.object_pos=body[:,:3]-offset;self.object_rot=body[:,3:7]
                self.object_linvel=body[:,7:10];self.object_angvel=body[:,10:13]
                self.object_pose=torch.cat((self.object_pos,self.object_rot),1)
            def reset_idx(self, ids):
                if self.recording:return
                q=torch.tensor(setup['initialization']['joint_positions'],device=self.device)
                self.allegro_hand_dof_pos[ids]=q;self.allegro_hand_dof_vel[ids]=0.
                ds=self.dof_state.view(n,total_dofs,2);ds[ids,16:,:]=0.
                if not free_body and not spherical:ds[ids,yaw_dof,0]=float(setup['initial_yaw'])
                targets=torch.tensor(setup['initialization'].get('joint_targets',setup['initialization']['joint_positions']),device=self.device)
                self.prev_targets[ids]=targets;self.cur_targets[ids]=targets;self.init_pose_buf[ids]=q
                for i in ids.cpu().tolist():
                    rng=np.random.default_rng([scenes[i]['seed'],1337])
                    self.p_gain[i]=torch.tensor(rng.uniform(self.randomize_p_gain_lower,self.randomize_p_gain_upper,16),dtype=torch.float32,device=self.device)
                    self.d_gain[i]=torch.tensor(rng.uniform(self.randomize_d_gain_lower,self.randomize_d_gain_upper,16),dtype=torch.float32,device=self.device)
                self.reset_actor_ids=torch.cat((self.hand_indices[ids],self.object_indices[ids])).to(torch.int32)
                actor_ids=self.hand_indices[ids].to(torch.int32) if free_body else self.reset_actor_ids
                if free_body:
                    assert float(setup['initial_yaw'])==0., 'Common-reset free-body yaw must be zero'
                    obj_ids=self.object_indices[ids]
                    offset=self.root_state_tensor[self.hand_indices[ids],:3]-torch.tensor(hand_base_position,device=self.device)
                    self.root_state_tensor[obj_ids]=self.object_init_state[ids]
                    self.root_state_tensor[obj_ids,:3]+=offset
                    object_actor_ids=obj_ids.to(torch.int32)
                    self.gym.set_actor_root_state_tensor_indexed(self.sim,gymtorch.unwrap_tensor(self.root_state_tensor),gymtorch.unwrap_tensor(object_actor_ids),len(object_actor_ids))
                self.gym.set_dof_state_tensor_indexed(self.sim,gymtorch.unwrap_tensor(self.dof_state),gymtorch.unwrap_tensor(actor_ids),len(actor_ids))
                self.progress_buf[ids]=0;self.obs_buf[ids]=0;self.rb_forces[ids]=0;self.proprio_hist_buf[ids]=0;self.at_reset_buf[ids]=1
                self.recording=True
            def update_low_level_control(self):
                previous=self.allegro_hand_dof_pos.clone();self._refresh_gym()
                vel=(self.allegro_hand_dof_pos-previous)/self.dt;self.dof_vel_finite_diff=vel.clone()
                self.torques=torch.clip(self.p_gain*(self.cur_targets-self.allegro_hand_dof_pos)-self.d_gain*vel,-.5,.5)
                self.full_effort.zero_();effort=self.full_effort;effort[:,:16]=self.torques
                if not free_body and not spherical:effort[:,yaw_dof]=self.operator_test_torque
                self.gym.set_dof_actuation_force_tensor(self.sim,gymtorch.unwrap_tensor(effort))
            def check_termination(self, position):
                return ((self.progress_buf>=self.max_episode_length) |
                        (position[:,2]<self.reset_z_threshold)) if slide_z else self.progress_buf>=self.max_episode_length
            def pre_physics_step(self, actions):
                if measure_tripod:
                    self.tripod_ticks=[];self.distal_ticks=[];self.other_contact_ticks=[]
                if measure_lateral_force:
                    self.lateral_force_ticks = []
                if measure_fingertip_gap:
                    self.fingertip_gap_ticks = []
                self.actions = actions.clone().to(self.device)
                self.cur_targets[:] = tensor_clamp(self.prev_targets + self.actions / 24,
                    self.allegro_hand_dof_lower_limits, self.allegro_hand_dof_upper_limits)
                self.prev_targets[:] = self.cur_targets.clone()
                self.object_rot_prev[:] = self.object_rot; self.object_pos_prev[:] = self.object_pos
                if self.force_scale > 0:
                    self.rb_forces *= torch.pow(self.force_decay, self.dt / self.force_decay_interval)
                    t = self.stream_step
                    force_ids = torch.nonzero(self.force_uniform[t] < self.random_force_prob_scalar).flatten()
                    self.rb_forces[force_ids, self.object_rb_handles[0], :] = (
                        self.force_normal[t, force_ids] * self.scene_masses[force_ids, None] * self.force_scale)
                    self.gym.apply_rigid_body_force_tensors(self.sim, gymtorch.unwrap_tensor(self.rb_forces), None, gymapi.ENV_SPACE)
            def compute_observations(self):
                # Source observation/history construction, with scene-keyed noise.
                self._refresh_gym()
                prev = self.obs_buf_lag_history[:, 1:].clone()
                noise = self.noise[self.stream_step] * self.joint_noise_scale
                q = unscale(noise + self.allegro_hand_dof_pos,
                    self.allegro_hand_dof_lower_limits, self.allegro_hand_dof_upper_limits).unsqueeze(1)
                self.obs_buf_lag_history[:] = torch.cat([prev, torch.cat([q, self.cur_targets[:,None]], -1)], 1)
                ids = self.at_reset_buf.nonzero(as_tuple=False).squeeze(-1)
                self.obs_buf_lag_history[ids,:,0:16] = unscale(self.allegro_hand_dof_pos[ids],
                    self.allegro_hand_dof_lower_limits, self.allegro_hand_dof_upper_limits).unsqueeze(1)
                self.obs_buf_lag_history[ids,:,16:32] = self.allegro_hand_dof_pos[ids].unsqueeze(1)
                self.obs_buf[:] = self.obs_buf_lag_history[:,-3:].reshape(n,-1)
                self.at_reset_buf[ids] = 0
                self.proprio_hist_buf[:] = self.obs_buf_lag_history[:,-self.prop_hist_len:].clone()
                self._update_priv_buf(range(n), 'obj_position', self.object_pos.clone())

        with initialize_config_dir(config_dir=str(repo/'configs'), version_base=None):
            cfg = compose(config_name='config', overrides=['task=AllegroHandHora','headless=True',
                f'num_envs={n}', 'test=True','seed=20261124',f'pipeline={tensor_pipeline}',
                'task.env.object.type=cylinder_default','task.env.forceScale=0','task.env.randomization.randomizeCOM=False',
                'task.env.randomForceProbScalar=0.25','task.env.randomization.jointNoiseScale=0.005',
                'task.env.reset_height_threshold=0.6','task.env.randomization.randomizeScaleList=[0.8]'])
        with open_dict(cfg): cfg.task.enableCameraSensors = camera_enabled
        if custom_hand:
            with open_dict(cfg): cfg.task.env.asset.handAsset = str(hand_asset_path)
        self.configuration = OmegaConf.to_container(cfg, resolve=True)
        if measure_lateral_force:
            assert self.configuration['task']['sim']['substeps'] == 1
            assert self.configuration['task']['sim']['physx']['contact_collection'] == 2
        self.measure_tripod = measure_tripod
        self.measure_lateral_force = measure_lateral_force
        self.measure_fingertip_gap = measure_fingertip_gap
        if measure_fingertip_gap:
            from .fingertip_gap import terminal_geometry
            terminal=terminal_geometry(repo/self.configuration['task']['env']['asset']['handAsset'])
            self.terminal_geometry=terminal
        self.env = e = FixedBatch(self.configuration['task'], sim_device='cuda:0', graphics_device_id=0, headless=True)
        self.torch = torch; self.dt = e.dt * e.control_freq_inv; self.n = n
        assert e.num_dofs==total_dofs
        for name in ('prev_targets','cur_targets','init_pose_buf','dof_vel_finite_diff'):
            setattr(e,name,getattr(e,name)[:,:16].clone())
        e.operator_test_torque=0.
        e.full_effort=torch.zeros((n,total_dofs),device=e.device)
        self.object_visual_body=rotor_local_body
        self.setup=setup
        noise=[]; uniforms=[]; normals=[]
        for scene in scenes:
            rng = np.random.default_rng([scene['seed'], 8441])
            noise.append(rng.uniform(-1,1,(400,16)))
            uniforms.append(rng.random(400)); normals.append(rng.standard_normal((400,3)))
        e.noise = torch.tensor(np.stack(noise,1),dtype=torch.float32,device=e.device)
        e.force_uniform = torch.tensor(np.stack(uniforms,1),dtype=torch.float32,device=e.device)
        e.force_normal = torch.tensor(np.stack(normals,1),dtype=torch.float32,device=e.device)
        e.scene_masses = torch.tensor([e.gym.get_actor_rigid_body_properties(env,
            e.gym.find_actor_handle(env,'object'))[rotor_local_body].mass for env in e.envs],device=e.device)
        e.stream_step = 0
        self.obs = e.reset(); e.recording = True
        self.last_action = np.zeros((n,16),dtype=np.float32)
        self.done = e.reset_buf.cpu().numpy().astype(bool).copy()
        self.names = e.gym.get_actor_dof_names(e.envs[0],e.gym.find_actor_handle(e.envs[0],'hand'))
        if custom_hand and self.names != setup['joint_order']:
            raise ValueError('LEAP joint order differs from the frozen policy geometry')
        from .rotation_math import torch_pose_angular_velocity_xyzw
        self.quat_speed = lambda: torch_pose_angular_velocity_xyzw(e.object_rot_prev, e.object_rot, self.dt)

    def snapshot(self):
        e = self.env
        def cpu(x): return x.detach().cpu().numpy().copy()
        result = dict(native_observation=cpu(self.obs['obs']),joint_positions=cpu(e.allegro_hand_dof_pos),
            joint_velocities=cpu(e.dof_vel_finite_diff),integrated_joint_targets=cpu(e.cur_targets),
            joint_lower_limits=cpu(e.allegro_hand_dof_lower_limits),joint_upper_limits=cpu(e.allegro_hand_dof_upper_limits),
            last_command=self.last_action.copy(),object_position=cpu(e.object_pos),
            object_quaternion_wxyz=cpu(e.object_rot)[:,[3,0,1,2]],
            target_axis_speed=(cpu(self.quat_speed()) @ self.target_axis if self.sphere_object else -cpu(self.quat_speed())[:,2]),
            raw_linear_velocity_squared=cpu((e.object_linvel**2).sum(-1)),
            raw_linear_velocity_norm=cpu(e.object_linvel.norm(dim=-1)),
            command_torque_l1=cpu(e.torques.abs().sum(-1)),terminal=self.done.copy(),
            native_step=cpu(e.progress_buf),force=cpu(e.rb_forces),p_gain=cpu(e.p_gain),d_gain=cpu(e.d_gain),
            noise=cpu(e.noise[e.stream_step]),mass=cpu(e.scene_masses),
            privileged_info=cpu(e.priv_info_buf),initial_pose=cpu(e.init_pose_buf),
            rotor_actuator_effort=np.full(self.n,e.operator_test_torque),passive_joint_effort=cpu(e.full_effort[:,16:]),
            object_raw_angular_velocity=cpu(e.object_angvel))
        if self.free_body:
            # Physical world-frame rigid-body twist, rather than the historical
            # pose-difference linear velocity used by the HORA reward metrics.
            result['object_linear_velocity_world']=cpu(e.root_state_tensor[e.object_indices,7:10])
            result['object_angular_velocity_world']=cpu(e.root_state_tensor[e.object_indices,10:13])
        if not self.free_body and not self.spherical:
            result['hinge_angle']=cpu(e.dof_state.view(self.n,self.total_dofs,2)[:,self.yaw_dof,0])
            result['hinge_velocity']=cpu(e.dof_state.view(self.n,self.total_dofs,2)[:,self.yaw_dof,1])
        if self.free_body and self.sphere_object:
            result['gravity_world'] = np.broadcast_to(np.asarray(self.configuration['task']['sim']['gravity'],dtype=float),(self.n,3)).copy()
        if self.measure_lateral_force:
            assert len(e.lateral_force_ticks) == e.control_freq_inv
            result['object_contact_force_ticks_world'] = cpu(self.torch.stack(e.lateral_force_ticks, dim=1))
            result['contact_force_tick_dt'] = np.full(self.n, e.dt)
        if self.measure_tripod:
            assert len(e.tripod_ticks) == e.control_freq_inv
            result['finger_sphere_normal_force_ticks'] = np.stack(e.tripod_ticks,axis=1)
            result['distal_sphere_normal_force_ticks'] = np.stack(e.distal_ticks,axis=1)
            result['other_sphere_normal_force_ticks'] = np.stack(e.other_contact_ticks,axis=1)
            result['tripod_contact_tick_dt'] = np.full(self.n,e.dt)
        if self.measure_fingertip_gap:
            assert len(e.fingertip_gap_ticks)==e.control_freq_inv
            result['fingertip_pair_gap_ticks']=cpu(self.torch.stack(e.fingertip_gap_ticks,dim=1))
            result['fingertip_gap_tick_dt']=np.full(self.n,e.dt)
        return result

    def step(self, actions):
        self.env.stream_step += 1
        if self.env.stream_step >= 400: raise RuntimeError('Native horizon exceeded')
        actions = np.array(actions,dtype=np.float32,copy=True)
        actions[self.done] = 0
        with self.torch.inference_mode():
            self.obs,_,done,_ = self.env.step(self.torch.tensor(actions,device=self.env.device))
        self.last_action = actions; self.done |= done.cpu().numpy().astype(bool)
        return self.snapshot()

    def close(self): self.env.gym.destroy_sim(self.env.sim)
