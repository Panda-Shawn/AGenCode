"""Native xArm7 + XHand vectorized evaluator."""
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation


def run(args):
    from services.tro_grasp.phase_gravity import gravity_enabled_after_action
    root=args.root;out=args.output;out.mkdir(parents=True,exist_ok=False)
    setup_started=time.perf_counter()
    def progress(phase, **fields):
        payload=dict(phase=phase,updated_at=time.time(),elapsed_seconds=time.perf_counter()-setup_started,**fields)
        temporary=out/'simulation_progress.json.tmp'
        temporary.write_text(json.dumps(payload))
        temporary.replace(out/'simulation_progress.json')
    progress('policy_initialization')
    asset_cache=json.loads(args.asset_cache.read_text())
    config=json.loads((root/'workspace/inputs/grasping.json').read_text())
    protocol=json.loads((root/'protocol.json').read_text())
    control_dt=.05;decimation=20
    mapping=json.loads((root/'operator_assets.json').read_text())
    indices=[int(x) for x in args.indices.split(',')];n=len(indices);dof=len(config['q_joint_order'])
    hand_cache=asset_cache['hands'][config['robot']]
    audit=dict(hand=hand_cache,joint_names=hand_cache['joint_names'],dof_properties=hand_cache['dof_properties'],
        asset_options={'hand':asset_cache['asset_options'],'target':asset_cache['asset_options']})
    context=mp.get_context('spawn')
    shared_state=context.RawArray('d',n*(2*dof+7));shared_action=context.RawArray('d',n*dof);shared_phase=context.RawArray('i',n)
    states=np.frombuffer(shared_state,dtype=np.float64).reshape(n,2*dof+7)
    actions=np.frombuffer(shared_action,dtype=np.float64).reshape(n,dof)
    phases=np.frombuffer(shared_phase,dtype=np.int32)
    connections=[];workers=[];app=None;runtimes=[];writers=[]
    policy_wait_context={}
    def receive(c,kind):
        waiting_since=time.perf_counter()
        while not c.poll(10):
            waited=time.perf_counter()-waiting_since
            progress('waiting_for_policy',operation=kind,waiting_seconds=waited,**policy_wait_context)
            if waited>=1200:raise TimeoutError(kind)
        k,v=c.recv()
        if k!=kind:raise RuntimeError(str(v))
        if kind=='acted':
            actions[v['slots']]=v['actions'];phases[v['slots']]=v['phases']
        return v
    try:
        initial=[]
        import subprocess
        import tempfile
        from multiprocessing.connection import Listener
        project=Path(__file__).resolve().parents[2]
        socket_dir=tempfile.TemporaryDirectory(prefix='tro-sim-policy-')
        for w in range(min(args.workers,n)):
            worker_count=min(args.workers,n)
            assignments=list(enumerate(indices))[n*w//worker_count:n*(w+1)//worker_count]
            address=str(Path(socket_dir.name)/str(w))
            listener=Listener(address,family='AF_UNIX')
            worker=subprocess.Popen([str(args.policy_python),str(project/'scripts/xarm_joint_policy_bridge.py'),'--socket',address],cwd=project)
            workers.append(worker)
            listener._listener._socket.settimeout(120)
            parent=listener.accept();listener.close();connections.append(parent)
            parent.send(dict(root=str(root),policy=str(args.policy),split=args.split,assignments=assignments,n=n,dof=dof))
            runtimes.append(receive(parent,'runtime'))
        for c in connections:initial.extend(receive(c,'ready'))
        initial.sort(key=lambda r:r['slot'])
        audit['targets']=[]
        for row in initial:
            audit['targets'].append(None)  # Filled from native USD before physics starts
        audit['target_roots']=[r['pose']+[0.]*6 for r in initial]
        from isaaclab.app import AppLauncher
        video_count=min(args.video_count,n)
        import os
        physical_gpu=int(os.environ.get('PHYSICAL_GPU','0'))
        app=AppLauncher(headless=True,device='cuda:0',enable_cameras=video_count>0,
            kit_args=f'--/renderer/activeGpu={physical_gpu} --/renderer/multiGpu/enabled=false',
            experience='isaaclab.python.rendering.kit' if video_count else '').app
        import omni.kit.app
        omni.kit.app.get_app().get_extension_manager().add_path(os.environ.get('ISAACSIM_EXTRA_EXTENSIONS','/runtime_extensions'))
        import torch
        import isaaclab.sim as sim_utils
        from isaaclab.assets import Articulation,ArticulationCfg,RigidObject,RigidObjectCfg
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.sim.converters import UrdfConverter,UrdfConverterCfg
        from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,Gf,Sdf
        sim=sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=.0025,render_interval=20,device='cuda:0',log_dir=str(out/'isaaclab_logs'),
            gravity=(0.,0.,-9.81),physx=sim_utils.PhysxCfg(solver_type=1,min_position_iteration_count=16,
                max_position_iteration_count=16,min_velocity_iteration_count=2,max_velocity_iteration_count=2,
                bounce_threshold_velocity=.2,friction_offset_threshold=.04,friction_correlation_distance=.025)))
        stage=sim.stage
        material='/World/ContactMaterial'
        sim_utils.RigidBodyMaterialCfg(static_friction=3.,dynamic_friction=3.,restitution=0.).func(material,sim_utils.RigidBodyMaterialCfg(static_friction=3.,dynamic_friction=3.,restitution=0.))
        def collision(prim):
            UsdPhysics.CollisionAPI.Apply(prim)
            api=PhysxSchema.PhysxCollisionAPI.Apply(prim)
            api.CreateContactOffsetAttr(.002);api.CreateRestOffsetAttr(0.)
            sim_utils.bind_physics_material(str(prim.GetPath()),material)
        def mass_properties(prim,b):
            api=UsdPhysics.MassAPI.Apply(prim);api.CreateMassAttr(b['mass']);api.CreateCenterOfMassAttr(Gf.Vec3f(*b['com']))
            inertia=np.array(b['inertia']);inertia=(inertia+inertia.T)/2
            values,vectors=np.linalg.eigh(inertia)
            if np.linalg.det(vectors)<0:vectors[:,0]*=-1
            quat=Rotation.from_matrix(vectors).as_quat()
            api.CreateDiagonalInertiaAttr(Gf.Vec3f(*values.tolist()))
            api.CreatePrincipalAxesAttr(Gf.Quatf(float(quat[3]),Gf.Vec3f(*quat[:3].tolist())))
        def rigid(prim):
            UsdPhysics.RigidBodyAPI.Apply(prim)
            api=PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            api.CreateDisableGravityAttr(True)
            options=audit['asset_options']['target']
            api.CreateLinearDampingAttr(options['linear_damping']);api.CreateAngularDampingAttr(options['angular_damping'])
            api.CreateMaxLinearVelocityAttr(options['max_linear_velocity']);api.CreateMaxAngularVelocityAttr(float(np.rad2deg(options['max_angular_velocity'])))
            api.CreateSolverPositionIterationCountAttr(16);api.CreateSolverVelocityIterationCountAttr(2)
            api.CreateMaxDepenetrationVelocityAttr(100.)
        # A batch contains many grasps of each object. Keep the exact transformed
        # collision pieces once, rather than reopening every OBJ for every grasp.
        mesh_parts_cache={};mesh_cache_hits=0;mesh_load_seconds=0.
        def mesh_asset(path,urdf,pose,offset,color,body=None):
            nonlocal mesh_cache_hits,mesh_load_seconds
            from services.tro_grasp.rigid_mesh_parts import load_parts
            key=str(urdf)
            if key not in mesh_parts_cache:
                load_started=time.perf_counter()
                mesh_parts_cache[key]=load_parts(urdf)[0]
                mesh_load_seconds+=time.perf_counter()-load_started
            else:
                mesh_cache_hits+=1
            parts=mesh_parts_cache[key]
            xf=UsdGeom.Xform.Define(stage,path)
            xf.AddTranslateOp().Set(Gf.Vec3d(*(np.array(pose[:3])+offset)))
            xf.AddOrientOp().Set(Gf.Quatf(float(pose[6]),Gf.Vec3f(*pose[3:6])))
            for i,part in enumerate(parts):
                geom=UsdGeom.Mesh.Define(stage,path+('/Mesh' if len(parts)==1 else '/Mesh_%04d'%i))
                geom.CreatePointsAttr(part['vertices'].tolist());geom.CreateFaceVertexCountsAttr([3]*len(part['faces']));geom.CreateFaceVertexIndicesAttr(part['faces'].ravel().tolist())
                geom.CreateSubdivisionSchemeAttr('none');geom.CreateDisplayColorAttr([color]);collision(geom.GetPrim())
                UsdPhysics.MeshCollisionAPI.Apply(geom.GetPrim()).CreateApproximationAttr('convexHull')
            audit.setdefault('collision_piece_counts',{})[path]=len(parts)
            if body is not None:
                rigid(xf.GetPrim());mass_properties(xf.GetPrim(),body)
                PhysxSchema.PhysxContactReportAPI.Apply(xf.GetPrim()).CreateThresholdAttr(0.)
            else:
                # GPU pair-force filters require rigid actors. Kinematic bodies
                # preserve the original immovable clutter while exposing contacts.
                api=UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim());api.CreateKinematicEnabledAttr(True)
                PhysxSchema.PhysxRigidBodyAPI.Apply(xf.GetPrim()).CreateDisableGravityAttr(True)
                UsdPhysics.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(1.)
                PhysxSchema.PhysxContactReportAPI.Apply(xf.GetPrim()).CreateThresholdAttr(0.)
            return xf
        cache=root/'operator_data/usd_cache';cache.mkdir(exist_ok=True)
        urdf=Path(protocol['dataset'])/config['evaluation_urdf']
        converter=UrdfConverter(UrdfConverterCfg(asset_path=str(urdf),usd_dir=str(cache/config['robot']),usd_file_name='hand.usd',
            fix_base=True,merge_fixed_joints=False,self_collision=True,make_instanceable=False,
            joint_drive=UrdfConverterCfg.JointDriveCfg(gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=2000.,damping=80.))))
        base_transform=np.asarray(config['base_transform']);base_pos=base_transform[:3,3];base_quat=Rotation.from_matrix(base_transform[:3,:3]).as_quat()[[3,0,1,2]]
        named=lambda field:dict(zip(audit['joint_names'],audit['dof_properties'][field]))
        hand_options=audit['asset_options']['hand']
        offsets=[];cameras=[]
        max_clutter=max(len(row['scene']['clutter']) for row in initial)
        body_audit={b['name']:b for b in audit['hand']['bodies']}
        hand_description=json.loads((root/'workspace/inputs/geometry.json').read_text())
        fixed={j['child']:j['parent'] for j in hand_description['joints'] if j['type']=='fixed'}
        progress('scene_population',scene_population=0,total=n)
        population_started=time.perf_counter()
        for slot,row in enumerate(initial):
            width=max(1,int(np.ceil(np.sqrt(n))))
            offset=np.array([3.*(slot%width),3.*(slot//width),0.]);offsets.append(offset);base=f'/World/env_{slot:05d}'
            UsdGeom.Xform.Define(stage,base)
            table=sim_utils.CuboidCfg(size=tuple(row['scene']['table_size']),rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True,disable_gravity=True),mass_props=sim_utils.MassPropertiesCfg(mass=1.),collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=.002,rest_offset=0.),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=3.,dynamic_friction=3.),visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.5,.5,.5)))
            table.func(base+'/Table',table,translation=tuple(offset+np.array([0,0,-.02])))
            for j,c in enumerate(row['scene']['clutter']):
                mesh_asset(base+f'/Clutter_{j}',root/'operator_data/assets'/mapping[c['object_id']]/'asset.urdf',c['pose'],offset,(.55,.65,.75))
            # Each filter pattern must resolve once per environment. Missing
            # clutter slots are noncolliding kinematic actors outside the scene.
            for j in range(len(row['scene']['clutter']),max_clutter):
                dummy=sim_utils.CuboidCfg(size=(.001,.001,.001),rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True,disable_gravity=True),mass_props=sim_utils.MassPropertiesCfg(mass=1.),collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False))
                dummy.func(base+f'/Clutter_{j}',dummy,translation=tuple(offset+np.array([0.,0.,-100.])))
            from services.tro_grasp.native_scaling import native_asset,spawn_native_target
            original=spawn_native_target(stage,base+'/Target',native_asset(str(root),row['record']['object_id']),row['pose'],offset,collision,rigid)
            body=dict(original['bodies'][0]);factor=float(row['randomization']['mass_scale'])
            body['mass']*=factor;body['inertia']=(np.asarray(body['inertia'])*factor).tolist()
            prim=stage.GetPrimAtPath(base+'/Target');mass_properties(prim,body)
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
            audit['targets'][slot]=dict(original,bodies=[body])
            audit.setdefault('collision_piece_counts',{})[base+'/Target']=original['collision_pieces']
            row['scene']['physical']=body;row['randomization']['mass_kg']=body['mass']
            if slot==0:
                hand_spawn=sim_utils.UsdFileCfg(usd_path=converter.usd_path,
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False,linear_damping=hand_options['linear_damping'],angular_damping=hand_options['angular_damping'],
                        max_linear_velocity=hand_options['max_linear_velocity'],max_angular_velocity=float(np.rad2deg(hand_options['max_angular_velocity'])),max_depenetration_velocity=100.),
                    articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=True,solver_position_iteration_count=16,solver_velocity_iteration_count=2))
                hand_spawn.func(base+'/Hand',hand_spawn,translation=tuple(offset+base_pos),orientation=tuple(base_quat))
                matched=[]
                for prim in Usd.PrimRange(stage.GetPrimAtPath(base+'/Hand')):
                    if prim.HasAPI(UsdPhysics.CollisionAPI):collision(prim)
                    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
                        name=prim.GetName()
                        if name not in body_audit:raise ValueError('Unmatched imported body: '+name)
                        mass_properties(prim,body_audit[name]);matched.append(name)
                        if name.startswith('right_hand_'):PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)
                if set(matched)!=set(body_audit):raise ValueError(f'Hand body mismatch: {matched}')
            else:
                # Copy the fully configured independent hand, including masses,
                # contact APIs and collision filters. CopySpec remaps internal
                # relationship targets into the destination hand namespace.
                layer=stage.GetEditTarget().GetLayer()
                if not Sdf.CopySpec(layer,'/World/env_00000/Hand',layer,base+'/Hand'):
                    raise RuntimeError('Could not clone configured hand')
                translation=stage.GetPrimAtPath(base+'/Hand').GetAttribute('xformOp:translate')
                if not translation or not translation.Set(Gf.Vec3d(*(offset+base_pos))):
                    raise RuntimeError('Could not position cloned hand')
            if config.get('hand_self_collision_exclusions'):
                paths={p.GetName():p for p in Usd.PrimRange(stage.GetPrimAtPath(base+'/Hand')) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
                def resolve(name):
                    while name not in paths and name in fixed:name=fixed[name]
                    return paths[name]
                def filter_snapshot():
                    pairs=set()
                    for prim in Usd.PrimRange(stage.GetPrimAtPath(base+'/Hand')):
                        if prim.HasAPI(UsdPhysics.FilteredPairsAPI):
                            for target in UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets():
                                if not str(target).startswith(base+'/Hand/'):
                                    raise ValueError('Hand collision filter points outside its own environment')
                                pairs.add((str(prim.GetPath()).removeprefix(base),str(target).removeprefix(base)))
                    return pairs
                if slot==0:
                    original_hand_filters=filter_snapshot()
                    for a,b in config['hand_self_collision_exclusions']:
                        UsdPhysics.FilteredPairsAPI.Apply(resolve(a)).CreateFilteredPairsRel().AddTarget(resolve(b).GetPath())
                    expected_hand_filters=original_hand_filters|{
                        (str(resolve(a).GetPath()).removeprefix(base),str(resolve(b).GetPath()).removeprefix(base))
                        for a,b in config['hand_self_collision_exclusions']}
                if filter_snapshot()!=expected_hand_filters:
                    raise ValueError('Unexpected change to unrelated hand collision filters')
                actual={(a,b) for a,b in config['hand_self_collision_exclusions'] if resolve(b).GetPath() in UsdPhysics.FilteredPairsAPI(resolve(a)).GetFilteredPairsRel().GetTargets()}
                if len(actual)!=len(config['hand_self_collision_exclusions']):raise ValueError('Missing palm/finger filter pair')
            if (slot+1)%16==0 or slot==n-1:
                print(json.dumps(dict(scene_population=slot+1,total=n)),flush=True)
                progress('scene_population',scene_population=slot+1,total=n)
            if slot<video_count:
                from isaaclab.sensors import Camera,CameraCfg
                camera=Camera(CameraCfg(prim_path=base+'/Camera',height=480,width=640,data_types=['rgb'],
                    spawn=sim_utils.PinholeCameraCfg(focal_length=24.,horizontal_aperture=36.831624,clipping_range=(.01,100.))))
                cameras.append(camera)
        for slot,row in enumerate(initial):
            base=f'/World/env_{slot:05d}';friction=3.*row['randomization']['friction_scale']
            mat=f'/World/RandomMaterial_{slot:05d}'
            cfg=sim_utils.RigidBodyMaterialCfg(static_friction=friction,dynamic_friction=friction,restitution=0.)
            cfg.func(mat,cfg)
            for prim in Usd.PrimRange(stage.GetPrimAtPath(base)):
                if prim.HasAPI(UsdPhysics.CollisionAPI):sim_utils.bind_physics_material(str(prim.GetPath()),mat)
        population_seconds=time.perf_counter()-population_started
        sim_utils.DomeLightCfg(intensity=500.).func('/World/Light',sim_utils.DomeLightCfg(intensity=500.))
        from isaacsim.core.cloner import Cloner
        Cloner(stage).filter_collisions(sim.cfg.physics_prim_path,'/World/CollisionGroups',[f'/World/env_{i:05d}' for i in range(n)])
        hand=Articulation(ArticulationCfg(prim_path='/World/env_.*/Hand',spawn=None,
            actuators={'all':ImplicitActuatorCfg(joint_names_expr=['.*'],stiffness=named('stiffness'),damping=named('damping'),
                effort_limit_sim=named('effort'),velocity_limit_sim=named('velocity'),friction=0.,dynamic_friction=0.,viscous_friction=0.,armature=0.)}))
        obj=RigidObject(RigidObjectCfg(prim_path='/World/env_.*/Target',spawn=None))
        # A raw tensor view does not instantiate IsaacLab's ContactSensor,
        # which normally enables this setting in its constructor.
        sim.carb_settings.set_bool('/physics/disableContactProcessing',False)
        progress('physics_initialization',scene_population=n,total=n)
        sim.reset()
        assert hand.num_instances==n and obj.num_instances==n
        expected_piece_counts=[audit['collision_piece_counts'][f'/World/env_{i:05d}/Target'] for i in range(n)]
        native_max_shapes=int(obj.root_physx_view.max_shapes)
        if native_max_shapes<max(expected_piece_counts):raise ValueError('PhysX omitted one or more convex collision pieces')
        expected_roots=[f'/World/env_{i:05d}/Target' for i in range(n)]
        assert list(obj.root_physx_view.prim_paths)==expected_roots, 'Physics tensor environment order differs'
        if set(hand.joint_names)!=set(config['q_joint_order']):raise ValueError('Joint names changed')
        perm=[hand.joint_names.index(name) for name in config['q_joint_order']]
        env_ids_cpu=torch.arange(n,dtype=torch.int32)
        legacy_friction=torch.tensor([[named('friction')[name] for name in hand.joint_names]]*n,dtype=torch.float32)
        hand.root_physx_view.set_dof_friction_coefficients(legacy_friction,env_ids_cpu)
        assert torch.allclose(hand.root_physx_view.get_dof_friction_coefficients().cpu(),legacy_friction)
        assert not torch.any(hand.root_physx_view.get_dof_friction_properties()!=0)
        q=np.array([row['q'] for row in initial])
        native=hand.data.default_joint_pos.clone();native[:,perm]=torch.tensor(q,dtype=torch.float32,device='cuda:0')
        hand.write_joint_state_to_sim(native,torch.zeros_like(native));hand.set_joint_position_target(native);hand.write_data_to_sim()
        offsets_tensor=torch.tensor(np.array(offsets),dtype=torch.float32,device='cuda:0')
        pose=torch.tensor(audit['target_roots'],dtype=torch.float32,device='cuda:0')
        pose[:,:3]+=offsets_tensor;pose[:,3:7]=pose[:,[6,3,4,5]].clone()
        obj.write_root_state_to_sim(pose);obj.reset();hand.update(.0025);obj.update(.0025)
        initial_errors=torch.amax(torch.abs(hand.data.joint_pos-native),dim=1).cpu().tolist()
        masses=torch.tensor([x['bodies'][0]['mass'] for x in audit['targets']],dtype=torch.float32,device='cuda:0')
        mass_errors=torch.abs(obj.root_physx_view.get_masses().flatten().cpu()-masses.cpu()).tolist()
        for slot,camera in enumerate(cameras):
            row=initial[slot];c=np.array(row['pose'][:3])+offsets[slot]
            camera.set_world_poses_from_view(torch.tensor(np.array([c+np.array([.85,-.95,.9-c[2]])]),dtype=torch.float32,device='cuda:0'),
                torch.tensor(np.array([offsets[slot]+np.array([c[0]-offsets[slot][0],c[1]-offsets[slot][1],.16])]),dtype=torch.float32,device='cuda:0'))
        def read_states():
            poses=obj.data.root_link_state_w[:,:7].clone();poses[:,:3]-=offsets_tensor
            packed=torch.cat((hand.data.joint_pos[:,perm],hand.data.joint_vel[:,perm],poses[:,[0,1,2,4,5,6,3]]),dim=1)
            states[:]=packed.cpu().numpy()
            if not np.isfinite(states).all():raise ValueError('Nonfinite simulator state')
        read_states()
        from services.tro_grasp.kinematics import Geometry
        geometry=Geometry(hand_description)
        def body_frame_errors():
            actual=hand.data.body_link_pos_w.cpu().numpy();errors=[]
            for i in range(n):
                q=states[i,:dof].copy();transforms=geometry.transforms(q)
                expected=np.array([transforms[name][:3,3]+offsets[i] for name in hand.body_names])
                errors.append(float(np.max(np.linalg.norm(actual[i]-expected,axis=1))))
            return errors
        native_audit=dict(backend='isaacsim5.1',joint_names=hand.joint_names,evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),urdf_sha256=hashlib.sha256(urdf.read_bytes()).hexdigest(),geometry_sha256=hashlib.sha256((root/'workspace/inputs/geometry.json').read_bytes()).hexdigest(),
            reset_audits=[r['reset_audit'] for r in initial],initial_states=states.tolist(),initial_joint_error=initial_errors,target_mass_error=mass_errors,asset_options=audit['asset_options'],policy_runtimes=runtimes,
            physics_dt=.0025,decimation=decimation,control_dt=control_dt,solver='TGS16/2',joint_friction='legacy dimensionless',policy_sha256=hashlib.sha256(args.policy.read_bytes()).hexdigest(),
            isolated_environment_collision_groups=True,hand_self_collision_exclusions=config.get('hand_self_collision_exclusions',[]),
            target_collision_piece_counts=expected_piece_counts,native_target_max_shapes=native_max_shapes)
        if config.get('hand_self_collision_exclusions'):
            native_audit['hand_collision_filter_audit']=dict(passed=True,checked_environments=n,
                requested_pairs_per_hand=len(config['hand_self_collision_exclusions']),
                unrelated_filtered_pairs_unchanged=True,external_pairs_excluded=False,
                original_pairs=sorted(original_hand_filters),configured_pairs=sorted(expected_hand_filters))
        (out/'native_audit.json').write_text(json.dumps(native_audit,indent=2))
        if max(initial_errors)>1e-5 or max(mass_errors)>1e-6:raise ValueError('Initial state/property audit failed')
        if video_count:
            # RTX render targets can be empty on their first update. Warm only
            # rendering, so recording does not advance the physics trajectory.
            before_render=states.copy()
            for _ in range(12):sim.render()
            shapes=[]
            for camera in cameras:
                camera.update(0.,force_recompute=True)
                rgb=camera.data.output['rgb']
                shapes.append(list(rgb.shape))
                if rgb.ndim!=4 or tuple(rgb.shape[:3])!=(1,480,640) or rgb.shape[3]<3 or rgb.dtype!=torch.uint8:
                    raise RuntimeError(f'Camera not ready after render warmup: shape={tuple(rgb.shape)}, dtype={rgb.dtype}')
            read_states()
            render_state_error=float(np.max(np.abs(states-before_render)))
            if render_state_error!=0:raise RuntimeError(f'Render warmup advanced physics state: {render_state_error}')
            (out/'camera_audit.json').write_text(json.dumps(dict(warmup_render_calls=12,
                initial_rgb_shapes=shapes,physics_state_max_error=render_state_error),indent=2))
            import imageio_ffmpeg
            for row in initial[:video_count]:
                writers.append(subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x480','-r',str(round(1/control_dt)),'-i','pipe:0','-an','-c:v','libx264','-threads','1','-pix_fmt','yuv420p',str(out/f"scene_{row['index']:05d}.mp4")],stdin=subprocess.PIPE))
        from services.tro_grasp.xarm_original_contacts import XArmContacts
        from services.tro_grasp.official_randomization import acceleration_schedule,parameter_bank_digest
        native_contacts=XArmContacts(sim,stage,n,max_clutter)
        (out/'xarm_contact_audit.json').write_text(json.dumps(native_contacts.audit,indent=2))
        acceleration=torch.tensor(np.stack([acceleration_schedule(r['randomization'],args.steps) for r in initial]),dtype=torch.float32,device='cuda:0')
        samples=[r['randomization'] for r in initial]
        random_audit=dict(version='xarm_joint_drfd_v1',samples=samples,parameter_bank_sha256=parameter_bank_digest(samples),mass_errors=mass_errors,environment_cloud='2048 cleaned original table and clutter points',external_force_composition='m*(a_fd+[0,0,-9.81*gravity_enabled]) every physics step')
        (out/'randomization_audit.json').write_text(json.dumps(random_audit,indent=2))
        force=torch.zeros((n,3),device='cuda:0')
        target=hand.data.joint_pos.clone()
        setup_seconds=time.perf_counter()-setup_started
        progress('rollout',step=0,total_steps=args.steps,setup_seconds=setup_seconds)
        gravity=np.zeros(n,dtype=bool);enable_steps=np.full(n,-1,dtype=int);events=[];started=time.perf_counter()
        act_wait_seconds=0.;post_wait_seconds=0.
        for step in range(args.steps):
            policy_wait_context.update(step=step,total_steps=args.steps,total_workers=len(connections),completed_workers=0)
            progress('policy_actions',**policy_wait_context)
            action_started=time.perf_counter()
            for c in connections:c.send(('act',step,states.tolist()))
            for worker_index,c in enumerate(connections):
                receive(c,'acted');policy_wait_context['completed_workers']=worker_index+1
            act_wait_seconds+=time.perf_counter()-action_started
            new=gravity_enabled_after_action(gravity,phases,step);enabled=np.flatnonzero(new&~gravity)
            enable_steps[enabled]=step;gravity[:]=new
            for i in enabled:events.append(dict(index=indices[i],step=step,before=states[i,2*dof:].tolist()))
            q=actions.copy()
            target[:,perm]=torch.as_tensor(q,dtype=torch.float32,device='cuda:0');hand.set_joint_position_target(target)
            force[:]=masses[:,None]*acceleration[:,step,:]
            force[:,2]-=9.81*masses*torch.as_tensor(gravity,dtype=torch.float32,device='cuda:0')
            native_contacts.begin()
            for substep in range(decimation):
                hand.write_data_to_sim()
                obj.root_physx_view.apply_forces_and_torques_at_position(force_data=force,
                    torque_data=None,position_data=obj.data.root_com_pos_w.contiguous(),indices=obj._ALL_INDICES,is_global=True)
                sim.step(render=False);hand.update(.0025);obj.update(.0025)
                # Read on every physics step, including separation steps, so a
                # later sample cannot retain a stale contact from an earlier step.
                native_contacts.update()
                if substep==0 and len(enabled):
                    read_states()
                    for event,i in zip(events[-len(enabled):],enabled):event['after_first_physics_step']=states[i,2*dof:].tolist()
            native_contacts.end()
            read_states()
            if step==0:
                frame_errors=body_frame_errors()
                (out/'body_frame_audit.json').write_text(json.dumps(dict(after_control_step=step,maximum_body_position_errors_m=frame_errors),indent=2))
                if max(frame_errors)>.0001:raise ValueError('Hand physical frames differ from policy geometry: '+str(frame_errors))
            if video_count:
                sim.render()
                for camera,writer in zip(cameras,writers):
                    camera.update(control_dt,force_recompute=True)
                    rgb=camera.data.output['rgb']
                    if rgb.ndim!=4 or tuple(rgb.shape[:3])!=(1,480,640) or rgb.shape[3]<3 or rgb.dtype!=torch.uint8:
                        raise RuntimeError(f'Invalid camera frame at control step {step}: shape={tuple(rgb.shape)}, dtype={rgb.dtype}')
                    frame=rgb[0,:,:,:3].contiguous().cpu().numpy()
                    writer.stdin.write(frame.tobytes())
            post_started=time.perf_counter()
            policy_wait_context['completed_workers']=0
            for c in connections:c.send(('post',step,states.tolist()))
            for c in connections:receive(c,'posted')
            post_wait_seconds+=time.perf_counter()-post_started
            if step%20==0:
                print(json.dumps(dict(step=step,seconds=time.perf_counter()-started)),flush=True)
                progress('rollout',step=step,total_steps=args.steps,seconds=time.perf_counter()-started)
        elapsed=time.perf_counter()-started
        progress('collecting_results',step=args.steps,total_steps=args.steps)
        for c in connections:c.send(('finish',str(out),elapsed))
        rows=[row for c in connections for row in receive(c,'finished')]
        by_index={row['operator_sample_id']:row for row in rows}
        for row in initial:
            path=out/f"episode_{row['index']:05d}"/'result.json';result=json.loads(path.read_text());result['backend']='isaacsim5.1'
            contact=native_contacts.result(row['slot']);contact['native_path_contact']=contact.pop('path_collision');result.update(contact)
            result['success']=bool(result['held_lift'] and not result['error'] and not result['path_collision'])
            by_index[row['record']['sample_id']].update(result)
            trace_path=path.parent/'trajectory.json';trace=json.loads(trace_path.read_text())
            for k,t in enumerate(trace):
                t['opposition_contact']=bool(native_contacts.hold[t['step']][row['slot']]);t['native_path_contact']=bool(native_contacts.collisions[t['step']][row['slot']])
            trace_path.write_text(json.dumps(trace))
            path.write_text(json.dumps(result,indent=2))
        for writer in writers:
            writer.stdin.close()
            if writer.wait()!=0:raise RuntimeError('Video encoder failed')
        summary=dict(physics_protocol=protocol['physics_protocol'],setup_seconds=setup_seconds,
            mesh_cache_unique_assets=len(mesh_parts_cache),mesh_cache_hits=mesh_cache_hits,
            mesh_load_seconds=mesh_load_seconds,scene_population_seconds=population_seconds,
            startup_seconds=population_started-setup_started,
            physics_initialization_seconds=setup_seconds-(population_started-setup_started)-population_seconds,
            backend='isaacsim5.1',indices=indices,split=args.split,environments=n,steps=args.steps,
            successes=sum(r['success'] for r in rows),errors=sum(bool(r['error']) for r in rows),
            gravity_enable_steps=enable_steps.tolist(),loop_seconds=elapsed,agent_feedback=args.split=='train',
            policy_workers=len(connections),act_wait_seconds=act_wait_seconds,post_wait_seconds=post_wait_seconds,
            policy_sha256=native_audit['policy_sha256'],physics_dt=.0025,control_dt=control_dt,
            randomization_bank_sha256=random_audit['parameter_bank_sha256'],opposition_contact_required=False,note='Native xArm7 plus XHand; official table/clutter; paired DR/FD; native thumb-finger and forbidden contact scoring')
        (out/'summary.json').write_text(json.dumps(summary,indent=2));(out/'gravity_audit.json').write_text(json.dumps(events,indent=2))
        print(json.dumps(summary),flush=True)
        progress('complete',step=args.steps,total_steps=args.steps)
    except BaseException:
        import traceback
        error=traceback.format_exc()
        (out/'error.txt').write_text(error)
        print(error,flush=True)
        raise
    finally:
        for writer in writers:
            if writer.poll() is None:
                try:
                    if writer.stdin is not None and not writer.stdin.closed:writer.stdin.close()
                except BrokenPipeError:pass
                try:writer.wait(timeout=5)
                except subprocess.TimeoutExpired:writer.terminate();writer.wait(timeout=5)
        for c in connections:c.close()
        for worker in workers:
            try:worker.wait(timeout=2)
            except subprocess.TimeoutExpired:worker.terminate();worker.wait(timeout=3)
        if 'socket_dir' in locals():socket_dir.cleanup()
        if app is not None:
            # Kit may block during framework shutdown while Python still holds
            # sensor/physics views. Bound only shutdown, after results/encoders
            # and policy workers have been finalized; never time out a rollout.
            import os
            import threading
            def shutdown_guard():
                complete=(out/'summary.json').exists() and not (out/'error.txt').exists()
                (out/'shutdown.json').write_text(json.dumps(dict(bounded_shutdown=True,completed=complete)))
                os._exit(0 if complete else 1)
            guard=threading.Timer(20,shutdown_guard);guard.daemon=True;guard.start()
            print(json.dumps(dict(closing_simulator=True)),flush=True)
            app.close(wait_for_replicator=False)
            guard.cancel()
