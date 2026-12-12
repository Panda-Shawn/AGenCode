"""Policy process of the evaluator: loads the frozen policy, builds observations and returns joint targets.

Runs in the policy Python (NumPy/SciPy only). The simulator process sends barriers over the connection; states and
actions are exchanged through shared memory. Path collisions are scored here from the hand surface geometry.
"""
import ast
import builtins
import json
from functools import lru_cache
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from services.tro_grasp.kinematics import Geometry
from services.tro_grasp.phase_gravity import gravity_enabled_after_action

PHASES = ['approach', 'close', 'lift', 'hold']
PHYSICS_PROTOCOL = 'target_gravity_phase_tensor_v1'


def load_policy(path):
    """Load the Policy class with a restricted import list and builtins."""
    text=path.read_text(encoding='utf-8');tree=ast.parse(text)
    allowed={'numpy','numpy.linalg','math','scipy.spatial','scipy.spatial.transform','scipy.spatial.distance','scipy.optimize','scipy.linalg','copy','collections'}
    blocked={'open','exec','eval','compile','__import__','getattr','setattr','globals','locals','vars','input',
             'load','save','savez','savez_compressed','loadtxt','savetxt','fromfile','tofile','memmap','ctypeslib'}
    for node in ast.walk(tree):
        if isinstance(node,ast.Import):
            if any(x.name not in allowed for x in node.names):raise ValueError('Disallowed import')
        if isinstance(node,ast.ImportFrom) and (node.module not in allowed or node.level):raise ValueError('Disallowed import')
        if isinstance(node,ast.Name) and node.id in blocked:raise ValueError('Disallowed name '+node.id)
        if isinstance(node,ast.Attribute) and (node.attr.startswith('_') or node.attr in blocked):raise ValueError('Disallowed attribute '+node.attr)
    safe={k:v for k,v in vars(builtins).items() if k not in blocked}
    def importer(name,*args,**kwargs):
        # ndarray reductions can lazily request NumPy's own implementation
        # through the caller's importer. Direct policy imports remain AST checked.
        if name not in allowed and not name.startswith(('numpy.core.','numpy._core.')):raise ImportError(name)
        return builtins.__import__(name,*args,**kwargs)
    safe['__import__']=importer;namespace={'__builtins__':safe,'__name__':'frozen_grasp_policy'}
    exec(compile(tree,str(path),'exec'),namespace)
    return namespace['Policy']


def initial_configuration(points,environment,config):
    """Palm-down hand 25 cm above the highest object/environment point; configured initial finger angles."""
    lower=np.asarray(config['joint_lower_limits'])
    upper=np.asarray(config['joint_upper_limits'])
    q=np.zeros(18);q[:3]=np.median(points,axis=0)
    q[2]=max(np.max(points[:,2]),np.max(environment[:,2]))+.25
    # At zero, right_hand_link includes fixed Rz(pi). Its palmar +Y
    # (the four fingers' flexion side) is therefore virtual-base -Y.
    # Rx(+pi/2) maps that direction to world -Z; the palm XZ plane is horizontal.
    q[3]=np.pi/2
    q=np.clip(q,lower,upper)
    order=config['q_joint_order']
    for name,value in config.get('initial_finger_joint_positions',{}).items():
        if name not in order or order.index(name)<6:
            raise ValueError('Initial override must name a finger joint: '+name)
        index=order.index(name)
        if not np.isfinite(value) or not lower[index]<=value<=upper[index]:
            raise ValueError('Initial finger position outside joint limits: '+name)
        q[index]=value
    return q


@lru_cache(maxsize=8)
def scene_records(root_string):
    protocol=json.loads((Path(root_string)/'protocol.json').read_text())
    if protocol.get('official_scene_index'):
        from services.tro_grasp.official_scene_index import records
        return records(root_string)
    return json.loads((Path(root_string)/'operator_splits.json').read_text())


def load_scene(root,split,index):
    record=scene_records(str(root))[split][index]
    with np.load(root/record['data_path'],allow_pickle=False) as data:
        scene={k:data[k].copy() for k in data.files}
    return record,scene


def policy_worker(connection,root_string,policy_string,split,assignments,n,shared_state,shared_action,shared_phase):
    """Own persistent controllers and geometry; receive only barriers over the pipe."""
    try:
        root=Path(root_string);config=json.loads((root/'workspace/inputs/grasping.json').read_text());dof=len(config['q_joint_order'])
        geometry=Geometry(json.loads((root/'workspace/inputs/geometry.json').read_text()))
        lower=np.asarray(config['joint_lower_limits']);upper=np.asarray(config['joint_upper_limits'])
        cls=load_policy(Path(policy_string));library=dict(np.load(root/'workspace/inputs/library.npz',allow_pickle=False))
        states=np.frombuffer(shared_state,dtype=np.float64).reshape(n,2*dof+7)
        actions=np.frombuffer(shared_action,dtype=np.float64).reshape(n,dof)
        phases=np.frombuffer(shared_phase,dtype=np.int32)
        entries=[];initial=[]
        for slot,index in assignments:
            record,scene=load_scene(root,split,index);pose=scene['pose']
            q=initial_configuration(scene['points'],scene['full_env'],config)
            refs={k:v.copy() for k,v in library.items()}
            for array in refs.values():array.setflags(write=False)
            entries.append(dict(slot=slot,index=index,record=record,scene=scene,controller=cls(refs,geometry,config),
                local=(scene['points']-pose[:3])@Rotation.from_quat(pose[3:]).as_matrix(),
                tree=cKDTree(scene['full_env']) if len(scene['full_env']) else None,target=q.copy(),gravity=False,
                history=[],latencies=[],collision=False,policy_error=None))
            initial.append(dict(slot=slot,index=index,q=q.tolist(),pose=pose.tolist(),record=record))
        connection.send(('ready',initial))
        while True:
            command=connection.recv();kind=command[0]
            if kind=='act':
                step=command[1];started=time.perf_counter()
                for item in entries:
                    slot=item['slot'];state=states[slot];q=state[:dof].copy();velocity=state[dof:2*dof].copy();pose=state[2*dof:2*dof+7]
                    current=item['local']@Rotation.from_quat(pose[3:]).as_matrix().T+pose[:3]
                    obs=dict(step=step,dt=.05,object_points=current.copy(),environment_points=item['scene']['environment'].copy(),
                        q=q,qdot=velocity,previous_target=item['target'].copy(),gravity_enabled=item['gravity'])
                    stamp=time.perf_counter()
                    try:
                        response=item['controller'].act(obs) if item['policy_error'] is None else dict(target=item['target'],phase='approach')
                        requested=np.asarray(response['target'],float);phase=response.get('phase','approach')
                        if requested.shape!=(dof,) or not np.isfinite(requested).all() or phase not in PHASES:raise ValueError('Invalid policy action')
                    except Exception:
                        item['policy_error']=traceback.format_exc()
                        response=dict(target=item['target'],phase='approach')
                    item['latencies'].append(time.perf_counter()-stamp)
                    requested=np.asarray(response['target'],float);phase=response.get('phase','approach')
                    # Per-step target change limits: wrist position, wrist rotation, fingers.
                    delta=np.r_[np.full(3,.015),np.full(3,.12),np.full(dof-6,.15)]
                    item['target']=np.clip(item['target']+np.clip(requested-item['target'],-delta,delta),lower,upper)
                    item['gravity']=bool(gravity_enabled_after_action(item['gravity'],PHASES.index(phase),step))
                    actions[slot]=item['target'];phases[slot]=PHASES.index(phase)
                    item['pre_q']=q.copy();item['phase']=phase
                connection.send(('acted',time.perf_counter()-started))
            elif kind=='post':
                step=command[1];started=time.perf_counter()
                for item in entries:
                    state=states[item['slot']];q=state[:dof];pose=state[2*dof:2*dof+7];surface=geometry.surface(q)
                    # Path collision proxy: hand surface samples within 3 mm of the environment cloud, or below the table.
                    distances=item['tree'].query(surface)[0] if item['tree'] is not None else np.full(len(surface),np.inf)
                    close=int(np.count_nonzero(distances<=.003));ground=int(np.count_nonzero(surface[:,2]<-.03))
                    hit=(close>=48 and close/len(surface)>=.006) or (ground>=8 and ground/len(surface)>=.001)
                    item['collision']|=hit;initial_pose=item['scene']['pose']
                    item['history'].append(dict(step=step,phase=item['phase'],q=item['pre_q'].tolist(),target=item['target'].tolist(),
                        object_position=pose[:3].tolist(),lift_m=float(pose[2]-initial_pose[2]),
                        xy_shift_m=float(np.linalg.norm(pose[:2]-initial_pose[:2])),collision=bool(hit),gravity_enabled=item['gravity']))
                connection.send(('posted',time.perf_counter()-started))
            elif kind=='finish':
                output=Path(command[1]);elapsed=command[2];result=[]
                for item in entries:
                    folder=output/f"episode_{item['index']:05d}";folder.mkdir()
                    history=item['history'];held=len(history)>=20 and all(h['gravity_enabled'] and h['lift_m']>=.03 and h['xy_shift_m']<=.05 for h in history[-20:])
                    row=dict(physics_protocol=PHYSICS_PROTOCOL,success=bool(held and not item['collision'] and not item['policy_error']),held_lift=bool(held),path_collision=bool(item['collision']),error=item['policy_error'],
                        steps=len(history),max_lift_m=max(h['lift_m'] for h in history),final_lift_m=history[-1]['lift_m'],
                        mean_policy_ms=float(np.mean(item['latencies'])*1000),batch_loop_seconds=elapsed,
                        operator_sample_id=item['record']['sample_id'])
                    displacement=np.max(np.abs(np.asarray(history[0]['object_position'])-item['scene']['pose'][:3]))
                    if displacement>.1:
                        row['environment_warnings']=[dict(category='initial_object_motion',
                            max_axis_displacement_m=float(displacement),
                            note='Target moved over10cm by first step; physical rollout completed, success criterion unchanged.')]
                    (folder/'result.json').write_text(json.dumps(row,indent=2));(folder/'trajectory.json').write_text(json.dumps(history if item['slot']<2 else history[::10]+history[-1:]))
                    result.append(row)
                connection.send(('finished',result));break
            else:raise ValueError(kind)
    except BaseException:
        try:connection.send(('error',traceback.format_exc()))
        except (BrokenPipeError,EOFError):pass
        raise
    finally:connection.close()
