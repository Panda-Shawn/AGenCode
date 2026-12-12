"""Persistent isolated policy instances. Receives only state and task observations."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse,json,sys,time,traceback,importlib.util
from pathlib import Path
from multiprocessing.connection import Client
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P))
from services.tro_grasp.kinematics import Geometry
from services.tro_grasp.scaling_xarm_reset import Initializer
from services.tro_grasp.xarm_joint_initialization import parameters


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--socket',required=True);a=ap.parse_args();c=Client(a.socket,family='AF_UNIX');spec=c.recv()
    root=Path(spec['root']);protocol=json.loads((root/'protocol.json').read_text());config=json.loads((root/'workspace/inputs/grasping.json').read_text());geometry=Geometry(json.loads((root/'workspace/inputs/geometry.json').read_text()))
    records=json.loads((root/'operator_splits.json').read_text())[spec['split']];asset_cache=json.loads(Path(protocol['source_asset_cache']).read_text());mapping=json.loads((root/'operator_assets.json').read_text())
    ps=importlib.util.spec_from_file_location('frozen_xarm_policy',spec['policy']);module=importlib.util.module_from_spec(ps);sys.modules[ps.name]=module;ps.loader.exec_module(module)
    c.send(('runtime',dict(python=sys.version,numpy=np.__version__,executable=sys.executable)))
    initializer=Initializer(protocol,config,geometry.description,spec['split'])
    hand_geometry=Geometry(dict(geometry.description,surface={k:v for k,v in geometry.description['surface'].items() if k in config['hand_surface_links']}))
    entries=[];initial=[];lower=np.array(config['joint_lower_limits']);upper=np.array(config['joint_upper_limits']);delta=np.array(config['action_delta_limits'])
    for slot,index in spec['assignments']:
        record=records[index]
        from services.tro_grasp.native_scaling import load_scene_data
        f=load_scene_data(root,record)
        pose=f['pose'].copy();cloud=(f['points']-pose[:3])@Rotation.from_quat(pose[3:]).as_matrix();env=f['environment'].copy();full_env=f['full_env'].copy();points=f['points'].copy()
        assert cloud.shape==(512,3) and env.shape==(2048,3)
        physical=None  # Physical properties are read from the verified USD in the simulator
        scene=dict(target_pose=pose.tolist(),physical=physical,table_size=[.8,.8,.04],clutter=record['clutter'])
        draw=parameters(protocol,spec['split'],record['sample_id'])
        q,reset_audit=initializer.reset(index,record['sample_id'],draw,points,env)
        e=dict(slot=slot,index=index,record=record,scene=scene,cloud=cloud,environment=env,tree=cKDTree(full_env),collision=False,controller=module.Policy({},geometry,config),previous=q.copy(),history=[],latency=[],error=None,gravity=False)
        entries.append(e)
        initial.append(dict(slot=slot,index=index,q=q.tolist(),pose=scene['target_pose'],record=record,scene=scene,randomization=draw,reset_audit=reset_audit,target_urdf=None))
    c.send(('ready',initial));phases=['approach','close','lift','hold']
    while True:
        message=c.recv();kind=message[0]
        if kind=='act':
            step=message[1];states=np.asarray(message[2]);targets=[];phase_indices=[]
            for e in entries:
                st=states[e['slot']];q=st[:19].copy();qd=st[19:38].copy();pose=st[38:45];current=e['cloud']@Rotation.from_quat(pose[3:]).as_matrix().T+pose[:3]
                obs=dict(q=q,qdot=qd,previous_target=e['previous'].copy(),object_points=current,environment_points=e['environment'].copy(),dt=.05,step=step,gravity_enabled=e['gravity'])
                tracking_error=float(np.max(np.abs(q-e['previous'])))
                started=time.perf_counter()
                try:
                    if e['error']:raise RuntimeError('policy already failed')
                    act=e['controller'].act(obs);target=np.asarray(act['target'],float);phase=act.get('phase','approach')
                    if target.shape!=(19,) or not np.isfinite(target).all() or phase not in phases:raise ValueError('Invalid action')
                except Exception:
                    if not e['error']:e['error']=traceback.format_exc()
                    target=e['previous'];phase='approach'
                e['latency'].append(time.perf_counter()-started);target=np.clip(e['previous']+np.clip(target-e['previous'],-delta,delta),lower,upper)
                e['previous']=target.copy();e['phase']=phase;e['gravity']|=phase in ['lift','hold'] or step>=120
                targets.append(target.tolist());phase_indices.append(phases.index(phase));e['pre_q']=q.tolist();e['tracking_error']=tracking_error
            c.send(('acted',dict(slots=[e['slot'] for e in entries],actions=targets,phases=phase_indices)))
        elif kind=='post':
            step=message[1];states=np.asarray(message[2]);started=time.perf_counter()
            for e in entries:
                pose=states[e['slot'],38:45];initial_pose=np.array(e['scene']['target_pose']);q=states[e['slot'],:19]
                surface=hand_geometry.surface(q);distances=e['tree'].query(surface)[0]
                close=int((distances<=.003).sum());ground=int((surface[:,2]<-.03).sum())
                hit=(close>=48 and close/len(surface)>=.006) or (ground>=8 and ground/len(surface)>=.001)
                e['collision']|=hit
                e['history'].append(dict(step=step,collision=bool(hit),phase=e['phase'],max_joint_tracking_error_rad=e['tracking_error'],**(dict(q=e['pre_q'],q_after=q.tolist(),target=e['previous'].tolist()) if e['slot']<2 or step%10==0 or step==199 else {}),object_pose=pose.tolist(),object_position=pose[:3].tolist(),lift_m=float(pose[2]-initial_pose[2]),xy_shift_m=float(np.linalg.norm(pose[:2]-initial_pose[:2])),gravity_enabled=e['gravity']))
            c.send(('posted',time.perf_counter()-started))
        elif kind=='finish':
            out=Path(message[1]);rows=[]
            for e in entries:
                h=e['history'];held=len(h)>=20 and all(x['gravity_enabled'] and x['lift_m']>=.03 and x['xy_shift_m']<=.05 for x in h[-20:])
                # Native per-substep opposition and forbidden-contact checks are
                # applied in the simulator before returning any result.
                row=dict(physics_protocol=protocol['physics_protocol'],success=bool(held and not e['error'] and not e['collision']),held_lift=held,path_collision=bool(e['collision']),error=e['error'],steps=len(h),max_lift_m=max(x['lift_m'] for x in h),final_lift_m=h[-1]['lift_m'],mean_policy_ms=1000*float(np.mean(e['latency'])),operator_sample_id=e['record']['sample_id'])
                folder=out/('episode_%05d'%e['index']);folder.mkdir();(folder/'result.json').write_text(json.dumps(row,indent=2));(folder/'trajectory.json').write_text(json.dumps(h if e['slot']<2 else [x for x in h if 'q' in x]));rows.append(row)
            c.send(('finished',rows));break
    c.close()

if __name__=='__main__':
    try:main()
    except BaseException:traceback.print_exc();raise
