"""Official-protocol evaluation, in process: unmodified bundle HingeNative + bundle Tracker/EvaluationTracker/success criterion.
Mirrors scripts/evaluate_hora_hinge_batch.py::run_batch; only the sandboxed point-cloud policy is replaced by a privileged controller."""
import argparse, importlib, json, os, sys, time
from pathlib import Path
import numpy as np
from sim import native as N
import torch
from sim.track import BatchTracker


def load_ctrl(spec):
    mod, cls = spec.split(':'); return getattr(importlib.import_module(mod), cls)


def run_batch(fx, scenes, split, Ctrl, theta, fast=False):
    from services.hora.metrics import Tracker
    from services.hora.evaluation import EvaluationTracker
    from services.hora.success_criteria import apply_success_criterion
    n = len(scenes); t0 = time.monotonic()
    env = (N.fast_cls() if fast else N.official_cls())(scenes)
    try:
        priv = N.Priv(env); ctrl = Ctrl(fx, priv, theta); bt = BatchTracker(priv, fx['target_axis'], fx)
        axis = fx['target_axis'] if (fx['sphere'] or fx.get('shape')) else None     # shape fixtures: our axis goes to the bundle Tracker (the class's own speed field stays -w_z for non-spheres)
        state = env.snapshot(); pos0 = np.array(state['object_position'], dtype=np.float64).copy()
        trackers = [Tracker(q, target_axis=axis) for q in state['object_quaternion_wxyz']]
        evaluators = [EvaluationTracker('so3_shortest_arc_v2') for _ in scenes]
        ended = np.zeros(n, dtype=bool); count = np.zeros(n, dtype=int)

        def sample(s, mask):
            for i in np.flatnonzero(mask):
                x = {k: float(s[k][i]) for k in ('target_axis_speed', 'raw_linear_velocity_squared', 'raw_linear_velocity_norm', 'command_torque_l1')}
                x.update(clipped_rotation_reward=float(np.clip(x['target_axis_speed'], -.5, .5)), terminal=bool(s['terminal'][i]))
                evaluators[i].update(x)
        sample(state, ~ended)
        for step in range(400):
            active = ~ended
            if not active.any(): break
            with torch.inference_mode():
                action = ctrl.act(priv.obs(), step).detach().cpu().numpy()
            state = env.step(action); count[active] += 1
            sample(state, active)
            for i in np.flatnonzero(active): trackers[i].update(state['object_quaternion_wxyz'][i], fell=bool(state['object_position'][i, 2] < .6))
            with torch.inference_mode(): bt.update(torch.as_tensor(active, device=priv.device))
            ended |= state['terminal']
            if step == 10:   # sim quirk: some batch sizes (remainder ~16-21 mod 32) leave every other env of the last chunk frozen (object never falls)
                frozen = np.flatnonzero(np.abs(np.asarray(state['object_position']) - pos0).max(1) == 0)
                if len(frozen): raise RuntimeError(f'{len(frozen)} frozen envs in a batch of {n} (first {frozen[:8].tolist()}): change the batch size')
        mine = {k: v.detach().cpu().numpy() for k, v in bt.result().items()}
        mass = priv.mass.cpu().numpy(); mu = priv.mu.cpu().numpy(); rows = []
        for i, sc in enumerate(scenes):
            m = trackers[i].metrics()
            rows.append(dict(layout=sc['layout'], grasp_index=sc['grasp_index'], seed=sc['seed'], split=split,
                             success=bool(m['task_complete']), policy_error=None, environment_error=None, steps=int(count[i]), fell=m['fell'],
                             metrics=evaluators[i].metrics() if ended[i] else None, completion=m,
                             mass=float(mass[i]), mu=float(mu[i]), sim_ovr=__import__('sim.sim_overrides', fromlist=['name']).name(),
                             diag={k: (v[i].tolist() if v[i].ndim else v[i].item()) for k, v in mine.items()}))
        apply_success_criterion(rows, fx['success_version'])
        return rows, time.monotonic() - t0
    finally:
        env.close()


def summarize(rows):
    n = len(rows); f = lambda k: float(np.mean([r['completion'][k] for r in rows]))
    valid = [r['metrics'] for r in rows if r['metrics']]
    return dict(n=n, success_v2=sum(r['success'] for r in rows) / n, success_v1=sum(r.get('success_v1', False) for r in rows) / n,
                fell=sum(r['fell'] for r in rows) / n, mean_speed=f('mean_target_axis_speed_rad_s'), fwd=f('forward_angle_rad'), rev=f('reverse_angle_rad'),
                rotr=float(np.mean([m['rotr'] for m in valid])) if valid else None, ttf=float(np.mean([m['ttf'] for m in valid])) if valid else None,
                tracker_mismatch=sum(r['success'] != r['diag']['success'] for r in rows))


def main():
    p = argparse.ArgumentParser(); p.add_argument('--fixture', required=True); p.add_argument('--split', default='development')
    p.add_argument('--layouts', required=True, help='a:b'); p.add_argument('--seeds', help='a:b raw seeds instead of split layouts')
    p.add_argument('--ctrl', required=True); p.add_argument('--params'); p.add_argument('--out', required=True)
    p.add_argument('--batch', type=int, default=256); p.add_argument('--fast', action='store_true'); a = p.parse_args()
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    fx = N.fixture(a.fixture); Ctrl = load_ctrl(a.ctrl)
    theta = json.loads(Path(a.params).resolve().read_text()) if a.params else None
    lo, hi = map(int, (a.seeds or a.layouts).split(':')); ids = list(range(lo, hi)); rows = []
    for off in range(0, len(ids), a.batch):
        part = ids[off:off + a.batch]; f = out / f'batch_{part[0]:07d}.json'
        if f.exists(): rows += json.loads(f.read_text()); continue
        sc = N.scenes_seeds(fx, part, official=not a.fast) if a.seeds else N.scenes_split(fx, a.split, part, official=not a.fast)
        if a.fast:
            for s in sc: s['tensor_pipeline'] = 'gpu'
        r, sec = run_batch(fx, sc, a.split, Ctrl, theta, fast=a.fast)
        f.write_text(json.dumps(r)); rows += r
        print(f'batch {part[0]}..{part[-1]} {sec:.1f}s', json.dumps(summarize(r)), flush=True)
    s = summarize(rows); s.update(fixture=a.fixture, split=a.split, ids=[lo, hi], ctrl=a.ctrl, params=a.params, backend='fast' if a.fast else 'official')
    (out / 'summary.json').write_text(json.dumps(s, indent=1))
    with (out / 'rows.jsonl').open('w') as fh:
        for r in rows: fh.write(json.dumps(r) + '\n')
    print('SUMMARY', json.dumps(s), flush=True)


if __name__ == '__main__': main()
