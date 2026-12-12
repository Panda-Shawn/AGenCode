"""OFFICIAL evaluation on the primitive scene sets (tools/prim_sets.py): unmodified bundle HingeNative via sim/official_eval.run_batch
(fresh bundle env per batch, bundle Tracker + success criterion), one variant per batch.
python -m tools.eval_prim --set PANEL|DEV|TEST|EXTRA|HELD --ctrl mod:Cls [--params p.json] --out runs/<name>
                          [--fams sph,box,cyl,pyr] [--n N scenes per family] [--procs 16] [--gpus 0,1,2,3] [--cores 0-47]
Resumable (batches/<fixture>_<first id>.json). Writes rows.jsonl (row + fam, j, fixture, set) and summary.json (overall, per family,
per variant, mass x mu cells). Frozen candidate: ZR_FROZEN=frozen/<name> with tools/launch.py (cwd / IH_W = the frozen dir)."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
from tools import prim_sets as PS

MB, FB = (0.09, 0.17), (1.2, 2.1)


def child(a, out):
    from sim import native as N  # isaacgym before torch
    from sim.official_eval import run_batch, load_ctrl, summarize
    Ctrl = load_ctrl(a.ctrl); theta = json.loads(Path(a.params).resolve().read_text()) if a.params else None
    i, n = map(int, a.part.split('/'))
    J = PS.jobs(a.set, a.fams.split(','), a.n)[i::n]
    for fxn, kind, split, ids, js in J:
        f = out / 'batches' / f'{fxn}_{ids[0]:07d}.json'
        if f.exists(): continue
        fx = N.fixture(fxn)
        sc = N.scenes_split(fx, split, ids) if kind == 'layout' else N.scenes_seeds(fx, ids, official=True)
        rows, sec = run_batch(fx, sc, split, Ctrl, theta)
        fam = fxn.split('_')[1]
        for r, j in zip(rows, js): r.update(fam=fam, j=j, fixture=fxn, set=a.set)
        f.write_text(json.dumps(rows))
        print(f'{fxn} {kind} {ids[0]}.. n={len(ids)} {sec:.1f}s v2 {sum(r["success"] for r in rows)}/{len(rows)}', flush=True)


def merge(a, out):
    import numpy as np
    rows = []; missing = []; expected = 0
    for fxn, kind, split, ids, js in PS.jobs(a.set, a.fams.split(','), a.n):
        expected += len(ids)
        f = out / 'batches' / f'{fxn}_{ids[0]:07d}.json'
        if not f.exists(): print('MISSING', f.name); missing.append(f.name); continue
        rows += json.loads(f.read_text())
    # No summary from an incomplete run: every batch must exist and contribute one row per instance.
    if missing or len(rows) != expected:
        raise SystemExit(f'incomplete evaluation: {len(missing)} missing batches, {len(rows)}/{expected} rows; no summary written')
    def summ(R):
        if not R: return None
        n = len(R); sp = [r['completion']['mean_target_axis_speed_rad_s'] for r in R]
        return dict(n=n, success_v2=sum(r['success'] for r in R) / n, success_v1=sum(r.get('success_v1', False) for r in R) / n,
                    fell=sum(r['fell'] for r in R) / n, mean_speed=float(np.mean(sp)),
                    rev_fwd=float(np.median([r['completion']['reverse_angle_rad'] / max(r['completion']['forward_angle_rad'], 1e-9) for r in R])),
                    strict=sum(r['success'] and r['completion']['forward_angle_rad'] - r['completion']['reverse_angle_rad'] >= 4.0 for r in R) / n,
                    clip=(float(np.mean([r['clip'] > 0 for r in R])) if all(r.get('clip') is not None for r in R) else None),
                    tracker_mismatch=sum(r['success'] != r['diag']['success'] for r in R))
    from sim import sim_overrides as SO
    S = dict(set=a.set, ctrl=a.ctrl, params=a.params, backend='official', sim=SO.name(), sim_overrides=SO.active(), **summ(rows))
    S['per_family'] = {fam: summ([r for r in rows if r['fam'] == fam]) for fam in a.fams.split(',')}
    S['family_mean_v2'] = float(np.mean([v['success_v2'] for v in S['per_family'].values() if v]))
    S['family_min_v2'] = float(np.min([v['success_v2'] for v in S['per_family'].values() if v]))
    per_var = {}
    for r in rows: per_var.setdefault(r['fixture'], []).append(r['success'])
    S['per_variant_v2'] = {k: sum(v) / len(v) for k, v in sorted(per_var.items())}
    cells = {}
    for fam in a.fams.split(','):
        R = [r for r in rows if r['fam'] == fam]; t = []
        for mi in range(3):
            for fi in range(3):
                c = [r['success'] for r in R if int(np.digitize(r['mass'], MB)) == mi and int(np.digitize(r['mu'], FB)) == fi]
                t.append(f'{sum(c)}/{len(c)}')
        cells[fam] = t
    S['cells_mass_x_mu'] = cells
    (out / 'summary.json').write_text(json.dumps(S, indent=1))
    with (out / 'rows.jsonl').open('w') as fh:
        for r in rows: fh.write(json.dumps(r) + '\n')
    print('SUMMARY', json.dumps({k: v for k, v in S.items() if k not in ('per_variant_v2', 'per_family', 'cells_mass_x_mu')}), flush=True)
    for fam, v in S['per_family'].items():
        if v: print(f'  {fam}: n {v["n"]} v2 {v["success_v2"]:.4f} v1 {v["success_v1"]:.4f} fell {v["fell"]:.4f} speed {v["mean_speed"]:.3f} '
                    f'rev/fwd {v["rev_fwd"]:.3f} mismatch {v["tracker_mismatch"]} | cells {" ".join(cells[fam])}', flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--set', required=True); ap.add_argument('--ctrl', required=True); ap.add_argument('--params')
    ap.add_argument('--out', required=True); ap.add_argument('--fams', default=','.join(PS.FAMS)); ap.add_argument('--n', type=int)
    ap.add_argument('--procs', type=int, default=16); ap.add_argument('--gpus', default='0,1,2,3'); ap.add_argument('--cores', default='0-47')
    ap.add_argument('--part'); ap.add_argument('--merge', action='store_true'); a = ap.parse_args()
    from sim.sim_overrides import check_out; check_out(a.out)
    out = Path(a.out).resolve(); (out / 'batches').mkdir(parents=True, exist_ok=True)
    if a.params: a.params = str(Path(a.params).resolve())
    if a.part: return child(a, out)
    if a.merge: return merge(a, out)
    gpus = a.gpus.split(','); lo, hi = map(int, a.cores.split('-')); ncore = hi - lo + 1; per = max(1, ncore // a.procs); ps = []
    for i in range(a.procs):
        c0 = lo + (i * per) % ncore; cs = f'{c0}-{min(hi, c0 + per - 1)}'
        from tools.gpuenv import gpu_env; env = gpu_env(gpus[i % len(gpus)])
        cmd = ['taskset', '-c', cs, sys.executable, '-u', '-m', 'tools.eval_prim'] + sys.argv[1:] + ['--part', f'{i}/{a.procs}']
        ps.append(subprocess.Popen(cmd, env=env, cwd=os.getcwd(), stdout=open(out / f'child{i}.log', 'ab'), stderr=subprocess.STDOUT))
    codes = [p.wait() for p in ps]
    if any(codes): raise SystemExit(f'child processes failed (exit codes {codes}); see {out}/child*.log')
    merge(a, out)


if __name__ == '__main__':
    main()
