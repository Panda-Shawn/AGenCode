# In-hand rotation: Allegro hand, palm down

Rotate the held object about the world −Z axis for the full episode without dropping it. Objects are
spheres, boxes, cylinders and apex-down pyramids of continuously random size. Each episode also randomizes
the object mass (0.01–0.25 kg), friction (0.3–3) and the hand's P/D gains; the torque limit is 0.5 N·m.
Environment code is read-only.

Simulator: Isaac Gym preview 4 with the HORA `HingeNative` task (`/task/hora_bundle`). Control runs at
20 Hz for 399 steps (about 20 s).

## Policy interface

Write a Python module, for example `/work/policy.py`, that defines a class constructed as
`Policy(fx, priv, theta)`:

- `fx`: the fixture dict (object family and size, initial grasp `init_q`, `target_axis`).
- `priv`: the observation view (`sim/native.py:Priv`). It has `n`, `dt`, `device`, `dof_names`,
  `body_names`, joint limits `lower`/`upper`, and per-environment `mass`, `mu`, `kp`, `kd`.
- `theta`: the content of the optional parameter JSON passed with `--params`, or `None`.

`act(obs, step)` returns a `(n, 16)` torch tensor in [−1, 1]. The joint targets advance by `action / 24`
per step. `obs = priv.obs()` contains:

- hand state: `q`, `qd` and the current targets `tgt`;
- object state: `obj_pos`, `obj_quat`, `obj_linvel`, `obj_angvel`;
- link poses: `link_pos`, `link_quat`;
- contact forces: `cforce` (hand links) and `obj_cforce` (object);
- applied joint `torque`.

## Success

The episode succeeds (`success_v2`) when all of the following hold:

- the object does not drop (object center z ≥ 0.6 m);
- the mean speed about the target axis is in [0.08, 1.5] rad/s;
- reverse rotation is at most 0.35 × forward rotation.

## Evaluation

The training sets use fixtures `env/fixtures/p2_<shape>_tr_*`. `PANEL` has 128 instances per shape and
`DEV` has 1,024 per shape (4,096 training instances in total). Held-out test instances are not available here.

```bash
source /task/activate.sh && export PYTHONPATH=/work:$PYTHONPATH && cd /task
$IH_PY -m tools.eval_prim --set PANEL --ctrl policy:Policy --params /work/params.json \
  --out /work/runs/<new_name> --procs 4 --gpus 0 --cores 0-15     # --fams sph,box,cyl,pyr  --n <per shape>
```

Each output directory must be new. `summary.json` and `rows.jsonl` contain per-shape and per-episode results.

The final artifact is `/work/policy.py` (class `Policy`) with an optional `/work/params.json`. After you
finish, the operator freezes these files and evaluates them on the held-out test instances.
