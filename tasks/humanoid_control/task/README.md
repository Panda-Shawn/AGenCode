# Unitree G1 whole-body control: motion tracking and box carrying

Track retargeted human reference motions with the Unitree G1 (29 DoF) without falling, and in the box tasks
pick up, carry and place a box. Environment code is read-only.

Simulator: MuJoCo via mjlab and MuJoCo-Warp (GPU), using the SuperMimic G1 tracking task. Physics runs at
200 Hz and control at 50 Hz. Each episode randomizes foot friction U(0.3, 1.2), the torso center-of-mass
offset and the joint encoder bias U(−0.01, 0.01) rad. In the box tasks the box mass is 1–3 kg. A fall is
a pelvis height error > 0.25 m or a pelvis orientation error (projected gravity) > 0.8.

## Tasks

- `LOCO`: LAFAN1 walk, run and sprint clips. Each 10 s window starts on the exact reference state; a new
  window starts every 5 s.
- `BOX-OR`: OmniRetarget box lift, carry and place clips. `BOX-S`: scripted walk, squat, lift, carry with a
  turn, and place clips. Each box clip is run from frame 0, with 2 randomized episodes per clip.

Only the `*-DEV` sets are available here. Held-out clips are not available.

## Controller interface

The interface is defined in `eval/controller_api.py`. A controller is a class constructed as
`Cls(params: dict, device: str)`:

- `reset(env, eps)` is called at the start of each batch.
- `act(env, obs)` is called every control step. It returns a `(num_envs, num_joints)` tensor of absolute
  joint-position targets in the order given by `joint_names(env)`. These targets drive the robot's PD
  position actuators.

Controllers must not write the evaluated environment's state or model, change its terminations, or apply
external forces. The harness checks this after every step.

## Metrics

- `LOCO`:
  - success means no fall during the window;
  - MPKPE is the mean world-frame position error over 14 tracked bodies.
- Box tasks:
  - task success requires no fall, lifted, not dropped, and placed;
  - box error is the mean position error of the box center.

## Evaluation

`$PY` is the environment Python, built by `scripts/setup_env.sh`.

```bash
cd /task
$PY eval/run_eval.py --arm /work/policy.py:Policy --params /work/params.yaml --clips LOCO-DEV \
  --num-envs 64 --out /work/runs/<new_name>
$PY eval/box/run_box_eval.py --arm /work/policy.py:Policy --params /work/params.yaml --clips BOX-S-DEV \
  --num-envs 64 --out /work/runs/<new_name>                # also BOX-OR-DEV
```

Use `--max-windows`, `--max-episodes` or `--shard i/n` for subsets, and a new output directory each time.

The final artifact is `/work/policy.py` (class `Policy`) with an optional `/work/params.yaml`. After you
finish, the operator freezes these files and evaluates them on the held-out clips.
