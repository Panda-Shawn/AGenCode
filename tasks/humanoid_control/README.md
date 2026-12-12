# Humanoid control: LAFAN1 motion tracking and box carrying (Unitree G1)

One code policy and one parameter file are used for both tasks.

- **LAFAN1 motion tracking**: 18 LAFAN1 walk/run/sprint clips, windows of up to 10 s starting every 5 s. Training/test: 14/4 clips, 690/200 windows.
- **Box carrying**: pick up, carry and place a 1–3 kg box. OmniRetarget (120/30 clips) and scripted (80/20
  clips) references, two randomized episodes per clip.

Physics runs at 200 Hz and control at 50 Hz (joint position targets to PD actuators). Foot friction, torso
center of mass and encoder bias are randomized.

- `task/eval/`: evaluation harness (`run_eval.py`, `box/run_box_eval.py`) and clip splits.
- `task/deps/`: mjlab and SuperMimic sources (G1 model, tracking task), Apache-2.0.
- `task/data/box_s/`: scripted box references. LAFAN1 and OmniRetarget references are not redistributed.
- `policy/mpc.py`, `policy/params.yaml`: final code policy (`SamplingMPC`).

The policy reads the full simulator state and uses MuJoCo-Warp as its internal model. It is an offline
controller (about 0.2 s of GPU time per control step) and is not interface-matched with the neural baseline.

```bash
cd task
bash scripts/setup_env.sh
PY=deps/supermimic/.venv/bin/python
PY=$PY bash scripts/fetch_lafan1.sh            # LAFAN1 clips -> data/motions/
$PY eval/run_eval.py --arm ../policy/mpc.py:SamplingMPC --params ../policy/params.yaml \
  --clips LOCO-DEV --num-envs 230 --out out/LOCO-DEV
$PY eval/box/run_box_eval.py --arm ../policy/mpc.py:SamplingMPC --params ../policy/params.yaml \
  --clips BOX-S-DEV --num-envs 160 --out out/BOX-S-DEV
```

Held-out sets: prefix `HUM_EVAL_OFFICIAL=1` and use `--clips LOCO-HELD`, `BOX-OR-HELD` or `BOX-S-HELD`.
