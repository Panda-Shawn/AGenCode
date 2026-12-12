# Dexterous grasping (XHand)

The XHand grasps, lifts and holds an object among clutter. Observations are the object and environment point
clouds and hand joint states; actions are 6 wrist and 12 finger joint targets plus a phase label, at 20 Hz for
200 steps.

- `task/README.md`: the task description given to the agents (interface, success criterion, evaluator command).
- `task/`: Isaac Sim evaluator (`evaluate_native.py`, `services/tro_grasp/isaacsim_vectorized.py`; the policy runs in a
  separate process, `services/tro_grasp/policy_worker.py`).
- `policy/policy.py`: final frozen code policy (NumPy/SciPy).

Training instances: 8,489 TROGrasp++ scenes with XHand annotations. The paper reports the 18,200 test
scenes whose objects do not appear in training (98.95% success).

Data: download the TROGrasp++ data from [TROGraspV2](https://github.com/Barrybarry-Smith/TROGraspV2#download-dataset-and-checkpoint);
[`data_prep/trograsp/`](../../data_prep/trograsp) describes the scene root (`--root`).

```bash
CUDA_VISIBLE_DEVICES=0 PHYSICAL_GPU=0 $SIM_PYTHON task/evaluate.py --root <scene_root> \
  --policy policy/policy.py --asset-cache <scene_root>/operator_data/native_asset_cache.json \
  --policy-python $POLICY_PYTHON --split train --indices 0,1 --steps 200 --workers 2 --output out/example
```

`TRO_OBJECT_URDF` points to the TROGrasp++ object URDF directory used for clutter.

Robot: [`task/robot/`](task/robot) holds the URDF and meshes the evaluator loads (the right XHand, `assets/robot/xhand_evaluation/xhand_right_extended.urdf`).
[`task/scene_root/`](task/scene_root) holds the robot-dependent part of the scene root; copy it into your scene root:
`protocol.json`, `workspace/inputs/` (`grasping.json` and `geometry.json`: joint order, limits, kinematics and collision
geometry) and `operator_data/native_asset_cache.json` with the robot entry (`hands`); `prepare_train_scenes.py` adds
the object entries (`targets`) to this file. `protocol.json` expects the robot at `/task/robot` and the scene root at
`/development`, as inside the [`develop/`](../../develop) sandbox. Outside the sandbox, set `dataset` to the absolute
path of `task/robot` and replace `/development` with your scene root.

Isaac Sim extension: the evaluator loads the URDF importer extension (`isaacsim.asset.importer.urdf` 2.4.31 in our runs)
from the directory in `ISAACSIM_EXTRA_EXTENSIONS` (default `/runtime_extensions`).
