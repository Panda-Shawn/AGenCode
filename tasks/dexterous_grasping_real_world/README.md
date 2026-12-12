# Dexterous grasping (real world): xArm7 + XHand

The code policy deployed on the real robot (paper Sec. V-E). A fixed-base xArm7 with a right XHand lifts and
holds a single object on a table. Observations are the object and environment point clouds and the 19 joint
states (7 arm + 12 finger); actions are 19 absolute joint targets plus a phase label, at 20 Hz for 200 steps.

- `task/README.md`: the task description given to the agents (interface, success criterion, evaluator command).
- `task/`: Isaac Sim evaluator (`evaluate_native.py`, `services/tro_grasp/`, `scripts/`).
- `policy/policy.py`: final frozen code policy (NumPy/SciPy).

Training instances: 10,000 objects, one initial scene each. Held-out set: 2,578 objects not seen in training.

Data: download the TROGrasp++ data from [TROGraspV2](https://github.com/Barrybarry-Smith/TROGraspV2#download-dataset-and-checkpoint);
[`data_prep/trograsp/`](../../data_prep/trograsp) describes the scene root (`--root`). The preparation of this task's
10,000-object scene library is not included.
The hardware integration code (camera segmentation, calibration and robot drivers) is specific
to our setup and is not included.

```bash
CUDA_VISIBLE_DEVICES=0 PHYSICAL_GPU=0 $SIM_PYTHON task/evaluate.py --root <scene_root> \
  --policy policy/policy.py --asset-cache <scene_root>/operator_data/native_asset_cache.json \
  --policy-python $POLICY_PYTHON --split train --indices 0,1 --steps 200 --workers 2 --output out/example
```

`<scene_root>` is the prepared training scene root (scene bank, object assets, robot files below).

Robot: [`task/robot/`](task/robot) holds the URDF and meshes the evaluator loads (xArm7 with the XHand, `xarm7_original_xhand.urdf`).
[`task/scene_root/`](task/scene_root) holds the robot-dependent part of the scene root; copy it into your scene root:
`protocol.json`, `workspace/inputs/` (`grasping.json` and `geometry.json`: joint order, limits, kinematics and collision
geometry) and `operator_data/native_asset_cache.json` with the robot entry (`hands`; object masses come from the
scene bank). `protocol.json` expects the robot at `/task/robot` and the scene root at
`/development`, as inside the [`develop/`](../../develop) sandbox. Outside the sandbox, set `dataset` to the absolute
path of `task/robot` and replace `/development` with your scene root.

Isaac Sim extension: the evaluator loads the URDF importer extension (`isaacsim.asset.importer.urdf` 2.4.31 in our runs)
from the directory in `ISAACSIM_EXTRA_EXTENSIONS` (default `/runtime_extensions`).
