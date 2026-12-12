# Dexterous grasping (real world): XArm7 + XHand

Lift and hold a single object above a 0.8m square table using the fixed-base XArm7 and XHand. The training set has 10,000 distinct objects. Each object has one published initial scene. Object sizes, native decomposed collision geometry and physical properties are preserved. The held-out set has 2,578 objects.

Robot: 19 real joints (7 arm + 12 fingers), no virtual wrist. Exact joint order, limits, actuator parameters and geometry are in /development/workspace/inputs/grasping.json and geometry.json. Reset uses the native scene-conditioned reachable arm pose with bounded joint perturbation. The original finger initial angles are preserved. Arm and hand have physical gravity, with no gravity compensation.

Policy interface: Policy(references, geometry, config).act(obs) returns {'target': a finite 19-dimensional joint target, 'phase': phase}. The reference library is empty. Observations: object_points, environment_points, q, qdot, previous_target, step, dt, gravity_enabled. Points are in world coordinates, metres. Phases: approach, close, lift, hold. Control interval 0.05s, 200 steps, physics interval 0.0025s. Target gravity latches on at lift/hold or step120. Success requires at least 3cm lift, at most 5cm lateral displacement, final-second retention under gravity, and no forbidden path contact. Exact scoring and native physics are in /task/services/tro_grasp/xarm_joint_isaacsim.py.

Native environment command:
CUDA_VISIBLE_DEVICES=0 PHYSICAL_GPU=0 $SIM_PYTHON /task/evaluate.py --root /development --policy /work/policy.py --asset-cache /development/operator_data/native_asset_cache.json --policy-python $POLICY_PYTHON --split train --indices 0,1 --steps 200 --workers 2 --output /work/results/example
Use a new output directory. The service returns actual per-scene metrics, errors and traces. Environment source and input data are read-only.

Final artifact: self-contained /work/policy.py. On completion it is frozen and independently evaluated on the held-out objects, which are unavailable in this view.
