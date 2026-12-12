# Dexterous grasping environment (XHand)

8,489 unique available training scenes. Development root: /development.
There is no prescribed training schedule or validation split; choose these yourself.
Native evaluator: /task/evaluate.py. Environment code is read-only.

Python: $SIM_PYTHON (Isaac Sim 5.1 / Isaac Lab 0.54.2).
Policy Python: $POLICY_PYTHON (NumPy/SciPy).
set CUDA_VISIBLE_DEVICES and PHYSICAL_GPU to the same physical GPU index for each process.
Choose the batch size yourself from the available training scenes and GPU memory. The evaluator creates only the actual requested scene count.

Example command syntax (choose indices, batch size and scheduling yourself):
CUDA_VISIBLE_DEVICES=0 PHYSICAL_GPU=0 $SIM_PYTHON /task/evaluate.py --root /development --policy /work/policy.py --asset-cache /development/operator_data/native_asset_cache.json --policy-python $POLICY_PYTHON --split train --indices 0,1 --steps 200 --workers 2 --output /work/results/example
The command forwards to the unchanged native GPU evaluator through a local simulation service; each invocation has its own caches and process view. The native implementation is /task/evaluate_native.py. Choose concurrency and GPU assignments yourself.
Every output directory must be new. Summaries, episode traces and errors are saved under that output directory.

Policy interface: Policy(references, geometry, config); act(obs) -> {'target': q_target, 'phase': phase}.
The reference library is empty. geometry provides hand FK/surface geometry, not a grasp controller.
Inspect /development/workspace/inputs/grasping.json and geometry.json for exact joint order, limits and collision geometry.
obs: object_points, environment_points, q, qdot, previous_target, step, dt, gravity_enabled.
Target and environment clouds are in scene world coordinates, meters. Hand q has 6 wrist + 12 finger coordinates.
Phases accepted by the native environment: approach, close, lift, hold.
Control interval .05s, 200 decisions. Phase-dependent gravity and action clipping use the environment implementation.
Existing environment initialization: palm-down XHand, thumb proximal angle 1.83rad; remaining fingers initially open.
Palm/finger collision bugfix: 11 excluded palm/finger self-collision pairs; object/environment collisions remain active.
Native success: lift at least 3cm; lateral displacement at most 5cm; retained under gravity for final 1s; no environment collision proxy along the action path.
Read the implementation for exact scoring and allowed policy imports.

The final artifact is a self-contained /work/policy.py implementing this interface. This filename is solely the evaluation interface, not a provided algorithm.
After you finish, the operator freezes that file and evaluates all 20,000 separate test scenes. Test scenes/results are unavailable here.
