# In-hand manipulation (Allegro)

A palm-down Allegro hand rotates spheres, boxes, cylinders and inverted pyramids about the world −Z axis.
Object size, initial grasp, mass, friction and PD gains are randomized. Control runs at 20 Hz for 399 steps
(about 20 s).

- `task/sim/`, `task/tools/`: evaluation harness on the unmodified HORA `HingeNative` environment.
- `task/env/fixtures/`: object assets and initial grasps (`p2_<shape>_tr_*` training, `p2_<shape>_ho_*` held-out).
- `task/hora_bundle/`: HORA simulation bundle (Isaac Gym task, success criteria, Allegro assets, grasp split).
- `policy/ctrl/zprimg.py`: final code policy `ZPrimGr` and the controller modules it imports.
- `policy/params.json`: its single parameter set, shared by all shapes.

Sets: `DEV` is the 4,096 training instances (1,024 per shape); `HELD` is the 4,096 held-out test instances.

```bash
export IH_PY=<isaac-gym-python>   # Isaac Gym preview 4
source task/activate.sh
cd task
$IH_PY -m tools.eval_prim --set HELD --ctrl ctrl.zprimg:ZPrimGr --params ../policy/params.json \
  --out ../out/HELD --procs 4 --gpus 0 --cores 0-15
```
