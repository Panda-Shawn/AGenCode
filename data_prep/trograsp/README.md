# TROGrasp++ data preparation

The two grasping tasks ([dexterous grasping](../../tasks/dexterous_grasping) and
[dexterous grasping (real world)](../../tasks/dexterous_grasping_real_world)) use scenes and object assets from
TROGrasp++. The data is not redistributed here. Download it from the TROGraspV2 repository:
[Download Dataset and Checkpoint](https://github.com/Barrybarry-Smith/TROGraspV2#download-dataset-and-checkpoint).

| TROGraspV2 data | Used for |
|---|---|
| `object_urdf` | object and clutter assets (`TRO_OBJECT_URDF`) |
| `object_pc` | object point clouds of the test objects |
| `TRO-val-dataset` | test scenes |
| `object_zarrs` (XHand) | training scenes |

## Scene root

The evaluators (`task/evaluate.py --root <scene_root>`) read a prepared scene root:

```
<scene_root>/
  protocol.json                        task protocol and data paths (see below)
  operator_splits.json                 train / test scene records
  operator_assets.json                 object id -> asset directory name
  operator_data/
    scenes/official_{train,test}_*.npz object points, pose, environment cloud
    records/official_train_*.json      per-scene provenance (object, source scene, clutter poses)
    assets/<asset>/asset.urdf          object collision assets
    native_asset_cache.json            target-object masses and inertias
  workspace/inputs/                    robot description (grasping.json, geometry.json)
```

`protocol.json`, `workspace/inputs/` and the robot entry of `native_asset_cache.json` come with each task in
`tasks/<task>/task/scene_root/`; the robot URDFs and meshes are in `tasks/<task>/task/robot/`.

## Scripts

These are the scripts we used to build the scene roots. Paths to the unpacked TROGraspV2 data are passed as
arguments or read from `protocol.json`; adapt them to your setup. The selection of the training scenes used in
the paper (8,489 for grasping) is not included.

**Dexterous grasping**, in order:

1. [`build_scene_index.py`](build_scene_index.py) indexes the XHand rows of every object store in
   `object_zarrs` (`--source <object_zarrs> --manifest <list of .zarr names> --output <index_dir>`). Grasp labels
   are not read.
2. [`deduplicate_scenes.py`](deduplicate_scenes.py) keeps one row per distinct scene (object id + the full
   target and clutter poses) and writes the scene index (`--index <index_dir>/index.json --output <dir>`). Set
   `official_scene_index` in `protocol.json` to its `index.json`.
3. [`prepare_train_scenes.py`](prepare_train_scenes.py) writes the requested training scenes
   (`--root <scene_root> --split train --indices 0,1,...`). It builds the clutter assets from
   `official_object_urdf`, computes target masses (density 500 kg/m³ over the collision hull) into
   `native_asset_cache`, and stores 512 target points and the 2,048 environment points nearest to the target.
4. [`prepare_test_scenes.py`](prepare_test_scenes.py) rebuilds the 20,000 test scenes (1,000 objects × 20
   scenes) from `TRO-val-dataset` and `object_pc`, with no success-based filtering.
5. [`remove_boundary_walls.py`](remove_boundary_walls.py) removes the procedural boundary walls from the
   environment clouds ([`environment_without_boundaries.py`](environment_without_boundaries.py)) and re-selects
   the 2,048 nearest points (`--root <scene_root> --output <dir>`). Only verified wall blocks are removed;
   objects are never cropped by height. Use the cleaned scenes as `operator_data/scenes/`.

**Dexterous grasping (real world)** uses 10,000 training objects with one scene each from a separate native
asset release; its preparation is not included.
