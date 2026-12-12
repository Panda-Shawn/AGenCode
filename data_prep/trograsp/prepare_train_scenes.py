"""Materialize only the requested training batch from the frozen scene index."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

# services.tro_grasp (scene index, clutter assets, mesh parts) comes from the dexterous grasping task package.
P = Path(__file__).resolve().parents[2] / 'tasks/dexterous_grasping/task'
sys.path.insert(0, str(P))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.%d.tmp' % os.getpid())
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--split', choices=['train','test'], required=True)
    ap.add_argument('--indices', required=True)
    args = ap.parse_args()
    root = args.root
    protocol = json.loads((root / 'protocol.json').read_text())
    assert protocol['experiment_kind'] == 'tro_official_xhand_v1'
    if args.split == 'test':
        return
    sys.path.insert(0, protocol['data_dependencies'])
    import zarr
    import trimesh
    from services.tro_grasp.official_scene_index import records
    from services.tro_grasp.rigid_mesh_parts import load_parts
    from services.tro_grasp import clutter
    clutter.CACHE = clutter.SOURCE = Path(protocol['official_object_urdf'])
    entries = records(str(root))['train']
    mapping = json.loads((root / 'operator_assets.json').read_text())
    indices = [int(x) for x in args.indices.split(',')]
    source_groups = {}
    for index in indices:
        obj, ordinal = entries.object_for_index(index)
        source_groups.setdefault(obj['object_id'], (obj, []))[1].append((index, ordinal))
    pending = []
    required = set()
    for obj, chosen in source_groups.values():
        with np.load(obj['unique_rows'], allow_pickle=False) as f:
            source_rows = f['rows'].copy()
            hashes = f['scene_hashes'].copy()
        store = zarr.open_group(obj['store'], mode='r')
        for index, ordinal in chosen:
            sample = 'official_train_%09d' % index
            if (root / 'operator_data/scenes' / (sample + '.npz')).exists():
                cached = entries[index]
                if cached.get('scene_cache_pending'):
                    raise RuntimeError('Scene cache missing provenance record')
                required.add(cached['object_id'])
                required.update(c['object_id'] for c in cached['clutter'])
                continue
            source_row = int(source_rows[ordinal])
            raw = store['meta/meta_json'][source_row]
            meta = json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
            digest = hashlib.sha256(json.dumps(meta, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            assert digest == hashes[ordinal], 'Frozen scene meta changed'
            pc = np.asarray(store['data/pc'][source_row], dtype=np.float32)
            raw_count = int(store['data/pc_pts_raw'][source_row])
            pc = pc[:min(raw_count, len(pc))].copy()
            if pc.ndim != 2 or pc.shape[1] != 3 or len(pc) < 1 or not np.isfinite(pc).all():
                raise ValueError('Invalid stored environment cloud')
            record = dict(sample_id=sample, object_id=obj['object_id'], base_object_id=obj['base_object_id'],
                          source_scene_id=ordinal, source_zarr_row=source_row, source_scene_sha256=digest,
                          data_path='operator_data/scenes/' + sample + '.npz', has_teacher=False,
                          clutter=[dict(object_id=oid, pose=meta[oid]) for oid in sorted(meta) if oid != 'target'])
            required.add(obj['object_id'])
            required.update(c['object_id'] for c in record['clutter'])
            pending.append((record, np.asarray(meta['target'], dtype=np.float32), pc, raw_count))

    def asset_unlocked(oid):
        short = mapping[oid]
        dest = root / 'operator_data/assets' / short
        # Reuse already frozen collision meshes wherever the prior cache has one.
        old_map = existing_mapping
        if not (dest / 'asset.urdf').exists() and oid in old_map:
            source = Path(protocol['existing_asset_root']) / old_map[oid]
            if (source / 'asset.urdf').exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                try:
                    dest.symlink_to(source, target_is_directory=True)
                except FileExistsError:
                    pass
        if not (dest / 'asset.urdf').exists():
            clutter.prepare_asset((str(root), oid, short))
            tree = ET.parse(dest / 'asset.urdf')
            body = tree.getroot().find('link')
            import copy
            visual = copy.deepcopy(body.find('collision'))
            visual.tag = 'visual'
            for old in body.findall('visual'):
                body.remove(old)
            body.insert(0, visual)
            tree.write(dest / 'asset.urdf', encoding='unicode', xml_declaration=True)
        return oid

    def asset(oid):
        locks = root / 'operator_data/asset_locks'
        locks.mkdir(exist_ok=True)
        with (locks / (mapping[oid] + '.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return asset_unlocked(oid)

    existing_mapping = json.loads(Path(protocol['existing_asset_mapping']).read_text())
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(asset, sorted(required)))
    targets = {}
    points_cache = {}
    for oid in sorted({entries[i]['object_id'] for i in indices}):
        path = root / 'operator_data/assets' / mapping[oid] / 'asset.urdf'
        parts = load_parts(path)[0]
        assert len(parts) == 1
        mesh = trimesh.Trimesh(vertices=parts[0]['vertices'], faces=parts[0]['faces'], process=False)
        mesh.density = 500.
        mass = mesh.mass_properties
        targets[oid] = dict(bodies=[dict(name=ET.parse(path).find('link').attrib['name'],
                              mass=float(mass['mass']), com=np.asarray(mass['center_mass']).tolist(),
                              inertia=np.asarray(mass['inertia']).tolist(), flags=1)],
                            provenance='Density500 integrated over the exact frozen collision hull; Isaac Sim property audit required')
        triangles = np.asarray(mesh.triangles)
        area = np.asarray(mesh.area_faces)
        rng = np.random.RandomState(int(hashlib.sha256(oid.encode()).hexdigest()[:8],16))
        faces = rng.choice(len(triangles), size=512, p=area/area.sum())
        uv = rng.rand(512,2)
        u = np.sqrt(uv[:,0])
        weights = np.column_stack((1-u,u*(1-uv[:,1]),u*uv[:,1]))
        points_cache[oid] = (triangles[faces]*weights[:,:,None]).sum(1)
    cache = Path(protocol['native_asset_cache'])
    with cache.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = json.loads(cache.read_text())
        for oid, body in targets.items():
            # Keep original Gym-imported properties for every existing target.
            if oid not in current['targets']:
                if not np.isfinite(body['bodies'][0]['mass']) or body['bodies'][0]['mass'] <= 0:
                    raise ValueError('Invalid target mass')
                current['targets'][oid] = body
        write(cache, current)
    for record, pose, full_env, raw_count in pending:
        points = (points_cache[record['object_id']] @ Rotation.from_quat(pose[3:]).as_matrix().T + pose[:3]).astype(np.float32)
        distance = ((full_env - points.mean(0))**2).sum(1)
        chosen = np.argsort(distance, kind='stable')[:2048]
        if len(chosen) < 2048:
            chosen = np.resize(chosen, 2048)
        path = root / record['data_path']
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, points=points, environment=full_env[chosen], full_env=full_env,
                            pose=pose, source_environment_raw_count=np.asarray(raw_count))
        write(root / 'operator_data/records' / (record['sample_id'] + '.json'), record)
        tmp.replace(path)
    print(json.dumps(dict(prepared_scenes=len(indices), new_scenes=len(pending), assets=len(required))), flush=True)


if __name__ == '__main__':
    main()
