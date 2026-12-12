"""Frozen native-release scenes and exact baked USD spawning for object scaling."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
from scipy.spatial.transform import Rotation


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=8)
def bank(root):
    protocol = json.loads((Path(root) / 'protocol.json').read_text())
    directory = Path(protocol['native_scene_bank'])
    ready = json.loads((directory / 'ready.json').read_text())
    assert ready['complete'] and ready['objects'] == protocol.get('scene_count', 101676)
    database = sqlite3.connect('file:' + str(directory / 'assets.sqlite') + '?mode=ro', uri=True)
    points = np.load(ready['visual_points'], mmap_mode='r')
    poses = np.load(directory / 'poses_xyzw.npy', mmap_mode='r')
    return database, points, poses


def load_scene_data(root, record):
    _, points, poses = bank(str(root))
    index = record['native_row']
    pose = np.asarray(poses[index], dtype=np.float64).copy()
    local = np.asarray(points[index], dtype=np.float64)[::2].copy()
    assert local.shape == (512, 3)
    world = local @ Rotation.from_quat(pose[3:]).as_matrix().T + pose[:3]
    grid = np.linspace(-.4, .4, 64)
    xx, yy = np.meshgrid(grid, grid)
    table = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)])
    order = np.argsort(np.linalg.norm(table - world.mean(0), axis=1), kind='stable')[:2048]
    assert np.isfinite(world).all() and np.isfinite(pose).all()
    return dict(points=world.astype(np.float32), environment=table[order].astype(np.float32),
                full_env=table.astype(np.float32), pose=pose.astype(np.float32))


@lru_cache(maxsize=4096)
def native_asset(root, asset_id):
    database, _, _ = bank(str(root))
    row = database.execute('SELECT payload FROM assets WHERE asset_id=?', (asset_id,)).fetchone()
    if row is None:
        raise ValueError('Asset outside frozen native whitelist: ' + asset_id)
    record = json.loads(row[0])
    for relative, expected in record['dependencies'].items():
        path = Path(record['native_cache']) / relative
        if digest(path) != expected:
            raise ValueError('Native payload changed: ' + str(path))
    evidence_path = Path(record.get('decomposition_evidence', str(Path(record['native_cache']) / 'decomposition_evidence' / (asset_id + '.json'))))
    if record.get('decomposition_evidence_sha256'):
        assert digest(evidence_path) == record['decomposition_evidence_sha256']
    evidence = json.loads(evidence_path.read_text())
    usd_relative = f'baked_usd/object/{asset_id}/{asset_id}.usd'
    assert evidence['passed'] and evidence['baked_sha256'] == record['dependencies'][usd_relative]
    record['expected_collision_pieces'] = int(evidence['hulls'])
    assert record['expected_collision_pieces'] > 0
    return record


def spawn_native_target(stage, path, source, pose, offset, collision, rigid):
    """Reference the verified single body, preserving conditioned collision meshes."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    asset_path = source['usd']
    original = Usd.Stage.Open(asset_path)
    if original is None:
        raise ValueError('Cannot open native USD: ' + asset_path)
    if abs(UsdGeom.GetStageMetersPerUnit(original) - 1.) > 1e-12:
        raise ValueError('Unexpected native USD length unit')
    bodies = [p for p in original.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if len(bodies) != 1:
        raise ValueError('Expected one native rigid body')
    body = bodies[0]
    matrix = np.asarray(UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    if not np.allclose(matrix, np.eye(4), atol=1e-9):
        raise ValueError('Native body frame is not the released object frame')
    prim = stage.DefinePrim(path, 'Xform')
    prim.GetReferences().AddReference(asset_path, body.GetPath())
    for child in Usd.PrimRange(prim):
        if child.IsInstance():
            child.SetInstanceable(False)
    transform = UsdGeom.Xformable(prim)
    transform.ClearXformOpOrder()
    transform.AddTranslateOp().Set(Gf.Vec3d(*(np.asarray(pose[:3]) + offset)))
    orientation_attr = prim.GetAttribute('xformOp:orient')
    use_double = not orientation_attr or str(orientation_attr.GetTypeName()) == 'quatd'
    precision = UsdGeom.XformOp.PrecisionDouble if use_double else UsdGeom.XformOp.PrecisionFloat
    quaternion = (Gf.Quatd(float(pose[6]), Gf.Vec3d(*map(float, pose[3:6]))) if use_double else
                  Gf.Quatf(float(pose[6]), Gf.Vec3f(*map(float, pose[3:6]))))
    transform.AddOrientOp(precision=precision).Set(quaternion)
    mass_api = UsdPhysics.MassAPI(prim)
    mass = float(mass_api.GetMassAttr().Get())
    com = np.asarray(mass_api.GetCenterOfMassAttr().Get(), dtype=float)
    diagonal = np.asarray(mass_api.GetDiagonalInertiaAttr().Get(), dtype=float)
    axes = mass_api.GetPrincipalAxesAttr().Get()
    orientation = Rotation.from_quat([*axes.GetImaginary(), axes.GetReal()]).as_matrix()
    inertia = orientation @ np.diag(diagonal) @ orientation.T
    assert mass > 0 and np.all(diagonal > 0) and np.isfinite(inertia).all()
    count = 0
    for child in Usd.PrimRange(prim):
        if child.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(child).GetCollisionEnabledAttr().Get():
            collision(child)
            count += 1
    if count != source['expected_collision_pieces']:
        raise ValueError('Enabled native collision shapes differ from decomposition evidence')
    # Only dynamics/controller settings are adapted to the reference experiment.
    # Mesh coordinates, scale, decomposition, mass, COM and inertia are preserved.
    rigid(prim)
    return dict(bodies=[dict(name=body.GetName(), mass=mass, com=com.tolist(), inertia=inertia.tolist())],
                native_usd=asset_path, native_body_path=str(body.GetPath()),
                collision_pieces=count, geometry_source='verified_baked_native_usd')
