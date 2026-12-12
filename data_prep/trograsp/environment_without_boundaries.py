"""Remove only verified procedural boundary blocks from TRO scene clouds.

The dataset stores either 2000 floor samples or five 800-point planar blocks,
followed by 512 samples per clutter object. Validate the structure before using
the layout. Never crop by height: a tall object must remain an obstacle.
"""
import numpy as np

VERSION = 'original_floor_clutter_without_boundaries_v1'


def remove_stored_boundaries(full_env, clutter_count, raw_count=None):
    """Handle both ordered raw clouds and shuffled 4096-point Zarr samples.

    Raw point count identifies the source generator's layout. For shuffled
    samples require all four exact, axis-aligned boundary planes and their
    floor-edge locations. Never infer walls from height or crop whole ranges.
    Ambiguous layouts fail closed instead of silently deleting scene geometry.
    """
    points = np.asarray(full_env)
    raw_count = len(points) if raw_count is None else int(raw_count)
    if raw_count == len(points):
        return remove_boundaries(points, clutter_count)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('Invalid stored scene cloud')
    if raw_count <= len(points) or len(points) != 4096:
        raise ValueError('Unexpected source subsampling layout')
    prefix = raw_count - 512 * clutter_count
    if prefix == 2000:
        return points.copy(), dict(kind='tabletop', removed=0,
            source_subsampled=True, floor_points=int(np.sum(points[:, 2] == 0)), planes=[])
    if prefix != 4000:
        raise ValueError('Unknown raw structural point count: %s' % prefix)
    floor = points[points[:, 2] == 0]
    if len(floor) < 32:
        raise ValueError('Insufficient floor evidence')
    planes = []
    mask = np.zeros(len(points), dtype=bool)
    for axis in range(3):
        values, counts = np.unique(points[:, axis], return_counts=True)
        for value, count in zip(values[counts >= 64], counts[counts >= 64]):
            if axis == 2 and abs(value) < 1e-7:
                continue
            block = points[points[:, axis] == value]
            if axis == 2:
                valid = value > .02
            else:
                valid = (abs(value) >= .02 and np.ptp(block[:, 2]) > .02 and
                    min(abs(value-floor[:, axis].min()), abs(value-floor[:, axis].max())) < max(.02, .04*np.ptp(floor[:, axis])))
            if not valid:
                raise ValueError('Ambiguous repeated coordinate; refusing boundary removal')
            planes.append(dict(axis=axis, coordinate_m=float(value), count=int(count)))
            mask |= points[:, axis] == value
    axes = sorted(p['axis'] for p in planes)
    if axes == [0, 0, 1, 2]:
        kind = 'shelf_like'
    elif axes == [0, 0, 1, 1]:
        kind = 'box_like'
    else:
        raise ValueError('Incomplete or ambiguous stored boundary planes: %s' % axes)
    x_values = sorted(p['coordinate_m'] for p in planes if p['axis'] == 0)
    if abs(sum(x_values)) > 1e-7:
        raise ValueError('Boundary sides are not symmetric around the source floor')
    if kind == 'shelf_like':
        ceiling = next(p['coordinate_m'] for p in planes if p['axis'] == 2)
        for plane in planes:
            if plane['axis'] == 2:
                continue
            heights = points[points[:, plane['axis']] == plane['coordinate_m'], 2]
            if abs(heights.max()-ceiling) > .02 or heights.min() > .02:
                raise ValueError('Ceiling and side-wall heights disagree')
    else:
        y_values = sorted(p['coordinate_m'] for p in planes if p['axis'] == 1)
        if abs(sum(y_values)) > 1e-7:
            raise ValueError('Boundary sides are not symmetric')
    clean = points[~mask].copy()
    if len(clean) < 32 or not np.any(clean[:, 2] == 0):
        raise ValueError('Boundary removal lost floor')
    return clean, dict(kind=kind, removed=int(mask.sum()), source_subsampled=True,
        retained_points=len(clean), floor_points=int(np.sum(clean[:, 2] == 0)), planes=planes)


def remove_boundaries(full_env, clutter_count):
    points = np.asarray(full_env)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('Invalid scene point cloud')
    prefix = len(points) - 512 * clutter_count
    if prefix == 2000:
        if not np.all(np.abs(points[:prefix, 2]) < 1e-7):
            raise ValueError('Expected 2000-point floor block')
        return points.copy(), dict(kind='tabletop', removed=0, floor_points=2000,
                                   retained_clutter_points=512*clutter_count, planes=[])
    if prefix != 4000 or not np.all(np.abs(points[:800, 2]) < 1e-7):
        raise ValueError(f'Unrecognized structural layout: prefix={prefix}')
    planes=[]
    for start in range(800,4000,800):
        block=points[start:start+800]
        axes=np.flatnonzero(np.ptp(block,axis=0)<1e-7)
        if len(axes)!=1:
            raise ValueError(f'Boundary block at {start} is not planar')
        axis=int(axes[0]);coordinate=float(block[0,axis])
        if axis==2 and coordinate<=.02:
            raise ValueError('Unrecognized horizontal boundary; preserve floor')
        if axis!=2:
            if abs(coordinate)<.02 or np.ptp(block[:,2])<.02:
                raise ValueError('Unrecognized vertical boundary')
            floor_range=points[:800,axis]
            if min(abs(coordinate-float(floor_range.min())),abs(coordinate-float(floor_range.max())))>.02:
                raise ValueError('Vertical plane is not a floor boundary')
        planes.append(dict(axis=axis,coordinate_m=coordinate,start=start,count=800))
    axes=sorted(p['axis'] for p in planes)
    if axes==[0,0,1,2]:kind='shelf_like'
    elif axes==[0,0,1,1]:kind='box_like'
    else:raise ValueError(f'Unknown boundary pattern: {axes}')
    clean=np.concatenate((points[:800],points[4000:]),axis=0)
    assert np.array_equal(clean[800:],points[4000:])
    return clean,dict(kind=kind,removed=3200,floor_points=800,
                      retained_clutter_points=512*clutter_count,planes=planes)


def adapt_prompt(text, protocol=None):
    text=text.replace('Static environment_points still use the original scene point cloud, unchanged from the prior protocol; they are not guaranteed to describe hull-filled cavities or missing scene walls exactly.',
        'Static environment_points are recomputed from the original floor and clutter samples after removing the verified procedural top/side/back boundary planes. Original clutter samples are preserved, so their visual-mesh versus convex-hull approximation remains; no shelf or box walls are present.')
    text=text+'''\nUSER-REQUESTED ENVIRONMENT CHANGE: all verified procedural top boards, side walls and back walls have been removed from EVERY development/test environment cloud. Only the original floor samples and original clutter-object samples remain. Surrounding physical objects and the table remain collidable and visible. This is not a height crop: tall clutter objects are preserved. Target clouds, object poses, hand kinematics, finger grouping, wide opposed finger initialization, action limits, gravity timing and success thresholds are unchanged.
The 2048 policy environment points, the full environment cloud used for path-collision checks, and the highest-point calculation used for wrist initialization ALL use the cleaned environment. The wrist still starts .25m above the highest remaining target/clutter/floor point; it is no longer placed above a missing ceiling. Do not treat a now-removed ceiling or wall as a planning constraint. Table and clutter proximity violations still count, using the unchanged numerical thresholds. Initial wrist height varies by actual remaining geometry.
This is a NEW FROM-SCRATCH run with no grasp demonstrations, no DexBin reference, no eigen templates, and no previous policies/designs/development feedback. Retain the required thumb-versus-four functional grouping and all26 physical control coordinates. Only this run's cleaned-environment development feedback may guide updates. Held-out test geometry and results remain inaccessible.\n'''
    protocol=protocol or {}
    if protocol.get('template_condition')=='wuji_eigen_and_groups_v1':
        text=text.replace('no DexBin reference, no eigen templates, and no previous policies/designs/development feedback. Retain the required thumb-versus-four functional grouping and all26 physical control coordinates.',
            'no DexBin reference or previous policies/designs/development feedback. The explicitly supplied Eigen basis and A/B grouping are optional equal-status templates; retain all26 physical control coordinates. No grouping is mandatory.')
    if protocol.get('retarget_reference_condition')=='xhand_iter004_to_wuji_v1':
        text=text.replace('no DexBin reference, no eigen templates, and no previous policies/designs/development feedback.',
            'no DexBin reference or eigen templates. The explicitly supplied frozen XHand iter004 and its robot interface/URDF are the ONLY reference-policy exception; no previous Wuji policies or old development feedback are supplied.')
    if protocol.get('backend')=='isaacsim':
        start='This is a NEW FROM-SCRATCH run with no grasp demonstrations,'
        if start in text:
            text=text[:text.index(start)]+'''This is a NEW FROM-SCRATCH remote XHand run. The arm's existing demonstration and grouping settings are unchanged, as specified above. Do not use any previous policy/design/feedback. Only this run's cleaned-environment development feedback may guide updates. Held-out data/results remain inaccessible.\n'''
    return text
