"""Object and clutter collision assets for prepared scenes (used by data_prep/trograsp)."""
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

PROJECT=Path(__file__).resolve().parents[2]
CACHE=PROJECT/'runtime/tro_grasp/clutter_assets_v1/object_urdf'
SOURCE=Path(os.environ.get('TRO_OBJECT_URDF','data/object_urdf'))

def prepare_asset(task):
    root,oid,short=task;root=Path(root)
    dest=root/'operator_data/assets'/short
    if (dest/'audit.json').exists():
        previous=json.loads((dest/'audit.json').read_text())
        if previous.get('collision_vertices',100000)<256:return previous
    source=CACHE/(oid+'.urdf')
    if not source.exists():source=SOURCE/(oid+'.urdf')
    if not source.exists():raise FileNotFoundError('Missing original mesh asset '+oid)
    tree=ET.parse(source);xml=tree.getroot();dest.mkdir(parents=True,exist_ok=True)
    # Preserve original visual geometry. PhysX uses a convex approximation for
    # rigid mesh collisions; precompute its hull to avoid huge source-mesh cooks.
    import trimesh
    visual=xml.find('.//visual/geometry/mesh')
    collision=xml.find('.//collision/geometry/mesh')
    if visual is None or collision is None:raise ValueError('Asset has no mesh geometry: '+oid)
    raw=(source.parent/visual.attrib['filename']).resolve()
    if not raw.is_file():raise FileNotFoundError(str(raw))
    mesh=trimesh.load(raw,force='mesh')
    if not np.isfinite(mesh.vertices).all() or len(mesh.vertices)<4:raise ValueError('Invalid mesh: '+oid)
    hull=mesh.convex_hull
    if hull.volume<=1e-12:raise ValueError('Degenerate collision hull: '+oid)
    original_hull_vertices=len(hull.vertices)
    if original_hull_vertices>=256:
        # Conservative bounded approximation, rather than an inscribed vertex
        # subsample which could let the hand penetrate the displayed surface.
        # 128 supporting planes yield at most 252 vertices in general position.
        from scipy.spatial import HalfspaceIntersection, ConvexHull
        k=np.arange(61,dtype=float);z=(k+.5)/61.;angle=k*np.pi*(3-np.sqrt(5))
        directions=np.column_stack((np.sqrt(1-z*z)*np.cos(angle),np.sqrt(1-z*z)*np.sin(angle),z))
        directions=np.concatenate((directions,-directions,np.eye(3),-np.eye(3)))
        vertices=np.asarray(hull.vertices);support=np.full(len(directions),-np.inf)
        for begin in range(0,len(vertices),4096):
            support=np.maximum(support,np.max(vertices[begin:begin+4096]@directions.T,axis=0))
        planes=np.column_stack((directions,-support-1e-6))
        corners=HalfspaceIntersection(planes,vertices.mean(0)).intersections
        boundary=ConvexHull(corners)
        hull=trimesh.Trimesh(vertices=corners,faces=boundary.simplices,process=True).convex_hull
        if len(hull.vertices)>=256:raise ValueError('PhysX vertex budget exceeded: '+oid)
    hull.export(dest/'collision.obj')
    visual.attrib['filename']=str(raw)
    collision.attrib['filename']='collision.obj'
    xml.attrib['name']=short
    tree.write(dest/'asset.urdf',encoding='unicode',xml_declaration=True)
    audit=dict(object_id=oid,asset_id=short,source=str(source),visual=str(raw),
        collision='convex hull; if >=256 vertices, conservative 128-support-plane outer approximation',
        original_hull_vertices=original_hull_vertices,
        original_vertices=len(mesh.vertices),collision_vertices=len(hull.vertices),volume=float(hull.volume))
    (dest/'audit.json').write_text(json.dumps(audit,indent=2))
    return audit
