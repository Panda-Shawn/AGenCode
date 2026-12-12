"""Exact rigid URDF mesh transforms; never merge convex collision pieces."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh


def origin(element):
    transform = np.eye(4)
    if element is not None:
        transform[:3, :3] = Rotation.from_euler('xyz', [float(x) for x in element.get('rpy', '0 0 0').split()]).as_matrix()
        transform[:3, 3] = [float(x) for x in element.get('xyz', '0 0 0').split()]
    return transform


def load_parts(urdf):
    urdf = Path(urdf)
    xml = ET.parse(urdf).getroot()
    links = {link.attrib['name']: link for link in xml.findall('link')}
    joints = xml.findall('joint')
    if any(j.get('type') != 'fixed' for j in joints):
        raise ValueError('Rigid-object asset has non-fixed joints: '+str(urdf))
    children = {j.find('child').get('link') for j in joints}
    roots = set(links)-children
    if len(roots) != 1:
        raise ValueError('Expected one rigid URDF root')
    transforms = {next(iter(roots)): np.eye(4)}
    pending = list(joints)
    while pending:
        progress = False
        for joint in list(pending):
            parent, child = joint.find('parent').get('link'), joint.find('child').get('link')
            if parent in transforms:
                transforms[child] = transforms[parent] @ origin(joint.find('origin'))
                pending.remove(joint); progress = True
        if not progress:
            raise ValueError('Disconnected/cyclic rigid URDF')
    parts = []
    for name, link in links.items():
        for index, collision in enumerate(link.findall('collision')):
            element = collision.find('geometry/mesh')
            if element is None:
                raise ValueError('Unsupported collision primitive in '+str(urdf))
            filename = element.attrib['filename']
            if filename.startswith('file://'):
                path = Path(filename[7:])
            elif filename.startswith('package://'):
                raise ValueError('Unresolved package URI: '+filename)
            else:
                path = (urdf.parent/filename).resolve()
            mesh = trimesh.load(path, force='mesh', process=False)
            if len(mesh.vertices)<4 or not len(mesh.faces):
                raise ValueError('Empty/degenerate collision piece: '+str(path))
            scale = np.array([float(x) for x in element.get('scale', '1 1 1').split()])
            if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale<=0):
                raise ValueError('Invalid collision mesh scale')
            vertices = np.asarray(mesh.vertices)*scale
            transform = transforms[name] @ origin(collision.find('origin'))
            vertices = vertices @ transform[:3,:3].T + transform[:3,3]
            if not np.isfinite(vertices).all():
                raise ValueError('Nonfinite collision vertices')
            parts.append(dict(vertices=vertices, faces=np.asarray(mesh.faces), source_path=str(path),
                              link=name, collision_index=index))
    if not parts:
        raise ValueError('No collision pieces in '+str(urdf))
    return parts, xml, transforms


def combined_inertial(xml, transforms):
    """Preserve supplied rigid mass/COM/inertia, transformed to the root frame."""
    bodies = []
    for link in xml.findall('link'):
        element = link.find('inertial')
        if element is None:
            continue
        mass = float(element.find('mass').get('value'))
        tensor = element.find('inertia').attrib
        inertia = np.array([[float(tensor['ixx']),float(tensor['ixy']),float(tensor['ixz'])],
                            [float(tensor['ixy']),float(tensor['iyy']),float(tensor['iyz'])],
                            [float(tensor['ixz']),float(tensor['iyz']),float(tensor['izz'])]])
        transform = transforms[link.get('name')] @ origin(element.find('origin'))
        inertia = transform[:3,:3] @ inertia @ transform[:3,:3].T
        if mass<=0 or not np.isfinite(inertia).all() or np.min(np.linalg.eigvalsh(inertia))<=0:
            raise ValueError('Invalid source inertial parameters')
        bodies.append((mass, transform[:3,3], inertia))
    if not bodies:
        raise ValueError('Missing source inertial parameters')
    mass = sum(item[0] for item in bodies)
    com = sum(m*c for m,c,i in bodies)/mass
    inertia = sum(i + m*((c-com)@(c-com)*np.eye(3)-np.outer(c-com,c-com)) for m,c,i in bodies)
    return mass, com, inertia
