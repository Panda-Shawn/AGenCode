"""Signed geometric clearance between different terminal finger assemblies."""
from itertools import combinations
import xml.etree.ElementTree as ET
import numpy as np

VERSION = 'allegro_terminal_spheres_gap_each_physics_tick_v1'
FINGERS = ('index', 'middle', 'ring', 'thumb')
PAIRS = tuple(combinations(range(4), 2))
PAIR_NAMES = tuple(FINGERS[a]+'-'+FINGERS[b] for a,b in PAIRS)


def terminal_geometry(urdf):
    """Read actual URDF shapes, including the collapsed fixed fingertip link.

    Each terminal assembly has a tiny distal-link sphere plus a larger pad sphere.
    Return their local centers in the surviving distal rigid-body frame.
    Fail closed if a future asset changes this representation.
    """
    from scipy.spatial.transform import Rotation
    tree=ET.parse(urdf).getroot()
    links={x.attrib['name']:x for x in tree.findall('link')}
    joints={x.attrib['name']:x for x in tree.findall('joint')}
    bodies=[];centers=[];radii=[]
    def xyz(element):
        return np.fromstring(element.attrib.get('xyz','0 0 0'),sep=' ') if element is not None else np.zeros(3)
    for end in (3,7,11,15):
        body=f'link_{end}.0';tip=body+'_tip';bodies.append(body)
        joint=joints[f'joint_{end}.0_tip']
        assert joint.attrib['type']=='fixed' and joint.find('parent').attrib['link']==body
        origin=joint.find('origin');translation=xyz(origin)
        rotation=Rotation.from_euler('xyz',np.fromstring(origin.attrib.get('rpy','0 0 0'),sep=' ')).as_matrix()
        local=[];sizes=[]
        for name in (body,tip):
            collisions=links[name].findall('collision');assert len(collisions)==1
            collision=collisions[0];sphere=collision.find('geometry/sphere')
            assert sphere is not None, 'Terminal geometry no longer consists of spheres'
            center=xyz(collision.find('origin'))
            if name==tip:center=translation+rotation@center
            local.append(center.tolist());sizes.append(float(sphere.attrib['radius']))
        centers.append(local);radii.append(sizes)
    return dict(body_names=bodies,centers=centers,radii=radii,pairs=[list(x) for x in PAIRS],pair_names=list(PAIR_NAMES))


def pair_gaps(centers,radii):
    """centers [...,4,2,3], radii [4,2]; positive gap, negative overlap."""
    c=np.asarray(centers);r=np.asarray(radii)
    return np.stack([np.min(np.linalg.norm(c[...,a,:,None,:]-c[...,b,None,:,:],axis=-1)
                           -r[a,:,None]-r[b,None,:],axis=(-2,-1)) for a,b in PAIRS],axis=-1)


class FingertipGapTracker:
    def __init__(self):
        self.samples=[];self.dt=None

    def update(self,gaps,dt):
        g=np.asarray(gaps,dtype=float)
        if g.ndim!=2 or g.shape[1]!=6 or not np.isfinite(g).all():
            raise ValueError('Expected finite [physics_ticks,6] terminal pair gaps')
        if not np.isfinite(dt) or dt<=0 or (self.dt is not None and abs(self.dt-dt)>1e-10):
            raise ValueError('Invalid or changing gap sampling interval')
        self.dt=float(dt);self.samples.append(g.copy())

    def metrics(self):
        if not self.samples:return None
        g=np.concatenate(self.samples);nearest=g.min(axis=1)
        after=(np.arange(len(g))+1)*self.dt>=1.0
        steady=nearest[after]
        pair_min=g.min(axis=0)
        return dict(version=VERSION,samples=len(g),duration_s=len(g)*self.dt,
                    min_m=float(nearest.min()),p05_m=float(np.percentile(nearest,5)),mean_min_m=float(nearest.mean()),
                    overlap_fraction=float(np.mean(nearest<0)),below_2mm_fraction=float(np.mean(nearest<.002)),
                    below_5mm_fraction=float(np.mean(nearest<.005)),
                    worst_pair=PAIR_NAMES[int(np.argmin(pair_min))],pair_min_m=dict(zip(PAIR_NAMES,map(float,pair_min))),
                    after_1s_samples=int(after.sum()),after_1s_min_m=float(steady.min()) if len(steady) else None,
                    after_1s_p05_m=float(np.percentile(steady,5)) if len(steady) else None)


def summarize_fingertip_gap(rows):
    valid=[r['fingertip_gap'] for r in rows if r.get('fingertip_gap') and r.get('metrics')
           and not r.get('policy_error') and not r.get('environment_error')]
    if not valid:return {}
    result=dict(fingertip_gap_version=VERSION,fingertip_gap_episodes=len(valid))
    for key in ('min_m','p05_m','mean_min_m','overlap_fraction','below_2mm_fraction','below_5mm_fraction','duration_s'):
        result['fingertip_gap_'+key]=float(np.mean([x[key] for x in valid]))
    result['fingertip_gap_global_min_m']=min(x['min_m'] for x in valid)
    steady=[x for x in valid if x['after_1s_samples']]
    result['fingertip_gap_after_1s_episodes']=len(steady)
    for key in ('after_1s_min_m','after_1s_p05_m'):
        result['fingertip_gap_'+key]=float(np.mean([x[key] for x in steady])) if steady else None
    return result
