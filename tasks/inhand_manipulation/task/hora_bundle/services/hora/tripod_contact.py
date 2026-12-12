"""Privileged pair-specific contact evidence; never exposed to policy observations."""
import numpy as np

VERSION = 'leap_sphere_pair_normal_force_v1'
FINGERS = ('index', 'thumb', 'middle', 'ring')
BODY_GROUPS = (('mcp_joint','pip','dip','fingertip'),
               ('thumb_temp_base','thumb_pip','thumb_dip','thumb_fingertip'),
               ('mcp_joint_2','pip_2','dip_2','fingertip_2'),
               ('mcp_joint_3','pip_3','dip_3','fingertip_3'))
ON_N = .02
OFF_N = .01
GRACE_S = 1.


def pair_normal_loads(contacts, sphere_body, finger_body_ids):
    """Sum compressive normal force for sphere/finger pairs only (units N)."""
    loads = np.zeros(4); distal = np.zeros(4); other = 0.
    lookup = {b: i for i, group in enumerate(finger_body_ids) for b in group}
    for c in contacts:
        a, b = int(c['body0']), int(c['body1'])
        if a != sphere_body and b != sphere_body:
            continue
        hand = b if a == sphere_body else a
        force = float(c['lambda'])
        if not np.isfinite(force):
            raise ValueError('Nonfinite pair normal force')
        force = max(0., force)
        if hand in lookup:
            i = lookup[hand]; loads[i] += force
            if hand == finger_body_ids[i][-1]: distal[i] += force
        else:
            other += force
    return loads, distal, other


class TripodContactTracker:
    def __init__(self):
        self.samples = []; self.dt = None

    def update(self, normal_loads, dt):
        f = np.asarray(normal_loads, dtype=float)
        if f.ndim != 2 or f.shape[1] != 4 or not np.isfinite(f).all() or (f < 0).any():
            raise ValueError('Expected nonnegative finite [ticks,4] pair forces')
        if not np.isfinite(dt) or dt <= 0 or (self.dt is not None and abs(dt-self.dt)>1e-10):
            raise ValueError('Invalid contact sample interval')
        self.dt = float(dt); self.samples.append(f.copy())

    def metrics(self):
        if not self.samples: return None
        f = np.concatenate(self.samples); active = np.zeros(4, bool); contacts=[]
        for row in f:
            active = np.where(active, row >= OFF_N, row >= ON_N)
            contacts.append(active.copy())
        c = np.array(contacts); count=c.sum(1)
        start=min(len(c), int(np.ceil(GRACE_S/self.dt)))
        post=c[start:]; counts=count[start:]
        # Only count four->three->four: one finger unloads >=0.1s while the
        # other three stay loaded, then all four persist >=0.05s. Never trust
        # a policy's self-reported support/swing labels.
        stable=max(1,int(np.ceil(.05/self.dt))); release=max(1,int(np.ceil(.1/self.dt)))
        armed=False; all_ticks=0; swing=None; unloaded=0; reseat=0; cycles=np.zeros(4,int)
        for row in post:
            n=int(row.sum())
            if swing is None:
                if n==4:
                    all_ticks+=1
                    if all_ticks>=stable: armed=True
                elif n==3 and armed:
                    swing=int(np.flatnonzero(~row)[0]);unloaded=1;reseat=0;all_ticks=0
                else:
                    all_ticks=0;armed=False
            else:
                if not np.delete(row,swing).all():
                    swing=None;armed=False;all_ticks=0
                elif not row[swing]:
                    unloaded+=1;reseat=0
                else:
                    reseat+=1
                    if reseat>=stable:
                        if unloaded>=release:cycles[swing]+=1
                        swing=None;armed=True;all_ticks=stable
        shortage=0;longest=0
        for n in counts:
            shortage=shortage+1 if n<3 else 0;longest=max(longest,shortage)
        ratio=float(np.mean(counts>=3)) if len(counts) else 0.
        return dict(version=VERSION,finger_order=list(FINGERS),samples=len(f),duration_s=len(f)*self.dt,
                    contact_on_n=ON_N,contact_off_n=OFF_N,acquisition_grace_s=GRACE_S,
                    normal_force_mean_n=f.mean(0).tolist(),normal_force_peak_n=f.max(0).tolist(),
                    contact_duty_after_grace=post.mean(0).tolist() if len(post) else [0.]*4,
                    three_contact_fraction=ratio,four_contact_fraction=float(np.mean(counts==4)) if len(counts) else 0.,
                    longest_support_shortage_s=longest*self.dt,verified_handoffs=int(cycles.sum()),
                    handoffs_per_finger=cycles.tolist(),
                    support_and_gait_pass=bool(ratio>=.95 and cycles.sum()>=1),
                    criterion='after 1s: >=3 real finger contacts for >=95% ticks AND >=1 four-three-four handoff')


def summarize_tripod_contact(rows):
    valid=[r for r in rows if r.get('tripod_contact') and r.get('metrics') and not r.get('policy_error') and not r.get('environment_error')]
    if not valid:return {}
    values=[r['tripod_contact'] for r in valid]
    return dict(tripod_contact_version=VERSION,tripod_contact_episodes=len(valid),
                tripod_three_contact_fraction=float(np.mean([v['three_contact_fraction'] for v in values])),
                tripod_four_contact_fraction=float(np.mean([v['four_contact_fraction'] for v in values])),
                tripod_verified_handoffs=float(np.mean([v['verified_handoffs'] for v in values])),
                tripod_support_gait_rate=float(np.mean([v['support_and_gait_pass'] for v in values])),
                tripod_rotation_support_rate=float(np.mean([r['success'] and r['tripod_contact']['support_and_gait_pass'] for r in valid])),
                tripod_contact_duty_by_finger=np.mean([v['contact_duty_after_grace'] for v in values],axis=0).tolist())
