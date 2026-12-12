"""Versioned auxiliary completion criteria; continuous physics metrics unchanged."""
from copy import deepcopy
V1='hora_negative_z_full_episode_band_v1'
V2='hora_negative_z_full_episode_band_v2'
V2_AXIS='hora_world_axis_full_episode_band_v2'


def apply_success_criterion(rows, version=V1):
    if version not in (V1,V2,V2_AXIS):raise ValueError('Unknown auxiliary success version: '+str(version))
    for row in rows:
        c=row.get('completion')
        if not c:continue
        original=row.get('completion_v1',c)
        if version in (V2,V2_AXIS):
            row.setdefault('completion_v1',deepcopy(original))
            row.setdefault('success_v1',bool(row.get('success',False)))
        c=deepcopy(original)
        lo,hi,reverse=(.08,1.5,.35) if version in (V2,V2_AXIS) else (.5,1.5,.1)
        complete=(c['steps']>=399 and not c['fell'] and lo-1e-5<=c['mean_target_axis_speed_rad_s']<=hi+1e-5
                  and c['reverse_angle_rad']<=reverse*c['forward_angle_rad']+1e-5)
        c.update(criterion=version,task_complete=bool(complete))
        c['settings']=dict(c.get('settings',{}),min_speed_rad_s=lo,max_speed_rad_s=hi,max_reverse_ratio=reverse,criterion_version=version)
        # These historical trajectory diagnostics use a different band and are
        # deliberately not relabeled or recomputed from unavailable time series.
        c['speed_band_diagnostic_range_rad_s']=[.5,1.5]
        row['completion']=c
        row['success']=bool(complete and not row.get('policy_error') and not row.get('environment_error'))
    return rows


def v2_prompt(text):
    text=text.replace('(.5..1.5 rad/s)','(.08..1.5 rad/s)')
    text=text.replace('The original auxiliary success flag is unchanged.', 'Auxiliary success uses the user-approved v2 thresholds below.')
    text=text.replace('The original auxiliary success flag stays.', 'Auxiliary success uses v2 as defined below.')
    text=text.replace('original auxiliary success and hidden-test boundary are unchanged.', 'auxiliary success is v2; the hidden-test boundary is unchanged.')
    text=text.replace('no scalar reward weights\nor new binary success threshold are introduced.', 'no scalar reward weights are introduced; auxiliary success uses v2 below.')
    marker='## Auxiliary success v2: user-approved numeric threshold revision'
    if marker not in text:
        text+='''\n\n## Auxiliary success v2: user-approved numeric threshold revision
Report the auxiliary success rate explicitly as v2. Keep the SAME conjunction:
complete all399 policy steps (400 native intervals including reset), never drop
(center height below .6m), mean signed world-negative-Z speed in [0.08,1.5] rad/s,
and reverse cumulative target-axis angle <=35% of forward cumulative angle.
Only the old speed lower bound .5 -> .08 and reverse ratio .10 -> .35 change.
This is a retrospective user-calibrated diagnostic, not an official HORA success
criterion or evidence of a policy improvement. Preserve v1 for reproducibility.
Continuous rotr/TTF/objvel/contact-force/torque metrics retain their definitions.
Speed-band occupancy and longest-band duration remain explicitly labeled as
legacy [0.5,1.5] rad/s trajectory diagnostics, not the v2 binary criterion.
Use the same frozen v2 thresholds for all candidates; never tune the thresholds
per checkpoint or using held-out outcomes. Test outcomes remain inaccessible.
'''
    return text
