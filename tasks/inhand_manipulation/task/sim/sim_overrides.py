"""The one place for simulator overrides (unphysical simulator settings that matter for the task, starting with the joint torque
limit).  Select with env var PRIM_SIM=<name>; default 'orig' = the ORIGINAL PROTOCOL (unmodified bundle HingeNative, used for
every reported number).  Every other setting is ONE set of values for
all shapes, sizes and directions.  sim/native.py applies the active setting to BOTH classes (official: 256-scene cap kept; fast) by
text substitution of the bundle source services/hora/hinge_native.py (the bundle stays read-only).  Child processes inherit
PRIM_SIM; run dirs of a non-orig setting must carry its name (check_out).

Original values (bundle services/hora/hinge_native.py; same in third_party/DexNDM-Code/RL/hora/tasks/leap_hand_hora.py:1255/:3724):
  :158  props['effort']=.5                         DOF max effort of all 16 Allegro joints, N*m
  :257  torch.clip(kp*(q*-q) - kd*qd, -.5, .5)      PD torque clipped to +-0.5 N*m at every 120 Hz physics step
  yaml runtime/hora/repo/configs/task/AllegroHandHora.yaml: dt 1/120, substeps 1, TGS 8 pos / 0 vel iterations, contact_offset 2 mm,
  rest_offset 0, max_depenetration_velocity 1000 m/s, kp U[2.9, 3.1] N*m/rad, kd U[.09, .11] N*m*s/rad; dof friction .01, armature .001."""
import os

SETTINGS = {
    'orig': {},
    'e07': {'effort': 0.7},     # Allegro v4 rated joint torque ~0.7 N*m; candidate
    'e10': {'effort': 1.0},     # sensitivity point only (above the hardware rating); NOT a candidate
    # solver-fidelity sensitivity (adopt only if more physical AND helpful); substeps > 1 is incompatible with the official
    # measure_lateral_force assertion (hinge_native.py:312) -> not offered
    'v1': {'hydra': ['task.sim.physx.num_velocity_iterations=1']},
    'dv10': {'hydra': ['task.sim.physx.max_depenetration_velocity=10.0']},
}


def name():
    n = os.environ.get('PRIM_SIM') or 'orig'
    if n not in SETTINGS: raise ValueError(f'unknown PRIM_SIM={n!r}; known {sorted(SETTINGS)}')
    return n


def active():
    return SETTINGS[name()]


def torque_limit():
    return float(active().get('effort', 0.5))


def check_out(path):
    """Refuse to write a non-orig run into a directory whose name does not say which setting it is."""
    n = name()
    if n != 'orig' and n not in str(path): raise SystemExit(f'PRIM_SIM={n}: output path {path} must contain {n!r}')


def patch(src, s=None):
    s = active() if s is None else s
    if 'effort' in s:
        e = repr(float(s['effort']))
        for old, new in (("props['effort']=.5;", f"props['effort']={e};"),
                         ("-self.d_gain*vel,-.5,.5)", f"-self.d_gain*vel,-{e},{e})")):
            assert src.count(old) == 1, old
            src = src.replace(old, new)
    if s.get('hydra'):          # extra hydra overrides of the task yaml, e.g. ['task.sim.substeps=2']
        old = "'task.env.randomization.randomizeScaleList=[0.8]']"
        assert src.count(old) == 1, old
        src = src.replace(old, "'task.env.randomization.randomizeScaleList=[0.8]'," + ','.join(repr(x) for x in s['hydra']) + ']')
    return src
