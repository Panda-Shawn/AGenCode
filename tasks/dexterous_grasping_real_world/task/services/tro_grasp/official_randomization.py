"""Deterministic official-scene domain randomization, independent of policy and batch order.

This module is operator infrastructure. Its sampled latent parameters never enter obs.
Only the hand initial configuration changes; target/clutter poses and point clouds remain
consistent with the source scene. PD gains are not randomized.
"""
import hashlib
import json
import math
import numpy as np

VERSION = 'official_randomization_v1'
PULSE_START_WINDOWS = ((135, 145), (160, 170))  # inclusive start-step ranges
PULSE_DURATION_STEPS = 4


def _range(settings, key, default):
    value = settings.get(key, default)
    if len(value) != 2 or not np.isfinite(value).all() or value[0] > value[1]:
        raise ValueError('Invalid randomization range: ' + key)
    return tuple(float(x) for x in value)


def parameters(protocol, split, sample_id):
    """Same seed/split/sample_id gives identical parameters in every worker/root/slot."""
    settings = protocol.get('official_randomization', {})
    enabled = bool(settings.get('enabled', False))
    if split not in ('train', 'test'):
        raise ValueError('Randomization split must be train or test')
    seed_key = 'randomization_test_seed' if split == 'test' else 'randomization_seed'
    if enabled and seed_key not in protocol:
        raise ValueError('Missing ' + seed_key)
    seed = int(protocol.get(seed_key, 0))
    # Official padding records duplicate a source scene under a _padding alias.
    canonical_id = str(sample_id)
    if split == 'train' and canonical_id.endswith('_padding'):
        canonical_id = canonical_id[:-len('_padding')]
    identity = dict(version=VERSION, seed=seed, split=split, sample_id=canonical_id)
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    # Explicit PCG64 keeps NumPy's default-generator choice out of the protocol.
    rng = np.random.Generator(np.random.PCG64(int(digest[:16], 16)))
    result = dict(**identity, enabled=enabled, mass_scale=1., friction_scale=1.,
                  initial_wrist_translation_m=[0., 0., 0.], initial_world_z_yaw_rad=0.,
                  disturbances_enabled=False, pulses=[], pd_randomized=False)
    if enabled:
        mass_range = _range(settings, 'mass_scale_range', (.8, 1.2))
        friction_range = _range(settings, 'friction_scale_range', (.7, 1.3))
        if mass_range[0] <= 0 or friction_range[0] < 0:
            raise ValueError('Mass must be positive and friction nonnegative')
        result['mass_scale'] = float(rng.uniform(*mass_range))
        result['friction_scale'] = float(rng.uniform(*friction_range))
        xy = float(settings.get('initial_wrist_xy_m', .005))
        zmax = float(settings.get('initial_wrist_z_up_m', .005))
        yaw = float(settings.get('initial_world_z_yaw_deg', 5.))
        if not np.isfinite([xy, zmax, yaw]).all() or min(xy, zmax, yaw) < 0:
            raise ValueError('Initial perturbation magnitudes must be finite and nonnegative')
        result['initial_wrist_translation_m'] = [float(rng.uniform(-xy, xy)), float(rng.uniform(-xy, xy)), float(rng.uniform(0, zmax))]
        result['initial_world_z_yaw_rad'] = float(np.deg2rad(rng.uniform(-yaw, yaw)))
        result['disturbances_enabled'] = bool(settings.get('disturbances_enabled', True))
        amplitude = _range(settings, 'horizontal_acceleration_g_range', (.15, .30))
        vertical = _range(settings, 'vertical_acceleration_g_range', (-.05, .05))
        if amplitude[0] < 0:
            raise ValueError('Horizontal acceleration amplitude must be nonnegative')
        if result['disturbances_enabled']:
            for first, last in PULSE_START_WINDOWS:
                start = int(rng.integers(first, last+1))
                stop = start + PULSE_DURATION_STEPS
                angle = float(rng.uniform(-np.pi, np.pi))
                radius = float(rng.uniform(*amplitude)) * 9.81
                a = [radius * math.cos(angle), radius * math.sin(angle), float(rng.uniform(*vertical))*9.81]
                result['pulses'].append(dict(start_step=start, stop_step=stop, acceleration_world_m_s2=a))
    result['parameters_sha256'] = hashlib.sha256(json.dumps(result, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return result


def acceleration_schedule(sampled, steps):
    result = np.zeros((int(steps), 3), dtype=float)
    if sampled['enabled'] and sampled['disturbances_enabled']:
        for pulse in sampled['pulses']:
            start, stop = pulse['start_step'], pulse['stop_step']
            result[max(0, start):min(int(steps), stop)] += pulse['acceleration_world_m_s2']
    return result


def parameter_bank_digest(samples):
    """Order-independent digest for a paired batch; repeated scenes retain multiplicity."""
    ordered=sorted(samples,key=lambda row:(row['sample_id'],row['parameters_sha256']))
    return hashlib.sha256(json.dumps(ordered,sort_keys=True,separators=(',', ':')).encode()).hexdigest()
