"""Scene-keyed randomization draw for the reachable xArm reset."""
import hashlib
import json

import numpy as np
from .official_randomization import parameters as original_parameters

VERSION = 'xarm_joint_reset_v1'

def parameters(protocol, split, sample_id):
    # Retain the original mass/friction/force bank exactly. Joint noise has an
    # independent RNG stream, so changing its dimension cannot shift FD draws.
    draw = original_parameters(protocol, split, sample_id)
    draw['initial_wrist_translation_m'] = [0., 0., 0.]
    draw['initial_world_z_yaw_rad'] = 0.
    seed = protocol['randomization_seed' if split == 'train' else 'randomization_test_seed']
    identity = json.dumps([VERSION, int(seed), split, str(sample_id)], separators=(',', ':'))
    rng = np.random.Generator(np.random.PCG64(int(hashlib.sha256(identity.encode()).hexdigest()[:16],16)))
    draw['reset_version'] = VERSION
    draw['arm_joint_uniform'] = rng.uniform(-1., 1., 7).tolist() if draw['enabled'] else [0.]*7
    # This digest describes sampled parameters, not the configuration-dependent
    # bounded joint offset, which is separately captured in reset_audit.
    draw.pop('parameters_sha256', None)
    draw['parameters_sha256'] = hashlib.sha256(json.dumps(draw,sort_keys=True,separators=(',', ':')).encode()).hexdigest()
    return draw
