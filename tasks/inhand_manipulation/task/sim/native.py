"""Bundle simulator access. Official = unmodified HingeNative. Fast = same source with the 256 cap lifted + torch stepping."""
import isaacgym  # noqa: F401  (must precede torch)
import json, os, sys, types
from pathlib import Path
import numpy as np
import torch

B = Path(os.environ['IH_B']); W = Path(os.environ['IH_W'])
if str(B) not in sys.path: sys.path.insert(0, str(B))


def fixture(name):
    """'<dir>' or '<dir>@<axis>': an axis lane of a multi-axis fixture (same physics, own setup file: the official class reads target_axis from it)."""
    base, _, ax = name.partition('@')
    fx = json.loads((W / 'env/fixtures' / base / 'fixture.json').read_text())
    for k in ('setup', 'split_path', 'hand_urdf'):  # repository-relative paths
        if isinstance(fx.get(k), str):
            fx[k] = fx[k].replace('${IH_B}', str(B)).replace('${FIXTURE}', str(W / 'env/fixtures' / base))
    if ax:
        p = W / 'env/fixtures' / base / ('setup_%s.json' % ax); fx.update(name=name, setup=str(p), target_axis=json.loads(p.read_text())['target_axis'])
    return fx


def _flags(fx, scene, official):
    return dict(scene, hinge_setup=fx['setup'],
                measure_lateral_force=bool(official and fx['measure_lateral_force']),
                measure_fingertip_gap=bool(official and fx['measure_fingertip_gap']),
                measure_tripod_contacts=bool(official and fx['measure_tripod_contacts']),
                tensor_pipeline=fx['tensor_pipeline'] if official else 'gpu')


def scenes_split(fx, split, layouts, official=True):
    from services.hora.grasp_split import scenes
    return [_flags(fx, s, official) for s in scenes(json.loads(Path(fx['split_path']).read_text()), split, layouts)]


def scenes_seeds(fx, seeds, official=False):
    return [_flags(fx, dict(layout=int(i), grasp_index=0, seed=int(s)), official) for i, s in enumerate(seeds)]


def _patched_module(tag, extra=None):
    """bundle hinge_native source with the active sim/sim_overrides.py setting (+ optional extra text substitution) as a module."""
    from sim import sim_overrides as SO
    import services.hora  # noqa: F401
    path = B / 'services/hora/hinge_native.py'; src = SO.patch(path.read_text())
    if extra: src = extra(src)
    mod = types.ModuleType('services.hora.hinge_native_' + tag); mod.__file__ = str(path); mod.__package__ = 'services.hora'
    exec(compile(src, str(path), 'exec'), mod.__dict__)
    return mod


_OFF = None
def official_cls():
    """PRIM_SIM unset / 'orig': the UNMODIFIED bundle class (original protocol).  Otherwise the same source with the override setting."""
    global _OFF
    from sim import sim_overrides as SO
    if not SO.active():
        from services.hora.hinge_native import HingeNative
        return HingeNative
    if _OFF is None:
        _OFF = _patched_module('off_' + SO.name()).HingeNative
        print(f'SIM OVERRIDES {SO.name()} {SO.active()}', file=sys.stderr, flush=True)
    return _OFF


_FAST = None
def fast_cls():
    global _FAST
    if _FAST: return _FAST
    from sim import sim_overrides as SO
    old = "if not 1 <= n <= 256: raise ValueError('Batch must contain 1..256 scenes')"

    def lift(src):
        assert src.count(old) == 1
        return src.replace(old, "assert n >= 1")
    mod = _patched_module('fast_' + SO.name(), lift)
    if SO.active(): print(f'SIM OVERRIDES {SO.name()} {SO.active()} (fast)', file=sys.stderr, flush=True)

    class FastNative(mod.HingeNative):
        def __init__(self, scenes):
            super().__init__(scenes)
            self.done_t = self.env.reset_buf.bool().clone()

        def step_t(self, actions):
            e = self.env; e.stream_step += 1
            if e.stream_step >= 400: raise RuntimeError('Native horizon exceeded')
            with torch.inference_mode():
                a = actions.clone(); a[self.done_t] = 0
                _, _, done, _ = e.step(a)
                self.done_t |= done.bool()

        def reset_all(self):
            e = self.env
            with torch.inference_mode():
                e.recording = False; e.reset_buf[:] = 1; e.stream_step = 0
                self.obs = e.reset(); e.recording = True
                self.done_t = e.reset_buf.bool().clone()
    _FAST = FastNative
    return _FAST


class Priv:
    """Privileged observation view over the task tensors (same for official and fast instances)."""
    def __init__(self, native):
        e = self.e = native.env; g = e.gym; env0 = e.envs[0]; hand = g.find_actor_handle(env0, 'hand')
        self.n = native.n; self.dt = native.dt; self.device = e.device
        self.body_names = g.get_actor_rigid_body_names(env0, hand); self.dof_names = list(native.names)
        self.rotor_body = e.rotor_body; self.nb = len(self.body_names)
        base = (native.setup.get('hand_base_pose') or {}).get('position', [0, 0, .5])
        self.origin = (e.root_state_tensor[e.hand_indices, :3] - torch.tensor(base, device=e.device)).clone()
        self.lower = e.allegro_hand_dof_lower_limits; self.upper = e.allegro_hand_dof_upper_limits
        self.mass = e.scene_masses.float(); self.mu = e.priv_info_buf[:, 5].clone()
        self.kp = e.p_gain; self.kd = e.d_gain

    def obs(self):
        e = self.e; rb = e.rigid_body_states
        return dict(q=e.allegro_hand_dof_pos, qd=e.dof_vel_finite_diff, tgt=e.cur_targets,
                    obj_pos=e.object_pos, obj_quat=e.object_rot, obj_linvel=e.object_linvel, obj_angvel=e.object_angvel,
                    link_pos=rb[:, :self.nb, :3] - self.origin[:, None], link_quat=rb[:, :self.nb, 3:7],
                    cforce=e.contact_forces[:, :self.nb], obj_cforce=e.contact_forces[:, self.rotor_body],
                    torque=e.torques)
