"""Search-side rollout on the fast env: one episode for every env, torch end to end."""
import os
import torch
from sim import native as N
from sim.track import BatchTracker


def rollout(env, priv, fx, ctrl, hook=None):
    bt = BatchTracker(priv, fx['axes'] if 'axes' in fx else fx['target_axis'])
    p0 = priv.obs()['obj_pos'].clone()
    with torch.inference_mode():
        for step in range(int(os.environ.get('IH_HORIZON', 399))):
            active = ~env.done_t
            if not active.any(): break
            env.step_t(ctrl.act(priv.obs(), step))
            bt.update(active)
            if hook: hook(step, active)
            if step == 10:
                fz = ((priv.obs()['obj_pos'] - p0).abs().amax(-1) == 0).sum().item()
                assert fz == 0, f'{fz} frozen envs in a batch of {len(p0)}: change the batch size (sim quirk)'
    return bt.result()
