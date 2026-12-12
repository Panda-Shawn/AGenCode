"""Controller interface for eval/run_eval.py (frozen).

A controller is a class constructed as ``Cls(params: dict, device: str)`` where ``params`` is the
content of the ONE params file of the arm (YAML or JSON). The harness then calls, per batch of
episodes (one episode per env of the evaluated vector env):

  reset(env, eps)      once at the start of the batch, after every env was put on its episode's
                       first reference frame (state = reference state, randomised params applied).
  act(env, obs)        every control step (50 Hz). Must return a (num_envs, num_joints) float
                       tensor of ABSOLUTE joint-position targets [rad] in the order of
                       ``joint_names(env)``. They go through the env's JointPositionAction (the
                       env subtracts the per-env encoder bias, the same as for every arm) into the
                       robot's built-in PD position actuators.

``env`` is the mjlab RslRlVecEnvWrapper; ``env.unwrapped`` is the ManagerBasedRlEnv. Controllers
may READ anything (privileged state, reference motion, randomised model params, the MjModel) and
may build and step their OWN model copies (e.g. ``mujoco_warp`` / mjlab ``Simulation`` built from
``env.unwrapped.sim.mj_model`` plus the per-world randomised fields). Controllers must NOT write
the evaluated env's state or model, change its terminations, or apply external forces; the
harness checks this after every ``act`` and aborts on a violation.

``eps`` is a list of ``EpisodeSpec`` (one per env). ``EpisodeSpec.active`` is updated by the
harness: an env whose episode ended (terminated or reached its length) keeps being stepped but is
no longer scored; a controller may skip work for inactive envs (its targets are ignored).

Optional hooks:
  setup(env)               called once after the env is built (before the first batch).
  reset_envs(env, ids)     continuous protocol only: rows ``ids`` fell and were put back on the
                           reference state of their current frame by the env.
Timing: wall time of ``act`` (CUDA-synchronised) is recorded per step; there is no real-time
requirement. Randomness: the harness seeds torch per batch before ``reset``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class EpisodeSpec:
  clip: str            # clip name (file stem); controllers must not branch on it (red line)
  cls: str             # motion class; controllers must not branch on it (red line)
  split: str           # DEV / HELD
  start_frame: int     # frame index inside the clip where the episode starts
  length: int          # number of control steps to run (unless terminated earlier)
  global_start: int    # same frame in the concatenated MotionLoader of the env
  seed: int            # per-episode seed (domain randomisation)
  env_id: int          # row of the vector env
  active: bool = True  # maintained by the harness
  extra: dict = field(default_factory=dict)


class Controller:
  """Base class (optional to inherit; duck typing is enough)."""

  def __init__(self, params: dict, device: str):
    self.params = params
    self.device = device

  def reset(self, env, eps: list[EpisodeSpec]) -> None:
    pass

  def act(self, env, obs) -> torch.Tensor:
    raise NotImplementedError


# ---------------------------------------------------------------- read-only helpers

def joint_names(env) -> list[str]:
  """Joint order of the action / of the returned targets."""
  term = env.unwrapped.action_manager.get_term("joint_pos")
  return list(term.target_names)


def motion_command(env):
  """The MotionCommand term (reference motion, current reference frame ``time_steps``)."""
  return env.unwrapped.command_manager.get_term("motion")


def robot(env):
  return env.unwrapped.scene["robot"]
