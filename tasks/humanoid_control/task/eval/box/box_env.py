"""BOX task env (frozen with eval/box/box.json): supermimic G1 tracking env + one free box.

- robot: same G1 / actuators / observations / terminations as the LOCO task; torso + arm-chain collision geoms get
  condim 3 and friction (box.json) so a box can be held by squeezing;
- box: free body "box", primitive box (OBB of OmniRetarget's largebox), friction, nominal mass; mass randomised per
  episode by the startup event "box_mass" (pseudo_inertia alpha), seeded per episode by the harness like the
  other DR events;
- command "motion" = BoxMotionCommand: MotionCommand + the box reference (object_pos_w / object_quat_w /
  object_lin_vel_w / object_ang_vel_w from the same npz files, concatenated in the same order). Every reset writes
  the box at its reference state of the reset frame (lifted to >= 1 mm above the floor if needed).

Controllers read the box reference through the command:
  cmd = controller_api.motion_command(env)
  cmd.box_pos_ref / box_quat_ref / box_lin_vel_ref / box_ang_vel_ref   (all frames, no env origins)
  cmd.box_ref_pos_w / cmd.box_ref_quat_w                                (frame cmd.time_steps, with env origins)
and the actual box through env.unwrapped.scene["box"].data (root_link_pos_w, root_link_quat_w, ...).
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg, resolve_motion_file
from mjlab.utils.lab_api.math import matrix_from_quat
from mjlab.utils.spec_config import CollisionCfg

BOX_DIR = Path(__file__).resolve().parent
SPEC = json.loads((BOX_DIR / "box.json").read_text())
FOOT = r"^(left|right)_foot[1-7]_collision$"


def box_collision_cfg() -> CollisionCfg:
  rc = SPEC["robot_contacts"]
  up = rc["upper_body_geoms"]
  return CollisionCfg(
    geom_names_expr=(".*_collision",),
    contype=1,
    conaffinity=1,
    condim={FOOT: 3, up: rc["upper_body_condim"], ".*_collision": 1},
    priority={FOOT: 1, up: 1, ".*": 0},
    friction={FOOT: (0.6,), up: (rc["upper_body_friction"],)},
  )


def box_spec(kind: str = "box_or") -> mujoco.MjSpec:
  b = SPEC[kind]
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="box")
  body.add_freejoint(name="box_joint")
  half = [0.5 * e * b["size_scale"] for e in b["extents_m"]]
  geom = body.add_geom(
    name="box_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=half, mass=b["mass_nominal_kg"],
    rgba=b["rgba"],
  )
  geom.friction = [b["friction"], 0.005, 0.0001]
  geom.condim = 3
  return spec


@dataclass(kw_only=True)
class BoxMotionCommandCfg(MotionCommandCfg):
  box_entity: str = "box"
  box_kind: str = "box_or"

  def build(self, env) -> "BoxMotionCommand":
    return BoxMotionCommand(self, env)


class BoxMotionCommand(MotionCommand):
  cfg: BoxMotionCommandCfg

  def __init__(self, cfg: BoxMotionCommandCfg, env):
    super().__init__(cfg, env)
    self.box = env.scene[cfg.box_entity]
    files = resolve_motion_file(cfg.motion_file)
    keys = ("object_pos_w", "object_quat_w", "object_lin_vel_w", "object_ang_vel_w")
    data = {k: [] for k in keys}
    for f in files:
      with np.load(f, allow_pickle=False) as d:
        for k in keys:
          data[k].append(d[k])
    t = {k: torch.tensor(np.concatenate(v), dtype=torch.float32, device=self.device) for k, v in data.items()}
    self.box_pos_ref = t["object_pos_w"]
    self.box_quat_ref = t["object_quat_w"]
    self.box_lin_vel_ref = t["object_lin_vel_w"]
    self.box_ang_vel_ref = t["object_ang_vel_w"]
    if self.box_pos_ref.shape[0] != self.motion.time_step_total:
      raise ValueError("box reference length does not match the motion")
    b = SPEC[cfg.box_kind]
    self.box_half = torch.tensor([0.5 * e * b["size_scale"] for e in b["extents_m"]], device=self.device)
    # per-env box half extents (BOX-S: set by the harness per episode before the startup events run)
    self.box_half_env = self.box_half.repeat(self.num_envs, 1)

  @property
  def box_ref_pos_w(self) -> torch.Tensor:
    return self.box_pos_ref[self.time_steps] + self._env.scene.env_origins

  @property
  def box_ref_quat_w(self) -> torch.Tensor:
    return self.box_quat_ref[self.time_steps]

  def write_box_state(self, env_ids: torch.Tensor) -> None:
    f = self.time_steps[env_ids]
    pos = self.box_pos_ref[f] + self._env.scene.env_origins[env_ids]
    quat = self.box_quat_ref[f]
    R = matrix_from_quat(quat)
    low = pos[:, 2] - (R[:, 2, :].abs() * self.box_half_env[env_ids]).sum(-1)
    pos = pos.clone()
    pos[:, 2] += torch.clamp(0.001 - low, min=0.0)
    state = torch.cat([pos, quat, self.box_lin_vel_ref[f], self.box_ang_vel_ref[f]], dim=-1)
    self.box.write_root_state_to_sim(state, env_ids=env_ids)

  def _resample_command(self, env_ids: torch.Tensor):
    super()._resample_command(env_ids)
    self.write_box_state(env_ids)


@requires_model_fields("geom_size")
def box_size_from_episode(env, env_ids) -> None:
  """BOX-S startup event: box geom half extents of each env = the command's box_half_env (set by the harness from
  the episode's clip). The EventManager then recomputes the broadphase bounds (geom_rbound, geom_aabb)."""
  cmd = env.command_manager.get_term("motion")
  box = env.scene["box"]
  gid = int(box.indexing.geom_ids[0])
  ids = env_ids if env_ids is not None else torch.arange(env.num_envs, device=env.device)
  env.sim.model.geom_size[ids, gid] = cmd.box_half_env[ids].to(env.sim.model.geom_size[:].dtype)


def box_env_cfg(base_task: str = "SuperMimic-GenCoord-G1", play: bool = True,
                kind: str = "box_or") -> ManagerBasedRlEnvCfg:
  from supermimic.tasks.env_cfgs import gencoord_env_cfg, maxcoord_env_cfg

  cfg = (maxcoord_env_cfg if "MaxCoord" in base_task else gencoord_env_cfg)(play=play)
  robot = cfg.scene.entities["robot"]
  robot.collisions = (box_collision_cfg(),)
  cfg.scene.entities["box"] = EntityCfg(
    spec_fn=lambda: box_spec(kind),
    init_state=EntityCfg.InitialStateCfg(pos=(1.0, 0.0, 0.3)),
  )
  old = cfg.commands["motion"]
  kw = {f.name: getattr(old, f.name) for f in dataclasses.fields(old) if f.init}
  cfg.commands["motion"] = BoxMotionCommandCfg(**kw, box_kind=kind)
  cfg.events["box_mass"] = EventTermCfg(
    mode="startup", func=dr.pseudo_inertia,
    params={"asset_cfg": SceneEntityCfg("box"), "alpha_range": tuple(SPEC[kind]["alpha_range"])},
  )
  if SPEC[kind].get("per_clip_size"):
    cfg.events["box_size"] = EventTermCfg(mode="startup", func=box_size_from_episode, params={})
  cfg.sim.nconmax = SPEC["sim"]["nconmax"]
  cfg.sim.njmax = SPEC["sim"]["njmax"]
  return cfg
