"""Frozen evaluation harness for G1 whole-body motion tracking.

Usage
  run_eval.py --arm ARM --params FILE --clips SET [--protocol windows|continuous] [--num-envs N]
              [--subsample K] [--max-windows M] [--shard i/n] [--task TASK] [--out DIR]
  run_eval.py --summarize DIR

ARM     /path/to/controller.py:ClassName (see controller_api.py)
FILE    the ONE params file of the arm (.yaml/.yml/.json), passed as a dict to the controller
SET     LOCO-DEV | LOCO-HELD | LOCO | EXT-DEV | EXT-HELD | EXT | ALL-DEV | ALL | name1,name2,...
        HELD (held-out) clips require HUM_EVAL_OFFICIAL=1; they are hidden from the agents during development.

Protocol (frozen, see README.md)
  windows     every clip: one episode starts every 5 s (250 frames) from the exact reference
              state, runs 10 s (500 control steps) or until 2 frames before the clip end; windows
              shorter than 1 s are dropped. Seeded domain randomisation per window.
  continuous  every clip run once from frame 0 to its end; on a termination the robot is put
              back on the reference state of the current frame (fall counted) -> falls / min.
Env: supermimic G1 tracking task in play configuration (no push, no RSI noise), its
terminations (anchor z error > 0.25 m, anchor orientation error > 0.8), 50 Hz joint-position
targets through the robot's PD actuators. Metrics are imported from mjlab
(mjlab.tasks.tracking.mdp.metrics) with the reference/robot pairing of mjlab's evaluate.py.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HUM = Path(os.environ.get("HUMANOID_ROOT", Path(__file__).resolve().parents[1]))  # package root
EVAL = HUM / "eval"
sys.path.insert(0, str(EVAL))

from controller_api import EpisodeSpec, joint_names, motion_command  # noqa: E402

MASTER_SEED = 20261204
FPS = 50
WINDOW_STRIDE = 250       # frames (5 s)
WINDOW_LEN = 500          # control steps (10 s)
MIN_WINDOW = 50           # control steps (1 s)
END_MARGIN = 2            # an episode stops 2 frames before its clip's last frame
DEFAULT_TASK = "SuperMimic-GenCoord-G1"
DR_EVENTS = ("foot_friction", "base_com", "encoder_bias")
METRICS = ("mpkpe", "r_mpkpe", "joint_vel_error", "ee_pos_error", "ee_ori_error")
FROZEN_FILES = ("run_eval.py", "controller_api.py", "clips.json")


# ----------------------------------------------------------------------------- helpers

def sha256_file(path) -> str:
  h = hashlib.sha256()
  with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
      h.update(chunk)
  return h.hexdigest()


def harness_fingerprint() -> dict:
  return {f: sha256_file(EVAL / f)[:16] for f in FROZEN_FILES if (EVAL / f).exists()}


def episode_seed(tag: str, clip: str, start: int) -> int:
  s = f"{MASTER_SEED}:{tag}:{clip}:{start}".encode()
  return int(hashlib.sha256(s).hexdigest()[:8], 16)


def load_clips() -> dict:
  with open(EVAL / "clips.json") as f:
    return json.load(f)


def select_clips(spec: str, clips: dict) -> list[str]:
  c = clips["clips"]
  if spec in c or "," in spec:
    names = [n.strip() for n in spec.split(",") if n.strip()]
    for n in names:
      if n not in c:
        raise ValueError(f"unknown clip {n}")
    return names
  group, _, split = spec.partition("-")
  if group not in ("LOCO", "EXT", "ALL"):
    raise ValueError(f"bad clip set {spec}")
  return [n for n, v in c.items()
          if (group == "ALL" or v["group"] == group) and (not split or v["split"] == split)]


def check_held(names: list[str], clips: dict) -> None:
  held = [n for n in names if clips["clips"][n]["split"] == "HELD"]
  if held and os.environ.get("HUM_EVAL_OFFICIAL") != "1":
    raise PermissionError(f"HELD (held-out) clips {held} require HUM_EVAL_OFFICIAL=1")


def make_windows(names: list[str], clips: dict) -> list[dict]:
  out = []
  for n in names:
    frames = clips["clips"][n]["frames"]
    for s in range(0, frames, WINDOW_STRIDE):
      length = min(WINDOW_LEN, frames - 1 - s - END_MARGIN + 1)  # = frames - s - 2
      if length < MIN_WINDOW:
        break
      out.append({"clip": n, "start": s, "length": length,
                  "seed": episode_seed("win", n, s)})
  return out


def load_params(path: str | None) -> dict:
  if not path:
    return {}
  with open(path) as f:
    if path.endswith((".yaml", ".yml")):
      import yaml
      return yaml.safe_load(f) or {}
    return json.load(f)


def load_arm(arm: str):
  spec = str(arm)
  path, _, cls = spec.rpartition(":")
  if not path or not cls:
    raise ValueError("arm must be /path/file.py:ClassName")
  mod_name = f"arm_{hashlib.md5(path.encode()).hexdigest()[:8]}"
  sp = importlib.util.spec_from_file_location(mod_name, path)
  mod = importlib.util.module_from_spec(sp)
  sys.modules[mod_name] = mod
  sp.loader.exec_module(mod)
  return getattr(mod, cls), path


def gpu_mem_mb(device: str) -> dict:
  out = {}
  try:
    out["torch_max_alloc_mb"] = torch.cuda.max_memory_allocated(device) / 2**20
  except Exception:
    pass
  try:
    import warp as wp
    out["warp_pool_high_mb"] = wp.get_mempool_used_mem_high(device) / 2**20
  except Exception:
    pass
  try:
    free, total = torch.cuda.mem_get_info(device)
    out["device_used_mb"] = (total - free) / 2**20
  except Exception:
    pass
  return out


# ----------------------------------------------------------------------------- env

def build_env(task_id: str, motion_files: list[str], num_envs: int, device: str):
  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg

  import supermimic.tasks  # noqa: F401

  if task_id not in ("SuperMimic-GenCoord-G1", "SuperMimic-MaxCoord-G1"):
    raise ValueError(task_id)
  cfg = load_env_cfg(task_id, play=True)
  cfg.scene.num_envs = num_envs
  mc = cfg.commands["motion"]
  mc.motion_file = motion_files
  mc.pose_range = {}
  mc.velocity_range = {}
  mc.joint_position_range = (0.0, 0.0)
  mc.sampling_mode = "start"
  assert set(cfg.events) == set(DR_EVENTS), cfg.events.keys()
  assert set(cfg.terminations) == {"time_out", "motion_end", "anchor_pos", "anchor_ori"}, \
    cfg.terminations.keys()
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))
  return env


def ee_body_names() -> tuple[str, ...]:
  from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
  return tuple(unitree_g1_flat_tracking_env_cfg().terminations["ee_body_pos"]
               .params["body_names"])


class FrameResetter:
  """Makes every reset of env i put the robot on the exact reference state of frame
  ``frames[i]`` (global MotionLoader index). The env's own reset path is kept (managers,
  buffers, command advance by one frame), only the random start-frame draw is replaced."""

  def __init__(self, env):
    self.cmd = motion_command(env)
    self.frames = torch.zeros(env.num_envs, dtype=torch.long, device=env.unwrapped.device)
    self.cmd._resample_command = self._resample

  def _resample(self, env_ids: torch.Tensor) -> None:
    cmd = self.cmd
    cmd.set_time_steps(env_ids, self.frames[env_ids])
    cmd._write_reference_state_to_sim(
      env_ids,
      cmd.body_pos_w[env_ids, 0].clone(),
      cmd.body_quat_w[env_ids, 0].clone(),
      cmd.body_lin_vel_w[env_ids, 0].clone(),
      cmd.body_ang_vel_w[env_ids, 0].clone(),
      cmd.joint_pos[env_ids].clone(),
      cmd.joint_vel[env_ids].clone(),
    )
    cmd._pending_forward = True


def apply_seeded_dr(env, seeds: list[int]) -> None:
  """Re-run the env's own startup DR events (foot friction, base CoM, encoder bias) for each
  env with its episode seed (per env, so the params do not depend on batching)."""
  u = env.unwrapped
  dev = u.device
  for i, s in enumerate(seeds):
    torch.manual_seed(s)
    u.event_manager.apply(mode="startup", env_ids=torch.tensor([i], device=dev))


def _dr_ids(env):
  u = env.unwrapped
  rob = u.scene["robot"]
  ev = u.event_manager
  foot = ev.get_term_cfg("foot_friction").params["asset_cfg"]
  com = ev.get_term_cfg("base_com").params["asset_cfg"]
  gids = rob.indexing.geom_ids[torch.as_tensor(foot.geom_ids, dtype=torch.long)].long()
  bids = rob.indexing.body_ids[torch.as_tensor(com.body_ids, dtype=torch.long)].long()
  return gids, bids


def dr_param_hashes(env, n: int) -> list[str]:
  """Hash of the randomised params actually in the env (all geoms' friction, all bodies'
  CoM, encoder biases) per env row."""
  u = env.unwrapped
  m = u.sim.model
  fric = m.geom_friction[:].detach().cpu().numpy()
  ipos = m.body_ipos[:].detach().cpu().numpy()
  bias = u.scene["robot"].data.encoder_bias.detach().cpu().numpy()
  hashes = []
  for i in range(n):
    blob = np.concatenate([np.round(fric[i].ravel(), 6), np.round(ipos[i].ravel(), 6),
                           np.round(bias[i].ravel(), 6)]).astype(np.float64).tobytes()
    hashes.append(hashlib.sha256(blob).hexdigest()[:16])
  return hashes


def dr_values(env, i: int) -> dict:
  u = env.unwrapped
  m = u.sim.model
  gids, bids = _dr_ids(env)
  default_ipos = u.sim.get_default_field("body_ipos")
  if default_ipos.dim() == 3:
    default_ipos = default_ipos[i]
  return {
    "foot_friction": round(float(m.geom_friction[i, gids, 0].mean()), 5),
    "base_com_offset": [round(float(x), 5) for x in (m.body_ipos[i, bids] - default_ipos[bids]).ravel()],
    "encoder_bias_absmax": round(float(u.scene["robot"].data.encoder_bias[i].abs().max()), 5),
  }


class IntegrityGuard:
  """Detects controller writes to the evaluated env (state, model, forces, reference)."""

  DATA = ("qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied", "mocap_pos", "mocap_quat")
  MODEL = ("geom_friction", "body_ipos", "body_mass", "body_inertia", "dof_damping",
           "dof_armature", "dof_frictionloss", "actuator_gainprm", "actuator_biasprm",
           "actuator_forcerange", "jnt_range", "geom_size", "geom_pos", "body_pos", "opt.timestep",
           "opt.gravity")

  def __init__(self, env):
    u = env.unwrapped
    self.u = u
    self.cmd = motion_command(env)
    self.items = []
    for f in self.DATA:
      if hasattr(u.sim.data, f):
        self.items.append((f"data.{f}", lambda f=f: u.sim.data.__getattr__(f)[:]))
    for f in self.MODEL:
      if f.startswith("opt."):
        name = f[4:]
        self.items.append((f"model.{f}", lambda n=name: torch.as_tensor(
          np.asarray(getattr(u.sim.wp_model.opt, n).numpy()))))
      elif hasattr(u.sim.model, f):
        self.items.append((f"model.{f}", lambda f=f: u.sim.model.__getattr__(f)[:]))
    self.items.append(("robot.encoder_bias", lambda: u.scene["robot"].data.encoder_bias))
    self.items.append(("command.time_steps", lambda: self.cmd.time_steps))
    self.snap = None

  def before(self):
    self.snap = [(n, fn().clone()) for n, fn in self.items]

  def after(self):
    for (n, old), (_, fn) in zip(self.snap, self.items, strict=True):
      new = fn()
      if old.shape != new.shape or not torch.equal(old, new.to(old.device)):
        raise RuntimeError(f"INTEGRITY VIOLATION: controller changed {n} of the evaluated env")


def term_cfg_fingerprint(env) -> str:
  tm = env.unwrapped.termination_manager
  parts = []
  for name in tm.active_terms:
    cfg = tm.get_term_cfg(name)
    parts.append(f"{name}:{cfg.func.__name__}:{sorted((k, str(v)) for k, v in cfg.params.items())}")
  return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------- core loop

class VideoRecorder:
  """Renders rows of the evaluated env (robot + translucent reference ghost, tracking camera)
  at every control step; writes H.264 mp4 at 60 fps, 1x speed (50 Hz frames resampled)."""

  def __init__(self, env, rows: list[int], out_dir: Path, tag: str, width=640, height=480):
    import copy

    import mujoco
    u = env.unwrapped
    self.mujoco = mujoco
    self.rows = rows
    self.out_dir = out_dir
    self.tag = tag
    self.w, self.h = width, height
    self.m = copy.copy(u.sim.mj_model)
    self.m.vis.global_.offwidth = width
    self.m.vis.global_.offheight = height
    self.d = mujoco.MjData(self.m)
    self.g = mujoco.MjData(self.m)
    self.r = mujoco.Renderer(self.m, height, width)
    rob = u.scene["robot"]
    self.free_q = rob.indexing.free_joint_q_adr.cpu().numpy()
    self.joint_q = rob.indexing.joint_q_adr.cpu().numpy()
    self.cam = mujoco.MjvCamera()
    self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    self.cam.trackbodyid = int(rob.indexing.root_body_id)
    self.cam.distance, self.cam.elevation, self.cam.azimuth = 3.2, -12.0, 120.0
    self.opt = mujoco.MjvOption()
    self.opt.geomgroup[:] = np.array((1, 1, 1, 0, 0, 0), dtype=np.uint8)
    self.pert = mujoco.MjvPerturb()
    self.frames = {i: [] for i in rows}

  def capture(self, env, active: torch.Tensor) -> None:
    mj = self.mujoco
    u = env.unwrapped
    cmd = motion_command(env)
    qpos = u.sim.data.qpos[:].detach().cpu().numpy()
    rp = cmd.body_pos_w[:, 0].detach().cpu().numpy()
    rq = cmd.body_quat_w[:, 0].detach().cpu().numpy()
    rj = cmd.joint_pos.detach().cpu().numpy()
    for i in self.rows:
      if not bool(active[i]):
        continue
      self.d.qpos[:] = qpos[i]
      mj.mj_forward(self.m, self.d)
      self.g.qpos[:] = qpos[i]
      self.g.qpos[self.free_q[:3]] = rp[i]
      self.g.qpos[self.free_q[3:7]] = rq[i]
      self.g.qpos[self.joint_q] = rj[i]
      mj.mj_forward(self.m, self.g)
      self.r.update_scene(self.d, camera=self.cam, scene_option=self.opt)
      scn = self.r.scene
      n0 = scn.ngeom
      mj.mjv_addGeoms(self.m, self.g, self.opt, self.pert, mj.mjtCatBit.mjCAT_DYNAMIC.value, scn)
      for k in range(n0, scn.ngeom):
        scn.geoms[k].rgba[:] = (0.45, 0.85, 0.45, 0.30)
      self.frames[i].append(self.r.render().copy())

  def write(self, i: int, name: str) -> str:
    frames = self.frames.pop(i, [])
    if not frames:
      return ""
    n = len(frames)
    n_out = max(1, int(round(n / FPS * 60)))
    path = self.out_dir / name
    proc = subprocess.Popen(
      ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
       "-s", f"{self.w}x{self.h}", "-r", "60", "-i", "-", "-c:v", "libx264",
       "-pix_fmt", "yuv420p", "-crf", "20", "-r", "60", str(path)], stdin=subprocess.PIPE)
    for j in range(n_out):
      k = min(int(round(j * FPS / 60)), n - 1)
      proc.stdin.write(frames[k].tobytes())
    proc.stdin.close()
    proc.wait()
    return str(path)


def targets_to_actions(env, targets: torch.Tensor) -> torch.Tensor:
  term = env.unwrapped.action_manager.get_term("joint_pos")
  scale, offset = term.scale, term.offset
  if targets.shape != (env.num_envs, term.action_dim):
    raise ValueError(f"act() must return {(env.num_envs, term.action_dim)}, got {tuple(targets.shape)}")
  targets = targets.to(env.unwrapped.device, torch.float32)
  if not torch.isfinite(targets).all():
    raise ValueError("act() returned non-finite targets")
  return (targets - offset) / scale


def run_batch(env, ctrl, eps: list[EpisodeSpec], resetter, guard, ee_names, protocol: str,
              n_real: int, video: VideoRecorder | None = None) -> tuple[list[dict], dict]:
  from mjlab.tasks.tracking.mdp.metrics import (
    compute_ee_orientation_error,
    compute_ee_position_error,
    compute_joint_velocity_error,
    compute_mpkpe,
    compute_root_relative_mpkpe,
  )

  u = env.unwrapped
  dev = u.device
  E = env.num_envs
  cmd = motion_command(env)
  tm = u.termination_manager

  apply_seeded_dr(env, [e.seed for e in eps])
  resetter.frames[:] = torch.tensor([e.global_start for e in eps], device=dev)
  u.reset(env_ids=torch.arange(E, device=dev))
  dr_hash = dr_param_hashes(env, E)
  torch.manual_seed(episode_seed("ctrl", ",".join(str(e.seed) for e in eps[:n_real]), 0))
  obs = env.get_observations()

  lengths = torch.tensor([e.length for e in eps], device=dev)
  active = torch.zeros(E, dtype=torch.bool, device=dev)
  active[:n_real] = True
  for i, e in enumerate(eps):
    e.active = bool(active[i])
  steps = torch.zeros(E, dtype=torch.long, device=dev)
  scored = torch.zeros(E, device=dev)
  sums = {m: torch.zeros(E, device=dev) for m in METRICS}
  terminated_any = torch.zeros(E, dtype=torch.bool, device=dev)
  success = torch.zeros(E, dtype=torch.bool, device=dev)
  reason = [""] * E
  falls = torch.zeros(E, dtype=torch.long, device=dev)
  timeout_bug = torch.zeros(E, dtype=torch.bool, device=dev)

  t_reset = time.time()
  ctrl.reset(env, eps)
  torch.cuda.synchronize(dev)
  reset_s = time.time() - t_reset
  act_s = 0.0
  env_s = 0.0
  n_steps = 0
  max_len = int(lengths[:n_real].max())

  for _ in range(max_len):
    if protocol == "continuous":
      resetter.frames[:] = cmd.time_steps  # a fall resets to the reference at the current frame
    ref = SimpleNamespace(
      num_envs=cmd.num_envs, device=cmd.device, cfg=cmd.cfg,
      body_pos_w=cmd.body_pos_w.clone(),
      body_pos_relative_w=cmd.body_pos_relative_w.clone(),
      body_quat_relative_w=cmd.body_quat_relative_w.clone(),
      joint_vel=cmd.joint_vel.clone(),
    )
    guard.before()
    torch.cuda.synchronize(dev)
    t0 = time.time()
    targets = ctrl.act(env, obs)
    torch.cuda.synchronize(dev)
    t1 = time.time()
    guard.after()
    actions = targets_to_actions(env, targets.detach())
    with torch.no_grad():
      obs, _, dones, _ = env.step(actions)
    torch.cuda.synchronize(dev)
    t2 = time.time()
    act_s += t1 - t0
    env_s += t2 - t1
    n_steps += 1
    if video is not None:
      video.capture(env, active & ~dones.bool())

    with torch.no_grad():
      ref.robot_body_pos_w = cmd.robot_body_pos_w
      ref.robot_body_quat_w = cmd.robot_body_quat_w
      ref.robot_joint_vel = cmd.robot_joint_vel
      dones = dones.bool()
      term = tm.terminated.bool()
      tout = tm.time_outs.bool()
      live = active & ~dones
      vals = {
        "mpkpe": compute_mpkpe(ref),
        "r_mpkpe": compute_root_relative_mpkpe(ref),
        "joint_vel_error": compute_joint_velocity_error(ref),
        "ee_pos_error": compute_ee_position_error(ref, ee_names),
        "ee_ori_error": compute_ee_orientation_error(ref, ee_names),
      }
      for m in METRICS:
        sums[m] += torch.where(live, vals[m], 0.0)
      scored += live.float()
      steps += active.long()
      fell = active & term
      timeout_bug |= active & tout & ~term
      if fell.any():
        for i in fell.nonzero().flatten().tolist():
          names = [n for n in ("anchor_pos", "anchor_ori") if bool(tm.get_term(n)[i])]
          if protocol == "windows" or not reason[i]:
            reason[i] = "+".join(names)
      falls += fell.long()
      terminated_any |= fell
      if protocol == "windows":
        finished = active & (dones | (steps >= lengths))
        success |= active & ~dones & (steps >= lengths)
      else:
        finished = active & (steps >= lengths)
        if fell.any() and hasattr(ctrl, "reset_envs"):
          ctrl.reset_envs(env, fell.nonzero().flatten())
      active &= ~finished
      for i in finished.nonzero().flatten().tolist():
        eps[i].active = False
    if not active.any():
      break

  if timeout_bug.any():
    raise RuntimeError(f"unexpected time-out in envs {timeout_bug.nonzero().flatten().tolist()}")
  recs = []
  for i in range(n_real):
    e = eps[i]
    n = float(scored[i])
    rec = {
      "clip": e.clip, "class": e.cls, "split": e.split, "start": e.start_frame,
      "length": e.length, "steps": int(steps[i]), "scored_steps": int(n),
      "success": bool(success[i]) if protocol == "windows" else None,
      "terminated": bool(terminated_any[i]), "term_reason": reason[i],
      "falls": int(falls[i]), "seed": e.seed, "dr_hash": dr_hash[i], "dr": dr_values(env, i),
    }
    for m in METRICS:
      rec[m] = float(sums[m][i] / n) if n > 0 else None
    if video is not None and i in video.rows:
      if protocol == "windows":
        outcome = "success" if rec["success"] else f"fall{rec['steps'] / FPS:.1f}s"
      else:
        outcome = f"falls{rec['falls']}"
      mp = rec["mpkpe"] if rec["mpkpe"] is not None else float("nan")
      rec["video"] = video.write(i, f"{video.tag}_{e.clip}_f{e.start_frame}_{outcome}"
                                    f"_mpkpe{mp:.3f}.mp4")
    recs.append(rec)
  timing = {"act_s": act_s, "env_s": env_s, "steps": n_steps, "reset_s": reset_s,
            "num_envs": E, "n_real": n_real}
  return recs, timing


# ----------------------------------------------------------------------------- summary

def _agg(recs: list[dict], protocol: str) -> dict:
  out = {"n": len(recs)}
  if not recs:
    return out
  if protocol == "windows":
    succ = np.array([r["success"] for r in recs], dtype=float)
    out["success_rate"] = float(succ.mean())
    out["fall_rate"] = float(np.mean([r["terminated"] for r in recs]))
    for m in METRICS:
      v = np.array([r[m] for r in recs if r[m] is not None], dtype=float)
      out[m] = float(v.mean()) if len(v) else None
      vs = np.array([r[m] for r in recs if r[m] is not None and r["success"]], dtype=float)
      out[m + "_succ"] = float(vs.mean()) if len(vs) else None
  else:
    steps = sum(r["steps"] for r in recs)
    falls = sum(r["falls"] for r in recs)
    out["falls"] = falls
    out["minutes"] = steps / FPS / 60.0
    out["falls_per_min"] = falls / max(out["minutes"], 1e-9)
    for m in METRICS:
      num = sum(r[m] * r["scored_steps"] for r in recs if r[m] is not None)
      den = sum(r["scored_steps"] for r in recs if r[m] is not None)
      out[m] = num / den if den else None
  return out


def summarize(out_dir: Path) -> dict:
  out_dir = Path(out_dir)
  recs = []
  metas = []
  for p in sorted(out_dir.glob("episodes*.jsonl")):
    with open(p) as f:
      recs += [json.loads(line) for line in f if line.strip()]
  for p in sorted(out_dir.glob("meta*.json")):
    with open(p) as f:
      metas.append(json.load(f))
  if not metas:
    raise FileNotFoundError(f"no meta*.json in {out_dir}")
  protocol = metas[0]["protocol"]
  expected = sum(m["n_episodes"] for m in metas)
  clips = load_clips()["clips"]
  groups = {}
  for r in recs:
    c = clips[r["clip"]]
    for key in (f"clip/{r['clip']}", f"class/{c['class']}/{c['split']}",
                f"group/{c['group']}/{c['split']}", f"group/{c['group']}/ALL"):
      groups.setdefault(key, []).append(r)
  summary = {
    "protocol": protocol, "arm": metas[0]["arm"], "params_sha256": metas[0]["params_sha256"],
    "harness": metas[0]["harness"], "n_records": len(recs), "n_expected": expected,
    "complete": len(recs) == expected and all(m.get("finished") for m in metas),
    "act_ms_per_step": float(np.mean([m["timing"]["act_ms_per_step"] for m in metas])),
    "act_ms_per_env_step": float(np.mean([m["timing"]["act_ms_per_env_step"] for m in metas])),
    "ctrl_ms_per_step_incl_reset": float(np.mean([m["timing"].get("ctrl_ms_per_step_incl_reset", float("nan"))
                                                   for m in metas])),
    "gpu_mem": metas[0].get("gpu_mem", {}),
    "groups": {k: _agg(v, protocol) for k, v in sorted(groups.items())},
  }
  with open(out_dir / "summary.json", "w") as f:
    json.dump(summary, f, indent=1)
  return summary


# ----------------------------------------------------------------------------- main

def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  ap.add_argument("--arm")
  ap.add_argument("--params", default=None)
  ap.add_argument("--clips", default="LOCO-DEV")
  ap.add_argument("--protocol", choices=("windows", "continuous"), default="windows")
  ap.add_argument("--num-envs", type=int, default=64)
  ap.add_argument("--subsample", type=int, default=1, help="keep every k-th window (dev only)")
  ap.add_argument("--max-windows", type=int, default=0)
  ap.add_argument("--shard", default="0/1")
  ap.add_argument("--task", default=DEFAULT_TASK)
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--out", default=None)
  ap.add_argument("--summarize", default=None)
  ap.add_argument("--dry-run", action="store_true")
  ap.add_argument("--video", type=int, default=0, help="record the first K episodes (first batch)")
  ap.add_argument("--video-tag", default=None)
  a = ap.parse_args()

  if a.summarize:
    s = summarize(Path(a.summarize))
    print(json.dumps({k: v for k, v in s.items() if k != "groups"}, indent=1))
    for k, v in s["groups"].items():
      if k.startswith("group/") or k.startswith("class/"):
        print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()})
    return

  clips = load_clips()
  names = select_clips(a.clips, clips)
  check_held(names, clips)
  k_shard, n_shard = (int(x) for x in a.shard.split("/"))

  if a.protocol == "windows":
    wins = make_windows(names, clips)
    if a.subsample > 1:
      wins = wins[::a.subsample]
    if a.max_windows:
      wins = wins[:a.max_windows]
  else:
    wins = [{"clip": n, "start": 0, "length": clips["clips"][n]["frames"] - END_MARGIN,
             "seed": episode_seed("cont", n, 0)} for n in names]
  wins = wins[k_shard::n_shard]
  print(f"[eval] {len(names)} clips, {len(wins)} episodes (shard {a.shard}), protocol {a.protocol}")
  if a.dry_run:
    for w in wins[:20]:
      print(w)
    return

  out_dir = Path(a.out or EVAL / "results" / "scratch" / datetime.datetime.now().strftime("%m%d_%H%M%S"))
  out_dir.mkdir(parents=True, exist_ok=True)
  tag = f"_s{k_shard}of{n_shard}"
  ep_path = out_dir / f"episodes{tag}.jsonl"
  if ep_path.exists():
    ep_path.unlink()

  Cls, arm_path = load_arm(a.arm)
  params = load_params(a.params)
  device = a.device
  torch.cuda.set_device(device)
  motion_files = [str(HUM / clips["clips"][n]["file"]) for n in names]
  offsets = {}
  acc = 0
  for n in names:
    offsets[n] = acc
    acc += clips["clips"][n]["frames"]
  E = min(a.num_envs, max(1, len(wins))) if a.protocol == "windows" else len(wins)
  env = build_env(a.task, motion_files, E, device)
  resetter = FrameResetter(env)
  guard = IntegrityGuard(env)
  ee_names = ee_body_names()
  term_fp = term_cfg_fingerprint(env)
  ctrl = Cls(params=params, device=device)
  if hasattr(ctrl, "setup"):
    ctrl.setup(env)

  meta = {
    "arm": a.arm, "arm_file": arm_path, "arm_sha256": sha256_file(arm_path),
    "params": a.params, "params_sha256": sha256_file(a.params) if a.params else None,
    "harness": harness_fingerprint(), "term_cfg": term_fp, "task": a.task,
    "protocol": a.protocol, "clips": a.clips, "subsample": a.subsample,
    "max_windows": a.max_windows, "shard": a.shard, "num_envs": E, "n_episodes": len(wins),
    "device": device, "gpu": torch.cuda.get_device_name(device), "host": socket.gethostname(),
    "cmdline": " ".join(sys.argv), "started": datetime.datetime.now().isoformat(timespec="seconds"),
    "joint_names": joint_names(env), "finished": False,
  }
  meta_path = out_dir / f"meta{tag}.json"
  with open(meta_path, "w") as f:
    json.dump(meta, f, indent=1)

  tot = {"act_s": 0.0, "env_s": 0.0, "steps": 0, "env_steps": 0, "reset_s": 0.0}
  order = sorted(range(len(wins)), key=lambda i: -wins[i]["length"])
  t_start = time.time()
  for b0 in range(0, len(order), E):
    idx = order[b0:b0 + E]
    n_real = len(idx)
    eps = []
    for j in range(E):
      w = wins[idx[j % n_real]]
      c = clips["clips"][w["clip"]]
      eps.append(EpisodeSpec(clip=w["clip"], cls=c["class"], split=c["split"],
                             start_frame=w["start"], length=w["length"],
                             global_start=offsets[w["clip"]] + w["start"], seed=w["seed"],
                             env_id=j))
    video = None
    if a.video and b0 == 0:
      vdir = out_dir / "videos"
      vdir.mkdir(exist_ok=True)
      tag = a.video_tag or Path(a.arm.split(":")[0]).stem
      video = VideoRecorder(env, list(range(min(a.video, n_real))), vdir, tag)
    recs, timing = run_batch(env, ctrl, eps, resetter, guard, ee_names, a.protocol, n_real,
                             video)
    if term_cfg_fingerprint(env) != term_fp:
      raise RuntimeError("INTEGRITY VIOLATION: termination config changed")
    with open(ep_path, "a") as f:
      for r in recs:
        f.write(json.dumps(r) + "\n")
    tot["act_s"] += timing["act_s"]
    tot["env_s"] += timing["env_s"]
    tot["steps"] += timing["steps"]
    tot["env_steps"] += timing["steps"] * n_real
    tot["reset_s"] += timing["reset_s"]
    done = min(b0 + E, len(order))
    sr = np.mean([r["success"] for r in recs]) if a.protocol == "windows" else float("nan")
    print(f"[eval] {done}/{len(order)} episodes, batch success {sr:.3f}, "
          f"act {1000 * timing['act_s'] / max(timing['steps'], 1):.1f} ms/step, "
          f"elapsed {time.time() - t_start:.0f}s", flush=True)

  meta["finished"] = True
  meta["ended"] = datetime.datetime.now().isoformat(timespec="seconds")
  meta["timing"] = {
    "act_ms_per_step": 1000 * tot["act_s"] / max(tot["steps"], 1),
    "act_ms_per_env_step": 1000 * tot["act_s"] / max(tot["env_steps"], 1),
    "env_ms_per_step": 1000 * tot["env_s"] / max(tot["steps"], 1),
    "ctrl_reset_s_total": tot["reset_s"],
    "ctrl_ms_per_step_incl_reset": 1000 * (tot["act_s"] + tot["reset_s"]) / max(tot["steps"], 1),
    "wall_s": time.time() - t_start,
  }
  meta["gpu_mem"] = gpu_mem_mb(device)
  with open(meta_path, "w") as f:
    json.dump(meta, f, indent=1)
  if n_shard == 1:
    s = summarize(out_dir)
    for k, v in s["groups"].items():
      if k.startswith("group/") or k.startswith("class/"):
        print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()})
  env.close()


if __name__ == "__main__":
  main()
