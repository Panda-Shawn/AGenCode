"""OmniRetarget robot-object clips (30 fps, G1 + 'largebox') -> mjlab motion npz (50 fps) + box fields.

Robot: [x y z, qx qy qz qw, 29 joints] CSV -> mjlab.scripts.csv_to_npz.MotionLoader (same interpolation and
velocities as every LAFAN1 clip). Box: the mesh 'largebox.obj' is a rounded box rotated inside its mesh frame;
its oriented bounding box (OBB, trimesh) gives the primitive used in the scene. The box body frame used here is
the OBB frame (origin = box centre, axes = box edges): T_center = T_mesh(qpos) * T_obb. Its pose is resampled with
the motion loader's own frame blend (lerp / slerp), velocities by central differences (same scheme as the robot).

Selection (frozen): 'original' clips (no augmentation) whose box starts on the floor (centre z at frame 0 < 0.25 m)
and is lifted (centre z > z0 + 0.05 m) for >= 0.5 s.
Writes <out>/<clip>.npz with the mjlab motion fields + object_pos_w, object_quat_w (wxyz), object_lin_vel_w,
object_ang_vel_w, and eval/box/box_or_clips.json (+ DEV/HELD split, seed 20261204).
"""

import argparse
import glob
import json
import math
import os
import tempfile

import numpy as np
import torch
import trimesh
from mjlab.scripts.csv_to_npz import MotionLoader
from mjlab.utils.lab_api.math import (
  axis_angle_from_quat,
  quat_conjugate,
  quat_from_matrix,
  quat_mul,
  quat_slerp,
)

G1_JOINTS = [
  "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
  "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint",
  "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
  "right_ankle_pitch_joint", "right_ankle_roll_joint", "waist_yaw_joint",
  "waist_roll_joint", "waist_pitch_joint", "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
  "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
  "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
]
SPLIT_SEED = 20261204


def quat_to_mat(q):  # wxyz, (T,4) numpy
  w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
  return np.stack([
    np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
    np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
    np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
  ], -2)


def box_obb(obj_path):
  m = trimesh.load(obj_path, force="mesh")
  obb = m.convex_hull.bounding_box_oriented
  T = np.array(obb.primitive.transform)
  ext = np.array(obb.primitive.extents)
  assert abs(np.linalg.det(T[:3, :3]) - 1) < 1e-6
  return T[:3, :3], T[:3, 3], ext


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--src", required=True)
  ap.add_argument("--obj", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--json", required=True)
  a = ap.parse_args()
  os.makedirs(a.out, exist_ok=True)
  R_obb, t_obb, ext = box_obb(a.obj)
  print("box OBB extents [m]", ext.round(4), "centre in mesh frame", t_obb.round(4))
  clips, skipped = {}, {}
  files = sorted(glob.glob(os.path.join(a.src, "*_original.npz")))
  for f in files:
    name = os.path.basename(f)[:-4]
    d = np.load(f, allow_pickle=False)
    q = d["qpos"].astype(np.float64)
    fps = float(d["fps"])
    if q.shape[1] != 43 or fps != 30.0:
      skipped[name] = f"shape {q.shape} fps {fps}"
      continue
    Rm = quat_to_mat(q[:, 36:40])
    pc = q[:, 40:43] + Rm @ t_obb
    Rc = Rm @ R_obb
    z = pc[:, 2]
    lifted = z > z[0] + 0.05
    if z[0] >= 0.25:
      skipped[name] = f"starts mid-carry (box centre z0 {z[0]:.2f})"
      continue
    if lifted.sum() < 0.5 * fps:
      skipped[name] = "box not lifted >= 0.5 s"
      continue
    # robot -> mjlab via csv
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as tf:
      csv = np.concatenate([q[:, 4:7], q[:, [1, 2, 3, 0]], q[:, 7:36]], axis=1)
      np.savetxt(tf, csv, delimiter=",")
      tmp = tf.name
    m = MotionLoader(tmp, G1_JOINTS, 30.0, 50.0, device="cpu")
    os.unlink(tmp)
    # box resampled with the loader's own blend
    times = torch.arange(m.output_frames, dtype=torch.float32) * m.output_dt
    i0, i1, blend = m._compute_frame_blend(times)
    pc_t = torch.tensor(pc, dtype=torch.float32)
    qc = quat_from_matrix(torch.tensor(Rc, dtype=torch.float32))
    # continuity of the quaternion sign
    for k in range(1, qc.shape[0]):
      if torch.dot(qc[k], qc[k - 1]) < 0:
        qc[k] = -qc[k]
    pos = pc_t[i0] * (1 - blend[:, None]) + pc_t[i1] * blend[:, None]
    quat = torch.stack([quat_slerp(qc[i0[k]], qc[i1[k]], float(blend[k])) for k in range(len(blend))])
    dt = m.output_dt
    lin = torch.gradient(pos, spacing=dt, dim=0)[0]
    qrel = quat_mul(quat[2:], quat_conjugate(quat[:-2]))
    om = axis_angle_from_quat(qrel) / (2 * dt)
    ang = torch.cat([om[:1], om, om[-1:]], 0)
    T = m.output_frames
    # floor gap of the primitive at frame 0 (lowest corner)
    Rw = quat_to_mat(quat.numpy().astype(np.float64))
    half = ext / 2
    low = pos[:, 2].numpy() - np.abs(Rw[:, 2, :]) @ half
    zrest = float(pos[0, 2])
    lift_mask = pos[:, 2].numpy() > zrest + 0.05
    idx = np.where(lift_mask)[0]
    out = os.path.join(a.out, name + ".npz")
    np.savez(out, fps=[50.0], joint_names=m.joint_names,
             joint_pos=m.motion_dof_poss.numpy(), joint_vel=m.motion_dof_vels.numpy(),
             root_pos_w=m.motion_base_poss.numpy(), root_quat_w=m.motion_base_rots.numpy(),
             root_lin_vel_w=m.motion_base_lin_vels.numpy(), root_ang_vel_w=m.motion_base_ang_vels.numpy(),
             object_pos_w=pos.numpy(), object_quat_w=quat.numpy(), object_lin_vel_w=lin.numpy(),
             object_ang_vel_w=ang.numpy())
    clips[name] = {
      "frames": int(T), "fps": 50.0, "file": f"data/box_or/{name}.npz",
      "subject": name.split("_")[0],
      "box_z0": round(zrest, 4), "box_floor_gap0": round(float(low[0]), 4),
      "box_min_floor_gap": round(float(low.min()), 4),
      "lift_start": int(idx[0]), "lift_end": int(idx[-1]), "lift_frames": int(lift_mask.sum()),
      "max_lift": round(float(pos[:, 2].max() - zrest), 3),
      "carry_xy": round(float(np.linalg.norm(pos[idx[-1], :2] - pos[idx[0], :2])), 3),
      "placed_on_floor": bool(pos[-1, 2] - zrest < 0.03),
    }
    print(f"{name}: {T} fr, lift {lift_mask.sum() / 50:.1f}s max {clips[name]['max_lift']:.2f} m, "
          f"gap0 {low[0] * 1000:.1f} mm, min gap {low.min() * 1000:.1f} mm")
  names = sorted(clips)
  rng = np.random.default_rng(SPLIT_SEED)
  n_held = int(round(0.2 * len(names)))
  held = set(rng.choice(names, size=n_held, replace=False).tolist())
  for n in names:
    clips[n]["split"] = "HELD" if n in held else "DEV"
  meta = {
    "source": "OmniRetarget_Dataset (HF omniretarget/OmniRetarget_Dataset, MIT), robot-object.zip *_original.npz",
    "box_obb_extents_m": ext.round(5).tolist(), "box_obb_R_in_mesh": R_obb.round(6).tolist(),
    "box_obb_t_in_mesh": t_obb.round(6).tolist(),
    "selection": "box centre z0 < 0.25 m and lifted > z0+0.05 m for >= 0.5 s",
    "split_seed": SPLIT_SEED, "split_rule": "HELD = round(0.2 n) by default_rng(seed).choice(sorted names)",
    "n_clips": len(names), "n_held": n_held, "skipped": skipped, "clips": clips,
  }
  with open(a.json, "w") as fh:
    json.dump(meta, fh, indent=1)
  print(f"kept {len(names)} (held {n_held}), skipped {len(skipped)}")


if __name__ == "__main__":
  main()
