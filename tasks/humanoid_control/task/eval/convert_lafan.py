"""Convert Unitree LAFAN1 G1 retarget CSVs (30 fps) to mjlab motion npz (50 fps), locally.

Reuses mjlab.scripts.csv_to_npz.MotionLoader (same interpolation / velocity code as the
official converter) but writes <out_dir>/<clip>.npz instead of uploading to W&B.
"""
import argparse
import os

import numpy as np
from mjlab.scripts.csv_to_npz import MotionLoader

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


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("csv")
  ap.add_argument("out_dir")
  ap.add_argument("--input-fps", type=float, default=30.0)
  ap.add_argument("--output-fps", type=float, default=50.0)
  a = ap.parse_args()
  m = MotionLoader(a.csv, G1_JOINTS, a.input_fps, a.output_fps, device="cpu")
  name = os.path.splitext(os.path.basename(a.csv))[0]
  out = os.path.join(a.out_dir, name + ".npz")
  np.savez(
    out,
    fps=[a.output_fps],
    joint_names=m.joint_names,
    joint_pos=m.motion_dof_poss.numpy(),
    joint_vel=m.motion_dof_vels.numpy(),
    root_pos_w=m.motion_base_poss.numpy(),
    root_quat_w=m.motion_base_rots.numpy(),
    root_lin_vel_w=m.motion_base_lin_vels.numpy(),
    root_ang_vel_w=m.motion_base_ang_vels.numpy(),
  )
  print(f"{name}: {m.output_frames} frames @ {a.output_fps} fps -> {out}")


if __name__ == "__main__":
  main()
