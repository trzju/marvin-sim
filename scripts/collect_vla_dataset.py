#!/usr/bin/env python3
"""Collect Bimanual VLA Demonstration Dataset (HDF5 + LeRobot metadata) on Marvin Pro.

Supports:
  - `--backend isaaclab`: Full GPU PhysX + RTX multi-camera rendering in Isaac Lab
  - `--backend kinematic`: Fast CPU kinematic + synthetic pinhole RGB-D simulation for offline pipeline verification
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from marvin_isaac.envs import REGISTERED_TASK_SPECS
from marvin_isaac.rua.sim_backend import KinematicMockBackend, create_sim_backend
from marvin_isaac.vla import ScriptedBimanualExpertPolicy, VLAActionCodec, VLADatasetRecorder


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect VLA demonstration episodes for Tianji Marvin Pro.")
    parser.add_argument("--backend", choices=["kinematic", "isaaclab"], default="kinematic")
    parser.add_argument("--task", choices=["grasp", "place", "handover"], default="place")
    parser.add_argument("--action-mode", choices=["ee_delta_14d", "ee_delta_16d", "joint_pos_16d"], default="ee_delta_14d")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "datasets/marvin_bimanual_vla")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--headless", action="store_true", default=True)
    return parser


def _default_instruction(task: str) -> str:
    mapping = {
        "grasp": REGISTERED_TASK_SPECS["Isaac-MarvinPro-Grasp-IK-Rel-v0"].default_instruction,
        "place": REGISTERED_TASK_SPECS["Isaac-MarvinPro-Place-IK-Rel-v0"].default_instruction,
        "handover": REGISTERED_TASK_SPECS["Isaac-MarvinPro-Handover-IK-Rel-v0"].default_instruction,
    }
    return mapping[task]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    codec = VLAActionCodec(mode=args.action_mode)
    recorder = VLADatasetRecorder(output_dir=args.output_dir, fps=25, save_depth=True)
    backend = create_sim_backend(args.backend, task=args.task, headless=args.headless)
    instruction = _default_instruction(args.task)

    success_count = 0
    try:
        for ep in range(args.episodes):
            state = backend.reset(seed=args.seed + ep)
            expert = ScriptedBimanualExpertPolicy(task=args.task)
            recorder.start_episode()

            ep_success = False
            for step_idx in range(args.max_steps):
                act_14d = expert.compute_action_14d(
                    step_idx=step_idx,
                    left_ee_pos=np.asarray(state["left_ee_pos"]),
                    right_ee_pos=np.asarray(state["right_ee_pos"]),
                    cube_pos=np.asarray(state["target_cube_pos"]),
                )
                if codec.mode == "joint_pos_16d" and isinstance(backend, KinematicMockBackend):
                    recorded_action = codec.to_joint_targets_16d(
                        VLAActionCodec("ee_delta_14d").pack_from_ee_delta_14d(act_14d),
                        np.asarray(state["qpos_16d"][:7]),
                        np.asarray(state["qpos_16d"][8:15]),
                        backend.kinematics,
                    )
                elif codec.mode in ("ee_delta_14d", "ee_delta_16d"):
                    recorded_action = codec.pack_from_ee_delta_14d(act_14d)
                else:
                    recorded_action = np.asarray(state["qpos_16d"], dtype=np.float64)

                ee_pose_14d = np.concatenate(
                    [
                        state["left_ee_pos"],
                        state["left_ee_quat_wxyz"],
                        state["right_ee_pos"],
                        state["right_ee_quat_wxyz"],
                    ]
                )
                recorder.record_step(
                    qpos_16d=np.asarray(state["qpos_16d"]),
                    action=recorded_action,
                    ee_pose_14d=ee_pose_14d,
                    rgb_images={"head_realsense": state["head_rgb"]},
                    depth_images={"head_realsense": state["head_depth"]},
                )
                state = backend.step_ee_delta_14d(act_14d)
                if state["task_success"]:
                    ep_success = True
                    break

            ep_file = recorder.save_episode(
                instruction=instruction,
                success=ep_success,
                extra_meta={"task": args.task, "backend": args.backend, "seed": args.seed + ep},
            )
            success_count += int(ep_success)
            print(f"[Episode {ep + 1}/{args.episodes}] success={ep_success} saved={ep_file.name}")
    finally:
        backend.close()

    print(f"[DONE] Saved {args.episodes} episodes ({success_count} succeeded) to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
