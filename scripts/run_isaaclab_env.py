#!/usr/bin/env python3
"""Launch Tianji Marvin Pro Dual-Arm Environment in NVIDIA Isaac Lab.

Usage (inside an Isaac Lab Python environment after running `python scripts/fetch_assets.py`):
    python scripts/run_isaaclab_env.py --task grasp --mode scripted_grasp --enable_cameras
    python scripts/run_isaaclab_env.py --task handover --mode scripted_handover --headless --enable_cameras
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Tianji Marvin Pro Bimanual Isaac Lab Environment.")
    parser.add_argument("--task", choices=["grasp", "place", "handover"], default="grasp")
    parser.add_argument("--control-mode", choices=["ik_rel", "joint_pos"], default="ik_rel")
    parser.add_argument("--arm-variant", choices=["M6_CCS", "M6S_Lite_CCS"], default="M6_CCS")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument(
        "--mode",
        choices=["zero", "sinusoid", "scripted_grasp", "scripted_handover"],
        default="scripted_grasp",
        help="Rollout controller policy to execute",
    )
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--assets-dir", type=Path, default=PROJECT_ROOT / "assets")
    parser.add_argument("--enable-stereo", action="store_true", help="Also enable left/right SHW5G head cameras")
    return parser


def main() -> int:
    parser = build_parser()
    # Attach Isaac Lab AppLauncher CLI flags (--headless, --enable_cameras, --device, etc.)
    try:
        from isaaclab.app import AppLauncher
    except ImportError:
        try:
            from omni.isaac.lab.app import AppLauncher  # type: ignore[no-redef]
        except ImportError:
            print(
                "[ERROR] Isaac Lab (`isaaclab` or `omni.isaac.lab`) is not installed in this Python interpreter.\n"
                "  - On your GPU server/workstation: activate your Isaac Lab conda/venv environment first.\n"
                "  - Locally without Isaac Sim: run `pytest` or `python scripts/serve_rua_env.py --backend kinematic`.",
                file=sys.stderr,
            )
            return 1

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    usd_file = (
        args.assets_dir.resolve()
        / "robot_usds/manipulators/Tianji/Marvin_Pro/Marvin_Pro.usda"
    )
    if not usd_file.exists():
        print(
            f"[ERROR] Marvin Pro USD asset not found at {usd_file}.\n"
            "Run `python scripts/fetch_assets.py` first to sparse-checkout the official USD files.",
            file=sys.stderr,
        )
        return 2

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    try:
        import math
        import torch

        from marvin_isaac._isaaclab_compat import import_isaaclab_submodule
        from marvin_isaac.envs import build_marvin_env_cfg
        from marvin_isaac.vla.policy_client import ScriptedBimanualExpertPolicy

        envs_mod = import_isaaclab_submodule("envs")
        ManagerBasedRLEnv = envs_mod.ManagerBasedRLEnv

        env_cfg = build_marvin_env_cfg(
            task_type=args.task,
            control_mode=args.control_mode,
            arm_variant=args.arm_variant,
            num_envs=args.num_envs,
            enable_cameras=bool(getattr(args, "enable_cameras", False)),
            enable_stereo_cameras=args.enable_stereo,
            assets_dir=args.assets_dir,
        )
        env = ManagerBasedRLEnv(cfg=env_cfg)
        obs, _ = env.reset()

        expert = ScriptedBimanualExpertPolicy(task=args.task)
        action_dim = env.action_manager.total_action_dim
        print(f"[INFO] Environment started: task={args.task}, num_envs={args.num_envs}, action_dim={action_dim}")

        for step_idx in range(args.steps):
            if not simulation_app.is_running():
                break
            if args.mode == "zero":
                actions = torch.zeros((env.num_envs, action_dim), device=env.device)
                # Keep grippers open (+1 for BinaryJointPositionActionCfg)
                if action_dim == 14:
                    actions[:, 6] = 1.0
                    actions[:, 13] = 1.0
                elif action_dim == 16:
                    actions[:, 7] = 1.0
                    actions[:, 15] = 1.0
            elif args.mode == "sinusoid":
                actions = torch.zeros((env.num_envs, action_dim), device=env.device)
                phase = 0.015 * math.sin(2.0 * math.pi * step_idx / 80.0)
                actions[:, 0] = phase
                actions[:, 6 if action_dim == 14 else 7] = 1.0
                actions[:, (7 if action_dim == 14 else 8)] = phase
                actions[:, -1] = 1.0
            else:
                # Scripted expert policy using live object & EE state
                robot = env.scene["robot"]
                cube_pos = (env.scene["target_cube"].data.root_pos_w[:, :3] - robot.data.root_pos_w[:, :3])[0].cpu().numpy()
                left_idx = robot.find_bodies("left_link7")[0][0]
                right_idx = robot.find_bodies("right_link7")[0][0]
                left_pos = (robot.data.body_pos_w[0, left_idx, :3] - robot.data.root_pos_w[0, :3]).cpu().numpy()
                right_pos = (robot.data.body_pos_w[0, right_idx, :3] - robot.data.root_pos_w[0, :3]).cpu().numpy()
                act_14d = expert.compute_action_14d(
                    step_idx=step_idx,
                    left_ee_pos=left_pos,
                    right_ee_pos=right_pos,
                    cube_pos=cube_pos,
                )
                act_tensor = torch.tensor(act_14d, dtype=torch.float32, device=env.device).unsqueeze(0)
                # Map gripper [0..1] to BinaryJointPositionActionCfg (>0 open, <0 close)
                act_tensor[:, 6] = act_tensor[:, 6] * 2.0 - 1.0
                act_tensor[:, 13] = act_tensor[:, 13] * 2.0 - 1.0
                actions = act_tensor.repeat(env.num_envs, 1)

            obs, rew, terminated, truncated, _ = env.step(actions)
            if (terminated | truncated).any():
                expert.reset()
                obs, _ = env.reset()

        env.close()
    finally:
        simulation_app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
