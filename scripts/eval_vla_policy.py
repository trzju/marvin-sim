#!/usr/bin/env python3
"""Evaluate a VLA Policy (HTTP server or built-in scripted baseline) on Marvin Pro tasks."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from marvin_isaac.envs import REGISTERED_TASK_SPECS
from marvin_isaac.rua.sim_backend import create_sim_backend
from marvin_isaac.vla import ActionChunkBuffer, HTTPVLAPolicyClient, ScriptedBimanualExpertPolicy, VLAActionCodec


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate VLA policy on Tianji Marvin Pro simulation.")
    parser.add_argument("--backend", choices=["kinematic", "isaaclab"], default="kinematic")
    parser.add_argument("--task", choices=["grasp", "place", "handover"], default="grasp")
    parser.add_argument("--policy", choices=["http", "scripted"], default="scripted")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/act")
    parser.add_argument("--action-mode", choices=["ee_delta_14d", "ee_delta_16d"], default="ee_delta_14d")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--headless", action="store_true", default=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    codec = VLAActionCodec(mode=args.action_mode)
    backend = create_sim_backend(args.backend, task=args.task, headless=args.headless)
    instruction = {
        "grasp": REGISTERED_TASK_SPECS["Isaac-MarvinPro-Grasp-IK-Rel-v0"].default_instruction,
        "place": REGISTERED_TASK_SPECS["Isaac-MarvinPro-Place-IK-Rel-v0"].default_instruction,
        "handover": REGISTERED_TASK_SPECS["Isaac-MarvinPro-Handover-IK-Rel-v0"].default_instruction,
    }[args.task]

    client = (
        HTTPVLAPolicyClient(
            endpoint=args.endpoint,
            codec=codec,
            chunk_buffer=ActionChunkBuffer(chunk_horizon=16, execute_horizon=8),
        )
        if args.policy == "http"
        else None
    )

    successes = 0
    try:
        for ep in range(args.episodes):
            state = backend.reset(seed=args.seed + ep)
            expert = ScriptedBimanualExpertPolicy(task=args.task)
            if client is not None:
                client.reset()

            succeeded = False
            for step_idx in range(args.max_steps):
                if client is not None:
                    vla_act = client.predict_action(
                        instruction=instruction,
                        qpos_16d=np.asarray(state["qpos_16d"]),
                        rgb_images={"head_realsense": state["head_rgb"]},
                    )
                    act_14d = codec.to_isaac_ik_rel_14d(vla_act, binary_gripper_sign=False)
                else:
                    act_14d = expert.compute_action_14d(
                        step_idx=step_idx,
                        left_ee_pos=np.asarray(state["left_ee_pos"]),
                        right_ee_pos=np.asarray(state["right_ee_pos"]),
                        cube_pos=np.asarray(state["target_cube_pos"]),
                    )
                state = backend.step_ee_delta_14d(act_14d)
                if state["task_success"]:
                    succeeded = True
                    break

            successes += int(succeeded)
            print(f"[Eval {ep + 1}/{args.episodes}] task={args.task} policy={args.policy} success={succeeded}")
    finally:
        backend.close()

    rate = successes / max(args.episodes, 1)
    print(f"[SUMMARY] Success rate: {successes}/{args.episodes} ({rate:.1%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
