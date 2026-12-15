"""Closed-loop bimanual manipulation skill primitives for Marvin Pro RUA agents."""

from __future__ import annotations

from typing import Any

import numpy as np

from marvin_isaac.kinematics import ArmSide
from marvin_isaac.rua.sim_backend import SimBackend

WORKSPACE_MIN_XYZ = np.array([0.18, -0.55, 0.74], dtype=np.float64)
WORKSPACE_MAX_XYZ = np.array([0.85, 0.55, 1.35], dtype=np.float64)


def clamp_workspace_xyz(xyz: np.ndarray) -> tuple[np.ndarray, bool]:
    arr = np.asarray(xyz, dtype=np.float64)
    clamped = np.clip(arr, WORKSPACE_MIN_XYZ, WORKSPACE_MAX_XYZ)
    was_clamped = not np.allclose(arr, clamped, atol=1e-6)
    return clamped, was_clamped


class BimanualPrimitives:
    """Bounded, collision-aware tabletop motion and grasping primitives over `SimBackend`."""

    def __init__(self, backend: SimBackend, max_step_m: float = 0.032) -> None:
        self.backend = backend
        self.max_step_m = max_step_m

    def move_arm_ee(
        self,
        arm: ArmSide,
        target_xyz: list[float] | np.ndarray,
        max_steps: int = 55,
        tol_m: float = 0.014,
    ) -> dict[str, Any]:
        target, was_clamped = clamp_workspace_xyz(np.asarray(target_xyz, dtype=np.float64))
        state = self.backend.get_state()
        steps_taken = 0
        for _ in range(max_steps):
            ee_key = "left_ee_pos" if arm == "left" else "right_ee_pos"
            curr = np.asarray(state[ee_key], dtype=np.float64)
            err = target - curr
            dist = float(np.linalg.norm(err))
            if dist <= tol_m:
                break
            step_vec = (err / dist) * min(dist * 0.7, self.max_step_m)
            l_grip = float(state["left_gripper_opening"])
            r_grip = float(state["right_gripper_opening"])
            act_14d = np.zeros(14, dtype=np.float64)
            act_14d[6] = l_grip
            act_14d[13] = r_grip
            if arm == "left":
                act_14d[:3] = step_vec
            else:
                act_14d[7:10] = step_vec
            state = self.backend.step_ee_delta_14d(act_14d)
            steps_taken += 1

        ee_final = np.asarray(state["left_ee_pos" if arm == "left" else "right_ee_pos"], dtype=np.float64)
        final_err = float(np.linalg.norm(target - ee_final))
        return {
            "converged": final_err <= (tol_m * 1.6),
            "steps_executed": steps_taken,
            "final_ee_pos": ee_final.round(4).tolist(),
            "target_xyz": target.round(4).tolist(),
            "position_error_m": round(final_err, 5),
            "workspace_clamped": was_clamped,
        }

    def set_gripper(self, arm: ArmSide, opening: float, settle_steps: int = 5) -> dict[str, Any]:
        val = float(np.clip(opening, 0.0, 1.0))
        state = self.backend.get_state()
        for _ in range(max(1, settle_steps)):
            act_14d = np.zeros(14, dtype=np.float64)
            act_14d[6] = val if arm == "left" else float(state["left_gripper_opening"])
            act_14d[13] = val if arm == "right" else float(state["right_gripper_opening"])
            state = self.backend.step_ee_delta_14d(act_14d)
        return {
            "arm": arm,
            "commanded_opening": val,
            "steps_executed": max(1, settle_steps),
            "attached_to": state.get("attached_to"),
        }

    def grasp_at_3d(
        self,
        arm: ArmSide,
        target_xyz: list[float] | np.ndarray,
        approach_height_m: float = 0.10,
        lift_height_m: float = 0.14,
    ) -> dict[str, Any]:
        tgt = np.asarray(target_xyz, dtype=np.float64)
        self.set_gripper(arm, 1.0, settle_steps=2)
        pre_res = self.move_arm_ee(arm, tgt + np.array([0.0, 0.0, approach_height_m]))
        desc_res = self.move_arm_ee(arm, tgt, tol_m=0.015)
        self.set_gripper(arm, 0.0, settle_steps=6)
        lift_res = self.move_arm_ee(arm, tgt + np.array([0.0, 0.0, lift_height_m]))
        state = self.backend.get_state()
        cube_z = float(state["target_cube_pos"][2])
        grasped = cube_z > (self.backend.get_state()["goal_zone_pos"][2] + 0.06)
        return {
            "arm": arm,
            "grasped_and_lifted": bool(grasped),
            "cube_pos_after": np.asarray(state["target_cube_pos"]).round(4).tolist(),
            "steps_executed": pre_res["steps_executed"] + desc_res["steps_executed"] + lift_res["steps_executed"] + 8,
        }

    def place_at_3d(
        self,
        arm: ArmSide,
        target_xyz: list[float] | np.ndarray,
        approach_height_m: float = 0.14,
        release_height_offset_m: float = 0.03,
    ) -> dict[str, Any]:
        tgt = np.asarray(target_xyz, dtype=np.float64)
        above_res = self.move_arm_ee(arm, tgt + np.array([0.0, 0.0, approach_height_m]))
        lower_res = self.move_arm_ee(arm, tgt + np.array([0.0, 0.0, release_height_offset_m]))
        self.set_gripper(arm, 1.0, settle_steps=5)
        retreat_res = self.move_arm_ee(arm, tgt + np.array([0.0, 0.0, approach_height_m]))
        state = self.backend.get_state()
        return {
            "arm": arm,
            "cube_pos_after": np.asarray(state["target_cube_pos"]).round(4).tolist(),
            "task_success": bool(state["task_success"]),
            "steps_executed": (
                above_res["steps_executed"] + lower_res["steps_executed"] + retreat_res["steps_executed"] + 5
            ),
        }

    def bimanual_handover(
        self,
        source_arm: ArmSide = "left",
        target_arm: ArmSide = "right",
        handover_xyz: list[float] | np.ndarray = (0.46, 0.0, 0.94),
    ) -> dict[str, Any]:
        if source_arm == target_arm:
            raise ValueError("source_arm and target_arm must be distinct ('left' vs 'right')")
        mid = np.asarray(handover_xyz, dtype=np.float64)
        lateral_offset = np.array([0.0, -0.08 if target_arm == "right" else 0.08, 0.0])

        self.set_gripper(target_arm, 1.0, settle_steps=2)
        r1 = self.move_arm_ee(source_arm, mid)
        r2 = self.move_arm_ee(target_arm, mid + lateral_offset)
        r3 = self.move_arm_ee(target_arm, mid, tol_m=0.016)
        # Dual-grasp overlap before releasing source arm
        self.set_gripper(target_arm, 0.0, settle_steps=5)
        self.set_gripper(source_arm, 1.0, settle_steps=5)
        retreat_offset = np.array([0.0, 0.14 if source_arm == "left" else -0.14, 0.04])
        r4 = self.move_arm_ee(source_arm, mid + retreat_offset)

        state = self.backend.get_state()
        return {
            "source_arm": source_arm,
            "target_arm": target_arm,
            "handover_point": mid.round(4).tolist(),
            "attached_to": state.get("attached_to"),
            "cube_pos_after": np.asarray(state["target_cube_pos"]).round(4).tolist(),
            "steps_executed": (
                r1["steps_executed"] + r2["steps_executed"] + r3["steps_executed"] + r4["steps_executed"] + 12
            ),
        }

    def home_arms(self) -> dict[str, Any]:
        from marvin_isaac.kinematics import MarvinProKinematics

        kin = MarvinProKinematics()
        l_home, _, _ = kin.forward_kinematics("left", kin.default_home("left"))
        r_home, _, _ = kin.forward_kinematics("right", kin.default_home("right"))
        r_l = self.move_arm_ee("left", l_home)
        r_r = self.move_arm_ee("right", r_home)
        return {
            "left_ee_pos": r_l["final_ee_pos"],
            "right_ee_pos": r_r["final_ee_pos"],
            "steps_executed": r_l["steps_executed"] + r_r["steps_executed"],
        }
