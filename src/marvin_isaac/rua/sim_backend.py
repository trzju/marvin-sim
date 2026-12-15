"""Unified simulation backend interface supporting live Isaac Lab and offline KinematicMockBackend."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

import numpy as np

from marvin_isaac.envs.scene_cfg import DEFAULT_TABLETOP_LAYOUT, TabletopTaskLayout
from marvin_isaac.kinematics import ArmSide, MarvinProKinematics
from marvin_isaac.robots import LEFT_ARM_JOINT_NAMES, MARVIN_PRO_M6_SPEC, RIGHT_ARM_JOINT_NAMES
from marvin_isaac.rua.perception import HEAD_REALSENSE_CAMERA, PinholeCameraModel, render_synthetic_tabletop_rgbd

TaskName = Literal["grasp", "place", "handover"]


class SimBackend(ABC):
    """Common step/observation interface across Isaac Lab GPU runtime and offline kinematic runtime."""

    task: TaskName

    @abstractmethod
    def reset(self, seed: int | None = None) -> dict[str, Any]: ...

    @abstractmethod
    def get_state(self) -> dict[str, Any]: ...

    @abstractmethod
    def step_ee_delta_14d(self, action_14d: np.ndarray) -> dict[str, Any]: ...

    @abstractmethod
    def step_joint_targets_16d(self, targets_16d: np.ndarray) -> dict[str, Any]: ...

    @abstractmethod
    def close(self) -> None: ...


class KinematicMockBackend(SimBackend):
    """Deterministic CPU kinematic & grasp-attachment simulator for Marvin Pro.

    Executes the exact 7-DOF M6_CCS kinematics, gripper attachment/handover mechanics,
    and pinhole `head_realsense` RGB-D projection so VLA & RUA pipelines can be tested
    and debugged anywhere without requiring a local RTX Isaac Sim installation.
    """

    def __init__(
        self,
        task: TaskName = "grasp",
        layout: TabletopTaskLayout = DEFAULT_TABLETOP_LAYOUT,
        camera: PinholeCameraModel = HEAD_REALSENSE_CAMERA,
    ) -> None:
        self.task: TaskName = task
        self.layout = layout
        self.camera = camera
        self.kinematics = MarvinProKinematics(include_gripper_eef_offset=True)

        self._q_left = self.kinematics.default_home("left")
        self._q_right = self.kinematics.default_home("right")
        self._grip_left: float = 1.0  # 1.0 = open, 0.0 = closed
        self._grip_right: float = 1.0
        self._cube_pos = np.array(self.layout.cube_init_pos, dtype=np.float64)
        self._attached_to: ArmSide | None = None
        self._ever_held_by_left: bool = False
        self._ever_held_by_right: bool = False
        self._step_count: int = 0
        self._grasp_radius_m: float = 0.048

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        self._q_left = self.kinematics.default_home("left")
        self._q_right = self.kinematics.default_home("right")
        self._grip_left = 1.0
        self._grip_right = 1.0
        self._attached_to = None
        self._ever_held_by_left = False
        self._ever_held_by_right = False
        self._step_count = 0

        dx = float(rng.uniform(-0.04, 0.04)) if seed is not None else 0.0
        if self.task == "handover":
            dy = float(rng.uniform(0.14, 0.22)) if seed is not None else 0.18
        else:
            dy = float(rng.uniform(0.08, 0.20)) if seed is not None else 0.16
        self._cube_pos = np.array(
            [
                self.layout.cube_init_pos[0] + dx,
                dy,
                self.layout.table_surface_z + self.layout.cube_size[2] * 0.5,
            ],
            dtype=np.float64,
        )
        return self.get_state()

    def step_ee_delta_14d(self, action_14d: np.ndarray) -> dict[str, Any]:
        a = np.asarray(action_14d, dtype=np.float64)
        if a.shape != (14,):
            raise ValueError(f"Expected (14,) action, got {a.shape}")
        self._q_left = self.kinematics.step_differential_ik("left", self._q_left, a[:6])
        self._q_right = self.kinematics.step_differential_ik("right", self._q_right, a[7:13])
        self._grip_left = float(np.clip(a[6], 0.0, 1.0))
        self._grip_right = float(np.clip(a[13], 0.0, 1.0))
        self._update_object_attachment()
        self._step_count += 1
        return self.get_state()

    def step_joint_targets_16d(self, targets_16d: np.ndarray) -> dict[str, Any]:
        t = np.asarray(targets_16d, dtype=np.float64)
        if t.shape != (16,):
            raise ValueError(f"Expected (16,) joint target, got {t.shape}")
        # Smooth slew-rate limited step toward joint target
        dq_l = np.clip(self.kinematics.clamp_joints(t[:7]) - self._q_left, -0.15, 0.15)
        dq_r = np.clip(self.kinematics.clamp_joints(t[8:15]) - self._q_right, -0.15, 0.15)
        self._q_left = self.kinematics.clamp_joints(self._q_left + dq_l)
        self._q_right = self.kinematics.clamp_joints(self._q_right + dq_r)
        self._grip_left = float(np.clip(t[7], 0.0, 1.0))
        self._grip_right = float(np.clip(t[15], 0.0, 1.0))
        self._update_object_attachment()
        self._step_count += 1
        return self.get_state()

    def _update_object_attachment(self) -> None:
        l_pos, _, _ = self.kinematics.forward_kinematics("left", self._q_left)
        r_pos, _, _ = self.kinematics.forward_kinematics("right", self._q_right)
        l_closed = self._grip_left < 0.35
        r_closed = self._grip_right < 0.35
        l_near = float(np.linalg.norm(l_pos - self._cube_pos)) <= self._grasp_radius_m
        r_near = float(np.linalg.norm(r_pos - self._cube_pos)) <= self._grasp_radius_m

        if self._attached_to == "left":
            if not l_closed:
                if r_closed and r_near:
                    self._attached_to = "right"
                    self._ever_held_by_right = True
                else:
                    self._attached_to = None
            else:
                self._cube_pos = l_pos.copy()
                if r_closed and r_near:
                    self._ever_held_by_right = True
        elif self._attached_to == "right":
            if not r_closed:
                if l_closed and l_near:
                    self._attached_to = "left"
                    self._ever_held_by_left = True
                else:
                    self._attached_to = None
            else:
                self._cube_pos = r_pos.copy()
                if l_closed and l_near:
                    self._ever_held_by_left = True
        else:
            if l_closed and l_near:
                self._attached_to = "left"
                self._ever_held_by_left = True
                self._cube_pos = l_pos.copy()
            elif r_closed and r_near:
                self._attached_to = "right"
                self._ever_held_by_right = True
                self._cube_pos = r_pos.copy()

        # When unattached, settle onto tabletop or floor
        if self._attached_to is None:
            resting_z = self.layout.table_surface_z + self.layout.cube_size[2] * 0.5
            on_table_xy = (
                0.17 <= self._cube_pos[0] <= 0.87 and abs(self._cube_pos[1]) <= 0.55
            )
            self._cube_pos[2] = resting_z if on_table_xy else 0.024

    def _evaluate_task_success(self) -> bool:
        if self.task == "grasp":
            return bool(self._cube_pos[2] > 0.86 and self._attached_to is not None)

        goal_xy = np.asarray(self.layout.goal_zone_pos[:2], dtype=np.float64)
        xy_dist = float(np.linalg.norm(self._cube_pos[:2] - goal_xy))
        on_goal = xy_dist <= 0.075 and 0.75 <= self._cube_pos[2] <= 0.83 and self._attached_to is None
        if self.task == "place":
            return bool(on_goal)
        # `handover` requires both arms to have held the object before final placement
        return bool(on_goal and self._ever_held_by_left and self._ever_held_by_right)

    def get_state(self) -> dict[str, Any]:
        l_pos, l_quat, _ = self.kinematics.forward_kinematics("left", self._q_left)
        r_pos, r_quat, _ = self.kinematics.forward_kinematics("right", self._q_right)
        qpos_16d = np.concatenate([self._q_left, [self._grip_left], self._q_right, [self._grip_right]])
        rgb, depth = render_synthetic_tabletop_rgbd(
            camera=self.camera,
            cube_pos=self._cube_pos,
            goal_pos=np.asarray(self.layout.goal_zone_pos),
            left_ee_pos=l_pos,
            right_ee_pos=r_pos,
            table_z=self.layout.table_surface_z,
        )
        return {
            "step_count": self._step_count,
            "sim_time_s": round(self._step_count * 0.04, 4),
            "task": self.task,
            "qpos_16d": qpos_16d,
            "left_arm_q": self._q_left.copy(),
            "right_arm_q": self._q_right.copy(),
            "left_gripper_opening": self._grip_left,
            "right_gripper_opening": self._grip_right,
            "left_ee_pos": l_pos,
            "left_ee_quat_wxyz": l_quat,
            "right_ee_pos": r_pos,
            "right_ee_quat_wxyz": r_quat,
            "target_cube_pos": self._cube_pos.copy(),
            "goal_zone_pos": np.asarray(self.layout.goal_zone_pos, dtype=np.float64),
            "attached_to": self._attached_to,
            "ever_held_by_left": self._ever_held_by_left,
            "ever_held_by_right": self._ever_held_by_right,
            "task_success": self._evaluate_task_success(),
            "head_rgb": rgb,
            "head_depth": depth,
        }

    def close(self) -> None:
        return None


class IsaacLabBackend(SimBackend):
    """Live NVIDIA Isaac Lab `ManagerBasedRLEnv` backend for GPU workstations/servers."""

    def __init__(
        self,
        task: TaskName = "grasp",
        headless: bool = True,
        assets_dir: Path | str | None = None,
    ) -> None:
        self.task: TaskName = task
        self._kinematics = MarvinProKinematics(include_gripper_eef_offset=True)

        try:
            from isaaclab.app import AppLauncher
        except ImportError:
            from omni.isaac.lab.app import AppLauncher  # type: ignore[no-redef]

        self._app_launcher = AppLauncher(headless=headless, enable_cameras=True)
        self._sim_app = self._app_launcher.app

        import torch

        from marvin_isaac._isaaclab_compat import import_isaaclab_submodule
        from marvin_isaac.envs import build_marvin_env_cfg

        self._torch = torch
        envs_mod = import_isaaclab_submodule("envs")
        cfg = build_marvin_env_cfg(
            task_type=task,
            control_mode="ik_rel",
            num_envs=1,
            enable_cameras=True,
            assets_dir=assets_dir,
        )
        self._env = envs_mod.ManagerBasedRLEnv(cfg=cfg)
        self._step_count = 0

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        if seed is not None:
            self._env.seed(seed)
        self._env.reset()
        self._step_count = 0
        return self.get_state()

    def step_ee_delta_14d(self, action_14d: np.ndarray) -> dict[str, Any]:
        a = np.asarray(action_14d, dtype=np.float32).copy()
        a[6] = a[6] * 2.0 - 1.0
        a[13] = a[13] * 2.0 - 1.0
        act_t = self._torch.tensor(a, dtype=self._torch.float32, device=self._env.device).unsqueeze(0)
        self._env.step(act_t)
        self._step_count += 1
        return self.get_state()

    def step_joint_targets_16d(self, targets_16d: np.ndarray) -> dict[str, Any]:
        state = self.get_state()
        q_l_curr = state["left_arm_q"]
        q_r_curr = state["right_arm_q"]
        l_curr_p, _, _ = self._kinematics.forward_kinematics("left", q_l_curr)
        r_curr_p, _, _ = self._kinematics.forward_kinematics("right", q_r_curr)
        l_tgt_p, _, _ = self._kinematics.forward_kinematics("left", targets_16d[:7])
        r_tgt_p, _, _ = self._kinematics.forward_kinematics("right", targets_16d[8:15])
        act_14d = np.concatenate(
            [
                np.clip(l_tgt_p - l_curr_p, -0.04, 0.04),
                np.zeros(3),
                [float(targets_16d[7])],
                np.clip(r_tgt_p - r_curr_p, -0.04, 0.04),
                np.zeros(3),
                [float(targets_16d[15])],
            ]
        )
        return self.step_ee_delta_14d(act_14d)

    def get_state(self) -> dict[str, Any]:
        from marvin_isaac.envs import mdp as custom_mdp

        robot = self._env.scene["robot"]
        root_w = robot.data.root_pos_w[0, :3].cpu().numpy()
        l_ids = robot.find_joints(list(LEFT_ARM_JOINT_NAMES))[0]
        r_ids = robot.find_joints(list(RIGHT_ARM_JOINT_NAMES))[0]
        g_ids = robot.find_joints(["left_gripper_joint", "right_gripper_joint"])[0]

        q_l = robot.data.joint_pos[0, l_ids].cpu().numpy().astype(np.float64)
        q_r = robot.data.joint_pos[0, r_ids].cpu().numpy().astype(np.float64)
        g_raw = robot.data.joint_pos[0, g_ids].cpu().numpy().astype(np.float64)
        g_l = MARVIN_PRO_M6_SPEC.joint_pos_to_opening(float(g_raw[0]))
        g_r = MARVIN_PRO_M6_SPEC.joint_pos_to_opening(float(g_raw[1]))

        l_pos, l_quat, _ = self._kinematics.forward_kinematics("left", q_l)
        r_pos, r_quat, _ = self._kinematics.forward_kinematics("right", q_r)
        cube_pos = self._env.scene["target_cube"].data.root_pos_w[0, :3].cpu().numpy() - root_w
        cam = self._env.scene.sensors["head_realsense"]
        rgb = cam.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)
        depth = cam.data.output["distance_to_image_plane"][0].cpu().numpy().astype(np.float32)
        if depth.ndim == 2:
            depth = depth[..., None]

        if self.task == "grasp":
            success = bool(custom_mdp.object_is_lifted(self._env)[0].item() > 0.5)
        else:
            success = bool(custom_mdp.object_reached_goal_zone(self._env)[0].item())

        return {
            "step_count": self._step_count,
            "sim_time_s": round(self._step_count * 0.04, 4),
            "task": self.task,
            "qpos_16d": np.concatenate([q_l, [g_l], q_r, [g_r]]),
            "left_arm_q": q_l,
            "right_arm_q": q_r,
            "left_gripper_opening": g_l,
            "right_gripper_opening": g_r,
            "left_ee_pos": l_pos,
            "left_ee_quat_wxyz": l_quat,
            "right_ee_pos": r_pos,
            "right_ee_quat_wxyz": r_quat,
            "target_cube_pos": cube_pos.astype(np.float64),
            "goal_zone_pos": np.asarray(DEFAULT_TABLETOP_LAYOUT.goal_zone_pos, dtype=np.float64),
            "attached_to": None,
            "task_success": success,
            "head_rgb": rgb,
            "head_depth": depth,
        }

    def close(self) -> None:
        self._env.close()
        self._sim_app.close()


def create_sim_backend(
    backend_name: Literal["kinematic", "isaaclab"] = "kinematic",
    task: TaskName = "grasp",
    headless: bool = True,
    assets_dir: Path | str | None = None,
) -> SimBackend:
    if backend_name == "kinematic":
        return KinematicMockBackend(task=task)
    if backend_name == "isaaclab":
        return IsaacLabBackend(task=task, headless=headless, assets_dir=assets_dir)
    raise ValueError(f"Unknown backend: {backend_name}")
