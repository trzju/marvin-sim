"""Exact SE(3) kinematics and damped-least-squares Differential IK for Tianji Marvin Pro."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np

ArmSide = Literal["left", "right"]

PI = math.pi
DEG2RAD = PI / 180.0


@dataclass(frozen=True)
class JointTransformSpec:
    """Fixed parent-to-joint origin transform followed by rotation around local +Z."""

    name: str
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    lower: float
    upper: float
    effort: float
    velocity: float


# Exact M6_CCS 7-DOF joint chain from `fiveages-sim/robot-descriptions-tianji/m6_ccs_description/xacro/arm.xacro`
M6_CCS_JOINT_CHAIN: tuple[JointTransformSpec, ...] = (
    JointTransformSpec("joint1", (0.0, 0.0, 0.1745), (0.0, 0.0, 0.0), -178.0 * DEG2RAD, 178.0 * DEG2RAD, 108.0, PI),
    JointTransformSpec("joint2", (0.0, 0.0, 0.0), (PI / 2.0, 0.0, 0.0), -118.0 * DEG2RAD, 118.0 * DEG2RAD, 108.0, PI),
    JointTransformSpec("joint3", (0.0, 0.287, 0.0), (-PI / 2.0, 0.0, 0.0), -168.0 * DEG2RAD, 168.0 * DEG2RAD, 66.0, PI),
    JointTransformSpec("joint4", (0.018, 0.0, 0.0), (-PI / 2.0, 0.0, PI), -143.0 * DEG2RAD, 58.0 * DEG2RAD, 66.0, PI),
    JointTransformSpec("joint5", (0.018, -0.314, 0.0), (-PI / 2.0, 0.0, PI), -168.0 * DEG2RAD, 168.0 * DEG2RAD, 18.0, PI),
    JointTransformSpec("joint6", (0.0, 0.0, 0.0), (PI / 2.0, -PI / 2.0, 0.0), -58.0 * DEG2RAD, 58.0 * DEG2RAD, 18.0, PI),
    JointTransformSpec("joint7", (0.0, 0.0, 0.0), (PI / 2.0, -PI / 2.0, 0.0), -78.0 * DEG2RAD, 78.0 * DEG2RAD, 18.0, PI),
)

# Exact arm mounts on /Marvin_Pro/base_link/arm_base from `Marvin_Pro.usda`
LEFT_MOUNT_POS = np.array([0.0, 0.026, 1.121], dtype=np.float64)
LEFT_MOUNT_QUAT_WXYZ = np.array([0.7071067811865476, -0.7071067811865475, 0.0, 0.0], dtype=np.float64)

RIGHT_MOUNT_POS = np.array([0.0, -0.026, 1.121], dtype=np.float64)
RIGHT_MOUNT_QUAT_WXYZ = np.array([0.7071067811865476, 0.7071067811865475, 0.0, 0.0], dtype=np.float64)

# Fixed link7 -> tcp transform (`arm.xacro`: xyz="0 -0.095 0" rpy="pi/2 -pi/2 0")
TCP_XYZ = (0.0, -0.095, 0.0)
TCP_RPY = (PI / 2.0, -PI / 2.0, 0.0)

# Fixed tcp -> Marvin Gripper `eef` grasp center (`Marvin gripper/payloads/base.usda`: z = +0.150 m)
MARVIN_GRIPPER_EEF_XYZ = (0.0, 0.0, 0.150)

# Sagittal reflection signs across Y=0: odd roll joints invert (-1), even pitch joints preserve (+1)
MIRROR_JOINT_SIGNS = np.array([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)

# Ready/home joint angles (7-DOF each) hovering symmetrically at (0.623, +-0.179, 0.962) m above tabletop
DEFAULT_HOME_LEFT = np.array([0.25, -0.55, 0.0, -1.35, 0.0, -0.45, 0.0], dtype=np.float64)
DEFAULT_HOME_RIGHT = DEFAULT_HOME_LEFT * MIRROR_JOINT_SIGNS


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert URDF roll-pitch-yaw (extrinsic XYZ / intrinsic ZYX) to a 3x3 rotation matrix."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    """Convert quaternion (w, x, y, z) to a 3x3 rotation matrix."""
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def matrix_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to unit quaternion (w, x, y, z) with w >= 0."""
    m = np.asarray(rot, dtype=np.float64)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q /= np.linalg.norm(q)
    if q[0] < 0.0:
        q = -q
    return q


def rotvec_to_matrix(rotvec: np.ndarray) -> np.ndarray:
    """Exponential map so(3) -> SO(3) via Rodrigues' formula."""
    rv = np.asarray(rotvec, dtype=np.float64)
    angle = float(np.linalg.norm(rv))
    if angle < 1e-10:
        return np.eye(3, dtype=np.float64)
    axis = rv / angle
    kx, ky, kz = axis
    k_mat = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(angle) * k_mat + (1.0 - math.cos(angle)) * (k_mat @ k_mat)


def rotation_error_world(rot_current: np.ndarray, rot_target: np.ndarray) -> np.ndarray:
    """Compute 3D axis-angle orientation error in base/world frame from current to target SO(3)."""
    r_err = rot_target @ rot_current.T
    cos_theta = float(np.clip((np.trace(r_err) - 1.0) * 0.5, -1.0, 1.0))
    theta = math.acos(cos_theta)
    if theta < 1e-7:
        return 0.5 * np.array(
            [r_err[2, 1] - r_err[1, 2], r_err[0, 2] - r_err[2, 0], r_err[1, 0] - r_err[0, 1]],
            dtype=np.float64,
        )
    if PI - theta < 1e-4:
        # Near 180 deg singularity: extract axis from symmetric part
        diag = np.clip((np.diag(r_err) + 1.0) * 0.5, 0.0, 1.0)
        axis = np.sqrt(diag)
        if r_err[2, 1] - r_err[1, 2] < 0:
            axis[0] = -axis[0]
        if r_err[0, 2] - r_err[2, 0] < 0:
            axis[1] = -axis[1]
        if r_err[1, 0] - r_err[0, 1] < 0:
            axis[2] = -axis[2]
        n = np.linalg.norm(axis)
        return (axis / max(n, 1e-8)) * theta
    skew = np.array(
        [r_err[2, 1] - r_err[1, 2], r_err[0, 2] - r_err[2, 0], r_err[1, 0] - r_err[0, 1]],
        dtype=np.float64,
    )
    return (theta / (2.0 * math.sin(theta))) * skew


def _make_se3(rot: np.ndarray, pos: tuple[float, float, float] | np.ndarray) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = rot
    t[:3, 3] = pos
    return t


def _rot_z(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array(
        [
            [c, -s, 0.0, 0.0],
            [s, c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


class MarvinProKinematics:
    """Exact dual-arm FK, geometric Jacobian, and DLS Differential IK for Marvin Pro."""

    def __init__(self, include_gripper_eef_offset: bool = True) -> None:
        self.include_gripper_eef_offset = include_gripper_eef_offset
        self.joint_lower = np.array([j.lower for j in M6_CCS_JOINT_CHAIN], dtype=np.float64)
        self.joint_upper = np.array([j.upper for j in M6_CCS_JOINT_CHAIN], dtype=np.float64)
        self.joint_effort = np.array([j.effort for j in M6_CCS_JOINT_CHAIN], dtype=np.float64)
        self.joint_velocity = np.array([j.velocity for j in M6_CCS_JOINT_CHAIN], dtype=np.float64)

        self._mount_se3: dict[ArmSide, np.ndarray] = {
            "left": _make_se3(quat_wxyz_to_matrix(LEFT_MOUNT_QUAT_WXYZ), LEFT_MOUNT_POS),
            "right": _make_se3(quat_wxyz_to_matrix(RIGHT_MOUNT_QUAT_WXYZ), RIGHT_MOUNT_POS),
        }
        self._joint_origins: tuple[np.ndarray, ...] = tuple(
            _make_se3(rpy_to_matrix(*j.rpy), j.xyz) for j in M6_CCS_JOINT_CHAIN
        )
        t_tcp = _make_se3(rpy_to_matrix(*TCP_RPY), TCP_XYZ)
        if include_gripper_eef_offset:
            t_eef = _make_se3(np.eye(3, dtype=np.float64), MARVIN_GRIPPER_EEF_XYZ)
            self._tool_se3 = t_tcp @ t_eef
        else:
            self._tool_se3 = t_tcp

    def joint_names(self, arm: ArmSide) -> list[str]:
        return [f"{arm}_{j.name}" for j in M6_CCS_JOINT_CHAIN]

    def clamp_joints(self, q: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(q, dtype=np.float64), self.joint_lower, self.joint_upper)

    def default_home(self, arm: ArmSide) -> np.ndarray:
        return DEFAULT_HOME_LEFT.copy() if arm == "left" else DEFAULT_HOME_RIGHT.copy()

    def forward_kinematics_chain(self, arm: ArmSide, q: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
        """Return joint frame origins, joint Z axes in base_link frame, and final EE 4x4 SE(3)."""
        q_arr = np.asarray(q, dtype=np.float64)
        if q_arr.shape != (7,):
            raise ValueError(f"Expected 7 joint angles for {arm} arm, got shape {q_arr.shape}")

        t_curr = self._mount_se3[arm].copy()
        joint_positions: list[np.ndarray] = []
        joint_axes: list[np.ndarray] = []

        for idx in range(7):
            t_curr = t_curr @ self._joint_origins[idx]
            joint_positions.append(t_curr[:3, 3].copy())
            joint_axes.append(t_curr[:3, 2].copy())
            t_curr = t_curr @ _rot_z(float(q_arr[idx]))

        t_ee = t_curr @ self._tool_se3
        return joint_positions, joint_axes, t_ee

    def forward_kinematics(self, arm: ArmSide, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute (ee_pos [3], ee_quat_wxyz [4], T_base_ee [4, 4]) in `Marvin_Pro/base_link` frame."""
        _, _, t_ee = self.forward_kinematics_chain(arm, q)
        pos = t_ee[:3, 3].copy()
        quat = matrix_to_quat_wxyz(t_ee[:3, :3])
        return pos, quat, t_ee

    def jacobian(self, arm: ArmSide, q: np.ndarray) -> np.ndarray:
        """Compute 6x7 geometric Jacobian [J_v; J_w] in `Marvin_Pro/base_link` frame."""
        joint_positions, joint_axes, t_ee = self.forward_kinematics_chain(arm, q)
        p_ee = t_ee[:3, 3]
        jac = np.zeros((6, 7), dtype=np.float64)
        for i in range(7):
            z_i = joint_axes[i]
            p_i = joint_positions[i]
            jac[:3, i] = np.cross(z_i, p_ee - p_i)
            jac[3:, i] = z_i
        return jac

    def step_differential_ik(
        self,
        arm: ArmSide,
        q_current: np.ndarray,
        delta_pose_6d: np.ndarray,
        damping: float = 0.05,
        nullspace_gain: float = 0.05,
        max_step_rad: float = 0.15,
    ) -> np.ndarray:
        """One differential IK step applying `[dx, dy, dz, drx, dry, drz]` in `base_link` frame."""
        q_curr = self.clamp_joints(q_current)
        jac = self.jacobian(arm, q_curr)
        jjt = jac @ jac.T + (damping**2) * np.eye(6, dtype=np.float64)
        j_pinv = jac.T @ np.linalg.inv(jjt)

        q_home = self.default_home(arm)
        nullspace_proj = np.eye(7, dtype=np.float64) - j_pinv @ jac
        dq = j_pinv @ np.asarray(delta_pose_6d, dtype=np.float64) + nullspace_gain * (
            nullspace_proj @ (q_home - q_curr)
        )
        max_abs = float(np.max(np.abs(dq)))
        if max_abs > max_step_rad:
            dq = dq * (max_step_rad / max_abs)
        return self.clamp_joints(q_curr + dq)

    def solve_ik(
        self,
        arm: ArmSide,
        target_pos: np.ndarray,
        target_quat_wxyz: np.ndarray | None = None,
        q_init: np.ndarray | None = None,
        position_only: bool = False,
        max_iters: int = 120,
        pos_tol: float = 1e-3,
        rot_tol: float = 2e-2,
        damping: float = 0.04,
    ) -> tuple[np.ndarray, bool, float]:
        """Solve 7-DOF IK via damped least squares + nullspace posture regularization.

        Returns `(q_sol, converged, final_pos_error_m)`.
        """
        target_p = np.asarray(target_pos, dtype=np.float64)
        q = self.clamp_joints(q_init if q_init is not None else self.default_home(arm))
        q_home = self.default_home(arm)

        if target_quat_wxyz is None:
            position_only = True
            target_r = np.eye(3, dtype=np.float64)
        else:
            target_r = quat_wxyz_to_matrix(target_quat_wxyz)

        for _ in range(max_iters):
            joint_positions, joint_axes, t_ee = self.forward_kinematics_chain(arm, q)
            curr_p = t_ee[:3, 3]
            curr_r = t_ee[:3, :3]

            pos_err = target_p - curr_p
            pos_err_norm = float(np.linalg.norm(pos_err))
            rot_err = np.zeros(3, dtype=np.float64) if position_only else rotation_error_world(curr_r, target_r)
            rot_err_norm = float(np.linalg.norm(rot_err))

            if pos_err_norm <= pos_tol and (position_only or rot_err_norm <= rot_tol):
                return q, True, pos_err_norm

            jac_full = np.zeros((6, 7), dtype=np.float64)
            for i in range(7):
                jac_full[:3, i] = np.cross(joint_axes[i], curr_p - joint_positions[i])
                jac_full[3:, i] = joint_axes[i]

            if position_only:
                jac = jac_full[:3, :]
                err = np.clip(pos_err, -0.08, 0.08)
                jjt = jac @ jac.T + (damping**2) * np.eye(3, dtype=np.float64)
            else:
                jac = jac_full
                err = np.concatenate([np.clip(pos_err, -0.08, 0.08), np.clip(rot_err, -0.25, 0.25)])
                jjt = jac @ jac.T + (damping**2) * np.eye(6, dtype=np.float64)

            j_pinv = jac.T @ np.linalg.inv(jjt)
            null_proj = np.eye(7, dtype=np.float64) - j_pinv @ jac
            dq = j_pinv @ err + 0.03 * (null_proj @ (q_home - q))
            max_abs = float(np.max(np.abs(dq)))
            if max_abs > 0.18:
                dq = dq * (0.18 / max_abs)
            q = self.clamp_joints(q + dq)

        final_p, _, _ = self.forward_kinematics(arm, q)
        final_err = float(np.linalg.norm(target_p - final_p))
        return q, final_err <= (pos_tol * 2.5), final_err
