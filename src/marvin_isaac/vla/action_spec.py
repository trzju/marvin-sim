"""VLA action/proprioception codecs, normalization, and receding-horizon temporal ensembling."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np

from marvin_isaac.kinematics import M6_CCS_JOINT_CHAIN, MarvinProKinematics

VLAActionMode = Literal["ee_delta_14d", "ee_delta_16d", "joint_pos_16d"]


@dataclass(frozen=True)
class VLAActionCodec:
    """Bi-directional converter between VLA model action spaces and Marvin Pro env commands.

    Supported formats:
    - `ee_delta_14d`: `[L_dx..drz(6), L_grip(1), R_dx..drz(6), R_grip(1)]`
    - `ee_delta_16d`: `[L_dx..drz(6), 0.0, L_grip(1), R_dx..drz(6), 0.0, R_grip(1)]` (Pi0/16D aligned)
    - `joint_pos_16d`: `[L_q1..q7(7), L_grip(1), R_q1..q7(7), R_grip(1)]` (ALOHA/OpenPI 16D joint space)
    """

    mode: VLAActionMode = "ee_delta_14d"
    max_pos_delta_m: float = 0.04
    max_rot_delta_rad: float = 0.12

    @property
    def action_dim(self) -> int:
        return 14 if self.mode == "ee_delta_14d" else 16

    def clip_delta_6d(self, delta_6d: np.ndarray) -> np.ndarray:
        arr = np.asarray(delta_6d, dtype=np.float64).copy()
        arr[:3] = np.clip(arr[:3], -self.max_pos_delta_m, self.max_pos_delta_m)
        arr[3:6] = np.clip(arr[3:6], -self.max_rot_delta_rad, self.max_rot_delta_rad)
        return arr

    def pack_from_ee_delta_14d(self, act_14d: np.ndarray) -> np.ndarray:
        """Convert canonical 14D `[L_6d, L_g, R_6d, R_g]` into `self.mode` representation."""
        a = np.asarray(act_14d, dtype=np.float64)
        if a.shape != (14,):
            raise ValueError(f"Expected (14,) action, got {a.shape}")
        if self.mode == "ee_delta_14d":
            out = a.copy()
            out[:6] = self.clip_delta_6d(out[:6])
            out[6] = np.clip(out[6], 0.0, 1.0)
            out[7:13] = self.clip_delta_6d(out[7:13])
            out[13] = np.clip(out[13], 0.0, 1.0)
            return out
        if self.mode == "ee_delta_16d":
            out = np.zeros(16, dtype=np.float64)
            out[:6] = self.clip_delta_6d(a[:6])
            out[7] = np.clip(a[6], 0.0, 1.0)
            out[8:14] = self.clip_delta_6d(a[7:13])
            out[15] = np.clip(a[13], 0.0, 1.0)
            return out
        raise ValueError("Cannot pack `ee_delta_14d` into `joint_pos_16d` without current joint state (`to_joint_pos_16d`).")

    def to_isaac_ik_rel_14d(self, vla_action: np.ndarray, binary_gripper_sign: bool = False) -> np.ndarray:
        """Decode a VLA action in `ee_delta_14d` or `ee_delta_16d` to Isaac Lab 14D Diff-IK command."""
        a = np.asarray(vla_action, dtype=np.float64)
        if self.mode == "ee_delta_14d":
            if a.shape != (14,):
                raise ValueError(f"Expected (14,) action for ee_delta_14d, got {a.shape}")
            left_6d, left_g = self.clip_delta_6d(a[:6]), float(np.clip(a[6], 0.0, 1.0))
            right_6d, right_g = self.clip_delta_6d(a[7:13]), float(np.clip(a[13], 0.0, 1.0))
        elif self.mode == "ee_delta_16d":
            if a.shape != (16,):
                raise ValueError(f"Expected (16,) action for ee_delta_16d, got {a.shape}")
            left_6d, left_g = self.clip_delta_6d(a[:6]), float(np.clip(a[7], 0.0, 1.0))
            right_6d, right_g = self.clip_delta_6d(a[8:14]), float(np.clip(a[15], 0.0, 1.0))
        else:
            raise ValueError(f"Mode {self.mode} is absolute joint space; use `to_joint_targets_16d` instead.")

        if binary_gripper_sign:
            left_g = left_g * 2.0 - 1.0
            right_g = right_g * 2.0 - 1.0
        return np.concatenate([left_6d, [left_g], right_6d, [right_g]])

    def to_joint_targets_16d(
        self,
        vla_action: np.ndarray,
        q_left_current: np.ndarray,
        q_right_current: np.ndarray,
        kinematics: MarvinProKinematics,
    ) -> np.ndarray:
        """Convert any VLA action mode into `[L_q1..q7, L_grip(0..1), R_q1..q7, R_grip(0..1)]`."""
        a = np.asarray(vla_action, dtype=np.float64)
        if self.mode == "joint_pos_16d":
            if a.shape != (16,):
                raise ValueError(f"Expected (16,) action for joint_pos_16d, got {a.shape}")
            q_l = kinematics.clamp_joints(a[:7])
            g_l = float(np.clip(a[7], 0.0, 1.0))
            q_r = kinematics.clamp_joints(a[8:15])
            g_r = float(np.clip(a[15], 0.0, 1.0))
            return np.concatenate([q_l, [g_l], q_r, [g_r]])

        ik_14d = self.to_isaac_ik_rel_14d(a, binary_gripper_sign=False)
        q_l = kinematics.step_differential_ik("left", q_left_current, ik_14d[:6])
        q_r = kinematics.step_differential_ik("right", q_right_current, ik_14d[7:13])
        return np.concatenate([q_l, [ik_14d[6]], q_r, [ik_14d[13]]])

    def normalize_to_unit(self, action: np.ndarray) -> np.ndarray:
        """Normalize raw physical VLA action to `[-1.0, 1.0]` for tokenized/diffusion VLA heads."""
        a = np.asarray(action, dtype=np.float64)
        low, high = self._bounds()
        norm = 2.0 * (a - low) / np.maximum(high - low, 1e-8) - 1.0
        return np.clip(norm, -1.0, 1.0)

    def unnormalize_from_unit(self, norm_action: np.ndarray) -> np.ndarray:
        """Unnormalize `[-1.0, 1.0]` VLA network prediction back to physical units."""
        n = np.clip(np.asarray(norm_action, dtype=np.float64), -1.0, 1.0)
        low, high = self._bounds()
        return low + 0.5 * (n + 1.0) * (high - low)

    def _bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if self.mode == "ee_delta_14d":
            arm_hi = np.array([self.max_pos_delta_m] * 3 + [self.max_rot_delta_rad] * 3, dtype=np.float64)
            low = np.concatenate([-arm_hi, [0.0], -arm_hi, [0.0]])
            high = np.concatenate([arm_hi, [1.0], arm_hi, [1.0]])
            return low, high
        if self.mode == "ee_delta_16d":
            arm_hi = np.array([self.max_pos_delta_m] * 3 + [self.max_rot_delta_rad] * 3, dtype=np.float64)
            low = np.concatenate([-arm_hi, [-1.0, 0.0], -arm_hi, [-1.0, 0.0]])
            high = np.concatenate([arm_hi, [1.0, 1.0], arm_hi, [1.0, 1.0]])
            return low, high
        j_lo = np.array([j.lower for j in M6_CCS_JOINT_CHAIN], dtype=np.float64)
        j_hi = np.array([j.upper for j in M6_CCS_JOINT_CHAIN], dtype=np.float64)
        low = np.concatenate([j_lo, [0.0], j_lo, [0.0]])
        high = np.concatenate([j_hi, [1.0], j_hi, [1.0]])
        return low, high


class ActionChunkBuffer:
    """Receding-horizon action chunking & exponential temporal ensembling buffer (ACT / Pi0 style)."""

    def __init__(
        self,
        chunk_horizon: int = 16,
        execute_horizon: int = 8,
        temporal_ensemble: bool = True,
        decay: float = 0.01,
    ) -> None:
        if chunk_horizon < 1 or execute_horizon < 1 or execute_horizon > chunk_horizon:
            raise ValueError("Require 1 <= execute_horizon <= chunk_horizon")
        self.chunk_horizon = chunk_horizon
        self.execute_horizon = execute_horizon
        self.temporal_ensemble = temporal_ensemble
        self.decay = decay
        self._step: int = 0
        self._last_query_step: int = -execute_horizon
        self._history: deque[tuple[int, np.ndarray]] = deque(maxlen=chunk_horizon + 2)

    def reset(self) -> None:
        self._step = 0
        self._last_query_step = -self.execute_horizon
        self._history.clear()

    def needs_new_chunk(self) -> bool:
        if not self._history:
            return True
        if not self.temporal_ensemble:
            return (self._step - self._last_query_step) >= self.execute_horizon
        # Under full temporal ensembling, callers may push every step or every `execute_horizon` steps
        return (self._step - self._last_query_step) >= self.execute_horizon

    def push_chunk(self, chunk: np.ndarray) -> None:
        arr = np.asarray(chunk, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D action chunk (H, D), got {arr.shape}")
        self._history.append((self._step, arr.copy()))
        self._last_query_step = self._step

    def pop_action(self) -> np.ndarray:
        if not self._history:
            raise RuntimeError("ActionChunkBuffer is empty; call `push_chunk` first.")

        if not self.temporal_ensemble:
            start_t, latest_chunk = self._history[-1]
            offset = min(self._step - start_t, latest_chunk.shape[0] - 1)
            act = latest_chunk[offset].copy()
            self._step += 1
            return act

        candidates: list[np.ndarray] = []
        ages: list[int] = []
        for start_t, chunk in self._history:
            offset = self._step - start_t
            if 0 <= offset < chunk.shape[0]:
                candidates.append(chunk[offset])
                ages.append(offset)
        if not candidates:
            _, latest_chunk = self._history[-1]
            act = latest_chunk[-1].copy()
            self._step += 1
            return act

        # Older predictions have larger `age`; ACT weights older/newer via exp(-decay * age)
        weights = np.exp(-self.decay * np.asarray(ages, dtype=np.float64))
        weights /= np.sum(weights)
        stacked = np.stack(candidates, axis=0)
        act = np.sum(stacked * weights[:, None], axis=0)
        self._step += 1
        return act
