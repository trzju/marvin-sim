"""VLA policy inference client (HTTP OpenVLA/OpenPI style) and scripted bimanual demonstration expert."""

from __future__ import annotations

import base64
import io
import json
from typing import Any, Literal
from urllib.parse import urlparse
import urllib.request


def _urlopen_proxy_safe(req: urllib.request.Request | str, timeout: float = 10.0):
    """Bypass system HTTP_PROXY when connecting to loopback (127.0.0.1 / localhost)."""
    url_str = req.full_url if isinstance(req, urllib.request.Request) else req
    host = (urlparse(url_str).hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)

import numpy as np

from marvin_isaac.envs.scene_cfg import DEFAULT_TABLETOP_LAYOUT, TabletopTaskLayout
from marvin_isaac.vla.action_spec import ActionChunkBuffer, VLAActionCodec


class ScriptedBimanualExpertPolicy:
    """State-machine bimanual expert generating smooth 14D `[L_6d, L_g, R_6d, R_g]` actions.

    Supports `grasp`, `place`, and `handover` tasks for both demonstration dataset generation
    and hybrid VLA fallback testing.
    """

    def __init__(
        self,
        task: Literal["grasp", "place", "handover"] = "grasp",
        layout: TabletopTaskLayout = DEFAULT_TABLETOP_LAYOUT,
        max_step_m: float = 0.032,
    ) -> None:
        self.task = task
        self.layout = layout
        self.max_step_m = max_step_m
        self.phase: int = 0
        self._phase_ticks: int = 0

    def reset(self) -> None:
        self.phase = 0
        self._phase_ticks = 0

    def _p_step(self, current: np.ndarray, target: np.ndarray, gain: float = 0.65) -> np.ndarray:
        diff = np.asarray(target, dtype=np.float64) - np.asarray(current, dtype=np.float64)
        dist = float(np.linalg.norm(diff))
        if dist < 1e-7:
            return np.zeros(3, dtype=np.float64)
        step = min(dist * gain, self.max_step_m)
        return (diff / dist) * step

    def compute_action_14d(
        self,
        step_idx: int,
        left_ee_pos: np.ndarray,
        right_ee_pos: np.ndarray,
        cube_pos: np.ndarray,
    ) -> np.ndarray:
        """Compute canonical 14D `[left_dx,dy,dz,0,0,0, left_grip, right_dx,dy,dz,0,0,0, right_grip]`."""
        del step_idx
        l_pos = np.asarray(left_ee_pos, dtype=np.float64)
        r_pos = np.asarray(right_ee_pos, dtype=np.float64)
        c_pos = np.asarray(cube_pos, dtype=np.float64)
        goal_pos = np.asarray(self.layout.goal_zone_pos, dtype=np.float64)
        handover_pos = np.asarray(self.layout.handover_waypoint_pos, dtype=np.float64)

        l_delta = np.zeros(3, dtype=np.float64)
        r_delta = np.zeros(3, dtype=np.float64)
        l_grip = 1.0
        r_grip = 1.0
        self._phase_ticks += 1

        if self.task == "grasp":
            if self.phase == 0:  # Pre-grasp hover above cube
                target = c_pos + np.array([0.0, 0.0, 0.10])
                l_delta = self._p_step(l_pos, target)
                if np.linalg.norm(target - l_pos) < 0.02:
                    self.phase, self._phase_ticks = 1, 0
            elif self.phase == 1:  # Descend to cube center
                l_delta = self._p_step(l_pos, c_pos)
                if np.linalg.norm(c_pos - l_pos) < 0.015 or self._phase_ticks > 20:
                    self.phase, self._phase_ticks = 2, 0
            elif self.phase == 2:  # Close left gripper
                l_grip = 0.0
                if self._phase_ticks >= 6:
                    self.phase, self._phase_ticks = 3, 0
            else:  # Lift up
                l_grip = 0.0
                lift_target = np.array([c_pos[0], c_pos[1], 0.94])
                l_delta = self._p_step(l_pos, lift_target)

        elif self.task == "place":
            # Choose nearer arm based on initial cube Y coordinate in early phases
            use_left = (c_pos[1] >= -0.02) if self.phase == 0 else getattr(self, "_active_left", True)
            if self.phase == 0:
                self._active_left = use_left
                ee = l_pos if use_left else r_pos
                target = c_pos + np.array([0.0, 0.0, 0.10])
                step_vec = self._p_step(ee, target)
                if use_left:
                    l_delta = step_vec
                else:
                    r_delta = step_vec
                if np.linalg.norm(target - ee) < 0.02:
                    self.phase, self._phase_ticks = 1, 0
            elif self.phase == 1:
                ee = l_pos if self._active_left else r_pos
                step_vec = self._p_step(ee, c_pos)
                if self._active_left:
                    l_delta = step_vec
                else:
                    r_delta = step_vec
                if np.linalg.norm(c_pos - ee) < 0.015 or self._phase_ticks > 20:
                    self.phase, self._phase_ticks = 2, 0
            elif self.phase == 2:
                if self._active_left:
                    l_grip = 0.0
                else:
                    r_grip = 0.0
                if self._phase_ticks >= 6:
                    self.phase, self._phase_ticks = 3, 0
            elif self.phase == 3:  # Transport above goal zone
                ee = l_pos if self._active_left else r_pos
                above_goal = goal_pos + np.array([0.0, 0.0, 0.15])
                step_vec = self._p_step(ee, above_goal)
                if self._active_left:
                    l_delta, l_grip = step_vec, 0.0
                else:
                    r_delta, r_grip = step_vec, 0.0
                if np.linalg.norm(above_goal - ee) < 0.02:
                    self.phase, self._phase_ticks = 4, 0
            elif self.phase == 4:  # Lower into goal zone
                ee = l_pos if self._active_left else r_pos
                place_pt = goal_pos + np.array([0.0, 0.0, 0.035])
                step_vec = self._p_step(ee, place_pt)
                if self._active_left:
                    l_delta, l_grip = step_vec, 0.0
                else:
                    r_delta, r_grip = step_vec, 0.0
                if np.linalg.norm(place_pt - ee) < 0.02 or self._phase_ticks > 20:
                    self.phase, self._phase_ticks = 5, 0
            else:  # Release & retreat upward
                ee = l_pos if self._active_left else r_pos
                retreat_pt = goal_pos + np.array([0.0, 0.0, 0.16])
                step_vec = self._p_step(ee, retreat_pt)
                if self._active_left:
                    l_delta, l_grip = step_vec, 1.0
                else:
                    r_delta, r_grip = step_vec, 1.0

        else:  # Bimanual `handover`: Left picks -> midline handover -> Right places in goal
            if self.phase == 0:
                target = c_pos + np.array([0.0, 0.0, 0.10])
                l_delta = self._p_step(l_pos, target)
                r_delta = self._p_step(r_pos, handover_pos + np.array([0.0, -0.10, 0.0]))
                if np.linalg.norm(target - l_pos) < 0.02:
                    self.phase, self._phase_ticks = 1, 0
            elif self.phase == 1:
                l_delta = self._p_step(l_pos, c_pos)
                if np.linalg.norm(c_pos - l_pos) < 0.015 or self._phase_ticks > 20:
                    self.phase, self._phase_ticks = 2, 0
            elif self.phase == 2:
                l_grip = 0.0
                if self._phase_ticks >= 6:
                    self.phase, self._phase_ticks = 3, 0
            elif self.phase == 3:  # Left carries cube to midline handover point; right hovers nearby
                l_grip = 0.0
                l_delta = self._p_step(l_pos, handover_pos)
                r_delta = self._p_step(r_pos, handover_pos + np.array([0.0, -0.06, 0.0]))
                if np.linalg.norm(handover_pos - l_pos) < 0.018:
                    self.phase, self._phase_ticks = 4, 0
            elif self.phase == 4:  # Right moves onto cube at handover point
                l_grip = 0.0
                r_delta = self._p_step(r_pos, c_pos)
                if np.linalg.norm(c_pos - r_pos) < 0.018 or self._phase_ticks > 18:
                    self.phase, self._phase_ticks = 5, 0
            elif self.phase == 5:  # Both grippers closed briefly during transfer
                l_grip = 0.0
                r_grip = 0.0
                if self._phase_ticks >= 5:
                    self.phase, self._phase_ticks = 6, 0
            elif self.phase == 6:  # Left releases and retreats left; Right holds cube
                l_grip = 1.0
                r_grip = 0.0
                l_delta = self._p_step(l_pos, handover_pos + np.array([0.0, 0.16, 0.04]))
                above_goal = goal_pos + np.array([0.0, 0.0, 0.14])
                r_delta = self._p_step(r_pos, above_goal)
                if np.linalg.norm(above_goal - r_pos) < 0.02:
                    self.phase, self._phase_ticks = 7, 0
            elif self.phase == 7:  # Right lowers into goal zone
                r_grip = 0.0
                place_pt = goal_pos + np.array([0.0, 0.0, 0.035])
                r_delta = self._p_step(r_pos, place_pt)
                if np.linalg.norm(place_pt - r_pos) < 0.02 or self._phase_ticks > 20:
                    self.phase, self._phase_ticks = 8, 0
            else:  # Right opens and retreats
                r_grip = 1.0
                r_delta = self._p_step(r_pos, goal_pos + np.array([0.0, 0.0, 0.16]))

        return np.array(
            [
                l_delta[0], l_delta[1], l_delta[2], 0.0, 0.0, 0.0, l_grip,
                r_delta[0], r_delta[1], r_delta[2], 0.0, 0.0, 0.0, r_grip,
            ],
            dtype=np.float64,
        )


def _encode_rgb_png_b64(rgb: np.ndarray) -> str:
    arr = np.asarray(rgb, dtype=np.uint8)
    try:
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except ImportError:
        return base64.b64encode(arr.tobytes()).decode("ascii")


class HTTPVLAPolicyClient:
    """Client querying an HTTP VLA inference server (OpenVLA / OpenPI / GR00T REST wrapper) with chunking."""

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:8000/act",
        codec: VLAActionCodec | None = None,
        chunk_buffer: ActionChunkBuffer | None = None,
        timeout_s: float = 5.0,
    ) -> None:
        self.endpoint = endpoint
        self.codec = codec or VLAActionCodec(mode="ee_delta_14d")
        self.chunk_buffer = chunk_buffer or ActionChunkBuffer(chunk_horizon=16, execute_horizon=8)
        self.timeout_s = timeout_s

    def reset(self) -> None:
        self.chunk_buffer.reset()

    def predict_action(
        self,
        instruction: str,
        qpos_16d: np.ndarray,
        rgb_images: dict[str, np.ndarray],
        normalized_output: bool = False,
    ) -> np.ndarray:
        """Query server when chunk buffer needs replenishment and pop next physical action."""
        if self.chunk_buffer.needs_new_chunk():
            payload: dict[str, Any] = {
                "instruction": instruction,
                "state": np.asarray(qpos_16d, dtype=np.float32).tolist(),
                "action_mode": self.codec.mode,
                "images_png_b64": {k: _encode_rgb_png_b64(v) for k, v in rgb_images.items()},
                "image_shapes": {k: list(np.asarray(v).shape) for k, v in rgb_images.items()},
            }
            req = urllib.request.Request(
                self.endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with _urlopen_proxy_safe(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            raw_actions = np.asarray(body["actions"], dtype=np.float64)
            if raw_actions.ndim == 1:
                raw_actions = raw_actions[None, :]
            if normalized_output:
                raw_actions = np.stack([self.codec.unnormalize_from_unit(a) for a in raw_actions], axis=0)
            self.chunk_buffer.push_chunk(raw_actions)

        return self.chunk_buffer.pop_action()
