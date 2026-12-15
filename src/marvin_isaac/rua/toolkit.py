"""Open-RUA (Robot-Use Agent) Tool Assembly, Hybrid VLA `actor_act`, and Artifact Recorder."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from marvin_isaac.rua.contracts import EpisodeOutcome, RUAToolProfile, ToolOutput, ToolSchema
from marvin_isaac.rua.perception import HEAD_REALSENSE_CAMERA, PinholeCameraModel
from marvin_isaac.rua.primitives import BimanualPrimitives
from marvin_isaac.rua.sim_backend import SimBackend
from marvin_isaac.vla import HTTPVLAPolicyClient, ScriptedBimanualExpertPolicy, VLAActionCodec


def _encode_png_bytes(rgb: np.ndarray) -> bytes:
    arr = np.asarray(rgb, dtype=np.uint8)
    try:
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        return buf.getvalue()
    except ImportError:
        return arr.tobytes()


class MarvinRUAToolkit:
    """Unified RUA harness toolkit bridging VLM Planners, 3D RGB-D tools, primitives, and Hybrid VLA."""

    def __init__(
        self,
        backend: SimBackend,
        profile: RUAToolProfile = "full",
        session_dir: Path | str | None = None,
        vla_endpoint: str | None = None,
        camera: PinholeCameraModel = HEAD_REALSENSE_CAMERA,
    ) -> None:
        self.backend = backend
        self.profile: RUAToolProfile = profile
        self.camera = camera
        self.primitives = BimanualPrimitives(backend)
        self.vla_endpoint = vla_endpoint
        self._vla_client = HTTPVLAPolicyClient(endpoint=vla_endpoint) if vla_endpoint else None
        self._scripted_actor = ScriptedBimanualExpertPolicy(task=backend.task)
        self._codec = VLAActionCodec(mode="ee_delta_14d")

        self.session_dir = Path(session_dir).resolve() if session_dir else None
        if self.session_dir is not None:
            (self.session_dir / "images").mkdir(parents=True, exist_ok=True)

        self._events: list[dict[str, Any]] = []
        self._finished: bool = False
        self._outcome: EpisodeOutcome | None = None
        self._image_counter: int = 0
        self._schemas = self._build_schemas()

    def reset_session(self, seed: int | None = None) -> dict[str, Any]:
        self._events.clear()
        self._finished = False
        self._outcome = None
        self._image_counter = 0
        self._scripted_actor = ScriptedBimanualExpertPolicy(task=self.backend.task)
        if self._vla_client is not None:
            self._vla_client.reset()
        return self.backend.reset(seed=seed)

    def list_schemas(self, format: str = "open_rua") -> list[dict[str, Any]]:
        if format == "openai":
            return [s.to_openai_tool() for s in self._schemas.values()]
        return [s.to_open_rua_dict() for s in self._schemas.values()]

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> ToolOutput:
        args = arguments or {}
        if self._finished and name != "view_env_state":
            return ToolOutput(success=False, error="Episode is already finalized; reset before issuing commands.")
        if name not in self._schemas:
            return ToolOutput(success=False, error=f"Unknown or disabled tool '{name}' under profile '{self.profile}'.")

        t0 = time.time()
        try:
            handler = getattr(self, f"_tool_{name}")
            output: ToolOutput = handler(**args)
        except Exception as exc:
            output = ToolOutput(success=False, error=f"{type(exc).__name__}: {exc}")

        self._record_event(name=name, arguments=args, output=output, elapsed_s=time.time() - t0)
        return output

    # ---------------- Core Observation & 3D Spatial Tools ----------------

    def _tool_view_env_state(self) -> ToolOutput:
        state = self.backend.get_state()
        cube_u, cube_v, cube_z = self.camera.project_base_to_pixel(state["target_cube_pos"])
        goal_u, goal_v, goal_z = self.camera.project_base_to_pixel(state["goal_zone_pos"])
        return ToolOutput(
            success=True,
            extra={
                "task": state["task"],
                "step_count": state["step_count"],
                "sim_time_s": state["sim_time_s"],
                "left_ee_pos": np.asarray(state["left_ee_pos"]).round(4).tolist(),
                "right_ee_pos": np.asarray(state["right_ee_pos"]).round(4).tolist(),
                "left_gripper_opening": round(float(state["left_gripper_opening"]), 3),
                "right_gripper_opening": round(float(state["right_gripper_opening"]), 3),
                "qpos_16d": np.asarray(state["qpos_16d"]).round(4).tolist(),
                "attached_to": state.get("attached_to"),
                "task_success": bool(state["task_success"]),
                "detections_hint": {
                    "red_cube_pixel_uv": [round(cube_u, 1), round(cube_v, 1)],
                    "red_cube_depth_m": round(cube_z, 4),
                    "green_goal_pixel_uv": [round(goal_u, 1), round(goal_v, 1)],
                    "green_goal_depth_m": round(goal_z, 4),
                },
            },
        )

    def _tool_capture_scene(self, include_base64: bool = False) -> ToolOutput:
        state = self.backend.get_state()
        rgb = state["head_rgb"]
        img_record = self._persist_or_encode_image(rgb, camera_name="head_realsense", include_base64=include_base64)
        return ToolOutput(
            success=True,
            extra={
                "camera": "head_realsense",
                "resolution": [int(rgb.shape[1]), int(rgb.shape[0])],
                "intrinsics": {
                    "fx": round(self.camera.fx, 2),
                    "fy": round(self.camera.fy, 2),
                    "cx": self.camera.cx,
                    "cy": self.camera.cy,
                },
                "step_count": state["step_count"],
            },
            images=[img_record],
        )

    def _tool_localize_pixel_3d(self, u: float, v: float) -> ToolOutput:
        state = self.backend.get_state()
        depth_img = state["head_depth"]
        h, w = depth_img.shape[:2]
        if not (0.0 <= float(u) < w and 0.0 <= float(v) < h):
            return ToolOutput(success=False, error=f"Pixel ({u}, {v}) out of image bounds ({w}x{h}).")
        depth_m = self.camera.sample_depth_patch(depth_img, int(round(u)), int(round(v)))
        xyz = self.camera.deproject_pixel_to_base(float(u), float(v), depth_m)
        return ToolOutput(
            success=True,
            extra={
                "pixel_uv": [float(u), float(v)],
                "depth_m": round(depth_m, 4),
                "point_base_xyz": xyz.round(4).tolist(),
                "frame": "Marvin_Pro/base_link",
            },
        )

    # ---------------- Direct Bimanual Manipulation Tools ----------------

    def _tool_move_arm_ee(self, arm: str, target_xyz: list[float]) -> ToolOutput:
        if arm not in ("left", "right"):
            return ToolOutput(success=False, error=f"arm must be 'left' or 'right', got {arm}")
        if len(target_xyz) != 3:
            return ToolOutput(success=False, error="target_xyz must have 3 elements [x, y, z]")
        info = self.primitives.move_arm_ee(arm, target_xyz)  # type: ignore[arg-type]
        return ToolOutput(success=bool(info["converged"]), extra=info)

    def _tool_set_gripper(self, arm: str, opening: float) -> ToolOutput:
        if arm not in ("left", "right"):
            return ToolOutput(success=False, error=f"arm must be 'left' or 'right', got {arm}")
        info = self.primitives.set_gripper(arm, float(opening))  # type: ignore[arg-type]
        return ToolOutput(success=True, extra=info)

    def _tool_grasp_object(self, arm: str, target_xyz: list[float], lift_height_m: float = 0.14) -> ToolOutput:
        if arm not in ("left", "right"):
            return ToolOutput(success=False, error=f"arm must be 'left' or 'right', got {arm}")
        info = self.primitives.grasp_at_3d(arm, target_xyz, lift_height_m=float(lift_height_m))  # type: ignore[arg-type]
        return ToolOutput(success=bool(info["grasped_and_lifted"]), extra=info)

    def _tool_place_object(self, arm: str, target_xyz: list[float]) -> ToolOutput:
        if arm not in ("left", "right"):
            return ToolOutput(success=False, error=f"arm must be 'left' or 'right', got {arm}")
        info = self.primitives.place_at_3d(arm, target_xyz)  # type: ignore[arg-type]
        return ToolOutput(success=True, extra=info)

    def _tool_bimanual_handover(
        self,
        source_arm: str = "left",
        target_arm: str = "right",
        handover_xyz: list[float] | None = None,
    ) -> ToolOutput:
        if source_arm not in ("left", "right") or target_arm not in ("left", "right") or source_arm == target_arm:
            return ToolOutput(success=False, error="source_arm and target_arm must be distinct ('left' vs 'right')")
        pt = handover_xyz if handover_xyz is not None else [0.46, 0.0, 0.94]
        info = self.primitives.bimanual_handover(source_arm, target_arm, pt)  # type: ignore[arg-type]
        return ToolOutput(success=True, extra=info)

    def _tool_home_arms(self) -> ToolOutput:
        info = self.primitives.home_arms()
        return ToolOutput(success=True, extra=info)

    # ---------------- Hybrid VLA Actor Tool (Open-RUA `actor_act`) ----------------

    def _tool_actor_act(self, instruction: str, num_steps: int = 25) -> ToolOutput:
        bounded_steps = max(1, min(int(num_steps), 100))
        executed = 0
        used_backend = "http_vla" if self._vla_client is not None else "scripted_expert_fallback"
        state = self.backend.get_state()

        for _ in range(bounded_steps):
            if self._vla_client is not None:
                try:
                    raw = self._vla_client.predict_action(
                        instruction=instruction,
                        qpos_16d=np.asarray(state["qpos_16d"]),
                        rgb_images={"head_realsense": state["head_rgb"]},
                    )
                    act_14d = self._codec.to_isaac_ik_rel_14d(raw, binary_gripper_sign=False)
                except Exception:
                    used_backend = "scripted_expert_fallback"
                    act_14d = self._scripted_actor.compute_action_14d(
                        step_idx=state["step_count"],
                        left_ee_pos=state["left_ee_pos"],
                        right_ee_pos=state["right_ee_pos"],
                        cube_pos=state["target_cube_pos"],
                    )
            else:
                act_14d = self._scripted_actor.compute_action_14d(
                    step_idx=state["step_count"],
                    left_ee_pos=state["left_ee_pos"],
                    right_ee_pos=state["right_ee_pos"],
                    cube_pos=state["target_cube_pos"],
                )
            state = self.backend.step_ee_delta_14d(act_14d)
            executed += 1
            if state["task_success"]:
                break

        img_record = self._persist_or_encode_image(state["head_rgb"], camera_name="head_realsense", include_base64=False)
        return ToolOutput(
            success=True,
            extra={
                "instruction": instruction,
                "actor_backend": used_backend,
                "completed_policy_samples": executed,
                "elapsed_sim_s": round(executed * 0.04, 3),
                "left_ee_pos": np.asarray(state["left_ee_pos"]).round(4).tolist(),
                "right_ee_pos": np.asarray(state["right_ee_pos"]).round(4).tolist(),
                "cube_pos": np.asarray(state["target_cube_pos"]).round(4).tolist(),
                "native_task_success": bool(state["task_success"]),
            },
            images=[img_record],
        )

    # ---------------- Episode Lifecycle (`finish_episode`) ----------------

    def _tool_finish_episode(self, summary: str = "") -> ToolOutput:
        outcome = self.finalize(summary=summary)
        return ToolOutput(
            success=True,
            extra={
                "episode_finalized": True,
                "task_success": outcome.success,
                "outcome": outcome.to_dict(),
            },
        )

    def finalize(self, summary: str = "", error: str | None = None) -> EpisodeOutcome:
        if self._outcome is not None:
            return self._outcome
        state = self.backend.get_state()
        native_ok = bool(state["task_success"])
        self._finished = True
        self._outcome = EpisodeOutcome(
            success=native_ok,
            accepted=True,
            retryable=False,
            failure_category=None if native_ok else (error or "task_predicate_unsatisfied"),
            metadata={
                "task": state["task"],
                "total_sim_steps": state["step_count"],
                "sim_time_s": state["sim_time_s"],
                "agent_summary": summary,
            },
        )
        if self.session_dir is not None:
            result_doc = {
                "task_success": self._outcome.success,
                "agent_finished": error is None,
                "accepted": self._outcome.accepted,
                "retryable": self._outcome.retryable,
                "failure_category": self._outcome.failure_category,
                "metadata": self._outcome.metadata,
                "total_tool_calls": len(self._events),
            }
            (self.session_dir / "result.json").write_text(
                json.dumps(result_doc, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        return self._outcome

    def _persist_or_encode_image(
        self, rgb: np.ndarray, camera_name: str, include_base64: bool = False
    ) -> dict[str, Any]:
        self._image_counter += 1
        png_bytes = _encode_png_bytes(rgb)
        rel_path = f"images/{camera_name}_{self._image_counter:04d}.png"
        if self.session_dir is not None:
            (self.session_dir / rel_path).write_bytes(png_bytes)
        record: dict[str, Any] = {
            "camera": camera_name,
            "path": rel_path,
            "shape": list(rgb.shape),
        }
        if include_base64:
            record["png_base64"] = base64.b64encode(png_bytes).decode("ascii")
        return record

    def _record_event(
        self,
        name: str,
        arguments: dict[str, Any],
        output: ToolOutput,
        elapsed_s: float,
    ) -> None:
        event = {
            "index": len(self._events),
            "tool": name,
            "arguments": arguments,
            "success": output.success,
            "error": output.error,
            "extra": output.extra,
            "images": [{"camera": i["camera"], "path": i["path"]} for i in output.images],
            "elapsed_s": round(elapsed_s, 4),
        }
        self._events.append(event)
        if self.session_dir is not None:
            with (self.session_dir / "trajectory.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _build_schemas(self) -> dict[str, ToolSchema]:
        schemas: list[ToolSchema] = [
            ToolSchema(
                name="view_env_state",
                description="Read Marvin Pro dual-arm EE poses, 16D joint states, gripper openings, and camera detection hints.",
                parameters={"type": "object", "properties": {}, "additionalProperties": False},
                exclusive_resource=None,
            ),
            ToolSchema(
                name="capture_scene",
                description="Capture a fresh RGB-D frame from the head RealSense D435 camera.",
                parameters={
                    "type": "object",
                    "properties": {"include_base64": {"type": "boolean", "default": False}},
                    "additionalProperties": False,
                },
            ),
            ToolSchema(
                name="localize_pixel_3d",
                description="Back-project a 2D pixel (u, v) from head_realsense depth into 3D Marvin_Pro/base_link coordinates [x, y, z] in meters.",
                parameters={
                    "type": "object",
                    "properties": {
                        "u": {"type": "number", "description": "Horizontal pixel coordinate [0, 640)"},
                        "v": {"type": "number", "description": "Vertical pixel coordinate [0, 480)"},
                    },
                    "required": ["u", "v"],
                    "additionalProperties": False,
                },
                exclusive_resource=None,
            ),
        ]

        if self.profile in ("direct", "full"):
            schemas.extend(
                [
                    ToolSchema(
                        name="move_arm_ee",
                        description="Move the 'left' or 'right' end-effector to 3D target [x, y, z] in base_link frame (meters).",
                        parameters={
                            "type": "object",
                            "properties": {
                                "arm": {"type": "string", "enum": ["left", "right"]},
                                "target_xyz": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "minItems": 3,
                                    "maxItems": 3,
                                },
                            },
                            "required": ["arm", "target_xyz"],
                            "additionalProperties": False,
                        },
                    ),
                    ToolSchema(
                        name="set_gripper",
                        description="Set Marvin Gripper normalized opening in [0.0 (closed), 1.0 (open)].",
                        parameters={
                            "type": "object",
                            "properties": {
                                "arm": {"type": "string", "enum": ["left", "right"]},
                                "opening": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                            },
                            "required": ["arm", "opening"],
                            "additionalProperties": False,
                        },
                    ),
                    ToolSchema(
                        name="grasp_object",
                        description="Execute top-down pre-grasp, descent, close-gripper, and lift at 3D target [x, y, z].",
                        parameters={
                            "type": "object",
                            "properties": {
                                "arm": {"type": "string", "enum": ["left", "right"]},
                                "target_xyz": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "minItems": 3,
                                    "maxItems": 3,
                                },
                                "lift_height_m": {"type": "number", "default": 0.14},
                            },
                            "required": ["arm", "target_xyz"],
                            "additionalProperties": False,
                        },
                    ),
                    ToolSchema(
                        name="place_object",
                        description="Transport held object above target_xyz, lower, release gripper, and retreat upward.",
                        parameters={
                            "type": "object",
                            "properties": {
                                "arm": {"type": "string", "enum": ["left", "right"]},
                                "target_xyz": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "minItems": 3,
                                    "maxItems": 3,
                                },
                            },
                            "required": ["arm", "target_xyz"],
                            "additionalProperties": False,
                        },
                    ),
                    ToolSchema(
                        name="bimanual_handover",
                        description="Transfer a grasped object from source_arm to target_arm at midline handover_xyz.",
                        parameters={
                            "type": "object",
                            "properties": {
                                "source_arm": {"type": "string", "enum": ["left", "right"], "default": "left"},
                                "target_arm": {"type": "string", "enum": ["left", "right"], "default": "right"},
                                "handover_xyz": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "minItems": 3,
                                    "maxItems": 3,
                                },
                            },
                            "additionalProperties": False,
                        },
                    ),
                    ToolSchema(
                        name="home_arms",
                        description="Return both Marvin Pro arms to their safe tabletop home posture.",
                        parameters={"type": "object", "properties": {}, "additionalProperties": False},
                    ),
                ]
            )

        if self.profile in ("hybrid", "full"):
            schemas.append(
                ToolSchema(
                    name="actor_act",
                    description="Invoke the low-level VLA policy for a bounded horizon (`num_steps` @ 25 Hz) under a natural-language subgoal instruction.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "instruction": {"type": "string"},
                            "num_steps": {"type": "integer", "minimum": 1, "maximum": 100, "default": 25},
                        },
                        "required": ["instruction"],
                        "additionalProperties": False,
                    },
                )
            )

        schemas.append(
            ToolSchema(
                name="finish_episode",
                description="Finalize the episode and evaluate official native physics task success.",
                parameters={
                    "type": "object",
                    "properties": {"summary": {"type": "string", "default": ""}},
                    "additionalProperties": False,
                },
            )
        )
        return {s.name: s for s in schemas}
