"""Multi-camera RGB-D + Bimanual State/Action Dataset Recorder (HDF5 + LeRobot v2 metadata)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class VLADatasetRecorder:
    """Records bimanual Marvin Pro manipulation episodes for VLA / Imitation Learning training.

    Writes:
    - Per-episode `episodes/episode_XXXXXX.hdf5` (or `.npz` fallback if `h5py` is unavailable)
      containing `/observations/qpos` (16D), `/observations/qvel` (16D), `/observations/ee_pose` (14D),
      `/observations/images/<cam_name>`, `/observations/depth/<cam_name>`, and `/action`.
    - LeRobot-aligned `meta/info.json`, `meta/tasks.jsonl`, `meta/episodes.jsonl`, and `meta/stats.json`.
    """

    def __init__(
        self,
        output_dir: Path | str,
        fps: int = 25,
        robot_type: str = "tianji_marvin_pro_bimanual",
        save_depth: bool = True,
    ) -> None:
        self.output_dir = Path(output_dir).resolve()
        self.episodes_dir = self.output_dir / "episodes"
        self.meta_dir = self.output_dir / "meta"
        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        self.meta_dir.mkdir(parents=True, exist_ok=True)

        self.fps = fps
        self.robot_type = robot_type
        self.save_depth = save_depth

        self._current_steps: list[dict[str, Any]] = []
        self._task_to_idx: dict[str, int] = {}
        self._episode_records: list[dict[str, Any]] = []
        self._all_qpos: list[np.ndarray] = []
        self._all_actions: list[np.ndarray] = []

    def start_episode(self) -> None:
        self._current_steps = []

    def record_step(
        self,
        qpos_16d: np.ndarray,
        action: np.ndarray,
        ee_pose_14d: np.ndarray | None = None,
        qvel_16d: np.ndarray | None = None,
        rgb_images: dict[str, np.ndarray] | None = None,
        depth_images: dict[str, np.ndarray] | None = None,
        reward: float = 0.0,
    ) -> None:
        qpos = np.asarray(qpos_16d, dtype=np.float32)
        act = np.asarray(action, dtype=np.float32)
        if qpos.shape != (16,):
            raise ValueError(f"Expected 16D qpos, got {qpos.shape}")
        qvel = (
            np.asarray(qvel_16d, dtype=np.float32)
            if qvel_16d is not None
            else np.zeros(16, dtype=np.float32)
        )
        ee_pose = (
            np.asarray(ee_pose_14d, dtype=np.float32)
            if ee_pose_14d is not None
            else np.zeros(14, dtype=np.float32)
        )

        step_data: dict[str, Any] = {
            "qpos": qpos.copy(),
            "qvel": qvel.copy(),
            "ee_pose": ee_pose.copy(),
            "action": act.copy(),
            "reward": float(reward),
            "rgb": {k: np.asarray(v, dtype=np.uint8).copy() for k, v in (rgb_images or {}).items()},
            "depth": (
                {k: np.asarray(v, dtype=np.float32).copy() for k, v in (depth_images or {}).items()}
                if self.save_depth
                else {}
            ),
        }
        self._current_steps.append(step_data)

    def save_episode(
        self,
        instruction: str,
        success: bool = True,
        extra_meta: dict[str, Any] | None = None,
    ) -> Path:
        if not self._current_steps:
            raise RuntimeError("Cannot save an empty episode; call `record_step` first.")

        ep_idx = len(self._episode_records)
        if instruction not in self._task_to_idx:
            self._task_to_idx[instruction] = len(self._task_to_idx)
        task_idx = self._task_to_idx[instruction]

        qpos_arr = np.stack([s["qpos"] for s in self._current_steps], axis=0)
        qvel_arr = np.stack([s["qvel"] for s in self._current_steps], axis=0)
        ee_arr = np.stack([s["ee_pose"] for s in self._current_steps], axis=0)
        act_arr = np.stack([s["action"] for s in self._current_steps], axis=0)
        rew_arr = np.asarray([s["reward"] for s in self._current_steps], dtype=np.float32)

        cam_names = sorted(self._current_steps[0]["rgb"].keys())
        rgb_stacks = {
            cam: np.stack([s["rgb"][cam] for s in self._current_steps], axis=0)
            for cam in cam_names
        }
        depth_names = sorted(self._current_steps[0]["depth"].keys())
        depth_stacks = {
            cam: np.stack([s["depth"][cam] for s in self._current_steps], axis=0)
            for cam in depth_names
        }

        ep_path = self._write_episode_file(
            ep_idx=ep_idx,
            instruction=instruction,
            success=success,
            qpos=qpos_arr,
            qvel=qvel_arr,
            ee_pose=ee_arr,
            action=act_arr,
            reward=rew_arr,
            rgb_stacks=rgb_stacks,
            depth_stacks=depth_stacks,
        )

        self._all_qpos.append(qpos_arr)
        self._all_actions.append(act_arr)
        record = {
            "episode_index": ep_idx,
            "file": str(ep_path.relative_to(self.output_dir)),
            "tasks": [instruction],
            "task_index": task_idx,
            "length": int(len(self._current_steps)),
            "success": bool(success),
        }
        if extra_meta:
            record.update(extra_meta)
        self._episode_records.append(record)
        self._current_steps = []
        self._flush_metadata(cam_names=cam_names, action_dim=int(act_arr.shape[-1]))
        return ep_path

    def _write_episode_file(
        self,
        ep_idx: int,
        instruction: str,
        success: bool,
        qpos: np.ndarray,
        qvel: np.ndarray,
        ee_pose: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        rgb_stacks: dict[str, np.ndarray],
        depth_stacks: dict[str, np.ndarray],
    ) -> Path:
        try:
            import h5py

            ep_path = self.episodes_dir / f"episode_{ep_idx:06d}.hdf5"
            with h5py.File(ep_path, "w") as f:
                f.attrs["sim"] = True
                f.attrs["robot_type"] = self.robot_type
                f.attrs["fps"] = self.fps
                f.attrs["instruction"] = instruction
                f.attrs["success"] = bool(success)

                obs_grp = f.create_group("observations")
                obs_grp.create_dataset("qpos", data=qpos, compression="gzip")
                obs_grp.create_dataset("qvel", data=qvel, compression="gzip")
                obs_grp.create_dataset("ee_pose", data=ee_pose, compression="gzip")
                if rgb_stacks:
                    img_grp = obs_grp.create_group("images")
                    for cam, arr in rgb_stacks.items():
                        img_grp.create_dataset(cam, data=arr, compression="gzip")
                if depth_stacks:
                    dep_grp = obs_grp.create_group("depth")
                    for cam, arr in depth_stacks.items():
                        dep_grp.create_dataset(cam, data=arr, compression="gzip")

                f.create_dataset("action", data=action, compression="gzip")
                f.create_dataset("reward", data=reward, compression="gzip")
            return ep_path
        except ImportError:
            ep_path = self.episodes_dir / f"episode_{ep_idx:06d}.npz"
            payload: dict[str, Any] = {
                "qpos": qpos,
                "qvel": qvel,
                "ee_pose": ee_pose,
                "action": action,
                "reward": reward,
                "instruction": np.array(instruction),
                "success": np.array(bool(success)),
            }
            for cam, arr in rgb_stacks.items():
                payload[f"rgb_{cam}"] = arr
            for cam, arr in depth_stacks.items():
                payload[f"depth_{cam}"] = arr
            np.savez_compressed(ep_path, **payload)
            return ep_path

    def _flush_metadata(self, cam_names: list[str], action_dim: int) -> None:
        total_frames = sum(ep["length"] for ep in self._episode_records)
        info = {
            "codebase_version": "v2.0",
            "robot_type": self.robot_type,
            "fps": self.fps,
            "total_episodes": len(self._episode_records),
            "total_frames": total_frames,
            "total_tasks": len(self._task_to_idx),
            "cameras": cam_names,
            "features": {
                "observation.state": {"dtype": "float32", "shape": [16]},
                "observation.ee_pose": {"dtype": "float32", "shape": [14]},
                "action": {"dtype": "float32", "shape": [action_dim]},
            },
        }
        (self.meta_dir / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

        with (self.meta_dir / "tasks.jsonl").open("w", encoding="utf-8") as f:
            for task_str, idx in sorted(self._task_to_idx.items(), key=lambda kv: kv[1]):
                f.write(json.dumps({"task_index": idx, "task": task_str}, ensure_ascii=False) + "\n")

        with (self.meta_dir / "episodes.jsonl").open("w", encoding="utf-8") as f:
            for ep in self._episode_records:
                f.write(json.dumps(ep, ensure_ascii=False) + "\n")

        qpos_cat = np.concatenate(self._all_qpos, axis=0)
        act_cat = np.concatenate(self._all_actions, axis=0)
        stats = {
            "observation.state": _tensor_stats(qpos_cat),
            "action": _tensor_stats(act_cat),
        }
        (self.meta_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


def _tensor_stats(arr: np.ndarray) -> dict[str, list[float]]:
    return {
        "mean": np.mean(arr, axis=0).astype(float).tolist(),
        "std": np.maximum(np.std(arr, axis=0), 1e-6).astype(float).tolist(),
        "min": np.min(arr, axis=0).astype(float).tolist(),
        "max": np.max(arr, axis=0).astype(float).tolist(),
        "q01": np.quantile(arr, 0.01, axis=0).astype(float).tolist(),
        "q99": np.quantile(arr, 0.99, axis=0).astype(float).tolist(),
    }
