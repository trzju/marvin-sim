"""Unit tests for VLA action codecs, temporal chunking, dataset recording, and HTTP policy client."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import threading

import numpy as np

from marvin_isaac.kinematics import MarvinProKinematics
from marvin_isaac.vla import ActionChunkBuffer, HTTPVLAPolicyClient, VLAActionCodec, VLADatasetRecorder


def test_vla_codec_roundtrips_and_normalization() -> None:
    kin = MarvinProKinematics()
    raw_14d = np.array([0.02, -0.01, 0.03, 0.01, -0.02, 0.05, 0.0, -0.01, 0.02, -0.01, 0.0, 0.0, 0.0, 1.0])

    for mode in ("ee_delta_14d", "ee_delta_16d"):
        codec = VLAActionCodec(mode=mode)
        packed = codec.pack_from_ee_delta_14d(raw_14d)
        unit = codec.normalize_to_unit(packed)
        assert np.all(unit >= -1.0) and np.all(unit <= 1.0)
        unnorm = codec.unnormalize_from_unit(unit)
        assert np.allclose(packed, unnorm, atol=1e-6)
        decoded_14d = codec.to_isaac_ik_rel_14d(unnorm, binary_gripper_sign=False)
        assert np.allclose(decoded_14d, raw_14d, atol=1e-6)
        joint_16d = codec.to_joint_targets_16d(unnorm, kin.default_home("left"), kin.default_home("right"), kin)
        assert joint_16d.shape == (16,)


def test_action_chunk_buffer_temporal_ensemble() -> None:
    buf = ActionChunkBuffer(chunk_horizon=8, execute_horizon=4, temporal_ensemble=True, decay=0.05)
    assert buf.needs_new_chunk()
    c1 = np.ones((8, 14), dtype=np.float64) * 0.01
    buf.push_chunk(c1)
    for _ in range(4):
        assert not buf.needs_new_chunk()
        act = buf.pop_action()
        assert np.allclose(act, 0.01)
    assert buf.needs_new_chunk()
    c2 = np.ones((8, 14), dtype=np.float64) * 0.03
    buf.push_chunk(c2)
    blended = buf.pop_action()
    # Blended between overlapping c1 (0.01) and fresh c2 (0.03), with newer c2 having slightly higher weight
    assert np.all((blended > 0.019) & (blended < 0.025))


def test_dataset_recorder_writes_episodes_and_lerobot_metadata(tmp_path: Path) -> None:
    rec = VLADatasetRecorder(output_dir=tmp_path / "ds", fps=25, save_depth=True)
    for ep in range(2):
        rec.start_episode()
        for t in range(5):
            rec.record_step(
                qpos_16d=np.zeros(16, dtype=np.float32) + 0.01 * t,
                action=np.zeros(14, dtype=np.float32) + 0.02,
                ee_pose_14d=np.zeros(14, dtype=np.float32),
                rgb_images={"head_realsense": np.zeros((32, 32, 3), dtype=np.uint8)},
                depth_images={"head_realsense": np.ones((32, 32, 1), dtype=np.float32)},
            )
        ep_file = rec.save_episode(instruction="Grasp red cube", success=(ep == 1))
        assert ep_file.exists()

    info = json.loads((tmp_path / "ds/meta/info.json").read_text(encoding="utf-8"))
    assert info["total_episodes"] == 2
    assert info["total_frames"] == 10
    stats = json.loads((tmp_path / "ds/meta/stats.json").read_text(encoding="utf-8"))
    assert len(stats["action"]["mean"]) == 14


def test_http_vla_policy_client_roundtrip() -> None:
    class MockVLAHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return None

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            assert body["action_mode"] == "ee_delta_14d"
            assert "head_realsense" in body["images_png_b64"]
            chunk = np.full((8, 14), 0.015).tolist()
            raw = json.dumps({"actions": chunk}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = HTTPServer(("127.0.0.1", 0), MockVLAHandler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        client = HTTPVLAPolicyClient(
            endpoint=f"http://127.0.0.1:{port}/act",
            chunk_buffer=ActionChunkBuffer(chunk_horizon=8, execute_horizon=4),
        )
        act = client.predict_action(
            instruction="Pick red cube",
            qpos_16d=np.zeros(16, dtype=np.float32),
            rgb_images={"head_realsense": np.zeros((24, 32, 3), dtype=np.uint8)},
        )
        assert act.shape == (14,)
        assert np.allclose(act, 0.015)
    finally:
        srv.shutdown()
        srv.server_close()
