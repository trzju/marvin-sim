"""End-to-end tests for Open-RUA 3D perception, direct bimanual skills, hybrid VLA, and HTTP server."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import urllib.request

import numpy as np
import pytest

from marvin_isaac.rua import (
    HEAD_REALSENSE_CAMERA,
    EpisodeOutcome,
    KinematicMockBackend,
    MarvinRUAToolkit,
)
from scripts.serve_rua_env import create_rua_http_server


def test_pinhole_camera_projection_roundtrip() -> None:
    pt = np.array([0.50, 0.12, 0.785], dtype=np.float64)
    u, v, z = HEAD_REALSENSE_CAMERA.project_base_to_pixel(pt)
    assert 0 <= u < HEAD_REALSENSE_CAMERA.width
    assert 0 <= v < HEAD_REALSENSE_CAMERA.height
    assert z > 0.3
    recovered = HEAD_REALSENSE_CAMERA.deproject_pixel_to_base(u, v, z)
    assert np.allclose(pt, recovered, atol=1e-6)


def test_open_rua_episode_outcome_invariant() -> None:
    with pytest.raises(ValueError, match="retryable outcome"):
        EpisodeOutcome(success=False, accepted=True, retryable=True)


def test_rua_direct_bimanual_handover_episode(tmp_path: Path) -> None:
    backend = KinematicMockBackend(task="handover")
    toolkit = MarvinRUAToolkit(backend=backend, profile="direct", session_dir=tmp_path / "run_direct")
    toolkit.reset_session(seed=7)

    # `actor_act` should NOT be exposed in `direct` profile
    tool_names = {t["name"] for t in toolkit.list_schemas()}
    assert "actor_act" not in tool_names
    assert {"view_env_state", "localize_pixel_3d", "grasp_object", "bimanual_handover", "place_object"} <= tool_names

    state_out = toolkit.call("view_env_state")
    assert state_out.success
    hints = state_out.extra["detections_hint"]

    cube_loc = toolkit.call(
        "localize_pixel_3d",
        {"u": hints["red_cube_pixel_uv"][0], "v": hints["red_cube_pixel_uv"][1]},
    )
    goal_loc = toolkit.call(
        "localize_pixel_3d",
        {"u": hints["green_goal_pixel_uv"][0], "v": hints["green_goal_pixel_uv"][1]},
    )
    assert cube_loc.success and goal_loc.success
    # Verify synthetic RGB-D back-projection accuracy within 1.5 cm of true 3D pose
    true_cube = backend.get_state()["target_cube_pos"]
    assert np.linalg.norm(np.asarray(cube_loc.extra["point_base_xyz"]) - true_cube) < 0.015

    assert toolkit.call("grasp_object", {"arm": "left", "target_xyz": cube_loc.extra["point_base_xyz"]}).success
    assert toolkit.call("bimanual_handover", {"source_arm": "left", "target_arm": "right"}).success
    assert toolkit.call("place_object", {"arm": "right", "target_xyz": goal_loc.extra["point_base_xyz"]}).success

    fin = toolkit.call("finish_episode", {"summary": "Handover test"})
    assert fin.success
    assert fin.extra["task_success"] is True
    assert (tmp_path / "run_direct/result.json").exists()
    assert (tmp_path / "run_direct/trajectory.jsonl").exists()


def test_rua_hybrid_http_server_end_to_end(tmp_path: Path) -> None:
    backend = KinematicMockBackend(task="place")
    toolkit = MarvinRUAToolkit(backend=backend, profile="hybrid", session_dir=tmp_path / "run_hybrid")
    srv = create_rua_http_server("127.0.0.1", 0, toolkit)
    port = srv.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post(path: str, payload: dict):
        req = urllib.request.Request(
            f"{base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        with opener.open(f"{base_url}/tools?format=openai", timeout=5) as resp:
            openai_tools = json.loads(resp.read().decode("utf-8"))["tools"]
        fn_names = {t["function"]["name"] for t in openai_tools}
        assert "actor_act" in fn_names
        assert "grasp_object" not in fn_names  # excluded in pure `hybrid` profile

        post("/reset", {"seed": 1})
        for _ in range(5):
            res = post("/call", {"name": "actor_act", "arguments": {"instruction": "Pick and place red cube", "num_steps": 25}})
            if res["extra"]["native_task_success"]:
                break
        outcome = post("/finish", {"summary": "Hybrid rollout done"})
        assert outcome["success"] is True
    finally:
        srv.shutdown()
        srv.server_close()
