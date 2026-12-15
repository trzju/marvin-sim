#!/usr/bin/env python3
"""Run an Open-RUA (Robot-Use Agent) episode against the Marvin Pro HTTP environment server.

Supports:
  1. `--agent planner_demo`: Autonomous 3D perception + bimanual grasp -> handover -> place tool sequence
  2. `--agent hybrid_demo`:  Open-RUA Hybrid mode invoking bounded VLA `actor_act` segments + state verification
  3. `--agent openai_vlm`:   Connects any OpenAI-compatible VLM/LLM API (e.g. local vLLM Qwen2.5-VL / Qwen3.5)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import threading
from typing import Any
from urllib.parse import urlparse
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from marvin_isaac.rua import MarvinRUAToolkit, create_sim_backend
from scripts.serve_rua_env import create_rua_http_server


def _urlopen_proxy_safe(req: urllib.request.Request | str, timeout: float = 30.0):
    url_str = req.full_url if isinstance(req, urllib.request.Request) else req
    host = (urlparse(url_str).hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def _http_json(url: str, method: str = "GET", payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method=method,
    )
    with _urlopen_proxy_safe(req, timeout=30.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_planner_demo(env_url: str, task: str) -> dict[str, Any]:
    obs = _http_json(f"{env_url}/reset", method="POST", payload={"seed": 7})["extra"]
    print(f"[RUA] Episode reset (task={task}): left_ee={obs['left_ee_pos']}, right_ee={obs['right_ee_pos']}")

    cap = _http_json(f"{env_url}/call", method="POST", payload={"name": "capture_scene", "arguments": {}})
    print(f"[RUA] capture_scene -> {cap['images'][0]['path']} ({cap['extra']['resolution']})")

    cube_uv = obs["detections_hint"]["red_cube_pixel_uv"]
    goal_uv = obs["detections_hint"]["green_goal_pixel_uv"]
    cube_3d = _http_json(
        f"{env_url}/call",
        method="POST",
        payload={"name": "localize_pixel_3d", "arguments": {"u": cube_uv[0], "v": cube_uv[1]}},
    )["extra"]["point_base_xyz"]
    goal_3d = _http_json(
        f"{env_url}/call",
        method="POST",
        payload={"name": "localize_pixel_3d", "arguments": {"u": goal_uv[0], "v": goal_uv[1]}},
    )["extra"]["point_base_xyz"]
    print(f"[RUA] localize_pixel_3d -> cube_3d={cube_3d}, goal_3d={goal_3d}")

    g_out = _http_json(
        f"{env_url}/call",
        method="POST",
        payload={"name": "grasp_object", "arguments": {"arm": "left", "target_xyz": cube_3d}},
    )
    print(f"[RUA] grasp_object(left) -> success={g_out['success']} extra={g_out['extra']}")

    if task == "handover":
        h_out = _http_json(
            f"{env_url}/call",
            method="POST",
            payload={"name": "bimanual_handover", "arguments": {"source_arm": "left", "target_arm": "right"}},
        )
        print(f"[RUA] bimanual_handover(left->right) -> extra={h_out['extra']}")
        p_out = _http_json(
            f"{env_url}/call",
            method="POST",
            payload={"name": "place_object", "arguments": {"arm": "right", "target_xyz": goal_3d}},
        )
        print(f"[RUA] place_object(right) -> extra={p_out['extra']}")
    elif task == "place":
        p_out = _http_json(
            f"{env_url}/call",
            method="POST",
            payload={"name": "place_object", "arguments": {"arm": "left", "target_xyz": goal_3d}},
        )
        print(f"[RUA] place_object(left) -> extra={p_out['extra']}")

    fin = _http_json(f"{env_url}/finish", method="POST", payload={"summary": f"Completed {task} via RUA tools."})
    print(f"[RUA] Official EpisodeOutcome -> {fin}")
    return fin


def run_hybrid_demo(env_url: str, task: str) -> dict[str, Any]:
    _http_json(f"{env_url}/reset", method="POST", payload={"seed": 3})
    for seg in range(1, 6):
        act_res = _http_json(
            f"{env_url}/call",
            method="POST",
            payload={
                "name": "actor_act",
                "arguments": {
                    "instruction": f"Execute phase {seg} of bimanual {task} task.",
                    "num_steps": 25,
                },
            },
        )
        ex = act_res["extra"]
        print(
            f"[RUA Hybrid] actor_act #{seg}: samples={ex['completed_policy_samples']} "
            f"cube={ex['cube_pos']} native_success={ex['native_task_success']}"
        )
        if ex["native_task_success"]:
            break
    fin = _http_json(f"{env_url}/finish", method="POST", payload={"summary": f"Completed {task} via Hybrid VLA."})
    print(f"[RUA Hybrid] Official EpisodeOutcome -> {fin}")
    return fin


def run_openai_vlm_agent(env_url: str, task: str, model: str, api_base: str, api_key: str) -> dict[str, Any]:
    tools = _http_json(f"{env_url}/tools?format=openai")["tools"]
    init_obs = _http_json(f"{env_url}/reset", method="POST", payload={"seed": 0})["extra"]

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a Robot-Use Agent (RUA) controlling a Tianji Marvin Pro dual-arm robot. "
                "Use `localize_pixel_3d` on detected pixel hints to obtain accurate 3D base_link coordinates "
                "before calling `grasp_object`, `bimanual_handover`, `place_object`, or `actor_act`. "
                "Call `finish_episode` once the physical task succeeds."
            ),
        },
        {
            "role": "user",
            "content": f"Task: {task}. Initial state: {json.dumps(init_obs, ensure_ascii=False)}",
        },
    ]

    for turn in range(10):
        req = urllib.request.Request(
            f"{api_base.rstrip('/')}/chat/completions",
            data=json.dumps({"model": model, "messages": messages, "tools": tools, "tool_choice": "auto"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        with _urlopen_proxy_safe(req, timeout=60.0) as resp:
            completion = json.loads(resp.read().decode("utf-8"))
        msg = completion["choices"][0]["message"]
        messages.append(msg)
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            print(f"[VLM Turn {turn + 1}] Assistant message: {msg.get('content')}")
            break
        for tc in tool_calls:
            fn_name = tc["function"]["name"]
            fn_args = json.loads(tc["function"]["arguments"] or "{}")
            out = _http_json(f"{env_url}/call", method="POST", payload={"name": fn_name, "arguments": fn_args})
            print(f"[VLM Turn {turn + 1}] Tool {fn_name}({fn_args}) -> success={out['success']}")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": json.dumps(out["extra"] if out["success"] else {"error": out["error"]}, ensure_ascii=False),
                }
            )
            if fn_name == "finish_episode":
                return out["extra"]["outcome"]

    return _http_json(f"{env_url}/finish", method="POST", payload={"summary": "VLM turn budget reached"})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run RUA agent episodes on Tianji Marvin Pro.")
    parser.add_argument("--agent", choices=["planner_demo", "hybrid_demo", "openai_vlm"], default="planner_demo")
    parser.add_argument("--task", choices=["grasp", "place", "handover"], default="handover")
    parser.add_argument("--env-url", default=None, help="Existing RUA server URL; omit to spawn an embedded server")
    parser.add_argument("--backend", choices=["kinematic", "isaaclab"], default="kinematic")
    parser.add_argument("--model", default="Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--api-base", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8001/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    embedded_server = None
    backend = None
    env_url = args.env_url

    try:
        if env_url is None:
            backend = create_sim_backend(args.backend, task=args.task, headless=True)
            toolkit = MarvinRUAToolkit(
                backend=backend,
                profile="full",
                session_dir=PROJECT_ROOT / f"runs/rua_{args.agent}_{args.task}",
            )
            embedded_server = create_rua_http_server("127.0.0.1", 0, toolkit)
            port = embedded_server.server_address[1]
            env_url = f"http://127.0.0.1:{port}"
            thread = threading.Thread(target=embedded_server.serve_forever, daemon=True)
            thread.start()

        if args.agent == "planner_demo":
            outcome = run_planner_demo(env_url, args.task)
        elif args.agent == "hybrid_demo":
            outcome = run_hybrid_demo(env_url, args.task)
        else:
            outcome = run_openai_vlm_agent(env_url, args.task, args.model, args.api_base, args.api_key)

        return 0 if outcome.get("success") else 1
    finally:
        if embedded_server is not None:
            embedded_server.shutdown()
            embedded_server.server_close()
        if backend is not None:
            backend.close()


if __name__ == "__main__":
    raise SystemExit(main())
