#!/usr/bin/env python3
"""Serve the Marvin Pro RUA (Robot-Use Agent) Environment over HTTP JSON.

Exposes endpoints aligned with Open-RUA (`uni-robot-agent`) and OpenAI/Qwen VLM function-calling agents:
  - GET  /health         -> server & task health status
  - GET  /tools          -> tool schemas (`?format=open_rua` or `?format=openai`)
  - POST /reset          -> `{"seed": 0}` resets episode and returns initial `view_env_state`
  - POST /call           -> `{"name": "<tool_name>", "arguments": {...}}` executes one RUA tool
  - POST /finish         -> `{"summary": "..."}` seals episode and returns `EpisodeOutcome`
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
from typing import Any
from urllib.parse import parse_qs, urlparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from marvin_isaac.rua import MarvinRUAToolkit, RUAToolProfile, create_sim_backend


def create_rua_http_server(
    host: str,
    port: int,
    toolkit: MarvinRUAToolkit,
) -> HTTPServer:
    """Create a single-threaded `HTTPServer` owning the simulation toolkit on its main thread."""

    class RUAHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return None

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "integration": "marvin_pro_isaaclab",
                        "task": toolkit.backend.task,
                        "profile": toolkit.profile,
                    },
                )
                return
            if parsed.path == "/tools":
                qs = parse_qs(parsed.query)
                fmt = qs.get("format", ["open_rua"])[0]
                self._send_json(200, {"tools": toolkit.list_schemas(format=fmt)})
                return
            self._send_json(404, {"error": f"Not found: {parsed.path}"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
                return

            if parsed.path == "/reset":
                seed = body.get("seed")
                toolkit.reset_session(seed=int(seed) if seed is not None else None)
                obs = toolkit.call("view_env_state")
                self._send_json(200, obs.to_dict())
                return

            if parsed.path == "/call":
                name = str(body.get("name", ""))
                arguments = body.get("arguments") or {}
                out = toolkit.call(name, arguments)
                self._send_json(200, out.to_dict())
                return

            if parsed.path == "/finish":
                outcome = toolkit.finalize(summary=str(body.get("summary", "")))
                self._send_json(200, outcome.to_dict())
                return

            self._send_json(404, {"error": f"Not found: {parsed.path}"})

    return HTTPServer((host, port), RUAHandler)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Start Marvin Pro Open-RUA Environment HTTP Server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18760)
    parser.add_argument("--backend", choices=["kinematic", "isaaclab"], default="kinematic")
    parser.add_argument("--task", choices=["grasp", "place", "handover"], default="handover")
    parser.add_argument("--profile", choices=["direct", "hybrid", "full"], default="full")
    parser.add_argument("--vla-endpoint", default=None, help="Optional HTTP VLA actor endpoint for hybrid actor_act")
    parser.add_argument("--session-dir", type=Path, default=PROJECT_ROOT / "runs/latest_rua_session")
    parser.add_argument("--headless", action="store_true", default=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    backend = create_sim_backend(args.backend, task=args.task, headless=args.headless)
    profile: RUAToolProfile = args.profile
    toolkit = MarvinRUAToolkit(
        backend=backend,
        profile=profile,
        session_dir=args.session_dir,
        vla_endpoint=args.vla_endpoint,
    )
    toolkit.reset_session(seed=0)
    server = create_rua_http_server(args.host, args.port, toolkit)
    print(
        f"[RUA Server] Listening on http://{args.host}:{args.port} "
        f"(backend={args.backend}, task={args.task}, profile={args.profile})"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[RUA Server] Shutting down...")
    finally:
        server.server_close()
        backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
