"""Command-line entrypoints for marvin-isaac-vla-rua."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


def _load_script_main(script_name: str):
    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    script_path = scripts_dir / script_name
    if not script_path.exists():
        raise FileNotFoundError(f"Script not found: {script_path}")
    spec = importlib.util.spec_from_file_location(script_name.removesuffix(".py"), script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load script: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main


def fetch_assets_main() -> int:
    main_fn = _load_script_main("fetch_assets.py")
    return int(main_fn(sys.argv[1:]))


def serve_rua_main() -> int:
    main_fn = _load_script_main("serve_rua_env.py")
    return int(main_fn(sys.argv[1:]))
