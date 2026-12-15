"""Compatibility shim supporting both Isaac Lab 2.x (`isaaclab.*`) and 1.x (`omni.isaac.lab.*`).

Also allows offline importing of configuration metadata and pure-Python pipelines on machines
where Omniverse / Isaac Sim has not yet been launched or installed.
"""

from __future__ import annotations

import importlib
from typing import Any

ISAACLAB_NAMESPACE: str | None = None

for _candidate in ("isaaclab", "omni.isaac.lab"):
    try:
        importlib.import_module(_candidate)
        ISAACLAB_NAMESPACE = _candidate
        break
    except ImportError:
        continue

HAS_ISAACLAB: bool = ISAACLAB_NAMESPACE is not None


def import_isaaclab_submodule(subpath: str) -> Any:
    """Import `<isaaclab_ns>.<subpath>` when Isaac Lab is available."""
    if ISAACLAB_NAMESPACE is None:
        raise RuntimeError(
            "Isaac Lab (`isaaclab` or `omni.isaac.lab`) is not installed or SimulationApp has not been started. "
            "Run inside an Isaac Lab Python environment after launching `AppLauncher`."
        )
    return importlib.import_module(f"{ISAACLAB_NAMESPACE}.{subpath}")
