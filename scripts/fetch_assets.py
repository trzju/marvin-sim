#!/usr/bin/env python3
"""Sparse asset fetcher for Tianji Marvin Pro Isaac Sim/Lab USD & URDF packages.

Pulls only the required Marvin Pro / M6_CCS / M6S_Lite_CCS / Marvin Gripper / Head Camera
subdirectories from `fiveages-sim/robot_usds` and `fiveages-sim/robot-descriptions-tianji`
using Git sparse-checkout, avoiding a multi-gigabyte download of unrelated robots.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROBOT_USDS_REPO = "https://github.com/fiveages-sim/robot_usds.git"
ROBOT_DESC_REPO = "https://github.com/fiveages-sim/robot-descriptions-tianji.git"
TIANJI_SDK_REPO = "https://github.com/tianjizn/tianji-robot-SDK.git"

ROBOT_USDS_SPARSE_PATHS = [
    "manipulators/Tianji/Marvin_Pro",
    "manipulators/Tianji/M6_CCS",
    "manipulators/Tianji/M6S_Lite_CCS",
    "manipulators/Tianji/Marvin gripper",
    "manipulators/Tianji/M6_Fa_Station",
    "sensors/realsense",
    "sensors/sensing",
]

ROBOT_DESC_SPARSE_PATHS = [
    "marvin_pro_description",
    "m6_ccs_description",
    "m6s_lite_ccs_description",
    "docs",
]

REQUIRED_USD_FILES = [
    "robot_usds/manipulators/Tianji/Marvin_Pro/Marvin_Pro.usda",
    "robot_usds/manipulators/Tianji/M6_CCS/M6_CCS.usda",
    "robot_usds/manipulators/Tianji/Marvin gripper/Marvin_marvin_gripper_core.usda",
]


def _run(cmd: list[str], cwd: Path | None = None, dry_run: bool = False) -> None:
    printable = " ".join(f'"{c}"' if " " in c else c for c in cmd)
    print(f"  $ {printable}")
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def sparse_clone_or_update(
    repo_url: str,
    target_dir: Path,
    sparse_paths: list[str],
    branch: str = "main",
    dry_run: bool = False,
) -> None:
    """Clone a repository with cone-less/cone sparse-checkout or update if already cloned."""
    if not (target_dir / ".git").exists():
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        _run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--sparse",
                repo_url,
                str(target_dir),
            ],
            dry_run=dry_run,
        )
    _run(["git", "sparse-checkout", "init", "--cone"], cwd=target_dir, dry_run=dry_run)
    _run(["git", "sparse-checkout", "set", *sparse_paths], cwd=target_dir, dry_run=dry_run)
    if (target_dir / ".git").exists() and not dry_run:
        # Attempt pull on current HEAD branch gracefully
        subprocess.run(["git", "pull", "--ff-only"], cwd=str(target_dir), check=False)


def verify_assets(assets_root: Path) -> tuple[bool, list[str]]:
    """Verify required Marvin Pro USD entrypoints exist under `assets_root`."""
    missing: list[str] = []
    for rel in REQUIRED_USD_FILES:
        if not (assets_root / rel).exists():
            missing.append(rel)
    return (len(missing) == 0, missing)


def build_parser() -> argparse.ArgumentParser:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Fetch Tianji Marvin Pro USD & URDF simulation assets.")
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=project_root / "assets",
        help="Destination directory for downloaded assets (default: ./assets)",
    )
    parser.add_argument(
        "--include-urdf",
        action="store_true",
        default=True,
        help="Also fetch URDF/Xacro package `fiveages-sim/robot-descriptions-tianji` (default: True)",
    )
    parser.add_argument(
        "--include-hardware-sdk",
        action="store_true",
        help="Also clone official hardware SDK `tianjizn/tianji-robot-SDK` for Sim-to-Real deployment",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only check whether required Marvin Pro USD files exist locally",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print git commands without downloading files",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    assets_dir: Path = args.assets_dir.resolve()

    if args.verify_only:
        ok, missing = verify_assets(assets_dir)
        if ok:
            print(f"[OK] All required Marvin Pro USD assets found in {assets_dir}")
            return 0
        print(f"[MISSING] Assets not yet downloaded in {assets_dir}:")
        for m in missing:
            print(f"  - {m}")
        return 1

    print(f"[1/3] Fetching Marvin Pro Isaac USD assets into {assets_dir / 'robot_usds'} ...")
    sparse_clone_or_update(
        repo_url=ROBOT_USDS_REPO,
        target_dir=assets_dir / "robot_usds",
        sparse_paths=ROBOT_USDS_SPARSE_PATHS,
        dry_run=args.dry_run,
    )

    if args.include_urdf:
        print(f"[2/3] Fetching Marvin Pro URDF/Xacro descriptions into {assets_dir / 'robot-descriptions-tianji'} ...")
        sparse_clone_or_update(
            repo_url=ROBOT_DESC_REPO,
            target_dir=assets_dir / "robot-descriptions-tianji",
            sparse_paths=ROBOT_DESC_SPARSE_PATHS,
            dry_run=args.dry_run,
        )

    if args.include_hardware_sdk:
        sdk_dir = assets_dir / "tianji-robot-SDK"
        print(f"[3/3] Fetching official Tianji Hardware SDK into {sdk_dir} ...")
        if not (sdk_dir / ".git").exists():
            _run(["git", "clone", "--depth", "1", TIANJI_SDK_REPO, str(sdk_dir)], dry_run=args.dry_run)

    if not args.dry_run:
        ok, missing = verify_assets(assets_dir)
        if not ok:
            print(f"[ERROR] Missing expected USD files after checkout: {missing}", file=sys.stderr)
            return 2
        print(f"[DONE] Marvin Pro USD & URDF assets are ready under {assets_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
