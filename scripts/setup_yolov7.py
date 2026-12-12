"""Fetch and verify the pinned official WongKinYiu/yolov7 repository."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

UPSTREAM_REPO = "https://github.com/WongKinYiu/yolov7.git"
UPSTREAM_COMMIT = "a207844b1ce82d204ab36d87d496728d3d2348e7"
DEFAULT_TARGET = Path(__file__).resolve().parent.parent / "third_party" / "yolov7"
PATCHES_DIR = Path(__file__).resolve().parent.parent / "patches"

# Directories not needed inside slim inference containers when --prune-for-inference is set.
NON_INFERENCE_DIRS = ("figure", "paper", "tools", "scripts", "deploy")


def _run_git(args: list[str], cwd: Path | None = None) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=str(cwd) if cwd else None,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _apply_patches(target: Path, patches_dir: Path) -> None:
    if not patches_dir.is_dir():
        return
    for patch_file in sorted(patches_dir.glob("yolov7_*.patch")):
        # Skip patches already applied so repeated setup invocations stay idempotent.
        reverse_check = subprocess.run(
            ["git", "apply", "--reverse", "--check", str(patch_file)],
            cwd=str(target),
            capture_output=True,
            text=True,
        )
        if reverse_check.returncode == 0:
            print(f"Patch already applied: {patch_file.name}")
            continue
        _run_git(["apply", "--whitespace=nowarn", str(patch_file)], cwd=target)
        print(f"Applied patch: {patch_file.name}")


def setup_yolov7(target: Path, force: bool = False, prune_for_inference: bool = False) -> Path:
    """Ensure ``target`` contains a clean checkout of ``UPSTREAM_COMMIT``."""
    target = target.resolve()

    if force and target.exists():
        shutil.rmtree(target)

    if (target / ".git").exists():
        current_commit = _run_git(["rev-parse", "HEAD"], cwd=target)
        if current_commit == UPSTREAM_COMMIT:
            print(f"YOLOv7 already pinned at {UPSTREAM_COMMIT} in {target}")
        else:
            _run_git(["fetch", "--depth", "1", "origin", UPSTREAM_COMMIT], cwd=target)
            _run_git(["checkout", "--detach", UPSTREAM_COMMIT], cwd=target)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            shutil.rmtree(target)
        _run_git(["clone", "--depth", "1", UPSTREAM_REPO, str(target)])
        head_commit = _run_git(["rev-parse", "HEAD"], cwd=target)
        if head_commit != UPSTREAM_COMMIT:
            try:
                _run_git(["fetch", "--depth", "1", "origin", UPSTREAM_COMMIT], cwd=target)
            except subprocess.CalledProcessError:
                _run_git(["fetch", "--unshallow", "origin"], cwd=target)
            _run_git(["checkout", "--detach", UPSTREAM_COMMIT], cwd=target)

    verified_commit = _run_git(["rev-parse", "HEAD"], cwd=target)
    if verified_commit != UPSTREAM_COMMIT:
        raise RuntimeError(
            f"Expected commit {UPSTREAM_COMMIT}, got {verified_commit}"
        )

    _apply_patches(target, PATCHES_DIR)

    if prune_for_inference:
        for dir_name in NON_INFERENCE_DIRS:
            candidate = target / dir_name
            if candidate.exists():
                shutil.rmtree(candidate)
        git_dir = target / ".git"
        if git_dir.exists():
            shutil.rmtree(git_dir)

    print(f"Verified YOLOv7 checkout at {target} ({verified_commit})")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Clone/fetch pinned official WongKinYiu/yolov7 repository."
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=DEFAULT_TARGET,
        help=f"Destination directory (default: {DEFAULT_TARGET})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Remove existing target directory before fetching.",
    )
    parser.add_argument(
        "--prune-for-inference",
        action="store_true",
        help="Remove non-inference docs/paper/tools directories and .git metadata (for Docker builds).",
    )
    args = parser.parse_args()
    setup_yolov7(args.target, force=args.force, prune_for_inference=args.prune_for_inference)
    return 0


if __name__ == "__main__":
    sys.exit(main())
