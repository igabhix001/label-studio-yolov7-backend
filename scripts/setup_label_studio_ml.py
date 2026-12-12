"""Install pinned HumanSignal/label-studio-ml-backend with patched semver metadata."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

UPSTREAM_REPO = "https://github.com/HumanSignal/label-studio-ml-backend.git"
UPSTREAM_COMMIT = "465409e4dab333ca8976da109120b901ea64b3b5"
PATCH_FILE = Path(__file__).resolve().parent.parent / "patches" / "label_studio_ml_semver.patch"


def _run(cmd: list[str], cwd: Path | None = None) -> str:
    result = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _ensure_pinned_checkout(target: Path, *, force: bool = False) -> Path:
    target = target.resolve()
    if force and target.exists():
        shutil.rmtree(target)

    if (target / ".git").exists():
        current = _run(["git", "rev-parse", "HEAD"], cwd=target)
        if current != UPSTREAM_COMMIT:
            _run(["git", "fetch", "--depth", "1", "origin", UPSTREAM_COMMIT], cwd=target)
            _run(["git", "checkout", "--detach", UPSTREAM_COMMIT], cwd=target)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            shutil.rmtree(target)
        _run(["git", "clone", "--depth", "1", UPSTREAM_REPO, str(target)])
        if _run(["git", "rev-parse", "HEAD"], cwd=target) != UPSTREAM_COMMIT:
            try:
                _run(["git", "fetch", "--depth", "1", "origin", UPSTREAM_COMMIT], cwd=target)
            except subprocess.CalledProcessError:
                _run(["git", "fetch", "--unshallow", "origin"], cwd=target)
            _run(["git", "checkout", "--detach", UPSTREAM_COMMIT], cwd=target)

    verified = _run(["git", "rev-parse", "HEAD"], cwd=target)
    if verified != UPSTREAM_COMMIT:
        raise RuntimeError(f"Expected commit {UPSTREAM_COMMIT}, got {verified}")

    reverse_check = subprocess.run(
        ["git", "apply", "--reverse", "--check", str(PATCH_FILE)],
        cwd=str(target),
        capture_output=True,
        text=True,
    )
    if reverse_check.returncode != 0:
        _run(["git", "apply", "--whitespace=nowarn", str(PATCH_FILE)], cwd=target)
        print(f"Applied patch: {PATCH_FILE.name}")
    return target


def install_label_studio_ml(
    target: Path | None = None,
    *,
    constraints: Path | None = None,
    force: bool = False,
) -> None:
    """Clone pinned label-studio-ml-backend, widen semver constraint, and pip-install."""
    if not PATCH_FILE.is_file():
        raise FileNotFoundError(f"Required patch file missing: {PATCH_FILE}")

    cleanup_tmp = False
    if target is None:
        target = Path(tempfile.mkdtemp(prefix="ls-ml-backend-")) / "label-studio-ml-backend"
        cleanup_tmp = True

    try:
        checkout = _ensure_pinned_checkout(target, force=force)
        pip_cmd = [sys.executable, "-m", "pip", "install", "--no-cache-dir", "--upgrade"]
        if constraints is not None:
            pip_cmd.extend(["-c", str(constraints.resolve())])
        pip_cmd.append(str(checkout))
        subprocess.run(pip_cmd, check=True)
        subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
        print(f"Installed label-studio-ml from {UPSTREAM_COMMIT} cleanly.")
    finally:
        if cleanup_tmp:
            shutil.rmtree(target.parent, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Install pinned label-studio-ml-backend with CVE-2026-140095 semver fix."
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=None,
        help="Optional checkout path (uses temporary directory if omitted).",
    )
    parser.add_argument(
        "--constraints",
        type=Path,
        default=None,
        help="Optional pip constraints file to preserve active PyTorch/CUDA wheels.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-clone upstream checkout if target already exists.",
    )
    args = parser.parse_args()
    install_label_studio_ml(args.target, constraints=args.constraints, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
