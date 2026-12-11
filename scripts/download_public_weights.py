"""Download official public YOLOv7 pretrained checkpoints with SHA-256 reporting."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

PUBLIC_WEIGHTS: dict[str, dict[str, str | None]] = {
    "yolov7.pt": {
        "url": "https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7.pt",
        "sha256": "d1ac3c74eb96a3eec77949c0f37a06bc272756606ff011d9353f7abff4e0c71d",
    },
    "yolov7-tiny.pt": {
        "url": "https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-tiny.pt",
        "sha256": "0fa1423606133c06362ec716029dade1169d5631e83195b75d8efa66d2ee0b77",
    },
}


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def download_checkpoint(
    name: str,
    models_dir: Path,
    force: bool = False,
    timeout: int = 120,
) -> Path:
    """Download an approved public YOLOv7 checkpoint atomically."""
    if name not in PUBLIC_WEIGHTS:
        supported = ", ".join(sorted(PUBLIC_WEIGHTS))
        raise ValueError(f"Unsupported checkpoint '{name}'. Supported: {supported}")

    spec = PUBLIC_WEIGHTS[name]
    url = spec["url"]
    expected_sha256 = spec["sha256"]
    assert url is not None

    models_dir.mkdir(parents=True, exist_ok=True)
    dest = models_dir / name

    if dest.exists() and not force:
        actual_sha = compute_sha256(dest)
        if expected_sha256 and actual_sha != expected_sha256:
            raise ValueError(
                f"Existing file {dest} failed SHA-256 check: "
                f"expected {expected_sha256}, got {actual_sha}"
            )
        print(f"Checkpoint ready: {dest} ({dest.stat().st_size} bytes, sha256={actual_sha})")
        return dest

    part_path = models_dir / f"{name}.part"
    print(f"Downloading {url} -> {dest}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "label-studio-yolov7-backend/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as response, part_path.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        os.replace(part_path, dest)
    except Exception:
        part_path.unlink(missing_ok=True)
        raise

    actual_sha = compute_sha256(dest)
    if expected_sha256 and actual_sha != expected_sha256:
        dest.unlink(missing_ok=True)
        raise ValueError(
            f"Downloaded {name} failed SHA-256 verification: "
            f"expected {expected_sha256}, got {actual_sha}"
        )

    print(f"Downloaded {dest} ({dest.stat().st_size} bytes, sha256={actual_sha})")
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download official public YOLOv7 checkpoints."
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        default=["yolov7.pt", "yolov7-tiny.pt"],
        choices=sorted(PUBLIC_WEIGHTS.keys()),
        help="Which public checkpoint(s) to download.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help=f"Target models directory (default: {DEFAULT_MODELS_DIR})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if file already exists.",
    )
    args = parser.parse_args()

    for weight_name in args.weights:
        download_checkpoint(weight_name, args.models_dir, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
