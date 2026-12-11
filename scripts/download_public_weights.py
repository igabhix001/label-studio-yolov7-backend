"""Download official public YOLOv7 pretrained checkpoints with atomic SHA-256 verification."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

PUBLIC_WEIGHTS: dict[str, dict[str, str]] = {
    "yolov7.pt": {
        "url": "https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7.pt",
        "sha256": "d1ac3c74eb96a3eec77949c0f37a06bc272756606ff011d9353f7abff4e0c71d",
    },
    "yolov7-tiny.pt": {
        "url": "https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-tiny.pt",
        "sha256": "0fa1423606133c06362ec716029dade1169d5631e83195b75d8efa66d2ee0b77",
    },
}


class ChecksumMismatchError(ValueError):
    """Raised when a downloaded or existing checkpoint fails SHA-256 verification."""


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
    *,
    url_override: str | None = None,
    expected_sha256_override: str | None = None,
) -> Path:
    """Download an approved public YOLOv7 checkpoint atomically.

    Verification happens on the temporary file before replacing any existing
    destination file, preserving a valid checkpoint if the download or
    checksum check fails.
    """
    if name not in PUBLIC_WEIGHTS:
        supported = ", ".join(sorted(PUBLIC_WEIGHTS))
        raise ValueError(f"Unsupported checkpoint '{name}'. Supported: {supported}")

    spec = PUBLIC_WEIGHTS[name]
    url = url_override or spec["url"]
    expected_sha256 = (expected_sha256_override or spec["sha256"]).lower()

    models_dir.mkdir(parents=True, exist_ok=True)
    dest = models_dir / name

    if dest.exists() and not force:
        actual_sha = compute_sha256(dest)
        if actual_sha != expected_sha256:
            raise ChecksumMismatchError(
                f"Existing file {dest} failed SHA-256 check: "
                f"expected {expected_sha256}, got {actual_sha}"
            )
        print(f"Checkpoint ready: {dest} ({dest.stat().st_size} bytes, sha256={actual_sha})")
        return dest

    fd, temp_name = tempfile.mkstemp(prefix=f".{name}.", suffix=".part", dir=str(models_dir))
    temp_path = Path(temp_name)
    print(f"Downloading {url} -> {dest}")
    try:
        with os.fdopen(fd, "wb") as out:
            req = urllib.request.Request(
                url, headers={"User-Agent": "label-studio-yolov7-backend/1.0"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as response:
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
            out.flush()
            os.fsync(out.fileno())

        actual_sha = compute_sha256(temp_path)
        if actual_sha != expected_sha256:
            raise ChecksumMismatchError(
                f"Downloaded {name} failed SHA-256 verification: "
                f"expected {expected_sha256}, got {actual_sha}"
            )

        os.replace(temp_path, dest)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise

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
