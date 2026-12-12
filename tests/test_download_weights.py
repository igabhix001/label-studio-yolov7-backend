"""Focused unit tests for atomic checkpoint download and SHA-256 verification."""

from __future__ import annotations

import hashlib
import http.server
import os
import stat
import threading
import urllib.error
from pathlib import Path

import pytest

from scripts.download_public_weights import ChecksumMismatchError, download_checkpoint


class _PayloadHandler(http.server.BaseHTTPRequestHandler):
    payload: bytes = b""
    status_code: int = 200

    def do_GET(self) -> None:
        self.send_response(self.status_code)
        self.send_header("Content-Length", str(len(self.payload)))
        self.end_headers()
        if self.status_code == 200:
            self.wfile.write(self.payload)

    def log_message(self, format: str, *args) -> None:  # pragma: no cover
        return


def _serve_bytes(payload: bytes, status_code: int = 200):
    handler = type(
        "_BoundHandler",
        (_PayloadHandler,),
        {"payload": payload, "status_code": status_code},
    )
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def test_atomic_download_succeeds_with_matching_checksum(tmp_path: Path) -> None:
    payload = b"trusted-yolov7-checkpoint-bytes"
    expected_sha = hashlib.sha256(payload).hexdigest()

    server = _serve_bytes(payload)
    try:
        url = f"http://127.0.0.1:{server.server_port}/yolov7-tiny.pt"
        dest = download_checkpoint(
            "yolov7-tiny.pt",
            tmp_path,
            url_override=url,
            expected_sha256_override=expected_sha,
        )
    finally:
        server.shutdown()
        server.server_close()

    assert dest == tmp_path / "yolov7-tiny.pt"
    assert dest.read_bytes() == payload
    assert [p.name for p in tmp_path.iterdir()] == ["yolov7-tiny.pt"]
    if os.name == "posix":
        # Must not stay 0o600 from tempfile.mkstemp() so non-root container UID/GID 10001 can read it.
        assert stat.S_IMODE(dest.stat().st_mode) == 0o644


def test_failed_checksum_cleans_temp_and_preserves_existing_valid_checkpoint(
    tmp_path: Path,
) -> None:
    original_payload = b"valid-original-weights"
    original_sha = hashlib.sha256(original_payload).hexdigest()
    dest = tmp_path / "yolov7-tiny.pt"
    dest.write_bytes(original_payload)

    bad_payload = b"corrupted-replacement-weights"
    server = _serve_bytes(bad_payload)
    try:
        url = f"http://127.0.0.1:{server.server_port}/yolov7-tiny.pt"
        with pytest.raises(ChecksumMismatchError):
            download_checkpoint(
                "yolov7-tiny.pt",
                tmp_path,
                force=True,
                url_override=url,
                expected_sha256_override=original_sha,
            )
    finally:
        server.shutdown()
        server.server_close()

    assert dest.read_bytes() == original_payload
    assert [p.name for p in tmp_path.iterdir()] == ["yolov7-tiny.pt"]


def test_failed_http_download_cleans_temp_and_preserves_existing_valid_checkpoint(
    tmp_path: Path,
) -> None:
    original_payload = b"valid-original-weights"
    original_sha = hashlib.sha256(original_payload).hexdigest()
    dest = tmp_path / "yolov7.pt"
    dest.write_bytes(original_payload)

    server = _serve_bytes(b"", status_code=503)
    try:
        url = f"http://127.0.0.1:{server.server_port}/yolov7.pt"
        with pytest.raises(urllib.error.HTTPError):
            download_checkpoint(
                "yolov7.pt",
                tmp_path,
                force=True,
                url_override=url,
                expected_sha256_override=original_sha,
            )
    finally:
        server.shutdown()
        server.server_close()

    assert dest.read_bytes() == original_payload
    assert [p.name for p in tmp_path.iterdir()] == ["yolov7.pt"]
