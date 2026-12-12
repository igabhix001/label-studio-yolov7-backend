"""Security and functional tests for SecureImageLoader."""

from __future__ import annotations

import http.server
import io
import logging
import socket
import threading
import time
from pathlib import Path

import pytest
from PIL import Image

from backend.config import ImageRetrievalConfig
from backend.image_loader import (
    ImageOriginError,
    ImageRetrievalError,
    ImageSizeLimitError,
    ImageTimeoutError,
    SecureImageLoader,
    sanitize_url,
)
from backend.inference import InvalidImageError


def _make_png_bytes(width: int = 32, height: int = 24) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(20, 120, 200)).save(buf, format="PNG")
    return buf.getvalue()


class _RecordingHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        server = self.server  # type: ignore[attr-defined]
        server.requests_log.append(
            {
                "path": self.path,
                "authorization": self.headers.get("Authorization"),
            }
        )
        mode = server.routes.get(self.path.split("?", 1)[0])
        if mode is None:
            mode = server.default_mode

        kind = mode[0]
        if kind == "bytes":
            payload, ctype = mode[1], mode[2]
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif kind == "chunked_no_len":
            payload, ctype = mode[1], mode[2]
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.end_headers()
            for i in range(0, len(payload), 1024):
                self.wfile.write(payload[i : i + 1024])
        elif kind == "redirect":
            target = mode[1]
            self.send_response(302)
            self.send_header("Location", target)
            self.end_headers()
        elif kind == "sleep":
            time.sleep(mode[1])
            self.send_response(200)
            self.end_headers()
        elif kind == "status":
            self.send_response(mode[1])
            self.end_headers()

    def log_message(self, format: str, *args) -> None:  # pragma: no cover
        return


def _start_server(routes: dict, default_mode=("status", 404)):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RecordingHandler)
    server.routes = routes  # type: ignore[attr-defined]
    server.default_mode = default_mode  # type: ignore[attr-defined]
    server.requests_log = []  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def test_sanitize_url_strips_presigned_query_and_userinfo() -> None:
    cleaned = sanitize_url(
        "https://user:pass@my-bucket.s3.amazonaws.com/img.jpg?X-Amz-Signature=secret123&X-Amz-Credential=AKIA"
    )
    assert cleaned == "https://my-bucket.s3.amazonaws.com/img.jpg"
    assert "secret123" not in cleaned
    assert "pass" not in cleaned


def test_public_image_retrieval_and_credential_isolation() -> None:
    png = _make_png_bytes(48, 32)
    cdn_server = _start_server({"/photo.png": ("bytes", png, "image/png")})
    ls_server = _start_server(
        {
            "/tasks/42/presign/": (
                "redirect",
                f"http://127.0.0.1:{cdn_server.server_port}/photo.png?X-Amz-Signature=secret-sig",
            ),
            "/data/upload/1/img.png": ("bytes", png, "image/png"),
        }
    )
    try:
        cfg = ImageRetrievalConfig(
            timeout_seconds=5.0,
            max_image_bytes=1_000_000,
            max_image_pixels=10_000_000,
            allowed_origins=(f"http://127.0.0.1:{cdn_server.server_port}",),
        )
        loader = SecureImageLoader(
            cfg,
            label_studio_url=f"http://127.0.0.1:{ls_server.server_port}",
            label_studio_api_key="super-secret-ls-token",
        )

        # Direct CDN fetch must NOT receive LS token
        img_direct = loader.load_image_bgr(f"http://127.0.0.1:{cdn_server.server_port}/photo.png")
        assert img_direct.shape == (32, 48, 3)
        assert cdn_server.requests_log[-1]["authorization"] is None

        # LS-hosted upload fetch MUST receive LS token
        img_ls = loader.load_image_bgr("/data/upload/1/img.png", task_id=42)
        assert img_ls.shape == (32, 48, 3)
        assert ls_server.requests_log[-1]["authorization"] == "Token super-secret-ls-token"

        # Cloud storage s3:// -> LS /presign/ (with LS auth) -> 302 to CDN (WITHOUT LS auth!)
        img_s3 = loader.load_image_bgr("s3://private-bucket/frame.png", task_id=42)
        assert img_s3.shape == (32, 48, 3)
        assert ls_server.requests_log[-1]["authorization"] == "Token super-secret-ls-token"
        assert cdn_server.requests_log[-1]["authorization"] is None
    finally:
        cdn_server.shutdown()
        cdn_server.server_close()
        ls_server.shutdown()
        ls_server.server_close()


def test_blocks_untrusted_origins_metadata_local_files_and_bad_redirects() -> None:
    png = _make_png_bytes()
    untrusted_server = _start_server({"/x.png": ("bytes", png, "image/png")})
    trusted_server = _start_server(
        {
            "/redirect-evil": (
                "redirect",
                f"http://127.0.0.1:{untrusted_server.server_port}/x.png",
            ),
            "/redirect-metadata": (
                "redirect",
                "http://169.254.169.254/latest/meta-data/",
            ),
        }
    )
    try:
        cfg = ImageRetrievalConfig(
            timeout_seconds=5.0,
            max_image_bytes=1_000_000,
            max_image_pixels=10_000_000,
            allowed_origins=(f"http://127.0.0.1:{trusted_server.server_port}",),
        )
        loader = SecureImageLoader(
            cfg,
            label_studio_url=f"http://127.0.0.1:{trusted_server.server_port}",
            label_studio_api_key="ls-tok",
        )

        with pytest.raises(ImageOriginError):
            loader.load_image_bgr(f"http://127.0.0.1:{untrusted_server.server_port}/x.png")
        with pytest.raises(ImageOriginError):
            loader.load_image_bgr("http://169.254.169.254/latest/meta-data/")
        with pytest.raises(ImageOriginError):
            loader.load_image_bgr("file:///etc/passwd")
        with pytest.raises(ImageOriginError):
            loader.load_image_bgr("/etc/passwd")
        with pytest.raises(ImageOriginError):
            loader.load_image_bgr(r"C:\Windows\win.ini")
        with pytest.raises(ImageOriginError):
            loader.load_image_bgr("/data/upload/../../etc/passwd")
        with pytest.raises(ImageOriginError):
            loader.load_image_bgr(f"http://127.0.0.1:{trusted_server.server_port}/redirect-evil")
        with pytest.raises(ImageOriginError):
            loader.load_image_bgr(f"http://127.0.0.1:{trusted_server.server_port}/redirect-metadata")
    finally:
        trusted_server.shutdown()
        trusted_server.server_close()
        untrusted_server.shutdown()
        untrusted_server.server_close()


def test_blocks_dns_rebinding_to_private_ip(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = ImageRetrievalConfig(
        timeout_seconds=5.0,
        max_image_bytes=1_000_000,
        max_image_pixels=10_000_000,
        allowed_origins=("https://cdn.example.com",),
    )
    loader = SecureImageLoader(cfg)
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, type=0: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 443))],
    )
    with pytest.raises(ImageOriginError, match="disallowed IP"):
        loader.load_image_bgr("https://cdn.example.com/image.jpg")


def test_timeout_oversize_and_corrupt_image_errors() -> None:
    big_payload = b"\x00" * 5000
    server = _start_server(
        {
            "/slow.png": ("sleep", 0.5),
            "/big-len.png": ("bytes", big_payload, "image/png"),
            "/big-stream.png": ("chunked_no_len", big_payload, "image/png"),
            "/corrupt.png": ("bytes", b"not-a-valid-image", "image/png"),
            "/missing.png": ("status", 403),
        }
    )
    try:
        cfg = ImageRetrievalConfig(
            timeout_seconds=0.1,
            max_image_bytes=2048,
            max_image_pixels=10_000_000,
            allowed_origins=(f"http://127.0.0.1:{server.server_port}",),
        )
        loader = SecureImageLoader(cfg)
        base = f"http://127.0.0.1:{server.server_port}"

        with pytest.raises(ImageTimeoutError):
            loader.load_image_bgr(f"{base}/slow.png")
        with pytest.raises(ImageSizeLimitError):
            loader.load_image_bgr(f"{base}/big-len.png")
        with pytest.raises(ImageSizeLimitError):
            loader.load_image_bgr(f"{base}/big-stream.png")
        with pytest.raises(InvalidImageError):
            loader.load_image_bgr(f"{base}/corrupt.png")
        with pytest.raises(ImageRetrievalError, match="HTTP 403"):
            loader.load_image_bgr(f"{base}/missing.png")
    finally:
        server.shutdown()
        server.server_close()


def test_logs_never_contain_presigned_signature_or_auth_header(
    caplog: pytest.LogCaptureFixture,
) -> None:
    png = _make_png_bytes()
    server = _start_server({"/photo.png": ("bytes", png, "image/png")})
    try:
        cfg = ImageRetrievalConfig(
            timeout_seconds=5.0,
            max_image_bytes=1_000_000,
            max_image_pixels=10_000_000,
            allowed_origins=(f"http://127.0.0.1:{server.server_port}",),
        )
        loader = SecureImageLoader(
            cfg,
            label_studio_url=f"http://127.0.0.1:{server.server_port}",
            label_studio_api_key="top-secret-token-xyz",
        )
        with caplog.at_level(logging.DEBUG):
            loader.load_image_bgr(
                f"http://127.0.0.1:{server.server_port}/photo.png?X-Amz-Signature=supersecretvalue"
            )
        combined = "\n".join(r.getMessage() for r in caplog.records)
        assert "supersecretvalue" not in combined
        assert "top-secret-token-xyz" not in combined
    finally:
        server.shutdown()
        server.server_close()


class _TokenAndMediaHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        server = self.server  # type: ignore[attr-defined]
        path = self.path.split("?", 1)[0]
        server.requests_log.append(
            {
                "method": "GET",
                "path": self.path,
                "authorization": self.headers.get("Authorization"),
                "host": self.headers.get("Host"),
            }
        )
        if path in {"/data/upload/1/img.png", "/storage-data/uploaded/"}:
            auth = self.headers.get("Authorization")
            valid_tokens = server.valid_get_auths  # type: ignore[attr-defined]
            if auth not in valid_tokens:
                self.send_response(401)
                self.end_headers()
                return
            payload = server.png_bytes  # type: ignore[attr-defined]
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if path == "/api/users/":
            payload = server.png_bytes  # type: ignore[attr-defined]
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if path == "/data/upload/1/redirect-api.png":
            self.send_response(302)
            self.send_header("Location", "/api/users/")
            self.end_headers()
            return

        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        server = self.server  # type: ignore[attr-defined]
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8") if length else "{}"
        server.requests_log.append({"method": "POST", "path": self.path, "body": body})
        if self.path.rstrip("/") == "/api/token/refresh":
            import json as _json
            import jwt as _jwt

            parsed = _json.loads(body)
            if parsed.get("refresh") == server.expected_refresh_token:  # type: ignore[attr-defined]
                server.refresh_calls += 1  # type: ignore[attr-defined]
                access_tok = _jwt.encode(
                    {
                        "token_type": "access",
                        "exp": int(time.time()) + 300,
                        "jti": f"acc-{server.refresh_calls}",
                    },
                    "test-signing-key-at-least-32-bytes",
                    algorithm="HS256",
                )
                server.valid_get_auths.clear()
                server.valid_get_auths.add(f"Bearer {access_tok}")
                resp = _json.dumps({"access": access_tok}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
                return
            self.send_response(401)
            self.end_headers()
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, format: str, *args) -> None:  # pragma: no cover
        return


def test_pat_refresh_exchange_absolute_media_urls_and_no_same_origin_api_auth(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import jwt as _jwt

    refresh_jwt = _jwt.encode(
        {"token_type": "refresh", "exp": int(time.time()) + 3600},
        "test-signing-key-at-least-32-bytes",
        algorithm="HS256",
    )
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _TokenAndMediaHandler)
    server.png_bytes = _make_png_bytes(40, 30)  # type: ignore[attr-defined]
    server.expected_refresh_token = refresh_jwt  # type: ignore[attr-defined]
    server.valid_get_auths = set()  # type: ignore[attr-defined]
    server.refresh_calls = 0  # type: ignore[attr-defined]
    server.requests_log = []  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        cfg = ImageRetrievalConfig(
            timeout_seconds=5.0,
            max_image_bytes=1_000_000,
            max_image_pixels=10_000_000,
            allowed_origins=(),
        )
        loader = SecureImageLoader(
            cfg,
            label_studio_url=base,
            label_studio_api_key=refresh_jwt,
        )

        # 1. Relative /data/upload triggers /api/token/refresh/ and sends Bearer access JWT
        with caplog.at_level(logging.DEBUG):
            img1 = loader.load_image_bgr("/data/upload/1/img.png")
        assert img1.shape == (30, 40, 3)
        assert server.refresh_calls == 1

        # 2. Absolute URL to authorized Label Studio media endpoint reuses cached access JWT
        img2 = loader.load_image_bgr(f"{base}/data/upload/1/img.png")
        assert img2.shape == (30, 40, 3)
        assert server.refresh_calls == 1

        # 3. Simulate server-side token invalidation -> 401 triggers one automatic refresh retry
        server.valid_get_auths.clear()
        loader._cached_access_token = "expired.or.revoked"  # noqa: SLF001
        loader._cached_access_exp = time.time() + 120
        img3 = loader.load_image_bgr(f"{base}/storage-data/uploaded/?filepath=upload/1/img.png")
        assert img3.shape == (30, 40, 3)
        assert server.refresh_calls == 2

        # 4. Arbitrary same-origin non-media path MUST NOT receive LS Authorization header
        loader.load_image_bgr(f"{base}/api/users/")
        assert server.requests_log[-1]["path"] == "/api/users/"
        assert server.requests_log[-1]["authorization"] is None

        # 5. Redirect from media path to non-media same-origin path strips LS auth
        loader.load_image_bgr("/data/upload/1/redirect-api.png")
        assert server.requests_log[-1]["path"] == "/api/users/"
        assert server.requests_log[-1]["authorization"] is None

        # 6. Neither refresh token nor access token leaked into logs
        combined = "\n".join(r.getMessage() for r in caplog.records)
        assert refresh_jwt not in combined

        # 7. Expired JWT fails clearly
        expired_jwt = _jwt.encode(
            {"token_type": "refresh", "exp": int(time.time()) - 10},
            "test-signing-key-at-least-32-bytes",
            algorithm="HS256",
        )
        expired_loader = SecureImageLoader(cfg, label_studio_url=base, label_studio_api_key=expired_jwt)
        with pytest.raises(ImageRetrievalError, match="expired"):
            expired_loader.load_image_bgr("/data/upload/1/img.png")
    finally:
        server.shutdown()
        server.server_close()


def test_pinned_ip_prevents_dns_rebinding_toctou_and_ignores_env_proxies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    png = _make_png_bytes(24, 24)
    server = _start_server({"/img.png": ("bytes", png, "image/png")})
    try:
        origin = f"http://label-studio:{server.server_port}"
        cfg = ImageRetrievalConfig(
            timeout_seconds=5.0,
            max_image_bytes=1_000_000,
            max_image_pixels=10_000_000,
            allowed_origins=(origin,),
        )
        # Ensure ambient broken HTTP_PROXY is ignored when trust_env=False
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")

        loader = SecureImageLoader(cfg)
        dns_lookups: list[str] = []

        def _flipping_dns(host, port, family=0, type=0, proto=0, flags=0):
            dns_lookups.append(host)
            if host == "label-studio":
                if len(dns_lookups) == 1:
                    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]
                # Simulate DNS rebinding returning metadata IP if queried a second time
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", port))]
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (host, port))]

        monkeypatch.setattr(socket, "getaddrinfo", _flipping_dns)

        img = loader.load_image_bgr(f"http://label-studio:{server.server_port}/img.png")
        assert img.shape == (24, 24, 3)
        # getaddrinfo was invoked only once for 'label-studio'; urllib3 connected directly to pinned 127.0.0.1
        assert dns_lookups.count("label-studio") == 1
    finally:
        server.shutdown()
        server.server_close()
