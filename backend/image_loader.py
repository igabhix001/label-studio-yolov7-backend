"""Secure, ephemeral in-memory image retrieval for Label Studio tasks.

Inspects and avoids upstream label_studio_sdk get_local_path() caching to
persistent user_cache_dir without timeouts or SSRF guards, while reusing SDK
cloud-URI and JWT helpers where appropriate.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import posixpath
import re
import socket
from io import BytesIO
from typing import Callable, Iterable
from urllib.parse import urljoin, urlparse

import numpy as np
import requests
from label_studio_sdk._extensions.label_studio_tools.core.utils.io import (
    concat_urls,
    encode_presign_fileuri,
    is_cloud_storage_uri,
    is_jwt_well_formed,
)
from PIL import Image

from backend.config import ImageRetrievalConfig
from backend.inference import InvalidImageError, load_image_bgr

logger = logging.getLogger(__name__)

_QUERY_REDACT_RE = re.compile(r"([/?][^\s'\"<>?]+)\?[^\s'\"<>]+")
_AUTH_REDACT_RE = re.compile(r"(?i)(authorization\s*[:=]\s*)(?:bearer|token|basic)\s+[^\s,;'\"]+")


class SensitiveDataFilter(logging.Filter):
    """Redact presigned query parameters and auth tokens from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
        except Exception:
            return True
        sanitized = _QUERY_REDACT_RE.sub(r"\1?<redacted>", rendered)
        sanitized = _AUTH_REDACT_RE.sub(r"\1<redacted>", sanitized)
        if sanitized != rendered:
            record.msg = sanitized
            record.args = ()
        return True


def install_log_redaction(
    logger_names: Iterable[str] = (
        "urllib3",
        "urllib3.connectionpool",
        "requests",
        "label_studio_ml",
        "label_studio_ml.api",
        "label_studio_sdk",
    )
) -> None:
    """Attach SensitiveDataFilter idempotently to third-party HTTP/SDK loggers."""
    for name in logger_names:
        target_logger = logging.getLogger(name)
        if not any(isinstance(f, SensitiveDataFilter) for f in target_logger.filters):
            target_logger.addFilter(SensitiveDataFilter())


install_log_redaction()

_MAX_REDIRECTS = 5
_CHUNK_SIZE = 65_536
_BLOCKED_METADATA_HOSTS = frozenset({"metadata.google.internal", "metadata.goog"})
_BLOCKED_METADATA_IPS = frozenset(
    {
        ipaddress.ip_address("169.254.169.254"),
        ipaddress.ip_address("fd00:ec2::254"),
    }
)


class ImageRetrievalError(RuntimeError):
    """Base error raised when an image cannot be securely retrieved."""


class ImageOriginError(ImageRetrievalError):
    """Raised when an image reference or redirect targets an untrusted or unsafe origin."""


class ImageTimeoutError(ImageRetrievalError):
    """Raised when image retrieval exceeds the configured connection/read timeout."""


class ImageSizeLimitError(ImageRetrievalError):
    """Raised when response payload exceeds configured byte limits."""


def sanitize_url(url: str) -> str:
    """Return scheme://host[:port]/path with query params and userinfo stripped."""
    try:
        parsed = urlparse(url)
        if not parsed.scheme or not parsed.netloc:
            return "<invalid-url>"
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port = f":{parsed.port}" if parsed.port else ""
        return f"{parsed.scheme.lower()}://{host}{port}{parsed.path}"
    except ValueError:
        return "<invalid-url>"


def _origin_of(url: str) -> tuple[str, str, int]:
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port or (443 if scheme == "https" else 80)
    return scheme, host, port


def _matches_origin_pattern(url: str, pattern: str) -> bool:
    u_scheme, u_host, u_port = _origin_of(url)
    p_scheme, p_host, p_port = _origin_of(pattern)
    if u_scheme != p_scheme or u_port != p_port:
        return False
    if p_host.startswith("*."):
        suffix = p_host[1:]  # '.domain.com'
        return u_host.endswith(suffix) and len(u_host) > len(suffix)
    return u_host == p_host


def _is_disallowed_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address, allow_non_public: bool) -> bool:
    if ip_obj in _BLOCKED_METADATA_IPS or ip_obj.is_link_local or ip_obj.is_multicast or ip_obj.is_unspecified:
        return True
    if not allow_non_public and (ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_reserved):
        return True
    return False


def _validate_host_dns(hostname: str, port: int, *, allow_explicit_local: bool) -> None:
    lowered = hostname.lower()
    if lowered in _BLOCKED_METADATA_HOSTS:
        raise ImageOriginError(f"Blocked cloud metadata host: '{hostname}'.")

    try:
        literal_ip = ipaddress.ip_address(lowered.strip("[]"))
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        if _is_disallowed_ip(literal_ip, allow_non_public=allow_explicit_local):
            raise ImageOriginError(f"Blocked target IP address: '{hostname}'.")
        return

    try:
        addr_infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ImageRetrievalError(f"DNS resolution failed for host '{hostname}': {exc}") from exc

    if not addr_infos:
        raise ImageRetrievalError(f"DNS returned no addresses for host '{hostname}'.")

    for _, _, _, _, sockaddr in addr_infos:
        ip_str = sockaddr[0].split("%", 1)[0]
        ip_obj = ipaddress.ip_address(ip_str)
        if _is_disallowed_ip(ip_obj, allow_non_public=allow_explicit_local):
            raise ImageOriginError(
                f"Host '{hostname}' resolved to disallowed IP address '{ip_obj}'."
            )


def _host_is_explicitly_local_trusted(hostname: str, trusted_origins: Iterable[str]) -> bool:
    """Allow private/loopback IPs only when explicitly configured as an exact origin host."""
    lowered = hostname.lower()
    for origin in trusted_origins:
        p_host = (urlparse(origin).hostname or "").lower()
        if not p_host.startswith("*.") and p_host == lowered:
            try:
                ip_obj = ipaddress.ip_address(p_host.strip("[]"))
                if ip_obj not in _BLOCKED_METADATA_IPS and not ip_obj.is_link_local:
                    return True
            except ValueError:
                if lowered in {"localhost", "label-studio", "host.docker.internal"} or "." not in lowered:
                    return True
    return False


class SecureImageLoader:
    """Stateless, SSRF-hardened, in-memory image loader for Label Studio tasks."""

    def __init__(
        self,
        config: ImageRetrievalConfig,
        *,
        label_studio_url: str | None = None,
        label_studio_api_key: str | None = None,
        session: requests.Session | None = None,
        dns_validator: Callable[[str, int, bool], None] | None = None,
    ) -> None:
        self.config = config
        self.label_studio_url = self._normalize_ls_url(
            label_studio_url if label_studio_url is not None else os.environ.get("LABEL_STUDIO_URL")
        )
        self.label_studio_api_key = (
            label_studio_api_key
            if label_studio_api_key is not None
            else (os.environ.get("LABEL_STUDIO_API_KEY") or os.environ.get("LABEL_STUDIO_ACCESS_TOKEN"))
        )
        self._session = session or requests.Session()
        self._dns_validator = dns_validator

        origins = list(config.allowed_origins)
        if self.label_studio_url:
            ls_scheme, ls_host, ls_port = _origin_of(self.label_studio_url)
            default_port = 443 if ls_scheme == "https" else 80
            ls_origin = f"{ls_scheme}://{ls_host}" + ("" if ls_port == default_port else f":{ls_port}")
            if ls_origin not in origins:
                origins.append(ls_origin)
        self.trusted_origins = tuple(origins)

    @staticmethod
    def _normalize_ls_url(raw: str | None) -> str | None:
        if not raw or not raw.strip():
            return None
        cleaned = raw.strip().rstrip("/")
        parsed = urlparse(cleaned)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            raise ImageOriginError(
                f"Invalid LABEL_STUDIO_URL '{sanitize_url(cleaned)}': expected http(s)://host[:port]."
            )
        return cleaned

    def _build_ls_auth_headers(self, target_url: str) -> dict[str, str]:
        headers = {"User-Agent": "label-studio-yolov7-backend/1.0"}
        if not self.label_studio_url or not self.label_studio_api_key:
            return headers
        if _origin_of(target_url) == _origin_of(self.label_studio_url):
            token = self.label_studio_api_key.strip()
            if token:
                scheme = "Bearer" if is_jwt_well_formed(token) else "Token"
                headers["Authorization"] = f"{scheme} {token}"
        return headers

    def _validate_http_target(self, target_url: str) -> None:
        parsed = urlparse(target_url)
        scheme = parsed.scheme.lower()
        if scheme not in {"http", "https"} or not parsed.hostname:
            raise ImageOriginError(f"Unsupported or invalid image URL: '{sanitize_url(target_url)}'.")
        if parsed.username or parsed.password:
            raise ImageOriginError(
                f"Image URL must not contain embedded credentials: '{sanitize_url(target_url)}'."
            )

        if not self.trusted_origins:
            raise ImageOriginError(
                "Image URL rejected because no trusted origins are configured "
                "(set image_retrieval.allowed_origins, IMAGE_ALLOWED_ORIGINS, or LABEL_STUDIO_URL)."
            )

        if not any(_matches_origin_pattern(target_url, pattern) for pattern in self.trusted_origins):
            raise ImageOriginError(
                f"Image URL origin is not in configured trusted origins: '{sanitize_url(target_url)}'."
            )

        port = parsed.port or (443 if scheme == "https" else 80)
        allow_local = _host_is_explicitly_local_trusted(parsed.hostname, self.trusted_origins)
        if self._dns_validator is not None:
            self._dns_validator(parsed.hostname, port, allow_local)
        else:
            _validate_host_dns(parsed.hostname, port, allow_explicit_local=allow_local)

    def resolve_reference(self, reference: str, *, task_id: int | str | None = None) -> tuple[str, bool]:
        """Resolve a Label Studio task image reference to a validated HTTP(S) URL.

        Returns ``(resolved_url, requires_ls_auth)``.
        """
        if not isinstance(reference, str) or not reference.strip():
            raise ImageRetrievalError("Task image reference is missing or empty.")

        ref = reference.strip()
        lower = ref.lower()

        if lower.startswith(("file://", "data:", "ftp://", "\\\\")):
            raise ImageOriginError("Unsupported or prohibited image reference scheme.")

        # Reject raw filesystem paths (POSIX absolute or Windows drive paths) to prevent LFI.
        if ref.startswith(("/", "\\")) and not ref.startswith(("/data/", "/storage-data/", "/upload")):
            raise ImageOriginError("Arbitrary local filesystem image paths are not permitted.")
        if len(ref) >= 2 and ref[1] == ":" and ref[0].isalpha():
            raise ImageOriginError("Arbitrary local filesystem image paths are not permitted.")

        if ref.startswith("upload") or ref.startswith("/upload"):
            ref = "/data" + ("" if ref.startswith("/") else "/") + ref

        is_uploaded = ref.startswith("/data/upload")
        is_local_storage = ref.startswith("/data/") and "?d=" in ref
        is_storage_proxy = ref.startswith(("/storage-data/uploaded", "storage-data/uploaded"))
        is_cloud = is_cloud_storage_uri(ref)

        if is_uploaded or is_local_storage or is_storage_proxy:
            raw_parts = urlparse(ref).path.split("/")
            norm_path = posixpath.normpath(urlparse(ref).path)
            if ".." in raw_parts or not norm_path.startswith(
                ("/data/upload", "/data/local-files", "/storage-data/uploaded")
            ):
                raise ImageOriginError("Path traversal detected in Label Studio media reference.")
            if not self.label_studio_url:
                raise ImageRetrievalError(
                    "LABEL_STUDIO_URL must be configured to retrieve Label Studio-hosted image files."
                )
            if not self.label_studio_api_key:
                raise ImageRetrievalError(
                    "LABEL_STUDIO_API_KEY must be configured to retrieve Label Studio-hosted image files."
                )
            resolved = concat_urls(self.label_studio_url, ref)
            return resolved, True

        if is_cloud:
            if not self.label_studio_url or not self.label_studio_api_key:
                raise ImageRetrievalError(
                    "LABEL_STUDIO_URL and LABEL_STUDIO_API_KEY are required to resolve cloud storage URIs."
                )
            if task_id is None:
                raise ImageRetrievalError(
                    "Label Studio task_id is required to presign cloud storage image references."
                )
            encoded_uri = encode_presign_fileuri(ref)
            resolved = concat_urls(
                self.label_studio_url, f"/tasks/{task_id}/presign/?fileuri={encoded_uri}"
            )
            return resolved, True

        if not lower.startswith(("http://", "https://")):
            raise ImageOriginError("Unsupported image reference format.")

        return ref, False

    def fetch_image_bytes(self, reference: str, *, task_id: int | str | None = None) -> bytes:
        """Download image payload into memory with origin, redirect, timeout, and size limits."""
        current_url, requires_ls_auth = self.resolve_reference(reference, task_id=task_id)
        timeout = (min(10.0, self.config.timeout_seconds), self.config.timeout_seconds)

        for hop in range(_MAX_REDIRECTS + 1):
            self._validate_http_target(current_url)
            headers = self._build_ls_auth_headers(current_url) if requires_ls_auth else {
                "User-Agent": "label-studio-yolov7-backend/1.0"
            }
            safe_target = sanitize_url(current_url)
            logger.debug("Fetching image from %s (hop=%d)", safe_target, hop)

            try:
                response = self._session.get(
                    current_url,
                    headers=headers,
                    timeout=timeout,
                    stream=True,
                    allow_redirects=False,
                )
            except requests.exceptions.Timeout as exc:
                raise ImageTimeoutError(
                    f"Image retrieval timed out after {self.config.timeout_seconds}s for '{safe_target}'."
                ) from exc
            except requests.exceptions.RequestException as exc:
                raise ImageRetrievalError(
                    f"Network error retrieving image from '{safe_target}': {exc.__class__.__name__}"
                ) from exc

            if 300 <= response.status_code < 400:
                location = response.headers.get("Location")
                response.close()
                if not location:
                    raise ImageRetrievalError(
                        f"Redirect response ({response.status_code}) missing Location header from '{safe_target}'."
                    )
                next_url = urljoin(current_url, location)
                # Never forward Label Studio credentials across origin boundaries on redirect.
                if not (
                    self.label_studio_url
                    and _origin_of(next_url) == _origin_of(self.label_studio_url)
                ):
                    requires_ls_auth = False
                current_url = next_url
                continue

            try:
                if response.status_code >= 400:
                    raise ImageRetrievalError(
                        f"HTTP {response.status_code} retrieving image from '{safe_target}'."
                    )

                content_length = response.headers.get("Content-Length")
                if content_length is not None:
                    try:
                        declared_size = int(content_length)
                    except ValueError:
                        declared_size = -1
                    if declared_size > self.config.max_image_bytes:
                        raise ImageSizeLimitError(
                            f"Image Content-Length ({declared_size} bytes) exceeds limit "
                            f"({self.config.max_image_bytes} bytes)."
                        )

                content_type = (response.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                if content_type == "application/json":
                    # Some presign flows return JSON {"presigned_url": "..."} instead of 302.
                    json_buf = BytesIO()
                    json_bytes = 0
                    for chunk in response.iter_content(chunk_size=8192):
                        if not chunk:
                            continue
                        json_bytes += len(chunk)
                        if json_bytes > 65_536:
                            raise ImageSizeLimitError(
                                f"JSON presign response from '{safe_target}' exceeded 65536 bytes."
                            )
                        json_buf.write(chunk)
                    try:
                        payload = json.loads(json_buf.getvalue().decode("utf-8"))
                        presigned = payload.get("presigned_url") or payload.get("url")
                    except Exception as exc:
                        raise ImageRetrievalError(
                            f"Unexpected JSON response from '{safe_target}'."
                        ) from exc
                    if not isinstance(presigned, str) or not presigned.strip():
                        raise ImageRetrievalError(
                            f"JSON response from '{safe_target}' did not contain a presigned URL."
                        )
                    requires_ls_auth = False
                    current_url = presigned.strip()
                    continue

                if content_type and not (
                    content_type.startswith("image/") or content_type == "application/octet-stream"
                ):
                    raise InvalidImageError(
                        f"Unsupported image Content-Type '{content_type}' from '{safe_target}'."
                    )

                buf = BytesIO()
                total_bytes = 0
                try:
                    for chunk in response.iter_content(chunk_size=_CHUNK_SIZE):
                        if not chunk:
                            continue
                        total_bytes += len(chunk)
                        if total_bytes > self.config.max_image_bytes:
                            raise ImageSizeLimitError(
                                f"Image response exceeded max_image_bytes ({self.config.max_image_bytes} bytes)."
                            )
                        buf.write(chunk)
                except requests.exceptions.Timeout as exc:
                    raise ImageTimeoutError(
                        f"Image download timed out after {self.config.timeout_seconds}s for '{safe_target}'."
                    ) from exc
                except requests.exceptions.RequestException as exc:
                    raise ImageRetrievalError(
                        f"Error reading image stream from '{safe_target}': {exc.__class__.__name__}"
                    ) from exc

                data = buf.getvalue()
                if not data:
                    raise InvalidImageError(f"Empty image response from '{safe_target}'.")
                return data
            finally:
                response.close()

        raise ImageOriginError(f"Exceeded maximum redirect limit ({_MAX_REDIRECTS}).")

    def load_image_bgr(self, reference: str, *, task_id: int | str | None = None) -> np.ndarray:
        """Retrieve and decode an image into an EXIF-oriented BGR uint8 array."""
        payload = self.fetch_image_bytes(reference, task_id=task_id)
        try:
            with Image.open(BytesIO(payload)) as probe:
                w, h = probe.size
                if w <= 0 or h <= 0:
                    raise InvalidImageError(f"Decoded image has invalid dimensions: {w}x{h}.")
                if w * h > self.config.max_image_pixels:
                    raise InvalidImageError(
                        f"Image pixel count ({w * h}) exceeds limit ({self.config.max_image_pixels})."
                    )
        except InvalidImageError:
            raise
        except Exception as exc:
            raise InvalidImageError(f"Invalid image payload: {exc}") from exc

        return load_image_bgr(payload)
