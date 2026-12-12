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
import threading
import time
from contextlib import contextmanager
from io import BytesIO
from typing import Callable, Iterable, Iterator
from urllib.parse import urljoin, urlparse

import jwt
import numpy as np
import requests
from label_studio_sdk._extensions.label_studio_tools.core.utils.io import (
    concat_urls,
    encode_presign_fileuri,
    is_cloud_storage_uri,
)
from PIL import Image
from requests.adapters import HTTPAdapter

from backend.config import ImageRetrievalConfig
from backend.inference import InvalidImageError, load_image_bgr

logger = logging.getLogger(__name__)

_QUERY_REDACT_RE = re.compile(r"([/?][^\s'\"<>?]+)\?[^\s'\"<>]+")
_AUTH_REDACT_RE = re.compile(
    r"(?i)(authorization['\"]?\s*[:=]\s*['\"]?)(?:bearer|token|basic)\s+[^\s,;'\"]+"
)
_USERINFO_REDACT_RE = re.compile(r"(https?://)([^/@\s'\"<>:]+:[^/@\s'\"<>]+)@")
_JSON_SECRET_RE = re.compile(
    r"""(?i)(["']?(?:refresh|access|access_token|api_key|password|secret)["']?\s*[:=]\s*["'])[^"']+(["'])"""
)


def redact_sensitive_text(text: str) -> str:
    """Redact presigned URL queries, credentials, tokens, and userinfo from log/error text."""
    sanitized = _QUERY_REDACT_RE.sub(r"\1?<redacted>", text)
    sanitized = _AUTH_REDACT_RE.sub(r"\1<redacted>", sanitized)
    sanitized = _USERINFO_REDACT_RE.sub(r"\1<redacted>@", sanitized)
    sanitized = _JSON_SECRET_RE.sub(r"\1<redacted>\2", sanitized)
    return sanitized


class SensitiveDataFilter(logging.Filter):
    """Redact presigned query parameters, auth headers, and secret tokens from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
        except Exception:
            return True
        sanitized = redact_sensitive_text(rendered)
        if sanitized != rendered:
            record.msg = sanitized
            record.args = ()
        return True


def install_log_redaction(
    logger_names: Iterable[str] = (
        "",
        "urllib3",
        "urllib3.connectionpool",
        "requests",
        "label_studio_ml",
        "label_studio_ml.api",
        "label_studio_sdk",
        "werkzeug",
        "gunicorn",
        "gunicorn.error",
        "gunicorn.access",
    )
) -> None:
    """Attach SensitiveDataFilter idempotently to third-party HTTP/SDK/WSGI loggers."""
    for name in logger_names:
        target_logger = logging.getLogger(name)
        if not any(isinstance(f, SensitiveDataFilter) for f in target_logger.filters):
            target_logger.addFilter(SensitiveDataFilter())
        for handler in target_logger.handlers:
            if not any(isinstance(f, SensitiveDataFilter) for f in handler.filters):
                handler.addFilter(SensitiveDataFilter())


install_log_redaction()

_MAX_REDIRECTS = 5
_CHUNK_SIZE = 65_536
_TOKEN_EXPIRY_SKEW_SECONDS = 30.0
_BLOCKED_METADATA_HOSTS = frozenset({"metadata.google.internal", "metadata.goog"})
_BLOCKED_METADATA_IPS = frozenset(
    {
        ipaddress.ip_address("169.254.169.254"),
        ipaddress.ip_address("fd00:ec2::254"),
    }
)
_PRESIGN_PATH_RE = re.compile(r"^/(?:tasks|projects)/\d+/presign/?$")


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


def _normalize_port(port: int | None, scheme: str | None) -> int:
    """Resolve explicit or scheme-default TCP port (80 for HTTP, 443 for HTTPS)."""
    if port is not None:
        return int(port)
    return 443 if (scheme or "").lower() == "https" else 80


def _origin_of(url: str) -> tuple[str, str, int]:
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = _normalize_port(parsed.port, scheme)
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


def _resolve_and_validate_hosts(
    hostname: str, port: int, *, allow_explicit_local: bool
) -> tuple[str, ...]:
    """Resolve hostname once, reject if any IP is disallowed, and return validated IP literals."""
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
        return (str(literal_ip),)

    try:
        addr_infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ImageRetrievalError(f"DNS resolution failed for host '{hostname}': {exc}") from exc

    if not addr_infos:
        raise ImageRetrievalError(f"DNS returned no addresses for host '{hostname}'.")

    validated_v4: list[str] = []
    validated_other: list[str] = []
    for family, _, _, _, sockaddr in addr_infos:
        ip_str = sockaddr[0].split("%", 1)[0]
        ip_obj = ipaddress.ip_address(ip_str)
        if _is_disallowed_ip(ip_obj, allow_non_public=allow_explicit_local):
            raise ImageOriginError(
                f"Host '{hostname}' resolved to disallowed IP address '{ip_obj}'."
            )
        if family == socket.AF_INET:
            validated_v4.append(str(ip_obj))
        else:
            validated_other.append(str(ip_obj))

    deduped = tuple(dict.fromkeys(validated_v4 + validated_other))
    return deduped


def _resolve_and_validate_host(hostname: str, port: int, *, allow_explicit_local: bool) -> str:
    """Resolve hostname once, reject disallowed IPs, and return the primary validated IP literal."""
    return _resolve_and_validate_hosts(
        hostname, port, allow_explicit_local=allow_explicit_local
    )[0]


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


def _extract_relative_ls_path(url: str, ls_base_path: str = "") -> str | None:
    parsed = urlparse(url)
    path = parsed.path or "/"
    base = ls_base_path.rstrip("/")
    if base and path.startswith(base + "/"):
        path = path[len(base) :]
    if ".." in path.split("/"):
        return None
    norm = posixpath.normpath(path)
    if norm == ".":
        return "/"
    return norm


class _PinnedIPHTTPAdapter(HTTPAdapter):
    """HTTPAdapter binding TCP sockets to pre-validated IPs to avoid DNS rebinding TOCTOU."""

    def __init__(
        self,
        lookup_pinned_ip: Callable[[str | None, int | None, str | None], str | None],
        require_pin_fn: Callable[[], bool] | None = None,
    ) -> None:
        self._lookup_pinned_ip = lookup_pinned_ip
        self._require_pin_fn = require_pin_fn or (lambda: False)
        super().__init__()

    def build_connection_pool_key_attributes(self, request, verify, cert=None):
        host_params, pool_kwargs = super().build_connection_pool_key_attributes(request, verify, cert)
        orig_host = host_params.get("host")
        scheme = (host_params.get("scheme") or "").lower()
        effective_port = _normalize_port(host_params.get("port"), scheme)
        pinned_ip = self._lookup_pinned_ip(orig_host, effective_port, scheme)
        if not pinned_ip:
            if self._require_pin_fn():
                raise ImageOriginError(
                    "Refusing HTTP request without a validated destination IP pin for "
                    f"'{orig_host or '<unknown>'}:{effective_port}'."
                )
            return host_params, pool_kwargs

        host_params["host"] = pinned_ip
        host_params["port"] = effective_port
        if scheme == "https" and orig_host:
            # Preserve TLS SNI and certificate SAN hostname verification against original host.
            pool_kwargs["server_hostname"] = orig_host
            pool_kwargs["assert_hostname"] = orig_host
        return host_params, pool_kwargs


class SecureImageLoader:
    """Stateless, SSRF-hardened, in-memory image loader for Label Studio tasks."""

    def __init__(
        self,
        config: ImageRetrievalConfig,
        *,
        label_studio_url: str | None = None,
        label_studio_api_key: str | None = None,
        session: requests.Session | None = None,
        dns_validator: Callable[[str, int, bool], str | None] | None = None,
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
        self._dns_pin_local = threading.local()
        self._dns_validator = dns_validator
        if session is None:
            sess = requests.Session()
            # Ignore HTTP(S)_PROXY env vars so proxy settings cannot bypass origin/IP validation.
            sess.trust_env = False
            adapter = _PinnedIPHTTPAdapter(
                self._lookup_pinned_ip,
                require_pin_fn=self._is_pin_required,
            )
            sess.mount("http://", adapter)
            sess.mount("https://", adapter)
            self._session = sess
        else:
            self._session = session

        self._token_lock = threading.Lock()
        self._cached_access_token: str | None = None
        self._cached_access_exp: float | None = None

        origins = list(config.allowed_origins)
        if self.label_studio_url:
            ls_scheme, ls_host, ls_port = _origin_of(self.label_studio_url)
            default_port = _normalize_port(None, ls_scheme)
            ls_origin = f"{ls_scheme}://{ls_host}" + ("" if ls_port == default_port else f":{ls_port}")
            if ls_origin not in origins:
                origins.append(ls_origin)
        self.trusted_origins = tuple(origins)

    def _is_pin_required(self) -> bool:
        explicit = getattr(self._dns_pin_local, "require_pin", None)
        if explicit is not None:
            return bool(explicit)
        return self._dns_validator is None

    def _lookup_pinned_ip(
        self, host: str | None, port: int | None, scheme: str | None = None
    ) -> str | None:
        if not host:
            return None
        pins: dict[tuple[str, int], str] | None = getattr(self._dns_pin_local, "pins", None)
        if not pins:
            return None
        normalized_host = host.lower().strip("[]")
        effective_port = _normalize_port(port, scheme)
        return pins.get((normalized_host, effective_port))

    @contextmanager
    def _pinned_host_context(self, hostname: str, port: int, pinned_ip: str | None) -> Iterator[None]:
        require_pin = self._dns_validator is None
        if require_pin and not pinned_ip:
            raise ImageOriginError(
                f"DNS resolution produced no validated IP pin for '{hostname}:{port}'."
            )
        prev_pins: dict[tuple[str, int], str] = getattr(self._dns_pin_local, "pins", {})
        prev_require = getattr(self._dns_pin_local, "require_pin", None)
        updated = dict(prev_pins)
        if pinned_ip:
            updated[(hostname.lower().strip("[]"), int(port))] = pinned_ip
        self._dns_pin_local.pins = updated
        self._dns_pin_local.require_pin = require_pin
        try:
            yield
        finally:
            self._dns_pin_local.pins = prev_pins
            self._dns_pin_local.require_pin = prev_require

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

    def _is_authorized_ls_media_url(self, target_url: str) -> bool:
        """True only for explicitly approved Label Studio media/presign endpoints on its origin."""
        if not self.label_studio_url:
            return False
        if _origin_of(target_url) != _origin_of(self.label_studio_url):
            return False
        ls_base_path = urlparse(self.label_studio_url).path or ""
        norm_path = _extract_relative_ls_path(target_url, ls_base_path)
        if norm_path is None:
            return False
        if norm_path.startswith(("/data/upload/", "/data/local-files", "/storage-data/uploaded")):
            return True
        if _PRESIGN_PATH_RE.match(norm_path):
            return True
        return False

    @staticmethod
    def _decode_jwt_claims(token: str) -> dict | None:
        try:
            claims = jwt.decode(token, options={"verify_signature": False})
        except jwt.InvalidTokenError:
            return None
        return claims if isinstance(claims, dict) else None

    def _refresh_access_token(self, refresh_token: str) -> tuple[str, float]:
        """Exchange a Label Studio Personal Access Token (refresh JWT) for a short-lived access JWT."""
        if not self.label_studio_url:
            raise ImageRetrievalError(
                "LABEL_STUDIO_URL must be configured to exchange Personal Access Tokens."
            )
        refresh_url = concat_urls(self.label_studio_url, "/api/token/refresh/")
        candidate_ips = self._validate_http_targets(refresh_url)
        parsed = urlparse(refresh_url)
        port = _normalize_port(parsed.port, parsed.scheme)
        safe_refresh_url = sanitize_url(refresh_url)
        timeout = (min(10.0, self.config.timeout_seconds), self.config.timeout_seconds)

        headers = {
            "User-Agent": "label-studio-yolov7-backend/1.0",
            "Content-Type": "application/json",
            "Host": parsed.netloc,
        }
        try:
            resp = self._request_with_validated_pins(
                "POST",
                refresh_url,
                safe_url=safe_refresh_url,
                hostname=parsed.hostname or "",
                port=port,
                candidate_ips=candidate_ips,
                headers=headers,
                timeout=timeout,
                json={"refresh": refresh_token},
                allow_redirects=False,
            )
        except requests.exceptions.Timeout as exc:
            raise ImageTimeoutError(
                f"Label Studio token refresh timed out at '{safe_refresh_url}'."
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise ImageRetrievalError(
                f"Network error exchanging Label Studio token at '{safe_refresh_url}': {exc.__class__.__name__}"
            ) from exc

        try:
            if resp.status_code != 200:
                raise ImageRetrievalError(
                    f"Label Studio token refresh failed with HTTP {resp.status_code} at '{safe_refresh_url}'. "
                    "Verify LABEL_STUDIO_API_KEY is a valid Personal Access Token or Legacy Token."
                )
            data = resp.json()
        except ImageRetrievalError:
            raise
        except Exception as exc:
            raise ImageRetrievalError(
                f"Invalid JSON returned from Label Studio token refresh endpoint '{safe_refresh_url}'."
            ) from exc
        finally:
            resp.close()

        access = data.get("access") if isinstance(data, dict) else None
        if not isinstance(access, str) or not access.strip():
            raise ImageRetrievalError(
                f"Token refresh response from '{safe_refresh_url}' did not contain an access token."
            )
        access = access.strip()
        claims = self._decode_jwt_claims(access)
        exp_val = claims.get("exp") if claims else None
        exp_ts = float(exp_val) if isinstance(exp_val, (int, float)) else (time.time() + 240.0)
        return access, exp_ts

    def _resolve_ls_auth_header(self, *, force_refresh: bool = False) -> tuple[str, bool]:
        """Return ``(authorization_header_value, used_refreshed_pat)`` for Label Studio media calls."""
        raw = (self.label_studio_api_key or "").strip()
        if not raw:
            raise ImageRetrievalError("LABEL_STUDIO_API_KEY is empty.")

        claims = self._decode_jwt_claims(raw)
        if claims is None:
            return f"Token {raw}", False

        exp_val = claims.get("exp")
        if isinstance(exp_val, (int, float)) and float(exp_val) <= time.time():
            raise ImageRetrievalError(
                "Configured Label Studio JWT token has expired; supply a valid Personal Access Token or Legacy Token."
            )

        token_type = claims.get("token_type")
        if token_type != "refresh":
            return f"Bearer {raw}", False

        with self._token_lock:
            now = time.time()
            if (
                force_refresh
                or self._cached_access_token is None
                or self._cached_access_exp is None
                or now >= (self._cached_access_exp - _TOKEN_EXPIRY_SKEW_SECONDS)
            ):
                access, exp_ts = self._refresh_access_token(raw)
                self._cached_access_token = access
                self._cached_access_exp = exp_ts
            return f"Bearer {self._cached_access_token}", True

    def _invalidate_cached_access_token(self) -> None:
        with self._token_lock:
            self._cached_access_token = None
            self._cached_access_exp = None

    def _build_ls_auth_headers(
        self, target_url: str, *, force_refresh: bool = False
    ) -> tuple[dict[str, str], bool]:
        headers = {"User-Agent": "label-studio-yolov7-backend/1.0"}
        if not self.label_studio_url or not self.label_studio_api_key:
            return headers, False
        if self._is_authorized_ls_media_url(target_url):
            auth_value, used_pat_refresh = self._resolve_ls_auth_header(force_refresh=force_refresh)
            headers["Authorization"] = auth_value
            return headers, used_pat_refresh
        return headers, False

    def _validate_http_targets(self, target_url: str) -> tuple[str, ...]:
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

        port = _normalize_port(parsed.port, scheme)
        allow_local = _host_is_explicitly_local_trusted(parsed.hostname, self.trusted_origins)
        if self._dns_validator is not None:
            pinned = self._dns_validator(parsed.hostname, port, allow_local)
            return (pinned,) if pinned else ()
        return _resolve_and_validate_hosts(parsed.hostname, port, allow_explicit_local=allow_local)

    def _validate_http_target(self, target_url: str) -> str | None:
        targets = self._validate_http_targets(target_url)
        return targets[0] if targets else None

    def _request_with_validated_pins(
        self,
        method: str,
        url: str,
        *,
        safe_url: str,
        hostname: str,
        port: int,
        candidate_ips: tuple[str, ...],
        timeout: tuple[float, float],
        **request_kwargs,
    ) -> requests.Response:
        """Issue an HTTP request pinned to validated IPs, failing over only on connect failure."""
        if not candidate_ips:
            with self._pinned_host_context(hostname, port, None):
                return self._session.request(method, url, timeout=timeout, **request_kwargs)

        connect_budget = timeout[0]
        if len(candidate_ips) > 1:
            connect_budget = min(timeout[0], max(0.05, min(5.0, self.config.timeout_seconds / 2.0)))

        for idx, pinned_ip in enumerate(candidate_ips):
            attempt_timeout = (connect_budget, timeout[1]) if idx + 1 < len(candidate_ips) else timeout
            try:
                with self._pinned_host_context(hostname, port, pinned_ip):
                    return self._session.request(
                        method, url, timeout=attempt_timeout, **request_kwargs
                    )
            except requests.exceptions.SSLError:
                raise
            except (requests.exceptions.ConnectTimeout, requests.exceptions.ConnectionError) as exc:
                if idx + 1 >= len(candidate_ips):
                    raise
                logger.debug(
                    "Connect failed on pinned candidate #%d (%s) for '%s'; trying next validated IP",
                    idx + 1,
                    exc.__class__.__name__,
                    safe_url,
                )
        raise ImageRetrievalError(f"No reachable IP endpoints for '{safe_url}'.")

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

        # Absolute URLs pointing to approved Label Studio media/presign endpoints require LS auth;
        # arbitrary same-origin API paths never receive LS credentials.
        if self.label_studio_url and self._is_authorized_ls_media_url(ref):
            if not self.label_studio_api_key:
                raise ImageRetrievalError(
                    "LABEL_STUDIO_API_KEY must be configured to retrieve authenticated Label Studio media URLs."
                )
            return ref, True

        return ref, False

    def fetch_image_bytes(self, reference: str, *, task_id: int | str | None = None) -> bytes:
        """Download image payload into memory with origin, redirect, timeout, and size limits."""
        current_url, requires_ls_auth = self.resolve_reference(reference, task_id=task_id)
        timeout = (min(10.0, self.config.timeout_seconds), self.config.timeout_seconds)

        for hop in range(_MAX_REDIRECTS + 1):
            candidate_ips = self._validate_http_targets(current_url)
            parsed = urlparse(current_url)
            port = _normalize_port(parsed.port, parsed.scheme)
            safe_target = sanitize_url(current_url)
            logger.debug("Fetching image from %s (hop=%d)", safe_target, hop)

            refreshed_retry = False
            while True:
                if requires_ls_auth and self._is_authorized_ls_media_url(current_url):
                    headers, used_pat_refresh = self._build_ls_auth_headers(
                        current_url, force_refresh=refreshed_retry
                    )
                else:
                    headers = {"User-Agent": "label-studio-yolov7-backend/1.0"}
                    used_pat_refresh = False

                headers["Host"] = parsed.netloc

                try:
                    response = self._request_with_validated_pins(
                        "GET",
                        current_url,
                        safe_url=safe_target,
                        hostname=parsed.hostname or "",
                        port=port,
                        candidate_ips=candidate_ips,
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

                if response.status_code == 401 and used_pat_refresh and not refreshed_retry:
                    response.close()
                    self._invalidate_cached_access_token()
                    refreshed_retry = True
                    continue
                break

            if 300 <= response.status_code < 400:
                location = response.headers.get("Location")
                response.close()
                if not location:
                    raise ImageRetrievalError(
                        f"Redirect response ({response.status_code}) missing Location header from '{safe_target}'."
                    )
                next_url = urljoin(current_url, location)
                # Never forward Label Studio credentials across origin boundaries or to non-media paths.
                requires_ls_auth = bool(requires_ls_auth and self._is_authorized_ls_media_url(next_url))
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
                    # Some presign flows return JSON {"presigned_url": "..."} instead of 302/303.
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
