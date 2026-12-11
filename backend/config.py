"""YAML and environment-variable configuration loader and validator."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_IMAGE_BYTES = 20_971_520  # 20 MiB
DEFAULT_MAX_IMAGE_PIXELS = 50_000_000  # 50 MP decompression-bomb guard
MAX_YOLOV7_DETECTIONS = 300  # Upstream non_max_suppression max_det limit

_FORBIDDEN_YAML_SECRET_KEYS = {
    "api_key",
    "access_token",
    "token",
    "secret",
    "password",
    "basic_auth_pass",
    "basic_auth_user",
    "aws_access_key_id",
    "aws_secret_access_key",
}


class ConfigError(ValueError):
    """Raised when backend YAML or environment configuration is invalid."""


@dataclass(frozen=True)
class ModelConfig:
    """Validated YOLOv7 model configuration."""

    weights: Path
    version: str
    device: str
    image_size: int
    confidence_threshold: float
    iou_threshold: float
    max_detections: int
    use_fp16: bool


@dataclass(frozen=True)
class ImageRetrievalConfig:
    """Validated image retrieval security and limit settings."""

    timeout_seconds: float
    max_image_bytes: int
    max_image_pixels: int
    allowed_origins: tuple[str, ...]


@dataclass(frozen=True)
class BackendConfig:
    """Top-level validated backend configuration."""

    model: ModelConfig
    label_mapping: dict[str, str]
    image_retrieval: ImageRetrievalConfig
    allowed_model_dirs: tuple[Path, ...]


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _scan_for_secrets(node: Any, prefix: str = "") -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            key_str = str(key).strip().lower()
            full_key = f"{prefix}.{key}" if prefix else str(key)
            if key_str in _FORBIDDEN_YAML_SECRET_KEYS:
                raise ConfigError(
                    f"Secret key '{full_key}' must not be stored in YAML configuration; "
                    "supply credentials via environment variables instead."
                )
            _scan_for_secrets(value, prefix=full_key)
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            _scan_for_secrets(item, prefix=f"{prefix}[{idx}]")


def _parse_allowed_origins(raw_origins: Any, env_origins: str | None) -> tuple[str, ...]:
    items: list[str] = []
    if raw_origins is not None:
        if not isinstance(raw_origins, list):
            raise ConfigError("image_retrieval.allowed_origins must be a list of origin URLs.")
        items.extend(str(item).strip() for item in raw_origins if str(item).strip())

    if env_origins:
        items.extend(part.strip() for part in env_origins.split(",") if part.strip())

    validated: list[str] = []
    seen: set[str] = set()
    for origin in items:
        parsed = urlparse(origin)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ConfigError(
                f"Invalid allowed_origins entry '{origin}': expected 'https://host[:port]' or 'http://host[:port]'."
            )
        if parsed.username or parsed.password:
            raise ConfigError(f"allowed_origins entry must not embed credentials: '{origin}'.")
        if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
            raise ConfigError(
                f"allowed_origins entry '{origin}' must be an origin (scheme://host[:port]) without path or query."
            )
        normalized = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
        if normalized not in seen:
            seen.add(normalized)
            validated.append(normalized)
    return tuple(validated)


def _parse_allowed_model_dirs(raw_env: str | None) -> tuple[Path, ...]:
    if not raw_env:
        return ()
    dirs: list[Path] = []
    for part in raw_env.split(os.pathsep):
        cleaned = part.strip()
        if cleaned:
            dirs.append(Path(cleaned).resolve())
    return tuple(dirs)


def _validate_weights_path(weights_path: Path, allowed_dirs: tuple[Path, ...], check_exists: bool) -> Path:
    resolved = weights_path.resolve()
    if allowed_dirs:
        if not any(resolved.is_relative_to(allowed_dir) for allowed_dir in allowed_dirs):
            allowed_str = ", ".join(str(d) for d in allowed_dirs)
            raise ConfigError(
                f"Configured model.weights '{resolved}' is outside ALLOWED_MODEL_DIRS ({allowed_str})."
            )
    if check_exists:
        if not resolved.exists():
            raise ConfigError(f"Configured model.weights does not exist: '{resolved}'.")
        if not resolved.is_file():
            raise ConfigError(f"Configured model.weights is not a file: '{resolved}'.")
    return resolved


def load_config(
    config_path: str | Path | None = None,
    *,
    check_weights_exists: bool = True,
) -> BackendConfig:
    """Load and validate configuration from YAML plus deployment environment variables."""
    selected_path = config_path or os.environ.get("MODEL_CONFIG_PATH")
    if not selected_path:
        raise ConfigError(
            "Configuration path not provided. Set MODEL_CONFIG_PATH or pass config_path."
        )

    path = Path(selected_path)
    if not path.is_file():
        raise ConfigError(f"Configuration file not found: '{path}'.")

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Failed to parse YAML configuration '{path}': {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError("Top-level YAML configuration must be a mapping.")

    _scan_for_secrets(raw)

    allowed_top_keys = {"model", "label_mapping", "image_retrieval"}
    unknown_top = set(raw.keys()) - allowed_top_keys
    if unknown_top:
        raise ConfigError(
            f"Unsupported top-level configuration section(s): {', '.join(sorted(unknown_top))}."
        )

    model_section = raw.get("model")
    if not isinstance(model_section, dict):
        raise ConfigError("Missing required 'model' mapping in configuration.")

    allowed_model_keys = {
        "weights",
        "version",
        "device",
        "image_size",
        "confidence_threshold",
        "iou_threshold",
        "max_detections",
        "use_fp16",
    }
    unknown_model = set(model_section.keys()) - allowed_model_keys
    if unknown_model:
        raise ConfigError(
            f"Unsupported model configuration key(s): {', '.join(sorted(unknown_model))}."
        )

    weights_raw = model_section.get("weights")
    if not isinstance(weights_raw, str) or not weights_raw.strip():
        raise ConfigError("model.weights must be a non-empty file path string.")
    if "://" in weights_raw:
        raise ConfigError(
            "model.weights must be a local filesystem path; remote checkpoint URLs are prohibited."
        )

    allowed_model_dirs = _parse_allowed_model_dirs(os.environ.get("ALLOWED_MODEL_DIRS"))
    weights_path = _validate_weights_path(Path(weights_raw.strip()), allowed_model_dirs, check_weights_exists)

    version_raw = model_section.get("version")
    if not isinstance(version_raw, str) or not version_raw.strip():
        raise ConfigError("model.version must be a non-empty string.")
    version = version_raw.strip()

    device_raw = model_section.get("device", "auto")
    if not isinstance(device_raw, str) or not device_raw.strip():
        raise ConfigError("model.device must be a non-empty string (e.g., 'auto', 'cpu', 'cuda:0').")
    device = device_raw.strip()

    image_size = model_section.get("image_size", 640)
    if not _is_strict_int(image_size) or image_size < 32 or image_size % 32 != 0:
        raise ConfigError(
            f"model.image_size must be a positive multiple of 32 (>= 32), got {image_size!r}."
        )

    conf = model_section.get("confidence_threshold", 0.25)
    if not _is_strict_number(conf) or not math.isfinite(float(conf)) or not (0.0 <= float(conf) <= 1.0):
        raise ConfigError(
            f"model.confidence_threshold must be within [0.0, 1.0], got {conf!r}."
        )

    iou = model_section.get("iou_threshold", 0.45)
    if not _is_strict_number(iou) or not math.isfinite(float(iou)) or not (0.0 <= float(iou) <= 1.0):
        raise ConfigError(
            f"model.iou_threshold must be within [0.0, 1.0], got {iou!r}."
        )

    max_det = model_section.get("max_detections", 300)
    if not _is_strict_int(max_det) or not (1 <= max_det <= MAX_YOLOV7_DETECTIONS):
        raise ConfigError(
            f"model.max_detections must be an integer in [1, {MAX_YOLOV7_DETECTIONS}], got {max_det!r}."
        )

    use_fp16 = model_section.get("use_fp16", False)
    if not isinstance(use_fp16, bool):
        raise ConfigError(f"model.use_fp16 must be a boolean, got {use_fp16!r}.")
    if use_fp16 and device.lower() == "cpu":
        raise ConfigError("model.use_fp16=true is incompatible with model.device='cpu'.")

    raw_mapping = raw.get("label_mapping")
    if not isinstance(raw_mapping, dict) or not raw_mapping:
        raise ConfigError("label_mapping must be a non-empty mapping of model class -> Label Studio label.")
    label_mapping: dict[str, str] = {}
    for src, dst in raw_mapping.items():
        if not isinstance(src, str) or not src.strip() or src != src.strip():
            raise ConfigError(f"Invalid label_mapping source key: {src!r}.")
        if not isinstance(dst, str) or not dst.strip() or dst != dst.strip():
            raise ConfigError(f"Invalid label_mapping target value for '{src}': {dst!r}.")
        label_mapping[src] = dst

    retrieval_section = raw.get("image_retrieval", {})
    if retrieval_section is None:
        retrieval_section = {}
    if not isinstance(retrieval_section, dict):
        raise ConfigError("image_retrieval must be a mapping when provided.")
    unknown_ret = set(retrieval_section.keys()) - {
        "timeout_seconds",
        "max_image_bytes",
        "max_image_pixels",
        "allowed_origins",
    }
    if unknown_ret:
        raise ConfigError(
            f"Unsupported image_retrieval configuration key(s): {', '.join(sorted(unknown_ret))}."
        )

    timeout_seconds = retrieval_section.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS)
    if (
        not _is_strict_number(timeout_seconds)
        or not math.isfinite(float(timeout_seconds))
        or float(timeout_seconds) <= 0.0
        or float(timeout_seconds) > 300.0
    ):
        raise ConfigError(
            f"image_retrieval.timeout_seconds must be in (0, 300], got {timeout_seconds!r}."
        )

    max_image_bytes = retrieval_section.get("max_image_bytes", DEFAULT_MAX_IMAGE_BYTES)
    if not _is_strict_int(max_image_bytes) or max_image_bytes <= 0:
        raise ConfigError(
            f"image_retrieval.max_image_bytes must be a positive integer, got {max_image_bytes!r}."
        )

    max_image_pixels = retrieval_section.get("max_image_pixels", DEFAULT_MAX_IMAGE_PIXELS)
    if not _is_strict_int(max_image_pixels) or max_image_pixels <= 0:
        raise ConfigError(
            f"image_retrieval.max_image_pixels must be a positive integer, got {max_image_pixels!r}."
        )

    allowed_origins = _parse_allowed_origins(
        retrieval_section.get("allowed_origins"),
        os.environ.get("IMAGE_ALLOWED_ORIGINS"),
    )

    return BackendConfig(
        model=ModelConfig(
            weights=weights_path,
            version=version,
            device=device,
            image_size=image_size,
            confidence_threshold=float(conf),
            iou_threshold=float(iou),
            max_detections=max_det,
            use_fp16=use_fp16,
        ),
        label_mapping=label_mapping,
        image_retrieval=ImageRetrievalConfig(
            timeout_seconds=float(timeout_seconds),
            max_image_bytes=max_image_bytes,
            max_image_pixels=max_image_pixels,
            allowed_origins=allowed_origins,
        ),
        allowed_model_dirs=allowed_model_dirs,
    )
