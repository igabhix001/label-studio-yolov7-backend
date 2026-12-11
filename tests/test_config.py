"""Unit tests for YAML and environment configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.config import ConfigError, load_config


def _write_yaml(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


def test_load_valid_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    weights = tmp_path / "yolov7.pt"
    weights.write_bytes(b"stub")
    cfg_file = _write_yaml(
        tmp_path / "model.yaml",
        f"""
model:
  weights: {weights.as_posix()}
  version: yolov7-test-v1
  device: cpu
  image_size: 640
  confidence_threshold: 0.3
  iou_threshold: 0.5
  max_detections: 100
  use_fp16: false

label_mapping:
  person: Person
  car: Vehicle
  bus: Vehicle

image_retrieval:
  timeout_seconds: 15
  max_image_bytes: 10485760
  allowed_origins:
    - https://images.example.com
""",
    )
    monkeypatch.setenv("IMAGE_ALLOWED_ORIGINS", "https://*.s3.amazonaws.com")
    cfg = load_config(cfg_file)
    assert cfg.model.weights == weights.resolve()
    assert cfg.model.version == "yolov7-test-v1"
    assert cfg.model.device == "cpu"
    assert cfg.model.image_size == 640
    assert cfg.model.confidence_threshold == pytest.approx(0.3)
    assert cfg.model.iou_threshold == pytest.approx(0.5)
    assert cfg.model.max_detections == 100
    assert cfg.model.use_fp16 is False
    assert cfg.label_mapping == {"person": "Person", "car": "Vehicle", "bus": "Vehicle"}
    assert cfg.image_retrieval.timeout_seconds == 15.0
    assert cfg.image_retrieval.max_image_bytes == 10485760
    assert cfg.image_retrieval.allowed_origins == (
        "https://images.example.com",
        "https://*.s3.amazonaws.com",
    )


@pytest.mark.parametrize(
    "snippet",
    [
        "version: ''",
        "image_size: 0",
        "image_size: 641",
        "image_size: true",
        "confidence_threshold: 1.5",
        "confidence_threshold: -0.1",
        "iou_threshold: 1.2",
        "max_detections: 0",
        "max_detections: 500",
        "use_fp16: 'yes'",
        "use_fp16: true\n  device: cpu",
        "weights: https://example.com/evil.pt",
    ],
)
def test_rejects_invalid_model_parameters(tmp_path: Path, snippet: str) -> None:
    weights = tmp_path / "yolov7.pt"
    weights.write_bytes(b"stub")
    base = {
        "weights": weights.as_posix(),
        "version": "v1",
        "device": "cpu",
        "image_size": 640,
        "confidence_threshold": 0.25,
        "iou_threshold": 0.45,
        "max_detections": 300,
        "use_fp16": False,
    }
    for line in snippet.splitlines():
        k, v = line.strip().split(":", 1)
        base[k.strip()] = v.strip()

    yaml_lines = ["model:"]
    for k, v in base.items():
        yaml_lines.append(f"  {k}: {v}")
    yaml_lines.extend(["label_mapping:", "  person: Person"])
    cfg_file = _write_yaml(tmp_path / "bad.yaml", "\n".join(yaml_lines))

    with pytest.raises(ConfigError):
        load_config(cfg_file)


def test_rejects_missing_checkpoint_and_outside_allowed_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_missing = _write_yaml(
        tmp_path / "missing.yaml",
        f"""
model:
  weights: {(tmp_path / "nope.pt").as_posix()}
  version: v1
label_mapping:
  person: Person
""",
    )
    with pytest.raises(ConfigError, match="does not exist"):
        load_config(cfg_missing)

    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    outside_weights = tmp_path / "outside.pt"
    outside_weights.write_bytes(b"stub")
    monkeypatch.setenv("ALLOWED_MODEL_DIRS", str(allowed_dir))
    cfg_outside = _write_yaml(
        tmp_path / "outside.yaml",
        f"""
model:
  weights: {outside_weights.as_posix()}
  version: v1
label_mapping:
  person: Person
""",
    )
    with pytest.raises(ConfigError, match="ALLOWED_MODEL_DIRS"):
        load_config(cfg_outside)


def test_rejects_secrets_in_yaml_and_empty_mapping(tmp_path: Path) -> None:
    weights = tmp_path / "yolov7.pt"
    weights.write_bytes(b"stub")

    cfg_secret = _write_yaml(
        tmp_path / "secret.yaml",
        f"""
model:
  weights: {weights.as_posix()}
  version: v1
  api_key: hard-coded-token
label_mapping:
  person: Person
""",
    )
    with pytest.raises(ConfigError, match="environment variables"):
        load_config(cfg_secret)

    cfg_empty_map = _write_yaml(
        tmp_path / "empty_map.yaml",
        f"""
model:
  weights: {weights.as_posix()}
  version: v1
label_mapping: {{}}
""",
    )
    with pytest.raises(ConfigError, match="label_mapping"):
        load_config(cfg_empty_map)
