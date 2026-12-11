"""Milestone 1 verification tests for the reusable WongKinYiu YOLOv7 inference module."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from backend.inference import (
    CheckpointLoadError,
    CheckpointNotFoundError,
    DeviceError,
    InvalidImageError,
    YOLOv7Detector,
    load_image_bgr,
    resolve_device,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
YOLOV7_DIR = REPO_ROOT / "third_party" / "yolov7"
MODELS_DIR = REPO_ROOT / "models"
PUBLIC_IMAGES_DIR = YOLOV7_DIR / "inference" / "images"


def _require_yolov7_and_weights(weight_name: str = "yolov7.pt") -> Path:
    weights_path = MODELS_DIR / weight_name
    if not YOLOV7_DIR.is_dir():
        pytest.skip("third_party/yolov7 not set up")
    if not weights_path.is_file():
        pytest.skip(f"Checkpoint {weights_path} not downloaded")
    return weights_path


def test_resolve_device_cpu_does_not_mutate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    device = resolve_device("cpu")
    assert device.type == "cpu"
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_resolve_device_rejects_invalid_spec() -> None:
    with pytest.raises(DeviceError):
        resolve_device("tpu:0")


def test_missing_checkpoint_raises_clear_error(tmp_path: Path) -> None:
    with pytest.raises(CheckpointNotFoundError):
        YOLOv7Detector(tmp_path / "does_not_exist.pt", device="cpu")


def test_incompatible_checkpoint_raises_checkpoint_load_error(tmp_path: Path) -> None:
    bad_ckpt = tmp_path / "not_a_model.pt"
    torch.save({"weights_only_dict": [1, 2, 3]}, bad_ckpt)
    with pytest.raises(CheckpointLoadError):
        YOLOv7Detector(bad_ckpt, device="cpu")


def test_cpu_fp16_rejected() -> None:
    weights = _require_yolov7_and_weights("yolov7-tiny.pt")
    with pytest.raises(DeviceError):
        YOLOv7Detector(weights, device="cpu", use_fp16=True)


def test_invalid_image_raises_error(tmp_path: Path) -> None:
    weights = _require_yolov7_and_weights("yolov7-tiny.pt")
    detector = YOLOv7Detector(weights, device="cpu")

    bad_img = tmp_path / "corrupt.jpg"
    bad_img.write_bytes(b"not an image")
    with pytest.raises(InvalidImageError):
        detector.predict_path(bad_img)

    with pytest.raises(InvalidImageError):
        detector.predict_bytes(b"")


def test_blank_image_returns_zero_detections() -> None:
    weights = _require_yolov7_and_weights("yolov7-tiny.pt")
    detector = YOLOv7Detector(weights, device="cpu")
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    result = detector.predict_image(blank)
    assert result.image_width == 640
    assert result.image_height == 480
    assert result.detections == []
    assert result.fp16 is False


@pytest.mark.parametrize("weight_name", ["yolov7.pt", "yolov7-tiny.pt"])
def test_cpu_inference_on_public_images(weight_name: str) -> None:
    weights = _require_yolov7_and_weights(weight_name)
    detector = YOLOv7Detector(weights, device="cpu", conf_thres=0.25, iou_thres=0.45)

    assert len(detector.class_names) == 80
    assert detector.model.training is False
    assert all(not p.requires_grad for p in detector.model.parameters())

    bus_path = PUBLIC_IMAGES_DIR / "bus.jpg"
    result = detector.predict_path(bus_path)
    assert result.image_width == 810
    assert result.image_height == 1080
    assert len(result.detections) >= 3

    classes_found = {det.class_name for det in result.detections}
    assert "bus" in classes_found
    assert "person" in classes_found

    for det in result.detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        assert 0.0 <= x1 < x2 <= result.image_width
        assert 0.0 <= y1 < y2 <= result.image_height
        assert 0.25 <= det.confidence <= 1.0


def test_threshold_and_max_detections_controls() -> None:
    weights = _require_yolov7_and_weights("yolov7.pt")
    detector = YOLOv7Detector(weights, device="cpu")
    bus_path = PUBLIC_IMAGES_DIR / "bus.jpg"

    normal = detector.predict_path(bus_path, conf_thres=0.25)
    strict = detector.predict_path(bus_path, conf_thres=0.85)
    capped = detector.predict_path(bus_path, conf_thres=0.25, max_detections=2)

    assert len(strict.detections) <= len(normal.detections)
    assert len(capped.detections) <= 2


def test_exif_orientation_preserved(tmp_path: Path) -> None:
    # Portrait raw array (H=120, W=80) rotated 90 degrees via EXIF tag 6 -> rendered (H=80, W=120).
    raw = np.zeros((120, 80, 3), dtype=np.uint8)
    raw[:, :, 2] = 200
    img_path = tmp_path / "exif_rotated.jpg"
    pil_img = Image.fromarray(raw)
    exif = pil_img.getexif()
    exif[274] = 6  # Orientation = Rotate 90 CW (270 CCW)
    pil_img.save(img_path, exif=exif)

    bgr = load_image_bgr(img_path)
    assert bgr.shape == (80, 120, 3)


def test_matches_upstream_detect_py_on_bus(tmp_path: Path) -> None:
    weights = _require_yolov7_and_weights("yolov7.pt")
    bus_path = PUBLIC_IMAGES_DIR / "bus.jpg"

    detector = YOLOv7Detector(weights, device="cpu", conf_thres=0.25, iou_thres=0.45)
    module_res = detector.predict_path(bus_path)

    detect_out = tmp_path / "detect_run"
    cmd = [
        sys.executable,
        str(YOLOV7_DIR / "detect.py"),
        "--weights",
        str(weights),
        "--source",
        str(bus_path),
        "--img-size",
        "640",
        "--conf-thres",
        "0.25",
        "--iou-thres",
        "0.45",
        "--device",
        "cpu",
        "--no-trace",
        "--nosave",
        "--save-txt",
        "--save-conf",
        "--project",
        str(detect_out),
        "--name",
        "bus",
        "--exist-ok",
    ]
    subprocess.run(cmd, cwd=str(YOLOV7_DIR), check=True, capture_output=True, text=True)

    txt_file = detect_out / "bus" / "labels" / "bus.txt"
    assert txt_file.is_file()
    lines = [line.strip() for line in txt_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(module_res.detections) == len(lines)

    module_classes = sorted(det.class_id for det in module_res.detections)
    detect_classes = sorted(int(line.split()[0]) for line in lines)
    assert module_classes == detect_classes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
@pytest.mark.parametrize("use_fp16", [False, True])
def test_cuda_inference_on_public_images(use_fp16: bool) -> None:
    weights = _require_yolov7_and_weights("yolov7.pt")
    detector = YOLOv7Detector(weights, device="cuda:0", use_fp16=use_fp16)

    horses_path = PUBLIC_IMAGES_DIR / "horses.jpg"
    result = detector.predict_path(horses_path)
    assert result.device.startswith("cuda")
    assert result.fp16 is use_fp16
    assert len(result.detections) >= 1
    assert any(det.class_name == "horse" for det in result.detections)
    for det in result.detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        assert 0.0 <= x1 < x2 <= result.image_width
        assert 0.0 <= y1 < y2 <= result.image_height
