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


def _bbox_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


@pytest.mark.parametrize("image_name", ["bus.jpg", "horses.jpg"])
def test_matches_upstream_detect_py_parity(tmp_path: Path, image_name: str) -> None:
    """Verify class, box coordinate, IoU, and confidence parity against upstream detect.py
    across both portrait (810x1080) and landscape (773x512) non-square images.
    """
    weights = _require_yolov7_and_weights("yolov7.pt")
    img_path = PUBLIC_IMAGES_DIR / image_name

    detector = YOLOv7Detector(weights, device="cpu", conf_thres=0.25, iou_thres=0.45)
    module_res = detector.predict_path(img_path)
    orig_w, orig_h = module_res.image_width, module_res.image_height
    assert orig_w != orig_h, f"Expected non-square test image for letterbox check, got {orig_w}x{orig_h}"

    detect_out = tmp_path / "detect_run"
    run_name = img_path.stem
    cmd = [
        sys.executable,
        str(YOLOV7_DIR / "detect.py"),
        "--weights",
        str(weights),
        "--source",
        str(img_path),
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
        run_name,
        "--exist-ok",
    ]
    subprocess.run(cmd, cwd=str(YOLOV7_DIR), check=True, capture_output=True, text=True)

    txt_file = detect_out / run_name / "labels" / f"{img_path.stem}.txt"
    assert txt_file.is_file()
    lines = [line.strip() for line in txt_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    upstream_dets: list[tuple[int, tuple[float, float, float, float], float]] = []
    for line in lines:
        parts = line.split()
        cls_id = int(parts[0])
        xc, yc, w, h, conf = (float(v) for v in parts[1:6])
        x1 = (xc - w / 2.0) * orig_w
        y1 = (yc - h / 2.0) * orig_h
        x2 = (xc + w / 2.0) * orig_w
        y2 = (yc + h / 2.0) * orig_h
        upstream_dets.append((cls_id, (x1, y1, x2, y2), conf))

    assert len(module_res.detections) == len(upstream_dets)

    unmatched = list(range(len(upstream_dets)))
    for mod_det in module_res.detections:
        same_class_candidates = [
            idx for idx in unmatched if upstream_dets[idx][0] == mod_det.class_id
        ]
        assert same_class_candidates, f"No unmatched upstream detection for class {mod_det.class_id}"

        best_idx = max(
            same_class_candidates,
            key=lambda idx: _bbox_iou(mod_det.bbox_xyxy, upstream_dets[idx][1]),
        )
        unmatched.remove(best_idx)
        up_cls, up_box, up_conf = upstream_dets[best_idx]

        iou_raw = _bbox_iou(mod_det.bbox_xyxy, up_box)
        rounded_mod = tuple(float(round(c)) for c in mod_det.bbox_xyxy)
        rounded_up = tuple(float(round(c)) for c in up_box)
        iou_rounded = _bbox_iou(rounded_mod, rounded_up)
        max_coord_diff = max(abs(a - b) for a, b in zip(mod_det.bbox_xyxy, up_box))
        assert mod_det.class_id == up_cls
        # detect.py calls .round() before saving normalized txt labels, which shifts tiny boxes by <=0.5px/edge.
        assert max_coord_diff <= 1.0, f"Coord diff {max_coord_diff:.3f}px on {image_name}"
        assert iou_raw >= 0.90, f"Low raw IoU {iou_raw:.4f} on {image_name}: {mod_det.bbox_xyxy} vs {up_box}"
        assert iou_rounded >= 0.99, f"Low rounded IoU {iou_rounded:.4f} on {image_name}: {rounded_mod} vs {rounded_up}"
        assert abs(mod_det.confidence - up_conf) <= 1e-3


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
