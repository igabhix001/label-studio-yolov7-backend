"""Milestone 1 smoke verification script across public YOLOv7 sample images."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.inference import YOLOv7Detector  # noqa: E402


def run_benchmark(weights: Path, source_dir: Path, device: str, use_fp16: bool) -> None:
    detector = YOLOv7Detector(weights, device=device, use_fp16=use_fp16)
    images = sorted(
        p for p in source_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    print(f"\n=== {weights.name} | device={detector.device} | fp16={detector.half} ===")
    for img_path in images:
        res = detector.predict_path(img_path)
        summary = ", ".join(
            f"{d.class_name}({d.confidence:.2f}@{[round(c, 1) for c in d.bbox_xyxy]})"
            for d in res.detections[:5]
        )
        more = f" (+{len(res.detections) - 5} more)" if len(res.detections) > 5 else ""
        print(
            f"  {img_path.name} ({res.image_width}x{res.image_height}): "
            f"{len(res.detections)} dets | infer={res.inference_ms:.1f}ms nms={res.nms_ms:.1f}ms | "
            f"{summary}{more}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Milestone 1 YOLOv7 inference on public images.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=REPO_ROOT / "models" / "yolov7.pt",
        help="Path to YOLOv7 checkpoint.",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=REPO_ROOT / "third_party" / "yolov7" / "inference" / "images",
        help="Directory containing public test images.",
    )
    args = parser.parse_args()

    run_benchmark(args.weights, args.source_dir, device="cpu", use_fp16=False)
    if torch.cuda.is_available():
        run_benchmark(args.weights, args.source_dir, device="cuda:0", use_fp16=False)
        run_benchmark(args.weights, args.source_dir, device="cuda:0", use_fp16=True)
    else:
        print("\nCUDA unavailable on this host; GPU benchmark skipped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
