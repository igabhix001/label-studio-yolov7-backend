"""Reusable WongKinYiu YOLOv7 inference module.

Loads a trusted YOLOv7 checkpoint once per detector instance and executes
in-memory preprocessing, forward inference, NMS, and coordinate rescaling
using the pinned upstream WongKinYiu/yolov7 utilities.
"""

from __future__ import annotations

import logging
import math
import os
import pickle
import sys
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger(__name__)

DEFAULT_YOLOV7_DIR = Path(__file__).resolve().parent.parent / "third_party" / "yolov7"


class InferenceError(RuntimeError):
    """Base error raised by YOLOv7 inference operations."""


class CheckpointNotFoundError(FileNotFoundError, InferenceError):
    """Raised when the configured checkpoint file does not exist."""


class CheckpointLoadError(InferenceError):
    """Raised when a checkpoint cannot be loaded or has an incompatible format."""


class DeviceError(ValueError, InferenceError):
    """Raised when the requested compute device or precision is invalid or unavailable."""


class InvalidImageError(ValueError, InferenceError):
    """Raised when input image data cannot be decoded or has invalid dimensions."""


@dataclass(frozen=True)
class Detection:
    """Single object detection in original image pixel coordinates (xyxy)."""

    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class InferenceResult:
    """Inference output for a single image."""

    detections: list[Detection]
    image_width: int
    image_height: int
    inference_ms: float
    nms_ms: float
    device: str
    fp16: bool


def resolve_yolov7_dir(yolov7_dir: str | Path | None = None) -> Path:
    """Resolve and validate the pinned WongKinYiu/yolov7 checkout directory."""
    candidate = Path(
        yolov7_dir or os.environ.get("YOLOV7_DIR") or DEFAULT_YOLOV7_DIR
    ).resolve()
    required = (
        candidate / "models" / "experimental.py",
        candidate / "utils" / "datasets.py",
        candidate / "utils" / "general.py",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise InferenceError(
            f"Valid WongKinYiu YOLOv7 checkout not found at '{candidate}'. "
            f"Missing required files: {', '.join(missing)}. "
            "Run 'python scripts/setup_yolov7.py' first."
        )
    return candidate


def _import_yolov7_modules(yolov7_dir: Path):
    """Add pinned YOLOv7 checkout to sys.path and import upstream helpers."""
    yolov7_str = str(yolov7_dir)
    if yolov7_str not in sys.path:
        sys.path.insert(0, yolov7_str)

    from models.common import Conv
    from utils.datasets import letterbox
    from utils.general import check_img_size, non_max_suppression, scale_coords

    return Conv, letterbox, check_img_size, non_max_suppression, scale_coords


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve requested device string ('auto', 'cpu', 'cuda', 'cuda:0', '0') cleanly.

    Does not mutate CUDA_VISIBLE_DEVICES process-wide and fails explicitly when
    CUDA is requested but unavailable.
    """
    normalized = (device or "auto").strip().lower()
    if normalized == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if normalized == "cpu":
        return torch.device("cpu")

    if normalized == "cuda":
        index = 0
    elif normalized.startswith("cuda:"):
        index_str = normalized.split(":", 1)[1]
        if not index_str.isdigit():
            raise DeviceError(f"Invalid CUDA device specification: '{device}'.")
        index = int(index_str)
    elif normalized.isdigit():
        index = int(normalized)
    else:
        raise DeviceError(
            f"Unsupported device '{device}'. Expected 'auto', 'cpu', 'cuda', 'cuda:N', or GPU index."
        )

    if not torch.cuda.is_available():
        raise DeviceError(
            f"CUDA device '{device}' requested, but CUDA is unavailable on this host."
        )
    device_count = torch.cuda.device_count()
    if index < 0 or index >= device_count:
        raise DeviceError(
            f"CUDA device index {index} out of range (available GPUs: {device_count})."
        )
    return torch.device(f"cuda:{index}")


def load_image_bgr(source: str | Path | bytes) -> np.ndarray:
    """Decode an image file path or raw bytes into an EXIF-oriented BGR uint8 array."""
    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.is_file():
                raise InvalidImageError(f"Image file does not exist: '{path}'.")
            with Image.open(path) as img:
                oriented = ImageOps.exif_transpose(img)
                rgb = oriented.convert("RGB")
                rgb_arr = np.asarray(rgb, dtype=np.uint8)
        elif isinstance(source, (bytes, bytearray, memoryview)):
            raw = bytes(source)
            if not raw:
                raise InvalidImageError("Image payload is empty.")
            with Image.open(BytesIO(raw)) as img:
                oriented = ImageOps.exif_transpose(img)
                rgb = oriented.convert("RGB")
                rgb_arr = np.asarray(rgb, dtype=np.uint8)
        else:
            raise InvalidImageError(f"Unsupported image source type: {type(source).__name__}.")
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(f"Failed to decode image: {exc}") from exc

    if rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3 or rgb_arr.shape[0] <= 0 or rgb_arr.shape[1] <= 0:
        raise InvalidImageError(f"Decoded image has invalid shape: {rgb_arr.shape}.")

    # Convert RGB -> contiguous BGR to match OpenCV / YOLOv7 letterbox expectations.
    return np.ascontiguousarray(rgb_arr[:, :, ::-1])


def _normalize_class_names(raw_names: object) -> dict[int, str]:
    """Convert YOLOv7 model.names (list, tuple, or dict) into {int: str}."""
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in raw_names.items()}
    if isinstance(raw_names, (list, tuple)):
        return {idx: str(name) for idx, name in enumerate(raw_names)}
    raise CheckpointLoadError(
        f"Checkpoint model.names has unsupported type: {type(raw_names).__name__}."
    )


class YOLOv7Detector:
    """Stateful-per-worker, request-stateless wrapper around official WongKinYiu YOLOv7."""

    def __init__(
        self,
        weights_path: str | Path,
        *,
        device: str = "auto",
        img_size: int = 640,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        max_detections: int = 300,
        use_fp16: bool = False,
        yolov7_dir: str | Path | None = None,
    ) -> None:
        self._validate_thresholds(conf_thres=conf_thres, iou_thres=iou_thres, max_detections=max_detections)
        if not isinstance(img_size, int) or img_size <= 0:
            raise ValueError(f"img_size must be a positive integer, got {img_size!r}.")

        self.weights_path = Path(weights_path)
        if not self.weights_path.is_file():
            raise CheckpointNotFoundError(f"Checkpoint file not found: '{self.weights_path}'.")

        self.yolov7_dir = resolve_yolov7_dir(yolov7_dir)
        (
            conv_cls,
            self._letterbox,
            check_img_size,
            self._non_max_suppression,
            self._scale_coords,
        ) = _import_yolov7_modules(self.yolov7_dir)

        self.device = resolve_device(device)
        if use_fp16 and self.device.type == "cpu":
            raise DeviceError("FP16 inference is not supported on CPU; set use_fp16=False.")
        self.half = bool(use_fp16 and self.device.type == "cuda")

        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self.max_detections = int(max_detections)

        self.model = self._load_model(self.weights_path, self.device, conv_cls)
        raw_stride = getattr(self.model, "stride", None)
        if raw_stride is None:
            raise CheckpointLoadError("Loaded model does not expose 'stride' attribute.")
        self.stride = max(int(raw_stride.max()), 32)
        self.img_size = int(check_img_size(img_size, s=self.stride))

        base_model = self.model.module if hasattr(self.model, "module") else self.model
        if not hasattr(base_model, "names"):
            raise CheckpointLoadError("Loaded model does not expose class 'names'.")
        self.class_names = _normalize_class_names(base_model.names)
        if not self.class_names:
            raise CheckpointLoadError("Loaded checkpoint defines zero classes.")

        if self.half:
            try:
                self.model.half()
            except Exception as exc:
                raise DeviceError(f"Failed to convert model to FP16 on {self.device}: {exc}") from exc

        self._warmup()
        logger.info(
            "Loaded YOLOv7 checkpoint '%s' on %s (fp16=%s, img_size=%d, stride=%d, classes=%d)",
            self.weights_path.name,
            self.device,
            self.half,
            self.img_size,
            self.stride,
            len(self.class_names),
        )

    @staticmethod
    def _validate_thresholds(
        *,
        conf_thres: float,
        iou_thres: float,
        max_detections: int,
    ) -> None:
        if not (0.0 <= conf_thres <= 1.0) or not math.isfinite(conf_thres):
            raise ValueError(f"conf_thres must be within [0.0, 1.0], got {conf_thres!r}.")
        if not (0.0 <= iou_thres <= 1.0) or not math.isfinite(iou_thres):
            raise ValueError(f"iou_thres must be within [0.0, 1.0], got {iou_thres!r}.")
        if not isinstance(max_detections, int) or max_detections < 1:
            raise ValueError(f"max_detections must be a positive integer, got {max_detections!r}.")

    @staticmethod
    def _load_model(weights_path: Path, device: torch.device, conv_cls):
        """Load an operator-approved local YOLOv7 checkpoint.

        Security note: Legacy YOLOv7 checkpoints serialize pickled nn.Module graphs
        (e.g., models.yolo.Model), which PyTorch >=2.6 weights_only=True rejects.
        Explicit weights_only=False is restricted strictly to this controlled local
        checkpoint loader; untrusted uploads or remote checkpoint URLs are never
        accepted.
        """
        try:
            with torch.no_grad():
                ckpt = torch.load(str(weights_path), map_location=device, weights_only=False)
                if not isinstance(ckpt, dict):
                    raise CheckpointLoadError(
                        f"Expected checkpoint dict in '{weights_path}', got {type(ckpt).__name__}."
                    )
                raw_model = ckpt.get("ema") or ckpt.get("model")
                if raw_model is None or not isinstance(raw_model, torch.nn.Module):
                    raise CheckpointLoadError(
                        f"Checkpoint '{weights_path}' does not contain a valid 'ema' or 'model' nn.Module."
                    )
                model = raw_model.float().fuse().eval()
                for module in model.modules():
                    if isinstance(
                        module,
                        (
                            torch.nn.Hardswish,
                            torch.nn.LeakyReLU,
                            torch.nn.ReLU,
                            torch.nn.ReLU6,
                            torch.nn.SiLU,
                        ),
                    ):
                        module.inplace = True
                    elif isinstance(module, torch.nn.Upsample):
                        module.recompute_scale_factor = None
                    elif isinstance(module, conv_cls):
                        module._non_persistent_buffers_set = set()
        except CheckpointLoadError:
            raise
        except (
            OSError,
            EOFError,
            KeyError,
            AttributeError,
            TypeError,
            ValueError,
            RuntimeError,
            pickle.UnpicklingError,
        ) as exc:
            raise CheckpointLoadError(
                f"Failed to load compatible YOLOv7 checkpoint '{weights_path}': {exc}"
            ) from exc

        model.eval()
        for param in model.parameters():
            if param.is_leaf:
                param.requires_grad_(False)
        return model

    def _warmup(self) -> None:
        """Run a single dummy pass on CUDA so FP16 kernels and memory are validated at startup."""
        if self.device.type != "cuda":
            return
        dtype = torch.float16 if self.half else torch.float32
        dummy = torch.zeros((1, 3, self.img_size, self.img_size), device=self.device, dtype=dtype)
        with torch.inference_mode():
            self.model(dummy)
        torch.cuda.synchronize(self.device)

    def _preprocess(self, image_bgr: np.ndarray) -> tuple[torch.Tensor, tuple[float, float], tuple[float, float]]:
        """Apply YOLOv7 letterbox padding, BGR->RGB channel swap, CHW layout, and [0, 1] normalization."""
        resized, ratio, pad = self._letterbox(
            image_bgr,
            new_shape=(self.img_size, self.img_size),
            stride=self.stride,
            auto=True,
        )
        rgb_chw = np.ascontiguousarray(resized[:, :, ::-1].transpose(2, 0, 1))
        tensor = torch.from_numpy(rgb_chw).to(self.device)
        tensor = tensor.half() if self.half else tensor.float()
        tensor /= 255.0
        if tensor.ndimension() == 3:
            tensor = tensor.unsqueeze(0)
        return tensor, ratio, pad

    def predict_image(
        self,
        image_bgr: np.ndarray,
        *,
        conf_thres: float | None = None,
        iou_thres: float | None = None,
        max_detections: int | None = None,
        classes: Sequence[int] | None = None,
    ) -> InferenceResult:
        """Run YOLOv7 inference on a BGR uint8 numpy image array."""
        if not isinstance(image_bgr, np.ndarray) or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise InvalidImageError("Expected image as HxWx3 numpy.ndarray in BGR order.")
        orig_h, orig_w = image_bgr.shape[:2]
        if orig_h <= 0 or orig_w <= 0:
            raise InvalidImageError(f"Image has non-positive dimensions: {(orig_h, orig_w)}.")

        eff_conf = self.conf_thres if conf_thres is None else float(conf_thres)
        eff_iou = self.iou_thres if iou_thres is None else float(iou_thres)
        eff_max_det = self.max_detections if max_detections is None else int(max_detections)
        self._validate_thresholds(
            conf_thres=eff_conf,
            iou_thres=eff_iou,
            max_detections=eff_max_det,
        )

        tensor, ratio, pad = self._preprocess(image_bgr)
        class_filter: Iterable[int] | None = list(classes) if classes is not None else None

        with torch.inference_mode():
            t_start = time.perf_counter()
            raw_pred = self.model(tensor)[0]
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t_infer = time.perf_counter()

            nms_outputs = self._non_max_suppression(
                raw_pred,
                conf_thres=eff_conf,
                iou_thres=eff_iou,
                classes=class_filter,
            )
            t_nms = time.perf_counter()

            det = nms_outputs[0]
            detections: list[Detection] = []
            if len(det):
                if len(det) > eff_max_det:
                    det = det[:eff_max_det]

                # Rescale and clip inside inference_mode while det is an inference tensor.
                det[:, :4] = self._scale_coords(
                    tensor.shape[2:],
                    det[:, :4],
                    image_bgr.shape,
                    ratio_pad=(ratio, pad),
                )

                for row in det.detach().cpu().tolist():
                    x1, y1, x2, y2, conf, cls_val = row
                    if not all(math.isfinite(v) for v in (x1, y1, x2, y2, conf, cls_val)):
                        continue
                    x1 = max(0.0, min(float(x1), float(orig_w)))
                    y1 = max(0.0, min(float(y1), float(orig_h)))
                    x2 = max(0.0, min(float(x2), float(orig_w)))
                    y2 = max(0.0, min(float(y2), float(orig_h)))
                    if x2 <= x1 or y2 <= y1:
                        continue
                    cls_id = int(cls_val)
                    detections.append(
                        Detection(
                            class_id=cls_id,
                            class_name=self.class_names.get(cls_id, str(cls_id)),
                            confidence=float(conf),
                            bbox_xyxy=(x1, y1, x2, y2),
                        )
                    )

        return InferenceResult(
            detections=detections,
            image_width=orig_w,
            image_height=orig_h,
            inference_ms=(t_infer - t_start) * 1000.0,
            nms_ms=(t_nms - t_infer) * 1000.0,
            device=str(self.device),
            fp16=self.half,
        )

    def predict_path(
        self,
        image_path: str | Path,
        *,
        conf_thres: float | None = None,
        iou_thres: float | None = None,
        max_detections: int | None = None,
        classes: Sequence[int] | None = None,
    ) -> InferenceResult:
        """Decode an image file and run YOLOv7 inference."""
        image_bgr = load_image_bgr(image_path)
        return self.predict_image(
            image_bgr,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            max_detections=max_detections,
            classes=classes,
        )

    def predict_bytes(
        self,
        payload: bytes,
        *,
        conf_thres: float | None = None,
        iou_thres: float | None = None,
        max_detections: int | None = None,
        classes: Sequence[int] | None = None,
    ) -> InferenceResult:
        """Decode raw image bytes and run YOLOv7 inference."""
        image_bgr = load_image_bgr(payload)
        return self.predict_image(
            image_bgr,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            max_detections=max_detections,
            classes=classes,
        )
