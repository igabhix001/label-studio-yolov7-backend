"""Label Studio ML Backend adapter for WongKinYiu YOLOv7 inference."""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from label_studio_ml.model import LabelStudioMLBase
from label_studio_ml.response import ModelResponse
from label_studio_ml.utils import DATA_UNDEFINED_NAME

from backend.config import BackendConfig, load_config
from backend.image_loader import SecureImageLoader
from backend.inference import InferenceError, YOLOv7Detector
from backend.label_mapping import LabelMapper
from backend.predictions import build_validated_prediction

logger = logging.getLogger(__name__)


@dataclass
class BackendRuntime:
    """Process-wide singleton holding validated config, model, mapper, and loader."""

    config: BackendConfig
    detector: YOLOv7Detector
    label_mapper: LabelMapper
    image_loader: SecureImageLoader
    infer_lock: threading.Lock


_RUNTIME_LOCK = threading.Lock()
_RUNTIME: BackendRuntime | None = None
_RUNTIME_ERROR: str | None = None


def initialize_runtime(
    config_path: str | Path | None = None,
    *,
    force_reload: bool = False,
) -> BackendRuntime:
    """Load configuration, initialize YOLOv7 detector once per worker, and validate mapping."""
    global _RUNTIME, _RUNTIME_ERROR

    with _RUNTIME_LOCK:
        if _RUNTIME is not None and not force_reload:
            return _RUNTIME

        try:
            config = load_config(config_path)
            detector = YOLOv7Detector(
                config.model.weights,
                device=config.model.device,
                img_size=config.model.image_size,
                conf_thres=config.model.confidence_threshold,
                iou_thres=config.model.iou_threshold,
                max_detections=config.model.max_detections,
                use_fp16=config.model.use_fp16,
            )
            label_mapper = LabelMapper(config.label_mapping, detector.class_names)
            image_loader = SecureImageLoader(config.image_retrieval)
            runtime = BackendRuntime(
                config=config,
                detector=detector,
                label_mapper=label_mapper,
                image_loader=image_loader,
                infer_lock=threading.Lock(),
            )
            _RUNTIME = runtime
            _RUNTIME_ERROR = None
            return runtime
        except Exception as exc:
            _RUNTIME = None
            _RUNTIME_ERROR = f"{exc.__class__.__name__}: {exc}"
            raise


def get_runtime() -> BackendRuntime:
    """Return initialized process-wide runtime or initialize lazily from MODEL_CONFIG_PATH."""
    if _RUNTIME is not None:
        return _RUNTIME
    return initialize_runtime()


def get_readiness_status() -> tuple[bool, dict[str, Any]]:
    """Return readiness boolean and non-sensitive health payload."""
    if _RUNTIME is None:
        return False, {
            "status": "NOT_READY",
            "ready": False,
            "model_class": YOLOv7MLBackend.__name__,
            "error": _RUNTIME_ERROR or "Model runtime has not been initialized.",
        }

    return True, {
        "status": "UP",
        "ready": True,
        "model_class": YOLOv7MLBackend.__name__,
        "model_version": _RUNTIME.config.model.version,
        "device": str(_RUNTIME.detector.device),
        "fp16": _RUNTIME.detector.half,
        "num_model_classes": len(_RUNTIME.detector.class_names),
        "mapped_classes": len(_RUNTIME.label_mapper.mapping),
    }


def reset_runtime_for_tests() -> None:
    """Clear cached singleton runtime (intended solely for unit/integration tests)."""
    global _RUNTIME, _RUNTIME_ERROR
    with _RUNTIME_LOCK:
        _RUNTIME = None
        _RUNTIME_ERROR = None


class YOLOv7MLBackend(LabelStudioMLBase):
    """Stateless Label Studio ML adapter delegating inference to BackendRuntime."""

    def setup(self) -> None:
        runtime = get_runtime()
        self.set("model_version", runtime.config.model.version)

    def _resolve_control_schema(self, runtime: BackendRuntime) -> tuple[str, str, str]:
        if not getattr(self, "label_interface", None):
            raise ValueError("Label Studio label_config is required for prediction.")

        from_name, to_name, value_key = self.get_first_tag_occurence(
            control_type="RectangleLabels",
            object_type="Image",
        )
        control_tag = self.label_interface.get_control(from_name)
        allowed_labels = list((control_tag.labels_attrs or {}).keys())
        if allowed_labels:
            runtime.label_mapper.validate_target_labels(allowed_labels)
        return from_name, to_name, value_key

    def predict(
        self,
        tasks: List[Dict[str, Any]],
        context: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> ModelResponse:
        runtime = get_runtime()
        if not tasks:
            return ModelResponse(
                model_version=runtime.config.model.version,
                predictions=[],
            )

        from_name, to_name, value_key = self._resolve_control_schema(runtime)
        predictions: list[dict[str, Any]] = []

        for task in tasks:
            task_id = task.get("id")
            data = task.get("data")
            if not isinstance(data, dict):
                raise ValueError(f"Task {task_id!r} is missing a valid 'data' mapping.")

            image_ref = data.get(value_key)
            if image_ref is None and DATA_UNDEFINED_NAME in data:
                image_ref = data.get(DATA_UNDEFINED_NAME)
            if not isinstance(image_ref, str) or not image_ref.strip():
                raise ValueError(
                    f"Task {task_id!r} is missing image reference under data['{value_key}']."
                )

            image_bgr = runtime.image_loader.load_image_bgr(image_ref, task_id=task_id)

            with runtime.infer_lock:
                try:
                    infer_res = runtime.detector.predict_image(image_bgr)
                except torch.cuda.OutOfMemoryError as exc:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    raise InferenceError(
                        "CUDA out of memory during YOLOv7 inference. "
                        "Use a smaller image_size, disable FP16/other GPU processes, or switch to CPU."
                    ) from exc

            prediction = build_validated_prediction(
                infer_res,
                model_class_names=runtime.detector.class_names,
                label_mapper=runtime.label_mapper,
                model_version=runtime.config.model.version,
                from_name=from_name,
                to_name=to_name,
            )
            predictions.append(prediction)

        return ModelResponse(
            model_version=runtime.config.model.version,
            predictions=predictions,
        )

    def fit(self, event: str, data: Any, **kwargs: Any) -> Dict[str, Any]:
        """Explicit no-op handler because model training is out of scope."""
        logger.info("Ignoring training/webhook event '%s' (inference-only backend).", event)
        return {
            "status": "ignored",
            "event": event,
            "reason": "Model training is out of scope for this inference-only backend.",
        }
