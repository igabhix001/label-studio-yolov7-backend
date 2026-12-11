"""Prediction output validation and coordinate conversion to Label Studio format."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from typing import Any, Mapping

from backend.inference import InferenceResult
from backend.label_mapping import LabelMapper, MappedDetection


class PredictionValidationError(ValueError):
    """Raised when raw detections or converted coordinates fail validation invariants."""


@dataclass(frozen=True)
class ValidatedRectangle:
    """Validated Label Studio RectangleLabels prediction region."""

    region_id: str
    from_name: str
    to_name: str
    label: str
    score: float
    x_pct: float
    y_pct: float
    width_pct: float
    height_pct: float
    original_width: int
    original_height: int
    image_rotation: int = 0

    def to_label_studio_result(self) -> dict[str, Any]:
        """Serialize to native Label Studio RectangleLabels region JSON."""
        return {
            "id": self.region_id,
            "from_name": self.from_name,
            "to_name": self.to_name,
            "type": "rectanglelabels",
            "original_width": self.original_width,
            "original_height": self.original_height,
            "image_rotation": self.image_rotation,
            "score": self.score,
            "value": {
                "x": self.x_pct,
                "y": self.y_pct,
                "width": self.width_pct,
                "height": self.height_pct,
                "rotation": 0,
                "rectanglelabels": [self.label],
            },
        }


def xyxy_to_ls_percent(
    bbox_xyxy: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float]:
    """Convert original-image pixel xyxy coordinates into bounded Label Studio percentages."""
    if not isinstance(image_width, int) or isinstance(image_width, bool) or image_width <= 0:
        raise PredictionValidationError(f"Invalid image_width: {image_width!r}.")
    if not isinstance(image_height, int) or isinstance(image_height, bool) or image_height <= 0:
        raise PredictionValidationError(f"Invalid image_height: {image_height!r}.")

    if len(bbox_xyxy) != 4:
        raise PredictionValidationError(f"Expected 4 box coordinates, got {bbox_xyxy!r}.")

    x1, y1, x2, y2 = (float(c) for c in bbox_xyxy)
    if not all(math.isfinite(c) for c in (x1, y1, x2, y2)):
        raise PredictionValidationError(f"Non-finite bounding box coordinates: {bbox_xyxy!r}.")

    eps = 1e-4
    if x1 < -eps or y1 < -eps or x2 > image_width + eps or y2 > image_height + eps:
        raise PredictionValidationError(
            f"Bounding box {bbox_xyxy!r} exceeds original image dimensions ({image_width}x{image_height})."
        )

    x1 = max(0.0, min(x1, float(image_width)))
    y1 = max(0.0, min(y1, float(image_height)))
    x2 = max(0.0, min(x2, float(image_width)))
    y2 = max(0.0, min(y2, float(image_height)))

    if x2 <= x1 or y2 <= y1:
        raise PredictionValidationError(
            f"Bounding box has non-positive area after clipping: {(x1, y1, x2, y2)!r}."
        )

    x_pct = max(0.0, min((x1 / image_width) * 100.0, 100.0))
    y_pct = max(0.0, min((y1 / image_height) * 100.0, 100.0))
    width_pct = max(0.0, min(((x2 - x1) / image_width) * 100.0, 100.0 - x_pct))
    height_pct = max(0.0, min(((y2 - y1) / image_height) * 100.0, 100.0 - y_pct))

    if width_pct <= 0.0 or height_pct <= 0.0:
        raise PredictionValidationError(
            f"Converted percentage box has non-positive dimensions: {(x_pct, y_pct, width_pct, height_pct)!r}."
        )

    return (
        round(x_pct, 6),
        round(y_pct, 6),
        round(width_pct, 6),
        round(height_pct, 6),
    )


def validate_inference_result(
    result: InferenceResult,
    model_class_names: Mapping[int, str],
) -> None:
    """Verify raw inference result invariants before label mapping."""
    if result.image_width <= 0 or result.image_height <= 0:
        raise PredictionValidationError(
            f"Invalid inference image dimensions: {result.image_width}x{result.image_height}."
        )

    for det in result.detections:
        if det.class_id not in model_class_names:
            raise PredictionValidationError(
                f"Detection references unknown class_id={det.class_id}."
            )
        if not math.isfinite(det.confidence) or not (0.0 <= det.confidence <= 1.0):
            raise PredictionValidationError(
                f"Invalid detection confidence score: {det.confidence!r}."
            )
        xyxy_to_ls_percent(det.bbox_xyxy, result.image_width, result.image_height)


def build_validated_prediction(
    result: InferenceResult,
    *,
    model_class_names: Mapping[int, str],
    label_mapper: LabelMapper,
    model_version: str,
    from_name: str,
    to_name: str,
) -> dict[str, Any]:
    """Validate detections, apply class mapping, and serialize a Label Studio prediction dict."""
    if not from_name or not to_name:
        raise PredictionValidationError("from_name and to_name must be non-empty.")
    if not model_version:
        raise PredictionValidationError("model_version must be non-empty.")

    validate_inference_result(result, model_class_names)
    mapped_output = label_mapper.map_detections(result.detections)

    regions: list[dict[str, Any]] = []
    scores: list[float] = []
    for item in mapped_output.mapped:
        rect = _to_validated_rectangle(
            item,
            from_name=from_name,
            to_name=to_name,
            image_width=result.image_width,
            image_height=result.image_height,
        )
        regions.append(rect.to_label_studio_result())
        scores.append(rect.score)

    avg_score = round(sum(scores) / len(scores), 6) if scores else 0.0
    return {
        "result": regions,
        "score": avg_score,
        "model_version": model_version,
    }


def _to_validated_rectangle(
    item: MappedDetection,
    *,
    from_name: str,
    to_name: str,
    image_width: int,
    image_height: int,
) -> ValidatedRectangle:
    x_pct, y_pct, w_pct, h_pct = xyxy_to_ls_percent(
        item.bbox_xyxy, image_width, image_height
    )
    return ValidatedRectangle(
        region_id=uuid.uuid4().hex[:12],
        from_name=from_name,
        to_name=to_name,
        label=item.target_label,
        score=round(float(item.confidence), 6),
        x_pct=x_pct,
        y_pct=y_pct,
        width_pct=w_pct,
        height_pct=h_pct,
        original_width=image_width,
        original_height=image_height,
        image_rotation=0,
    )
