"""Unit tests for prediction validation and Label Studio percentage coordinate conversion."""

from __future__ import annotations

import pytest

from backend.inference import Detection, InferenceResult
from backend.label_mapping import LabelMapper
from backend.predictions import (
    PredictionValidationError,
    build_validated_prediction,
    xyxy_to_ls_percent,
)


def test_coordinate_conversion_landscape_portrait_square() -> None:
    assert xyxy_to_ls_percent((100.0, 50.0, 500.0, 250.0), 1000, 500) == (10.0, 10.0, 40.0, 40.0)
    assert xyxy_to_ls_percent((0.0, 400.0, 200.0, 800.0), 400, 800) == (0.0, 50.0, 50.0, 50.0)
    assert xyxy_to_ls_percent((64.0, 128.0, 320.0, 384.0), 640, 640) == (10.0, 20.0, 40.0, 40.0)


@pytest.mark.parametrize(
    "box,w,h",
    [
        ((10.0, 10.0, 10.0, 50.0), 100, 100),  # zero width
        ((10.0, 20.0, 50.0, 20.0), 100, 100),  # zero height
        ((50.0, 10.0, 10.0, 50.0), 100, 100),  # inverted x
        ((0.0, 0.0, 150.0, 50.0), 100, 100),   # exceeds width
        ((-5.0, 0.0, 50.0, 50.0), 100, 100),   # negative coordinate
        ((float("nan"), 0.0, 50.0, 50.0), 100, 100),
    ],
)
def test_rejects_invalid_boxes(box, w: int, h: int) -> None:
    with pytest.raises(PredictionValidationError):
        xyxy_to_ls_percent(box, w, h)


def test_build_validated_prediction_with_mapped_and_empty_results() -> None:
    classes = {0: "person", 2: "car", 1: "bicycle"}
    mapper = LabelMapper({"person": "Person", "car": "Vehicle"}, classes)

    res = InferenceResult(
        detections=[
            Detection(0, "person", 0.91, (192.0, 216.0, 768.0, 648.0)),
            Detection(1, "bicycle", 0.88, (10.0, 10.0, 100.0, 100.0)),
        ],
        image_width=1920,
        image_height=1080,
        inference_ms=10.0,
        nms_ms=1.0,
        device="cpu",
        fp16=False,
    )
    pred = build_validated_prediction(
        res,
        model_class_names=classes,
        label_mapper=mapper,
        model_version="yolov7-public-v1",
        from_name="bbox",
        to_name="img",
    )
    assert pred["model_version"] == "yolov7-public-v1"
    assert pred["score"] == pytest.approx(0.91)
    assert len(pred["result"]) == 1
    region = pred["result"][0]
    assert region["from_name"] == "bbox"
    assert region["to_name"] == "img"
    assert region["type"] == "rectanglelabels"
    assert region["original_width"] == 1920
    assert region["original_height"] == 1080
    assert region["value"] == {
        "x": 10.0,
        "y": 20.0,
        "width": 30.0,
        "height": 40.0,
        "rotation": 0,
        "rectanglelabels": ["Person"],
    }

    empty_res = InferenceResult([], 640, 480, 5.0, 0.5, "cpu", False)
    empty_pred = build_validated_prediction(
        empty_res,
        model_class_names=classes,
        label_mapper=mapper,
        model_version="yolov7-public-v1",
        from_name="bbox",
        to_name="img",
    )
    assert empty_pred == {"result": [], "score": 0.0, "model_version": "yolov7-public-v1"}
