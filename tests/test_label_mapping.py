"""Unit tests for configurable, case-sensitive class mapping."""

from __future__ import annotations

import pytest

from backend.inference import Detection
from backend.label_mapping import LabelMapper, LabelMappingError


COCO_SAMPLE_CLASSES = {0: "person", 1: "bicycle", 2: "car", 5: "bus", 7: "truck"}


def test_many_to_one_and_unmapped_classes() -> None:
    mapper = LabelMapper(
        {"person": "Person", "car": "Vehicle", "bus": "Vehicle", "truck": "Vehicle"},
        COCO_SAMPLE_CLASSES,
    )
    detections = [
        Detection(class_id=0, class_name="person", confidence=0.9, bbox_xyxy=(1, 2, 10, 20)),
        Detection(class_id=2, class_name="car", confidence=0.85, bbox_xyxy=(5, 5, 25, 25)),
        Detection(class_id=5, class_name="bus", confidence=0.80, bbox_xyxy=(10, 10, 50, 50)),
        Detection(class_id=1, class_name="bicycle", confidence=0.75, bbox_xyxy=(3, 3, 9, 9)),
    ]
    out = mapper.map_detections(detections)
    assert out.total_raw == 4
    assert out.ignored_count == 1
    assert out.ignored_classes == {"bicycle": 1}
    assert [(d.source_class_name, d.target_label) for d in out.mapped] == [
        ("person", "Person"),
        ("car", "Vehicle"),
        ("bus", "Vehicle"),
    ]


def test_non_coco_custom_model_mapping() -> None:
    custom_classes = {0: "obstacle", 1: "cone"}
    mapper = LabelMapper({"obstacle": "obstacle"}, custom_classes)
    mapper.validate_target_labels(["obstacle", "Object", "Person", "Vehicle"])

    detections = [
        Detection(class_id=0, class_name="obstacle", confidence=0.92, bbox_xyxy=(10, 20, 40, 60)),
        Detection(class_id=1, class_name="cone", confidence=0.71, bbox_xyxy=(1, 1, 5, 5)),
    ]
    out = mapper.map_detections(detections)
    assert len(out.mapped) == 1
    assert out.mapped[0].target_label == "obstacle"
    assert out.ignored_classes == {"cone": 1}


def test_case_sensitive_source_and_target_validation() -> None:
    with pytest.raises(LabelMappingError, match="not present in loaded checkpoint"):
        LabelMapper({"Person": "Person"}, COCO_SAMPLE_CLASSES)

    mapper = LabelMapper({"person": "person"}, COCO_SAMPLE_CLASSES)
    with pytest.raises(LabelMappingError, match="do not exist in Label Studio"):
        mapper.validate_target_labels(["Person", "Vehicle"])
