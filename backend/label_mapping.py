"""Configurable, case-sensitive class mapping validated against loaded model classes."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from typing import Collection, Mapping, Sequence

from backend.inference import Detection

logger = logging.getLogger(__name__)


class LabelMappingError(ValueError):
    """Raised when configured class mappings do not match model or target labels."""


@dataclass(frozen=True)
class MappedDetection:
    """A detection mapped to its configured Label Studio target label."""

    class_id: int
    source_class_name: str
    target_label: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class MappedDetections:
    """Result of applying class mapping across a frame's detections."""

    mapped: list[MappedDetection]
    total_raw: int
    ignored_count: int
    ignored_classes: dict[str, int]


class LabelMapper:
    """Maps loaded checkpoint class names to configured Label Studio label names."""

    def __init__(
        self,
        mapping: Mapping[str, str],
        model_class_names: Mapping[int, str] | Sequence[str],
    ) -> None:
        if not mapping:
            raise LabelMappingError("label_mapping must contain at least one class mapping.")

        if isinstance(model_class_names, Mapping):
            available_names = {str(name) for name in model_class_names.values()}
        else:
            available_names = {str(name) for name in model_class_names}

        if not available_names:
            raise LabelMappingError("Loaded model reports zero class names.")

        validated: dict[str, str] = {}
        invalid_sources: list[str] = []
        for src_name, target_label in mapping.items():
            if not isinstance(src_name, str) or not src_name.strip():
                raise LabelMappingError(f"Invalid model class key in mapping: {src_name!r}.")
            if not isinstance(target_label, str) or not target_label.strip():
                raise LabelMappingError(
                    f"Invalid target Label Studio label for '{src_name}': {target_label!r}."
                )
            if src_name not in available_names:
                invalid_sources.append(src_name)
            else:
                validated[src_name] = target_label

        if invalid_sources:
            sample_available = ", ".join(sorted(available_names)[:15])
            suffix = "..." if len(available_names) > 15 else ""
            raise LabelMappingError(
                "Configured label_mapping references model class(es) not present in loaded checkpoint: "
                f"{', '.join(sorted(invalid_sources))}. "
                f"Checkpoint classes ({len(available_names)}): [{sample_available}{suffix}]."
            )

        self._mapping = validated
        self._available_names = frozenset(available_names)

    @property
    def mapping(self) -> dict[str, str]:
        return dict(self._mapping)

    @property
    def target_labels(self) -> frozenset[str]:
        return frozenset(self._mapping.values())

    def validate_target_labels(self, allowed_target_labels: Collection[str]) -> None:
        """Verify all configured mapped target labels exist in the project's Label Studio config."""
        allowed = set(allowed_target_labels)
        missing = sorted(label for label in self.target_labels if label not in allowed)
        if missing:
            raise LabelMappingError(
                "Configured target label(s) do not exist in Label Studio labeling config: "
                f"{', '.join(missing)}. Available project labels: {sorted(allowed)}."
            )

    def map_detections(self, detections: Sequence[Detection]) -> MappedDetections:
        """Map raw model detections; unmapped classes are ignored with non-sensitive diagnostics."""
        mapped: list[MappedDetection] = []
        ignored_counter: Counter[str] = Counter()

        for det in detections:
            target = self._mapping.get(det.class_name)
            if target is None:
                ignored_counter[det.class_name] += 1
                continue
            mapped.append(
                MappedDetection(
                    class_id=det.class_id,
                    source_class_name=det.class_name,
                    target_label=target,
                    confidence=det.confidence,
                    bbox_xyxy=det.bbox_xyxy,
                )
            )

        ignored_count = sum(ignored_counter.values())
        if ignored_count:
            logger.debug(
                "Ignored %d detection(s) from unmapped model classes: %s",
                ignored_count,
                dict(ignored_counter),
            )

        return MappedDetections(
            mapped=mapped,
            total_raw=len(detections),
            ignored_count=ignored_count,
            ignored_classes=dict(ignored_counter),
        )
