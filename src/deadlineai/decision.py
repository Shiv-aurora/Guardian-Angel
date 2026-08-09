"""Deterministic AEB pedestrian risk-region decision logic."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from deadlineai.detector.base import Detection

PERSON_CLASS_ID = 1


class Action(StrEnum):
    CLEAR = "CLEAR"
    WARN = "WARN"
    BRAKE = "BRAKE"


@dataclass(frozen=True, slots=True)
class NormalizedRegion:
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def __post_init__(self) -> None:
        values = (self.x_min, self.y_min, self.x_max, self.y_max)
        if any(not 0.0 <= value <= 1.0 for value in values):
            raise ValueError("region coordinates must be between 0 and 1")
        if self.x_min >= self.x_max or self.y_min >= self.y_max:
            raise ValueError("region minimums must be less than maximums")

    def contains(self, x: float, y: float) -> bool:
        return self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max


@dataclass(frozen=True, slots=True)
class DecisionConfig:
    confidence_threshold: float = 0.5
    warning_region: NormalizedRegion = NormalizedRegion(0.15, 0.20, 0.85, 1.00)
    critical_region: NormalizedRegion = NormalizedRegion(0.30, 0.45, 0.70, 1.00)

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        if not (
            self.warning_region.x_min <= self.critical_region.x_min
            and self.warning_region.y_min <= self.critical_region.y_min
            and self.warning_region.x_max >= self.critical_region.x_max
            and self.warning_region.y_max >= self.critical_region.y_max
        ):
            raise ValueError("critical_region must be contained within warning_region")


@dataclass(frozen=True, slots=True)
class Decision:
    action: Action
    triggering_detection: Detection | None
    centroid_normalized: tuple[float, float] | None


class AEBRiskRegionDecision:
    """Select the most conservative AEB action triggered by a person centroid."""

    def __init__(self, config: DecisionConfig | None = None) -> None:
        self.config = config or DecisionConfig()

    def decide(
        self,
        detections: Iterable[Detection],
        *,
        frame_width: int,
        frame_height: int,
        vehicle_speed_mps: float | None = None,
    ) -> Decision:
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("frame dimensions must be positive")
        # Accepted for forward-compatible, speed-aware policies. Phase 1 intentionally keeps zone
        # behavior independent of speed so the reference decision logic remains easy to audit.
        _ = vehicle_speed_mps

        best_action = Action.CLEAR
        best_detection: Detection | None = None
        best_centroid: tuple[float, float] | None = None
        severity = {Action.CLEAR: 0, Action.WARN: 1, Action.BRAKE: 2}

        for detection in detections:
            if (
                detection.class_id != PERSON_CLASS_ID
                or detection.score < self.config.confidence_threshold
            ):
                continue
            x_min, y_min, x_max, y_max = detection.bbox_xyxy
            centroid = (
                ((x_min + x_max) / 2.0) / frame_width,
                ((y_min + y_max) / 2.0) / frame_height,
            )
            if self.config.critical_region.contains(*centroid):
                action = Action.BRAKE
            elif self.config.warning_region.contains(*centroid):
                action = Action.WARN
            else:
                action = Action.CLEAR

            if severity[action] > severity[best_action]:
                best_action = action
                best_detection = detection
                best_centroid = centroid

        return Decision(best_action, best_detection, best_centroid)
