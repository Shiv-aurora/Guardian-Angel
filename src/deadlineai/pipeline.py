"""Timed perception-to-decision pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from deadlineai.decision import AEBRiskRegionDecision, Decision
from deadlineai.detector.base import Detection, Detector


@dataclass(frozen=True, slots=True)
class StageTimings:
    preprocessing_ns: int
    inference_ns: int
    decision_ns: int
    total_ns: int

    def __post_init__(self) -> None:
        if (
            min(
                self.preprocessing_ns,
                self.inference_ns,
                self.decision_ns,
                self.total_ns,
            )
            < 0
        ):
            raise ValueError("timings cannot be negative")


@dataclass(frozen=True, slots=True)
class PipelineResult:
    detections: tuple[Detection, ...]
    decision: Decision
    timings: StageTimings


class PerceptionPipeline:
    def __init__(self, detector: Detector, decision: AEBRiskRegionDecision) -> None:
        self.detector = detector
        self.decision = decision

    def process_frame(
        self,
        frame: Any,
        *,
        vehicle_speed_mps: float | None = None,
    ) -> PipelineResult:
        total_start = time.perf_counter_ns()

        preprocess_start = total_start
        model_input = self.detector.preprocess(frame)
        preprocess_end = time.perf_counter_ns()

        inference_start = preprocess_end
        detections = self.detector.infer(model_input)
        self.detector.synchronize()
        inference_end = time.perf_counter_ns()

        decision_start = inference_end
        height, width = frame.shape[:2]
        decision = self.decision.decide(
            detections,
            frame_width=int(width),
            frame_height=int(height),
            vehicle_speed_mps=vehicle_speed_mps,
        )
        decision_end = time.perf_counter_ns()

        return PipelineResult(
            detections=tuple(detections),
            decision=decision,
            timings=StageTimings(
                preprocessing_ns=preprocess_end - preprocess_start,
                inference_ns=inference_end - inference_start,
                decision_ns=decision_end - decision_start,
                total_ns=decision_end - total_start,
            ),
        )
