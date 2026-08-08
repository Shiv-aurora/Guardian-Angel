"""Reproducible end-to-end benchmark harness."""

from __future__ import annotations

import hashlib
import logging
import random
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil

from deadlineai.dataset import (
    ClipAnnotations,
    DatasetManifest,
    FrameAnnotation,
    HazardEvent,
    load_annotations,
    load_manifest,
)
from deadlineai.decision import Action, DecisionConfig, HazardZoneDecision, NormalizedRegion
from deadlineai.detector.base import Detector
from deadlineai.detector.torch_ssdlite import COCO_PERSON_CLASS_ID, TorchSSDLiteDetector
from deadlineai.environment import collect_environment
from deadlineai.evidence import EvidenceWriter
from deadlineai.metrics import calculate_summary
from deadlineai.pipeline import PerceptionPipeline
from deadlineai.telemetry import TelemetrySeries, load_telemetry

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    manifest: Path
    output: Path | None = None
    backend: str = "torch-cpu"
    deadline_ms: float = 100.0
    warmup: int = 20
    runs: int = 5
    confidence_threshold: float = 0.5
    cpu_threads: int = 1
    seed: int = 0
    slow_region: NormalizedRegion = field(
        default_factory=lambda: NormalizedRegion(0.15, 0.20, 0.85, 1.00)
    )
    stop_region: NormalizedRegion = field(
        default_factory=lambda: NormalizedRegion(0.30, 0.45, 0.70, 1.00)
    )

    def __post_init__(self) -> None:
        if self.backend != "torch-cpu":
            raise ValueError(f"unsupported backend: {self.backend}; available: torch-cpu")
        if self.deadline_ms <= 0:
            raise ValueError("deadline_ms must be positive")
        if self.warmup < 0:
            raise ValueError("warmup must be nonnegative")
        if self.runs < 1:
            raise ValueError("runs must be at least 1")
        if self.cpu_threads < 1:
            raise ValueError("cpu_threads must be at least 1")
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    output_directory: Path
    summary: dict[str, Any]


def _detector_for(config: BenchmarkConfig) -> Detector:
    if config.backend == "torch-cpu":
        return TorchSSDLiteDetector(
            confidence_threshold=config.confidence_threshold,
            cpu_threads=config.cpu_threads,
        )
    raise ValueError(f"unsupported backend: {config.backend}")


def _open_video(path: Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"could not open video: {path}")
    return capture


def _frame_timestamp_ms(capture: cv2.VideoCapture, frame_index: int, fps: float) -> float:
    reported = float(capture.get(cv2.CAP_PROP_POS_MSEC))
    if reported > 0 or frame_index == 0:
        return reported
    return frame_index * 1000.0 / fps if fps > 0 else float(frame_index)


def _annotation_for_frame(
    annotations: ClipAnnotations,
    by_index: dict[int, FrameAnnotation],
    *,
    frame_index: int,
    timestamp_ms: float,
    fps: float,
) -> FrameAnnotation | None:
    direct = by_index.get(frame_index)
    if direct is not None:
        return direct
    timestamped = [item for item in annotations.frames if item.timestamp_ms is not None]
    if not timestamped:
        return None
    closest = min(timestamped, key=lambda item: abs(float(item.timestamp_ms) - timestamp_ms))
    tolerance_ms = 500.0 / fps if fps > 0 else 0.5
    if abs(float(closest.timestamp_ms) - timestamp_ms) <= tolerance_ms:
        return closest
    return None


def _is_hazard_frame(
    annotation: FrameAnnotation | None,
    events: tuple[HazardEvent, ...],
    *,
    frame_index: int,
    timestamp_ms: float,
    transition_active: bool | None = None,
) -> bool | None:
    if annotation is not None and annotation.hazard_active is not None:
        return annotation.hazard_active
    if annotation is not None and annotation.event_id is not None:
        return True
    if events:
        return any(event.contains(frame_index, timestamp_ms) for event in events)
    return transition_active


def _derived_events(annotations: ClipAnnotations) -> tuple[HazardEvent, ...]:
    if annotations.events:
        return annotations.events
    grouped: dict[str, list[FrameAnnotation]] = {}
    for frame in annotations.frames:
        if frame.event_id:
            grouped.setdefault(frame.event_id, []).append(frame)
    events: list[HazardEvent] = []
    for event_id, frames in grouped.items():
        frame_indices = [item.frame_index for item in frames if item.frame_index is not None]
        timestamps = [item.timestamp_ms for item in frames if item.timestamp_ms is not None]
        expected = next(
            (item.expected_action for item in frames if item.expected_action is not None),
            None,
        )
        events.append(
            HazardEvent(
                id=event_id,
                start_frame=min(frame_indices) if frame_indices else None,
                end_frame=max(frame_indices) if frame_indices else None,
                start_timestamp_ms=min(timestamps) if timestamps else None,
                end_timestamp_ms=max(timestamps) if timestamps else None,
                expected_action=expected or Action.STOP,
            )
        )
    if events:
        return tuple(events)

    ordered_frames = sorted(
        annotations.frames,
        key=lambda item: (
            item.frame_index if item.frame_index is not None else float("inf"),
            item.timestamp_ms if item.timestamp_ms is not None else float("inf"),
        ),
    )
    open_frame: FrameAnnotation | None = None
    transition_number = 0
    for frame in ordered_frames:
        if frame.hazard_start and open_frame is None:
            open_frame = frame
        if frame.hazard_end and open_frame is not None:
            transition_number += 1
            events.append(
                HazardEvent(
                    id=f"derived-transition-{transition_number:03d}",
                    start_frame=open_frame.frame_index,
                    end_frame=frame.frame_index,
                    start_timestamp_ms=open_frame.timestamp_ms,
                    end_timestamp_ms=frame.timestamp_ms,
                    expected_action=open_frame.expected_action or Action.STOP,
                )
            )
            open_frame = None
    if open_frame is not None and ordered_frames:
        last_frame = ordered_frames[-1]
        transition_number += 1
        events.append(
            HazardEvent(
                id=f"derived-transition-{transition_number:03d}",
                start_frame=open_frame.frame_index,
                end_frame=last_frame.frame_index,
                start_timestamp_ms=open_frame.timestamp_ms,
                end_timestamp_ms=last_frame.timestamp_ms,
                expected_action=open_frame.expected_action or Action.STOP,
            )
        )
    return tuple(events)


def _intersection_over_union(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    x_min = max(first[0], second[0])
    y_min = max(first[1], second[1])
    x_max = min(first[2], second[2])
    y_max = min(first[3], second[3])
    intersection = max(0.0, x_max - x_min) * max(0.0, y_max - y_min)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def _warmup(pipeline: PerceptionPipeline, manifest: DatasetManifest, count: int) -> None:
    if count == 0:
        return
    first_clip = manifest.clips[0]
    capture = _open_video(first_clip.video)
    try:
        success, frame = capture.read()
        if not success:
            raise RuntimeError(f"video contains no decodable frames: {first_clip.video}")
        for _ in range(count):
            pipeline.process_frame(frame)
    finally:
        capture.release()


def _event_records(
    frames: list[dict[str, Any]],
    clip_annotations: dict[str, ClipAnnotations],
    *,
    runs: int,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for run_index in range(runs):
        for clip_id, clip_annotation in clip_annotations.items():
            relevant_frames = [
                frame
                for frame in frames
                if frame["run_index"] == run_index and frame["clip_id"] == clip_id
            ]
            for event in _derived_events(clip_annotation):
                event_frames = [
                    frame
                    for frame in relevant_frames
                    if event.contains(frame["frame_index"], frame["timestamp_ms"])
                ]
                matching = [
                    frame
                    for frame in event_frames
                    if frame["action"] == event.expected_action.value
                ]
                first_match = matching[0] if matching else None
                first_event_frame = event_frames[0] if event_frames else None
                start_frame = (
                    event.start_frame
                    if event.start_frame is not None
                    else (first_event_frame["frame_index"] if first_event_frame else None)
                )
                start_ms = (
                    event.start_timestamp_ms
                    if event.start_timestamp_ms is not None
                    else (first_event_frame["timestamp_ms"] if first_event_frame else None)
                )
                records.append(
                    {
                        "run_index": run_index,
                        "clip_id": clip_id,
                        "event_id": event.id,
                        "expected_action": event.expected_action.value,
                        "start_frame": start_frame,
                        "end_frame": event.end_frame,
                        "start_timestamp_ms": start_ms,
                        "end_timestamp_ms": event.end_timestamp_ms,
                        "evaluated_frames": len(event_frames),
                        "detected": first_match is not None,
                        "detection_frame": (
                            first_match["frame_index"] if first_match is not None else None
                        ),
                        "detection_timestamp_ms": (
                            first_match["timestamp_ms"] if first_match is not None else None
                        ),
                        "detection_delay_frames": (
                            first_match["frame_index"] - start_frame
                            if first_match is not None and start_frame is not None
                            else None
                        ),
                        "detection_delay_ms": (
                            first_match["timestamp_ms"] - start_ms
                            if first_match is not None and start_ms is not None
                            else None
                        ),
                    }
                )
    return records


def _default_output_directory(repository: Path) -> Path:
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    return repository / "results" / run_id


def _manifest_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_benchmark(
    config: BenchmarkConfig,
    *,
    detector: Detector | None = None,
    repository: str | Path | None = None,
) -> BenchmarkResult:
    repository_path = Path(repository or Path.cwd()).resolve()
    manifest = load_manifest(config.manifest, require_files=True)
    annotations_by_clip = {
        clip.id: load_annotations(clip.annotations, expected_clip_id=clip.id)
        for clip in manifest.clips
    }
    telemetry_by_clip: dict[str, TelemetrySeries] = {
        clip.id: load_telemetry(clip.telemetry)
        for clip in manifest.clips
        if clip.telemetry is not None
    }
    LOGGER.info(
        "benchmark_start",
        extra={
            "details": {
                "dataset_identifier": manifest.identifier,
                "clips": len(manifest.clips),
                "backend": config.backend,
                "warmup": config.warmup,
                "runs": config.runs,
            }
        },
    )

    random.seed(config.seed)
    np.random.seed(config.seed)
    # Set backend RNG state before model construction even though the pretrained baseline is in
    # evaluation mode and is not expected to sample during inference.
    if config.backend == "torch-cpu":
        import torch

        torch.manual_seed(config.seed)
    selected_detector = detector or _detector_for(config)
    try:
        decision = HazardZoneDecision(
            DecisionConfig(
                confidence_threshold=config.confidence_threshold,
                slow_region=config.slow_region,
                stop_region=config.stop_region,
            )
        )
        pipeline = PerceptionPipeline(selected_detector, decision)
        _warmup(pipeline, manifest, config.warmup)
        LOGGER.info("warmup_complete", extra={"details": {"iterations": config.warmup}})

        process = psutil.Process()
        peak_rss_bytes: int | None = None
        frame_records: list[dict[str, Any]] = []
        measured_start = time.perf_counter_ns()
        for run_index in range(config.runs):
            for clip in manifest.clips:
                capture = _open_video(clip.video)
                annotations = annotations_by_clip[clip.id]
                annotation_index = annotations.by_frame_index()
                hazard_events = _derived_events(annotations)
                telemetry = telemetry_by_clip.get(clip.id)
                fps = float(capture.get(cv2.CAP_PROP_FPS))
                frame_index = 0
                transition_active = False
                has_transition_labels = any(
                    item.hazard_start or item.hazard_end for item in annotations.frames
                )
                try:
                    while True:
                        success, frame = capture.read()
                        if not success:
                            break
                        timestamp_ms = _frame_timestamp_ms(capture, frame_index, fps)
                        annotation = _annotation_for_frame(
                            annotations,
                            annotation_index,
                            frame_index=frame_index,
                            timestamp_ms=timestamp_ms,
                            fps=fps,
                        )
                        telemetry_sample = (
                            telemetry.at_or_before(timestamp_ms) if telemetry is not None else None
                        )
                        result = pipeline.process_frame(
                            frame,
                            robot_speed_mps=(
                                telemetry_sample.robot_speed_mps if telemetry_sample else None
                            ),
                        )
                        rss_bytes = process.memory_info().rss
                        peak_rss_bytes = max(peak_rss_bytes or 0, rss_bytes)
                        people = [
                            detection
                            for detection in result.detections
                            if detection.class_id == COCO_PERSON_CLASS_ID
                        ]
                        if annotation is not None and annotation.hazard_start:
                            transition_active = True
                        ground_truth_bbox = (
                            annotation.ground_truth_bbox_xyxy if annotation is not None else None
                        )
                        detection_matched = (
                            any(
                                _intersection_over_union(person.bbox_xyxy, ground_truth_bbox) >= 0.5
                                for person in people
                            )
                            if ground_truth_bbox is not None
                            else bool(people)
                        )
                        deadline_violated = (
                            result.timings.total_ns > config.deadline_ms * 1_000_000.0
                        )
                        frame_records.append(
                            {
                                "run_index": run_index,
                                "clip_id": clip.id,
                                "frame_index": frame_index,
                                "timestamp_ms": timestamp_ms,
                                "preprocessing_ns": result.timings.preprocessing_ns,
                                "inference_ns": result.timings.inference_ns,
                                "decision_ns": result.timings.decision_ns,
                                "total_ns": result.timings.total_ns,
                                "deadline_ms": config.deadline_ms,
                                "deadline_violated": deadline_violated,
                                "rss_bytes": rss_bytes,
                                "robot_speed_mps": (
                                    telemetry_sample.robot_speed_mps
                                    if telemetry_sample is not None
                                    else None
                                ),
                                "person_detection_count": len(people),
                                "person_detected": bool(people),
                                "person_detection_matched": detection_matched,
                                "ground_truth_bbox_xyxy": (
                                    list(ground_truth_bbox)
                                    if ground_truth_bbox is not None
                                    else None
                                ),
                                "person_detections": [
                                    {
                                        "bbox_xyxy": list(person.bbox_xyxy),
                                        "score": person.score,
                                    }
                                    for person in people
                                ],
                                "action": result.decision.action.value,
                                "person_present": (
                                    annotation.person_present if annotation is not None else None
                                ),
                                "expected_action": (
                                    annotation.expected_action.value
                                    if annotation is not None
                                    and annotation.expected_action is not None
                                    else None
                                ),
                                "event_id": (
                                    annotation.event_id if annotation is not None else None
                                ),
                                "hazard_frame": _is_hazard_frame(
                                    annotation,
                                    hazard_events,
                                    frame_index=frame_index,
                                    timestamp_ms=timestamp_ms,
                                    transition_active=(
                                        transition_active if has_transition_labels else None
                                    ),
                                ),
                            }
                        )
                        if annotation is not None and annotation.hazard_end:
                            transition_active = False
                        frame_index += 1
                finally:
                    capture.release()
                if frame_index == 0:
                    raise RuntimeError(f"video contains no decodable frames: {clip.video}")
        measured_end = time.perf_counter_ns()
    finally:
        selected_detector.close()

    elapsed_s = (measured_end - measured_start) / 1_000_000_000.0
    LOGGER.info(
        "measurement_complete",
        extra={"details": {"evaluated_frames": len(frame_records), "elapsed_s": elapsed_s}},
    )
    event_records = _event_records(
        frame_records,
        annotations_by_clip,
        runs=config.runs,
    )
    summary = calculate_summary(
        frame_records,
        event_records,
        deadline_ms=config.deadline_ms,
        elapsed_s=elapsed_s,
        peak_rss_bytes=peak_rss_bytes,
    )
    summary["run"] = {
        "dataset_identifier": manifest.identifier,
        "backend": config.backend,
        "model_name": selected_detector.model_name,
        "weights_id": selected_detector.weights_id,
        "runs": config.runs,
        "warmup": config.warmup,
    }

    output_directory = (config.output or _default_output_directory(repository_path)).resolve()
    serializable_config = {
        **asdict(config),
        "manifest": str(config.manifest.resolve()),
        "output": str(output_directory),
        "manifest_sha256": _manifest_digest(manifest.source_path),
        "dataset_identifier": manifest.identifier,
        "slow_region": asdict(config.slow_region),
        "stop_region": asdict(config.stop_region),
        "timing_clock": "time.perf_counter_ns",
        "model_initialization_timed": False,
        "warmup_timed": False,
    }
    environment = collect_environment(
        repository=repository_path,
        backend=config.backend,
        model_name=selected_detector.model_name,
        weights_id=selected_detector.weights_id,
        cpu_threads=config.cpu_threads,
    )
    EvidenceWriter(output_directory).write(
        config=serializable_config,
        environment=environment,
        frame_records=frame_records,
        event_records=event_records,
        summary=summary,
    )
    LOGGER.info(
        "evidence_written",
        extra={"details": {"output_directory": str(output_directory)}},
    )
    return BenchmarkResult(output_directory=output_directory, summary=summary)
