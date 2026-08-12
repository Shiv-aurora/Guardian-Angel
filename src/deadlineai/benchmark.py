"""Reproducible end-to-end benchmark harness."""

from __future__ import annotations

import hashlib
import json
import logging
import random
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from deadlineai.dataset import (
    ClipAnnotations,
    DatasetManifest,
    FrameAnnotation,
    HazardEvent,
    derive_hazard_events,
)
from deadlineai.dataset_tools import compute_dataset_fingerprint, validate_dataset_files
from deadlineai.decision import AEBRiskRegionDecision, DecisionConfig, NormalizedRegion
from deadlineai.detector.base import Detector
from deadlineai.detector.onnx_ssdlite import ONNXRuntimeSSDLiteDetector
from deadlineai.detector.torch_ssdlite import COCO_PERSON_CLASS_ID, TorchSSDLiteDetector
from deadlineai.environment import collect_environment
from deadlineai.evidence import EvidenceWriter
from deadlineai.media import FrameSource
from deadlineai.metrics import calculate_summary
from deadlineai.pipeline import PerceptionPipeline
from deadlineai.telemetry import TelemetrySeries

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    manifest: Path
    output: Path | None = None
    config_path: Path | None = None
    experiment: str = "baseline"
    optimization_stage: int = 0
    backend: str = "torch-cpu"
    device: str = "cpu"
    precision: str = "fp32"
    model_name: str = "ssdlite320_mobilenet_v3_large"
    weights_id: str = "SSDLite320_MobileNet_V3_Large_Weights.COCO_V1"
    deadline_ms: float = 100.0
    report_deadlines_ms: tuple[float, ...] = (50.0, 100.0, 150.0, 200.0)
    warmup: int = 20
    runs: int = 5
    confidence_threshold: float = 0.5
    iou_threshold: float = 0.5
    cpu_threads: int = 1
    interop_threads: int = 1
    preprocess_mode: str = "baseline"
    execution_mode: str = "eager"
    model_artifact: Path | None = None
    seed: int = 0
    warning_region: NormalizedRegion = field(
        default_factory=lambda: NormalizedRegion(0.15, 0.20, 0.85, 1.00)
    )
    critical_region: NormalizedRegion = field(
        default_factory=lambda: NormalizedRegion(0.30, 0.45, 0.70, 1.00)
    )

    def __post_init__(self) -> None:
        if not self.experiment.strip():
            raise ValueError("experiment must be a nonempty string")
        if self.optimization_stage < 0:
            raise ValueError("optimization_stage must be nonnegative")
        if self.backend not in {"torch-cpu", "onnxruntime-cpu"}:
            raise ValueError(f"unsupported backend: {self.backend}")
        if self.device != "cpu":
            raise ValueError("Guardian Angel Arm CPU experiments require device=cpu")
        if self.precision != "fp32":
            raise ValueError("the current PyTorch runtime path requires precision=fp32")
        if self.model_name != "ssdlite320_mobilenet_v3_large":
            raise ValueError("Phase 1.5 supports the frozen SSDLite model only")
        if self.weights_id != "SSDLite320_MobileNet_V3_Large_Weights.COCO_V1":
            raise ValueError("Phase 1.5 supports the frozen official COCO weights only")
        if self.deadline_ms <= 0:
            raise ValueError("deadline_ms must be positive")
        if not self.report_deadlines_ms or any(
            isinstance(value, bool) or value <= 0 for value in self.report_deadlines_ms
        ):
            raise ValueError("report_deadlines_ms must contain positive thresholds")
        if self.warmup < 0:
            raise ValueError("warmup must be nonnegative")
        if self.runs < 1:
            raise ValueError("runs must be at least 1")
        if self.cpu_threads < 1:
            raise ValueError("cpu_threads must be at least 1")
        if self.interop_threads < 1:
            raise ValueError("interop_threads must be at least 1")
        if self.preprocess_mode not in {"baseline", "direct-tensor"}:
            raise ValueError(f"unsupported preprocessing mode: {self.preprocess_mode}")
        if self.execution_mode not in {"eager", "torchscript", "onnxruntime"}:
            raise ValueError(f"unsupported execution mode: {self.execution_mode}")
        if self.backend == "onnxruntime-cpu" and self.model_artifact is None:
            raise ValueError("onnxruntime-cpu requires model_artifact")
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        if not 0.0 <= self.iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    output_directory: Path
    summary: dict[str, Any]


def _detector_for(config: BenchmarkConfig) -> Detector:
    if config.backend == "torch-cpu":
        return TorchSSDLiteDetector(
            confidence_threshold=config.confidence_threshold,
            cpu_threads=config.cpu_threads,
            interop_threads=config.interop_threads,
            preprocess_mode=config.preprocess_mode,
            execution_mode=config.execution_mode,
        )
    if config.backend == "onnxruntime-cpu":
        assert config.model_artifact is not None
        return ONNXRuntimeSSDLiteDetector(
            artifact_path=config.model_artifact,
            confidence_threshold=config.confidence_threshold,
            cpu_threads=config.cpu_threads,
            interop_threads=config.interop_threads,
        )
    raise ValueError(f"unsupported backend: {config.backend}")


def _annotation_for_frame(
    annotations: ClipAnnotations,
    by_index: dict[int, FrameAnnotation],
    *,
    frame_index: int,
    timestamp_ms: float | None,
    fps: float | None,
) -> FrameAnnotation | None:
    direct = by_index.get(frame_index)
    if direct is not None:
        return direct
    timestamped = [item for item in annotations.frames if item.timestamp_ms is not None]
    if timestamp_ms is None or not timestamped:
        return None
    closest = min(timestamped, key=lambda item: abs(float(item.timestamp_ms) - timestamp_ms))
    tolerance_ms = 500.0 / fps if fps is not None and fps > 0 else 0.5
    if abs(float(closest.timestamp_ms) - timestamp_ms) <= tolerance_ms:
        return closest
    return None


def _is_hazard_frame(
    annotation: FrameAnnotation | None,
    events: tuple[HazardEvent, ...],
    *,
    frame_index: int,
    timestamp_ms: float | None,
    transition_active: bool | None = None,
) -> bool | None:
    if annotation is not None and annotation.hazard_active is not None:
        return annotation.hazard_active
    if annotation is not None and annotation.event_id is not None:
        return True
    if events:
        return any(event.contains(frame_index, timestamp_ms) for event in events)
    return transition_active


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
    first_clip = manifest.clips[0]
    try:
        frame = next(iter(FrameSource(first_clip))).rgb
    except StopIteration as exc:
        raise RuntimeError(
            f"media source contains no decodable frames: {first_clip.media_path}"
        ) from exc
    pipeline.detector.prepare(frame)
    for _ in range(count):
        pipeline.process_frame(frame)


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
            for event in derive_hazard_events(clip_annotation):
                event_frames = [
                    frame
                    for frame in relevant_frames
                    if event.contains(frame["frame_index"], frame.get("timestamp_ms"))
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
                start_ms = event.start_timestamp_ms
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
                            first_match.get("timestamp_ms") if first_match is not None else None
                        ),
                        "detection_delay_frames": (
                            first_match["frame_index"] - start_frame
                            if first_match is not None and start_frame is not None
                            else None
                        ),
                        "detection_delay_ms": (
                            first_match["timestamp_ms"] - start_ms
                            if first_match is not None
                            and first_match.get("timestamp_ms") is not None
                            and start_ms is not None
                            else None
                        ),
                    }
                )
    return records


def _default_output_directory(repository: Path) -> Path:
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    return repository / "results" / run_id


def run_benchmark(
    config: BenchmarkConfig,
    *,
    detector: Detector | None = None,
    repository: str | Path | None = None,
) -> BenchmarkResult:
    repository_path = Path(repository or Path.cwd()).resolve()
    validation = validate_dataset_files(config.manifest)
    manifest = validation.manifest
    annotations_by_clip = validation.annotations
    telemetry_by_clip: dict[str, TelemetrySeries] = validation.telemetry
    dataset_fingerprint = compute_dataset_fingerprint(manifest)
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
    if config.backend in {"torch-cpu", "onnxruntime-cpu"}:
        import torch

        torch.manual_seed(config.seed)
    selected_detector = detector or _detector_for(config)
    try:
        decision = AEBRiskRegionDecision(
            DecisionConfig(
                confidence_threshold=config.confidence_threshold,
                warning_region=config.warning_region,
                critical_region=config.critical_region,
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
                annotations = annotations_by_clip[clip.id]
                annotation_index = annotations.by_frame_index()
                hazard_events = derive_hazard_events(annotations)
                telemetry = telemetry_by_clip.get(clip.id)
                media_metadata = validation.videos[clip.id]
                fps = media_metadata.fps
                decoded_count = 0
                transition_active = False
                has_transition_labels = any(
                    item.hazard_start or item.hazard_end for item in annotations.frames
                )
                for decoded in FrameSource(clip):
                    frame = decoded.rgb
                    frame_index = decoded.frame_index
                    timestamp_ms = decoded.timestamp_ms
                    annotation = _annotation_for_frame(
                        annotations,
                        annotation_index,
                        frame_index=frame_index,
                        timestamp_ms=timestamp_ms,
                        fps=fps,
                    )
                    telemetry_sample = (
                        telemetry.at_or_before(timestamp_ms)
                        if telemetry is not None and timestamp_ms is not None
                        else None
                    )
                    result = pipeline.process_frame(
                        frame,
                        vehicle_speed_mps=(
                            telemetry_sample.vehicle_speed_mps if telemetry_sample else None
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
                            _intersection_over_union(person.bbox_xyxy, ground_truth_bbox)
                            >= config.iou_threshold
                            for person in people
                        )
                        if ground_truth_bbox is not None
                        else bool(people)
                    )
                    deadline_violated = result.timings.total_ns > config.deadline_ms * 1_000_000.0
                    frame_records.append(
                        {
                            "run_index": run_index,
                            "clip_id": clip.id,
                            "frame_index": frame_index,
                            "timestamp_ms": timestamp_ms,
                            "source_frame": decoded.source_name,
                            "decode_ns": decoded.decode_ns,
                            "preprocessing_ns": result.timings.preprocessing_ns,
                            "inference_ns": result.timings.inference_ns,
                            "decision_ns": result.timings.decision_ns,
                            "total_ns": result.timings.total_ns,
                            "deadline_ms": config.deadline_ms,
                            "deadline_violated": deadline_violated,
                            "rss_bytes": rss_bytes,
                            "vehicle_speed_mps": (
                                telemetry_sample.vehicle_speed_mps
                                if telemetry_sample is not None
                                else None
                            ),
                            "distance_m": (
                                telemetry_sample.distance_m
                                if telemetry_sample is not None
                                else None
                            ),
                            "relative_speed_mps": (
                                telemetry_sample.relative_speed_mps
                                if telemetry_sample is not None
                                else None
                            ),
                            "person_detection_count": len(people),
                            "person_detected": bool(people),
                            "person_detection_matched": detection_matched,
                            "ground_truth_bbox_xyxy": (
                                list(ground_truth_bbox) if ground_truth_bbox is not None else None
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
                                if annotation is not None and annotation.expected_action is not None
                                else None
                            ),
                            "event_id": (annotation.event_id if annotation is not None else None),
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
                    decoded_count += 1
                if decoded_count == 0:
                    raise RuntimeError(
                        f"media source contains no decodable frames: {clip.media_path}"
                    )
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
        person_iou_threshold=config.iou_threshold,
        report_deadlines_ms=config.report_deadlines_ms,
    )
    summary["run"] = {
        "experiment": config.experiment,
        "optimization_stage": config.optimization_stage,
        "dataset_identifier": manifest.identifier,
        "dataset_fingerprint_sha256": dataset_fingerprint["digest"],
        "backend": config.backend,
        "device": config.device,
        "precision": config.precision,
        "model_name": selected_detector.model_name,
        "weights_id": selected_detector.weights_id,
        "runs": config.runs,
        "warmup": config.warmup,
        "cpu_threads": config.cpu_threads,
        "interop_threads": config.interop_threads,
        "preprocess_mode": config.preprocess_mode,
        "execution_mode": config.execution_mode,
        "runtime_conversion_s": getattr(selected_detector, "runtime_conversion_s", 0.0),
        "runtime_initialization_s": getattr(selected_detector, "runtime_initialization_s", 0.0),
        "model_artifact_size_bytes": getattr(selected_detector, "artifact_size_bytes", None),
        "model_artifact_sha256": getattr(selected_detector, "artifact_sha256", None),
    }

    output_directory = (config.output or _default_output_directory(repository_path)).resolve()
    serializable_config = {
        **asdict(config),
        "manifest": str(config.manifest.resolve()),
        "output": str(output_directory),
        "config_path": str(config.config_path.resolve()) if config.config_path else None,
        "model_artifact": (
            str(config.model_artifact.resolve()) if config.model_artifact is not None else None
        ),
        "dataset_identifier": manifest.identifier,
        "dataset_fingerprint": dataset_fingerprint,
        "dataset_fingerprint_sha256": dataset_fingerprint["digest"],
        "warning_region": asdict(config.warning_region),
        "critical_region": asdict(config.critical_region),
        "timing_clock": "time.perf_counter_ns",
        "model_initialization_timed": False,
        "warmup_timed": False,
        "media_decode_timed_in_pipeline": False,
        "inference_timing_scope": "torchvision model forward plus backend postprocessing",
    }
    config_hash_payload = {
        key: value
        for key, value in serializable_config.items()
        if key not in {"output", "config_path", "dataset_fingerprint"}
    }
    serializable_config["effective_config_sha256"] = hashlib.sha256(
        json.dumps(config_hash_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    serializable_config["config_file_sha256"] = (
        hashlib.sha256(config.config_path.read_bytes()).hexdigest()
        if config.config_path is not None
        else None
    )
    summary["run"]["effective_config_sha256"] = serializable_config["effective_config_sha256"]
    summary["run"]["config_file_sha256"] = serializable_config["config_file_sha256"]
    environment = collect_environment(
        repository=repository_path,
        backend=config.backend,
        model_name=selected_detector.model_name,
        weights_id=selected_detector.weights_id,
        cpu_threads=config.cpu_threads,
        interop_threads=config.interop_threads,
        preprocess_mode=config.preprocess_mode,
        execution_mode=config.execution_mode,
        experiment=config.experiment,
        optimization_stage=config.optimization_stage,
        device=config.device,
        precision=config.precision,
        dataset_fingerprint_sha256=dataset_fingerprint["digest"],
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
