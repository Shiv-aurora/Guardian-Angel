"""Atomic, task-aligned benchmark harness for crossing classification."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil

from deadlineai.crossing.data import (
    CANONICAL_CROSSING_V1_PROTOCOL,
    CrossingDataError,
    CrossingFrameRecord,
    CrossingProtocolIdentity,
    CrossingValidationReport,
    SplitName,
    compute_crossing_fingerprint,
    enforce_crossing_protocol_identity,
    iter_frame_records,
    validate_crossing_dataset,
)
from deadlineai.crossing.evaluation import validate_completed_frozen_test_receipt
from deadlineai.crossing.metrics import ScoredFrame, quality_summary
from deadlineai.crossing.model import (
    CrossingCheckpointMetadata,
    LoadedCrossingCheckpoint,
    load_crossing_checkpoint,
    sha256_file,
)
from deadlineai.crossing.runtime.base import CrossingRuntime, RuntimeMetadata
from deadlineai.crossing.runtime.binding import model_state_sha256
from deadlineai.environment import collect_environment
from deadlineai.evidence import write_json, write_jsonl, write_summary_csv
from deadlineai.metrics import percentile

RuntimeFactory = Callable[[LoadedCrossingCheckpoint], CrossingRuntime]


@dataclass(frozen=True, slots=True)
class CrossingBenchmarkConfig:
    """Controls that are frozen for one crossing benchmark evidence directory."""

    manifest: Path
    split: Path
    checkpoint: Path
    output: Path
    evaluation_split: SplitName = SplitName.VALIDATION
    experiment: str = "baseline"
    optimization_stage: int = 0
    deadline_ms: float = 20.0
    report_deadlines_ms: tuple[float, ...] = (5.0, 10.0, 20.0, 30.0, 50.0, 100.0)
    warmup: int = 20
    runs: int = 5
    seed: int = 0
    frozen_test_receipt: Path | None = None
    protocol_identity: CrossingProtocolIdentity | None = CANONICAL_CROSSING_V1_PROTOCOL

    def __post_init__(self) -> None:
        for name in ("manifest", "split", "checkpoint", "output"):
            value = getattr(self, name)
            if not isinstance(value, Path):
                object.__setattr__(self, name, Path(value))
        try:
            object.__setattr__(self, "evaluation_split", SplitName(self.evaluation_split))
        except (TypeError, ValueError) as exc:
            raise ValueError("evaluation_split must be validation or test") from exc
        if self.evaluation_split is SplitName.TRAIN:
            raise ValueError("TRAIN benchmarking is prohibited; use validation or frozen TEST")
        if self.frozen_test_receipt is not None and not isinstance(self.frozen_test_receipt, Path):
            object.__setattr__(self, "frozen_test_receipt", Path(self.frozen_test_receipt))
        if self.evaluation_split is SplitName.TEST and self.frozen_test_receipt is None:
            raise ValueError(
                "TEST benchmarking requires a completed frozen TEST evaluation receipt"
            )
        if self.evaluation_split is SplitName.VALIDATION and self.frozen_test_receipt is not None:
            raise ValueError("frozen_test_receipt is valid only for TEST benchmarking")
        if self.protocol_identity is not None and not isinstance(
            self.protocol_identity, CrossingProtocolIdentity
        ):
            raise ValueError("protocol_identity must be a CrossingProtocolIdentity or None")
        if not isinstance(self.experiment, str) or not self.experiment.strip():
            raise ValueError("experiment must be a nonempty string")
        if (
            isinstance(self.optimization_stage, bool)
            or not isinstance(self.optimization_stage, int)
            or self.optimization_stage < 0
        ):
            raise ValueError("optimization_stage must be a nonnegative integer")
        _positive_finite(self.deadline_ms, "deadline_ms")
        if not self.report_deadlines_ms:
            raise ValueError("report_deadlines_ms must not be empty")
        for value in self.report_deadlines_ms:
            _positive_finite(value, "report_deadlines_ms")
        for name, value, minimum in (
            ("warmup", self.warmup, 0),
            ("runs", self.runs, 1),
            ("seed", self.seed, 0),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True, slots=True)
class CrossingBenchmarkResult:
    output_directory: Path
    summary: dict[str, Any]


@dataclass(slots=True)
class _Measurements:
    """Compact aggregates; raw per-frame dictionaries are never accumulated here."""

    deadline_thresholds_ms: tuple[float, ...]
    latencies_ns: dict[str, list[int]] = field(
        default_factory=lambda: {
            "decode": [],
            "preprocessing": [],
            "inference": [],
            "decision": [],
            "decoded_rgb_to_decision": [],
        }
    )
    deadline_violations: dict[float, int] = field(init=False)
    positive_deadline_violations: dict[float, int] = field(init=False)
    evaluated_frames: int = 0
    positive_frames: int = 0
    post_warmup_rss_bytes: int = 0
    peak_rss_bytes: int = 0

    def __post_init__(self) -> None:
        self.deadline_violations = {threshold: 0 for threshold in self.deadline_thresholds_ms}
        self.positive_deadline_violations = {
            threshold: 0 for threshold in self.deadline_thresholds_ms
        }

    def add(
        self,
        *,
        decode_ns: int,
        preprocessing_ns: int,
        inference_ns: int,
        decision_ns: int,
        decoded_rgb_to_decision_ns: int,
        label: int,
        rss_bytes: int,
    ) -> None:
        self.latencies_ns["decode"].append(decode_ns)
        self.latencies_ns["preprocessing"].append(preprocessing_ns)
        self.latencies_ns["inference"].append(inference_ns)
        self.latencies_ns["decision"].append(decision_ns)
        self.latencies_ns["decoded_rgb_to_decision"].append(decoded_rgb_to_decision_ns)
        self.evaluated_frames += 1
        self.positive_frames += label
        self.peak_rss_bytes = max(self.peak_rss_bytes, rss_bytes)
        for threshold_ms in self.deadline_thresholds_ms:
            if decoded_rgb_to_decision_ns > threshold_ms * 1_000_000.0:
                self.deadline_violations[threshold_ms] += 1
                if label == 1:
                    self.positive_deadline_violations[threshold_ms] += 1


def _positive_finite(value: Any, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ValueError(f"{name} must contain positive finite numbers")


def _path_exists(path: Path) -> bool:
    return os.path.lexists(path)


def _canonical_sha256(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_checkpoint_fingerprints(
    metadata: CrossingCheckpointMetadata,
    dataset_fingerprint: Mapping[str, Any],
) -> None:
    expected_dataset = metadata.dataset_fingerprint_sha256
    expected_split = metadata.split_fingerprint_sha256
    actual_dataset = str(dataset_fingerprint["digest"])
    actual_split = str(dataset_fingerprint["split_sha256"])
    if expected_dataset is None:
        raise ValueError("checkpoint metadata is missing the dataset fingerprint")
    if expected_split is None:
        raise ValueError("checkpoint metadata is missing the split fingerprint")
    if expected_dataset != actual_dataset:
        raise ValueError(
            "checkpoint dataset fingerprint does not match the supplied benchmark dataset"
        )
    if expected_split != actual_split:
        raise ValueError("checkpoint split fingerprint does not match the supplied split")


def _decode_jpeg_rgb(record: CrossingFrameRecord) -> tuple[np.ndarray, int]:
    decode_start = time.perf_counter_ns()
    bgr = cv2.imread(str(record.path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise CrossingDataError(f"JPEG frame cannot be decoded: {record.path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    decode_ns = time.perf_counter_ns() - decode_start
    return np.ascontiguousarray(rgb), decode_ns


def _validate_selected_record_images(records: Sequence[CrossingFrameRecord]) -> None:
    """Decode only the selected split and preserve per-sequence dimension invariants."""

    dimensions: dict[str, tuple[int, int]] = {}
    for record in records:
        frame, _ = _decode_jpeg_rgb(record)
        actual = (int(frame.shape[1]), int(frame.shape[0]))
        expected = dimensions.setdefault(record.sequence_id, actual)
        if actual != expected:
            raise CrossingDataError(
                f"sequence {record.sequence_id!r} has inconsistent decoded dimensions"
            )


def _sigmoid(logit: float) -> float:
    if not math.isfinite(logit):
        raise ValueError("runtime returned a non-finite crossing logit")
    if logit >= 0.0:
        exponent = math.exp(-logit)
        return 1.0 / (1.0 + exponent)
    exponent = math.exp(logit)
    return exponent / (1.0 + exponent)


def _decide(logit: float, threshold: float) -> tuple[float, str]:
    probability = _sigmoid(logit)
    state = "CROSSING_ALERT" if probability >= threshold else "CLEAR"
    return probability, state


def _warmup_runtime(
    runtime: CrossingRuntime,
    frame: np.ndarray,
    *,
    count: int,
    threshold: float,
) -> None:
    runtime.prepare(frame)
    runtime.synchronize()
    for _ in range(count):
        model_input = runtime.preprocess(frame)
        runtime.synchronize()
        logit = runtime.infer(model_input)
        runtime.synchronize()
        _decide(logit, threshold)
    runtime.synchronize()


def _measure_frame(
    runtime: CrossingRuntime,
    frame: np.ndarray,
    *,
    threshold: float,
) -> tuple[float, float, str, int, int, int, int]:
    """Measure the contiguous decoded-RGB-to-decision scope with explicit barriers."""
    runtime.synchronize()
    total_start = preprocessing_start = time.perf_counter_ns()
    model_input = runtime.preprocess(frame)
    runtime.synchronize()
    preprocessing_end = time.perf_counter_ns()

    inference_start = preprocessing_end
    logit = runtime.infer(model_input)
    runtime.synchronize()
    inference_end = time.perf_counter_ns()

    decision_start = inference_end
    probability, state = _decide(logit, threshold)
    decision_end = time.perf_counter_ns()
    return (
        logit,
        probability,
        state,
        preprocessing_end - preprocessing_start,
        inference_end - inference_start,
        decision_end - decision_start,
        decision_end - total_start,
    )


def _latency_summary(values_ns: Sequence[int]) -> dict[str, float | int | None]:
    values_ms = [value / 1_000_000.0 for value in values_ns]
    return {
        "count": len(values_ns),
        "p50_ms": percentile(values_ms, 50),
        "p95_ms": percentile(values_ms, 95),
        "p99_ms": percentile(values_ms, 99),
        "mean_ms": sum(values_ms) / len(values_ms) if values_ms else None,
        "min_ms": min(values_ms) if values_ms else None,
        "max_ms": max(values_ms) if values_ms else None,
    }


def _performance_summary(
    measurements: _Measurements,
    *,
    observed_wall_ns: int,
) -> dict[str, Any]:
    total_pipeline_ns = sum(measurements.latencies_ns["decoded_rgb_to_decision"])
    return {
        "preprocessing_latency": _latency_summary(measurements.latencies_ns["preprocessing"]),
        "inference_latency": _latency_summary(measurements.latencies_ns["inference"]),
        "decision_latency": _latency_summary(measurements.latencies_ns["decision"]),
        "decoded_rgb_to_decision_latency": _latency_summary(
            measurements.latencies_ns["decoded_rgb_to_decision"]
        ),
        "decode_latency_informational": _latency_summary(measurements.latencies_ns["decode"]),
        "pipeline_elapsed_s": total_pipeline_ns / 1_000_000_000.0,
        "throughput_fps": (
            measurements.evaluated_frames * 1_000_000_000.0 / total_pipeline_ns
            if total_pipeline_ns > 0
            else None
        ),
        "observed_wall_elapsed_s": observed_wall_ns / 1_000_000_000.0,
        "observed_wall_throughput_fps": (
            measurements.evaluated_frames * 1_000_000_000.0 / observed_wall_ns
            if observed_wall_ns > 0
            else None
        ),
    }


def _deadline_summary(
    measurements: _Measurements,
    *,
    primary_deadline_ms: float,
) -> dict[str, Any]:
    thresholds = []
    for threshold_ms in measurements.deadline_thresholds_ms:
        violations = measurements.deadline_violations[threshold_ms]
        positive_violations = measurements.positive_deadline_violations[threshold_ms]
        thresholds.append(
            {
                "deadline_ms": threshold_ms,
                "violations": violations,
                "violation_rate": (
                    violations / measurements.evaluated_frames
                    if measurements.evaluated_frames
                    else None
                ),
                "violation_percentage": (
                    100.0 * violations / measurements.evaluated_frames
                    if measurements.evaluated_frames
                    else None
                ),
                "crossing_frames": measurements.positive_frames,
                "crossing_frame_violations": positive_violations,
                "crossing_frame_violation_rate": (
                    positive_violations / measurements.positive_frames
                    if measurements.positive_frames
                    else None
                ),
            }
        )
    primary = next(item for item in thresholds if item["deadline_ms"] == primary_deadline_ms)
    return {
        **primary,
        "timing_scope": "decoded_rgb_to_decision",
        "thresholds": thresholds,
    }


def _serialize_config(
    config: CrossingBenchmarkConfig,
    *,
    output: Path,
    report: CrossingValidationReport,
    dataset_fingerprint: Mapping[str, Any],
    checkpoint_metadata: CrossingCheckpointMetadata,
    checkpoint_sha256: str,
    checkpoint_size_bytes: int,
    model_state_sha256: str,
    runtime_metadata: RuntimeMetadata,
    opencv_thread_count: int,
    pinned_protocol: Mapping[str, Any] | None,
    frozen_test_receipt: Mapping[str, Any] | None,
) -> dict[str, Any]:
    preprocessing = asdict(checkpoint_metadata.preprocessing)
    identities = {
        "dataset_fingerprint_sha256": dataset_fingerprint["digest"],
        "manifest_sha256": dataset_fingerprint["manifest_sha256"],
        "split_sha256": dataset_fingerprint["split_sha256"],
        "frames_sha256": dataset_fingerprint["frames_sha256"],
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_metadata_sha256": checkpoint_metadata.sha256(),
        "model_config_sha256": checkpoint_metadata.model.sha256(),
        "model_state_sha256": model_state_sha256,
        "preprocessing_config_sha256": _canonical_sha256(preprocessing),
        "runtime_artifact_sha256": runtime_metadata.artifact_sha256,
    }
    if frozen_test_receipt is not None:
        identities["frozen_test_evaluation_receipt_identity_sha256"] = frozen_test_receipt[
            "receipt_identity_sha256"
        ]
    effective_controls = {
        "schema_version": 1,
        "experiment": config.experiment,
        "optimization_stage": config.optimization_stage,
        "evaluation_split": config.evaluation_split.value,
        "deadline_ms": float(config.deadline_ms),
        "report_deadlines_ms": sorted(
            {float(config.deadline_ms), *map(float, config.report_deadlines_ms)}
        ),
        "warmup": config.warmup,
        "runs": config.runs,
        "seed": config.seed,
        "opencv_threading_control": "cv2.setNumThreads(0)",
        "opencv_threads": opencv_thread_count,
        "alert_threshold": checkpoint_metadata.alert_threshold,
        "model": checkpoint_metadata.model.canonical_dict(),
        "preprocessing": preprocessing,
        "runtime": {
            key: value
            for key, value in runtime_metadata.to_dict().items()
            if key not in {"startup_ns", "conversion_ns", "artifact_path"}
        },
        "identities": identities,
    }
    return {
        **effective_controls,
        "manifest": str(config.manifest.expanduser().resolve()),
        "split": str(config.split.expanduser().resolve()),
        "checkpoint": str(config.checkpoint.expanduser().resolve()),
        "output": str(output),
        "dataset_identifier": report.manifest.identifier,
        "dataset_fingerprint": dict(dataset_fingerprint),
        "pinned_protocol_identity": dict(pinned_protocol) if pinned_protocol is not None else None,
        "frozen_test_evaluation_receipt": (
            {
                "receipt_identity_sha256": frozen_test_receipt["receipt_identity_sha256"],
                "status": frozen_test_receipt["status"],
                "quality_gate_passed": frozen_test_receipt["quality_gate_passed"],
                "bug_recheck": frozen_test_receipt["bug_recheck"],
                "path": str(config.frozen_test_receipt.expanduser().resolve()),
            }
            if frozen_test_receipt is not None and config.frozen_test_receipt is not None
            else None
        ),
        "checkpoint_size_bytes": checkpoint_size_bytes,
        "checkpoint_metadata": checkpoint_metadata.canonical_dict(),
        "runtime": runtime_metadata.to_dict(),
        "effective_config_sha256": _canonical_sha256(effective_controls),
        "timing": {
            "clock": "time.perf_counter_ns",
            "runtime_initialization_timed": False,
            "warmup_timed": False,
            "jpeg_decode_in_decoded_rgb_to_decision_timing": False,
            "decoded_rgb_to_decision_scope": (
                "decoded RGB through deterministic threshold decision"
            ),
        },
    }


def _write_raw_record(output: Any, record: Mapping[str, Any]) -> None:
    output.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")


def _cleanup_staging(staging: Path | None) -> None:
    if staging is not None and staging.exists():
        shutil.rmtree(staging)


def run_crossing_benchmark(
    config: CrossingBenchmarkConfig,
    *,
    runtime: CrossingRuntime | None = None,
    runtime_factory: RuntimeFactory | None = None,
    repository: str | Path | None = None,
) -> CrossingBenchmarkResult:
    """Run the frozen split repeatedly and publish evidence only after full success.

    Exactly one of ``runtime`` and ``runtime_factory`` is required. A factory receives the
    verified CPU checkpoint and is invoked before warmup or any measured frame, allowing a CLI
    subprocess to establish fresh global thread pools.
    """
    if (runtime is None) == (runtime_factory is None):
        raise ValueError("provide exactly one of runtime or runtime_factory")

    output_directory = config.output.expanduser().resolve()
    if _path_exists(output_directory):
        raise FileExistsError(f"refusing to overwrite benchmark evidence: {output_directory}")

    # OpenCV documents zero as disabling its internal threading; it then reports one thread.
    cv2.setNumThreads(0)
    opencv_thread_count = int(cv2.getNumThreads())
    if opencv_thread_count != 1:
        raise RuntimeError(
            "OpenCV threading could not be disabled for the benchmark: "
            f"effective thread count={opencv_thread_count}"
        )

    # Structural validation and byte hashing do not decode pixels from unselected splits.
    report = validate_crossing_dataset(config.manifest, config.split, decode_images=False)
    dataset_fingerprint = compute_crossing_fingerprint(report)
    pinned_protocol = (
        enforce_crossing_protocol_identity(report, dataset_fingerprint, config.protocol_identity)
        if config.protocol_identity is not None
        else None
    )
    records = tuple(iter_frame_records(report, splits=[config.evaluation_split]))
    if not records:
        raise CrossingDataError(
            f"evaluation split {config.evaluation_split.value!r} contains no frames"
        )

    checkpoint_path = config.checkpoint.expanduser().resolve()
    checkpoint_sha256 = sha256_file(checkpoint_path)
    frozen_test_receipt: Mapping[str, Any] | None = None
    if config.evaluation_split is SplitName.TEST:
        if config.frozen_test_receipt is None:  # Defensive guard for deserialized configs.
            raise ValueError(
                "TEST benchmarking requires a completed frozen TEST evaluation receipt"
            )
        frozen_test_receipt = validate_completed_frozen_test_receipt(
            report,
            dataset_fingerprint,
            checkpoint_sha256,
            config.frozen_test_receipt,
            protocol_identity=config.protocol_identity,
        )

    # Held-out TEST pixels are first decoded only after its completed receipt passes preflight.
    _validate_selected_record_images(records)

    loaded_checkpoint = load_crossing_checkpoint(checkpoint_path, device="cpu")
    if loaded_checkpoint.artifact_sha256 != checkpoint_sha256:
        raise ValueError("loaded checkpoint SHA-256 does not match the checkpoint file")
    checkpoint_size_bytes = checkpoint_path.stat().st_size
    checkpoint_metadata = loaded_checkpoint.metadata
    _validate_checkpoint_fingerprints(checkpoint_metadata, dataset_fingerprint)
    source_model_state_sha256 = model_state_sha256(loaded_checkpoint.model)

    random.seed(config.seed)
    np.random.seed(config.seed)
    selected_runtime = (
        runtime if runtime is not None else runtime_factory(loaded_checkpoint)  # type: ignore[misc]
    )
    if not isinstance(selected_runtime, CrossingRuntime):
        raise TypeError("runtime or runtime_factory must provide a CrossingRuntime")
    runtime_metadata = selected_runtime.metadata
    if runtime_metadata.device != "cpu":
        with suppress(Exception):
            selected_runtime.close()
        raise ValueError("crossing benchmark inference requires an explicit CPU runtime")

    # The checkpoint model is no longer retained unless the selected runtime owns it.
    del loaded_checkpoint
    gc.collect()

    staging: Path | None = None
    runtime_open = True
    try:
        warmup_frame, _ = _decode_jpeg_rgb(records[0])
        _warmup_runtime(
            selected_runtime,
            warmup_frame,
            count=config.warmup,
            threshold=checkpoint_metadata.alert_threshold,
        )

        process = psutil.Process()
        post_warmup_rss_bytes = process.memory_info().rss
        thresholds = tuple(
            sorted({float(config.deadline_ms), *map(float, config.report_deadlines_ms)})
        )
        measurements = _Measurements(thresholds)
        measurements.post_warmup_rss_bytes = post_warmup_rss_bytes
        measurements.peak_rss_bytes = post_warmup_rss_bytes
        quality_frames: list[ScoredFrame] = []

        output_directory.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{output_directory.name}.staging-",
                dir=output_directory.parent,
            )
        )
        raw_path = staging / "raw_frames.jsonl"
        observed_start = time.perf_counter_ns()
        with raw_path.open("w", encoding="utf-8") as raw_output:
            for run_index in range(config.runs):
                for record in records:
                    frame, decode_ns = _decode_jpeg_rgb(record)
                    (
                        logit,
                        probability,
                        state,
                        preprocessing_ns,
                        inference_ns,
                        decision_ns,
                        decoded_rgb_to_decision_ns,
                    ) = _measure_frame(
                        selected_runtime,
                        frame,
                        threshold=checkpoint_metadata.alert_threshold,
                    )
                    rss_bytes = process.memory_info().rss
                    measurements.add(
                        decode_ns=decode_ns,
                        preprocessing_ns=preprocessing_ns,
                        inference_ns=inference_ns,
                        decision_ns=decision_ns,
                        decoded_rgb_to_decision_ns=decoded_rgb_to_decision_ns,
                        label=record.label,
                        rss_bytes=rss_bytes,
                    )
                    _write_raw_record(
                        raw_output,
                        {
                            "run_index": run_index,
                            "sequence_id": record.sequence_id,
                            "frame_index": record.frame_index,
                            "source_frame": record.path.name,
                            "source_category": record.source_category.value,
                            "split": record.split.value,
                            "label": record.label,
                            "logit": logit,
                            "probability": probability,
                            "state": state,
                            "alert_threshold": checkpoint_metadata.alert_threshold,
                            "decode_ns": decode_ns,
                            "preprocessing_ns": preprocessing_ns,
                            "inference_ns": inference_ns,
                            "decision_ns": decision_ns,
                            "decoded_rgb_to_decision_ns": decoded_rgb_to_decision_ns,
                            "deadline_ms": float(config.deadline_ms),
                            "deadline_violated": (
                                decoded_rgb_to_decision_ns > config.deadline_ms * 1_000_000.0
                            ),
                            "rss_bytes": rss_bytes,
                            "rss_delta_from_post_warmup_bytes": (rss_bytes - post_warmup_rss_bytes),
                        },
                    )
                    if run_index == 0:
                        quality_frames.append(
                            ScoredFrame(
                                sequence_id=record.sequence_id,
                                frame_index=record.frame_index,
                                label=record.label,
                                probability=probability,
                                source_category=record.source_category.value,
                            )
                        )
        observed_wall_ns = time.perf_counter_ns() - observed_start

        # Close is part of run validity but remains outside all per-frame measurements.
        selected_runtime.close()
        runtime_open = False

        postrun_fingerprint = compute_crossing_fingerprint(report)
        if postrun_fingerprint != dataset_fingerprint:
            raise CrossingDataError("benchmark dataset changed while the run was in progress")
        if frozen_test_receipt is not None and config.frozen_test_receipt is not None:
            postrun_receipt = validate_completed_frozen_test_receipt(
                report,
                dataset_fingerprint,
                checkpoint_sha256,
                config.frozen_test_receipt,
                protocol_identity=config.protocol_identity,
            )
            if postrun_receipt != frozen_test_receipt:
                raise ValueError("frozen TEST evaluation receipt changed during the benchmark")

        quality = quality_summary(
            quality_frames,
            checkpoint_metadata.alert_threshold,
            nominal_fps=report.manifest.nominal_fps,
        )
        event_records = quality["events"].pop("events")
        for category in quality["by_source_category"].values():
            category["events"].pop("events", None)
        serialized_events = [
            {
                "run_index": 0,
                "split": config.evaluation_split.value,
                **event,
            }
            for event in event_records
        ]

        serializable_config = _serialize_config(
            config,
            output=output_directory,
            report=report,
            dataset_fingerprint=dataset_fingerprint,
            checkpoint_metadata=checkpoint_metadata,
            checkpoint_sha256=checkpoint_sha256,
            checkpoint_size_bytes=checkpoint_size_bytes,
            model_state_sha256=source_model_state_sha256,
            runtime_metadata=runtime_metadata,
            opencv_thread_count=opencv_thread_count,
            pinned_protocol=pinned_protocol,
            frozen_test_receipt=frozen_test_receipt,
        )
        performance = _performance_summary(measurements, observed_wall_ns=observed_wall_ns)
        deadline = _deadline_summary(
            measurements,
            primary_deadline_ms=float(config.deadline_ms),
        )
        summary = {
            "schema_version": 1,
            "run": {
                "experiment": config.experiment,
                "optimization_stage": config.optimization_stage,
                "dataset_identifier": report.manifest.identifier,
                "evaluation_split": config.evaluation_split.value,
                "evaluated_frames_per_run": len(records),
                "evaluated_frames_total": measurements.evaluated_frames,
                "quality_scored_run_index": 0,
                "runs": config.runs,
                "warmup": config.warmup,
                "alert_threshold": checkpoint_metadata.alert_threshold,
                "effective_config_sha256": serializable_config["effective_config_sha256"],
                **serializable_config["identities"],
            },
            "runtime": runtime_metadata.to_dict(),
            "performance": performance,
            "deadline": deadline,
            "memory": {
                "post_warmup_rss_bytes": measurements.post_warmup_rss_bytes,
                "peak_process_rss_bytes": measurements.peak_rss_bytes,
                "peak_rss_delta_from_post_warmup_bytes": (
                    measurements.peak_rss_bytes - measurements.post_warmup_rss_bytes
                ),
            },
            "quality": quality,
            "measurement_notes": {
                "percentile_method": ("linear interpolation between adjacent ordered observations"),
                "decode_scope": (
                    "JPEG read, decode, and BGR-to-RGB conversion; informational and excluded "
                    "from decoded-RGB-to-decision latency"
                ),
                "decoded_rgb_to_decision_scope": (
                    "shared preprocessing, synchronous raw-logit inference, and deterministic "
                    "sigmoid plus checkpoint-threshold decision"
                ),
                "throughput_scope": "sum of decoded-RGB-to-decision frame timings",
                "observed_wall_scope": (
                    "repeated frame loop including JPEG decode and orchestration"
                ),
                "quality_scope": "run_index 0 only; repeated runs do not multiply quality samples",
                "rss_scope": "absolute process RSS sampled after each measured decision",
                "opencv_threading": (
                    "cv2.setNumThreads(0) disables OpenCV internal threading; "
                    "effective count is recorded in config and environment evidence"
                ),
            },
        }
        repository_path = Path(repository or Path.cwd()).resolve()
        environment = collect_environment(
            repository=repository_path,
            backend=runtime_metadata.backend,
            model_name=runtime_metadata.model_name,
            weights_id=checkpoint_metadata.model.weights_id,
            cpu_threads=runtime_metadata.cpu_threads,
            interop_threads=runtime_metadata.interop_threads,
            preprocess_mode="letterbox-imagenet-fp32",
            execution_mode=runtime_metadata.execution_mode,
            experiment=config.experiment,
            optimization_stage=config.optimization_stage,
            device=runtime_metadata.device,
            precision=runtime_metadata.precision,
            dataset_fingerprint_sha256=str(dataset_fingerprint["digest"]),
        )
        environment["crossing_benchmark"] = {
            "evaluation_split": config.evaluation_split.value,
            "checkpoint_sha256": checkpoint_sha256,
            "model_state_sha256": source_model_state_sha256,
            "opencv_threading_control": "cv2.setNumThreads(0)",
            "opencv_threads": opencv_thread_count,
            "timing_scope": "decoded_rgb_to_decision",
            "pinned_protocol_identity": pinned_protocol,
            "frozen_test_evaluation_receipt_identity_sha256": (
                frozen_test_receipt["receipt_identity_sha256"]
                if frozen_test_receipt is not None
                else None
            ),
            "runtime": runtime_metadata.to_dict(),
        }

        write_json(staging / "config.json", serializable_config)
        write_json(staging / "environment.json", environment)
        write_jsonl(staging / "events.jsonl", serialized_events)
        write_json(staging / "summary.json", summary)
        write_summary_csv(staging / "summary.csv", summary)

        if _path_exists(output_directory):
            raise FileExistsError(f"refusing to overwrite benchmark evidence: {output_directory}")
        staging.rename(output_directory)
        staging = None
        return CrossingBenchmarkResult(output_directory, summary)
    except BaseException:
        if runtime_open:
            with suppress(Exception):
                selected_runtime.close()
        _cleanup_staging(staging)
        raise
