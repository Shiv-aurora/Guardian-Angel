"""Evidence-only reporting for the frozen pedestrian-crossing benchmark.

This module deliberately does not inspect the host architecture or execute a model. Candidate
classification, selection, tables, and plots are derived only from supplied evidence files.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_SHA256_LENGTH = 64
_SOURCE_CATEGORIES = ("standard", "adverse_weather")
_OPTIMIZATION_CLASSES = frozenset({"generic", "arm_relevant"})
_PORTABILITY_CLASSES = frozenset({"portable", "apple_specific"})
_PORTABILITY_ORDER = {"portable": 0, "apple_specific": 1}


class CrossingReportError(ValueError):
    """Raised when report inputs are incomplete, inconsistent, or mixed."""


@dataclass(frozen=True, slots=True)
class GuardrailLimits:
    """Frozen maximum quality loss relative to the eager FP32 reference."""

    crossing_recall_absolute_drop: float = 0.01
    event_recall_absolute_drop: float = 0.0
    auprc_relative_drop: float = 0.01
    f1_absolute_drop: float = 0.01


_DEFAULT_GUARDRAILS = GuardrailLimits()


@dataclass(frozen=True, slots=True)
class CrossingReportResult:
    """Written report artifacts and their in-memory, machine-readable content."""

    report: dict[str, Any]
    json_path: Path
    markdown_path: Path
    plot_paths: tuple[Path, ...]


@dataclass(frozen=True, slots=True)
class _Evidence:
    directory: Path
    config: dict[str, Any]
    summary: dict[str, Any]
    config_sha256: str
    summary_sha256: str


def _canonical_sha256(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _frozen_test_receipt_identity(
    *, checkpoint_sha256: str, dataset_sha256: str, split_sha256: str
) -> str:
    return _canonical_sha256(
        {
            "schema": "deadlineai-frozen-test-evaluation-receipt-v1",
            "checkpoint_sha256": checkpoint_sha256,
            "dataset_fingerprint_sha256": dataset_sha256,
            "split_sha256": split_sha256,
        }
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _read_object(path: str | Path, description: str) -> tuple[Path, dict[str, Any]]:
    resolved = Path(path).expanduser().resolve()
    try:
        value = json.loads(resolved.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise CrossingReportError(f"{description} does not exist: {resolved}") from exc
    except json.JSONDecodeError as exc:
        raise CrossingReportError(f"{description} is not valid JSON: {resolved}: {exc}") from exc
    if not isinstance(value, dict):
        raise CrossingReportError(f"{description} must contain a JSON object: {resolved}")
    return resolved, value


def _mapping(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise CrossingReportError(f"{context} must be an object")
    return dict(value)


def _sequence(value: Any, context: str) -> list[Any]:
    if not isinstance(value, list):
        raise CrossingReportError(f"{context} must be an array")
    return value


def _string(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CrossingReportError(f"{context} must be a nonempty string")
    return value


def _number(value: Any, context: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise CrossingReportError(f"{context} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise CrossingReportError(f"{context} must be a finite number")
    if minimum is not None and result < minimum:
        raise CrossingReportError(f"{context} must be >= {minimum}")
    return result


def _integer(value: Any, context: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise CrossingReportError(f"{context} must be an integer >= {minimum}")
    return value


def _digest(value: Any, context: str) -> str:
    result = _string(value, context)
    if len(result) != _SHA256_LENGTH or any(
        character not in "0123456789abcdef" for character in result
    ):
        raise CrossingReportError(f"{context} must be a lowercase SHA-256 digest")
    return result


def _equal(actual: Any, expected: Any, context: str) -> None:
    if actual != expected:
        raise CrossingReportError(f"mixed evidence: {context} does not match")


def _close(actual: Any, expected: Any, context: str, *, tolerance: float = 1e-12) -> None:
    actual_number = _number(actual, context)
    expected_number = _number(expected, context)
    if not math.isclose(actual_number, expected_number, rel_tol=0.0, abs_tol=tolerance):
        raise CrossingReportError(f"mixed evidence: {context} does not match")


def _safe_rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _check_optional_rate(actual: Any, expected: float | None, context: str) -> None:
    if expected is None:
        if actual is not None:
            raise CrossingReportError(f"{context} must be null when its denominator is zero")
        return
    _close(actual, expected, context)


def _validate_frame_quality(frame: Mapping[str, Any], context: str) -> dict[str, Any]:
    value = dict(frame)
    confusion = _mapping(value.get("confusion_matrix"), f"{context}.confusion_matrix")
    tp = _integer(confusion.get("true_positive"), f"{context}.true_positive")
    fp = _integer(confusion.get("false_positive"), f"{context}.false_positive")
    tn = _integer(confusion.get("true_negative"), f"{context}.true_negative")
    fn = _integer(confusion.get("false_negative"), f"{context}.false_negative")
    evaluated = _integer(value.get("evaluated_frames"), f"{context}.evaluated_frames")
    if tp + fp + tn + fn != evaluated:
        raise CrossingReportError(f"{context} confusion counts do not total evaluated_frames")
    _equal(value.get("positive_labels"), tp + fn, f"{context}.positive_labels")
    _equal(value.get("negative_labels"), tn + fp, f"{context}.negative_labels")
    _equal(value.get("positive_predictions"), tp + fp, f"{context}.positive_predictions")
    _equal(value.get("negative_predictions"), tn + fn, f"{context}.negative_predictions")
    _check_optional_rate(
        value.get("crossing_recall"), _safe_rate(tp, tp + fn), f"{context}.crossing_recall"
    )
    _check_optional_rate(value.get("precision"), _safe_rate(tp, tp + fp), f"{context}.precision")
    _check_optional_rate(
        value.get("specificity"), _safe_rate(tn, tn + fp), f"{context}.specificity"
    )
    _check_optional_rate(value.get("f1"), _safe_rate(2 * tp, 2 * tp + fp + fn), f"{context}.f1")
    _check_optional_rate(
        value.get("accuracy"), _safe_rate(tp + tn, evaluated), f"{context}.accuracy"
    )
    for metric in ("auprc", "crossing_recall", "f1"):
        metric_value = value.get(metric)
        if metric_value is None:
            raise CrossingReportError(f"{context}.{metric} is required for optimization reporting")
        number = _number(metric_value, f"{context}.{metric}")
        if not 0.0 <= number <= 1.0:
            raise CrossingReportError(f"{context}.{metric} must be between 0 and 1")
    return value


def _validate_event_quality(events: Mapping[str, Any], context: str) -> dict[str, Any]:
    value = dict(events)
    distinct = _integer(value.get("distinct_events"), f"{context}.distinct_events")
    detected = _integer(value.get("detected_events"), f"{context}.detected_events")
    if detected > distinct:
        raise CrossingReportError(f"{context}.detected_events exceeds distinct_events")
    _check_optional_rate(
        value.get("event_recall"), _safe_rate(detected, distinct), f"{context}.event_recall"
    )
    if value.get("event_recall") is None:
        raise CrossingReportError(f"{context}.event_recall is required for optimization reporting")
    return value


def _validate_quality(quality: Mapping[str, Any], context: str) -> dict[str, Any]:
    value = dict(quality)
    frame = _validate_frame_quality(
        _mapping(value.get("frame"), f"{context}.frame"), f"{context}.frame"
    )
    events = _validate_event_quality(
        _mapping(value.get("events"), f"{context}.events"), f"{context}.events"
    )
    categories = _mapping(value.get("by_source_category"), f"{context}.by_source_category")
    category_frames: list[dict[str, Any]] = []
    category_events: list[dict[str, Any]] = []
    for category in _SOURCE_CATEGORIES:
        category_value = _mapping(categories.get(category), f"{context}.{category}")
        category_frames.append(
            _validate_frame_quality(
                _mapping(category_value.get("frame"), f"{context}.{category}.frame"),
                f"{context}.{category}.frame",
            )
        )
        category_events.append(
            _validate_event_quality(
                _mapping(category_value.get("events"), f"{context}.{category}.events"),
                f"{context}.{category}.events",
            )
        )
    for confusion_key in ("true_positive", "false_positive", "true_negative", "false_negative"):
        category_total = sum(
            category["confusion_matrix"][confusion_key] for category in category_frames
        )
        _equal(
            category_total,
            frame["confusion_matrix"][confusion_key],
            f"{context} category {confusion_key}",
        )
    _equal(
        sum(category["distinct_events"] for category in category_events),
        events["distinct_events"],
        f"{context} category distinct_events",
    )
    _equal(
        sum(category["detected_events"] for category in category_events),
        events["detected_events"],
        f"{context} category detected_events",
    )
    return value


def _load_frozen_evaluation(path: str | Path) -> tuple[Path, dict[str, Any], Path, dict[str, Any]]:
    supplied = Path(path).expanduser().resolve()
    if supplied.is_dir():
        identity_path = supplied / "identity.json"
        quality_path = supplied / "quality.json"
    elif supplied.name == "quality.json":
        quality_path = supplied
        identity_path = supplied.with_name("identity.json")
    else:
        raise CrossingReportError(
            "frozen_evaluation must be its evidence directory or quality.json"
        )
    identity_path, identity = _read_object(identity_path, "frozen TEST identity")
    quality_path, quality = _read_object(quality_path, "frozen TEST quality")
    return identity_path, identity, quality_path, _validate_quality(quality, "frozen TEST quality")


def _load_candidate_metadata(
    path: str | Path,
) -> tuple[Path, dict[str, Any], dict[str, dict[str, Any]]]:
    metadata_path, metadata = _read_object(path, "candidate metadata")
    if metadata.get("schema_version") != 1:
        raise CrossingReportError("candidate metadata schema_version must be 1")
    reference_key = _string(metadata.get("reference_key"), "candidate metadata.reference_key")
    raw_candidates = _sequence(metadata.get("candidates"), "candidate metadata.candidates")
    candidates: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(raw_candidates):
        candidate = _mapping(item, f"candidate metadata.candidates[{index}]")
        key = _string(candidate.get("key"), f"candidate metadata.candidates[{index}].key")
        if key in candidates:
            raise CrossingReportError(f"duplicate candidate metadata key: {key}")
        label = _string(candidate.get("label"), f"candidate metadata candidate {key}.label")
        optimization_class = _string(
            candidate.get("optimization_class"),
            f"candidate metadata candidate {key}.optimization_class",
        )
        portability = _string(
            candidate.get("portability"), f"candidate metadata candidate {key}.portability"
        )
        if optimization_class not in _OPTIMIZATION_CLASSES:
            raise CrossingReportError(
                f"candidate {key} optimization_class must be generic or arm_relevant"
            )
        if portability not in _PORTABILITY_CLASSES:
            raise CrossingReportError(
                f"candidate {key} portability must be portable or apple_specific"
            )
        normalized = dict(candidate)
        normalized.update(
            {
                "key": key,
                "label": label,
                "optimization_class": optimization_class,
                "portability": portability,
            }
        )
        candidates[key] = normalized
    if reference_key not in candidates:
        raise CrossingReportError("candidate metadata reference_key has no candidate entry")
    frozen_candidate_key = _string(
        metadata.get("frozen_candidate_key"), "candidate metadata.frozen_candidate_key"
    )
    if frozen_candidate_key not in candidates:
        raise CrossingReportError("candidate metadata frozen_candidate_key has no candidate entry")
    raw_test_keys = metadata.get("test_candidate_keys")
    if raw_test_keys is None:
        test_candidate_keys = list(dict.fromkeys((reference_key, frozen_candidate_key)))
    else:
        test_candidate_keys = [
            _string(value, f"candidate metadata.test_candidate_keys[{index}]")
            for index, value in enumerate(
                _sequence(raw_test_keys, "candidate metadata.test_candidate_keys")
            )
        ]
        if len(set(test_candidate_keys)) != len(test_candidate_keys):
            raise CrossingReportError("candidate metadata.test_candidate_keys contains duplicates")
    if reference_key not in test_candidate_keys or frozen_candidate_key not in test_candidate_keys:
        raise CrossingReportError(
            "test_candidate_keys must predeclare both reference_key and frozen_candidate_key"
        )
    unknown_test_keys = sorted(set(test_candidate_keys) - set(candidates))
    if unknown_test_keys:
        raise CrossingReportError(
            "test_candidate_keys has no candidate metadata: " + ", ".join(unknown_test_keys)
        )
    attempts = metadata.get("attempts", [])
    _sequence(attempts, "candidate metadata.attempts")
    return (
        metadata_path,
        {
            **metadata,
            "reference_key": reference_key,
            "frozen_candidate_key": frozen_candidate_key,
            "test_candidate_keys": test_candidate_keys,
        },
        candidates,
    )


def discover_evidence_directories(root: str | Path) -> tuple[Path, ...]:
    """Find complete crossing benchmark evidence directories below ``root``."""
    resolved = Path(root).expanduser().resolve()
    if not resolved.is_dir():
        raise CrossingReportError(f"benchmark evidence root does not exist: {resolved}")
    directories = {
        summary.parent
        for summary in resolved.rglob("summary.json")
        if (summary.parent / "config.json").is_file()
    }
    return tuple(sorted(directories, key=lambda item: item.as_posix()))


def _load_evidence(directories: Sequence[str | Path]) -> tuple[_Evidence, ...]:
    loaded: list[_Evidence] = []
    seen_paths: set[Path] = set()
    for supplied in directories:
        directory = Path(supplied).expanduser().resolve()
        if directory in seen_paths:
            raise CrossingReportError(f"duplicate benchmark evidence directory: {directory}")
        seen_paths.add(directory)
        config_path, config = _read_object(directory / "config.json", "benchmark config")
        summary_path, summary = _read_object(directory / "summary.json", "benchmark summary")
        loaded.append(
            _Evidence(
                directory=directory,
                config=config,
                summary=summary,
                config_sha256=_sha256_file(config_path),
                summary_sha256=_sha256_file(summary_path),
            )
        )
    if not loaded:
        raise CrossingReportError("no complete benchmark evidence directories were supplied")
    return tuple(loaded)


def _validate_dataset_evidence(
    audit: Mapping[str, Any], fingerprint: Mapping[str, Any]
) -> dict[str, Any]:
    if audit.get("schema_version") != 1 or fingerprint.get("algorithm") != "sha256":
        raise CrossingReportError("dataset audit/fingerprint schema is not crossing-v1 SHA-256")
    dataset_identifier = _string(
        fingerprint.get("dataset_identifier"), "fingerprint.dataset_identifier"
    )
    digest = _digest(fingerprint.get("digest"), "fingerprint.digest")
    manifest_sha = _digest(fingerprint.get("manifest_sha256"), "fingerprint.manifest_sha256")
    split_sha = _digest(fingerprint.get("split_sha256"), "fingerprint.split_sha256")
    frames_sha = _digest(fingerprint.get("frames_sha256"), "fingerprint.frames_sha256")
    frame_count = _integer(fingerprint.get("frame_count"), "fingerprint.frame_count", minimum=1)
    sequence_count = _integer(
        fingerprint.get("sequence_count"), "fingerprint.sequence_count", minimum=1
    )
    _equal(audit.get("dataset_identifier"), dataset_identifier, "audit dataset identifier")
    _equal(audit.get("frames"), frame_count, "audit frame count")
    _equal(audit.get("sequences"), sequence_count, "audit sequence count")
    by_split = _mapping(audit.get("by_split"), "audit.by_split")
    test_audit = _mapping(by_split.get("test"), "audit.by_split.test")
    validation_audit = _mapping(by_split.get("validation"), "audit.by_split.validation")
    return {
        "dataset_identifier": dataset_identifier,
        "dataset_fingerprint_sha256": digest,
        "manifest_sha256": manifest_sha,
        "split_sha256": split_sha,
        "frames_sha256": frames_sha,
        "dataset_frame_count": frame_count,
        "dataset_sequence_count": sequence_count,
        "test_frame_count": _integer(
            test_audit.get("frames"), "audit.by_split.test.frames", minimum=1
        ),
        "test_sequence_count": _integer(
            test_audit.get("sequences"), "audit.by_split.test.sequences", minimum=1
        ),
        "validation_frame_count": _integer(
            validation_audit.get("frames"), "audit.by_split.validation.frames", minimum=1
        ),
        "validation_sequence_count": _integer(
            validation_audit.get("sequences"),
            "audit.by_split.validation.sequences",
            minimum=1,
        ),
    }


def _validate_training_and_evaluation(
    *,
    identity: dict[str, Any],
    quality: dict[str, Any],
    training_config: dict[str, Any],
    training_summary: dict[str, Any],
    dataset_identity: dict[str, Any],
) -> dict[str, Any]:
    if training_config.get("schema_version") != 1 or training_summary.get("schema_version") != 1:
        raise CrossingReportError("training config/summary schema_version must be 1")
    if identity.get("schema_version") != 1:
        raise CrossingReportError("frozen evaluation identity schema_version must be 1")
    if training_config.get("test_data_used_for_selection") is not False:
        raise CrossingReportError("training config must prove TEST data was not used for selection")
    if training_summary.get("selection_source") != "validation_only":
        raise CrossingReportError("training summary selection_source must be validation_only")
    _equal(
        training_config.get("dataset_fingerprint_sha256"),
        dataset_identity["dataset_fingerprint_sha256"],
        "training dataset fingerprint",
    )
    _equal(
        training_config.get("split_fingerprint_sha256"),
        dataset_identity["split_sha256"],
        "training split fingerprint",
    )
    if identity.get("evaluation_kind") != "frozen_held_out_test":
        raise CrossingReportError("evaluation_kind must be frozen_held_out_test")
    if identity.get("evaluation_split") != "test":
        raise CrossingReportError("frozen evaluation must use the test split")
    _equal(
        identity.get("dataset_identifier"),
        dataset_identity["dataset_identifier"],
        "evaluation dataset",
    )
    evaluation_fingerprint = _mapping(
        identity.get("dataset_fingerprint"), "evaluation.dataset_fingerprint"
    )
    for field, expected in (
        ("digest", dataset_identity["dataset_fingerprint_sha256"]),
        ("manifest_sha256", dataset_identity["manifest_sha256"]),
        ("split_sha256", dataset_identity["split_sha256"]),
        ("frames_sha256", dataset_identity["frames_sha256"]),
        ("frame_count", dataset_identity["dataset_frame_count"]),
        ("sequence_count", dataset_identity["dataset_sequence_count"]),
    ):
        _equal(evaluation_fingerprint.get(field), expected, f"evaluation fingerprint {field}")
    _equal(
        identity.get("evaluated_frames"),
        dataset_identity["test_frame_count"],
        "evaluation TEST frame count",
    )
    _equal(
        len(_sequence(identity.get("evaluated_sequences"), "evaluation.evaluated_sequences")),
        dataset_identity["test_sequence_count"],
        "evaluation TEST sequence count",
    )
    _equal(
        quality["frame"]["evaluated_frames"],
        identity.get("evaluated_frames"),
        "evaluation quality frame count",
    )
    if identity.get("device") != "cpu" or identity.get("precision") != "fp32":
        raise CrossingReportError("frozen held-out reference must be CPU FP32")
    model = _mapping(training_config.get("model"), "training.model")
    preprocessing = _mapping(training_config.get("preprocessing"), "training.preprocessing")
    _equal(identity.get("model"), model, "evaluation model configuration")
    _equal(identity.get("preprocessing"), preprocessing, "evaluation preprocessing")
    threshold = _number(training_summary.get("best_alert_threshold"), "training best threshold")
    if not 0.0 <= threshold <= 1.0:
        raise CrossingReportError("training best threshold must be between 0 and 1")
    _close(identity.get("alert_threshold"), threshold, "evaluation alert threshold")
    _close(quality["frame"].get("threshold"), threshold, "evaluation quality threshold")
    checkpoint_sha = _digest(
        training_summary.get("checkpoint_sha256"), "training checkpoint SHA-256"
    )
    _equal(identity.get("checkpoint_sha256"), checkpoint_sha, "evaluation checkpoint")
    receipt_identity = _frozen_test_receipt_identity(
        checkpoint_sha256=checkpoint_sha,
        dataset_sha256=dataset_identity["dataset_fingerprint_sha256"],
        split_sha256=dataset_identity["split_sha256"],
    )
    _equal(
        identity.get("receipt_identity_sha256"),
        receipt_identity,
        "frozen TEST evaluation receipt identity",
    )
    gate = _mapping(quality.get("quality_gate"), "frozen TEST quality.quality_gate")
    if gate.get("passed") is not True:
        raise CrossingReportError("frozen TEST quality gate did not pass")
    return {
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_metadata_sha256": _digest(
            identity.get("checkpoint_metadata_sha256"), "evaluation checkpoint metadata SHA-256"
        ),
        "model": model,
        "model_config_sha256": _canonical_sha256(model),
        "preprocessing": preprocessing,
        "preprocessing_config_sha256": _canonical_sha256(preprocessing),
        "alert_threshold": threshold,
        "quality_gate_passed": True,
        "frozen_test_evaluation_receipt_identity_sha256": receipt_identity,
    }


def _effective_config(config: Mapping[str, Any]) -> dict[str, Any]:
    runtime = _mapping(config.get("runtime"), "benchmark config.runtime")
    return {
        "schema_version": config.get("schema_version"),
        "experiment": config.get("experiment"),
        "optimization_stage": config.get("optimization_stage"),
        "evaluation_split": config.get("evaluation_split"),
        "deadline_ms": config.get("deadline_ms"),
        "report_deadlines_ms": config.get("report_deadlines_ms"),
        "warmup": config.get("warmup"),
        "runs": config.get("runs"),
        "seed": config.get("seed"),
        "opencv_threads": config.get("opencv_threads"),
        "alert_threshold": config.get("alert_threshold"),
        "model": config.get("model"),
        "preprocessing": config.get("preprocessing"),
        "runtime": {
            key: value
            for key, value in runtime.items()
            if key not in {"startup_ns", "conversion_ns", "artifact_path"}
        },
        "identities": config.get("identities"),
    }


def _validate_benchmark_evidence(
    evidence: _Evidence,
    *,
    dataset_identity: Mapping[str, Any],
    model_identity: Mapping[str, Any],
    expected_split: str,
) -> dict[str, Any]:
    config = evidence.config
    summary = evidence.summary
    if config.get("schema_version") != 1 or summary.get("schema_version") != 1:
        raise CrossingReportError(f"benchmark schema_version must be 1: {evidence.directory}")
    run = _mapping(summary.get("run"), "benchmark summary.run")
    experiment = _string(run.get("experiment"), "benchmark run.experiment")
    _equal(config.get("experiment"), experiment, f"{experiment} experiment")
    _equal(config.get("optimization_stage"), run.get("optimization_stage"), f"{experiment} stage")
    if expected_split not in {"validation", "test"}:
        raise CrossingReportError("report expected_split must be validation or test")
    if (
        run.get("evaluation_split") != expected_split
        or config.get("evaluation_split") != expected_split
    ):
        raise CrossingReportError(f"benchmark {experiment} must use the {expected_split} split")
    expected_frame_count = dataset_identity[f"{expected_split}_frame_count"]
    _equal(
        run.get("dataset_identifier"),
        dataset_identity["dataset_identifier"],
        f"{experiment} dataset",
    )
    _equal(
        config.get("dataset_identifier"),
        dataset_identity["dataset_identifier"],
        f"{experiment} config dataset",
    )
    config_fingerprint = _mapping(
        config.get("dataset_fingerprint"), f"{experiment} dataset fingerprint"
    )
    for field, expected in (
        ("digest", dataset_identity["dataset_fingerprint_sha256"]),
        ("manifest_sha256", dataset_identity["manifest_sha256"]),
        ("split_sha256", dataset_identity["split_sha256"]),
        ("frames_sha256", dataset_identity["frames_sha256"]),
        ("frame_count", dataset_identity["dataset_frame_count"]),
        ("sequence_count", dataset_identity["dataset_sequence_count"]),
    ):
        _equal(config_fingerprint.get(field), expected, f"{experiment} fingerprint {field}")
    identities = _mapping(config.get("identities"), f"{experiment} identities")
    for field, expected in (
        ("dataset_fingerprint_sha256", dataset_identity["dataset_fingerprint_sha256"]),
        ("manifest_sha256", dataset_identity["manifest_sha256"]),
        ("split_sha256", dataset_identity["split_sha256"]),
        ("frames_sha256", dataset_identity["frames_sha256"]),
        ("checkpoint_sha256", model_identity["checkpoint_sha256"]),
        ("checkpoint_metadata_sha256", model_identity["checkpoint_metadata_sha256"]),
        ("model_config_sha256", model_identity["model_config_sha256"]),
        ("preprocessing_config_sha256", model_identity["preprocessing_config_sha256"]),
    ):
        _equal(identities.get(field), expected, f"{experiment} identity {field}")
        _equal(run.get(field), expected, f"{experiment} summary identity {field}")
    receipt_evidence = config.get("frozen_test_evaluation_receipt")
    receipt_identity_field = "frozen_test_evaluation_receipt_identity_sha256"
    if expected_split == "test":
        receipt = _mapping(receipt_evidence, f"{experiment} frozen TEST receipt")
        expected_receipt_identity = model_identity[receipt_identity_field]
        _equal(
            receipt.get("receipt_identity_sha256"),
            expected_receipt_identity,
            f"{experiment} frozen TEST receipt identity",
        )
        _equal(receipt.get("status"), "complete", f"{experiment} frozen TEST receipt status")
        _equal(
            receipt.get("quality_gate_passed"),
            True,
            f"{experiment} frozen TEST receipt quality gate",
        )
        if not isinstance(receipt.get("bug_recheck"), bool):
            raise CrossingReportError(
                f"{experiment} frozen TEST receipt bug_recheck must be a boolean"
            )
        _equal(
            identities.get(receipt_identity_field),
            expected_receipt_identity,
            f"{experiment} frozen TEST receipt identity metadata",
        )
        _equal(
            run.get(receipt_identity_field),
            expected_receipt_identity,
            f"{experiment} frozen TEST receipt summary identity",
        )
    elif (
        receipt_evidence is not None
        or receipt_identity_field in identities
        or receipt_identity_field in run
    ):
        raise CrossingReportError(
            f"{experiment} VALIDATION evidence must not carry a frozen TEST receipt"
        )
    model_state_sha = _digest(
        identities.get("model_state_sha256"), f"{experiment} model state SHA-256"
    )
    _equal(run.get("model_state_sha256"), model_state_sha, f"{experiment} model state")
    _equal(config.get("model"), model_identity["model"], f"{experiment} model configuration")
    _equal(
        config.get("preprocessing"), model_identity["preprocessing"], f"{experiment} preprocessing"
    )
    _close(
        config.get("alert_threshold"), model_identity["alert_threshold"], f"{experiment} threshold"
    )
    _close(
        run.get("alert_threshold"),
        model_identity["alert_threshold"],
        f"{experiment} summary threshold",
    )
    _equal(
        run.get("evaluated_frames_per_run"),
        expected_frame_count,
        f"{experiment} {expected_split} frame count",
    )
    _equal(run.get("quality_scored_run_index"), 0, f"{experiment} quality run index")
    runtime = _mapping(summary.get("runtime"), f"{experiment} runtime")
    _equal(config.get("runtime"), runtime, f"{experiment} runtime metadata")
    if runtime.get("device") != "cpu":
        raise CrossingReportError(f"benchmark {experiment} is not an explicit CPU runtime")
    _equal(
        identities.get("runtime_artifact_sha256"),
        runtime.get("artifact_sha256"),
        f"{experiment} runtime artifact",
    )
    _equal(
        run.get("runtime_artifact_sha256"),
        runtime.get("artifact_sha256"),
        f"{experiment} runtime artifact summary",
    )
    effective_sha = _digest(
        config.get("effective_config_sha256"), f"{experiment} effective config SHA-256"
    )
    _equal(
        _canonical_sha256(_effective_config(config)),
        effective_sha,
        f"{experiment} effective config SHA-256",
    )
    _equal(
        run.get("effective_config_sha256"), effective_sha, f"{experiment} effective config summary"
    )
    timing = _mapping(config.get("timing"), f"{experiment} timing")
    if timing.get("jpeg_decode_in_decoded_rgb_to_decision_timing") is not False:
        raise CrossingReportError(
            f"{experiment} must exclude JPEG decode from decoded-RGB-to-decision timing"
        )
    _string(
        timing.get("decoded_rgb_to_decision_scope"),
        f"{experiment} decoded-RGB-to-decision timing scope",
    )
    measurement_notes = _mapping(
        summary.get("measurement_notes"), f"{experiment} measurement notes"
    )
    _string(
        measurement_notes.get("decoded_rgb_to_decision_scope"),
        f"{experiment} decoded-RGB-to-decision measurement scope",
    )
    quality = _validate_quality(
        _mapping(summary.get("quality"), f"{experiment} quality"), f"benchmark {experiment} quality"
    )
    _equal(
        quality["frame"]["evaluated_frames"],
        expected_frame_count,
        f"{experiment} quality frame count",
    )
    _close(
        quality["frame"].get("threshold"),
        model_identity["alert_threshold"],
        f"{experiment} quality threshold",
    )
    performance = _mapping(summary.get("performance"), f"{experiment} performance")
    latency = _mapping(
        performance.get("decoded_rgb_to_decision_latency"),
        f"{experiment} decoded-RGB-to-decision latency",
    )
    p95_ms = _number(latency.get("p95_ms"), f"{experiment} p95", minimum=0.0)
    p99_ms = _number(latency.get("p99_ms"), f"{experiment} p99", minimum=0.0)
    if p99_ms < p95_ms:
        raise CrossingReportError(f"benchmark {experiment} p99 is below p95")
    throughput = _number(performance.get("throughput_fps"), f"{experiment} throughput", minimum=0.0)
    if throughput <= 0.0:
        raise CrossingReportError(f"benchmark {experiment} throughput must be positive")
    artifact_size = runtime.get("artifact_size_bytes")
    if artifact_size is None:
        artifact_size = config.get("checkpoint_size_bytes")
    model_size_bytes = _integer(artifact_size, f"{experiment} model size", minimum=1)
    deadline = _mapping(summary.get("deadline"), f"{experiment} deadline")
    _equal(
        deadline.get("timing_scope"),
        "decoded_rgb_to_decision",
        f"{experiment} deadline timing scope",
    )
    thresholds = _sequence(deadline.get("thresholds"), f"{experiment} deadline.thresholds")
    deadline_rows: list[dict[str, Any]] = []
    expected_total = _integer(
        run.get("evaluated_frames_total"), f"{experiment} evaluated total", minimum=1
    )
    _equal(
        expected_total,
        _integer(run.get("runs"), f"{experiment} runs", minimum=1) * expected_frame_count,
        f"{experiment} repeated frame count",
    )
    for index, item in enumerate(thresholds):
        row = _mapping(item, f"{experiment} deadline threshold {index}")
        violations = _integer(row.get("violations"), f"{experiment} deadline violations")
        rate = _number(row.get("violation_rate"), f"{experiment} deadline violation rate")
        if violations > expected_total:
            raise CrossingReportError(f"{experiment} deadline violations exceed evaluated frames")
        _close(rate, violations / expected_total, f"{experiment} deadline violation rate")
        _close(row.get("violation_percentage"), rate * 100.0, f"{experiment} deadline percentage")
        deadline_rows.append(
            {
                "deadline_ms": _number(row.get("deadline_ms"), f"{experiment} deadline threshold"),
                "violations": violations,
                "evaluated_frames": expected_total,
                "violation_rate": rate,
                "violation_percentage": rate * 100.0,
            }
        )
    configured_deadlines = [
        _number(value, f"{experiment} configured deadline")
        for value in _sequence(config.get("report_deadlines_ms"), f"{experiment} report deadlines")
    ]
    _equal(
        [row["deadline_ms"] for row in deadline_rows],
        configured_deadlines,
        f"{experiment} deadline thresholds",
    )
    _close(deadline.get("deadline_ms"), config.get("deadline_ms"), f"{experiment} primary deadline")
    return {
        "key": experiment,
        "optimization_stage": _integer(run.get("optimization_stage"), f"{experiment} stage"),
        "runtime": runtime,
        "quality": quality,
        "p95_ms": p95_ms,
        "p99_ms": p99_ms,
        "throughput_fps": throughput,
        "model_size_bytes": model_size_bytes,
        "deadlines": deadline_rows,
        "controls": {
            "runs": _integer(run.get("runs"), f"{experiment} runs", minimum=1),
            "warmup": _integer(run.get("warmup"), f"{experiment} warmup"),
            "seed": _integer(config.get("seed"), f"{experiment} seed"),
            "opencv_threads": _integer(
                config.get("opencv_threads"), f"{experiment} OpenCV threads", minimum=1
            ),
            "deadline_ms": _number(config.get("deadline_ms"), f"{experiment} deadline"),
            "report_deadlines_ms": configured_deadlines,
            "evaluated_frames_per_run": expected_frame_count,
            "model_state_sha256": model_state_sha,
        },
        "evaluation_split": expected_split,
        "evidence": {
            "directory_name": evidence.directory.name,
            "config_sha256": evidence.config_sha256,
            "summary_sha256": evidence.summary_sha256,
        },
    }


def _raw_counts(quality: Mapping[str, Any], metric: str) -> dict[str, Any]:
    frame = _mapping(quality.get("frame"), "quality.frame")
    events = _mapping(quality.get("events"), "quality.events")
    confusion = _mapping(frame.get("confusion_matrix"), "quality confusion")
    if metric == "event_recall":
        return {
            "distinct_events": events["distinct_events"],
            "detected_events": events["detected_events"],
        }
    if metric == "crossing_recall":
        return {
            "true_positive": confusion["true_positive"],
            "false_negative": confusion["false_negative"],
        }
    if metric == "f1":
        return {
            "true_positive": confusion["true_positive"],
            "false_positive": confusion["false_positive"],
            "false_negative": confusion["false_negative"],
        }
    return {
        "evaluated_frames": frame["evaluated_frames"],
        "positive_labels": frame["positive_labels"],
        "negative_labels": frame["negative_labels"],
    }


def apply_quality_guardrails(
    reference_quality: Mapping[str, Any],
    candidate_quality: Mapping[str, Any],
    *,
    limits: GuardrailLimits = _DEFAULT_GUARDRAILS,
) -> dict[str, Any]:
    """Apply frozen quality-loss limits and retain supporting raw counts."""
    reference_frame = _mapping(reference_quality.get("frame"), "reference quality.frame")
    candidate_frame = _mapping(candidate_quality.get("frame"), "candidate quality.frame")
    reference_events = _mapping(reference_quality.get("events"), "reference quality.events")
    candidate_events = _mapping(candidate_quality.get("events"), "candidate quality.events")
    definitions = (
        (
            "crossing_recall",
            _number(reference_frame.get("crossing_recall"), "reference crossing recall"),
            _number(candidate_frame.get("crossing_recall"), "candidate crossing recall"),
            "absolute_drop",
            limits.crossing_recall_absolute_drop,
        ),
        (
            "event_recall",
            _number(reference_events.get("event_recall"), "reference event recall"),
            _number(candidate_events.get("event_recall"), "candidate event recall"),
            "absolute_drop",
            limits.event_recall_absolute_drop,
        ),
        (
            "auprc",
            _number(reference_frame.get("auprc"), "reference AUPRC"),
            _number(candidate_frame.get("auprc"), "candidate AUPRC"),
            "relative_drop",
            limits.auprc_relative_drop,
        ),
        (
            "f1",
            _number(reference_frame.get("f1"), "reference F1"),
            _number(candidate_frame.get("f1"), "candidate F1"),
            "absolute_drop",
            limits.f1_absolute_drop,
        ),
    )
    checks: list[dict[str, Any]] = []
    for metric, reference, candidate, comparison, maximum_drop in definitions:
        absolute_drop = max(0.0, reference - candidate)
        if comparison == "relative_drop":
            observed_drop = absolute_drop / reference if reference > 0.0 else 0.0
        else:
            observed_drop = absolute_drop
        passed = observed_drop <= maximum_drop + 1e-12
        checks.append(
            {
                "metric": metric,
                "comparison": comparison,
                "reference": reference,
                "candidate": candidate,
                "observed_drop": observed_drop,
                "maximum_allowed_drop": maximum_drop,
                "passed": passed,
                "reference_raw_counts": _raw_counts(reference_quality, metric),
                "candidate_raw_counts": _raw_counts(candidate_quality, metric),
            }
        )
    return {"passed": all(check["passed"] for check in checks), "checks": checks}


def _quality_snapshot(quality: Mapping[str, Any]) -> dict[str, Any]:
    frame = _mapping(quality.get("frame"), "quality.frame")
    events = _mapping(quality.get("events"), "quality.events")
    categories = _mapping(quality.get("by_source_category"), "quality.by_source_category")
    return {
        "evaluated_frames": frame["evaluated_frames"],
        "confusion_matrix": dict(frame["confusion_matrix"]),
        "positive_labels": frame["positive_labels"],
        "negative_labels": frame["negative_labels"],
        "crossing_recall": frame["crossing_recall"],
        "precision": frame["precision"],
        "f1": frame["f1"],
        "auprc": frame["auprc"],
        "distinct_events": events["distinct_events"],
        "detected_events": events["detected_events"],
        "event_recall": events["event_recall"],
        "weather_recall": {
            category: categories[category]["frame"]["crossing_recall"]
            for category in _SOURCE_CATEGORIES
        },
    }


def build_plot_data(
    candidates: Sequence[Mapping[str, Any]],
    winner_key: str,
    test_candidates: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build plot payloads with VALIDATION selection and TEST confirmation kept separate."""
    ordered = [dict(candidate) for candidate in candidates]
    heldout = [dict(candidate) for candidate in test_candidates]
    validation_winner = next(
        (candidate for candidate in ordered if candidate["key"] == winner_key), None
    )
    test_winner = next((candidate for candidate in heldout if candidate["key"] == winner_key), None)
    if validation_winner is None or test_winner is None:
        raise CrossingReportError("frozen validation winner is absent from plot evidence")
    return {
        "selection_split": "validation",
        "confirmation_split": "test",
        "latency": [
            {
                "key": candidate["key"],
                "label": candidate["label"],
                "p95_ms": candidate["performance"]["p95_ms"],
                "p99_ms": candidate["performance"]["p99_ms"],
                "valid": candidate["valid"],
            }
            for candidate in ordered
        ],
        "throughput": [
            {
                "key": candidate["key"],
                "label": candidate["label"],
                "throughput_fps": candidate["performance"]["throughput_fps"],
                "valid": candidate["valid"],
            }
            for candidate in ordered
        ],
        "model_size": [
            {
                "key": candidate["key"],
                "label": candidate["label"],
                "model_size_bytes": candidate["performance"]["model_size_bytes"],
                "valid": candidate["valid"],
            }
            for candidate in ordered
        ],
        "quality_latency": [
            {
                "key": candidate["key"],
                "label": candidate["label"],
                "p95_ms": candidate["performance"]["p95_ms"],
                "auprc": candidate["quality"]["auprc"],
                "crossing_recall": candidate["quality"]["crossing_recall"],
                "valid": candidate["valid"],
            }
            for candidate in ordered
        ],
        "weather_recall": [
            {
                "key": candidate["key"],
                "label": candidate["label"],
                "source_category": category,
                "crossing_recall": candidate["quality"]["weather_recall"][category],
                "valid": candidate["valid"],
            }
            for candidate in ordered
            for category in _SOURCE_CATEGORIES
        ],
        "deadlines": [
            {
                "key": candidate["key"],
                "label": candidate["label"],
                **deadline,
                "valid": candidate["valid"],
            }
            for candidate in ordered
            for deadline in candidate["deadlines"]
        ],
        "heldout_test": [
            {
                "key": candidate["key"],
                "label": candidate["label"],
                "p95_ms": candidate["performance"]["p95_ms"],
                "p99_ms": candidate["performance"]["p99_ms"],
                "throughput_fps": candidate["performance"]["throughput_fps"],
                "model_size_bytes": candidate["performance"]["model_size_bytes"],
                "crossing_recall": candidate["quality"]["crossing_recall"],
                "event_recall": candidate["quality"]["event_recall"],
                "auprc": candidate["quality"]["auprc"],
                "f1": candidate["quality"]["f1"],
                "confirmation_passed": candidate["valid"],
            }
            for candidate in heldout
        ],
        "final_confusion_matrix": {
            "source_candidate": winner_key,
            "source_split": "test",
            "labels": ["CLEAR", "CROSSING_ALERT"],
            "matrix": [
                [
                    test_winner["quality"]["confusion_matrix"]["true_negative"],
                    test_winner["quality"]["confusion_matrix"]["false_positive"],
                ],
                [
                    test_winner["quality"]["confusion_matrix"]["false_negative"],
                    test_winner["quality"]["confusion_matrix"]["true_positive"],
                ],
            ],
            "raw_counts": dict(test_winner["quality"]["confusion_matrix"]),
        },
    }


def _load_pyplot():
    try:
        matplotlib = importlib.import_module("matplotlib")
        matplotlib.use("Agg", force=True)
        return importlib.import_module("matplotlib.pyplot")
    except (ImportError, ModuleNotFoundError) as exc:
        raise CrossingReportError(
            "SVG plot generation requires the optional matplotlib package; install matplotlib "
            "or call generate_crossing_report(..., render_plots=False)"
        ) from exc


def _save_figure(figure: Any, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, format="svg", metadata={"Date": None})


def render_report_plots(
    plot_data: Mapping[str, Any], output_directory: str | Path
) -> tuple[Path, ...]:
    """Render deterministic SVG figures from precomputed evidence-only plot data."""
    plt = _load_pyplot()
    output = Path(output_directory).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    with plt.rc_context(
        {
            "svg.hashsalt": "deadlineai-crossing-report-v1",
            "font.family": "DejaVu Sans",
            "figure.figsize": (8.0, 4.8),
            "axes.grid": True,
            "grid.alpha": 0.22,
        }
    ):
        latency = list(plot_data["latency"])
        labels = [row["label"] for row in latency]
        positions = list(range(len(labels)))
        figure, axis = plt.subplots()
        axis.bar(
            [position - 0.19 for position in positions],
            [row["p95_ms"] for row in latency],
            0.38,
            label="p95",
        )
        axis.bar(
            [position + 0.19 for position in positions],
            [row["p99_ms"] for row in latency],
            0.38,
            label="p99",
        )
        axis.set(
            title="VALIDATION decoded RGB to decision latency",
            ylabel="Milliseconds",
            xticks=positions,
            xticklabels=labels,
        )
        axis.tick_params(axis="x", rotation=20)
        axis.legend()
        path = output / "validation_latency_p95_p99.svg"
        _save_figure(figure, path)
        plt.close(figure)
        paths.append(path)

        heldout = list(plot_data["heldout_test"])
        labels = [row["label"] for row in heldout]
        positions = list(range(len(labels)))
        figure, axis = plt.subplots()
        axis.bar(
            [position - 0.19 for position in positions],
            [row["p95_ms"] for row in heldout],
            0.38,
            label="p95",
        )
        axis.bar(
            [position + 0.19 for position in positions],
            [row["p99_ms"] for row in heldout],
            0.38,
            label="p99",
        )
        axis.set(
            title="Predeclared held-out TEST decoded RGB to decision latency",
            ylabel="Milliseconds",
            xticks=positions,
            xticklabels=labels,
        )
        axis.tick_params(axis="x", rotation=20)
        axis.legend()
        path = output / "heldout_test_latency_p95_p99.svg"
        _save_figure(figure, path)
        plt.close(figure)
        paths.append(path)

        for key, filename, title, ylabel, scale in (
            (
                "throughput",
                "validation_throughput.svg",
                "VALIDATION measured throughput",
                "Frames per second",
                1.0,
            ),
            (
                "model_size",
                "validation_model_size.svg",
                "Runtime artifact size",
                "MiB",
                1024.0 * 1024.0,
            ),
        ):
            rows = list(plot_data[key])
            figure, axis = plt.subplots()
            value_key = "throughput_fps" if key == "throughput" else "model_size_bytes"
            axis.bar(range(len(rows)), [row[value_key] / scale for row in rows])
            axis.set(
                title=title,
                ylabel=ylabel,
                xticks=list(range(len(rows))),
                xticklabels=[row["label"] for row in rows],
            )
            axis.tick_params(axis="x", rotation=20)
            path = output / filename
            _save_figure(figure, path)
            plt.close(figure)
            paths.append(path)

        rows = list(plot_data["quality_latency"])
        figure, axis = plt.subplots()
        for row in rows:
            marker = "o" if row["valid"] else "x"
            axis.scatter(row["p95_ms"], row["auprc"], marker=marker, s=60)
            axis.annotate(
                row["label"],
                (row["p95_ms"], row["auprc"]),
                xytext=(4, 4),
                textcoords="offset points",
            )
        axis.set(
            title="VALIDATION quality-latency trade-off",
            xlabel="decoded RGB to decision p95 (ms)",
            ylabel="AUPRC",
        )
        path = output / "validation_quality_latency.svg"
        _save_figure(figure, path)
        plt.close(figure)
        paths.append(path)

        rows = list(plot_data["weather_recall"])
        candidate_labels = list(dict.fromkeys(row["label"] for row in rows))
        figure, axis = plt.subplots()
        width = 0.38
        for category_index, category in enumerate(_SOURCE_CATEGORIES):
            selected = [row for row in rows if row["source_category"] == category]
            axis.bar(
                [index + (category_index - 0.5) * width for index in range(len(selected))],
                [row["crossing_recall"] for row in selected],
                width,
                label=category,
            )
        axis.set(
            title="VALIDATION crossing recall by source category",
            ylabel="Recall",
            ylim=(0.0, 1.0),
            xticks=list(range(len(candidate_labels))),
            xticklabels=candidate_labels,
        )
        axis.tick_params(axis="x", rotation=20)
        axis.legend()
        path = output / "validation_weather_recall.svg"
        _save_figure(figure, path)
        plt.close(figure)
        paths.append(path)

        rows = list(plot_data["deadlines"])
        figure, axis = plt.subplots()
        for label in dict.fromkeys(row["label"] for row in rows):
            selected = [row for row in rows if row["label"] == label]
            axis.plot(
                [row["deadline_ms"] for row in selected],
                [row["violation_percentage"] for row in selected],
                marker="o",
                label=label,
            )
        axis.set(
            title="VALIDATION deadline violations",
            xlabel="Deadline (ms)",
            ylabel="Violations (%)",
        )
        axis.legend()
        path = output / "validation_deadline_violations.svg"
        _save_figure(figure, path)
        plt.close(figure)
        paths.append(path)

        confusion = _mapping(plot_data["final_confusion_matrix"], "final confusion matrix")
        matrix = confusion["matrix"]
        figure, axis = plt.subplots(figsize=(5.4, 4.8))
        image = axis.imshow(matrix, cmap="Blues")
        labels = confusion["labels"]
        axis.set(
            title=f"Final TEST confusion matrix: {confusion['source_candidate']}",
            xlabel="Predicted",
            ylabel="Actual",
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=labels,
            yticklabels=labels,
        )
        for row_index in range(2):
            for column_index in range(2):
                axis.text(
                    column_index,
                    row_index,
                    str(matrix[row_index][column_index]),
                    ha="center",
                    va="center",
                )
        figure.colorbar(image, ax=axis)
        path = output / "final_confusion_matrix.svg"
        _save_figure(figure, path)
        plt.close(figure)
        paths.append(path)
    return tuple(paths)


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _index_evidence(values: Sequence[dict[str, Any]], context: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for value in values:
        key = value["key"]
        if key in indexed:
            raise CrossingReportError(f"duplicate {context} benchmark experiment key: {key}")
        indexed[key] = value
    return indexed


def _validate_reference(value: Mapping[str, Any], context: str) -> None:
    runtime = _mapping(value.get("runtime"), f"{context} runtime")
    if value.get("optimization_stage") != 0:
        raise CrossingReportError(f"{context} eager FP32 reference must have stage 0")
    if runtime.get("precision") != "fp32" or not str(runtime.get("execution_mode", "")).startswith(
        "eager"
    ):
        raise CrossingReportError(f"{context} reference must be an eager FP32 runtime")


def _validate_common_controls(
    values: Mapping[str, dict[str, Any]], reference_key: str, context: str
) -> None:
    reference = values[reference_key]
    for key, value in values.items():
        _equal(value["controls"], reference["controls"], f"{context} {key} frozen controls")


def _cross_split_controls(value: Mapping[str, Any]) -> dict[str, Any]:
    controls = dict(_mapping(value.get("controls"), "benchmark controls"))
    controls.pop("evaluated_frames_per_run", None)
    return controls


def _runtime_implementation_identity(value: Mapping[str, Any]) -> dict[str, Any]:
    runtime = _mapping(value.get("runtime"), "benchmark runtime")
    return {
        field: runtime.get(field)
        for field in (
            "backend",
            "execution_mode",
            "model_name",
            "device",
            "precision",
            "cpu_threads",
            "interop_threads",
            "artifact_sha256",
            "artifact_size_bytes",
        )
    }


def _candidate_record(
    evidence: Mapping[str, Any],
    definition: Mapping[str, Any],
    reference_quality: Mapping[str, Any],
    *,
    limits: GuardrailLimits,
) -> dict[str, Any]:
    guardrails = apply_quality_guardrails(reference_quality, evidence["quality"], limits=limits)
    return {
        "key": evidence["key"],
        "label": definition["label"],
        "evaluation_split": evidence["evaluation_split"],
        "optimization_class": definition["optimization_class"],
        "portability": definition["portability"],
        "optimization_stage": evidence["optimization_stage"],
        "runtime": evidence["runtime"],
        "valid": guardrails["passed"],
        "guardrails": guardrails,
        "performance": {
            "p95_ms": evidence["p95_ms"],
            "p99_ms": evidence["p99_ms"],
            "throughput_fps": evidence["throughput_fps"],
            "model_size_bytes": evidence["model_size_bytes"],
        },
        "quality": _quality_snapshot(evidence["quality"]),
        "deadlines": evidence["deadlines"],
        "evidence": evidence["evidence"],
        "metadata": {
            key: value
            for key, value in definition.items()
            if key not in {"key", "label", "optimization_class", "portability"}
        },
    }


def _markdown(report: Mapping[str, Any], plot_paths: Sequence[Path], markdown_path: Path) -> str:
    identity = report["identity"]
    selection = report["selection"]
    validation_candidates = {
        candidate["key"]: candidate for candidate in report["validation_candidates"]
    }
    test_confirmation = report["heldout_test_confirmation"]
    lines = [
        "# Crossing Model Arm Optimization Report",
        "",
        "> Generated only from recorded evidence. Runtime candidates were selected on VALIDATION; "
        "the predeclared frozen candidate was then confirmed on held-out TEST without reranking. "
        "Arm relevance is supplied metadata, never inferred from `arm64`.",
        "",
        "## Frozen evidence identity",
        "",
        f"- Dataset: `{identity['dataset_identifier']}`",
        f"- Dataset SHA-256: `{identity['dataset_fingerprint_sha256']}`",
        f"- Split SHA-256: `{identity['split_sha256']}`",
        f"- Checkpoint SHA-256: `{identity['checkpoint_sha256']}`",
        f"- Model-state SHA-256: `{identity['model_state_sha256']}`",
        f"- Preprocessing SHA-256: `{identity['preprocessing_config_sha256']}`",
        "- Frozen TEST receipt identity: "
        f"`{identity['frozen_test_evaluation_receipt_identity_sha256']}`",
        f"- Frozen threshold: `{_fmt(identity['alert_threshold'])}`",
        f"- Canonical timing scope: `{identity['timing_scope']}`",
        "",
        "## VALIDATION-only runtime selection",
        "",
        "Guardrails allow at most one percentage point of crossing-recall loss, no event-recall "
        "decrease, at most 1% relative AUPRC loss, and at most one percentage point of F1 loss. "
        "Valid candidates rank by decoded-RGB-to-decision p95, p99, then explicit portability.",
        "",
        f"Frozen candidate: **{validation_candidates[selection['winner_key']]['label']}** "
        f"(`{selection['winner_key']}`). This key was fixed before TEST evidence was accepted.",
        "",
        "| Rank | Candidate | Class | Portability | decoded RGB→decision p95 ms | "
        "decoded RGB→decision p99 ms | FPS | Size bytes | Recall | Event recall | AUPRC | F1 |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, key in enumerate(selection["ranking"], start=1):
        candidate = validation_candidates[key]
        quality = candidate["quality"]
        performance = candidate["performance"]
        lines.append(
            f"| {rank} | {candidate['label']} (`{key}`) | "
            f"{candidate['optimization_class'].replace('_', '-')} | "
            f"{candidate['portability'].replace('_', '-')} | {_fmt(performance['p95_ms'])} | "
            f"{_fmt(performance['p99_ms'])} | {_fmt(performance['throughput_fps'])} | "
            f"{performance['model_size_bytes']} | {_fmt(quality['crossing_recall'])} | "
            f"{_fmt(quality['event_recall'])} | {_fmt(quality['auprc'])} | {_fmt(quality['f1'])} |"
        )
    rejected = [
        candidate for candidate in report["validation_candidates"] if not candidate["valid"]
    ]
    if rejected:
        lines.extend(["", "### VALIDATION guardrail rejections", ""])
        for candidate in rejected:
            failed = [
                check["metric"]
                for check in candidate["guardrails"]["checks"]
                if not check["passed"]
            ]
            lines.append(f"- `{candidate['key']}`: failed {', '.join(failed)}.")
    lines.extend(
        [
            "",
            "## Held-out TEST confirmation — no reranking",
            "",
            "These implementations were predeclared in candidate metadata. TEST values confirm "
            "or reject the already-frozen choice; they never select a replacement.",
            "",
            "| Candidate | Role | Confirmation | decoded RGB→decision p95 ms | "
            "decoded RGB→decision p99 ms | FPS | Recall | Event recall | AUPRC | F1 |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for candidate in test_confirmation["candidates"]:
        role = (
            "frozen candidate"
            if candidate["key"] == selection["winner_key"]
            else "predeclared reference/finalist"
        )
        performance = candidate["performance"]
        quality = candidate["quality"]
        lines.append(
            f"| {candidate['label']} (`{candidate['key']}`) | {role} | "
            f"{'PASS' if candidate['valid'] else 'FAIL'} | {_fmt(performance['p95_ms'])} | "
            f"{_fmt(performance['p99_ms'])} | {_fmt(performance['throughput_fps'])} | "
            f"{_fmt(quality['crossing_recall'])} | {_fmt(quality['event_recall'])} | "
            f"{_fmt(quality['auprc'])} | {_fmt(quality['f1'])} |"
        )
    status = "PASSED" if test_confirmation["frozen_candidate_guardrails_passed"] else "FAILED"
    lines.extend(
        [
            "",
            f"Frozen-candidate held-out confirmation: **{status}**. "
            "No TEST-driven reranking was performed.",
        ]
    )
    final = report["plot_data"]["final_confusion_matrix"]
    counts = final["raw_counts"]
    lines.extend(
        [
            "",
            "## Frozen candidate TEST confusion counts",
            "",
            f"`{final['source_candidate']}` records TP={counts['true_positive']}, "
            f"FP={counts['false_positive']}, TN={counts['true_negative']}, and "
            f"FN={counts['false_negative']} on TEST.",
        ]
    )
    if plot_paths:
        lines.extend(["", "## Evidence plots", ""])
        for path in plot_paths:
            relative = Path(os.path.relpath(path, markdown_path.parent)).as_posix()
            lines.append(f"![{path.stem.replace('_', ' ')}]({relative})")
            lines.append("")
    attempts = report.get("attempts", [])
    if attempts:
        lines.extend(["", "## Recorded attempts", "", "```json"])
        lines.extend(json.dumps(attempts, indent=2, sort_keys=True, allow_nan=False).splitlines())
        lines.append("```")
    return "\n".join(lines).rstrip() + "\n"


def generate_crossing_report(
    *,
    dataset_audit: str | Path,
    dataset_fingerprint: str | Path,
    training_summary: str | Path,
    training_config: str | Path,
    frozen_evaluation: str | Path,
    candidate_metadata: str | Path,
    output_json: str | Path = "reports/crossing_model_arm_optimization.json",
    output_markdown: str | Path = "reports/CROSSING_MODEL_ARM_OPTIMIZATION.md",
    plots_directory: str | Path | None = None,
    evidence_directories: Sequence[str | Path] = (),
    evidence_root: str | Path | None = None,
    test_evidence_directories: Sequence[str | Path] = (),
    test_evidence_root: str | Path | None = None,
    render_plots: bool = True,
    guardrail_limits: GuardrailLimits = _DEFAULT_GUARDRAILS,
) -> CrossingReportResult:
    """Select on VALIDATION and confirm the frozen choice on predeclared TEST evidence."""
    if evidence_root is not None and evidence_directories:
        raise CrossingReportError(
            "supply validation evidence_directories or evidence_root, not both"
        )
    if test_evidence_root is not None and test_evidence_directories:
        raise CrossingReportError(
            "supply test_evidence_directories or test_evidence_root, not both"
        )
    validation_directories = (
        discover_evidence_directories(evidence_root)
        if evidence_root is not None
        else tuple(Path(path) for path in evidence_directories)
    )
    test_directories = (
        discover_evidence_directories(test_evidence_root)
        if test_evidence_root is not None
        else tuple(Path(path) for path in test_evidence_directories)
    )
    audit_path, audit = _read_object(dataset_audit, "dataset audit")
    fingerprint_path, fingerprint = _read_object(dataset_fingerprint, "dataset fingerprint")
    training_summary_path, training_summary_value = _read_object(
        training_summary, "training summary"
    )
    training_config_path, training_config_value = _read_object(training_config, "training config")
    evaluation_identity_path, evaluation_identity, evaluation_quality_path, evaluation_quality = (
        _load_frozen_evaluation(frozen_evaluation)
    )
    metadata_path, metadata, candidate_definitions = _load_candidate_metadata(candidate_metadata)
    dataset_identity = _validate_dataset_evidence(audit, fingerprint)
    model_identity = _validate_training_and_evaluation(
        identity=evaluation_identity,
        quality=evaluation_quality,
        training_config=training_config_value,
        training_summary=training_summary_value,
        dataset_identity=dataset_identity,
    )
    validation_by_key = _index_evidence(
        [
            _validate_benchmark_evidence(
                evidence,
                dataset_identity=dataset_identity,
                model_identity=model_identity,
                expected_split="validation",
            )
            for evidence in _load_evidence(validation_directories)
        ],
        "VALIDATION",
    )
    test_by_key = _index_evidence(
        [
            _validate_benchmark_evidence(
                evidence,
                dataset_identity=dataset_identity,
                model_identity=model_identity,
                expected_split="test",
            )
            for evidence in _load_evidence(test_directories)
        ],
        "TEST",
    )
    if set(validation_by_key) != set(candidate_definitions):
        raise CrossingReportError(
            "VALIDATION candidate/evidence set mismatch: expected "
            f"{sorted(candidate_definitions)}, found {sorted(validation_by_key)}"
        )
    declared_test_keys = list(metadata["test_candidate_keys"])
    if set(test_by_key) != set(declared_test_keys):
        raise CrossingReportError(
            "TEST evidence set differs from predeclared test_candidate_keys: expected "
            f"{sorted(declared_test_keys)}, found {sorted(test_by_key)}"
        )
    reference_key = metadata["reference_key"]
    frozen_candidate_key = metadata["frozen_candidate_key"]
    validation_reference = validation_by_key[reference_key]
    test_reference = test_by_key[reference_key]
    _validate_reference(validation_reference, "VALIDATION")
    _validate_reference(test_reference, "TEST")
    _validate_common_controls(validation_by_key, reference_key, "VALIDATION")
    _validate_common_controls(test_by_key, reference_key, "TEST")
    _equal(
        _cross_split_controls(validation_reference),
        _cross_split_controls(test_reference),
        "VALIDATION/TEST benchmark controls",
    )
    for key in declared_test_keys:
        _equal(
            test_by_key[key]["optimization_stage"],
            validation_by_key[key]["optimization_stage"],
            f"{key} optimization stage across VALIDATION/TEST",
        )
        _equal(
            _runtime_implementation_identity(test_by_key[key]),
            _runtime_implementation_identity(validation_by_key[key]),
            f"{key} implementation identity across VALIDATION/TEST",
        )
    test_reference_snapshot = _quality_snapshot(test_reference["quality"])
    frozen_snapshot = _quality_snapshot(evaluation_quality)
    for metric in ("confusion_matrix", "distinct_events", "detected_events"):
        _equal(
            test_reference_snapshot[metric],
            frozen_snapshot[metric],
            f"eager reference frozen TEST {metric}",
        )
    for metric in ("crossing_recall", "event_recall", "auprc", "f1"):
        _close(
            test_reference_snapshot[metric],
            frozen_snapshot[metric],
            f"eager reference frozen TEST {metric}",
        )
    validation_candidates = [
        _candidate_record(
            validation_by_key[key],
            candidate_definitions[key],
            validation_reference["quality"],
            limits=guardrail_limits,
        )
        for key in sorted(validation_by_key)
    ]
    valid_candidates = [candidate for candidate in validation_candidates if candidate["valid"]]
    ranking = [
        candidate["key"]
        for candidate in sorted(
            valid_candidates,
            key=lambda candidate: (
                candidate["performance"]["p95_ms"],
                candidate["performance"]["p99_ms"],
                _PORTABILITY_ORDER[candidate["portability"]],
                candidate["key"],
            ),
        )
    ]
    if not ranking:
        raise CrossingReportError("no VALIDATION candidate satisfies the frozen guardrails")
    winner_key = ranking[0]
    if frozen_candidate_key != winner_key:
        raise CrossingReportError(
            "candidate metadata frozen_candidate_key does not match the evidence-derived "
            f"VALIDATION winner ({winner_key})"
        )
    invalid_test_finalists = sorted(set(declared_test_keys) - set(ranking))
    if invalid_test_finalists:
        raise CrossingReportError(
            "predeclared TEST finalists were not VALIDATION-eligible: "
            + ", ".join(invalid_test_finalists)
        )
    test_candidates = [
        _candidate_record(
            test_by_key[key],
            candidate_definitions[key],
            test_reference["quality"],
            limits=guardrail_limits,
        )
        for key in declared_test_keys
    ]
    frozen_test_candidate = next(
        candidate for candidate in test_candidates if candidate["key"] == frozen_candidate_key
    )
    plot_data = build_plot_data(validation_candidates, winner_key, test_candidates)
    report: dict[str, Any] = {
        "schema_version": 2,
        "report_kind": "crossing_model_arm_optimization",
        "identity": {
            **dataset_identity,
            **model_identity,
            "model_state_sha256": validation_reference["controls"]["model_state_sha256"],
            "selection_split": "validation",
            "confirmation_split": "test",
            "timing_scope": "decoded_rgb_to_decision",
        },
        "source_evidence": {
            "dataset_audit_sha256": _sha256_file(audit_path),
            "dataset_fingerprint_evidence_sha256": _sha256_file(fingerprint_path),
            "training_summary_sha256": _sha256_file(training_summary_path),
            "training_config_sha256": _sha256_file(training_config_path),
            "frozen_evaluation_identity_sha256": _sha256_file(evaluation_identity_path),
            "frozen_evaluation_quality_sha256": _sha256_file(evaluation_quality_path),
            "candidate_metadata_sha256": _sha256_file(metadata_path),
        },
        "guardrail_policy": {
            "reference_key": reference_key,
            "crossing_recall_max_absolute_drop": guardrail_limits.crossing_recall_absolute_drop,
            "event_recall_max_absolute_drop": guardrail_limits.event_recall_absolute_drop,
            "auprc_max_relative_drop": guardrail_limits.auprc_relative_drop,
            "f1_max_absolute_drop": guardrail_limits.f1_absolute_drop,
        },
        "selection": {
            "source_split": "validation",
            "winner_key": winner_key,
            "frozen_candidate_key": frozen_candidate_key,
            "frozen_before_test": True,
            "ranking": ranking,
            "ranking_rule": (
                "valid first; lowest decoded_rgb_to_decision p95_ms, then p99_ms, then explicit "
                "portability"
            ),
        },
        "validation_candidates": validation_candidates,
        "heldout_test_confirmation": {
            "source_split": "test",
            "candidate_keys": declared_test_keys,
            "frozen_candidate_key": frozen_candidate_key,
            "frozen_candidate_guardrails_passed": frozen_test_candidate["valid"],
            "reranking_performed": False,
            "candidates": test_candidates,
        },
        "frozen_test_quality": frozen_snapshot,
        "attempts": metadata.get("attempts", []),
        "plot_data": plot_data,
    }
    json_path = Path(output_json).expanduser().resolve()
    markdown_path = Path(output_markdown).expanduser().resolve()
    selected_plots_directory = (
        Path(plots_directory).expanduser().resolve()
        if plots_directory is not None
        else markdown_path.parent / "crossing_model_arm_optimization_plots"
    )
    plot_paths = render_report_plots(plot_data, selected_plots_directory) if render_plots else ()
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    markdown_path.write_text(_markdown(report, plot_paths, markdown_path), encoding="utf-8")
    return CrossingReportResult(report, json_path, markdown_path, tuple(plot_paths))
