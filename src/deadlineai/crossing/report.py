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
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_SHA256_LENGTH = 64
_SOURCE_CATEGORIES = ("standard", "adverse_weather")
_OPTIMIZATION_CLASSES = frozenset({"generic", "arm_relevant"})
_PORTABILITY_CLASSES = frozenset({"portable", "apple_specific"})
_PORTABILITY_ORDER = {"portable": 0, "apple_specific": 1}
_SCREEN_TITLE = "Exploratory VALIDATION screens — not used for final claims"
_EVIDENCE_INVENTORY_SCHEMA = "deadlineai-crossing-benchmark-evidence-v1"
_FROZEN_EVALUATION_AUPRC_ABS_TOLERANCE = 1e-5
_REQUIRED_EVIDENCE_FILES = (
    "config.json",
    "environment.json",
    "events.jsonl",
    "raw_frames.jsonl",
    "summary.csv",
    "summary.json",
)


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
    file_inventory: dict[str, dict[str, int | str]]
    evidence_sha256: str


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


def _file_identity(value: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_size,
        value.st_mtime_ns,
    )


def _snapshot_evidence_file(path: Path, *, capture: bool) -> tuple[dict[str, int | str], bytes]:
    if path.is_symlink():
        raise CrossingReportError(f"benchmark evidence file must not be a symbolic link: {path}")
    digest = hashlib.sha256()
    size_bytes = 0
    captured: list[bytes] = []
    try:
        with path.open("rb") as source:
            before = os.fstat(source.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise CrossingReportError(
                    f"required benchmark evidence path is not a regular file: {path}"
                )
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
                size_bytes += len(chunk)
                if capture:
                    captured.append(chunk)
            after = os.fstat(source.fileno())
    except FileNotFoundError as exc:
        raise CrossingReportError(
            f"required benchmark evidence file does not exist: {path}"
        ) from exc
    except OSError as exc:
        raise CrossingReportError(f"could not read benchmark evidence file: {path}: {exc}") from exc
    try:
        path_after = path.stat()
    except OSError as exc:
        raise CrossingReportError(
            f"benchmark evidence file changed while it was being hashed: {path}"
        ) from exc
    if (
        _file_identity(before) != _file_identity(after)
        or _file_identity(after) != _file_identity(path_after)
        or size_bytes != after.st_size
    ):
        raise CrossingReportError(
            f"benchmark evidence file changed while it was being hashed: {path}"
        )
    return (
        {"sha256": digest.hexdigest(), "size_bytes": size_bytes},
        b"".join(captured),
    )


def _evidence_set_sha256(files: Mapping[str, Mapping[str, int | str]]) -> str:
    return _canonical_sha256(
        {
            "schema": _EVIDENCE_INVENTORY_SCHEMA,
            "files": dict(files),
        }
    )


def _snapshot_evidence_directory(
    directory: Path, *, capture_json: bool
) -> tuple[dict[str, dict[str, int | str]], dict[str, bytes], str]:
    files: dict[str, dict[str, int | str]] = {}
    captured: dict[str, bytes] = {}
    for name in _REQUIRED_EVIDENCE_FILES:
        record, payload = _snapshot_evidence_file(
            directory / name,
            capture=capture_json and name in {"config.json", "summary.json"},
        )
        files[name] = record
        if capture_json and name in {"config.json", "summary.json"}:
            captured[name] = payload
    return files, captured, _evidence_set_sha256(files)


def _decode_evidence_object(payload: bytes, path: Path, description: str) -> dict[str, Any]:
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CrossingReportError(f"{description} is not valid JSON: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise CrossingReportError(f"{description} must contain a JSON object: {path}")
    return value


def _verify_evidence_unchanged(evidence: Sequence[_Evidence]) -> None:
    for item in evidence:
        try:
            files, _, evidence_sha256 = _snapshot_evidence_directory(
                item.directory, capture_json=False
            )
        except CrossingReportError as exc:
            raise CrossingReportError(
                f"benchmark evidence changed during report generation: {item.directory}: {exc}"
            ) from exc
        if files != item.file_inventory or evidence_sha256 != item.evidence_sha256:
            changed = sorted(
                name
                for name in _REQUIRED_EVIDENCE_FILES
                if files.get(name) != item.file_inventory.get(name)
            )
            detail = ", ".join(changed) if changed else "evidence-set digest"
            raise CrossingReportError(
                f"benchmark evidence changed during report generation: {item.directory}: {detail}"
            )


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
    """Find candidate crossing benchmark evidence directories below ``root``."""
    resolved = Path(root).expanduser().resolve()
    if not resolved.is_dir():
        raise CrossingReportError(f"benchmark evidence root does not exist: {resolved}")
    directories = {
        path.parent for name in ("config.json", "summary.json") for path in resolved.rglob(name)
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
        if not directory.is_dir():
            raise CrossingReportError(f"benchmark evidence directory does not exist: {directory}")
        files, captured, evidence_sha256 = _snapshot_evidence_directory(
            directory, capture_json=True
        )
        config = _decode_evidence_object(
            captured["config.json"], directory / "config.json", "benchmark config"
        )
        summary = _decode_evidence_object(
            captured["summary.json"], directory / "summary.json", "benchmark summary"
        )
        loaded.append(
            _Evidence(
                directory=directory,
                config=config,
                summary=summary,
                config_sha256=str(files["config.json"]["sha256"]),
                summary_sha256=str(files["summary.json"]["sha256"]),
                file_inventory=files,
                evidence_sha256=evidence_sha256,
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


def _validate_model_freeze(
    freeze: Mapping[str, Any],
    *,
    dataset_identity: Mapping[str, Any],
    model_identity: Mapping[str, Any],
    training_config: Mapping[str, Any],
    training_summary: Mapping[str, Any],
) -> dict[str, Any]:
    value = dict(freeze)
    if value.get("schema_version") != 1:
        raise CrossingReportError("model freeze schema_version must be 1")
    if value.get("status") != "frozen_before_held_out_test_model_scoring":
        raise CrossingReportError("model freeze must predate held-out TEST model scoring")
    dataset = _mapping(value.get("dataset"), "model freeze dataset")
    _equal(
        dataset.get("identifier"), dataset_identity["dataset_identifier"], "model freeze dataset"
    )
    _equal(
        dataset.get("fingerprint_sha256"),
        dataset_identity["dataset_fingerprint_sha256"],
        "model freeze dataset fingerprint",
    )
    _equal(dataset.get("split_sha256"), dataset_identity["split_sha256"], "model freeze split")
    if dataset.get("test_used_for_selection") is not False:
        raise CrossingReportError("model freeze must state TEST was not used for selection")
    model = _mapping(value.get("model"), "model freeze model")
    training_model = _mapping(training_config.get("model"), "training model")
    for field in ("architecture", "weights_id", "output_logits", "input_width", "input_height"):
        _equal(model.get(field), training_model.get(field), f"model freeze {field}")
    _integer(model.get("parameters"), "model freeze parameter count", minimum=1)
    _equal(model.get("precision"), "fp32", "model freeze precision")
    checkpoint = _mapping(value.get("checkpoint"), "model freeze checkpoint")
    _equal(
        checkpoint.get("sha256"),
        model_identity["checkpoint_sha256"],
        "model freeze checkpoint SHA-256",
    )
    _equal(
        checkpoint.get("sha256"),
        training_summary.get("checkpoint_sha256"),
        "training/model-freeze checkpoint SHA-256",
    )
    decision = _mapping(value.get("decision"), "model freeze decision")
    _close(
        decision.get("alert_threshold"),
        model_identity["alert_threshold"],
        "model freeze alert threshold",
    )
    if decision.get("threshold_source") != "validation_only":
        raise CrossingReportError("model freeze threshold_source must be validation_only")
    heldout_protocol = _mapping(
        value.get("held_out_test_protocol"), "model freeze held-out TEST protocol"
    )
    if heldout_protocol.get("runtime_or_model_selection_from_test") is not False:
        raise CrossingReportError("model freeze must prohibit TEST-driven runtime/model selection")
    return value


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
        "opencv_threading_control": config.get("opencv_threading_control"),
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
    _equal(config.get("runs"), run.get("runs"), f"{experiment} configured runs")
    _equal(config.get("warmup"), run.get("warmup"), f"{experiment} configured warmup")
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
    p50_ms = _number(latency.get("p50_ms"), f"{experiment} p50", minimum=0.0)
    p95_ms = _number(latency.get("p95_ms"), f"{experiment} p95", minimum=0.0)
    p99_ms = _number(latency.get("p99_ms"), f"{experiment} p99", minimum=0.0)
    if p95_ms < p50_ms or p99_ms < p95_ms:
        raise CrossingReportError(f"benchmark {experiment} latency percentiles are not ordered")
    throughput = _number(performance.get("throughput_fps"), f"{experiment} throughput", minimum=0.0)
    if throughput <= 0.0:
        raise CrossingReportError(f"benchmark {experiment} throughput must be positive")
    artifact_size = runtime.get("artifact_size_bytes")
    if artifact_size is None:
        artifact_size = config.get("checkpoint_size_bytes")
    model_size_bytes = _integer(artifact_size, f"{experiment} model size", minimum=1)
    memory = _mapping(summary.get("memory"), f"{experiment} memory")
    peak_rss_bytes = _integer(
        memory.get("peak_process_rss_bytes"), f"{experiment} peak RSS", minimum=1
    )
    post_warmup_rss_bytes = _integer(
        memory.get("post_warmup_rss_bytes"), f"{experiment} post-warmup RSS", minimum=1
    )
    peak_rss_delta_bytes = _integer(
        memory.get("peak_rss_delta_from_post_warmup_bytes"),
        f"{experiment} peak RSS delta",
    )
    _equal(
        peak_rss_bytes - post_warmup_rss_bytes,
        peak_rss_delta_bytes,
        f"{experiment} peak RSS delta arithmetic",
    )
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
    if len(set(configured_deadlines)) != len(configured_deadlines):
        raise CrossingReportError(f"{experiment} report deadlines contain duplicate thresholds")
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
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "p99_ms": p99_ms,
        "throughput_fps": throughput,
        "model_size_bytes": model_size_bytes,
        "peak_rss_bytes": peak_rss_bytes,
        "post_warmup_rss_bytes": post_warmup_rss_bytes,
        "peak_rss_delta_bytes": peak_rss_delta_bytes,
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
            "evidence_sha256": evidence.evidence_sha256,
            "files": evidence.file_inventory,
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


def _empty_screen_report() -> dict[str, Any]:
    return {
        "title": _SCREEN_TITLE,
        "source_split": "validation",
        "used_for_ranking": False,
        "used_for_guardrails": False,
        "rows": [],
    }


def _screen_attempts(metadata: Mapping[str, Any]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for index, raw_attempt in enumerate(
        _sequence(metadata.get("attempts", []), "candidate metadata.attempts")
    ):
        attempt = _mapping(raw_attempt, f"candidate metadata.attempts[{index}]")
        if not any(
            field in attempt for field in ("screen_experiment", "screen_evidence_directory")
        ):
            continue
        _string(attempt.get("key"), f"candidate metadata screen attempt {index}.key")
        _string(attempt.get("status"), f"candidate metadata screen attempt {index}.status")
        _string(attempt.get("reason"), f"candidate metadata screen attempt {index}.reason")
        if "screen_experiment" in attempt:
            _string(
                attempt.get("screen_experiment"),
                f"candidate metadata screen attempt {index}.screen_experiment",
            )
        if "screen_evidence_directory" in attempt:
            _string(
                attempt.get("screen_evidence_directory"),
                f"candidate metadata screen attempt {index}.screen_evidence_directory",
            )
        selected.append(attempt)
    return selected


def _load_exploratory_screens(
    root: str | Path | None,
    *,
    metadata: Mapping[str, Any],
    canonical_candidate_keys: set[str],
    dataset_identity: Mapping[str, Any],
    model_identity: Mapping[str, Any],
) -> tuple[dict[str, Any], tuple[_Evidence, ...]]:
    result = _empty_screen_report()
    if root is None:
        return result, ()

    resolved_root = Path(root).expanduser().resolve()
    loaded = _load_evidence(discover_evidence_directories(resolved_root))
    parsed_by_key: dict[str, tuple[_Evidence, dict[str, Any]]] = {}
    parsed_by_directory: dict[str, tuple[_Evidence, dict[str, Any]]] = {}
    for evidence in loaded:
        config_split = evidence.config.get("evaluation_split")
        summary_run = _mapping(evidence.summary.get("run"), "screen benchmark summary.run")
        summary_split = summary_run.get("evaluation_split")
        if config_split == "test" or summary_split == "test":
            raise CrossingReportError(f"TEST screens are prohibited: {evidence.directory}")
        parsed = _validate_benchmark_evidence(
            evidence,
            dataset_identity=dataset_identity,
            model_identity=model_identity,
            expected_split="validation",
        )
        if parsed["controls"]["runs"] != 1:
            raise CrossingReportError(
                f"exploratory screen {parsed['key']} must contain exactly one run"
            )
        if parsed["key"] in canonical_candidate_keys:
            raise CrossingReportError(
                f"exploratory screen key collides with a canonical candidate: {parsed['key']}"
            )
        if parsed["key"] in parsed_by_key:
            raise CrossingReportError(
                f"duplicate exploratory screen experiment key: {parsed['key']}"
            )
        relative_directory = evidence.directory.relative_to(resolved_root).as_posix()
        parsed_by_key[parsed["key"]] = (evidence, parsed)
        parsed_by_directory[relative_directory] = (evidence, parsed)

    seen_evidence: set[Path] = set()
    rows: list[dict[str, Any]] = []
    for attempt in _screen_attempts(metadata):
        experiment_ref = attempt.get("screen_experiment")
        directory_ref = attempt.get("screen_evidence_directory")
        experiment_match = parsed_by_key.get(experiment_ref) if experiment_ref is not None else None
        directory_match: tuple[_Evidence, dict[str, Any]] | None = None
        if directory_ref is not None:
            supplied = Path(directory_ref)
            if supplied.is_absolute() or ".." in supplied.parts or supplied.as_posix() in {"", "."}:
                raise CrossingReportError(
                    "screen_evidence_directory must be a nonempty root-relative path"
                )
            directory_match = parsed_by_directory.get(supplied.as_posix())
        if experiment_ref is not None and experiment_match is None:
            raise CrossingReportError(
                f"screen attempt references unknown experiment: {experiment_ref}"
            )
        if directory_ref is not None and directory_match is None:
            raise CrossingReportError(
                f"screen attempt references unknown evidence directory: {directory_ref}"
            )
        match = experiment_match or directory_match
        if match is None:
            raise CrossingReportError("screen attempt must reference screen evidence")
        if (
            experiment_match is not None
            and directory_match is not None
            and experiment_match[0].directory != directory_match[0].directory
        ):
            raise CrossingReportError(
                "screen_experiment and screen_evidence_directory reference different evidence"
            )
        evidence, parsed = match
        if evidence.directory in seen_evidence:
            raise CrossingReportError(
                f"exploratory screen evidence is referenced more than once: {evidence.directory}"
            )
        seen_evidence.add(evidence.directory)
        runtime = parsed["runtime"]
        quality = _quality_snapshot(parsed["quality"])
        rows.append(
            {
                "key": parsed["key"],
                "attempt_key": attempt["key"],
                "evidence_directory": evidence.directory.relative_to(resolved_root).as_posix(),
                "backend": runtime.get("backend"),
                "execution_mode": runtime.get("execution_mode"),
                "precision": runtime.get("precision"),
                "cpu_threads": runtime.get("cpu_threads"),
                "interop_threads": runtime.get("interop_threads"),
                "runs": parsed["controls"]["runs"],
                "warmup": parsed["controls"]["warmup"],
                "p50_ms": parsed["p50_ms"],
                "p95_ms": parsed["p95_ms"],
                "p99_ms": parsed["p99_ms"],
                "throughput_fps": parsed["throughput_fps"],
                "model_size_bytes": parsed["model_size_bytes"],
                "crossing_recall": quality["crossing_recall"],
                "event_recall": quality["event_recall"],
                "status": attempt["status"],
                "reason": attempt["reason"],
                "config_sha256": evidence.config_sha256,
                "summary_sha256": evidence.summary_sha256,
                "evidence_sha256": evidence.evidence_sha256,
                "files": evidence.file_inventory,
            }
        )
    result["rows"] = sorted(rows, key=lambda row: (row["key"], row["evidence_directory"]))
    return result, loaded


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
    figure.savefig(path, format="svg", metadata={"Date": None}, bbox_inches="tight")


def _compact_candidate_label(key: str) -> str:
    """Return a deterministic, plot-sized label without changing evidence identity."""
    prefixes = (
        ("executorch_xnnpack_", "ET/XNNPACK "),
        ("onnxruntime_", "ORT "),
        ("torchscript_", "TorchScript "),
        ("eager_", "Eager "),
    )
    label = key
    for prefix, replacement in prefixes:
        if label.startswith(prefix):
            label = replacement + label.removeprefix(prefix)
            break
    return " ".join(
        token.upper() if token in {"fp32", "int8"} else token
        for token in label.replace("_", " ").split()
    )


def _plot_candidate_label(row: Mapping[str, Any]) -> str:
    """Compact a candidate identity and make any rejected evidence unmistakable."""
    label = _compact_candidate_label(str(row["key"]))
    accepted = row.get("valid", row.get("confirmation_passed"))
    return f"{label} — REJECT" if accepted is False else label


def _plot_tick_label(row: Mapping[str, Any]) -> str:
    """Wrap compact candidate labels for crowded categorical axes."""
    return (
        _plot_candidate_label(row)
        .replace("ET/XNNPACK ", "ET/XNNPACK\n")
        .replace("TorchScript ", "TorchScript\n")
        .replace(" — REJECT", "\nREJECT")
    )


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
        labels = [_plot_tick_label(row) for row in latency]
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
        axis.tick_params(axis="x", labelsize=8)
        axis.legend()
        path = output / "validation_latency_p95_p99.svg"
        _save_figure(figure, path)
        plt.close(figure)
        paths.append(path)

        heldout = list(plot_data["heldout_test"])
        labels = [_plot_tick_label(row) for row in heldout]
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
        axis.tick_params(axis="x", labelsize=8)
        axis.legend()
        path = output / "heldout_test_latency_p95_p99.svg"
        _save_figure(figure, path)
        plt.close(figure)
        paths.append(path)

        for key, filename, title, ylabel, scale in (
            (
                "throughput",
                "validation_throughput.svg",
                "VALIDATION decoded-RGB pipeline throughput",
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
                xticklabels=[_plot_tick_label(row) for row in rows],
            )
            axis.tick_params(axis="x", labelsize=8)
            path = output / filename
            _save_figure(figure, path)
            plt.close(figure)
            paths.append(path)

        rows = list(plot_data["quality_latency"])
        figure, axis = plt.subplots(figsize=(9.4, 4.8))
        for row in rows:
            marker = "o" if row["valid"] else "x"
            status = "PASS" if row["valid"] else "REJECT"
            axis.scatter(
                row["p95_ms"],
                row["auprc"],
                marker=marker,
                s=60,
                label=f"{_compact_candidate_label(row['key'])} — {status}",
            )
        axis.set(
            title="VALIDATION quality-latency trade-off",
            xlabel="decoded RGB to decision p95 (ms)",
            ylabel="AUPRC",
        )
        axis.legend(loc="lower center", ncols=2, fontsize=7)
        path = output / "validation_quality_latency.svg"
        _save_figure(figure, path)
        plt.close(figure)
        paths.append(path)

        rows = list(plot_data["weather_recall"])
        candidate_labels = list(dict.fromkeys(_plot_tick_label(row) for row in rows))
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
        axis.tick_params(axis="x", labelsize=8)
        axis.legend()
        path = output / "validation_weather_recall.svg"
        _save_figure(figure, path)
        plt.close(figure)
        paths.append(path)

        rows = list(plot_data["deadlines"])
        figure, axis = plt.subplots()
        for key in dict.fromkeys(row["key"] for row in rows):
            selected = [row for row in rows if row["key"] == key]
            axis.plot(
                [row["deadline_ms"] for row in selected],
                [row["violation_percentage"] for row in selected],
                marker="o",
                label=_plot_candidate_label(selected[0]),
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
        figure, axis = plt.subplots(figsize=(6.2, 4.8))
        image = axis.imshow(matrix, cmap="Blues")
        labels = confusion["labels"]
        axis.set(
            title=(
                "Final TEST confusion matrix\n"
                f"{_compact_candidate_label(confusion['source_candidate'])}"
            ),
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
    reference_p95_ms: float,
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
            "p50_ms": evidence["p50_ms"],
            "p95_ms": evidence["p95_ms"],
            "p99_ms": evidence["p99_ms"],
            "throughput_fps": evidence["throughput_fps"],
            "peak_rss_bytes": evidence["peak_rss_bytes"],
            "post_warmup_rss_bytes": evidence["post_warmup_rss_bytes"],
            "peak_rss_delta_bytes": evidence["peak_rss_delta_bytes"],
            "model_size_bytes": evidence["model_size_bytes"],
            "relative_p95_gain_percent": (
                (reference_p95_ms - evidence["p95_ms"]) / reference_p95_ms * 100.0
            ),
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


def _benchmark_evidence_inventory(
    validation_by_key: Mapping[str, Mapping[str, Any]],
    test_by_key: Mapping[str, Mapping[str, Any]],
    exploratory_screens: Mapping[str, Any],
) -> dict[str, Any]:
    def canonical_rows(values: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [
            {"key": key, **dict(_mapping(values[key].get("evidence"), f"{key} evidence"))}
            for key in sorted(values)
        ]

    screen_rows = [
        {
            "key": row["key"],
            "directory_name": row["evidence_directory"],
            "config_sha256": row["config_sha256"],
            "summary_sha256": row["summary_sha256"],
            "evidence_sha256": row["evidence_sha256"],
            "files": row["files"],
        }
        for row in exploratory_screens["rows"]
    ]
    return {
        "schema": _EVIDENCE_INVENTORY_SCHEMA,
        "algorithm": "sha256",
        "required_files": list(_REQUIRED_EVIDENCE_FILES),
        "validation": canonical_rows(validation_by_key),
        "test": canonical_rows(test_by_key),
        "exploratory_validation_screens": screen_rows,
    }


def _performance_comparison(
    reference: Mapping[str, Any], candidate: Mapping[str, Any]
) -> dict[str, Any]:
    reference_performance = _mapping(reference.get("performance"), "reference performance")
    candidate_performance = _mapping(candidate.get("performance"), "candidate performance")

    def latency_claim(metric: str) -> dict[str, float]:
        reference_ms = _number(reference_performance.get(metric), f"reference {metric}")
        candidate_ms = _number(candidate_performance.get(metric), f"candidate {metric}")
        if reference_ms <= 0.0 or candidate_ms <= 0.0:
            raise CrossingReportError("winner latency claims require positive measurements")
        return {
            "reference_ms": reference_ms,
            "candidate_ms": candidate_ms,
            "speedup": reference_ms / candidate_ms,
            "reduction_percent": (reference_ms - candidate_ms) / reference_ms * 100.0,
        }

    reference_fps = _number(reference_performance.get("throughput_fps"), "reference FPS")
    candidate_fps = _number(candidate_performance.get("throughput_fps"), "candidate FPS")
    reference_rss = _integer(
        reference_performance.get("peak_rss_bytes"), "reference peak RSS", minimum=1
    )
    candidate_rss = _integer(
        candidate_performance.get("peak_rss_bytes"), "candidate peak RSS", minimum=1
    )
    reference_size = _integer(
        reference_performance.get("model_size_bytes"), "reference model size", minimum=1
    )
    candidate_size = _integer(
        candidate_performance.get("model_size_bytes"), "candidate model size", minimum=1
    )
    reference_deadlines = {
        _number(row.get("deadline_ms"), "reference deadline"): row
        for row in _sequence(reference.get("deadlines"), "reference deadlines")
    }
    candidate_deadlines = {
        _number(row.get("deadline_ms"), "candidate deadline"): row
        for row in _sequence(candidate.get("deadlines"), "candidate deadlines")
    }
    _equal(
        sorted(candidate_deadlines),
        sorted(reference_deadlines),
        "winner/reference deadline thresholds",
    )
    for deadline_ms in reference_deadlines:
        _equal(
            candidate_deadlines[deadline_ms].get("evaluated_frames"),
            reference_deadlines[deadline_ms].get("evaluated_frames"),
            f"winner/reference evaluated frames at {deadline_ms} ms",
        )
    return {
        "timing_scope": "decoded_rgb_to_decision",
        "p50": latency_claim("p50_ms"),
        "p95": latency_claim("p95_ms"),
        "p99": latency_claim("p99_ms"),
        "throughput": {
            "reference_fps": reference_fps,
            "candidate_fps": candidate_fps,
            "speedup": candidate_fps / reference_fps,
            "increase_percent": (candidate_fps - reference_fps) / reference_fps * 100.0,
        },
        "peak_rss": {
            "reference_bytes": reference_rss,
            "candidate_bytes": candidate_rss,
            "change_bytes": candidate_rss - reference_rss,
            "change_percent": (candidate_rss - reference_rss) / reference_rss * 100.0,
        },
        "artifact_size": {
            "reference_bytes": reference_size,
            "candidate_bytes": candidate_size,
            "change_bytes": candidate_size - reference_size,
            "change_percent": (candidate_size - reference_size) / reference_size * 100.0,
        },
        "deadlines": [
            {
                "deadline_ms": deadline_ms,
                "reference_violations": reference_deadlines[deadline_ms]["violations"],
                "candidate_violations": candidate_deadlines[deadline_ms]["violations"],
                "evaluated_frames": reference_deadlines[deadline_ms]["evaluated_frames"],
            }
            for deadline_ms in sorted(reference_deadlines)
        ],
    }


def _markdown(report: Mapping[str, Any], plot_paths: Sequence[Path], markdown_path: Path) -> str:
    identity = report["identity"]
    source_evidence = _mapping(report.get("source_evidence"), "report source evidence")
    selection = report["selection"]
    validation_candidates = {
        candidate["key"]: candidate for candidate in report["validation_candidates"]
    }
    test_confirmation = report["heldout_test_confirmation"]
    lines = [
        "# Guardian Angel — Crossing Model Arm Optimization",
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
        f"- Pre-TEST model-freeze SHA-256: `{source_evidence['model_freeze_sha256']}`",
        "- Frozen TEST receipt identity: "
        f"`{identity['frozen_test_evaluation_receipt_identity_sha256']}`",
        f"- Frozen threshold: `{_fmt(identity['alert_threshold'])}`",
        f"- Canonical timing scope: `{identity['timing_scope']}`",
        "- Pipeline FPS is evaluated frames divided by summed decoded-RGB-to-decision time; "
        "it is not the separately recorded observed wall rate.",
    ]
    dataset = _mapping(report.get("dataset"), "report dataset")
    by_split = _mapping(dataset.get("by_split"), "report dataset.by_split")
    decoded_dimensions = dataset.get("decoded_dimensions")
    dimension_text = "documented source dimensions"
    if isinstance(decoded_dimensions, list) and len(decoded_dimensions) == 1:
        dimension = _mapping(decoded_dimensions[0], "report dataset decoded dimension")
        dimension_text = f"{dimension.get('width')}x{dimension.get('height')}"
    lines.extend(
        [
            "",
            "## Dataset",
            "",
            f"Verified source: {dataset['sequences']} sequences, {dataset['frames']} frames, "
            f"{dataset['crossing_events']} contiguous crossing events, stored at {dimension_text}. "
            "Splits are sequence-level and TEST was not used for selection.",
            "",
            "| Split | Sequences | Frames | Positive frames | Negative frames | Events |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for split in ("train", "validation", "test"):
        row = _mapping(by_split.get(split), f"report dataset.by_split.{split}")
        lines.append(
            f"| {split} | {row['sequences']} | {row['frames']} | "
            f"{_fmt(row.get('positive_frames'))} | {_fmt(row.get('negative_frames'))} | "
            f"{_fmt(row.get('crossing_events'))} |"
        )
    by_category = dataset.get("by_source_category")
    if isinstance(by_category, Mapping):
        lines.extend(
            [
                "",
                "| Source category | Sequences | Frames | Positive frames | Events |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for category in _SOURCE_CATEGORIES:
            row = _mapping(by_category.get(category), f"report dataset.{category}")
            lines.append(
                f"| {category} | {row['sequences']} | {row['frames']} | "
                f"{row['positive_frames']} | {row['crossing_events']} |"
            )

    model_training = _mapping(report.get("model_training"), "report model training")
    model = _mapping(model_training.get("model"), "report model")
    training = _mapping(model_training.get("training"), "report training")
    decision = _mapping(model_training.get("decision"), "report decision")
    checkpoint = _mapping(model_training.get("checkpoint"), "report checkpoint")
    lines.extend(
        [
            "",
            "## Model and training",
            "",
            f"- Architecture: `{model['architecture']}` with `{model['weights_id']}` and "
            f"{model['parameters']} parameters",
            f"- Input: {model['input_width']}x{model['input_height']}, one binary logit, "
            f"checkpoint size {checkpoint.get('size_bytes')} bytes",
            f"- Training: `{training.get('device')}` only, "
            f"{training.get('epochs_completed')}/{training.get('epochs_requested')} epochs; "
            f"selected epoch {training.get('selected_epoch')} in "
            f"{_fmt(training.get('elapsed_seconds'))} seconds",
            f"- Frozen threshold: {_fmt(decision['alert_threshold'])}, selected on VALIDATION "
            f"by `{training.get('threshold_selection', decision['threshold_source'])}`",
            "- Every reported inference measurement is CPU-only; MPS training time is not an "
            "inference result.",
        ]
    )

    heldout_quality = _mapping(report.get("heldout_test_quality"), "held-out TEST quality")
    heldout_frame = _mapping(heldout_quality.get("frame"), "held-out TEST frame quality")
    heldout_events = _mapping(heldout_quality.get("events"), "held-out TEST event quality")
    majority = heldout_quality.get("majority_baseline")
    lines.extend(
        [
            "",
            "## Frozen held-out TEST quality",
            "",
            "| Accuracy | Balanced accuracy | AUROC | AUPRC | Precision | Recall | Specificity | "
            "F1 | Positive predictions | Negative predictions |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| {_fmt(heldout_frame.get('accuracy'))} | "
            f"{_fmt(heldout_frame.get('balanced_accuracy'))} | "
            f"{_fmt(heldout_frame.get('auroc'))} | {_fmt(heldout_frame.get('auprc'))} | "
            f"{_fmt(heldout_frame.get('precision'))} | "
            f"{_fmt(heldout_frame.get('crossing_recall'))} | "
            f"{_fmt(heldout_frame.get('specificity'))} | {_fmt(heldout_frame.get('f1'))} | "
            f"{heldout_frame.get('positive_predictions')} | "
            f"{heldout_frame.get('negative_predictions')} |",
            "",
            f"Events: {heldout_events.get('detected_events')}/"
            f"{heldout_events.get('distinct_events')} detected "
            f"(recall {_fmt(heldout_events.get('event_recall'))}), "
            f"{heldout_events.get('false_alert_segments')} false-alert segments; nominal "
            "30 Hz delay values are descriptive dataset timing, not measured source timestamps.",
        ]
    )
    if isinstance(majority, Mapping):
        lines.append(
            "Always-CLEAR majority baseline: "
            f"accuracy {_fmt(majority.get('accuracy'))}, balanced accuracy "
            f"{_fmt(majority.get('balanced_accuracy'))}, crossing recall "
            f"{_fmt(majority.get('crossing_recall'))}, F1 {_fmt(majority.get('f1'))}."
        )
    categories = _mapping(
        heldout_quality.get("by_source_category"), "held-out TEST source categories"
    )
    lines.extend(
        [
            "",
            "| TEST category | Frames | Precision | Recall | F1 | Events detected/total |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for category in _SOURCE_CATEGORIES:
        category_quality = _mapping(categories.get(category), f"held-out {category}")
        frame = _mapping(category_quality.get("frame"), f"held-out {category} frame")
        events = _mapping(category_quality.get("events"), f"held-out {category} events")
        lines.append(
            f"| {category} | {frame['evaluated_frames']} | {_fmt(frame.get('precision'))} | "
            f"{_fmt(frame.get('crossing_recall'))} | {_fmt(frame.get('f1'))} | "
            f"{events['detected_events']}/{events['distinct_events']} |"
        )
    adverse = _mapping(categories.get("adverse_weather"), "held-out adverse-weather quality")
    adverse_frame = _mapping(adverse.get("frame"), "held-out adverse-weather frame quality")
    adverse_events = _mapping(adverse.get("events"), "held-out adverse-weather event quality")
    lines.extend(
        [
            "",
            "**Material limitation:** adverse-weather crossing recall is "
            f"{_fmt(adverse_frame['crossing_recall'])} "
            f"({_mapping(adverse_frame['confusion_matrix'], 'adverse confusion')['true_positive']}/"
            f"{adverse_frame['positive_labels']} positive frames), with "
            f"{adverse_events['detected_events']}/{adverse_events['distinct_events']} events "
            "detected. Passing the frozen guardrails is not a production-safety claim.",
        ]
    )
    lines.extend(
        [
            "",
            "## Benchmark evidence integrity",
            "",
            "Every accepted benchmark evidence directory is content-bound by SHA-256. The report "
            "JSON contains each required file's digest and byte size; the digest below combines "
            "that canonical per-file inventory.",
            "",
            "| Split | Candidate | Directory | Evidence-set SHA-256 |",
            "|---|---|---|---|",
        ]
    )
    evidence_inventory = report["evidence_inventory"]
    for split, rows in (
        ("VALIDATION", evidence_inventory["validation"]),
        ("TEST", evidence_inventory["test"]),
        ("VALIDATION screen", evidence_inventory["exploratory_validation_screens"]),
    ):
        for row in rows:
            lines.append(
                f"| {split} | `{row['key']}` | `{row['directory_name']}` | "
                f"`{row['evidence_sha256']}` |"
            )
    lines.extend(
        [
            "",
            "## VALIDATION-only runtime selection",
            "",
            "Guardrails allow at most one percentage point of crossing-recall loss, no "
            "event-recall decrease, at most 1% relative AUPRC loss, and at most one percentage "
            "point of F1 loss. "
            "Valid candidates rank by decoded-RGB-to-decision p95, p99, then explicit portability.",
            "",
            f"Frozen candidate: **{validation_candidates[selection['winner_key']]['label']}** "
            f"(`{selection['winner_key']}`). This key was fixed before TEST evidence was accepted.",
            "",
            "| Rank | Candidate | Status | Class | Portability | Threads | p50 ms | p95 ms | "
            "p99 ms | Pipeline FPS | Peak RSS bytes | Size bytes | Recall | F1 | Event recall | "
            "p95 gain vs eager |",
            "|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    rejected = sorted(
        (candidate for candidate in report["validation_candidates"] if not candidate["valid"]),
        key=lambda candidate: (candidate["performance"]["p95_ms"], candidate["key"]),
    )
    ordered_keys = [*selection["ranking"], *(candidate["key"] for candidate in rejected)]
    rank_by_key = {key: rank for rank, key in enumerate(selection["ranking"], start=1)}
    for key in ordered_keys:
        candidate = validation_candidates[key]
        quality = candidate["quality"]
        performance = candidate["performance"]
        failed = [
            check["metric"] for check in candidate["guardrails"]["checks"] if not check["passed"]
        ]
        status = "PASS" if candidate["valid"] else f"REJECT: {', '.join(failed)}"
        threads = f"{candidate['runtime']['cpu_threads']}/{candidate['runtime']['interop_threads']}"
        lines.append(
            f"| {rank_by_key.get(key, '—')} | {candidate['label']} (`{key}`) | {status} | "
            f"{candidate['optimization_class'].replace('_', '-')} | "
            f"{candidate['portability'].replace('_', '-')} | {threads} | "
            f"{_fmt(performance['p50_ms'])} | {_fmt(performance['p95_ms'])} | "
            f"{_fmt(performance['p99_ms'])} | {_fmt(performance['throughput_fps'])} | "
            f"{performance['peak_rss_bytes']} | {performance['model_size_bytes']} | "
            f"{_fmt(quality['crossing_recall'])} | {_fmt(quality['f1'])} | "
            f"{_fmt(quality['event_recall'])} | "
            f"{_fmt(performance['relative_p95_gain_percent'])}% |"
        )
    screens = report["exploratory_validation_screens"]
    lines.extend(
        [
            "",
            f"## {screens['title']}",
            "",
            "These completed one-run screens are descriptive triage evidence only. They are "
            "excluded from quality guardrails, candidate ranking, plots, and final claims.",
            "",
        ]
    )
    if screens["rows"]:
        lines.extend(
            [
                "| Key | Backend | Mode | Precision | Threads | Runs | Warmup | p50 ms | "
                "p95 ms | p99 ms | Pipeline FPS | Size bytes | Recall | Event recall | Status | "
                "Reason |",
                "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
            ]
        )
        for row in screens["rows"]:
            lines.append(
                f"| `{row['key']}` | {row['backend']} | {row['execution_mode']} | "
                f"{row['precision']} | {row['cpu_threads']}/{row['interop_threads']} | "
                f"{row['runs']} | {row['warmup']} | {_fmt(row['p50_ms'])} | "
                f"{_fmt(row['p95_ms'])} | {_fmt(row['p99_ms'])} | "
                f"{_fmt(row['throughput_fps'])} | {row['model_size_bytes']} | "
                f"{_fmt(row['crossing_recall'])} | {_fmt(row['event_recall'])} | "
                f"{row['status']} | {row['reason']} |"
            )
    else:
        lines.append("No linked exploratory screen evidence was supplied.")
    lines.extend(
        [
            "",
            "## Held-out TEST confirmation — no reranking",
            "",
            "These implementations were predeclared in candidate metadata. TEST values confirm "
            "or reject the already-frozen choice; they never select a replacement.",
            "",
            f"Quality uses {test_confirmation['candidates'][0]['quality']['evaluated_frames']} "
            "unique TEST frames from run 0. Latency and deadline statistics use "
            f"{test_confirmation['candidates'][0]['deadlines'][0]['evaluated_frames']} "
            "measurements across complete repeated runs. Canonical timing starts with decoded RGB "
            "and includes preprocessing, synchronous inference, and the decision; JPEG I/O/decode, "
            "runtime startup/conversion, and warmup are excluded.",
            "",
            "The eager benchmark's confusion and event counts match the earlier frozen TEST "
            "evaluation exactly. Its AUPRC differs by "
            f"`{_fmt(report['frozen_evaluation_consistency']['auprc_absolute_difference'])}` "
            "(accepted absolute tolerance "
            f"`{_fmt(report['frozen_evaluation_consistency']['auprc_absolute_tolerance'])}`). "
            "The frozen evaluator scores batches of 64 while the latency benchmark scores one "
            "frame at a time; tiny FP32 logit differences can perturb rank-based AUPRC while "
            "discrete decisions remain fixed.",
            "",
            "| Candidate | Role | Confirmation | Threads | p50 ms | p95 ms | p99 ms | "
            "Pipeline FPS | Peak RSS bytes | Size bytes | Recall | Event recall | AUPRC | F1 | "
            "p95 gain |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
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
            f"{'PASS' if candidate['valid'] else 'FAIL'} | "
            f"{candidate['runtime']['cpu_threads']}/{candidate['runtime']['interop_threads']} | "
            f"{_fmt(performance['p50_ms'])} | {_fmt(performance['p95_ms'])} | "
            f"{_fmt(performance['p99_ms'])} | {_fmt(performance['throughput_fps'])} | "
            f"{performance['peak_rss_bytes']} | {performance['model_size_bytes']} | "
            f"{_fmt(quality['crossing_recall'])} | {_fmt(quality['event_recall'])} | "
            f"{_fmt(quality['auprc'])} | {_fmt(quality['f1'])} | "
            f"{_fmt(performance['relative_p95_gain_percent'])}% |"
        )
    status = "PASSED" if test_confirmation["frozen_candidate_guardrails_passed"] else "FAILED"
    rss_change = report["winner"]["heldout_test_vs_reference"]["peak_rss"]["change_percent"]
    rss_direction = (
        "unchanged" if rss_change == 0.0 else "increased" if rss_change > 0.0 else "decreased"
    )
    lines.extend(
        [
            "",
            f"Frozen-candidate held-out confirmation: **{status}**. "
            "No TEST-driven reranking was performed.",
            "",
            "Held-out decoded-RGB-to-decision gain: "
            f"**{_fmt(report['winner']['heldout_test_vs_reference']['p95']['speedup'])}x "
            "p95 speedup / "
            f"{_fmt(report['winner']['heldout_test_vs_reference']['p95']['reduction_percent'])}% "
            "lower p95** and "
            f"{_fmt(report['winner']['heldout_test_vs_reference']['throughput']['speedup'])}x "
            "pipeline throughput.",
            "",
            f"Sampled peak process RSS was {rss_direction}"
            + (f" by {_fmt(abs(rss_change))}%" if rss_change != 0.0 else "")
            + " for the winner "
            "versus eager; this report does not claim a memory reduction or an exact allocator "
            "high-water mark.",
            "",
            "TEST deadline violations (eager -> winner): "
            + ", ".join(
                f"{_fmt(row['deadline_ms'])} ms {row['reference_violations']} -> "
                f"{row['candidate_violations']}"
                for row in report["winner"]["heldout_test_vs_reference"]["deadlines"]
            )
            + ".",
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
    model_freeze: str | Path,
    frozen_evaluation: str | Path,
    candidate_metadata: str | Path,
    output_json: str | Path = "reports/crossing_model_arm_optimization.json",
    output_markdown: str | Path = "reports/CROSSING_MODEL_ARM_OPTIMIZATION.md",
    plots_directory: str | Path | None = None,
    evidence_directories: Sequence[str | Path] = (),
    evidence_root: str | Path | None = None,
    test_evidence_directories: Sequence[str | Path] = (),
    test_evidence_root: str | Path | None = None,
    screen_evidence_root: str | Path | None = None,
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
    model_freeze_path, model_freeze_value = _read_object(model_freeze, "model freeze")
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
    validated_model_freeze = _validate_model_freeze(
        model_freeze_value,
        dataset_identity=dataset_identity,
        model_identity=model_identity,
        training_config=training_config_value,
        training_summary=training_summary_value,
    )
    exploratory_screens, screen_evidence = _load_exploratory_screens(
        screen_evidence_root,
        metadata=metadata,
        canonical_candidate_keys=set(candidate_definitions),
        dataset_identity=dataset_identity,
        model_identity=model_identity,
    )
    validation_evidence = _load_evidence(validation_directories)
    validation_by_key = _index_evidence(
        [
            _validate_benchmark_evidence(
                evidence,
                dataset_identity=dataset_identity,
                model_identity=model_identity,
                expected_split="validation",
            )
            for evidence in validation_evidence
        ],
        "VALIDATION",
    )
    test_evidence = _load_evidence(test_directories)
    test_by_key = _index_evidence(
        [
            _validate_benchmark_evidence(
                evidence,
                dataset_identity=dataset_identity,
                model_identity=model_identity,
                expected_split="test",
            )
            for evidence in test_evidence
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
    for metric in ("crossing_recall", "event_recall", "f1"):
        _close(
            test_reference_snapshot[metric],
            frozen_snapshot[metric],
            f"eager reference frozen TEST {metric}",
        )
    frozen_auprc_difference = abs(test_reference_snapshot["auprc"] - frozen_snapshot["auprc"])
    _close(
        test_reference_snapshot["auprc"],
        frozen_snapshot["auprc"],
        "eager reference frozen TEST auprc",
        tolerance=_FROZEN_EVALUATION_AUPRC_ABS_TOLERANCE,
    )
    validation_candidates = [
        _candidate_record(
            validation_by_key[key],
            candidate_definitions[key],
            validation_reference["quality"],
            validation_reference["p95_ms"],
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
            test_reference["p95_ms"],
            limits=guardrail_limits,
        )
        for key in declared_test_keys
    ]
    frozen_test_candidate = next(
        candidate for candidate in test_candidates if candidate["key"] == frozen_candidate_key
    )
    validation_winner = next(
        candidate for candidate in validation_candidates if candidate["key"] == winner_key
    )
    validation_reference_candidate = next(
        candidate for candidate in validation_candidates if candidate["key"] == reference_key
    )
    test_winner = next(candidate for candidate in test_candidates if candidate["key"] == winner_key)
    test_reference_candidate = next(
        candidate for candidate in test_candidates if candidate["key"] == reference_key
    )
    plot_data = build_plot_data(validation_candidates, winner_key, test_candidates)
    evidence_inventory = _benchmark_evidence_inventory(
        validation_by_key, test_by_key, exploratory_screens
    )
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
        "dataset": audit,
        "model_training": {
            "task": validated_model_freeze["task"],
            "states": validated_model_freeze["states"],
            "model": validated_model_freeze["model"],
            "preprocessing": validated_model_freeze["preprocessing"],
            "training": validated_model_freeze["training"],
            "decision": validated_model_freeze["decision"],
            "checkpoint": validated_model_freeze["checkpoint"],
            "validation_quality": validated_model_freeze["validation_quality"],
            "validation_majority_baseline": validated_model_freeze["validation_majority_baseline"],
        },
        "heldout_test_quality": evaluation_quality,
        "source_evidence": {
            "dataset_audit_sha256": _sha256_file(audit_path),
            "dataset_fingerprint_evidence_sha256": _sha256_file(fingerprint_path),
            "training_summary_sha256": _sha256_file(training_summary_path),
            "training_config_sha256": _sha256_file(training_config_path),
            "model_freeze_sha256": _sha256_file(model_freeze_path),
            "frozen_evaluation_identity_sha256": _sha256_file(evaluation_identity_path),
            "frozen_evaluation_quality_sha256": _sha256_file(evaluation_quality_path),
            "candidate_metadata_sha256": _sha256_file(metadata_path),
        },
        "evidence_inventory": evidence_inventory,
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
        "winner": {
            "key": winner_key,
            "label": validation_winner["label"],
            "optimization_class": validation_winner["optimization_class"],
            "portability": validation_winner["portability"],
            "validation_quality_guardrails_passed": validation_winner["valid"],
            "heldout_test_quality_guardrails_passed": test_winner["valid"],
            "validation_vs_reference": _performance_comparison(
                validation_reference_candidate, validation_winner
            ),
            "heldout_test_vs_reference": _performance_comparison(
                test_reference_candidate, test_winner
            ),
            "test_reranking_performed": False,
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
        "exploratory_validation_screens": exploratory_screens,
        "frozen_test_quality": frozen_snapshot,
        "frozen_evaluation_consistency": {
            "reference_key": reference_key,
            "confusion_and_event_counts_match_exactly": True,
            "auprc_absolute_difference": frozen_auprc_difference,
            "auprc_absolute_tolerance": _FROZEN_EVALUATION_AUPRC_ABS_TOLERANCE,
            "auprc_within_tolerance": True,
            "explanation": (
                "The frozen evaluator scores batches of 64 while the latency benchmark scores "
                "one frame at a time. FP32 batch-shape differences can perturb logits slightly, "
                "and AUPRC is rank-based; discrete confusion and event counts remain exact "
                "requirements."
            ),
        },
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
    _verify_evidence_unchanged((*validation_evidence, *test_evidence, *screen_evidence))
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    markdown_path.write_text(_markdown(report, plot_paths, markdown_path), encoding="utf-8")
    return CrossingReportResult(report, json_path, markdown_path, tuple(plot_paths))
