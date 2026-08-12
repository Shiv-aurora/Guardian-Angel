"""Evidence-only descriptive audit of the immutable crossing TEST evaluation."""

from __future__ import annotations

import ctypes
import errno
import fcntl
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from deadlineai.crossing.data import (
    CANONICAL_CROSSING_V1_PROTOCOL,
    CrossingFrameRecord,
    CrossingProtocolIdentity,
    SourceCategory,
    SplitName,
    compute_crossing_fingerprint,
    enforce_crossing_protocol_identity,
    iter_frame_records,
    validate_crossing_dataset,
)
from deadlineai.crossing.evaluation import validate_completed_frozen_test_receipt
from deadlineai.crossing.metrics import ScoredFrame, event_metrics, frame_metrics, quality_summary
from deadlineai.metrics import percentile

_ROW_FIELDS = {
    "sequence_id",
    "frame_index",
    "source_frame",
    "source_category",
    "split",
    "label",
    "ground_truth_state",
    "probability",
    "prediction",
    "predicted_state",
    "correct",
    "alert_threshold",
    "threshold_source",
}
_QUANTILES = (0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100)
_BOUNDARY_WINDOWS = (1, 2, 5, 10, 30, 60, 120)
_THRESHOLD_SELECTION_PROVENANCE = (
    "validation-only: maximize crossing recall subject to specificity floor; "
    "checkpoint ranked by AUPRC then crossing recall"
)


class CrossingErrorAnalysisError(ValueError):
    """Raised when frozen TEST evidence cannot support the descriptive audit."""


@dataclass(frozen=True, slots=True)
class CrossingErrorAnalysisResult:
    report: dict[str, Any]
    json_path: Path
    markdown_path: Path


def _reject_constant(value: str) -> None:
    raise CrossingErrorAnalysisError(f"non-finite JSON number is forbidden: {value}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise CrossingErrorAnalysisError(f"duplicate JSON object key is forbidden: {key}")
        value[key] = item
    return value


def _read_json_object_snapshot(
    path: Path, *, purpose: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    if path.is_symlink() or not path.is_file():
        raise CrossingErrorAnalysisError(f"{purpose} must be a regular file: {path}")
    try:
        payload = path.read_bytes()
        value = json.loads(
            payload.decode("utf-8"),
            parse_constant=_reject_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CrossingErrorAnalysisError(f"invalid {purpose}: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise CrossingErrorAnalysisError(f"{purpose} must contain one JSON object: {path}")
    return value, {
        "filename": path.name,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "size_bytes": len(payload),
    }


def _read_json_object(path: Path, *, purpose: str) -> dict[str, Any]:
    return _read_json_object_snapshot(path, purpose=purpose)[0]


def _read_jsonl(path: Path, *, purpose: str) -> list[dict[str, Any]]:
    if path.is_symlink() or not path.is_file():
        raise CrossingErrorAnalysisError(f"{purpose} must be a regular file: {path}")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise CrossingErrorAnalysisError(f"cannot read {purpose}: {path}: {exc}") from exc
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            raise CrossingErrorAnalysisError(
                f"{purpose} contains a blank line at line {line_number}"
            )
        try:
            value = json.loads(
                line,
                parse_constant=_reject_constant,
                object_pairs_hook=_reject_duplicate_keys,
            )
        except json.JSONDecodeError as exc:
            raise CrossingErrorAnalysisError(
                f"invalid {purpose} JSON at line {line_number}: {exc}"
            ) from exc
        if not isinstance(value, dict):
            raise CrossingErrorAnalysisError(f"{purpose} line {line_number} must be a JSON object")
        rows.append(value)
    return rows


def _sha256_file(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise CrossingErrorAnalysisError(f"source evidence must be a regular file: {path}")
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
            size += len(chunk)
    return {"sha256": digest.hexdigest(), "size_bytes": size}


def _require_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CrossingErrorAnalysisError(f"{name} must be an integer")
    return value


def _require_probability(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CrossingErrorAnalysisError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise CrossingErrorAnalysisError(f"{name} must be finite and between 0 and 1")
    return result


def _state(label: int) -> str:
    return "CROSSING_ALERT" if label else "CLEAR"


def _recomputed_quality(
    scored: Sequence[ScoredFrame], threshold: float, *, nominal_fps: float
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    quality = quality_summary(scored, threshold, nominal_fps=nominal_fps)
    categories = quality["by_source_category"]
    for category in SourceCategory:
        if category.value not in categories:
            categories[category.value] = {
                "frame": frame_metrics((), threshold),
                "events": event_metrics((), threshold, nominal_fps=nominal_fps),
            }
    events = list(quality["events"].pop("events"))
    for category in categories.values():
        category["events"].pop("events", None)
    frame = quality["frame"]
    majority = quality["majority_baseline"]
    checks = {
        "beats_always_clear_balanced_accuracy": (
            frame["balanced_accuracy"] is not None
            and majority["balanced_accuracy"] is not None
            and frame["balanced_accuracy"] > majority["balanced_accuracy"]
        ),
        "predicts_both_classes": (
            frame["positive_predictions"] > 0 and frame["negative_predictions"] > 0
        ),
        "crossing_recall_above_zero": (
            frame["crossing_recall"] is not None and frame["crossing_recall"] > 0.0
        ),
        "event_recall_above_zero": (
            quality["events"]["event_recall"] is not None
            and quality["events"]["event_recall"] > 0.0
        ),
    }
    quality["quality_gate"] = {
        "passed": all(checks.values()),
        "checks": checks,
        "policy": (
            "strictly beat the always-CLEAR balanced accuracy, predict both classes, and "
            "achieve nonzero crossing-frame and event recall"
        ),
    }
    return quality, events


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _require_mapping(value: object, *, name: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise CrossingErrorAnalysisError(f"{name} must be an object")
    return value


def _validate_model_freeze(
    freeze: Mapping[str, Any],
    *,
    identity: Mapping[str, Any],
    fingerprint: Mapping[str, Any],
    dataset_identifier: str,
    threshold: float,
    checkpoint_sha: str,
) -> None:
    """Bind frozen TEST evidence to the tracked pre-TEST model selection record."""

    if freeze.get("schema_version") != 1:
        raise CrossingErrorAnalysisError("model freeze schema_version must be 1")
    if freeze.get("status") != "frozen_before_held_out_test_model_scoring":
        raise CrossingErrorAnalysisError("model freeze must predate held-out TEST scoring")

    dataset = _require_mapping(freeze.get("dataset"), name="model freeze dataset")
    expected_dataset = {
        "identifier": dataset_identifier,
        "fingerprint_sha256": fingerprint.get("digest"),
        "split_sha256": fingerprint.get("split_sha256"),
        "selection_split": SplitName.VALIDATION.value,
        "test_used_for_selection": False,
    }
    if any(dataset.get(key) != value for key, value in expected_dataset.items()):
        raise CrossingErrorAnalysisError(
            "model freeze dataset identity or validation-only selection provenance mismatch"
        )

    checkpoint = _require_mapping(freeze.get("checkpoint"), name="model freeze checkpoint")
    expected_checkpoint = {
        "sha256": checkpoint_sha,
        "metadata_sha256": identity.get("checkpoint_metadata_sha256"),
        "model_config_sha256": _canonical_sha256(identity.get("model")),
        "preprocessing_config_sha256": _canonical_sha256(identity.get("preprocessing")),
    }
    if any(checkpoint.get(key) != value for key, value in expected_checkpoint.items()):
        raise CrossingErrorAnalysisError(
            "model freeze checkpoint or checkpoint-metadata identity mismatch"
        )

    frozen_model = _require_mapping(freeze.get("model"), name="model freeze model")
    evaluated_model = _require_mapping(identity.get("model"), name="evaluation model")
    for key in ("architecture", "weights_id", "output_logits", "input_width", "input_height"):
        if frozen_model.get(key) != evaluated_model.get(key):
            raise CrossingErrorAnalysisError(f"model freeze {key} does not match evaluation")
    if frozen_model.get("precision") != "fp32":
        raise CrossingErrorAnalysisError("model freeze precision must be fp32")

    frozen_preprocessing = _require_mapping(
        freeze.get("preprocessing"), name="model freeze preprocessing"
    )
    evaluated_preprocessing = _require_mapping(
        identity.get("preprocessing"), name="evaluation preprocessing"
    )
    expected_preprocessing = {
        "pad_rgb": evaluated_preprocessing.get("pad_rgb"),
        "mean": evaluated_preprocessing.get("mean"),
        "std": evaluated_preprocessing.get("std"),
    }
    if any(frozen_preprocessing.get(key) != value for key, value in expected_preprocessing.items()):
        raise CrossingErrorAnalysisError("model freeze preprocessing does not match evaluation")
    if frozen_model.get("input_width") != evaluated_preprocessing.get("width") or frozen_model.get(
        "input_height"
    ) != evaluated_preprocessing.get("height"):
        raise CrossingErrorAnalysisError("model freeze input shape does not match preprocessing")

    decision = _require_mapping(freeze.get("decision"), name="model freeze decision")
    if decision.get("alert_threshold") != threshold:
        raise CrossingErrorAnalysisError("model freeze alert threshold does not match evaluation")
    if decision.get("threshold_source") != "validation_only":
        raise CrossingErrorAnalysisError("model freeze threshold must be validation-only")
    if identity.get("threshold_selection_provenance") != _THRESHOLD_SELECTION_PROVENANCE:
        raise CrossingErrorAnalysisError(
            "evaluation threshold selection provenance must be validation-only"
        )

    heldout = _require_mapping(
        freeze.get("held_out_test_protocol"), name="model freeze held-out TEST protocol"
    )
    if heldout.get("runtime_or_model_selection_from_test") is not False:
        raise CrossingErrorAnalysisError("model freeze must prohibit TEST-driven selection")


def _validate_identity(
    identity: Mapping[str, Any],
    *,
    report: Any,
    fingerprint: Mapping[str, Any],
    records: Sequence[CrossingFrameRecord],
    protocol_identity: CrossingProtocolIdentity | None,
) -> tuple[float, str, Path]:
    expected_sequences = sorted({record.sequence_id for record in records})
    expected = {
        "schema_version": 1,
        "evaluation_kind": "frozen_held_out_test",
        "dataset_identifier": report.manifest.identifier,
        "dataset_fingerprint": dict(fingerprint),
        "evaluation_split": SplitName.TEST.value,
        "evaluated_frames": len(records),
        "evaluated_sequences": expected_sequences,
        "threshold_source": "frozen_checkpoint_metadata",
        "device": "cpu",
        "precision": "fp32",
        "bug_recheck": False,
        "bug_recheck_reason": None,
    }
    mismatches = [
        f"{key}: actual={identity.get(key)!r}, expected={value!r}"
        for key, value in expected.items()
        if identity.get(key) != value
    ]
    if (
        protocol_identity is not None
        and identity.get("pinned_protocol_identity") != protocol_identity.to_dict()
    ):
        mismatches.append("pinned_protocol_identity does not match the canonical protocol")
    if mismatches:
        raise CrossingErrorAnalysisError(
            "frozen evaluation identity mismatch; " + "; ".join(mismatches)
        )
    for key in ("model", "preprocessing"):
        if not isinstance(identity.get(key), dict) or not identity[key]:
            raise CrossingErrorAnalysisError(f"frozen evaluation identity is missing {key}")
    checkpoint_sha = identity.get("checkpoint_sha256")
    if not isinstance(checkpoint_sha, str) or len(checkpoint_sha) != 64:
        raise CrossingErrorAnalysisError("identity checkpoint_sha256 is invalid")
    receipt_value = identity.get("receipt_path")
    if not isinstance(receipt_value, str) or not receipt_value.strip():
        raise CrossingErrorAnalysisError("identity receipt_path is missing")
    threshold = _require_probability(identity.get("alert_threshold"), name="alert_threshold")
    return threshold, checkpoint_sha, Path(receipt_value).expanduser()


def _validate_rows(
    rows: Sequence[dict[str, Any]],
    records: Sequence[CrossingFrameRecord],
    *,
    threshold: float,
) -> list[ScoredFrame]:
    if len(rows) != len(records):
        raise CrossingErrorAnalysisError(
            f"raw prediction count {len(rows)} does not match frozen TEST inventory {len(records)}"
        )
    scored: list[ScoredFrame] = []
    for number, (row, record) in enumerate(zip(rows, records, strict=True), start=1):
        if set(row) != _ROW_FIELDS:
            missing = sorted(_ROW_FIELDS - set(row))
            extra = sorted(set(row) - _ROW_FIELDS)
            raise CrossingErrorAnalysisError(
                f"raw prediction row {number} schema mismatch; missing={missing}, extra={extra}"
            )
        label = _require_int(row["label"], name=f"row {number} label")
        frame_index = _require_int(row["frame_index"], name=f"row {number} frame_index")
        prediction = _require_int(row["prediction"], name=f"row {number} prediction")
        if label not in (0, 1) or prediction not in (0, 1):
            raise CrossingErrorAnalysisError(f"row {number} label/prediction must be 0 or 1")
        probability = _require_probability(row["probability"], name=f"row {number} probability")
        row_threshold = _require_probability(
            row["alert_threshold"], name=f"row {number} alert_threshold"
        )
        expected_fields = {
            "sequence_id": record.sequence_id,
            "frame_index": record.frame_index,
            "source_frame": record.path.name,
            "source_category": record.source_category.value,
            "split": SplitName.TEST.value,
            "label": record.label,
            "ground_truth_state": _state(record.label),
            "prediction": int(probability >= threshold),
            "predicted_state": _state(int(probability >= threshold)),
            "correct": int(probability >= threshold) == record.label,
            "threshold_source": "frozen_checkpoint_metadata",
        }
        mismatches = [key for key, expected in expected_fields.items() if row.get(key) != expected]
        if mismatches or row_threshold != threshold:
            details = mismatches + (["alert_threshold"] if row_threshold != threshold else [])
            raise CrossingErrorAnalysisError(
                f"raw prediction row {number} violates frozen identity: {', '.join(details)}"
            )
        if not isinstance(row["correct"], bool):
            raise CrossingErrorAnalysisError(f"row {number} correct must be a boolean")
        scored.append(
            ScoredFrame(
                sequence_id=record.sequence_id,
                frame_index=frame_index,
                label=label,
                probability=probability,
                source_category=record.source_category.value,
            )
        )
    return scored


def _distribution(frames: Sequence[ScoredFrame], threshold: float) -> dict[str, Any]:
    probabilities = [frame.probability for frame in frames]
    confidences = [
        frame.probability if frame.label else 1.0 - frame.probability for frame in frames
    ]
    bins = ((0.0, 0.01), (0.01, 0.1), (0.1, 0.5), (0.5, 0.9), (0.9, 0.99), (0.99, 1.0))
    return {
        "count": len(frames),
        "prediction_counts": {
            "CLEAR": sum(frame.probability < threshold for frame in frames),
            "CROSSING_ALERT": sum(frame.probability >= threshold for frame in frames),
        },
        "crossing_probability_quantiles": {
            f"p{quantile:02d}": percentile(probabilities, quantile) for quantile in _QUANTILES
        },
        "true_class_confidence_quantiles": {
            f"p{quantile:02d}": percentile(confidences, quantile) for quantile in _QUANTILES
        },
        "crossing_probability_bins": [
            {
                "lower": lower,
                "upper": upper,
                "upper_inclusive": upper == 1.0,
                "count": sum(
                    lower <= value <= upper if upper == 1.0 else lower <= value < upper
                    for value in probabilities
                ),
            }
            for lower, upper in bins
        ],
    }


def _probability_distributions(scored: Sequence[ScoredFrame], threshold: float) -> dict[str, Any]:
    def label_groups(values: Sequence[ScoredFrame]) -> dict[str, Any]:
        return {
            _state(label): _distribution(
                [frame for frame in values if frame.label == label], threshold
            )
            for label in (0, 1)
        }

    return {
        "semantics": "model score interpreted as P(CROSSING_ALERT); calibration is not claimed",
        "quantile_method": "linear interpolation between adjacent order statistics",
        "overall": _distribution(scored, threshold),
        "by_true_label": label_groups(scored),
        "by_source_category": {
            category.value: {
                "overall": _distribution(
                    [frame for frame in scored if frame.source_category == category.value],
                    threshold,
                ),
                "by_true_label": label_groups(
                    [frame for frame in scored if frame.source_category == category.value]
                ),
            }
            for category in SourceCategory
        },
    }


def _sequence_events(frames: Sequence[ScoredFrame]) -> list[tuple[int, int]]:
    events: list[tuple[int, int]] = []
    start: int | None = None
    previous: int | None = None
    for frame in sorted(frames, key=lambda item: item.frame_index):
        if frame.label:
            if start is None:
                start = frame.frame_index
            elif previous is not None and frame.frame_index != previous + 1:
                events.append((start, previous))
                start = frame.frame_index
            previous = frame.frame_index
        elif start is not None and previous is not None:
            events.append((start, previous))
            start = previous = None
    if start is not None and previous is not None:
        events.append((start, previous))
    return events


def _concentration_rows(
    errors: Sequence[ScoredFrame], total: int
) -> tuple[list[dict[str, Any]], dict[str, float | None]]:
    counts: dict[str, int] = defaultdict(int)
    for frame in errors:
        counts[frame.sequence_id] += 1
    rows = [
        {"sequence_id": key, "count": count, "share": count / total if total else None}
        for key, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:10]
    ]
    ordered = sorted(counts.values(), reverse=True)
    return rows, {
        f"top_{limit}_share": sum(ordered[:limit]) / total if total else None
        for limit in (1, 3, 5, 10)
    }


def _error_analysis(scored: Sequence[ScoredFrame], threshold: float) -> dict[str, Any]:
    false_positives = [
        frame for frame in scored if frame.label == 0 and frame.probability >= threshold
    ]
    false_negatives = [
        frame for frame in scored if frame.label == 1 and frame.probability < threshold
    ]
    fp_rows, fp_concentration = _concentration_rows(false_positives, len(false_positives))
    fn_rows, fn_concentration = _concentration_rows(false_negatives, len(false_negatives))
    combined: dict[str, dict[str, Any]] = {}
    for frames, kind in (
        (false_positives, "false_positives"),
        (false_negatives, "false_negatives"),
    ):
        for frame in frames:
            row = combined.setdefault(
                frame.sequence_id,
                {
                    "sequence_id": frame.sequence_id,
                    "source_category": frame.source_category,
                    "false_positives": 0,
                    "false_negatives": 0,
                },
            )
            row[kind] += 1
    total_errors = len(false_positives) + len(false_negatives)
    combined_rows = []
    for row in combined.values():
        value = dict(row)
        value["total_errors"] = value["false_positives"] + value["false_negatives"]
        value["share"] = value["total_errors"] / total_errors if total_errors else None
        combined_rows.append(value)
    combined_rows.sort(key=lambda row: (-row["total_errors"], row["sequence_id"]))
    combined_counts = [row["total_errors"] for row in combined_rows]
    return {
        "total_error_count": total_errors,
        "false_positive_count": len(false_positives),
        "false_negative_count": len(false_negatives),
        "by_source_category": {
            category.value: {
                "false_positives": sum(
                    frame.source_category == category.value for frame in false_positives
                ),
                "false_negatives": sum(
                    frame.source_category == category.value for frame in false_negatives
                ),
            }
            for category in SourceCategory
        },
        "false_positives_by_sequence": fp_rows,
        "false_negatives_by_sequence": fn_rows,
        "false_positive_concentration": fp_concentration,
        "false_negative_concentration": fn_concentration,
        "all_errors_by_sequence": combined_rows[:10],
        "all_error_concentration": {
            f"top_{limit}_share": sum(combined_counts[:limit]) / total_errors
            if total_errors
            else None
            for limit in (1, 3, 5, 10)
        },
    }


def _shortcut_diagnostic(scored: Sequence[ScoredFrame], threshold: float) -> dict[str, Any]:
    by_sequence: dict[str, list[ScoredFrame]] = defaultdict(list)
    for frame in scored:
        by_sequence[frame.sequence_id].append(frame)
    groups: dict[str, list[ScoredFrame]] = {"mixed": [], "all_clear": []}
    sequence_counts = {"mixed": 0, "all_clear": 0}
    for frames in by_sequence.values():
        labels = {frame.label for frame in frames}
        group = "mixed" if labels == {0, 1} else "all_clear" if labels == {0} else None
        if group is not None:
            sequence_counts[group] += 1
            groups[group].extend(frame for frame in frames if frame.label == 0)

    def summarize(values: Sequence[ScoredFrame]) -> dict[str, Any]:
        false_alerts = sum(frame.probability >= threshold for frame in values)
        return {
            "clear_frames": len(values),
            "false_positives": false_alerts,
            "false_positive_rate": false_alerts / len(values) if values else None,
        }

    mixed = summarize(groups["mixed"])
    all_clear = summarize(groups["all_clear"])
    total_fp = mixed["false_positives"] + all_clear["false_positives"]
    denominator = all_clear["false_positive_rate"]
    ratio = (
        mixed["false_positive_rate"] / denominator
        if mixed["false_positive_rate"] is not None and denominator not in (None, 0.0)
        else None
    )
    return {
        "name": "mixed_sequence_clear_frame_false_alert_concentration",
        "sequence_counts": sequence_counts,
        "mixed_sequences": mixed,
        "all_clear_sequences": all_clear,
        "mixed_to_all_clear_false_positive_rate_ratio": ratio,
        "false_positive_share_from_mixed_sequences": (
            mixed["false_positives"] / total_fp if total_fp else None
        ),
        "interpretation": (
            "A difference is a descriptive shortcut warning, not causal proof; sequence context, "
            "scene composition, and true boundary ambiguity are confounded."
        ),
    }


def _boundary_analysis(scored: Sequence[ScoredFrame], threshold: float) -> dict[str, Any]:
    by_sequence: dict[str, list[ScoredFrame]] = defaultdict(list)
    for frame in scored:
        by_sequence[frame.sequence_id].append(frame)
    fp_distances: list[int] = []
    fp_without_event = 0
    fn_edge_distances: list[int] = []
    for frames in by_sequence.values():
        events = _sequence_events(frames)
        endpoints = [endpoint for event in events for endpoint in event]
        for frame in frames:
            if frame.label == 0 and frame.probability >= threshold:
                if endpoints:
                    fp_distances.append(min(abs(frame.frame_index - value) for value in endpoints))
                else:
                    fp_without_event += 1
            elif frame.label == 1 and frame.probability < threshold:
                event = next(
                    ((start, end) for start, end in events if start <= frame.frame_index <= end),
                    None,
                )
                if event is not None:
                    fn_edge_distances.append(
                        min(frame.frame_index - event[0], event[1] - frame.frame_index)
                    )
    return {
        "definition": (
            "Frame distance to the nearest inclusive true-event boundary in the same sequence; "
            "no temporal causality or future-aware decision rule is implied."
        ),
        "windows_frames": list(_BOUNDARY_WINDOWS),
        "false_positives_within_boundary": {
            str(window): sum(distance <= window for distance in fp_distances)
            for window in _BOUNDARY_WINDOWS
        },
        "false_positives_with_positive_event": len(fp_distances),
        "false_positives_without_positive_event": fp_without_event,
        "false_positive_distance_quantiles_frames": {
            "p50": percentile(fp_distances, 50),
            "p95": percentile(fp_distances, 95),
        },
        "false_negatives_within_event_edge": {
            str(window): sum(distance <= window for distance in fn_edge_distances)
            for window in _BOUNDARY_WINDOWS
        },
    }


def _example(frame: ScoredFrame, *, threshold: float) -> dict[str, Any]:
    return {
        "sequence_id": frame.sequence_id,
        "frame_index": frame.frame_index,
        "source_category": frame.source_category,
        "label": frame.label,
        "probability": frame.probability,
        "prediction": int(frame.probability >= threshold),
        "decision_margin": abs(frame.probability - threshold),
    }


def _hardest_examples(scored: Sequence[ScoredFrame], threshold: float) -> dict[str, Any]:
    false_positives = sorted(
        (frame for frame in scored if frame.label == 0 and frame.probability >= threshold),
        key=lambda frame: (-frame.probability, frame.sequence_id, frame.frame_index),
    )
    false_negatives = sorted(
        (frame for frame in scored if frame.label == 1 and frame.probability < threshold),
        key=lambda frame: (frame.probability, frame.sequence_id, frame.frame_index),
    )

    def distinct(values: Sequence[ScoredFrame]) -> list[dict[str, Any]]:
        seen: set[str] = set()
        selected: list[dict[str, Any]] = []
        for frame in values:
            if frame.sequence_id in seen:
                continue
            seen.add(frame.sequence_id)
            selected.append(_example(frame, threshold=threshold))
            if len(selected) == 5:
                break
        return selected

    return {
        "selection_rule": (
            "At most one frame per sequence; highest P(CROSSING_ALERT) false positives and "
            "lowest P(CROSSING_ALERT) false negatives, with stable identity tie-breaks."
        ),
        "highest_probability_false_positives": distinct(false_positives),
        "lowest_probability_false_negatives": distinct(false_negatives),
    }


def _coverage_replay_candidate(scored: Sequence[ScoredFrame], threshold: float) -> dict[str, Any]:
    by_sequence: dict[str, list[ScoredFrame]] = defaultdict(list)
    for frame in scored:
        by_sequence[frame.sequence_id].append(frame)
    candidates: list[tuple[int, int, int, str, list[ScoredFrame]]] = []
    for sequence_id, frames in by_sequence.items():
        truth = {frame.label for frame in frames}
        predictions = {int(frame.probability >= threshold) for frame in frames}
        tier = 0 if truth == {0, 1} and predictions == {0, 1} else 1 if truth == {0, 1} else 2
        balance = min(
            sum(frame.label == 0 for frame in frames),
            sum(frame.label == 1 for frame in frames),
        )
        candidates.append((tier, -balance, -len(frames), sequence_id, frames))
    if not candidates:
        return {"sequence_id": None, "reason": "frozen TEST split contains no sequence"}
    tier, _, _, sequence_id, frames = min(candidates)
    confusion = frame_metrics(frames, threshold)["confusion_matrix"]
    return {
        "sequence_id": sequence_id,
        "source_category": frames[0].source_category,
        "frame_count": len(frames),
        "true_CLEAR_frames": sum(frame.label == 0 for frame in frames),
        "true_CROSSING_ALERT_frames": sum(frame.label == 1 for frame in frames),
        "prediction_counts": {
            "CLEAR": sum(frame.probability < threshold for frame in frames),
            "CROSSING_ALERT": sum(frame.probability >= threshold for frame in frames),
        },
        "confusion_matrix": confusion,
        "selection_tier": tier,
        "selection_rule": (
            "Prefer sequences containing both true and predicted classes, then both true classes; "
            "maximize true-label balance and length, then use lexical sequence ID. Error rate, "
            "latency, backend, and runtime are not selection inputs."
        ),
        "presentation_only": True,
        "selection_uses_error_rate": False,
        "selection_uses_runtime_evidence": False,
    }


def _count_summary(scored: Sequence[ScoredFrame], threshold: float) -> dict[str, Any]:
    overall = frame_metrics(scored, threshold)
    return {
        "truth": {
            "CLEAR": sum(frame.label == 0 for frame in scored),
            "CROSSING_ALERT": sum(frame.label == 1 for frame in scored),
        },
        "predictions": {
            "CLEAR": sum(frame.probability < threshold for frame in scored),
            "CROSSING_ALERT": sum(frame.probability >= threshold for frame in scored),
        },
        "confusion_matrix": overall["confusion_matrix"],
        "by_source_category": {
            category.value: frame_metrics(
                [frame for frame in scored if frame.source_category == category.value], threshold
            )["confusion_matrix"]
            for category in SourceCategory
        },
    }


def _source_hashes(paths: Mapping[str, Path]) -> dict[str, Any]:
    return {
        name: {"filename": path.name, **_sha256_file(path)} for name, path in sorted(paths.items())
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _markdown(report: Mapping[str, Any]) -> str:
    counts = report["counts"]
    confusion = counts["confusion_matrix"]
    errors = report["error_concentration"]
    replay = report["coverage_replay_candidate"]
    distributions = report["probability_distributions"]
    shortcut = report["shortcut_diagnostic"]
    boundary = report["boundary_distance"]
    lines = [
        "# Guardian Angel — Frozen TEST Error and Confidence Audit",
        "",
        "> Post-freeze descriptive evidence only. This report performed no inference, "
        "threshold tuning, relabeling, model selection, or runtime selection.",
        "",
        "## Scope and identity",
        "",
        f"- Dataset: `{report['identity']['dataset_identifier']}`",
        f"- Dataset fingerprint: `{report['identity']['dataset_fingerprint_sha256']}`",
        f"- Evaluation receipt: `{report['identity']['receipt_identity_sha256']}`",
        f"- Evaluated TEST frames: {report['identity']['evaluated_frames']}",
        f"- Frozen alert threshold: {report['identity']['alert_threshold']}",
        "",
        "## Counts",
        "",
        "| TP | FP | TN | FN |",
        "|---:|---:|---:|---:|",
        (
            f"| {confusion['true_positive']} | {confusion['false_positive']} | "
            f"{confusion['true_negative']} | {confusion['false_negative']} |"
        ),
        "",
        "| Category | False positives | False negatives |",
        "|---|---:|---:|",
    ]
    for category, row in errors["by_source_category"].items():
        lines.append(f"| {category} | {row['false_positives']} | {row['false_negatives']} |")
    distribution_rows = [
        ("all / CLEAR", distributions["by_true_label"]["CLEAR"]),
        ("all / CROSSING_ALERT", distributions["by_true_label"]["CROSSING_ALERT"]),
    ]
    for category in ("standard", "adverse_weather"):
        by_label = distributions["by_source_category"][category]["by_true_label"]
        distribution_rows.extend(
            (
                (f"{category} / CLEAR", by_label["CLEAR"]),
                (f"{category} / CROSSING_ALERT", by_label["CROSSING_ALERT"]),
            )
        )
    lines.extend(
        [
            "",
            "## Frozen crossing-score distributions",
            "",
            "Scores are model outputs interpreted as P(CROSSING_ALERT); calibration is not "
            "claimed.",
            "",
            "| Group / true label | Frames | p05 | p25 | p50 | p75 | p95 | p99 | "
            "Predicted alerts |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for label, distribution in distribution_rows:
        quantiles = distribution["crossing_probability_quantiles"]
        lines.append(
            f"| {label} | {distribution['count']} | {_fmt(quantiles['p05'])} | "
            f"{_fmt(quantiles['p25'])} | {_fmt(quantiles['p50'])} | "
            f"{_fmt(quantiles['p75'])} | {_fmt(quantiles['p95'])} | "
            f"{_fmt(quantiles['p99'])} | "
            f"{distribution['prediction_counts']['CROSSING_ALERT']} |"
        )
    lines.extend(
        [
            "",
            "## Error concentration",
            "",
            f"Total errors: {errors['total_error_count']}. Sequence shares for the top "
            "1/3/5/10 sequences are "
            + "/".join(
                _fmt(errors["all_error_concentration"][f"top_{limit}_share"])
                for limit in (1, 3, 5, 10)
            )
            + ". Frames are correlated within sequences; these are descriptive counts, not "
            "independent trials.",
            "",
            "| Sequence | Category | FP | FN | Total | Share |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in errors["all_errors_by_sequence"]:
        lines.append(
            f"| `{row['sequence_id']}` | {row['source_category']} | "
            f"{row['false_positives']} | {row['false_negatives']} | "
            f"{row['total_errors']} | {_fmt(row['share'])} |"
        )
    lines.extend(
        [
            "",
            "## Shortcut and boundary diagnostics",
            "",
            f"CLEAR-frame false-positive rate in mixed sequences is "
            f"{_fmt(shortcut['mixed_sequences']['false_positive_rate'])}, versus "
            f"{_fmt(shortcut['all_clear_sequences']['false_positive_rate'])} in all-CLEAR "
            f"sequences (ratio {_fmt(shortcut['mixed_to_all_clear_false_positive_rate_ratio'])}x). "
            "Mixed sequences contain "
            f"{_fmt(shortcut['false_positive_share_from_mixed_sequences'])} "
            "of all false positives.",
            "",
            shortcut["interpretation"],
            "",
            f"Of {boundary['false_positives_with_positive_event']} false positives in sequences "
            f"with a crossing event, {boundary['false_positives_within_boundary']['30']} are "
            "within 30 frames and "
            f"{boundary['false_positives_within_boundary']['120']} are within 120 frames of a "
            "true-event boundary. "
            f"{boundary['false_positives_without_positive_event']} false positives occur in "
            "sequences without a positive event.",
            "",
            boundary["definition"],
            "",
            "## Hardest distinct-sequence examples",
            "",
            "| Error | Sequence | Frame | Category | P(CROSSING_ALERT) | Threshold margin |",
            "|---|---|---:|---|---:|---:|",
        ]
    )
    for error_name, key in (
        ("FP", "highest_probability_false_positives"),
        ("FN", "lowest_probability_false_negatives"),
    ):
        for row in report["hardest_distinct_sequence_examples"][key]:
            lines.append(
                f"| {error_name} | `{row['sequence_id']}` | {row['frame_index']} | "
                f"{row['source_category']} | {_fmt(row['probability'])} | "
                f"{_fmt(row['decision_margin'])} |"
            )
    lines.extend(
        [
            "",
            "## Coverage-only replay candidate",
            "",
            f"- Sequence: `{replay.get('sequence_id')}`",
            f"- Category / frames: `{replay.get('source_category')}` / {replay.get('frame_count')}",
            f"- Truth: CLEAR={replay.get('true_CLEAR_frames')}, "
            f"CROSSING_ALERT={replay.get('true_CROSSING_ALERT_frames')}",
            f"- Confusion: {replay.get('confusion_matrix')}",
            f"- Rule: {replay.get('selection_rule', replay.get('reason'))}",
            "",
            "## Caveats",
            "",
        ]
    )
    lines.extend(f"- {caveat}" for caveat in report["caveats"])
    lines.extend(
        [
            "",
            "The machine-readable JSON contains quantiles, fixed probability bins, error "
            "concentration, boundary counts, distinct-sequence examples, and source hashes.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_text_fsync(path: Path, text: str) -> None:
    with path.open("x", encoding="utf-8") as output:
        output.write(text)
        output.flush()
        os.fsync(output.fileno())


def _is_within(path: Path, directory: Path) -> bool:
    return path == directory or directory in path.parents


def _reject_protected_output(output: Path, protected: Mapping[str, Path]) -> None:
    for purpose, root in protected.items():
        resolved = root.expanduser().resolve()
        if _is_within(output, resolved):
            raise CrossingErrorAnalysisError(
                f"error-analysis output must not be inside protected {purpose}: {resolved}"
            )


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _rename_directory_noreplace(source: Path, destination: Path) -> None:
    """Atomically publish a directory without replacing an existing path.

    Guardian Angel's supported evidence hosts are macOS and Linux. Both expose a kernel-level
    no-replace rename operation; failing closed on any other platform is safer than emulating it
    with a check-then-rename race.
    """

    libc = ctypes.CDLL(None, use_errno=True)
    source_bytes = os.fsencode(source)
    destination_bytes = os.fsencode(destination)
    if sys.platform == "darwin":
        at_fdcwd = -2
        rename = libc.renameatx_np
        rename.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        rename.restype = ctypes.c_int
        result = rename(at_fdcwd, source_bytes, at_fdcwd, destination_bytes, 0x00000004)
    elif sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        at_fdcwd = -100
        rename = libc.renameat2
        rename.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        rename.restype = ctypes.c_int
        result = rename(at_fdcwd, source_bytes, at_fdcwd, destination_bytes, 0x00000001)
    else:
        raise CrossingErrorAnalysisError(
            "atomic no-replace directory publication requires macOS renameatx_np or Linux renameat2"
        )
    if result == 0:
        return
    error = ctypes.get_errno()
    if error in {errno.EEXIST, errno.ENOTEMPTY}:
        raise FileExistsError(f"refusing to overwrite crossing error analysis: {destination}")
    raise OSError(error, os.strerror(error), destination)


def generate_crossing_error_analysis(
    *,
    frozen_evaluation: str | Path,
    manifest: str | Path,
    split: str | Path,
    fingerprint: str | Path,
    model_freeze: str | Path = "models/crossing-v1-baseline.json",
    output_directory: str | Path = "reports/crossing_error_analysis",
    protocol_identity: CrossingProtocolIdentity | None = CANONICAL_CROSSING_V1_PROTOCOL,
) -> CrossingErrorAnalysisResult:
    """Validate and describe frozen TEST predictions without running or selecting a model."""

    requested_output = Path(output_directory).expanduser()
    if os.path.lexists(requested_output):
        raise FileExistsError(f"refusing to overwrite crossing error analysis: {requested_output}")
    output = requested_output.resolve()
    json_path = output / "report.json"
    markdown_path = output / "report.md"

    evaluation = Path(frozen_evaluation).expanduser()
    if evaluation.is_symlink() or not evaluation.is_dir():
        raise CrossingErrorAnalysisError(
            f"frozen evaluation must be a regular directory: {evaluation}"
        )
    evaluation = evaluation.resolve()
    manifest_path = Path(manifest).expanduser().resolve()
    split_path = Path(split).expanduser().resolve()
    fingerprint_path = Path(fingerprint).expanduser().resolve()
    model_freeze_path = Path(model_freeze).expanduser().resolve()
    _reject_protected_output(
        output,
        {
            "crossing evidence root": evaluation.parent,
            "dataset metadata": manifest_path.parent,
            "split and receipt registry": split_path.parent,
            "fingerprint evidence": fingerprint_path.parent,
            "model freeze": model_freeze_path.parent,
        },
    )
    # Strict parsing is a preflight for the shared dataset loaders, which perform their own
    # semantic validation but intentionally use the standard JSON decoder.
    _read_json_object(manifest_path, purpose="crossing manifest")
    _read_json_object(split_path, purpose="crossing split")
    report = validate_crossing_dataset(manifest_path, split_path, decode_images=False)
    all_records = tuple(iter_frame_records(report))
    records = tuple(record for record in all_records if record.split is SplitName.TEST)
    if not records:
        raise CrossingErrorAnalysisError("frozen TEST split contains no frames")
    _reject_protected_output(
        output,
        {
            f"source sequence {sequence_id}": directory
            for sequence_id, directory in sorted(
                {record.sequence_id: record.path.parent for record in all_records}.items()
            )
        },
    )
    identity_path = evaluation / "identity.json"
    quality_path = evaluation / "quality.json"
    raw_path = evaluation / "raw_predictions.jsonl"
    events_path = evaluation / "events.jsonl"
    environment_path = evaluation / "environment.json"
    summary_path = evaluation / "summary.csv"
    supplied_fingerprint, supplied_fingerprint_snapshot = _read_json_object_snapshot(
        fingerprint_path, purpose="dataset fingerprint"
    )
    model_freeze_value, model_freeze_snapshot = _read_json_object_snapshot(
        model_freeze_path, purpose="model freeze"
    )
    identity = _read_json_object(identity_path, purpose="frozen evaluation identity")
    quality = _read_json_object(quality_path, purpose="frozen evaluation quality")
    threshold, checkpoint_sha, receipt_path = _validate_identity(
        identity,
        report=report,
        fingerprint=supplied_fingerprint,
        records=records,
        protocol_identity=protocol_identity,
    )
    _read_json_object(receipt_path, purpose="frozen TEST receipt")
    try:
        receipt = validate_completed_frozen_test_receipt(
            report,
            supplied_fingerprint,
            checkpoint_sha,
            receipt_path,
            protocol_identity=protocol_identity,
        )
    except (OSError, ValueError) as exc:
        raise CrossingErrorAnalysisError(
            f"invalid frozen TEST receipt or attested evidence: {exc}"
        ) from exc
    if receipt.get("bug_recheck") is not False or receipt.get("bug_recheck_reason") is not None:
        raise CrossingErrorAnalysisError(
            "canonical error analysis requires the primary frozen TEST receipt, not a bug recheck"
        )
    if Path(str(receipt.get("primary_receipt"))).expanduser().resolve() != receipt_path.resolve():
        raise CrossingErrorAnalysisError(
            "canonical error analysis receipt path does not match its primary receipt"
        )
    if Path(receipt["output_directory"]).expanduser().resolve() != evaluation:
        raise CrossingErrorAnalysisError(
            "frozen receipt output directory does not match --frozen-evaluation"
        )
    if receipt.get("quality_gate_passed") is not True:
        raise CrossingErrorAnalysisError("frozen TEST receipt quality gate must be true")
    stored_quality_gate = quality.get("quality_gate")
    if not isinstance(stored_quality_gate, dict) or stored_quality_gate.get("passed") is not True:
        raise CrossingErrorAnalysisError("stored frozen TEST quality gate must be true")
    _validate_model_freeze(
        model_freeze_value,
        identity=identity,
        fingerprint=supplied_fingerprint,
        dataset_identifier=report.manifest.identifier,
        threshold=threshold,
        checkpoint_sha=checkpoint_sha,
    )

    # Only a completed, quality-passing receipt may authorize opening all source frame bytes.
    actual_fingerprint = compute_crossing_fingerprint(report)
    if supplied_fingerprint != actual_fingerprint:
        raise CrossingErrorAnalysisError(
            "supplied fingerprint does not match the validated manifest, split, and frame bytes"
        )
    if protocol_identity is not None:
        enforce_crossing_protocol_identity(report, actual_fingerprint, protocol_identity)

    rows = _read_jsonl(raw_path, purpose="raw frozen TEST predictions")
    scored = _validate_rows(rows, records, threshold=threshold)
    recomputed_quality, recomputed_events = _recomputed_quality(
        scored, threshold, nominal_fps=report.manifest.nominal_fps
    )
    if recomputed_quality.get("quality_gate", {}).get("passed") is not True:
        raise CrossingErrorAnalysisError("recomputed frozen TEST quality gate must be true")
    if _canonical(quality) != _canonical(recomputed_quality):
        raise CrossingErrorAnalysisError(
            "quality.json does not exactly match metrics recomputed from raw frozen predictions"
        )
    stored_events = _read_jsonl(events_path, purpose="frozen TEST event evidence")
    categories = {record.sequence_id: record.source_category.value for record in records}
    expected_events = [
        {
            "split": SplitName.TEST.value,
            "source_category": categories[event["sequence_id"]],
            "alert_threshold": threshold,
            "threshold_source": "frozen_checkpoint_metadata",
            **event,
        }
        for event in recomputed_events
    ]
    if _canonical(stored_events) != _canonical(expected_events):
        raise CrossingErrorAnalysisError(
            "events.jsonl does not exactly match events recomputed from raw frozen predictions"
        )

    sources = {
        "manifest": manifest_path,
        "split": split_path,
        "fingerprint": fingerprint_path,
        "model_freeze": model_freeze_path,
        "identity": identity_path,
        "quality": quality_path,
        "raw_predictions": raw_path,
        "events": events_path,
        "environment": environment_path,
        "summary": summary_path,
        "receipt": receipt_path.expanduser().resolve(),
    }
    source_hashes = _source_hashes(sources)
    if source_hashes["fingerprint"] != supplied_fingerprint_snapshot:
        raise CrossingErrorAnalysisError("supplied fingerprint changed during error analysis")
    if source_hashes["model_freeze"] != model_freeze_snapshot:
        raise CrossingErrorAnalysisError("model freeze changed during error analysis")
    result: dict[str, Any] = {
        "schema_version": 1,
        "analysis_kind": "crossing_frozen_test_error_confidence_audit",
        "scope": {
            "evaluation_split": "test",
            "post_freeze_descriptive_analysis": True,
            "inference_performed": False,
            "threshold_tuning_performed": False,
            "relabeling_performed": False,
            "model_selection_performed": False,
            "runtime_selection_performed": False,
            "performance_claims_supported": False,
        },
        "identity": {
            "dataset_identifier": report.manifest.identifier,
            "dataset_fingerprint_sha256": actual_fingerprint["digest"],
            "split_sha256": actual_fingerprint["split_sha256"],
            "receipt_identity_sha256": identity["receipt_identity_sha256"],
            "checkpoint_sha256": checkpoint_sha,
            "alert_threshold": threshold,
            "threshold_source": "frozen_checkpoint_metadata",
            "evaluated_frames": len(scored),
            "evaluated_sequences": len({frame.sequence_id for frame in scored}),
            "bug_recheck": False,
            "bug_recheck_reason": None,
        },
        "source_evidence": source_hashes,
        "counts": _count_summary(scored, threshold),
        "probability_distributions": _probability_distributions(scored, threshold),
        "error_concentration": _error_analysis(scored, threshold),
        "shortcut_diagnostic": _shortcut_diagnostic(scored, threshold),
        "boundary_distance": _boundary_analysis(scored, threshold),
        "hardest_distinct_sequence_examples": _hardest_examples(scored, threshold),
        "coverage_replay_candidate": _coverage_replay_candidate(scored, threshold),
        "caveats": [
            (
                "This is a post-freeze descriptive TEST audit; it must not select or tune a "
                "model, threshold, preprocessing recipe, backend, thread setting, or runtime."
            ),
            (
                "The emitted scores are model probabilities, not demonstrated calibrated "
                "confidence or physical-world risk estimates."
            ),
            (
                "Filename labels describe the present frame only; no future crossing intent, "
                "distance, trajectory, or braking action is inferred."
            ),
            (
                "Sequence concentration and boundary proximity are correlational diagnostics "
                "and do not establish causal shortcuts or annotation error."
            ),
            (
                "The coverage replay candidate is presentation-only and uses coverage and stable "
                "identity, never error rate or runtime evidence."
            ),
            (
                "This audit contains no latency measurements and supports no performance or "
                "safety-certification claim."
            ),
        ],
    }
    json_text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    markdown_text = _markdown(result)
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_descriptor = os.open(output.parent, os.O_RDONLY)
    staging: Path | None = None
    try:
        try:
            fcntl.flock(lock_descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise FileExistsError(
                f"crossing error-analysis publication is already in progress: {output.parent}"
            ) from exc
        if os.path.lexists(output):
            raise FileExistsError(f"refusing to overwrite crossing error analysis: {output}")
        staging = Path(
            tempfile.mkdtemp(prefix=f".{output.name}.", suffix=".staging", dir=output.parent)
        )
        _write_text_fsync(staging / "report.json", json_text)
        _write_text_fsync(staging / "report.md", markdown_text)
        _fsync_directory(staging)

        final_fingerprint = compute_crossing_fingerprint(report)
        if final_fingerprint != actual_fingerprint:
            raise CrossingErrorAnalysisError("dataset changed during error analysis")
        final_supplied_fingerprint = _read_json_object(
            fingerprint_path, purpose="dataset fingerprint"
        )
        if final_supplied_fingerprint != final_fingerprint:
            raise CrossingErrorAnalysisError("supplied fingerprint changed during error analysis")
        final_model_freeze = _read_json_object(model_freeze_path, purpose="model freeze")
        _validate_model_freeze(
            final_model_freeze,
            identity=identity,
            fingerprint=final_fingerprint,
            dataset_identifier=report.manifest.identifier,
            threshold=threshold,
            checkpoint_sha=checkpoint_sha,
        )
        try:
            _read_json_object(receipt_path, purpose="frozen TEST receipt")
            final_receipt = validate_completed_frozen_test_receipt(
                report,
                actual_fingerprint,
                checkpoint_sha,
                receipt_path,
                protocol_identity=protocol_identity,
            )
        except (OSError, ValueError) as exc:
            raise CrossingErrorAnalysisError(
                f"frozen TEST receipt or attested evidence changed during error analysis: {exc}"
            ) from exc
        if _canonical(final_receipt) != _canonical(receipt):
            raise CrossingErrorAnalysisError("frozen TEST receipt changed during error analysis")
        if _source_hashes(sources) != source_hashes:
            raise CrossingErrorAnalysisError("frozen source evidence changed during error analysis")
        if os.path.lexists(output):
            raise FileExistsError(f"refusing to overwrite crossing error analysis: {output}")
        _rename_directory_noreplace(staging, output)
        staging = None
        _fsync_directory(output.parent)
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
        fcntl.flock(lock_descriptor, fcntl.LOCK_UN)
        os.close(lock_descriptor)
    return CrossingErrorAnalysisResult(result, json_path, markdown_path)
