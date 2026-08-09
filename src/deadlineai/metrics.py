"""Aggregate calculations over preserved raw benchmark records."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any


def percentile(values: Sequence[float | int], percentile_value: float) -> float | None:
    """Return a linearly interpolated percentile, or None for no observations."""
    if not 0.0 <= percentile_value <= 100.0:
        raise ValueError("percentile must be between 0 and 100")
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    rank = (len(ordered) - 1) * percentile_value / 100.0
    lower_index = int(rank)
    upper_index = min(lower_index + 1, len(ordered) - 1)
    fraction = rank - lower_index
    return ordered[lower_index] + (ordered[upper_index] - ordered[lower_index]) * fraction


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _latency_summary(records: Sequence[dict[str, Any]], field: str) -> dict[str, float | None]:
    values_ms = [float(record[field]) / 1_000_000.0 for record in records]
    return {
        "p50_ms": percentile(values_ms, 50),
        "p95_ms": percentile(values_ms, 95),
        "p99_ms": percentile(values_ms, 99),
        "mean_ms": sum(values_ms) / len(values_ms) if values_ms else None,
        "min_ms": min(values_ms) if values_ms else None,
        "max_ms": max(values_ms) if values_ms else None,
    }


def _optional_latency_summary(
    records: Sequence[dict[str, Any]], field: str
) -> dict[str, float | None]:
    return _latency_summary([record for record in records if record.get(field) is not None], field)


def calculate_summary(
    frame_records: Iterable[dict[str, Any]],
    event_records: Iterable[dict[str, Any]],
    *,
    deadline_ms: float,
    elapsed_s: float,
    peak_rss_bytes: int | None,
    person_iou_threshold: float = 0.5,
    report_deadlines_ms: Sequence[float] = (50.0, 100.0, 150.0, 200.0),
) -> dict[str, Any]:
    if deadline_ms <= 0 or any(
        isinstance(value, bool) or float(value) <= 0 for value in report_deadlines_ms
    ):
        raise ValueError("deadline thresholds must be positive")
    frames = list(frame_records)
    events = list(event_records)
    evaluated = len(frames)
    violations = sum(bool(frame["deadline_violated"]) for frame in frames)
    hazard_frames = [frame for frame in frames if frame.get("hazard_frame") is True]
    hazard_violations = sum(bool(frame["deadline_violated"]) for frame in hazard_frames)
    brake_frames = [frame for frame in frames if frame.get("expected_action") == "BRAKE"]
    brake_violations = sum(bool(frame["deadline_violated"]) for frame in brake_frames)

    detection_frames = [frame for frame in frames if frame.get("person_present") is not None]
    true_positive = sum(
        frame["person_present"] is True and frame["person_detection_matched"] is True
        for frame in detection_frames
    )
    false_positive = sum(
        frame["person_detected"] is True
        and (frame["person_present"] is False or frame["person_detection_matched"] is False)
        for frame in detection_frames
    )
    false_negative = sum(
        frame["person_present"] is True and frame["person_detection_matched"] is False
        for frame in detection_frames
    )

    decision_frames = [frame for frame in frames if frame.get("expected_action") is not None]
    decision_correct = sum(frame["action"] == frame["expected_action"] for frame in decision_frames)
    false_brakes = sum(
        frame["action"] == "BRAKE" and frame["expected_action"] != "BRAKE"
        for frame in decision_frames
    )
    expected_brakes = sum(frame["expected_action"] == "BRAKE" for frame in decision_frames)
    missed_brakes = sum(
        frame["expected_action"] == "BRAKE" and frame["action"] != "BRAKE"
        for frame in decision_frames
    )
    non_brake_frames = len(decision_frames) - expected_brakes
    configured_thresholds = sorted({float(deadline_ms), *map(float, report_deadlines_ms)})
    deadline_thresholds = []
    for threshold_ms in configured_thresholds:
        threshold_ns = threshold_ms * 1_000_000.0
        threshold_violations = sum(frame["total_ns"] > threshold_ns for frame in frames)
        threshold_hazard_violations = sum(
            frame["total_ns"] > threshold_ns for frame in hazard_frames
        )
        threshold_brake_violations = sum(frame["total_ns"] > threshold_ns for frame in brake_frames)
        deadline_thresholds.append(
            {
                "deadline_ms": threshold_ms,
                "violations": threshold_violations,
                "violation_percentage": (
                    100.0 * threshold_violations / evaluated if evaluated else None
                ),
                "hazard_frame_violations": threshold_hazard_violations,
                "brake_frame_violations": threshold_brake_violations,
            }
        )

    detected_events = sum(bool(event["detected"]) for event in events)
    detected_event_delays_frames = [
        int(event["detection_delay_frames"])
        for event in events
        if event.get("detection_delay_frames") is not None
    ]
    detected_event_delays_ms = [
        float(event["detection_delay_ms"])
        for event in events
        if event.get("detection_delay_ms") is not None
    ]
    total_pipeline_ns = sum(int(frame["total_ns"]) for frame in frames)
    action_distribution = {
        action: sum(frame.get("action") == action for frame in frames)
        for action in ("CLEAR", "WARN", "BRAKE")
    }

    return {
        "schema_version": 1,
        "performance": {
            "preprocessing_latency": _latency_summary(frames, "preprocessing_ns"),
            "inference_latency": _latency_summary(frames, "inference_ns"),
            "decision_latency": _latency_summary(frames, "decision_ns"),
            "end_to_end_latency": _latency_summary(frames, "total_ns"),
            "decode_latency_informational": _optional_latency_summary(frames, "decode_ns"),
            "pipeline_elapsed_s": total_pipeline_ns / 1_000_000_000.0,
            "throughput_fps": (
                evaluated * 1_000_000_000.0 / total_pipeline_ns if total_pipeline_ns > 0 else None
            ),
            "observed_wall_elapsed_s": elapsed_s,
            "observed_wall_throughput_fps": evaluated / elapsed_s if elapsed_s > 0 else None,
            "peak_process_rss_bytes": peak_rss_bytes,
        },
        "deadline": {
            "deadline_ms": deadline_ms,
            "evaluated_frames": evaluated,
            "violations": violations,
            "violation_rate": _rate(violations, evaluated),
            "violation_percentage": (100.0 * violations / evaluated if evaluated else None),
            "hazard_frames": len(hazard_frames),
            "hazard_frame_violations": hazard_violations,
            "hazard_frame_violation_rate": _rate(hazard_violations, len(hazard_frames)),
            "brake_frames": len(brake_frames),
            "brake_frame_violations": brake_violations,
            "brake_frame_violation_rate": _rate(brake_violations, len(brake_frames)),
            "thresholds": deadline_thresholds,
        },
        "quality": {
            "person_detection": {
                "evaluated_frames": len(detection_frames),
                "true_positive": true_positive,
                "false_positive": false_positive,
                "false_negative": false_negative,
                "precision": _rate(true_positive, true_positive + false_positive),
                "recall": _rate(true_positive, true_positive + false_negative),
            },
            "decisions": {
                "evaluated_frames": len(decision_frames),
                "correct": decision_correct,
                "accuracy": _rate(decision_correct, len(decision_frames)),
                "false_brake_count": false_brakes,
                "false_brake_rate": _rate(false_brakes, non_brake_frames),
                "missed_brake_count": missed_brakes,
                "missed_brake_rate": _rate(missed_brakes, expected_brakes),
                "prediction_distribution": action_distribution,
            },
            "hazard_events": {
                "evaluated_events": len(events),
                "detected_events": detected_events,
                "recall": _rate(detected_events, len(events)),
                "detection_delay_frames": {
                    "p50": percentile(detected_event_delays_frames, 50),
                    "p95": percentile(detected_event_delays_frames, 95),
                    "mean": (
                        sum(detected_event_delays_frames) / len(detected_event_delays_frames)
                        if detected_event_delays_frames
                        else None
                    ),
                },
                "detection_delay_ms": {
                    "p50": percentile(detected_event_delays_ms, 50),
                    "p95": percentile(detected_event_delays_ms, 95),
                    "mean": (
                        sum(detected_event_delays_ms) / len(detected_event_delays_ms)
                        if detected_event_delays_ms
                        else None
                    ),
                },
            },
        },
        "measurement_notes": {
            "percentile_method": "linear interpolation between adjacent ordered observations",
            "throughput_scope": (
                "sum of canonical decoded-RGB-to-decision pipeline timings; media decode excluded"
            ),
            "observed_wall_throughput_scope": (
                "measured media loop including decode and orchestration; model load and warmup "
                "excluded"
            ),
            "decode_latency_scope": "informational JPEG/video load and RGB decode outside pipeline",
            "peak_rss_scope": "maximum sampled process RSS after measured frames",
            "person_detection_matching": (
                "frame-level presence; when a ground-truth box exists, a detection needs IoU >= "
                f"{person_iou_threshold}"
            ),
            "null_metrics": (
                "not computable because required annotations were absent or denominator was zero"
            ),
        },
    }
