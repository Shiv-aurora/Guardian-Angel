"""Frame, event, and weather metrics for present-frame crossing classification."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from deadlineai.metrics import percentile


@dataclass(frozen=True, slots=True)
class ScoredFrame:
    sequence_id: str
    frame_index: int
    label: int
    probability: float
    source_category: str

    def __post_init__(self) -> None:
        if self.frame_index < 0:
            raise ValueError("frame_index must be nonnegative")
        if self.label not in (0, 1):
            raise ValueError("label must be 0 or 1")
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError("probability must be between 0 and 1")
        if not self.sequence_id or not self.source_category:
            raise ValueError("sequence_id and source_category must be nonempty")


def _safe_rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _confusion(frames: Sequence[ScoredFrame], threshold: float) -> dict[str, int]:
    true_positive = false_positive = true_negative = false_negative = 0
    for frame in frames:
        predicted = frame.probability >= threshold
        if frame.label == 1 and predicted:
            true_positive += 1
        elif frame.label == 0 and predicted:
            false_positive += 1
        elif frame.label == 0:
            true_negative += 1
        else:
            false_negative += 1
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
    }


def _auroc(frames: Sequence[ScoredFrame]) -> float | None:
    positives = sum(frame.label == 1 for frame in frames)
    negatives = len(frames) - positives
    if not positives or not negatives:
        return None
    ordered = sorted(frames, key=lambda frame: frame.probability)
    positive_rank_sum = 0.0
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end].probability == ordered[index].probability:
            end += 1
        average_rank = ((index + 1) + end) / 2.0
        positive_rank_sum += average_rank * sum(frame.label == 1 for frame in ordered[index:end])
        index = end
    return (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def _average_precision(frames: Sequence[ScoredFrame]) -> float | None:
    positives = sum(frame.label == 1 for frame in frames)
    if not positives:
        return None
    ordered = sorted(frames, key=lambda frame: frame.probability, reverse=True)
    true_positive = false_positive = 0
    average_precision = 0.0
    previous_recall = 0.0
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end].probability == ordered[index].probability:
            end += 1
        group = ordered[index:end]
        true_positive += sum(frame.label == 1 for frame in group)
        false_positive += sum(frame.label == 0 for frame in group)
        recall = true_positive / positives
        precision = true_positive / (true_positive + false_positive)
        average_precision += (recall - previous_recall) * precision
        previous_recall = recall
        index = end
    return average_precision


def frame_metrics(frames: Iterable[ScoredFrame], threshold: float) -> dict[str, Any]:
    """Calculate binary frame metrics at one frozen probability threshold."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    values = list(frames)
    confusion = _confusion(values, threshold)
    tp = confusion["true_positive"]
    fp = confusion["false_positive"]
    tn = confusion["true_negative"]
    fn = confusion["false_negative"]
    recall = _safe_rate(tp, tp + fn)
    specificity = _safe_rate(tn, tn + fp)
    precision = _safe_rate(tp, tp + fp)
    f1 = _safe_rate(2 * tp, 2 * tp + fp + fn)
    balanced_accuracy = (
        (recall + specificity) / 2.0 if recall is not None and specificity is not None else None
    )
    predictions = sum(frame.probability >= threshold for frame in values)
    return {
        "evaluated_frames": len(values),
        "threshold": threshold,
        "confusion_matrix": confusion,
        "positive_labels": tp + fn,
        "negative_labels": tn + fp,
        "positive_predictions": predictions,
        "negative_predictions": len(values) - predictions,
        "accuracy": _safe_rate(tp + tn, len(values)),
        "balanced_accuracy": balanced_accuracy,
        "auroc": _auroc(values),
        "auprc": _average_precision(values),
        "precision": precision,
        "crossing_recall": recall,
        "specificity": specificity,
        "f1": f1,
    }


def majority_baseline_metrics(frames: Iterable[ScoredFrame]) -> dict[str, Any]:
    """Score the honest always-CLEAR reference classifier."""
    values = [
        ScoredFrame(
            sequence_id=frame.sequence_id,
            frame_index=frame.frame_index,
            label=frame.label,
            probability=0.0,
            source_category=frame.source_category,
        )
        for frame in frames
    ]
    return frame_metrics(values, threshold=0.5)


def _positive_events(frames: Sequence[ScoredFrame]) -> list[tuple[int, int]]:
    events: list[tuple[int, int]] = []
    start: int | None = None
    previous: int | None = None
    for frame in frames:
        if frame.label == 1:
            if start is None or (previous is not None and frame.frame_index != previous + 1):
                if start is not None and previous is not None:
                    events.append((start, previous))
                start = frame.frame_index
            previous = frame.frame_index
        elif start is not None and previous is not None:
            events.append((start, previous))
            start = previous = None
    if start is not None and previous is not None:
        events.append((start, previous))
    return events


def _predicted_segments(frames: Sequence[ScoredFrame], threshold: float) -> list[tuple[int, int]]:
    segments: list[tuple[int, int]] = []
    start: int | None = None
    previous: int | None = None
    for frame in frames:
        if frame.probability >= threshold:
            if start is None or (previous is not None and frame.frame_index != previous + 1):
                if start is not None and previous is not None:
                    segments.append((start, previous))
                start = frame.frame_index
            previous = frame.frame_index
        elif start is not None and previous is not None:
            segments.append((start, previous))
            start = previous = None
    if start is not None and previous is not None:
        segments.append((start, previous))
    return segments


def event_metrics(
    frames: Iterable[ScoredFrame], threshold: float, *, nominal_fps: float | None
) -> dict[str, Any]:
    """Calculate contiguous crossing-event detection and false-alert segment evidence."""
    if nominal_fps is not None and nominal_fps <= 0:
        raise ValueError("nominal_fps must be positive when provided")
    by_sequence: dict[str, list[ScoredFrame]] = defaultdict(list)
    for frame in frames:
        by_sequence[frame.sequence_id].append(frame)

    event_count = detected_count = false_alert_segments = 0
    delay_frames: list[int] = []
    event_records: list[dict[str, Any]] = []
    for sequence_id in sorted(by_sequence):
        sequence = sorted(by_sequence[sequence_id], key=lambda frame: frame.frame_index)
        events = _positive_events(sequence)
        predictions = _predicted_segments(sequence, threshold)
        event_count += len(events)
        for event_number, (start, end) in enumerate(events, start=1):
            matches = [
                frame.frame_index
                for frame in sequence
                if start <= frame.frame_index <= end and frame.probability >= threshold
            ]
            delay = matches[0] - start if matches else None
            if delay is not None:
                detected_count += 1
                delay_frames.append(delay)
            event_records.append(
                {
                    "sequence_id": sequence_id,
                    "event_id": f"{sequence_id}:crossing:{event_number:03d}",
                    "start_frame": start,
                    "end_frame": end,
                    "detected": delay is not None,
                    "detection_delay_frames": delay,
                    "detection_delay_ms_nominal": (
                        delay * 1000.0 / nominal_fps
                        if delay is not None and nominal_fps is not None
                        else None
                    ),
                }
            )
        false_alert_segments += sum(
            not any(
                predicted_start <= event_end and predicted_end >= event_start
                for event_start, event_end in events
            )
            for predicted_start, predicted_end in predictions
        )

    delays_ms = (
        [delay * 1000.0 / nominal_fps for delay in delay_frames] if nominal_fps is not None else []
    )
    return {
        "distinct_events": event_count,
        "detected_events": detected_count,
        "event_recall": _safe_rate(detected_count, event_count),
        "false_alert_segments": false_alert_segments,
        "detection_delay_frames": {
            "mean": sum(delay_frames) / len(delay_frames) if delay_frames else None,
            "p50": percentile(delay_frames, 50),
            "p95": percentile(delay_frames, 95),
        },
        "detection_delay_ms_nominal": {
            "mean": sum(delays_ms) / len(delays_ms) if delays_ms else None,
            "p50": percentile(delays_ms, 50),
            "p95": percentile(delays_ms, 95),
            "timing_source": (
                "nominal_fps_from_dataset_descriptor" if nominal_fps is not None else None
            ),
        },
        "events": event_records,
    }


def quality_summary(
    frames: Iterable[ScoredFrame], threshold: float, *, nominal_fps: float | None
) -> dict[str, Any]:
    """Return overall, majority-reference, event, and source-category evidence."""
    values = list(frames)
    categories = sorted({frame.source_category for frame in values})
    return {
        "frame": frame_metrics(values, threshold),
        "majority_baseline": majority_baseline_metrics(values),
        "events": event_metrics(values, threshold, nominal_fps=nominal_fps),
        "by_source_category": {
            category: {
                "frame": frame_metrics(
                    [frame for frame in values if frame.source_category == category], threshold
                ),
                "events": event_metrics(
                    [frame for frame in values if frame.source_category == category],
                    threshold,
                    nominal_fps=nominal_fps,
                ),
            }
            for category in categories
        },
    }


def select_threshold(
    frames: Iterable[ScoredFrame], *, minimum_specificity: float = 0.95
) -> dict[str, Any]:
    """Select on validation only: maximize recall subject to a specificity floor."""
    if not 0.0 <= minimum_specificity <= 1.0:
        raise ValueError("minimum_specificity must be between 0 and 1")
    values = list(frames)
    if not values or not {frame.label for frame in values}.issuperset({0, 1}):
        raise ValueError("threshold selection requires positive and negative validation frames")
    positives = sum(frame.label == 1 for frame in values)
    negatives = len(values) - positives
    by_probability: dict[float, list[int]] = defaultdict(lambda: [0, 0])
    for frame in values:
        by_probability[frame.probability][frame.label] += 1

    candidates = sorted({0.0, 1.0, *by_probability}, reverse=True)
    true_positive = false_positive = 0
    scored: list[tuple[float, dict[str, float]]] = []
    for threshold in candidates:
        negative_count, positive_count = by_probability.get(threshold, (0, 0))
        true_positive += positive_count
        false_positive += negative_count
        false_negative = positives - true_positive
        true_negative = negatives - false_positive
        recall = true_positive / positives
        specificity = true_negative / negatives
        f1_denominator = 2 * true_positive + false_positive + false_negative
        f1 = 2 * true_positive / f1_denominator if f1_denominator else 0.0
        scored.append(
            (
                threshold,
                {
                    "crossing_recall": recall,
                    "specificity": specificity,
                    "f1": f1,
                    "balanced_accuracy": (recall + specificity) / 2.0,
                },
            )
        )
    feasible = [item for item in scored if item[1]["specificity"] >= minimum_specificity]
    pool = feasible or scored
    selected_threshold, _ = max(
        pool,
        key=lambda item: (
            item[1]["crossing_recall"],
            item[1]["f1"],
            item[1]["balanced_accuracy"],
            item[0],
        ),
    )
    # Rank metrics are threshold-invariant, so calculate the full metric set exactly once.
    selected_metrics = frame_metrics(values, selected_threshold)
    return {
        "method": "maximize validation crossing recall subject to minimum specificity",
        "minimum_specificity": minimum_specificity,
        "constraint_satisfied": bool(feasible),
        "selected_threshold": selected_threshold,
        "validation_metrics": selected_metrics,
        "candidate_count": len(candidates),
    }
