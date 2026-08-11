import pytest

from deadlineai.crossing.metrics import (
    ScoredFrame,
    event_metrics,
    frame_metrics,
    quality_summary,
    select_threshold,
)


def _frame(index, label, probability, category="standard", sequence="s1"):
    return ScoredFrame(sequence, index, label, probability, category)


def test_frame_metrics_include_rank_and_threshold_metrics():
    frames = [
        _frame(0, 0, 0.1),
        _frame(1, 0, 0.2),
        _frame(2, 1, 0.8),
        _frame(3, 1, 0.9),
    ]

    metrics = frame_metrics(frames, 0.5)

    assert metrics["accuracy"] == 1.0
    assert metrics["balanced_accuracy"] == 1.0
    assert metrics["auroc"] == 1.0
    assert metrics["auprc"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["crossing_recall"] == 1.0
    assert metrics["specificity"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["positive_predictions"] == 2


def test_event_metrics_count_distinct_events_delays_and_false_alert_segments():
    frames = [
        _frame(0, 0, 0.9),
        _frame(1, 0, 0.1),
        _frame(2, 1, 0.2),
        _frame(3, 1, 0.8),
        _frame(4, 0, 0.1),
        _frame(5, 1, 0.9),
        _frame(6, 0, 0.1),
    ]

    metrics = event_metrics(frames, 0.5, nominal_fps=30.0)

    assert metrics["distinct_events"] == 2
    assert metrics["detected_events"] == 2
    assert metrics["event_recall"] == 1.0
    assert metrics["false_alert_segments"] == 1
    assert metrics["detection_delay_frames"]["mean"] == 0.5
    assert metrics["detection_delay_ms_nominal"]["mean"] == pytest.approx(1000 / 60)


def test_threshold_selection_uses_specificity_constraint():
    frames = [
        _frame(0, 0, 0.1),
        _frame(1, 0, 0.2),
        _frame(2, 1, 0.3),
        _frame(3, 1, 0.8),
    ]

    selection = select_threshold(frames, minimum_specificity=1.0)

    assert selection["constraint_satisfied"] is True
    assert selection["selected_threshold"] == 0.3
    assert selection["validation_metrics"]["crossing_recall"] == 1.0


def test_threshold_selection_handles_many_unique_scores_without_repeated_rank_metrics(
    monkeypatch,
):
    frames = [_frame(index, index % 2, (index + 1) / 1002) for index in range(1000)]
    from deadlineai.crossing import metrics as metrics_module

    calls = 0
    original = metrics_module.frame_metrics

    def counted(values, threshold):
        nonlocal calls
        calls += 1
        return original(values, threshold)

    monkeypatch.setattr(metrics_module, "frame_metrics", counted)
    selection = metrics_module.select_threshold(frames, minimum_specificity=0.9)

    assert selection["candidate_count"] == 1002
    assert calls == 1


def test_quality_summary_separates_weather_groups_and_majority_reference():
    frames = [
        _frame(0, 0, 0.1, "standard", "s1"),
        _frame(1, 1, 0.9, "standard", "s1"),
        _frame(0, 0, 0.1, "adverse_weather", "s2"),
        _frame(1, 1, 0.9, "adverse_weather", "s2"),
    ]

    summary = quality_summary(frames, 0.5, nominal_fps=30.0)

    assert summary["frame"]["crossing_recall"] == 1.0
    assert summary["majority_baseline"]["crossing_recall"] == 0.0
    assert summary["majority_baseline"]["auroc"] == 0.5
    assert summary["majority_baseline"]["auprc"] == 0.5
    assert set(summary["by_source_category"]) == {"standard", "adverse_weather"}
