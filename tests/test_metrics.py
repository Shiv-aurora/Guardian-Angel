import pytest

from deadlineai.metrics import calculate_summary, percentile


def frame(
    *,
    total_ns=50_000_000,
    violated=False,
    hazard=False,
    present=None,
    detected=False,
    action="CLEAR",
    expected=None,
):
    return {
        "preprocessing_ns": 1_000_000,
        "decode_ns": 500_000,
        "inference_ns": total_ns - 2_000_000,
        "decision_ns": 1_000_000,
        "total_ns": total_ns,
        "deadline_violated": violated,
        "hazard_frame": hazard,
        "person_present": present,
        "person_detected": detected,
        "person_detection_matched": detected,
        "action": action,
        "expected_action": expected,
    }


@pytest.mark.parametrize(
    ("values", "p", "expected"),
    [
        ([], 50, None),
        ([7], 99, 7.0),
        ([0, 10], 50, 5.0),
        ([1, 2, 3, 4], 25, 1.75),
        ([4, 1, 3, 2], 100, 4.0),
    ],
)
def test_percentile(values, p, expected):
    assert percentile(values, p) == expected


def test_percentile_rejects_invalid_value():
    with pytest.raises(ValueError):
        percentile([1], 101)


def test_deadline_and_quality_calculations():
    frames = [
        frame(present=True, detected=True, action="BRAKE", expected="BRAKE", hazard=True),
        frame(
            total_ns=120_000_000,
            violated=True,
            present=True,
            detected=False,
            action="CLEAR",
            expected="BRAKE",
            hazard=True,
        ),
        frame(present=False, detected=True, action="BRAKE", expected="CLEAR", hazard=False),
        frame(present=False, detected=False, action="CLEAR", expected="CLEAR", hazard=False),
    ]
    events = [
        {"detected": True, "detection_delay_frames": 2, "detection_delay_ms": 66.6},
        {"detected": False, "detection_delay_frames": None, "detection_delay_ms": None},
    ]

    summary = calculate_summary(frames, events, deadline_ms=100, elapsed_s=2.0, peak_rss_bytes=1234)

    assert summary["deadline"]["evaluated_frames"] == 4
    assert summary["deadline"]["violations"] == 1
    assert summary["deadline"]["violation_percentage"] == 25.0
    assert summary["deadline"]["hazard_frame_violations"] == 1
    assert summary["deadline"]["brake_frame_violations"] == 1
    assert summary["quality"]["person_detection"]["precision"] == 0.5
    assert summary["quality"]["person_detection"]["recall"] == 0.5
    assert summary["quality"]["decisions"]["accuracy"] == 0.5
    assert summary["quality"]["decisions"]["false_brake_count"] == 1
    assert summary["quality"]["decisions"]["false_brake_rate"] == 0.5
    assert summary["quality"]["decisions"]["missed_brake_count"] == 1
    assert summary["quality"]["decisions"]["missed_brake_rate"] == 0.5
    assert summary["quality"]["hazard_events"]["recall"] == 0.5
    assert summary["performance"]["throughput_fps"] == pytest.approx(4 / 0.27)
    assert summary["performance"]["observed_wall_throughput_fps"] == 2.0
    thresholds = {item["deadline_ms"]: item for item in summary["deadline"]["thresholds"]}
    assert set(thresholds) == {50.0, 100.0, 150.0, 200.0}
    assert thresholds[50.0]["violations"] == 1
    assert thresholds[100.0]["violation_percentage"] == 25.0
    assert thresholds[100.0]["hazard_frame_violations"] == 1
    assert thresholds[100.0]["brake_frame_violations"] == 1


def test_missing_quality_annotations_produce_null_rates():
    summary = calculate_summary([frame()], [], deadline_ms=100, elapsed_s=1.0, peak_rss_bytes=None)

    assert summary["quality"]["person_detection"]["precision"] is None
    assert summary["quality"]["decisions"]["accuracy"] is None
    assert summary["quality"]["hazard_events"]["recall"] is None


def test_deadline_thresholds_must_be_positive():
    with pytest.raises(ValueError, match="thresholds must be positive"):
        calculate_summary(
            [frame()],
            [],
            deadline_ms=100,
            report_deadlines_ms=(0,),
            elapsed_s=1.0,
            peak_rss_bytes=None,
        )
