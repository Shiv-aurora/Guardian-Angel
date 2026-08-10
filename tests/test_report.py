import json
from pathlib import Path

import pytest

from deadlineai.report import compare_frame_outputs


def _frame(*, index=0, action="CLEAR", box=None, score=0.9):
    detections = [] if box is None else [{"bbox_xyxy": box, "score": score}]
    return {
        "run_index": 0,
        "clip_id": "clip",
        "frame_index": index,
        "action": action,
        "person_detections": detections,
    }


def test_compare_frame_outputs_matches_boxes_by_iou():
    baseline = [
        _frame(index=0),
        _frame(index=1, action="WARN", box=[1.0, 2.0, 5.0, 8.0], score=0.8),
    ]
    candidate = [
        _frame(index=0),
        _frame(index=1, action="WARN", box=[1.0, 2.0, 5.0, 8.0], score=0.8),
    ]

    result = compare_frame_outputs(baseline, candidate)

    assert result["action_agreement"] == 1.0
    assert result["detection_count_agreement"] == 1.0
    assert result["matched_detection_pairs"] == 1
    assert result["minimum_matched_iou"] == 1.0
    assert result["maximum_score_absolute_difference"] == 0.0
    assert result["maximum_box_coordinate_absolute_difference"] == 0.0


def test_compare_frame_outputs_reports_differences():
    baseline = [_frame(action="BRAKE", box=[0.0, 0.0, 2.0, 2.0], score=0.8)]
    candidate = [_frame(action="WARN", box=[1.0, 0.0, 3.0, 2.0], score=0.7)]

    result = compare_frame_outputs(baseline, candidate)

    assert result["action_agreement"] == 0.0
    assert result["detection_count_agreement"] == 1.0
    assert result["minimum_matched_iou"] == pytest.approx(1 / 3)
    assert result["maximum_score_absolute_difference"] == pytest.approx(0.1)
    assert result["maximum_box_coordinate_absolute_difference"] == 1.0


def test_compare_frame_outputs_rejects_identity_mismatch():
    with pytest.raises(ValueError, match="same frame identities"):
        compare_frame_outputs([_frame(index=0)], [_frame(index=1)])


def test_attempts_file_is_valid_and_does_not_claim_quantized_result():
    payload = json.loads(Path("reports/m1_max_attempts.json").read_text(encoding="utf-8"))
    quantization = next(item for item in payload["attempts"] if "quantization" in item["name"])

    assert quantization["status"] == "not-run"
    assert quantization["evidence"] is None
