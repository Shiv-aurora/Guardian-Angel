import json

import pytest

from deadlineai.dataset import DatasetError, load_annotations, load_manifest
from deadlineai.decision import Action


def test_load_manifest_resolves_paths(tmp_path):
    (tmp_path / "clip.mp4").touch()
    (tmp_path / "annotations.json").write_text("{}", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_name": "aeb-v1",
                "dataset_version": "1.0",
                "clips": [
                    {
                        "id": "clip-1",
                        "video": "clip.mp4",
                        "annotations": "annotations.json",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    manifest = load_manifest(manifest_path)

    assert manifest.identifier == "aeb-v1@1.0"
    assert manifest.clips[0].video == (tmp_path / "clip.mp4").resolve()
    assert manifest.clips[0].telemetry is None


def test_load_manifest_supports_image_sequences(tmp_path):
    (tmp_path / "frames").mkdir()
    (tmp_path / "annotations.json").write_text("{}", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_name": "aeb-v1",
                "clips": [
                    {
                        "id": "sequence-1",
                        "image_sequence": "frames",
                        "frame_glob": "*.jpg",
                        "annotations": "annotations.json",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    manifest = load_manifest(manifest_path)

    assert manifest.clips[0].media_type == "image_sequence"
    assert manifest.clips[0].image_sequence == (tmp_path / "frames").resolve()


def test_manifest_rejects_duplicate_clip_ids(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_name": "aeb-v1",
                "clips": [
                    {"id": "same", "video": "a.mp4", "annotations": "a.json"},
                    {"id": "same", "video": "b.mp4", "annotations": "b.json"},
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(DatasetError, match="duplicate clip id"):
        load_manifest(manifest_path, require_files=False)


def test_load_annotations_supports_frame_and_event_fields(tmp_path):
    path = tmp_path / "annotations.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "clip_id": "clip-1",
                "frames": [
                    {
                        "frame_index": 7,
                        "timestamp_ms": 233.3,
                        "person_present": True,
                        "expected_action": "BRAKE",
                        "ground_truth_bbox_xyxy": [1, 2, 10, 20],
                        "hazard_start": True,
                        "hazard_active": True,
                        "event_id": "hazard-1",
                    }
                ],
                "events": [
                    {
                        "id": "hazard-1",
                        "start_frame": 7,
                        "end_frame": 12,
                        "start_timestamp_ms": 233.3,
                        "end_timestamp_ms": 400,
                        "expected_action": "BRAKE",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    annotations = load_annotations(path, expected_clip_id="clip-1")

    frame = annotations.frames[0]
    assert frame.expected_action is Action.BRAKE
    assert frame.ground_truth_bbox_xyxy == (1.0, 2.0, 10.0, 20.0)
    assert frame.hazard_start is True
    assert annotations.events[0].contains(9, 300.0)


def test_annotation_requires_frame_index_or_timestamp(tmp_path):
    path = tmp_path / "annotations.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "clip_id": "clip-1",
                "frames": [{"person_present": False}],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(DatasetError, match="needs frame_index or timestamp_ms"):
        load_annotations(path)


@pytest.mark.parametrize("legacy_action", ["GO", "SLOW", "STOP"])
def test_annotations_reject_legacy_actions(tmp_path, legacy_action):
    path = tmp_path / "annotations.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "clip_id": "clip-1",
                "frames": [{"frame_index": 0, "expected_action": legacy_action}],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(DatasetError, match="CLEAR, WARN, or BRAKE"):
        load_annotations(path)
