import json

import pytest

import deadlineai.dataset_tools as dataset_tools
from deadlineai.cli import main
from deadlineai.dataset import DatasetError
from deadlineai.dataset_tools import (
    VideoMetadata,
    audit_dataset,
    compute_dataset_fingerprint,
    validate_dataset_files,
)


def write_mock_dataset(tmp_path):
    """Create disposable structural fixtures only; these are never benchmark evidence."""
    video = tmp_path / "clip.mock-video"
    video.write_bytes(b"mock video bytes for structural unit tests only")
    annotations = tmp_path / "annotations.json"
    annotations.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "clip_id": "clip-1",
                "frames": [
                    {
                        "frame_index": 0,
                        "timestamp_ms": 0,
                        "person_present": False,
                        "expected_action": "GO",
                    },
                    {
                        "frame_index": 1,
                        "timestamp_ms": 100,
                        "person_present": True,
                        "expected_action": "SLOW",
                        "ground_truth_bbox_xyxy": [10, 10, 20, 30],
                    },
                    {
                        "frame_index": 2,
                        "timestamp_ms": 200,
                        "person_present": True,
                        "expected_action": "STOP",
                        "ground_truth_bbox_xyxy": [20, 20, 40, 60],
                        "event_id": "event-1",
                    },
                ],
                "events": [
                    {
                        "id": "event-1",
                        "start_frame": 2,
                        "end_frame": 2,
                        "start_timestamp_ms": 200,
                        "end_timestamp_ms": 200,
                        "expected_action": "STOP",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    telemetry = tmp_path / "telemetry.jsonl"
    telemetry.write_text(
        '{"timestamp_ms":0,"robot_speed_mps":0.5,"distance_m":3.0}\n'
        '{"timestamp_ms":100,"robot_speed_mps":0.5,"distance_m":2.0}\n'
        '{"timestamp_ms":200,"robot_speed_mps":0.0,"distance_m":1.0}\n',
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_name": "mock-unit-test-only",
                "dataset_version": "1",
                "clips": [
                    {
                        "id": "clip-1",
                        "video": video.name,
                        "annotations": annotations.name,
                        "telemetry": telemetry.name,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return manifest, video, annotations, telemetry


@pytest.fixture
def mock_video_metadata(monkeypatch):
    metadata = VideoMetadata(3, 10.0, 300.0, 100, 100)
    monkeypatch.setattr(dataset_tools, "inspect_video", lambda _path: metadata)
    return metadata


def test_dataset_validation_cli_prints_valid(tmp_path, mock_video_metadata, capsys):
    manifest, *_ = write_mock_dataset(tmp_path)

    code = main(["dataset", "validate", "--manifest", str(manifest)])

    captured = capsys.readouterr()
    assert code == 0
    assert captured.out.startswith("VALID ")
    assert captured.err == ""


def test_dataset_validation_cli_invalid_path(tmp_path, capsys):
    code = main(["dataset", "validate", "--manifest", str(tmp_path / "missing.json")])

    captured = capsys.readouterr()
    assert code == 2
    assert captured.err.startswith("INVALID:")


def test_dataset_validation_rejects_malformed_annotation(tmp_path, mock_video_metadata):
    manifest, _, annotations, _ = write_mock_dataset(tmp_path)
    data = json.loads(annotations.read_text())
    data["frames"][0]["expected_action"] = "BRAKE"
    annotations.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(DatasetError, match="GO, SLOW, or STOP"):
        validate_dataset_files(manifest)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("timestamp_ms", -1, "must be nonnegative"),
        ("ground_truth_bbox_xyxy", [20, 10, 10, 30], "valid nonnegative XYXY box"),
    ],
)
def test_dataset_validation_rejects_negative_time_and_malformed_bbox(
    tmp_path, mock_video_metadata, field, value, message
):
    manifest, _, annotations, _ = write_mock_dataset(tmp_path)
    data = json.loads(annotations.read_text())
    data["frames"][0][field] = value
    annotations.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(DatasetError, match=message):
        validate_dataset_files(manifest)


def test_dataset_validation_rejects_invalid_hazard_event(tmp_path, mock_video_metadata):
    manifest, _, annotations, _ = write_mock_dataset(tmp_path)
    data = json.loads(annotations.read_text())
    data["events"][0]["start_frame"] = 2
    data["events"][0]["end_frame"] = 1
    annotations.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(DatasetError, match="start_frame must not exceed end_frame"):
        validate_dataset_files(manifest)


def test_dataset_validation_rejects_invalid_telemetry_order(tmp_path, mock_video_metadata):
    manifest, _, _, telemetry = write_mock_dataset(tmp_path)
    telemetry.write_text(
        '{"timestamp_ms":100,"robot_speed_mps":0.5}\n{"timestamp_ms":50,"robot_speed_mps":0.5}\n',
        encoding="utf-8",
    )

    with pytest.raises(DatasetError, match="ordered"):
        validate_dataset_files(manifest)


def test_dataset_validation_rejects_duplicate_clip_ids(tmp_path, mock_video_metadata):
    manifest, *_ = write_mock_dataset(tmp_path)
    data = json.loads(manifest.read_text())
    data["clips"].append(dict(data["clips"][0]))
    manifest.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(DatasetError, match="duplicate clip id"):
        validate_dataset_files(manifest)


def test_dataset_validation_rejects_duplicate_event_ids(tmp_path, mock_video_metadata):
    manifest, _, annotations, _ = write_mock_dataset(tmp_path)
    data = json.loads(annotations.read_text())
    data["events"].append(dict(data["events"][0]))
    annotations.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(DatasetError, match="duplicate event id"):
        validate_dataset_files(manifest)


def test_dataset_validation_rejects_video_bounds_and_bad_boxes(tmp_path, mock_video_metadata):
    manifest, _, annotations, _ = write_mock_dataset(tmp_path)
    data = json.loads(annotations.read_text())
    data["frames"][0]["frame_index"] = 3
    annotations.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(DatasetError, match="beyond reported video frame count"):
        validate_dataset_files(manifest)

    data["frames"][0]["frame_index"] = 0
    data["frames"][0]["ground_truth_bbox_xyxy"] = [0, 0, 101, 10]
    annotations.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(DatasetError, match="exceeds video width"):
        validate_dataset_files(manifest)


def test_dataset_audit_counts_composition(tmp_path, mock_video_metadata):
    manifest, *_ = write_mock_dataset(tmp_path)

    audit = audit_dataset(manifest)

    assert audit["clip_count"] == 1
    assert audit["reported_total_frame_count"] == 3
    assert audit["annotated_frame_count"] == 3
    assert audit["person_present_frames"] == 2
    assert audit["person_absent_frames"] == 1
    assert audit["expected_action_counts"] == {"GO": 1, "SLOW": 1, "STOP": 1}
    assert audit["hazard_event_count"] == 1
    assert audit["telemetry_row_count"] == 3
    assert audit["clips_missing_optional_bounding_boxes"] == []
    assert audit["clips_missing_optional_telemetry_fields"] == []


def test_dataset_audit_cli_json(tmp_path, mock_video_metadata, capsys):
    manifest, *_ = write_mock_dataset(tmp_path)

    assert main(["dataset", "audit", "--manifest", str(manifest), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dataset_identifier"] == "mock-unit-test-only@1"


def test_dataset_fingerprint_is_deterministic(tmp_path):
    manifest, *_ = write_mock_dataset(tmp_path)

    first = compute_dataset_fingerprint(manifest)
    second = compute_dataset_fingerprint(manifest)

    assert first == second
    assert len(first["digest"]) == 64
    assert {item["role"] for item in first["files"]} == {
        "manifest",
        "video",
        "annotations",
        "telemetry",
    }


@pytest.mark.parametrize("changed_source", ["manifest", "video", "annotations", "telemetry"])
def test_dataset_fingerprint_changes_with_every_source(tmp_path, changed_source):
    manifest, video, annotations, telemetry = write_mock_dataset(tmp_path)
    paths = {
        "manifest": manifest,
        "video": video,
        "annotations": annotations,
        "telemetry": telemetry,
    }
    before = compute_dataset_fingerprint(manifest)["digest"]
    paths[changed_source].write_bytes(paths[changed_source].read_bytes() + b"\n")

    after = compute_dataset_fingerprint(manifest)["digest"]

    assert after != before


def test_dataset_fingerprint_cli_json(tmp_path, capsys):
    manifest, *_ = write_mock_dataset(tmp_path)

    assert main(["dataset", "fingerprint", "--manifest", str(manifest), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["algorithm"] == "sha256"
    assert len(payload["digest"]) == 64
