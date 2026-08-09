import hashlib
import json

import cv2
import numpy as np

import deadlineai.prepare as prepare_module
from deadlineai.dataset import load_annotations, load_manifest
from deadlineai.prepare import derive_actions, prepare_aeb_v1


def _write_frame(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.zeros((4, 5, 3), dtype=np.uint8))


def test_action_derivation_applies_warn_per_segment_and_brake_wins():
    labels = [0, 0, 1, 1, 0, 0, 1, 0]

    actions, segments = derive_actions(labels)

    assert actions == ["WARN", "WARN", "BRAKE", "BRAKE", "WARN", "WARN", "BRAKE", "CLEAR"]
    assert segments == [(2, 3, 0, 1), (6, 6, 4, 5)]


def test_prepare_aeb_v1_is_deterministic_and_preserves_source_labels(tmp_path, monkeypatch):
    archive = tmp_path / prepare_module.ARCHIVE_FILENAME
    archive.write_bytes(b"unit-test-placeholder")
    monkeypatch.setattr(prepare_module, "verify_archive", lambda _path: None)
    extraction = tmp_path / "source"
    source_root = extraction / prepare_module.SOURCE_ROOT_NAME
    for component in prepare_module.RGB_COMPONENTS:
        (source_root / component).mkdir(parents=True)
    sequence = source_root / prepare_module.RGB_COMPONENTS[0] / "seq-a"
    for index, label in enumerate([0, 0, 1, 1, 0]):
        _write_frame(sequence / f"{index}-{label}.jpg")
    negative = source_root / prepare_module.RGB_COMPONENTS[1] / "seq-b"
    for index in range(3):
        _write_frame(negative / f"{index}-0.jpg")
    output = tmp_path / "aeb-v1"

    first = prepare_aeb_v1(
        archive=archive,
        extraction_root=extraction,
        output_directory=output,
    )
    first_digest = hashlib.sha256(first.manifest.read_bytes()).hexdigest()
    second = prepare_aeb_v1(
        archive=archive,
        extraction_root=extraction,
        output_directory=output,
    )

    assert first_digest == hashlib.sha256(second.manifest.read_bytes()).hexdigest()
    assert first.action_counts == {"CLEAR": 4, "WARN": 2, "BRAKE": 2}
    assert first.event_count == 1
    manifest = load_manifest(first.manifest)
    assert all(clip.image_sequence is not None for clip in manifest.clips)
    annotations = load_annotations(output / "annotations" / "seq-a.json")
    assert [frame.source_crossing_label for frame in annotations.frames] == [0, 0, 1, 1, 0]
    assert all(frame.timestamp_ms is None for frame in annotations.frames)
    document = json.loads((output / "annotations" / "seq-a.json").read_text())
    assert document["annotation_definition"]["source_time_available"] is False
