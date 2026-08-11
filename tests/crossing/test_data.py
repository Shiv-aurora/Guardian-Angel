import json
from dataclasses import replace

import cv2
import numpy as np
import pytest

from deadlineai.crossing.data import (
    CANONICAL_CROSSING_V1_PROTOCOL,
    DEFAULT_SPLIT_RATIOS,
    SPLIT_STRATEGY,
    CrossingDataError,
    CrossingProtocolIdentity,
    CrossingSequenceSource,
    SourceCategory,
    SplitName,
    audit_crossing_dataset,
    build_stratified_split,
    compute_crossing_fingerprint,
    enforce_crossing_protocol_identity,
    iter_frame_records,
    parse_frame_filename,
    validate_crossing_dataset,
    write_split_definition,
)


def _write_sequence(root, name, labels, *, valid_jpegs=False):
    sequence = root / name
    sequence.mkdir(parents=True)
    for index, label in enumerate(labels):
        path = sequence / f"{index}-{label}.jpg"
        if valid_jpegs:
            image = np.full((4, 6, 3), index, dtype=np.uint8)
            assert cv2.imwrite(str(path), image)
        else:
            path.write_bytes(f"fixture-{name}-{index}-{label}".encode())
    return sequence


def _write_documents(tmp_path, specs, splits):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_name": "crossing-v1",
                "dataset_version": "1.0.0",
                "nominal_fps": 30.0,
                "sequences": [
                    {
                        "id": sequence_id,
                        "image_sequence": path.relative_to(tmp_path).as_posix(),
                        "source_category": category,
                    }
                    for sequence_id, path, category in specs
                ],
            }
        ),
        encoding="utf-8",
    )
    split = tmp_path / "split.json"
    split.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_identifier": "crossing-v1@1.0.0",
                "seed": 17,
                "strategy": SPLIT_STRATEGY,
                "ratios": DEFAULT_SPLIT_RATIOS,
                "splits": splits,
            }
        ),
        encoding="utf-8",
    )
    return manifest, split


def _four_sequence_dataset(tmp_path, *, valid_jpegs=False):
    specs = [
        (
            "std-positive",
            _write_sequence(tmp_path, "std-positive", [0, 1, 1, 0, 1], valid_jpegs=valid_jpegs),
            "standard",
        ),
        (
            "std-negative",
            _write_sequence(tmp_path, "std-negative", [0, 0], valid_jpegs=valid_jpegs),
            "standard",
        ),
        (
            "weather-positive",
            _write_sequence(tmp_path, "weather-positive", [1, 1], valid_jpegs=valid_jpegs),
            "adverse_weather",
        ),
        (
            "weather-negative",
            _write_sequence(tmp_path, "weather-negative", [0], valid_jpegs=valid_jpegs),
            "adverse_weather",
        ),
    ]
    return _write_documents(
        tmp_path,
        specs,
        {
            "train": ["std-positive", "std-negative"],
            "validation": ["weather-positive"],
            "test": ["weather-negative"],
        },
    )


@pytest.mark.parametrize(
    ("filename", "expected"),
    [("0-0.jpg", (0, 0)), ("0012-1.jpg", (12, 1))],
)
def test_parse_frame_filename_uses_complete_source_contract(filename, expected):
    assert parse_frame_filename(filename) == expected


@pytest.mark.parametrize(
    "filename",
    ["0.jpg", "0-2.jpg", "0-1.jpeg", "0-1.JPG", "prefix-0-1.jpg", "-1-0.jpg"],
)
def test_parse_frame_filename_rejects_noncanonical_names(filename):
    with pytest.raises(CrossingDataError, match=r"<index>-<0\|1>.jpg"):
        parse_frame_filename(filename)


def test_validation_audit_and_model_records_are_sequence_safe(tmp_path):
    manifest, split = _four_sequence_dataset(tmp_path)

    report = validate_crossing_dataset(manifest, split)
    audit = audit_crossing_dataset(report)
    train_records = list(iter_frame_records(report, splits=[SplitName.TRAIN]))

    assert audit["sequences"] == 4
    assert audit["frames"] == 10
    assert audit["positive_frames"] == 5
    assert audit["negative_frames"] == 5
    assert audit["crossing_events"] == 3
    assert audit["sequences_with_positive"] == 2
    assert audit["by_split"]["train"]["sequences"] == 2
    assert audit["by_source_category"]["adverse_weather"]["frames"] == 3
    assert audit["by_split_and_source_category"]["train"]["standard"]["sequences"] == 2
    assert audit["by_split_and_source_category"]["validation"]["adverse_weather"]["sequences"] == 1
    assert {record.sequence_id for record in train_records} == {
        "std-negative",
        "std-positive",
    }
    assert all(record.split is SplitName.TRAIN for record in train_records)
    assert [(record.sequence_id, record.frame_index) for record in train_records] == sorted(
        (record.sequence_id, record.frame_index) for record in train_records
    )


def test_protocol_identity_pins_dataset_digest_and_split_generation_controls(tmp_path):
    manifest, split = _four_sequence_dataset(tmp_path)
    report = validate_crossing_dataset(manifest, split)
    fingerprint = compute_crossing_fingerprint(report)
    fixture_protocol = CrossingProtocolIdentity(
        dataset_identifier=report.manifest.identifier,
        dataset_fingerprint_sha256=fingerprint["digest"],
        split_sha256=fingerprint["split_sha256"],
        split_seed=17,
        split_strategy=SPLIT_STRATEGY,
        split_ratios=tuple((name, DEFAULT_SPLIT_RATIOS[name.value]) for name in SplitName),
    )

    assert enforce_crossing_protocol_identity(report, fingerprint, fixture_protocol) == (
        fixture_protocol.to_dict()
    )
    for changed in (
        replace(fixture_protocol, dataset_fingerprint_sha256="0" * 64),
        replace(fixture_protocol, split_sha256="1" * 64),
        replace(fixture_protocol, split_seed=18),
        replace(fixture_protocol, split_strategy="different-strategy"),
        replace(
            fixture_protocol,
            split_ratios=(
                (SplitName.TRAIN, 0.6),
                (SplitName.VALIDATION, 0.2),
                (SplitName.TEST, 0.2),
            ),
        ),
    ):
        with pytest.raises(CrossingDataError, match="pinned crossing protocol identity"):
            enforce_crossing_protocol_identity(report, fingerprint, changed)

    assert CANONICAL_CROSSING_V1_PROTOCOL.dataset_identifier == "crossing-v1@1.0.0"
    assert CANONICAL_CROSSING_V1_PROTOCOL.split_seed == 20260810
    assert CANONICAL_CROSSING_V1_PROTOCOL.split_strategy == SPLIT_STRATEGY


def test_validation_rejects_gaps_duplicate_indices_and_malformed_jpegs(tmp_path):
    manifest, split = _four_sequence_dataset(tmp_path)
    sequence = tmp_path / "std-negative"
    (sequence / "1-0.jpg").rename(sequence / "2-0.jpg")
    with pytest.raises(CrossingDataError, match="contiguous from 0"):
        validate_crossing_dataset(manifest, split)

    (sequence / "2-0.jpg").rename(sequence / "1-0.jpg")
    (sequence / "00-1.jpg").write_bytes(b"duplicate")
    with pytest.raises(CrossingDataError, match="duplicate frame index 0"):
        validate_crossing_dataset(manifest, split)

    (sequence / "00-1.jpg").unlink()
    (sequence / "bad.jpg").write_bytes(b"bad")
    with pytest.raises(CrossingDataError, match="invalid crossing frame filename"):
        validate_crossing_dataset(manifest, split)


def test_split_integrity_rejects_leakage_missing_ids_and_manifest_aliases(tmp_path):
    manifest, split = _four_sequence_dataset(tmp_path)
    document = json.loads(split.read_text())
    document["splits"]["validation"].append("std-positive")
    split.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(CrossingDataError, match="multiple split entries"):
        validate_crossing_dataset(manifest, split)

    document["splits"]["validation"] = []
    split.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(CrossingDataError, match="do not exactly cover"):
        validate_crossing_dataset(manifest, split)

    manifest_document = json.loads(manifest.read_text())
    manifest_document["sequences"][1]["image_sequence"] = manifest_document["sequences"][0][
        "image_sequence"
    ]
    manifest.write_text(json.dumps(manifest_document), encoding="utf-8")
    with pytest.raises(CrossingDataError, match="aliases source directory"):
        validate_crossing_dataset(manifest, split)


def test_sequence_stratified_split_is_deterministic_and_input_order_independent(tmp_path):
    sources = []
    for category in SourceCategory:
        for has_positive in (False, True):
            for number in range(4):
                sequence_id = f"{category.value}-{int(has_positive)}-{number}"
                path = _write_sequence(
                    tmp_path,
                    sequence_id,
                    [0, 1] if has_positive else [0, 0],
                )
                sources.append(CrossingSequenceSource(sequence_id, path, category))

    first = build_stratified_split(
        sources,
        dataset_identifier="crossing-v1@1.0.0",
        seed=123,
    )
    second = build_stratified_split(
        list(reversed(sources)),
        dataset_identifier="crossing-v1@1.0.0",
        seed=123,
    )

    assert first == second
    assert len(first.assignments) == len(sources)
    assert len({sequence_id for sequence_id, _ in first.assignments}) == len(sources)
    assignment = first.assignment_map()
    for category in SourceCategory:
        for has_positive in (False, True):
            stratum_splits = {
                assignment[source.id]
                for source in sources
                if source.source_category is category and ("-1-" in source.id) is has_positive
            }
            assert stratum_splits == set(SplitName)


def test_split_writer_round_trips_through_validation(tmp_path):
    sequence = _write_sequence(tmp_path, "seq", [0, 1])
    source = CrossingSequenceSource("seq", sequence, SourceCategory.STANDARD)
    definition = build_stratified_split([source], dataset_identifier="crossing-v1@1.0.0", seed=9)
    manifest, _ = _write_documents(
        tmp_path,
        [("seq", sequence, "standard")],
        {"train": ["seq"], "validation": [], "test": []},
    )
    split = write_split_definition(definition, tmp_path / "generated-split.json")

    report = validate_crossing_dataset(manifest, split)

    assert report.manifest.sequences[0].split is SplitName.TRAIN


def test_fingerprint_is_compact_deterministic_and_changes_with_frame_bytes(tmp_path):
    manifest, split = _four_sequence_dataset(tmp_path)
    report = validate_crossing_dataset(manifest, split)

    first = compute_crossing_fingerprint(report)
    second = compute_crossing_fingerprint(report)
    assert first == second
    assert "files" not in first
    assert first["sequence_count"] == 4
    assert first["frame_count"] == 10
    assert len(first["digest"]) == 64

    frame = tmp_path / "std-positive" / "0-0.jpg"
    frame.write_bytes(frame.read_bytes() + b"changed")
    changed = compute_crossing_fingerprint(validate_crossing_dataset(manifest, split))
    assert changed["digest"] != first["digest"]
    assert changed["frames_sha256"] != first["frames_sha256"]


def test_fingerprint_changes_with_manifest_and_split_documents(tmp_path):
    manifest, split = _four_sequence_dataset(tmp_path)
    original = compute_crossing_fingerprint(validate_crossing_dataset(manifest, split))

    manifest.write_text(manifest.read_text() + "\n", encoding="utf-8")
    changed_manifest = compute_crossing_fingerprint(validate_crossing_dataset(manifest, split))
    assert changed_manifest["digest"] != original["digest"]
    assert changed_manifest["manifest_sha256"] != original["manifest_sha256"]

    split.write_text(split.read_text() + "\n", encoding="utf-8")
    changed_split = compute_crossing_fingerprint(validate_crossing_dataset(manifest, split))
    assert changed_split["digest"] != changed_manifest["digest"]
    assert changed_split["split_sha256"] != changed_manifest["split_sha256"]


def test_optional_decode_records_dimensions_and_rejects_corruption(tmp_path):
    manifest, split = _four_sequence_dataset(tmp_path, valid_jpegs=True)
    report = validate_crossing_dataset(manifest, split, decode_images=True)
    assert audit_crossing_dataset(report)["decoded_dimensions"] == [{"width": 6, "height": 4}]

    (tmp_path / "weather-negative" / "0-0.jpg").write_bytes(b"not-a-jpeg")
    with pytest.raises(CrossingDataError, match="cannot be decoded"):
        validate_crossing_dataset(manifest, split, decode_images=True)
