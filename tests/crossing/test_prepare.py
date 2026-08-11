import hashlib
import io
import json
import tarfile

import pytest

import deadlineai.crossing.prepare as prepare_module
from deadlineai.crossing.data import CrossingDataError, load_crossing_sources
from deadlineai.crossing.prepare import (
    ARCHIVE_FILENAME,
    ARCHIVE_MD5,
    ARCHIVE_SHA256,
    ARCHIVE_SIZE_BYTES,
    SOURCE_DOI,
    ArchiveExpectation,
    _verify_archive_against,
    build_manifest,
    extract_rgb_frames,
    prepare_crossing_v1,
    verify_archive,
)


def _add_bytes(archive, name, content):
    member = tarfile.TarInfo(name)
    member.size = len(content)
    member.mode = 0o644
    member.mtime = 0
    archive.addfile(member, io.BytesIO(content))


def _write_archive(path, *, traversal=False, symlink=False, gap=False):
    root = prepare_module.SOURCE_ROOT_NAME
    with tarfile.open(path, "w:xz") as archive:
        standard_labels = [0, 1, 1, 0, 1]
        for index, label in enumerate(standard_labels):
            source_index = index + 1 if gap and index == len(standard_labels) - 1 else index
            _add_bytes(
                archive,
                f"{root}/dataset_rgb/seq-standard/{source_index}-{label}.jpg",
                f"standard-{source_index}-{label}".encode(),
            )
        for index, label in enumerate([0, 0]):
            _add_bytes(
                archive,
                f"{root}/dataset_weather_rgb/seq-weather/{index}-{label}.jpg",
                f"weather-{index}-{label}".encode(),
            )
        _add_bytes(archive, f"{root}/dataset_rgb/.DS_Store", b"ignored metadata")
        _add_bytes(archive, f"{root}/dataset_dvs/seq-standard/0-0.png", b"ignored dvs")
        if traversal:
            _add_bytes(archive, f"{root}/dataset_rgb/../../escaped.jpg", b"unsafe")
        if symlink:
            member = tarfile.TarInfo(f"{root}/dataset_rgb/seq-link/0-0.jpg")
            member.type = tarfile.SYMTYPE
            member.linkname = "../../outside"
            archive.addfile(member)
    return path


def _expectation(path):
    content = path.read_bytes()
    return ArchiveExpectation(
        filename=path.name,
        size_bytes=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
        md5=hashlib.md5(content, usedforsecurity=False).hexdigest(),
    )


def _allow_test_archive(monkeypatch, archive):
    expectation = _expectation(archive)
    monkeypatch.setattr(
        prepare_module,
        "verify_archive",
        lambda path: _verify_archive_against(path, expectation),
    )


def test_official_archive_identity_is_frozen_and_tiny_files_fail_production_defaults(tmp_path):
    assert ARCHIVE_FILENAME == "DVS_PedX_CARLA_FULL.tar.xz"
    assert ARCHIVE_SIZE_BYTES == 9_024_759_492
    assert ARCHIVE_SHA256 == "c94f291d88a4dce058e0319ac2cdb497aec2f5d7042b04217072be3ad89df805"
    assert ARCHIVE_MD5 == "a97a58fb1d87aa82cb81c69da6c5e777"
    assert SOURCE_DOI == "10.5281/zenodo.18226882"
    tiny = _write_archive(tmp_path / ARCHIVE_FILENAME)

    with pytest.raises(CrossingDataError, match="archive size mismatch"):
        verify_archive(tiny)


def test_internal_verifier_checks_size_sha256_and_md5_for_synthetic_fixture(tmp_path):
    archive = _write_archive(tmp_path / "fixture.tar.xz")
    expectation = _expectation(archive)

    verified = _verify_archive_against(archive, expectation)

    assert verified.size_bytes == expectation.size_bytes
    assert verified.sha256 == expectation.sha256
    assert verified.md5 == expectation.md5
    wrong_sha = ArchiveExpectation(
        expectation.filename,
        expectation.size_bytes,
        "0" * 64,
        expectation.md5,
    )
    with pytest.raises(CrossingDataError, match="SHA-256 mismatch"):
        _verify_archive_against(archive, wrong_sha)


def test_selective_extraction_writes_only_rgb_frames_and_is_idempotent(tmp_path, monkeypatch):
    archive = _write_archive(tmp_path / "fixture.tar.xz")
    original_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
    _allow_test_archive(monkeypatch, archive)
    extraction_root = tmp_path / "extracted"

    first = extract_rgb_frames(archive, extraction_root)
    second = extract_rgb_frames(archive, extraction_root)

    assert first.archive_frame_count == 7
    assert first.written_frame_count == 7
    assert first.reused_frame_count == 0
    assert second.written_frame_count == 0
    assert second.reused_frame_count == 7
    assert len(list(extraction_root.rglob("*.jpg"))) == 7
    assert not list(extraction_root.rglob("*.png"))
    assert not list(extraction_root.rglob(".DS_Store"))
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == original_hash


def test_selective_extraction_uses_single_pass_xz_streaming(tmp_path, monkeypatch):
    archive = _write_archive(tmp_path / "fixture.tar.xz")
    _allow_test_archive(monkeypatch, archive)
    original_open = prepare_module.tarfile.open
    observed_modes = []

    def recording_open(*args, **kwargs):
        observed_modes.append(kwargs.get("mode"))
        return original_open(*args, **kwargs)

    monkeypatch.setattr(prepare_module.tarfile, "open", recording_open)

    result = extract_rgb_frames(archive, tmp_path / "extracted")

    assert result.archive_frame_count == 7
    assert observed_modes == ["r|xz"]


def test_extraction_refuses_nonmatching_existing_frames_unless_explicitly_overwritten(
    tmp_path, monkeypatch
):
    archive = _write_archive(tmp_path / "fixture.tar.xz")
    _allow_test_archive(monkeypatch, archive)
    extraction_root = tmp_path / "extracted"
    extract_rgb_frames(archive, extraction_root)
    frame = (
        extraction_root
        / prepare_module.SOURCE_ROOT_NAME
        / "dataset_rgb"
        / "seq-standard"
        / "0-0.jpg"
    )
    original = b"standard-0-0"
    frame.write_bytes(b"locally modified")

    with pytest.raises(CrossingDataError, match="refusing to overwrite nonmatching"):
        extract_rgb_frames(archive, extraction_root)

    extract_rgb_frames(archive, extraction_root, overwrite=True)
    assert frame.read_bytes() == original


@pytest.mark.parametrize(("option", "message"), [("traversal", "unsafe"), ("symlink", "regular")])
def test_extraction_rejects_traversal_and_nonregular_rgb_members(
    tmp_path, monkeypatch, option, message
):
    archive = _write_archive(
        tmp_path / f"{option}.tar.xz",
        traversal=option == "traversal",
        symlink=option == "symlink",
    )
    _allow_test_archive(monkeypatch, archive)

    with pytest.raises(CrossingDataError, match=message):
        extract_rgb_frames(archive, tmp_path / "extracted")

    assert not (tmp_path / "escaped.jpg").exists()


def test_prepare_builds_deterministic_task_aligned_manifest_and_reports_counts(
    tmp_path, monkeypatch
):
    archive = _write_archive(tmp_path / "fixture.tar.xz")
    _allow_test_archive(monkeypatch, archive)
    extraction_root = tmp_path / "source"
    output = tmp_path / "crossing-v1"

    first = prepare_crossing_v1(
        archive=archive,
        extraction_root=extraction_root,
        output_directory=output,
    )
    manifest_bytes = first.manifest.read_bytes()
    second = prepare_crossing_v1(
        archive=archive,
        extraction_root=extraction_root,
        output_directory=output,
    )

    assert first.sequence_count == 2
    assert first.frame_count == 7
    assert first.negative_frame_count == 4
    assert first.positive_frame_count == 3
    assert first.crossing_event_count == 2
    assert first.category_counts == {
        "standard": {"sequences": 1, "frames": 5},
        "adverse_weather": {"sequences": 1, "frames": 2},
    }
    assert first.published_count_discrepancies["sequences"] == {
        "expected": 198,
        "actual": 2,
    }
    assert second.reused_frame_count == 7
    assert second.manifest.read_bytes() == manifest_bytes

    document = json.loads(manifest_bytes)
    assert document["dataset_name"] == "crossing-v1"
    assert document["nominal_fps"] == 30.0
    assert document["timing_provenance"]["kind"] == "nominal_frame_rate"
    assert document["timing_provenance"]["per_frame_source_timestamps"] is False
    assert document["label_semantics"]["derived_actions"] is False
    assert document["label_semantics"]["future_labels_used"] is False
    assert {sequence["source_category"] for sequence in document["sequences"]} == {
        "standard",
        "adverse_weather",
    }
    loaded = load_crossing_sources(first.manifest)
    assert len(loaded.sequences) == 2
    assert all(sequence.image_sequence.is_dir() for sequence in loaded.sequences)


def test_manifest_builder_refuses_gaps_duplicate_ids_and_mismatched_existing_output(tmp_path):
    source_root = tmp_path / prepare_module.SOURCE_ROOT_NAME
    standard = source_root / "dataset_rgb" / "same-id"
    adverse = source_root / "dataset_weather_rgb" / "other-id"
    standard.mkdir(parents=True)
    adverse.mkdir(parents=True)
    (standard / "0-0.jpg").write_bytes(b"zero")
    (standard / "2-1.jpg").write_bytes(b"gap")
    (adverse / "0-0.jpg").write_bytes(b"negative")
    manifest = tmp_path / "output" / "manifest.json"

    with pytest.raises(CrossingDataError, match="not contiguous"):
        build_manifest(source_root, manifest)

    (standard / "2-1.jpg").rename(standard / "1-1.jpg")
    prepared = build_manifest(source_root, manifest)
    manifest.write_text("{}\n", encoding="utf-8")
    with pytest.raises(CrossingDataError, match="refusing to replace nonmatching"):
        build_manifest(source_root, manifest)

    manifest.unlink()
    duplicate = source_root / "dataset_weather_rgb" / "same-id"
    adverse.rename(duplicate)
    with pytest.raises(CrossingDataError, match="duplicate source sequence id"):
        build_manifest(source_root, manifest)
    assert prepared.frame_count == 3
