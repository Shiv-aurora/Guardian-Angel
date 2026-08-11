"""Reproducibly prepare crossing-v1 from the verified full DVS-PedX CARLA archive."""

from __future__ import annotations

import hashlib
import json
import os
import tarfile
import tempfile
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

from deadlineai.crossing.data import CrossingDataError, SourceCategory, parse_frame_filename

ARCHIVE_FILENAME = "DVS_PedX_CARLA_FULL.tar.xz"
ARCHIVE_SIZE_BYTES = 9_024_759_492
ARCHIVE_SHA256 = "c94f291d88a4dce058e0319ac2cdb497aec2f5d7042b04217072be3ad89df805"
ARCHIVE_MD5 = "a97a58fb1d87aa82cb81c69da6c5e777"
SOURCE_DOI = "10.5281/zenodo.18226882"
SOURCE_ROOT_NAME = "DVS_PedX_CARLA_FULL"
NOMINAL_FPS = 30.0
NOMINAL_FPS_PROVENANCE = (
    "DVS-PedX Scientific Data descriptor: the CARLA RGB camera recorded at 30 Hz"
)
DESCRIPTOR_DOI = "10.1038/s41597-026-06969-y"
DATASET_NAME = "crossing-v1"
DATASET_VERSION = "1.0.0"
PUBLISHED_SEQUENCE_COUNT = 198
PUBLISHED_FRAME_COUNT = 178_200
PUBLISHED_CATEGORY_SEQUENCE_COUNTS = {
    SourceCategory.STANDARD.value: 117,
    SourceCategory.ADVERSE_WEATHER.value: 81,
}
RGB_COMPONENTS = {
    "dataset_rgb": SourceCategory.STANDARD,
    "dataset_weather_rgb": SourceCategory.ADVERSE_WEATHER,
}


@dataclass(frozen=True, slots=True)
class ArchiveExpectation:
    filename: str
    size_bytes: int
    sha256: str
    md5: str


OFFICIAL_ARCHIVE = ArchiveExpectation(
    ARCHIVE_FILENAME,
    ARCHIVE_SIZE_BYTES,
    ARCHIVE_SHA256,
    ARCHIVE_MD5,
)


@dataclass(frozen=True, slots=True)
class ArchiveVerification:
    path: Path
    size_bytes: int
    sha256: str
    md5: str


@dataclass(frozen=True, slots=True)
class ExtractionSummary:
    source_root: Path
    archive_frame_count: int
    written_frame_count: int
    reused_frame_count: int


@dataclass(frozen=True, slots=True)
class PreparedCrossingSource:
    manifest: Path
    archive: Path | None
    source_root: Path
    sequence_count: int
    frame_count: int
    negative_frame_count: int
    positive_frame_count: int
    crossing_event_count: int
    category_counts: dict[str, dict[str, int]]
    published_count_discrepancies: dict[str, dict[str, int]]
    written_frame_count: int
    reused_frame_count: int


def _hash_archive(path: Path) -> ArchiveVerification:
    sha256 = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    size = 0
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            size += len(chunk)
            sha256.update(chunk)
            md5.update(chunk)
    return ArchiveVerification(path, size, sha256.hexdigest(), md5.hexdigest())


def _verify_archive_against(path: Path, expectation: ArchiveExpectation) -> ArchiveVerification:
    """Internal expectation hook used by focused tests; production uses OFFICIAL_ARCHIVE."""
    source_path = path.expanduser().resolve()
    if not source_path.is_file():
        raise CrossingDataError(f"official CARLA full archive does not exist: {source_path}")
    actual_size = source_path.stat().st_size
    if actual_size != expectation.size_bytes:
        raise CrossingDataError(
            f"archive size mismatch for {source_path}: expected {expectation.size_bytes}, "
            f"got {actual_size}"
        )
    actual = _hash_archive(source_path)
    if actual.sha256 != expectation.sha256:
        raise CrossingDataError(
            f"archive SHA-256 mismatch for {source_path}: expected {expectation.sha256}, "
            f"got {actual.sha256}"
        )
    if actual.md5 != expectation.md5:
        raise CrossingDataError(
            f"archive MD5 mismatch for {source_path}: expected {expectation.md5}, got {actual.md5}"
        )
    return actual


def verify_archive(path: str | Path) -> ArchiveVerification:
    """Verify exact official full-archive identity before extraction."""
    return _verify_archive_against(Path(path), OFFICIAL_ARCHIVE)


def _safe_member_parts(member: tarfile.TarInfo) -> tuple[str, ...]:
    pure_path = PurePosixPath(member.name)
    if pure_path.is_absolute() or ".." in pure_path.parts:
        raise CrossingDataError(f"unsafe archive member path: {member.name}")
    return pure_path.parts


def _target_frame_member(member: tarfile.TarInfo, parts: tuple[str, ...]) -> bool:
    if len(parts) < 2 or parts[0] != SOURCE_ROOT_NAME or parts[1] not in RGB_COMPONENTS:
        return False
    if member.isdir():
        return False
    if not member.isfile():
        raise CrossingDataError(f"RGB archive member is not a regular file: {member.name}")
    if PurePosixPath(parts[-1]).suffix.lower() not in {".jpg", ".jpeg"}:
        return False
    if len(parts) != 4:
        raise CrossingDataError(f"unexpected RGB archive member structure: {member.name}")
    parse_frame_filename(parts[-1])
    return True


def _streams_equal(source: BinaryIO, destination: Path) -> bool:
    with destination.open("rb") as existing:
        while True:
            left = source.read(1024 * 1024)
            right = existing.read(1024 * 1024)
            if left != right:
                return False
            if not left:
                return True


def _write_stream_atomically(source: BinaryIO, destination: Path) -> None:
    """Write one extracted member without exposing a partial destination file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            while chunk := source.read(1024 * 1024):
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
    except BaseException:
        with suppress(OSError):
            os.close(descriptor)
        temporary.unlink(missing_ok=True)
        raise


def _extract_verified_rgb(
    archive: Path,
    extraction_root: Path,
    *,
    overwrite: bool,
) -> ExtractionSummary:
    extraction_root = extraction_root.expanduser().resolve()
    extraction_root.mkdir(parents=True, exist_ok=True)
    resolved_root = extraction_root.resolve()
    frame_count = 0
    written = 0
    reused = 0
    # The archive has already passed its exact size and checksum verification.
    # Streaming mode is essential here: random access causes repeated XZ
    # decompression and makes extraction grow quadratically with archive size.
    with tarfile.open(archive, mode="r|xz") as source:
        seen_names: set[tuple[str, ...]] = set()
        for member in source:
            parts = _safe_member_parts(member)
            if not _target_frame_member(member, parts):
                continue
            if parts in seen_names:
                raise CrossingDataError(f"duplicate RGB archive member: {member.name}")
            seen_names.add(parts)
            frame_count += 1
            destination = extraction_root.joinpath(*parts)
            resolved_destination = destination.resolve()
            if not resolved_destination.is_relative_to(resolved_root):
                raise CrossingDataError(f"unsafe extraction destination: {destination}")
            extracted = source.extractfile(member)
            if extracted is None:
                raise CrossingDataError(f"could not read archive member: {member.name}")
            with extracted:
                if destination.is_symlink():
                    raise CrossingDataError(
                        f"refusing to replace symlinked extracted path: {destination}"
                    )
                if destination.exists() and not destination.is_file():
                    raise CrossingDataError(
                        f"refusing to replace non-regular extracted path: {destination}"
                    )
                if destination.exists() and not overwrite:
                    if not _streams_equal(extracted, destination):
                        raise CrossingDataError(
                            f"refusing to overwrite nonmatching extracted frame: {destination}"
                        )
                    reused += 1
                    continue
                _write_stream_atomically(extracted, destination)
                written += 1
    if frame_count == 0:
        raise CrossingDataError("official full archive contains no CARLA RGB frames")
    return ExtractionSummary(
        extraction_root / SOURCE_ROOT_NAME,
        frame_count,
        written,
        reused,
    )


def extract_rgb_frames(
    archive: str | Path,
    extraction_root: str | Path,
    *,
    overwrite: bool = False,
) -> ExtractionSummary:
    """Verify and selectively extract only regular RGB JPEG frames."""
    archive_path = Path(archive).expanduser().resolve()
    verify_archive(archive_path)
    return _extract_verified_rgb(archive_path, Path(extraction_root), overwrite=overwrite)


def _scan_sequence(sequence: Path) -> tuple[int, int, int, int]:
    candidates = sorted(
        path
        for path in sequence.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
    )
    if not candidates:
        raise CrossingDataError(f"source sequence contains no JPEG frames: {sequence}")
    indexed: list[tuple[int, int]] = []
    seen_indices: set[int] = set()
    for path in candidates:
        if path.is_symlink():
            raise CrossingDataError(f"source frame must be a regular file, not a symlink: {path}")
        index, label = parse_frame_filename(path.name)
        if index in seen_indices:
            raise CrossingDataError(f"duplicate source frame index {index} in {sequence}")
        seen_indices.add(index)
        indexed.append((index, label))
    indexed.sort(key=lambda item: item[0])
    actual_indices = [index for index, _ in indexed]
    if actual_indices != list(range(len(indexed))):
        raise CrossingDataError(
            f"source sequence frame indices are not contiguous from 0: {sequence}"
        )
    ordered_labels = [label for _, label in indexed]
    events = sum(
        label == 1 and (index == 0 or ordered_labels[index - 1] == 0)
        for index, label in enumerate(ordered_labels)
    )
    positives = sum(ordered_labels)
    return len(ordered_labels), len(ordered_labels) - positives, positives, events


def _canonical_json(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()


def _write_matching_or_new(path: Path, content: bytes) -> None:
    if path.exists():
        if not path.is_file() or path.read_bytes() != content:
            raise CrossingDataError(f"refusing to replace nonmatching generated metadata: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def _published_discrepancies(
    sequence_count: int,
    frame_count: int,
    category_counts: Mapping[str, Mapping[str, int]],
) -> dict[str, dict[str, int]]:
    discrepancies: dict[str, dict[str, int]] = {}
    if sequence_count != PUBLISHED_SEQUENCE_COUNT:
        discrepancies["sequences"] = {
            "expected": PUBLISHED_SEQUENCE_COUNT,
            "actual": sequence_count,
        }
    if frame_count != PUBLISHED_FRAME_COUNT:
        discrepancies["frames"] = {"expected": PUBLISHED_FRAME_COUNT, "actual": frame_count}
    for category, expected in PUBLISHED_CATEGORY_SEQUENCE_COUNTS.items():
        actual = category_counts[category]["sequences"]
        if actual != expected:
            discrepancies[f"{category}_sequences"] = {"expected": expected, "actual": actual}
    return discrepancies


def build_manifest(source_root: str | Path, output_path: str | Path) -> PreparedCrossingSource:
    """Inventory extracted source frames and write the deterministic crossing-v1 manifest."""
    root = Path(source_root).expanduser().resolve()
    if root.name != SOURCE_ROOT_NAME or not root.is_dir():
        raise CrossingDataError(f"expected extracted source root {SOURCE_ROOT_NAME!r}: {root}")
    manifest_path = Path(output_path).expanduser().resolve()
    sequence_documents: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    sequence_count = frame_count = negative_count = positive_count = event_count = 0
    category_counts = {category.value: {"sequences": 0, "frames": 0} for category in SourceCategory}
    for component, category in RGB_COMPONENTS.items():
        component_root = root / component
        if not component_root.is_dir():
            raise CrossingDataError(f"required RGB source component is missing: {component_root}")
        sequences = sorted(path for path in component_root.iterdir() if path.is_dir())
        if not sequences:
            raise CrossingDataError(f"RGB source component contains no sequences: {component_root}")
        for sequence in sequences:
            if sequence.is_symlink():
                raise CrossingDataError(f"source sequence must not be a symlink: {sequence}")
            if sequence.name in seen_ids:
                raise CrossingDataError(f"duplicate source sequence id: {sequence.name}")
            seen_ids.add(sequence.name)
            frames, negatives, positives, events = _scan_sequence(sequence)
            relative = Path(os.path.relpath(sequence, manifest_path.parent)).as_posix()
            sequence_documents.append(
                {
                    "id": sequence.name,
                    "image_sequence": relative,
                    "source_category": category.value,
                    "source_component": component,
                    "source_sequence_id": sequence.name,
                }
            )
            sequence_count += 1
            frame_count += frames
            negative_count += negatives
            positive_count += positives
            event_count += events
            category_counts[category.value]["sequences"] += 1
            category_counts[category.value]["frames"] += frames

    manifest = {
        "dataset_name": DATASET_NAME,
        "dataset_version": DATASET_VERSION,
        "label_semantics": {
            "0": "not crossing in the current frame",
            "1": "at least one pedestrian actively crossing in the current frame",
            "derived_actions": False,
            "future_labels_used": False,
        },
        "nominal_fps": NOMINAL_FPS,
        "schema_version": 1,
        "sequences": sequence_documents,
        "source": {
            "archive_filename": ARCHIVE_FILENAME,
            "archive_md5": ARCHIVE_MD5,
            "archive_sha256": ARCHIVE_SHA256,
            "archive_size_bytes": ARCHIVE_SIZE_BYTES,
            "dataset": "DVS-PedX",
            "doi": SOURCE_DOI,
            "license": "CC BY 4.0",
            "rgb_components": {
                component: category.value for component, category in RGB_COMPONENTS.items()
            },
        },
        "timing_provenance": {
            "descriptor_doi": DESCRIPTOR_DOI,
            "fps": NOMINAL_FPS,
            "kind": "nominal_frame_rate",
            "per_frame_source_timestamps": False,
            "statement": NOMINAL_FPS_PROVENANCE,
        },
    }
    _write_matching_or_new(manifest_path, _canonical_json(manifest))
    discrepancies = _published_discrepancies(sequence_count, frame_count, category_counts)
    return PreparedCrossingSource(
        manifest=manifest_path,
        archive=None,
        source_root=root,
        sequence_count=sequence_count,
        frame_count=frame_count,
        negative_frame_count=negative_count,
        positive_frame_count=positive_count,
        crossing_event_count=event_count,
        category_counts=category_counts,
        published_count_discrepancies=discrepancies,
        written_frame_count=0,
        reused_frame_count=0,
    )


def prepare_crossing_v1(
    *,
    archive: str | Path,
    extraction_root: str | Path,
    output_directory: str | Path,
    overwrite_extracted: bool = False,
) -> PreparedCrossingSource:
    """Verify, selectively extract, inventory, and freeze the full task-aligned source."""
    archive_path = Path(archive).expanduser().resolve()
    verify_archive(archive_path)
    extraction = _extract_verified_rgb(
        archive_path,
        Path(extraction_root),
        overwrite=overwrite_extracted,
    )
    prepared = build_manifest(extraction.source_root, Path(output_directory) / "manifest.json")
    return PreparedCrossingSource(
        manifest=prepared.manifest,
        archive=archive_path,
        source_root=prepared.source_root,
        sequence_count=prepared.sequence_count,
        frame_count=prepared.frame_count,
        negative_frame_count=prepared.negative_frame_count,
        positive_frame_count=prepared.positive_frame_count,
        crossing_event_count=prepared.crossing_event_count,
        category_counts=prepared.category_counts,
        published_count_discrepancies=prepared.published_count_discrepancies,
        written_frame_count=extraction.written_frame_count,
        reused_frame_count=extraction.reused_frame_count,
    )
