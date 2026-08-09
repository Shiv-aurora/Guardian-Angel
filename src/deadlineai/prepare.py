"""Deterministically prepare the aeb-v1 benchmark from the official CARLA sample."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from deadlineai.dataset import DatasetError
from deadlineai.media import ordered_image_paths

ARCHIVE_FILENAME = "DVS_PedX_CARLA_SAMPLE.tar.xz"
ARCHIVE_SHA256 = "73cfaf568b960f08936a925e86251e61072269cba39c347972a4e108b807be12"
SOURCE_ROOT_NAME = "Sample_Carla_simulator"
RGB_COMPONENTS = ("frames_dataset_rgb", "frames_dataset_weather_rgb")
FRAME_NAME = re.compile(r"^(\d+)-([01])\.jpg$")
WARN_WINDOW_FRAMES = 30


@dataclass(frozen=True, slots=True)
class PreparedDataset:
    manifest: Path
    annotations: tuple[Path, ...]
    sequence_count: int
    frame_count: int
    action_counts: dict[str, int]
    event_count: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_archive(path: Path) -> None:
    if not path.is_file():
        raise DatasetError(f"official CARLA sample archive does not exist: {path}")
    actual = sha256_file(path)
    if actual != ARCHIVE_SHA256:
        raise DatasetError(
            f"archive SHA-256 mismatch for {path}: expected {ARCHIVE_SHA256}, got {actual}"
        )


def _safe_extract_rgb(archive: Path, extraction_root: Path) -> None:
    """Extract only CARLA RGB members, never DVS members or archive metadata."""
    prefixes = tuple(f"{SOURCE_ROOT_NAME}/{component}/" for component in RGB_COMPONENTS)
    extraction_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, mode="r:xz") as source:
        members = [
            member for member in source if member.isfile() and member.name.startswith(prefixes)
        ]
        if not members:
            raise DatasetError("official sample archive contains no CARLA RGB frames")
        for member in members:
            relative = Path(member.name)
            if relative.is_absolute() or ".." in relative.parts:
                raise DatasetError(f"unsafe archive member path: {member.name}")
            destination = extraction_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            extracted = source.extractfile(member)
            if extracted is None:
                raise DatasetError(f"could not read archive member: {member.name}")
            with extracted, destination.open("wb") as output:
                shutil.copyfileobj(extracted, output)


def _ensure_rgb_extracted(archive: Path, extraction_root: Path) -> Path:
    source_root = extraction_root / SOURCE_ROOT_NAME
    if all((source_root / component).is_dir() for component in RGB_COMPONENTS):
        return source_root
    _safe_extract_rgb(archive, extraction_root)
    return source_root


def _crossing_segments(labels: list[int]) -> list[tuple[int, int]]:
    segments: list[tuple[int, int]] = []
    start: int | None = None
    for index, label in enumerate(labels):
        if label == 1 and start is None:
            start = index
        if label == 0 and start is not None:
            segments.append((start, index - 1))
            start = None
    if start is not None:
        segments.append((start, len(labels) - 1))
    return segments


def derive_actions(labels: list[int]) -> tuple[list[str], list[tuple[int, int, int, int]]]:
    """Apply the frozen CLEAR/WARN/BRAKE definition without model outputs or time assumptions."""
    actions = ["CLEAR"] * len(labels)
    derived_segments: list[tuple[int, int, int, int]] = []
    for start, end in _crossing_segments(labels):
        for index in range(start, end + 1):
            actions[index] = "BRAKE"
        warning_start = start
        candidates = 0
        index = start - 1
        while index >= 0 and labels[index] == 0 and candidates < WARN_WINDOW_FRAMES:
            actions[index] = "WARN"
            warning_start = index
            candidates += 1
            index -= 1
        derived_segments.append((start, end, warning_start, start - 1))
    return actions, derived_segments


def _annotation_document(sequence_id: str, paths: tuple[Path, ...]) -> dict[str, Any]:
    labels: list[int] = []
    for expected_index, path in enumerate(paths):
        match = FRAME_NAME.fullmatch(path.name)
        if match is None:
            raise DatasetError(f"unexpected DVS-PedX RGB frame filename: {path}")
        frame_index = int(match.group(1))
        if frame_index != expected_index:
            raise DatasetError(
                f"sequence {sequence_id}: expected frame {expected_index}, found {frame_index}"
            )
        labels.append(int(match.group(2)))

    actions, segments = derive_actions(labels)
    event_by_frame: dict[int, str] = {}
    events: list[dict[str, Any]] = []
    for number, (start, end, warning_start, warning_end) in enumerate(segments, start=1):
        event_id = f"{sequence_id}-crossing-{number:03d}"
        event_by_frame.update({index: event_id for index in range(start, end + 1)})
        events.append(
            {
                "end_frame": end,
                "expected_action": "BRAKE",
                "id": event_id,
                "source_crossing_label": 1,
                "start_frame": start,
                "warning_end_frame": warning_end,
                "warning_start_frame": warning_start,
            }
        )

    frames: list[dict[str, Any]] = []
    for frame_index, (path, label, action) in enumerate(zip(paths, labels, actions, strict=True)):
        event_id = event_by_frame.get(frame_index)
        frame: dict[str, Any] = {
            "expected_action": action,
            "frame_index": frame_index,
            "hazard_active": label == 1,
            "source_crossing_label": label,
            "source_frame_filename": path.name,
        }
        if event_id is not None:
            frame["event_id"] = event_id
            frame["hazard_start"] = False
            frame["hazard_end"] = any(
                event["id"] == event_id and frame_index == event["end_frame"] for event in events
            )
        frames.append(frame)

    # Set starts explicitly by ID so multiple crossing segments remain correct.
    starts = {event["id"]: event["start_frame"] for event in events}
    for frame in frames:
        if "event_id" in frame:
            frame["hazard_start"] = frame["frame_index"] == starts[frame["event_id"]]

    return {
        "annotation_definition": {
            "brake": "upstream crossing label 1",
            "clear": "all remaining frames",
            "source_time_available": False,
            "warn": "up to 30 immediately preceding label-0 frames per crossing segment",
        },
        "clip_id": sequence_id,
        "events": events,
        "frames": frames,
        "schema_version": 1,
        "source": {
            "dataset": "DVS-PedX",
            "label_semantics": {"0": "non-crossing", "1": "crossing"},
        },
    }


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def _write_deterministic(path: Path, content: bytes, *, force: bool) -> None:
    if path.exists():
        if path.read_bytes() == content:
            return
        if not force:
            raise DatasetError(f"refusing to replace nonmatching generated metadata: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def prepare_aeb_v1(
    *,
    archive: Path,
    extraction_root: Path,
    output_directory: Path,
    force: bool = False,
) -> PreparedDataset:
    """Reconstruct lightweight aeb-v1 metadata from the verified upstream archive."""
    archive = archive.expanduser().resolve()
    extraction_root = extraction_root.expanduser().resolve()
    output_directory = output_directory.expanduser().resolve()
    verify_archive(archive)
    source_root = _ensure_rgb_extracted(archive, extraction_root)

    annotation_paths: list[Path] = []
    manifest_clips: list[dict[str, Any]] = []
    action_counts = {"CLEAR": 0, "WARN": 0, "BRAKE": 0}
    frame_count = 0
    event_count = 0
    for component in RGB_COMPONENTS:
        for sequence in sorted(
            path for path in (source_root / component).iterdir() if path.is_dir()
        ):
            paths = ordered_image_paths(sequence, "*.jpg")
            annotation = _annotation_document(sequence.name, paths)
            annotation_path = output_directory / "annotations" / f"{sequence.name}.json"
            _write_deterministic(annotation_path, _json_bytes(annotation), force=force)
            annotation_paths.append(annotation_path)
            for frame in annotation["frames"]:
                action_counts[frame["expected_action"]] += 1
            frame_count += len(paths)
            event_count += len(annotation["events"])
            manifest_clips.append(
                {
                    "annotations": annotation_path.relative_to(output_directory).as_posix(),
                    "frame_glob": "*.jpg",
                    "id": sequence.name,
                    "image_sequence": Path(os.path.relpath(sequence, output_directory)).as_posix(),
                    "source_component": component,
                }
            )

    manifest = {
        "benchmark_definition": {
            "brake": "upstream crossing label 1",
            "clear": "remaining frames",
            "source_timestamps_available": False,
            "warn_preceding_label_0_frames": WARN_WINDOW_FRAMES,
        },
        "clips": manifest_clips,
        "dataset_name": "aeb-v1",
        "dataset_version": "1.0.0",
        "schema_version": 1,
        "source": {
            "archive": ARCHIVE_FILENAME,
            "archive_sha256": ARCHIVE_SHA256,
            "dataset": "DVS-PedX",
            "doi": "10.5281/zenodo.18226882",
            "license": "CC BY 4.0",
        },
    }
    manifest_path = output_directory / "manifest.json"
    _write_deterministic(manifest_path, _json_bytes(manifest), force=force)
    return PreparedDataset(
        manifest=manifest_path,
        annotations=tuple(annotation_paths),
        sequence_count=len(manifest_clips),
        frame_count=frame_count,
        action_counts=action_counts,
        event_count=event_count,
    )
