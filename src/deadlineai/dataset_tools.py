"""Read-only dataset validation, auditing, video inspection, and fingerprinting."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from deadlineai.dataset import (
    ClipAnnotations,
    ClipSpec,
    DatasetError,
    DatasetManifest,
    derive_hazard_events,
    load_annotations,
    load_manifest,
)
from deadlineai.media import inspect_rgb_image, ordered_image_paths
from deadlineai.telemetry import TelemetrySeries, load_telemetry


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    reported_frame_count: int | None
    fps: float | None
    duration_ms: float | None
    width: int | None
    height: int | None
    media_type: str = "video"


@dataclass(frozen=True, slots=True)
class DatasetValidationReport:
    manifest: DatasetManifest
    videos: dict[str, VideoMetadata]
    annotations: dict[str, ClipAnnotations]
    telemetry: dict[str, TelemetrySeries]


def inspect_video(path: str | Path) -> VideoMetadata:
    source_path = Path(path).expanduser().resolve()
    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        capture.release()
        raise DatasetError(f"video cannot be opened for metadata inspection: {source_path}")
    try:
        raw_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        raw_fps = float(capture.get(cv2.CAP_PROP_FPS))
        raw_width = float(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        raw_height = float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()

    frame_count = round(raw_count) if raw_count > 0 else None
    fps = raw_fps if raw_fps > 0 else None
    width = round(raw_width) if raw_width > 0 else None
    height = round(raw_height) if raw_height > 0 else None
    duration_ms = frame_count * 1000.0 / fps if frame_count is not None and fps else None
    return VideoMetadata(frame_count, fps, duration_ms, width, height)


def inspect_image_sequence(directory: Path, frame_glob: str) -> VideoMetadata:
    """Validate every source image without assigning an invented timebase."""
    paths = ordered_image_paths(directory, frame_glob)
    dimensions = {inspect_rgb_image(path) for path in paths}
    if len(dimensions) != 1:
        raise DatasetError(f"image sequence has inconsistent frame dimensions: {directory}")
    width, height = next(iter(dimensions))
    return VideoMetadata(len(paths), None, None, width, height, "image_sequence")


def inspect_clip_media(clip: ClipSpec) -> VideoMetadata:
    if clip.image_sequence is not None:
        return inspect_image_sequence(clip.image_sequence, clip.frame_glob)
    assert clip.video is not None
    return inspect_video(clip.video)


def _validate_annotation_bounds(
    clip_id: str,
    annotations: ClipAnnotations,
    video: VideoMetadata,
) -> None:
    for annotation in annotations.frames:
        if (
            annotation.frame_index is not None
            and video.reported_frame_count is not None
            and annotation.frame_index >= video.reported_frame_count
        ):
            raise DatasetError(
                f"clip {clip_id}: annotation frame_index {annotation.frame_index} is beyond "
                f"reported video frame count {video.reported_frame_count}"
            )
        if (
            annotation.timestamp_ms is not None
            and video.duration_ms is not None
            and annotation.timestamp_ms > video.duration_ms + 1e-6
        ):
            raise DatasetError(
                f"clip {clip_id}: annotation timestamp_ms {annotation.timestamp_ms} is beyond "
                f"reported video duration {video.duration_ms:.3f} ms"
            )
        bbox = annotation.ground_truth_bbox_xyxy
        if bbox is not None:
            if video.width is not None and bbox[2] > video.width:
                raise DatasetError(
                    f"clip {clip_id}: ground-truth bbox exceeds video width {video.width}"
                )
            if video.height is not None and bbox[3] > video.height:
                raise DatasetError(
                    f"clip {clip_id}: ground-truth bbox exceeds video height {video.height}"
                )

    for event in annotations.events:
        for field_name, field_value in (
            ("start_frame", event.start_frame),
            ("end_frame", event.end_frame),
        ):
            if (
                field_value is not None
                and video.reported_frame_count is not None
                and field_value >= video.reported_frame_count
            ):
                raise DatasetError(
                    f"clip {clip_id}: event {event.id!r} {field_name} {field_value} is beyond "
                    f"reported video frame count {video.reported_frame_count}"
                )
        for field_name, field_value in (
            ("start_timestamp_ms", event.start_timestamp_ms),
            ("end_timestamp_ms", event.end_timestamp_ms),
        ):
            if (
                field_value is not None
                and video.duration_ms is not None
                and field_value > video.duration_ms + 1e-6
            ):
                raise DatasetError(
                    f"clip {clip_id}: event {event.id!r} {field_name} is beyond reported "
                    "video duration"
                )


def _validate_hazard_transitions(clip_id: str, annotations: ClipAnnotations) -> None:
    # Explicit event ranges or stable event IDs are authoritative and may accompany sparse frame
    # labels. Pairing is required only when transitions are the sole event representation.
    if annotations.events or any(frame.event_id for frame in annotations.frames):
        return
    ordered = sorted(
        annotations.frames,
        key=lambda item: (
            item.frame_index if item.frame_index is not None else float("inf"),
            item.timestamp_ms if item.timestamp_ms is not None else float("inf"),
        ),
    )
    active = False
    for annotation in ordered:
        location = (
            f"frame {annotation.frame_index}"
            if annotation.frame_index is not None
            else f"timestamp {annotation.timestamp_ms} ms"
        )
        if annotation.hazard_start:
            if active:
                raise DatasetError(f"clip {clip_id}: nested hazard_start at {location}")
            active = True
        if annotation.hazard_end:
            if not active:
                raise DatasetError(f"clip {clip_id}: hazard_end without hazard_start at {location}")
            active = False
    if active:
        raise DatasetError(f"clip {clip_id}: hazard_start has no matching hazard_end")


def validate_dataset_files(path: str | Path) -> DatasetValidationReport:
    """Validate source structure and video-relative bounds without running inference."""
    manifest = load_manifest(path, require_files=True)
    videos: dict[str, VideoMetadata] = {}
    annotations_by_clip: dict[str, ClipAnnotations] = {}
    telemetry_by_clip: dict[str, TelemetrySeries] = {}

    for clip in manifest.clips:
        video = inspect_clip_media(clip)
        annotations = load_annotations(clip.annotations, expected_clip_id=clip.id)
        _validate_annotation_bounds(clip.id, annotations, video)
        _validate_hazard_transitions(clip.id, annotations)
        videos[clip.id] = video
        annotations_by_clip[clip.id] = annotations
        if clip.telemetry is not None:
            telemetry = load_telemetry(clip.telemetry)
            if not telemetry.samples:
                raise DatasetError(f"clip {clip.id}: referenced telemetry file contains no samples")
            telemetry_by_clip[clip.id] = telemetry

    return DatasetValidationReport(
        manifest=manifest,
        videos=videos,
        annotations=annotations_by_clip,
        telemetry=telemetry_by_clip,
    )


def audit_dataset(path: str | Path) -> dict[str, Any]:
    """Summarize supplied labels and media metadata without running inference."""
    report = validate_dataset_files(path)
    action_counts = {"CLEAR": 0, "WARN": 0, "BRAKE": 0}
    annotated_frames = 0
    person_present_frames = 0
    person_absent_frames = 0
    hazard_events = 0
    telemetry_rows = 0
    clips_missing_bboxes: list[str] = []
    clips_without_bboxes: list[str] = []
    ground_truth_bbox_frames = 0
    clips_without_telemetry: list[str] = []
    clips_missing_optional_telemetry_fields: list[str] = []
    optional_fields_by_clip: dict[str, list[str]] = {}
    clip_summaries: list[dict[str, Any]] = []

    for clip in report.manifest.clips:
        annotations = report.annotations[clip.id]
        video = report.videos[clip.id]
        annotated_frames += len(annotations.frames)
        present = sum(frame.person_present is True for frame in annotations.frames)
        absent = sum(frame.person_present is False for frame in annotations.frames)
        person_present_frames += present
        person_absent_frames += absent
        for frame in annotations.frames:
            if frame.expected_action is not None:
                action_counts[frame.expected_action.value] += 1
        event_count = len(derive_hazard_events(annotations))
        hazard_events += event_count
        if any(
            frame.person_present is True and frame.ground_truth_bbox_xyxy is None
            for frame in annotations.frames
        ):
            clips_missing_bboxes.append(clip.id)
        clip_bbox_count = sum(
            frame.ground_truth_bbox_xyxy is not None for frame in annotations.frames
        )
        ground_truth_bbox_frames += clip_bbox_count
        if clip_bbox_count == 0:
            clips_without_bboxes.append(clip.id)

        telemetry = report.telemetry.get(clip.id)
        if telemetry is None:
            clips_without_telemetry.append(clip.id)
            optional_fields_by_clip[clip.id] = []
            telemetry_count = 0
        else:
            telemetry_count = len(telemetry.samples)
            telemetry_rows += telemetry_count
            field_sets = [
                {
                    *sample.extras,
                    *({"distance_m"} if sample.distance_m is not None else set()),
                    *({"relative_speed_mps"} if sample.relative_speed_mps is not None else set()),
                }
                for sample in telemetry.samples
            ]
            optional_fields = sorted(set().union(*field_sets))
            optional_fields_by_clip[clip.id] = optional_fields
            if not optional_fields or any(fields != set(optional_fields) for fields in field_sets):
                clips_missing_optional_telemetry_fields.append(clip.id)

        clip_summaries.append(
            {
                "clip_id": clip.id,
                "media_type": clip.media_type,
                "reported_frame_count": video.reported_frame_count,
                "duration_ms": video.duration_ms,
                "annotated_frames": len(annotations.frames),
                "hazard_events": event_count,
                "telemetry_rows": telemetry_count,
            }
        )

    durations = [video.duration_ms for video in report.videos.values()]
    frame_counts = [video.reported_frame_count for video in report.videos.values()]
    return {
        "schema_version": 1,
        "dataset_identifier": report.manifest.identifier,
        "clip_count": len(report.manifest.clips),
        "total_video_duration_ms": (
            sum(value for value in durations if value is not None)
            if all(value is not None for value in durations)
            else None
        ),
        "source_time_available": all(value is not None for value in durations),
        "reported_total_frame_count": (
            sum(value for value in frame_counts if value is not None)
            if all(value is not None for value in frame_counts)
            else None
        ),
        "annotated_frame_count": annotated_frames,
        "person_present_frames": person_present_frames,
        "person_absent_frames": person_absent_frames,
        "expected_action_counts": action_counts,
        "hazard_event_count": hazard_events,
        "telemetry_row_count": telemetry_rows,
        "clips_missing_optional_bounding_boxes": sorted(clips_missing_bboxes),
        "clips_without_ground_truth_bounding_boxes": sorted(clips_without_bboxes),
        "ground_truth_bounding_box_frame_count": ground_truth_bbox_frames,
        "clips_without_telemetry": sorted(clips_without_telemetry),
        "clips_missing_optional_telemetry_fields": sorted(clips_missing_optional_telemetry_fields),
        "optional_telemetry_fields_by_clip": optional_fields_by_clip,
        "clips": clip_summaries,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def compute_dataset_fingerprint(
    manifest_or_path: DatasetManifest | str | Path,
) -> dict[str, Any]:
    """Hash every source byte and combine canonical relative-path records deterministically."""
    manifest = (
        manifest_or_path
        if isinstance(manifest_or_path, DatasetManifest)
        else load_manifest(manifest_or_path, require_files=True)
    )
    root = manifest.source_path.parent
    source_entries: list[tuple[str | None, str, Path]] = [(None, "manifest", manifest.source_path)]
    for clip in manifest.clips:
        source_entries.append((clip.id, "annotations", clip.annotations))
        if clip.video is not None:
            source_entries.append((clip.id, "video", clip.video))
        else:
            assert clip.image_sequence is not None
            source_entries.extend(
                (clip.id, "image_frame", path)
                for path in ordered_image_paths(clip.image_sequence, clip.frame_glob)
            )
        if clip.telemetry is not None:
            source_entries.append((clip.id, "telemetry", clip.telemetry))

    files = [
        {
            "clip_id": clip_id,
            "role": role,
            "path": Path(os.path.relpath(path, root)).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
        for clip_id, role, path in source_entries
    ]
    files.sort(key=lambda item: (item["role"], item["clip_id"] or "", item["path"]))
    canonical = {
        "schema_version": 1,
        "dataset_identifier": manifest.identifier,
        "files": files,
    }
    canonical_bytes = json.dumps(
        canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return {
        "algorithm": "sha256",
        "dataset_identifier": manifest.identifier,
        "digest": hashlib.sha256(canonical_bytes).hexdigest(),
        "files": files,
    }
