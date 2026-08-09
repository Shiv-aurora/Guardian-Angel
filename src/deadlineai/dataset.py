"""Manifest and annotation parsing for external benchmark datasets."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from deadlineai.decision import Action


class DatasetError(ValueError):
    """Raised when benchmark input does not satisfy the documented contract."""


@dataclass(frozen=True, slots=True)
class ClipSpec:
    id: str
    annotations: Path
    video: Path | None = None
    image_sequence: Path | None = None
    frame_glob: str = "*.jpg"
    telemetry: Path | None = None

    @property
    def media_type(self) -> str:
        return "image_sequence" if self.image_sequence is not None else "video"

    @property
    def media_path(self) -> Path:
        path = self.image_sequence if self.image_sequence is not None else self.video
        if path is None:  # Defensive: the manifest parser enforces exactly one media source.
            raise DatasetError(f"clip {self.id!r} has no media source")
        return path


@dataclass(frozen=True, slots=True)
class DatasetManifest:
    schema_version: int
    dataset_name: str
    dataset_version: str | None
    clips: tuple[ClipSpec, ...]
    source_path: Path

    @property
    def identifier(self) -> str:
        if self.dataset_version:
            return f"{self.dataset_name}@{self.dataset_version}"
        return self.dataset_name


@dataclass(frozen=True, slots=True)
class FrameAnnotation:
    frame_index: int | None
    timestamp_ms: float | None
    person_present: bool | None = None
    expected_action: Action | None = None
    ground_truth_bbox_xyxy: tuple[float, float, float, float] | None = None
    hazard_start: bool = False
    hazard_end: bool = False
    hazard_active: bool | None = None
    event_id: str | None = None
    source_crossing_label: int | None = None
    source_frame_filename: str | None = None


@dataclass(frozen=True, slots=True)
class HazardEvent:
    id: str
    start_frame: int | None
    end_frame: int | None
    start_timestamp_ms: float | None
    end_timestamp_ms: float | None
    expected_action: Action = Action.BRAKE

    def contains(self, frame_index: int, timestamp_ms: float | None) -> bool:
        by_frame = (
            self.start_frame is not None
            and self.end_frame is not None
            and self.start_frame <= frame_index <= self.end_frame
        )
        by_time = (
            timestamp_ms is not None
            and self.start_timestamp_ms is not None
            and self.end_timestamp_ms is not None
            and self.start_timestamp_ms <= timestamp_ms <= self.end_timestamp_ms
        )
        return by_frame or by_time


@dataclass(frozen=True, slots=True)
class ClipAnnotations:
    schema_version: int
    clip_id: str
    frames: tuple[FrameAnnotation, ...]
    events: tuple[HazardEvent, ...]

    def by_frame_index(self) -> dict[int, FrameAnnotation]:
        return {
            annotation.frame_index: annotation
            for annotation in self.frames
            if annotation.frame_index is not None
        }


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DatasetError(f"required file does not exist: {path}") from exc
    except json.JSONDecodeError as exc:
        raise DatasetError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise DatasetError(f"expected a JSON object in {path}")
    return value


def _required_string(data: dict[str, Any], key: str, *, context: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DatasetError(f"{context}.{key} must be a nonempty string")
    return value


def _optional_number(data: dict[str, Any], key: str, *, context: str) -> float | None:
    value = data.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise DatasetError(f"{context}.{key} must be numeric when provided")
    result = float(value)
    if result < 0:
        raise DatasetError(f"{context}.{key} must be nonnegative")
    return result


def _optional_index(data: dict[str, Any], key: str, *, context: str) -> int | None:
    value = data.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DatasetError(f"{context}.{key} must be a nonnegative integer when provided")
    return value


def _parse_action(value: Any, *, context: str) -> Action | None:
    if value is None:
        return None
    try:
        return Action(value)
    except (TypeError, ValueError) as exc:
        raise DatasetError(f"{context} must be CLEAR, WARN, or BRAKE") from exc


def _parse_bbox(value: Any, *, context: str) -> tuple[float, float, float, float] | None:
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != 4:
        raise DatasetError(f"{context} must contain four numbers")
    if any(isinstance(item, bool) or not isinstance(item, int | float) for item in value):
        raise DatasetError(f"{context} must contain four numbers")
    x_min, y_min, x_max, y_max = (float(item) for item in value)
    if min(x_min, y_min, x_max, y_max) < 0 or x_min >= x_max or y_min >= y_max:
        raise DatasetError(f"{context} must be a valid nonnegative XYXY box")
    return x_min, y_min, x_max, y_max


def load_manifest(path: str | Path, *, require_files: bool = True) -> DatasetManifest:
    source_path = Path(path).expanduser().resolve()
    data = _read_json_object(source_path)
    schema_version = data.get("schema_version")
    if schema_version != 1:
        raise DatasetError("manifest.schema_version must be 1")
    dataset_name = _required_string(data, "dataset_name", context="manifest")
    version = data.get("dataset_version")
    if version is not None and (not isinstance(version, str) or not version.strip()):
        raise DatasetError("manifest.dataset_version must be a nonempty string when provided")
    raw_clips = data.get("clips")
    if not isinstance(raw_clips, list) or not raw_clips:
        raise DatasetError("manifest.clips must be a nonempty array")

    clips: list[ClipSpec] = []
    seen_ids: set[str] = set()
    for index, raw_clip in enumerate(raw_clips):
        context = f"manifest.clips[{index}]"
        if not isinstance(raw_clip, dict):
            raise DatasetError(f"{context} must be an object")
        clip_id = _required_string(raw_clip, "id", context=context)
        if clip_id in seen_ids:
            raise DatasetError(f"duplicate clip id: {clip_id}")
        seen_ids.add(clip_id)
        annotations = source_path.parent / _required_string(
            raw_clip, "annotations", context=context
        )
        raw_video = raw_clip.get("video")
        raw_image_sequence = raw_clip.get("image_sequence")
        if (raw_video is None) == (raw_image_sequence is None):
            raise DatasetError(f"{context} needs exactly one of video or image_sequence")
        if raw_video is not None and (not isinstance(raw_video, str) or not raw_video.strip()):
            raise DatasetError(f"{context}.video must be a nonempty path string")
        if raw_image_sequence is not None and (
            not isinstance(raw_image_sequence, str) or not raw_image_sequence.strip()
        ):
            raise DatasetError(f"{context}.image_sequence must be a nonempty path string")
        raw_frame_glob = raw_clip.get("frame_glob", "*.jpg")
        if not isinstance(raw_frame_glob, str) or not raw_frame_glob.strip():
            raise DatasetError(f"{context}.frame_glob must be a nonempty string")
        video = source_path.parent / raw_video if raw_video is not None else None
        image_sequence = (
            source_path.parent / raw_image_sequence if raw_image_sequence is not None else None
        )
        raw_telemetry = raw_clip.get("telemetry")
        if raw_telemetry is not None and not isinstance(raw_telemetry, str):
            raise DatasetError(f"{context}.telemetry must be a path string when provided")
        telemetry = source_path.parent / raw_telemetry if raw_telemetry else None
        clip = ClipSpec(
            id=clip_id,
            annotations=annotations.resolve(),
            video=video.resolve() if video else None,
            image_sequence=image_sequence.resolve() if image_sequence else None,
            frame_glob=raw_frame_glob,
            telemetry=telemetry.resolve() if telemetry else None,
        )
        if require_files:
            if not clip.annotations.is_file():
                raise DatasetError(f"required file does not exist: {clip.annotations}")
            if clip.video is not None and not clip.video.is_file():
                raise DatasetError(f"required file does not exist: {clip.video}")
            if clip.image_sequence is not None and not clip.image_sequence.is_dir():
                raise DatasetError(
                    f"required image-sequence directory does not exist: {clip.image_sequence}"
                )
            if clip.telemetry is not None and not clip.telemetry.is_file():
                raise DatasetError(f"required file does not exist: {clip.telemetry}")
        clips.append(clip)

    return DatasetManifest(
        schema_version=1,
        dataset_name=dataset_name,
        dataset_version=version,
        clips=tuple(clips),
        source_path=source_path,
    )


def load_annotations(path: str | Path, *, expected_clip_id: str | None = None) -> ClipAnnotations:
    source_path = Path(path).expanduser().resolve()
    data = _read_json_object(source_path)
    if data.get("schema_version") != 1:
        raise DatasetError(f"{source_path}: schema_version must be 1")
    clip_id = _required_string(data, "clip_id", context=str(source_path))
    if expected_clip_id is not None and clip_id != expected_clip_id:
        raise DatasetError(
            f"annotation clip_id {clip_id!r} does not match manifest id {expected_clip_id!r}"
        )

    raw_frames = data.get("frames", [])
    if not isinstance(raw_frames, list):
        raise DatasetError(f"{source_path}: frames must be an array")
    frames: list[FrameAnnotation] = []
    seen_frame_indices: set[int] = set()
    for index, raw_frame in enumerate(raw_frames):
        context = f"{source_path}.frames[{index}]"
        if not isinstance(raw_frame, dict):
            raise DatasetError(f"{context} must be an object")
        frame_index = _optional_index(raw_frame, "frame_index", context=context)
        timestamp_ms = _optional_number(raw_frame, "timestamp_ms", context=context)
        if frame_index is None and timestamp_ms is None:
            raise DatasetError(f"{context} needs frame_index or timestamp_ms")
        if frame_index is not None:
            if frame_index in seen_frame_indices:
                raise DatasetError(f"duplicate frame annotation index: {frame_index}")
            seen_frame_indices.add(frame_index)
        person_present = raw_frame.get("person_present")
        if person_present is not None and not isinstance(person_present, bool):
            raise DatasetError(f"{context}.person_present must be boolean when provided")
        for boolean_key in ("hazard_start", "hazard_end", "hazard_active"):
            value = raw_frame.get(boolean_key)
            if value is not None and not isinstance(value, bool):
                raise DatasetError(f"{context}.{boolean_key} must be boolean when provided")
        event_id = raw_frame.get("event_id")
        if event_id is not None and (not isinstance(event_id, str) or not event_id.strip()):
            raise DatasetError(f"{context}.event_id must be a nonempty string when provided")
        source_crossing_label = raw_frame.get("source_crossing_label")
        if source_crossing_label is not None and (
            isinstance(source_crossing_label, bool) or source_crossing_label not in (0, 1)
        ):
            raise DatasetError(f"{context}.source_crossing_label must be 0 or 1 when provided")
        source_frame_filename = raw_frame.get("source_frame_filename")
        if source_frame_filename is not None and (
            not isinstance(source_frame_filename, str) or not source_frame_filename.strip()
        ):
            raise DatasetError(
                f"{context}.source_frame_filename must be a nonempty string when provided"
            )
        frames.append(
            FrameAnnotation(
                frame_index=frame_index,
                timestamp_ms=timestamp_ms,
                person_present=person_present,
                expected_action=_parse_action(
                    raw_frame.get("expected_action"), context=f"{context}.expected_action"
                ),
                ground_truth_bbox_xyxy=_parse_bbox(
                    raw_frame.get("ground_truth_bbox_xyxy"),
                    context=f"{context}.ground_truth_bbox_xyxy",
                ),
                hazard_start=bool(raw_frame.get("hazard_start", False)),
                hazard_end=bool(raw_frame.get("hazard_end", False)),
                hazard_active=raw_frame.get("hazard_active"),
                event_id=event_id,
                source_crossing_label=source_crossing_label,
                source_frame_filename=source_frame_filename,
            )
        )

    raw_events = data.get("events", [])
    if not isinstance(raw_events, list):
        raise DatasetError(f"{source_path}: events must be an array")
    events: list[HazardEvent] = []
    event_ids: set[str] = set()
    for index, raw_event in enumerate(raw_events):
        context = f"{source_path}.events[{index}]"
        if not isinstance(raw_event, dict):
            raise DatasetError(f"{context} must be an object")
        event_id = _required_string(raw_event, "id", context=context)
        if event_id in event_ids:
            raise DatasetError(f"duplicate event id: {event_id}")
        event_ids.add(event_id)
        start_frame = _optional_index(raw_event, "start_frame", context=context)
        end_frame = _optional_index(raw_event, "end_frame", context=context)
        start_time = _optional_number(raw_event, "start_timestamp_ms", context=context)
        end_time = _optional_number(raw_event, "end_timestamp_ms", context=context)
        has_frame_range = start_frame is not None and end_frame is not None
        has_time_range = start_time is not None and end_time is not None
        if not has_frame_range and not has_time_range:
            raise DatasetError(f"{context} needs a complete frame or timestamp range")
        if has_frame_range and start_frame > end_frame:
            raise DatasetError(f"{context} start_frame must not exceed end_frame")
        if has_time_range and start_time > end_time:
            raise DatasetError(f"{context} start_timestamp_ms must not exceed end_timestamp_ms")
        events.append(
            HazardEvent(
                id=event_id,
                start_frame=start_frame,
                end_frame=end_frame,
                start_timestamp_ms=start_time,
                end_timestamp_ms=end_time,
                expected_action=_parse_action(
                    raw_event.get("expected_action", "BRAKE"),
                    context=f"{context}.expected_action",
                )
                or Action.BRAKE,
            )
        )

    unknown_event_ids = {frame.event_id for frame in frames if frame.event_id} - event_ids
    if unknown_event_ids and events:
        unknown = ", ".join(sorted(unknown_event_ids))
        raise DatasetError(f"frame annotations reference unknown event IDs: {unknown}")
    return ClipAnnotations(1, clip_id, tuple(frames), tuple(events))


def derive_hazard_events(annotations: ClipAnnotations) -> tuple[HazardEvent, ...]:
    """Return declared events or derive them from annotated event IDs/transitions."""
    if annotations.events:
        return annotations.events

    grouped: dict[str, list[FrameAnnotation]] = {}
    for frame in annotations.frames:
        if frame.event_id:
            grouped.setdefault(frame.event_id, []).append(frame)

    events: list[HazardEvent] = []
    for event_id in sorted(grouped):
        frames = grouped[event_id]
        frame_indices = [item.frame_index for item in frames if item.frame_index is not None]
        timestamps = [item.timestamp_ms for item in frames if item.timestamp_ms is not None]
        expected = next(
            (item.expected_action for item in frames if item.expected_action is not None),
            None,
        )
        events.append(
            HazardEvent(
                id=event_id,
                start_frame=min(frame_indices) if frame_indices else None,
                end_frame=max(frame_indices) if frame_indices else None,
                start_timestamp_ms=min(timestamps) if timestamps else None,
                end_timestamp_ms=max(timestamps) if timestamps else None,
                expected_action=expected or Action.BRAKE,
            )
        )
    if events:
        return tuple(events)

    ordered_frames = sorted(
        annotations.frames,
        key=lambda item: (
            item.frame_index if item.frame_index is not None else float("inf"),
            item.timestamp_ms if item.timestamp_ms is not None else float("inf"),
        ),
    )
    open_frame: FrameAnnotation | None = None
    transition_number = 0
    for frame in ordered_frames:
        if frame.hazard_start and open_frame is None:
            open_frame = frame
        if frame.hazard_end and open_frame is not None:
            transition_number += 1
            events.append(
                HazardEvent(
                    id=f"derived-transition-{transition_number:03d}",
                    start_frame=open_frame.frame_index,
                    end_frame=frame.frame_index,
                    start_timestamp_ms=open_frame.timestamp_ms,
                    end_timestamp_ms=frame.timestamp_ms,
                    expected_action=open_frame.expected_action or Action.BRAKE,
                )
            )
            open_frame = None
    if open_frame is not None and ordered_frames:
        last_frame = ordered_frames[-1]
        transition_number += 1
        events.append(
            HazardEvent(
                id=f"derived-transition-{transition_number:03d}",
                start_frame=open_frame.frame_index,
                end_frame=last_frame.frame_index,
                start_timestamp_ms=open_frame.timestamp_ms,
                end_timestamp_ms=last_frame.timestamp_ms,
                expected_action=open_frame.expected_action or Action.BRAKE,
            )
        )
    return tuple(events)


def validate_dataset(path: str | Path) -> DatasetManifest:
    # Lazy import avoids a module cycle while preserving the Phase 1 public function.
    from deadlineai.dataset_tools import validate_dataset_files

    return validate_dataset_files(path).manifest
