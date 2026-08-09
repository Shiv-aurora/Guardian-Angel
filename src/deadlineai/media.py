"""Decoded frame sources with media I/O outside canonical pipeline timing."""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from deadlineai.dataset import ClipSpec, DatasetError

_LEADING_FRAME_INDEX = re.compile(r"^(\d+)")


@dataclass(frozen=True, slots=True)
class DecodedFrame:
    """One decoded RGB frame and informational media-load timing."""

    frame_index: int
    rgb: np.ndarray
    source_name: str
    timestamp_ms: float | None
    decode_ns: int


def ordered_image_paths(directory: Path, frame_glob: str = "*.jpg") -> tuple[Path, ...]:
    """Return files ordered by their numeric filename prefix, rejecting ambiguity."""
    candidates = list(directory.glob(frame_glob))
    indexed: list[tuple[int, Path]] = []
    seen: set[int] = set()
    for path in candidates:
        if not path.is_file():
            continue
        match = _LEADING_FRAME_INDEX.match(path.name)
        if match is None:
            raise DatasetError(f"image frame filename lacks a numeric prefix: {path}")
        index = int(match.group(1))
        if index in seen:
            raise DatasetError(f"duplicate image frame index {index} in {directory}")
        seen.add(index)
        indexed.append((index, path))
    if not indexed:
        raise DatasetError(f"image sequence contains no files matching {frame_glob!r}: {directory}")
    indexed.sort(key=lambda item: item[0])
    expected = list(range(indexed[0][0], indexed[-1][0] + 1))
    actual = [index for index, _ in indexed]
    if actual != expected:
        raise DatasetError(f"image sequence frame indices are not contiguous: {directory}")
    if actual[0] != 0:
        raise DatasetError(f"image sequence must begin at frame index 0: {directory}")
    return tuple(path for _, path in indexed)


def _decode_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise DatasetError(f"image frame cannot be decoded: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class FrameSource:
    """Re-openable decoded RGB source for a manifest clip."""

    def __init__(self, clip: ClipSpec) -> None:
        self.clip = clip

    def __iter__(self) -> Iterator[DecodedFrame]:
        if self.clip.image_sequence is not None:
            yield from self._image_frames()
            return
        yield from self._video_frames()

    def _image_frames(self) -> Iterator[DecodedFrame]:
        assert self.clip.image_sequence is not None
        for frame_index, path in enumerate(
            ordered_image_paths(self.clip.image_sequence, self.clip.frame_glob)
        ):
            start = time.perf_counter_ns()
            rgb = _decode_rgb(path)
            decode_ns = time.perf_counter_ns() - start
            yield DecodedFrame(frame_index, rgb, path.name, None, decode_ns)

    def _video_frames(self) -> Iterator[DecodedFrame]:
        assert self.clip.video is not None
        capture = cv2.VideoCapture(str(self.clip.video))
        if not capture.isOpened():
            capture.release()
            raise DatasetError(f"video cannot be opened: {self.clip.video}")
        frame_index = 0
        try:
            while True:
                start = time.perf_counter_ns()
                success, bgr = capture.read()
                if not success:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                decode_ns = time.perf_counter_ns() - start
                reported_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
                timestamp_ms = reported_ms if reported_ms > 0 or frame_index == 0 else None
                yield DecodedFrame(
                    frame_index,
                    rgb,
                    self.clip.video.name,
                    timestamp_ms,
                    decode_ns,
                )
                frame_index += 1
        finally:
            capture.release()


def inspect_rgb_image(path: Path) -> tuple[int, int]:
    """Decode one image and return width/height, raising on corruption."""
    rgb = _decode_rgb(path)
    height, width = rgb.shape[:2]
    return int(width), int(height)
