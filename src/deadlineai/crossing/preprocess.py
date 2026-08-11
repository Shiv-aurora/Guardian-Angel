"""Canonical current-frame preprocessing for crossing classification."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGENET_MEAN_RGB_U8 = (124, 116, 104)


@dataclass(frozen=True, slots=True)
class PreprocessConfig:
    """Frozen spatial and normalization contract shared by every runtime."""

    width: int = 320
    # The distributed CARLA RGB JPEGs are 400x150 (8:3). 320x128 keeps the wide field of
    # view with only four pixels of vertical padding per side and remains stride-32 friendly.
    height: int = 128
    pad_rgb: tuple[int, int, int] = IMAGENET_MEAN_RGB_U8
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD

    def __post_init__(self) -> None:
        if isinstance(self.width, bool) or not isinstance(self.width, int) or self.width < 1:
            raise ValueError("width must be a positive integer")
        if isinstance(self.height, bool) or not isinstance(self.height, int) or self.height < 1:
            raise ValueError("height must be a positive integer")
        if len(self.pad_rgb) != 3 or any(
            isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 255
            for value in self.pad_rgb
        ):
            raise ValueError("pad_rgb must contain three uint8-range integers")
        if len(self.mean) != 3 or any(
            isinstance(value, bool) or not isinstance(value, int | float) for value in self.mean
        ):
            raise ValueError("mean must contain three numbers")
        if len(self.std) != 3 or any(
            isinstance(value, bool) or not isinstance(value, int | float) or float(value) <= 0.0
            for value in self.std
        ):
            raise ValueError("std must contain three positive numbers")


@dataclass(frozen=True, slots=True)
class LetterboxGeometry:
    """The exact resize and padding applied to one decoded RGB frame."""

    source_width: int
    source_height: int
    resized_width: int
    resized_height: int
    pad_left: int
    pad_top: int
    pad_right: int
    pad_bottom: int
    scale: float


def validate_rgb_uint8(frame: np.ndarray) -> None:
    """Reject implicit dtype, channel, and empty-image conversions."""
    if not isinstance(frame, np.ndarray):
        raise TypeError("frame must be a numpy.ndarray")
    if frame.dtype != np.uint8:
        raise ValueError("frame must have dtype uint8")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame must have shape HxWx3 in RGB channel order")
    if frame.shape[0] < 1 or frame.shape[1] < 1:
        raise ValueError("frame dimensions must be positive")


def _rounded_dimension(value: float) -> int:
    # Explicit half-up rounding avoids relying on Python's ties-to-even behavior.
    return max(1, int(value + 0.5))


def letterbox_rgb(
    frame: np.ndarray,
    config: PreprocessConfig | None = None,
) -> tuple[np.ndarray, LetterboxGeometry]:
    """Resize one RGB frame without distortion and center-pad to the fixed input shape."""
    validate_rgb_uint8(frame)
    selected = config or PreprocessConfig()
    source_height, source_width = frame.shape[:2]
    scale = min(selected.width / source_width, selected.height / source_height)
    resized_width = min(selected.width, _rounded_dimension(source_width * scale))
    resized_height = min(selected.height, _rounded_dimension(source_height * scale))

    contiguous = np.ascontiguousarray(frame)
    if (resized_width, resized_height) == (source_width, source_height):
        resized = contiguous.copy()
    else:
        resized = cv2.resize(
            contiguous,
            (resized_width, resized_height),
            interpolation=cv2.INTER_LINEAR,
        )

    horizontal_padding = selected.width - resized_width
    vertical_padding = selected.height - resized_height
    pad_left = horizontal_padding // 2
    pad_right = horizontal_padding - pad_left
    pad_top = vertical_padding // 2
    pad_bottom = vertical_padding - pad_top
    output = np.empty((selected.height, selected.width, 3), dtype=np.uint8)
    output[...] = selected.pad_rgb
    output[
        pad_top : pad_top + resized_height,
        pad_left : pad_left + resized_width,
    ] = resized
    geometry = LetterboxGeometry(
        source_width=source_width,
        source_height=source_height,
        resized_width=resized_width,
        resized_height=resized_height,
        pad_left=pad_left,
        pad_top=pad_top,
        pad_right=pad_right,
        pad_bottom=pad_bottom,
        scale=scale,
    )
    return output, geometry


def normalize_imagenet_chw(
    letterboxed_rgb: np.ndarray,
    config: PreprocessConfig | None = None,
) -> np.ndarray:
    """Convert a fixed-shape RGB uint8 image to contiguous normalized FP32 CHW."""
    validate_rgb_uint8(letterboxed_rgb)
    selected = config or PreprocessConfig()
    if letterboxed_rgb.shape[:2] != (selected.height, selected.width):
        raise ValueError(
            "letterboxed frame dimensions do not match the preprocessing configuration"
        )
    normalized = letterboxed_rgb.astype(np.float32) / np.float32(255.0)
    normalized = (normalized - np.asarray(selected.mean, dtype=np.float32)) / np.asarray(
        selected.std, dtype=np.float32
    )
    return np.ascontiguousarray(normalized.transpose(2, 0, 1))


def preprocess_rgb(
    frame: np.ndarray,
    config: PreprocessConfig | None = None,
) -> np.ndarray:
    """Apply the canonical letterbox and ImageNet normalization to one current frame."""
    selected = config or PreprocessConfig()
    letterboxed, _ = letterbox_rgb(frame, selected)
    return normalize_imagenet_chw(letterboxed, selected)


def preprocess_rgb_tensor(frame: np.ndarray, config: PreprocessConfig | None = None):
    """Return the canonical tensor without selecting or moving to an execution device."""
    import torch

    return torch.from_numpy(preprocess_rgb(frame, config))


def seeded_horizontal_flip_rgb(
    frame: np.ndarray,
    *,
    seed: int,
    sample_index: int,
    epoch: int = 0,
    probability: float = 0.5,
) -> np.ndarray:
    """Apply a reproducible augmentation using only the supplied current frame.

    The seed is derived solely from the declared training seed, epoch, and current sample index.
    No adjacent frame or future label is accepted by this API.
    """
    validate_rgb_uint8(frame)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if isinstance(sample_index, bool) or not isinstance(sample_index, int) or sample_index < 0:
        raise ValueError("sample_index must be a nonnegative integer")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise ValueError("epoch must be a nonnegative integer")
    if (
        isinstance(probability, bool)
        or not isinstance(probability, int | float)
        or not 0.0 <= float(probability) <= 1.0
    ):
        raise ValueError("probability must be between 0 and 1")

    random_state = np.random.default_rng(np.random.SeedSequence([seed, epoch, sample_index]))
    if random_state.random() < float(probability):
        return np.ascontiguousarray(frame[:, ::-1, :])
    return np.ascontiguousarray(frame.copy())
