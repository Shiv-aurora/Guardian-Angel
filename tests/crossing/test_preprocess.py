import numpy as np
import pytest

from deadlineai.crossing.preprocess import (
    IMAGENET_MEAN_RGB_U8,
    PreprocessConfig,
    letterbox_rgb,
    normalize_imagenet_chw,
    preprocess_rgb,
    seeded_horizontal_flip_rgb,
)


def test_letterbox_preserves_aspect_ratio_and_centers_mean_padding():
    frame = np.full((2, 4, 3), [10, 20, 30], dtype=np.uint8)
    config = PreprocessConfig(width=8, height=8)

    output, geometry = letterbox_rgb(frame, config)

    assert output.shape == (8, 8, 3)
    assert geometry.resized_width == 8
    assert geometry.resized_height == 4
    assert (geometry.pad_left, geometry.pad_right) == (0, 0)
    assert (geometry.pad_top, geometry.pad_bottom) == (2, 2)
    assert np.all(output[2:6] == [10, 20, 30])
    assert np.all(output[:2] == IMAGENET_MEAN_RGB_U8)
    assert np.all(output[6:] == IMAGENET_MEAN_RGB_U8)


def test_preprocess_returns_contiguous_imagenet_normalized_float32_chw():
    config = PreprocessConfig(width=2, height=2, pad_rgb=(0, 0, 0))
    frame = np.full((2, 2, 3), 255, dtype=np.uint8)

    output = preprocess_rgb(frame, config)

    expected = (np.ones(3, dtype=np.float32) - np.asarray(config.mean)) / np.asarray(config.std)
    assert output.shape == (3, 2, 2)
    assert output.dtype == np.float32
    assert output.flags.c_contiguous
    assert output[:, 0, 0] == pytest.approx(expected)


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        (np.zeros((2, 2, 3), dtype=np.float32), "dtype uint8"),
        (np.zeros((2, 2), dtype=np.uint8), "HxWx3"),
        (np.zeros((2, 2, 4), dtype=np.uint8), "HxWx3"),
        (np.zeros((0, 2, 3), dtype=np.uint8), "dimensions must be positive"),
    ],
)
def test_preprocess_rejects_implicit_input_conversions(frame, message):
    with pytest.raises(ValueError, match=message):
        preprocess_rgb(frame)


def test_normalization_rejects_shape_mismatched_to_config():
    with pytest.raises(ValueError, match="do not match"):
        normalize_imagenet_chw(
            np.zeros((2, 3, 3), dtype=np.uint8),
            PreprocessConfig(width=2, height=2),
        )


def test_seeded_flip_is_reproducible_current_frame_only_and_nonmutating():
    frame = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    original = frame.copy()

    first = seeded_horizontal_flip_rgb(frame, seed=17, sample_index=4, epoch=2, probability=1.0)
    second = seeded_horizontal_flip_rgb(frame, seed=17, sample_index=4, epoch=2, probability=1.0)

    assert np.array_equal(first, frame[:, ::-1, :])
    assert np.array_equal(first, second)
    assert first.flags.c_contiguous
    assert np.array_equal(frame, original)


def test_preprocess_configuration_defaults_are_frozen_rectangular_contract():
    config = PreprocessConfig()

    assert (config.width, config.height) == (320, 128)
    assert config.pad_rgb == IMAGENET_MEAN_RGB_U8
