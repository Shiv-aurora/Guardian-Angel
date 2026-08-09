import cv2
import numpy as np
import pytest

from deadlineai.dataset import ClipSpec, DatasetError
from deadlineai.media import FrameSource, ordered_image_paths


def _write_bgr(path, color):
    image = np.zeros((3, 4, 3), dtype=np.uint8)
    image[:, :] = color
    assert cv2.imwrite(str(path), image)


def test_image_sequence_orders_numeric_prefix_and_decodes_rgb(tmp_path):
    sequence = tmp_path / "frames"
    sequence.mkdir()
    _write_bgr(sequence / "1-0.jpg", (0, 255, 0))
    _write_bgr(sequence / "0-0.jpg", (0, 0, 255))
    annotations = tmp_path / "annotations.json"
    annotations.write_text("{}", encoding="utf-8")
    clip = ClipSpec("clip", annotations, image_sequence=sequence)

    assert [path.name for path in ordered_image_paths(sequence)] == ["0-0.jpg", "1-0.jpg"]
    frames = list(FrameSource(clip))
    assert [frame.frame_index for frame in frames] == [0, 1]
    assert frames[0].timestamp_ms is None
    assert frames[0].rgb.shape == (3, 4, 3)
    assert frames[0].rgb[0, 0, 0] > 240
    assert frames[0].rgb[0, 0, 2] < 10


def test_image_sequence_rejects_noncontiguous_indices(tmp_path):
    _write_bgr(tmp_path / "0-0.jpg", (0, 0, 0))
    _write_bgr(tmp_path / "2-0.jpg", (0, 0, 0))

    with pytest.raises(DatasetError, match="not contiguous"):
        ordered_image_paths(tmp_path)
