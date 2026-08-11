import hashlib

import numpy as np
import pytest

from deadlineai.crossing.runtime.base import (
    artifact_identity,
    compare_logits,
    validate_decoded_rgb,
)


def test_compare_logits_records_explicit_tolerance_result():
    result = compare_logits(2.0, 2.00001, atol=1e-6, rtol=1e-5)

    assert result.consistent
    assert result.absolute_error == pytest.approx(0.00001)
    assert result.reference_logit == 2.0
    assert result.candidate_logit == pytest.approx(2.00001)


def test_compare_logits_rejects_nonfinite_values():
    with pytest.raises(ValueError, match="finite"):
        compare_logits(float("nan"), 0.0)


def test_artifact_identity_hashes_exact_file_bytes(tmp_path):
    artifact = tmp_path / "model.bin"
    artifact.write_bytes(b"runtime-artifact")

    digest, size = artifact_identity(path=artifact)

    assert digest == hashlib.sha256(b"runtime-artifact").hexdigest()
    assert size == len(b"runtime-artifact")


def test_validate_decoded_rgb_does_not_silently_repair_input():
    frame = np.zeros((4, 7, 3), dtype=np.uint8)
    assert validate_decoded_rgb(frame) is frame

    with pytest.raises(ValueError, match="uint8"):
        validate_decoded_rgb(frame.astype(np.float32))
    with pytest.raises(ValueError, match="HxWx3"):
        validate_decoded_rgb(np.zeros((4, 7), dtype=np.uint8))
