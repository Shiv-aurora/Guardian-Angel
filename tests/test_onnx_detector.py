import numpy as np

from deadlineai.detector.onnx_ssdlite import ONNXRuntimeSSDLiteDetector


def test_onnx_preprocessing_produces_contiguous_chw_fp32(tmp_path):
    detector = ONNXRuntimeSSDLiteDetector(artifact_path=tmp_path / "model.onnx")
    frame = np.zeros((4, 5, 3), dtype=np.uint8)
    frame[:, :, 0] = 255

    model_input = detector.preprocess(frame)

    assert model_input.shape == (3, 4, 5)
    assert model_input.dtype == np.float32
    assert model_input.flags.c_contiguous
    assert np.all(model_input[0] == 1.0)
    assert np.all(model_input[1:] == 0.0)
