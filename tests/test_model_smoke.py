import os
import subprocess
import sys

import numpy as np
import pytest

from deadlineai.detector.torch_ssdlite import TorchSSDLiteDetector


@pytest.mark.model_smoke
@pytest.mark.skipif(
    os.environ.get("DEADLINEAI_RUN_MODEL_SMOKE") != "1",
    reason="set DEADLINEAI_RUN_MODEL_SMOKE=1 to download and run official weights",
)
def test_real_ssdlite_cpu_smoke():
    detector = TorchSSDLiteDetector(confidence_threshold=0.5, cpu_threads=1)
    try:
        model_input = detector.preprocess(np.zeros((320, 320, 3), dtype=np.uint8))
        detections = detector.infer(model_input)
        assert detector.device == "cpu"
        assert isinstance(detections, list)
    finally:
        detector.close()


@pytest.mark.model_smoke
@pytest.mark.skipif(
    os.environ.get("DEADLINEAI_RUN_MODEL_SMOKE") != "1",
    reason="set DEADLINEAI_RUN_MODEL_SMOKE=1 to download and run official weights",
)
def test_real_ssdlite_torchscript_cpu_smoke():
    script = """
import numpy as np
from deadlineai.detector.torch_ssdlite import TorchSSDLiteDetector
detector = TorchSSDLiteDetector(
    confidence_threshold=0.5,
    cpu_threads=1,
    interop_threads=1,
    execution_mode='torchscript',
)
model_input = detector.preprocess(np.zeros((320, 320, 3), dtype=np.uint8))
detections = detector.infer(model_input)
assert detector.device == 'cpu'
assert isinstance(detections, list)
detector.close()
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=120)
