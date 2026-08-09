import numpy as np

from deadlineai.decision import Action, AEBRiskRegionDecision
from deadlineai.detector.base import Detection, Detector
from deadlineai.pipeline import PerceptionPipeline


class MockDetector(Detector):
    backend_name = "mock"
    model_name = "mock"
    weights_id = "none"

    def preprocess(self, frame):
        return frame

    def infer(self, model_input):
        return [Detection((40, 60, 60, 90), 0.9, 1, "person")]


def test_pipeline_with_mocked_array_and_detector_output():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    result = PerceptionPipeline(MockDetector(), AEBRiskRegionDecision()).process_frame(frame)

    assert result.decision.action is Action.BRAKE
    assert result.timings.total_ns >= result.timings.inference_ns
    assert len(result.detections) == 1
