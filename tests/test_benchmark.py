import json

import numpy as np

import deadlineai.benchmark as benchmark_module
import deadlineai.dataset_tools as dataset_tools
from deadlineai.benchmark import (
    BenchmarkConfig,
    _intersection_over_union,
    run_benchmark,
)
from deadlineai.dataset import ClipAnnotations, FrameAnnotation, derive_hazard_events
from deadlineai.dataset_tools import VideoMetadata
from deadlineai.decision import Action
from deadlineai.detector.base import Detection, Detector
from deadlineai.media import DecodedFrame


class MockDetector(Detector):
    backend_name = "torch-cpu"
    model_name = "mock-test-model"
    weights_id = "mock-test-weights"

    def preprocess(self, frame):
        return frame

    def infer(self, model_input):
        return [Detection((40, 60, 60, 90), 0.9, 1, "person")]


class MockFrameSource:
    def __init__(self, _clip):
        pass

    def __iter__(self):
        for frame_index in range(2):
            yield DecodedFrame(
                frame_index=frame_index,
                rgb=np.zeros((100, 100, 3), dtype=np.uint8),
                source_name=f"{frame_index}.jpg",
                timestamp_ms=frame_index * 100.0,
                decode_ns=1_000,
            )


def test_benchmark_harness_writes_raw_mock_evidence(tmp_path, monkeypatch):
    # These temporary arrays and mocked detections validate software behavior only. They are not
    # benchmark inputs or evidence and never leave pytest's temporary directory.
    (tmp_path / "clip.mp4").touch()
    (tmp_path / "annotations.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "clip_id": "clip-1",
                "frames": [
                    {
                        "frame_index": 0,
                        "timestamp_ms": 0,
                        "person_present": True,
                        "expected_action": "BRAKE",
                        "hazard_active": True,
                        "event_id": "event-1",
                    },
                    {
                        "frame_index": 1,
                        "timestamp_ms": 100,
                        "person_present": True,
                        "expected_action": "BRAKE",
                        "hazard_active": True,
                        "event_id": "event-1",
                    },
                ],
                "events": [
                    {
                        "id": "event-1",
                        "start_frame": 0,
                        "end_frame": 1,
                        "start_timestamp_ms": 0,
                        "end_timestamp_ms": 100,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_name": "mock-unit-test-only",
                "clips": [
                    {
                        "id": "clip-1",
                        "video": "clip.mp4",
                        "annotations": "annotations.json",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(benchmark_module, "FrameSource", MockFrameSource)
    monkeypatch.setattr(
        dataset_tools,
        "inspect_video",
        lambda _path: VideoMetadata(2, 10.0, 200.0, 100, 100),
    )
    output = tmp_path / "evidence"

    result = run_benchmark(
        BenchmarkConfig(manifest=manifest, output=output, warmup=0, runs=1),
        detector=MockDetector(),
        repository=tmp_path,
    )

    raw_records = [
        json.loads(line) for line in (output / "raw_frames.jsonl").read_text().splitlines()
    ]
    config = json.loads((output / "config.json").read_text())
    environment = json.loads((output / "environment.json").read_text())
    assert result.summary["deadline"]["evaluated_frames"] == 2
    assert result.summary["quality"]["decisions"]["accuracy"] == 1.0
    assert result.summary["quality"]["hazard_events"]["recall"] == 1.0
    assert all(record["total_ns"] >= record["inference_ns"] for record in raw_records)
    assert len(config["dataset_fingerprint_sha256"]) == 64
    assert config["dataset_fingerprint"]["algorithm"] == "sha256"
    assert config["experiment"] == "baseline"
    assert config["optimization_stage"] == 0
    assert config["precision"] == "fp32"
    assert (
        result.summary["run"]["dataset_fingerprint_sha256"] == config["dataset_fingerprint_sha256"]
    )
    assert (
        environment["benchmark_runtime"]["dataset_fingerprint_sha256"]
        == config["dataset_fingerprint_sha256"]
    )
    assert config["model_initialization_timed"] is False


def test_iou_matching():
    assert _intersection_over_union((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert _intersection_over_union((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_hazard_events_can_be_derived_from_transitions():
    annotations = ClipAnnotations(
        schema_version=1,
        clip_id="clip-1",
        frames=(
            FrameAnnotation(2, 200.0, expected_action=Action.BRAKE, hazard_start=True),
            FrameAnnotation(4, 400.0, hazard_end=True),
        ),
        events=(),
    )

    events = derive_hazard_events(annotations)

    assert len(events) == 1
    assert events[0].start_frame == 2
    assert events[0].end_frame == 4
    assert events[0].expected_action is Action.BRAKE
