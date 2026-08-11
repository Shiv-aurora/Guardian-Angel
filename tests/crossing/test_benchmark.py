import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

import deadlineai.crossing.benchmark as benchmark_module
import deadlineai.crossing.evaluation as evaluation_module
from deadlineai.crossing.benchmark import CrossingBenchmarkConfig, run_crossing_benchmark
from deadlineai.crossing.data import (
    DEFAULT_SPLIT_RATIOS,
    SPLIT_STRATEGY,
    CrossingDataError,
    compute_crossing_fingerprint,
    validate_crossing_dataset,
)
from deadlineai.crossing.evaluation import (
    frozen_test_receipt_identity,
    validate_completed_frozen_test_receipt,
)
from deadlineai.crossing.model import (
    CrossingCheckpointMetadata,
    CrossingModelConfig,
    LoadedCrossingCheckpoint,
    sha256_file,
)
from deadlineai.crossing.preprocess import PreprocessConfig
from deadlineai.crossing.runtime.base import CrossingRuntime, RuntimeMetadata


class MockCrossingRuntime(CrossingRuntime):
    backend_name = "mock-cpu"

    def __init__(self, *, fail_on_inference_call=None):
        self._metadata = RuntimeMetadata(
            backend=self.backend_name,
            execution_mode="mock",
            model_name="mock_crossing_model",
            device="cpu",
            precision="fp32",
            cpu_threads=1,
            interop_threads=1,
            startup_ns=17,
            conversion_ns=0,
            artifact_path="/fixture/mock.runtime",
            artifact_sha256="c" * 64,
            artifact_size_bytes=123,
        )
        self.fail_on_inference_call = fail_on_inference_call
        self.prepare_calls = 0
        self.preprocess_calls = 0
        self.inference_calls = 0
        self.synchronize_calls = 0
        self.close_calls = 0

    @property
    def metadata(self):
        return self._metadata

    def prepare(self, frame):
        self.prepare_calls += 1
        super().prepare(frame)

    def preprocess(self, frame):
        self.preprocess_calls += 1
        return np.asarray([frame.mean()], dtype=np.float32)

    def infer(self, model_input):
        self.inference_calls += 1
        if self.inference_calls == self.fail_on_inference_call:
            raise RuntimeError("mock measured inference failure")
        return 6.0 if float(model_input[0]) >= 127.0 else -6.0

    def synchronize(self):
        self.synchronize_calls += 1

    def close(self):
        self.close_calls += 1


def _write_sequence(root: Path, sequence_id: str, labels: list[int]) -> Path:
    directory = root / sequence_id
    directory.mkdir()
    for index, label in enumerate(labels):
        image = np.full((4, 6, 3), 255 if label else 0, dtype=np.uint8)
        assert cv2.imwrite(str(directory / f"{index}-{label}.jpg"), image)
    return directory


def _write_dataset(root: Path) -> tuple[Path, Path]:
    specifications = [
        (
            "validation-standard",
            _write_sequence(root, "validation-standard", [0, 1]),
            "standard",
        ),
        (
            "validation-weather",
            _write_sequence(root, "validation-weather", [1, 0]),
            "adverse_weather",
        ),
        ("test-standard", _write_sequence(root, "test-standard", [0, 1]), "standard"),
        (
            "test-weather",
            _write_sequence(root, "test-weather", [1, 0]),
            "adverse_weather",
        ),
        ("train-only", _write_sequence(root, "train-only", [1]), "standard"),
    ]
    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_name": "crossing-v1",
                "dataset_version": "fixture",
                "nominal_fps": 20.0,
                "sequences": [
                    {
                        "id": sequence_id,
                        "image_sequence": directory.name,
                        "source_category": category,
                    }
                    for sequence_id, directory, category in specifications
                ],
            }
        ),
        encoding="utf-8",
    )
    split = root / "split.json"
    split.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_identifier": "crossing-v1@fixture",
                "seed": 23,
                "strategy": SPLIT_STRATEGY,
                "ratios": DEFAULT_SPLIT_RATIOS,
                "splits": {
                    "train": ["train-only"],
                    "validation": ["validation-standard", "validation-weather"],
                    "test": ["test-standard", "test-weather"],
                },
            }
        ),
        encoding="utf-8",
    )
    return manifest, split


def _install_checkpoint_fixture(monkeypatch, root, manifest, split, *, digest_override=None):
    fingerprint = compute_crossing_fingerprint(validate_crossing_dataset(manifest, split))
    checkpoint_bytes = b"mock-crossing-checkpoint"
    checkpoint = root / "checkpoint.pt"
    checkpoint.write_bytes(checkpoint_bytes)
    artifact_sha256 = hashlib.sha256(checkpoint_bytes).hexdigest()
    metadata = CrossingCheckpointMetadata(
        model=CrossingModelConfig(
            input_width=8,
            input_height=8,
            weights_id=None,
            initialization_seed=3,
        ),
        preprocessing=PreprocessConfig(width=8, height=8),
        alert_threshold=0.6,
        training_seed=7,
        selected_epoch=2,
        dataset_fingerprint_sha256=digest_override or fingerprint["digest"],
        split_fingerprint_sha256=fingerprint["split_sha256"],
        threshold_selection="frozen validation selection",
    )
    loaded = LoadedCrossingCheckpoint(
        model=torch.nn.Linear(1, 1),
        metadata=metadata,
        artifact_sha256=artifact_sha256,
    )
    monkeypatch.setattr(
        benchmark_module,
        "load_crossing_checkpoint",
        lambda path, *, device: loaded,
    )
    return checkpoint, loaded


def _write_completed_test_receipt(root, manifest, split, checkpoint, *, quality_passed=True):
    report = validate_crossing_dataset(manifest, split)
    fingerprint = compute_crossing_fingerprint(report)
    checkpoint_sha256 = sha256_file(checkpoint)
    identity = frozen_test_receipt_identity(
        checkpoint_sha256=checkpoint_sha256,
        dataset_sha256=fingerprint["digest"],
        split_sha256=fingerprint["split_sha256"],
    )
    evidence = root / "frozen-test-evaluation"
    evidence.mkdir()
    identity_document = {
        "evaluation_kind": "frozen_held_out_test",
        "receipt_identity_sha256": identity,
        "dataset_identifier": report.manifest.identifier,
        "evaluation_split": "test",
        "checkpoint_sha256": checkpoint_sha256,
    }
    (evidence / "identity.json").write_text(json.dumps(identity_document), encoding="utf-8")
    for name, content in {
        "environment.json": "{}\n",
        "events.jsonl": "",
        "quality.json": "{}\n",
        "raw_predictions.jsonl": "",
        "summary.csv": "metric,value\n",
    }.items():
        (evidence / name).write_text(content, encoding="utf-8")
    artifacts = {
        path.name: {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
        for path in evidence.iterdir()
    }
    registry = split.parent / ".deadlineai-evaluation-receipts"
    registry.mkdir()
    receipt_path = registry / f"{identity}.json"
    receipt_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "receipt_identity_sha256": identity,
                "status": "complete",
                "evaluation_kind": "frozen_held_out_test",
                "checkpoint_sha256": checkpoint_sha256,
                "dataset_fingerprint_sha256": fingerprint["digest"],
                "split_sha256": fingerprint["split_sha256"],
                "output_directory": str(evidence.resolve()),
                "bug_recheck": False,
                "bug_recheck_reason": None,
                "primary_receipt": str(receipt_path.resolve()),
                "quality_gate_passed": quality_passed,
                "evidence_artifacts": artifacts,
            }
        ),
        encoding="utf-8",
    )
    return receipt_path


def _config(manifest, split, checkpoint, output, **overrides):
    values = {
        "manifest": manifest,
        "split": split,
        "checkpoint": checkpoint,
        "output": output,
        "warmup": 2,
        "runs": 2,
        "deadline_ms": 100.0,
        "report_deadlines_ms": (1.0, 100.0),
        "seed": 19,
        "protocol_identity": None,
    }
    values.update(overrides)
    return CrossingBenchmarkConfig(**values)


def test_completed_receipt_primary_path_is_portable_across_repository_roots(tmp_path, monkeypatch):
    manifest, split = _write_dataset(tmp_path)
    checkpoint, _ = _install_checkpoint_fixture(monkeypatch, tmp_path, manifest, split)
    receipt_path = _write_completed_test_receipt(tmp_path, manifest, split, checkpoint)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["primary_receipt"] = (
        f"/original/host/repository/splits/.deadlineai-evaluation-receipts/{receipt_path.name}"
    )
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")

    report = validate_crossing_dataset(manifest, split)
    fingerprint = compute_crossing_fingerprint(report)
    monkeypatch.setattr(evaluation_module, "enforce_crossing_protocol_identity", lambda *_: {})
    validated = validate_completed_frozen_test_receipt(
        report,
        fingerprint,
        sha256_file(checkpoint),
        receipt_path,
        protocol_identity=object(),
    )
    assert validated["receipt_identity_sha256"] == receipt_path.stem


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_config_defaults_to_validation_and_prohibits_train_and_unreceipted_test(tmp_path):
    base = {
        "manifest": tmp_path / "manifest.json",
        "split": tmp_path / "split.json",
        "checkpoint": tmp_path / "checkpoint.pt",
        "output": tmp_path / "output",
    }
    assert CrossingBenchmarkConfig(**base).evaluation_split is benchmark_module.SplitName.VALIDATION
    with pytest.raises(ValueError, match="TRAIN benchmarking is prohibited"):
        CrossingBenchmarkConfig(**base, evaluation_split="train")
    with pytest.raises(ValueError, match="completed frozen TEST evaluation receipt"):
        CrossingBenchmarkConfig(**base, evaluation_split="test")


def test_validation_benchmark_never_decodes_train_or_test_frames(tmp_path, monkeypatch):
    manifest, split = _write_dataset(tmp_path)
    checkpoint, _ = _install_checkpoint_fixture(monkeypatch, tmp_path, manifest, split)
    decoded_splits = []
    original_decode = benchmark_module._decode_jpeg_rgb

    def tracked_decode(record):
        decoded_splits.append(record.split)
        return original_decode(record)

    monkeypatch.setattr(benchmark_module, "_decode_jpeg_rgb", tracked_decode)
    run_crossing_benchmark(
        _config(
            manifest,
            split,
            checkpoint,
            tmp_path / "validation-only",
            warmup=0,
            runs=1,
        ),
        runtime=MockCrossingRuntime(),
    )

    assert decoded_splits
    assert set(decoded_splits) == {benchmark_module.SplitName.VALIDATION}


def test_authoritative_benchmark_pins_protocol_before_selected_pixel_decode(tmp_path, monkeypatch):
    manifest, split = _write_dataset(tmp_path)
    checkpoint, _ = _install_checkpoint_fixture(monkeypatch, tmp_path, manifest, split)

    def forbidden_decode(_record):
        raise AssertionError("pixels must not decode after protocol identity failure")

    monkeypatch.setattr(benchmark_module, "_decode_jpeg_rgb", forbidden_decode)
    with pytest.raises(CrossingDataError, match="pinned crossing protocol identity"):
        run_crossing_benchmark(
            _config(
                manifest,
                split,
                checkpoint,
                tmp_path / "authoritative",
                protocol_identity=benchmark_module.CANONICAL_CROSSING_V1_PROTOCOL,
            ),
            runtime=MockCrossingRuntime(),
        )


def test_test_benchmark_requires_passing_completed_receipt_before_pixel_decode(
    tmp_path, monkeypatch
):
    manifest, split = _write_dataset(tmp_path)
    checkpoint, _ = _install_checkpoint_fixture(monkeypatch, tmp_path, manifest, split)
    receipt = _write_completed_test_receipt(
        tmp_path,
        manifest,
        split,
        checkpoint,
        quality_passed=False,
    )

    def forbidden_decode(_record):
        raise AssertionError("TEST pixels must not decode before receipt validation")

    monkeypatch.setattr(benchmark_module, "_decode_jpeg_rgb", forbidden_decode)
    output = tmp_path / "rejected-test"
    runtime = MockCrossingRuntime()
    with pytest.raises(ValueError, match="quality gate passed"):
        run_crossing_benchmark(
            _config(
                manifest,
                split,
                checkpoint,
                output,
                evaluation_split="test",
                frozen_test_receipt=receipt,
            ),
            runtime=runtime,
        )

    assert not output.exists()
    assert runtime.prepare_calls == 0


def test_test_benchmark_accepts_verified_split_anchored_receipt(tmp_path, monkeypatch):
    manifest, split = _write_dataset(tmp_path)
    checkpoint, _ = _install_checkpoint_fixture(monkeypatch, tmp_path, manifest, split)
    receipt = _write_completed_test_receipt(tmp_path, manifest, split, checkpoint)
    output = tmp_path / "test-benchmark"

    result = run_crossing_benchmark(
        _config(
            manifest,
            split,
            checkpoint,
            output,
            evaluation_split="test",
            frozen_test_receipt=receipt,
            warmup=0,
            runs=1,
        ),
        runtime=MockCrossingRuntime(),
    )

    assert result.summary["run"]["evaluation_split"] == "test"
    assert (
        result.summary["run"]["frozen_test_evaluation_receipt_identity_sha256"]
        == json.loads(receipt.read_text())["receipt_identity_sha256"]
    )
    assert {row["split"] for row in _read_jsonl(output / "raw_frames.jsonl")} == {"test"}


def test_benchmark_defaults_to_validation_and_publishes_complete_evidence(tmp_path, monkeypatch):
    manifest, split = _write_dataset(tmp_path)
    checkpoint, loaded = _install_checkpoint_fixture(monkeypatch, tmp_path, manifest, split)
    output = tmp_path / "evidence"
    created = []

    def factory(candidate):
        assert candidate is loaded
        runtime = MockCrossingRuntime()
        created.append(runtime)
        return runtime

    result = run_crossing_benchmark(
        _config(manifest, split, checkpoint, output),
        runtime_factory=factory,
        repository=tmp_path,
    )

    assert result.output_directory == output.resolve()
    assert {path.name for path in output.iterdir()} == {
        "config.json",
        "environment.json",
        "raw_frames.jsonl",
        "events.jsonl",
        "summary.json",
        "summary.csv",
    }
    raw = _read_jsonl(output / "raw_frames.jsonl")
    assert len(raw) == 8
    assert [(item["run_index"], item["sequence_id"], item["frame_index"]) for item in raw] == [
        (run, sequence, frame)
        for run in (0, 1)
        for sequence, frame in (
            ("validation-standard", 0),
            ("validation-standard", 1),
            ("validation-weather", 0),
            ("validation-weather", 1),
        )
    ]
    assert {item["split"] for item in raw} == {"validation"}
    assert all(
        item["decoded_rgb_to_decision_ns"]
        == item["preprocessing_ns"] + item["inference_ns"] + item["decision_ns"]
        for item in raw
    )
    assert all(item["decode_ns"] >= 0 for item in raw)
    assert {item["alert_threshold"] for item in raw} == {0.6}
    assert [item["state"] for item in raw[:4]] == [
        "CLEAR",
        "CROSSING_ALERT",
        "CROSSING_ALERT",
        "CLEAR",
    ]

    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["run"]["evaluated_frames_per_run"] == 4
    assert summary["run"]["evaluated_frames_total"] == 8
    assert summary["run"]["quality_scored_run_index"] == 0
    assert summary["quality"]["frame"]["evaluated_frames"] == 4
    assert set(summary["quality"]["by_source_category"]) == {
        "standard",
        "adverse_weather",
    }
    assert summary["quality"]["majority_baseline"]["evaluated_frames"] == 4
    assert summary["performance"]["decoded_rgb_to_decision_latency"]["p99_ms"] is not None
    assert summary["deadline"]["timing_scope"] == "decoded_rgb_to_decision"
    assert summary["memory"]["peak_process_rss_bytes"] >= summary["memory"]["post_warmup_rss_bytes"]
    assert len(_read_jsonl(output / "events.jsonl")) == 2

    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    assert config["alert_threshold"] == 0.6
    assert config["identities"]["checkpoint_sha256"] == loaded.artifact_sha256
    assert len(config["identities"]["model_state_sha256"]) == 64
    assert config["runtime"]["artifact_sha256"] == "c" * 64
    assert config["timing"]["jpeg_decode_in_decoded_rgb_to_decision_timing"] is False
    assert config["timing"]["decoded_rgb_to_decision_scope"]
    assert config["opencv_threading_control"] == "cv2.setNumThreads(0)"
    assert config["opencv_threads"] == 1

    runtime = created[0]
    assert runtime.prepare_calls == 1
    assert runtime.preprocess_calls == 10
    assert runtime.inference_calls == 10
    assert runtime.close_calls == 1


def test_effective_identity_and_prediction_order_are_reproducible(tmp_path, monkeypatch):
    manifest, split = _write_dataset(tmp_path)
    checkpoint, _ = _install_checkpoint_fixture(monkeypatch, tmp_path, manifest, split)
    first_output = tmp_path / "first"
    second_output = tmp_path / "second"

    run_crossing_benchmark(
        _config(manifest, split, checkpoint, first_output, warmup=0, runs=1),
        runtime=MockCrossingRuntime(),
        repository=tmp_path,
    )
    run_crossing_benchmark(
        _config(manifest, split, checkpoint, second_output, warmup=0, runs=1),
        runtime=MockCrossingRuntime(),
        repository=tmp_path,
    )

    first_config = json.loads((first_output / "config.json").read_text(encoding="utf-8"))
    second_config = json.loads((second_output / "config.json").read_text(encoding="utf-8"))
    assert first_config["effective_config_sha256"] == second_config["effective_config_sha256"]
    fields = ("run_index", "sequence_id", "frame_index", "label", "probability", "state")
    first_raw = _read_jsonl(first_output / "raw_frames.jsonl")
    second_raw = _read_jsonl(second_output / "raw_frames.jsonl")
    assert [[item[field] for field in fields] for item in first_raw] == [
        [item[field] for field in fields] for item in second_raw
    ]


def test_fingerprint_mismatch_is_rejected_before_runtime_or_output(tmp_path, monkeypatch):
    manifest, split = _write_dataset(tmp_path)
    checkpoint, _ = _install_checkpoint_fixture(
        monkeypatch,
        tmp_path,
        manifest,
        split,
        digest_override="f" * 64,
    )
    output = tmp_path / "mismatch"
    runtime = MockCrossingRuntime()

    with pytest.raises(ValueError, match="dataset fingerprint"):
        run_crossing_benchmark(
            _config(manifest, split, checkpoint, output),
            runtime=runtime,
        )

    assert not output.exists()
    assert runtime.prepare_calls == 0
    assert runtime.close_calls == 0


def test_existing_output_is_never_overwritten(tmp_path, monkeypatch):
    manifest, split = _write_dataset(tmp_path)
    checkpoint, _ = _install_checkpoint_fixture(monkeypatch, tmp_path, manifest, split)
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("preserve", encoding="utf-8")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        run_crossing_benchmark(
            _config(manifest, split, checkpoint, output),
            runtime=MockCrossingRuntime(),
        )

    assert sentinel.read_text(encoding="utf-8") == "preserve"


@pytest.mark.parametrize("failure", ["validation", "runtime"])
def test_validation_and_runtime_failures_leave_no_destination_or_staging(
    tmp_path, monkeypatch, failure
):
    manifest, split = _write_dataset(tmp_path)
    checkpoint, _ = _install_checkpoint_fixture(monkeypatch, tmp_path, manifest, split)
    output = tmp_path / f"failed-{failure}"
    runtime = MockCrossingRuntime(fail_on_inference_call=4)
    if failure == "validation":
        (tmp_path / "validation-standard" / "0-0.jpg").write_bytes(b"not a JPEG")

    expected = CrossingDataError if failure == "validation" else RuntimeError
    with pytest.raises(expected):
        run_crossing_benchmark(
            _config(manifest, split, checkpoint, output, warmup=2),
            runtime=runtime,
        )

    assert not output.exists()
    assert not list(tmp_path.glob(f".{output.name}.staging-*"))
    if failure == "runtime":
        assert runtime.close_calls == 1
