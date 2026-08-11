import numpy as np
import pytest
import torch

import deadlineai.crossing.runtime.factory as factory_module
from deadlineai.crossing.model import (
    CrossingCheckpointMetadata,
    CrossingModelConfig,
    LoadedCrossingCheckpoint,
)
from deadlineai.crossing.preprocess import PreprocessConfig
from deadlineai.crossing.runtime.factory import (
    CrossingRuntimeFactoryConfig,
    build_crossing_runtime_factory,
)


def _checkpoint():
    metadata = CrossingCheckpointMetadata(
        model=CrossingModelConfig(input_width=8, input_height=6, weights_id=None),
        preprocessing=PreprocessConfig(width=8, height=6),
        alert_threshold=0.42,
        training_seed=1,
        selected_epoch=2,
    )
    return LoadedCrossingCheckpoint(torch.nn.Linear(1, 1), metadata, "a" * 64)


def test_torch_factory_uses_checkpoint_preprocessing_and_explicit_cpu_controls(
    tmp_path, monkeypatch
):
    captured = {}
    sentinel = object()

    def fake_runtime(**kwargs):
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(factory_module, "TorchCrossingRuntime", fake_runtime)
    checkpoint_path = tmp_path / "best.pt"
    artifact = tmp_path / "model.ts"
    runtime_factory = build_crossing_runtime_factory(
        CrossingRuntimeFactoryConfig(
            backend="torch-cpu",
            checkpoint_path=checkpoint_path,
            artifact_path=artifact,
            execution_mode="torchscript",
            cpu_threads=4,
            interop_threads=1,
        )
    )

    result = runtime_factory(_checkpoint())

    assert result is sentinel
    assert captured["execution_mode"] == "torchscript"
    assert captured["cpu_threads"] == 4
    assert captured["interop_threads"] == 1
    assert captured["checkpoint_path"] == checkpoint_path
    assert captured["torchscript_artifact_path"] == artifact
    assert captured["checkpoint_binding"].checkpoint_sha256 == "a" * 64
    processed = captured["preprocessor"](np.zeros((4, 6, 3), dtype=np.uint8))
    assert processed.shape == (3, 6, 8)
    assert processed.dtype == np.float32


def test_int8_factory_uses_verified_artifact_directory_and_checkpoint_preprocessing(
    tmp_path, monkeypatch
):
    captured = {}
    sentinel = object()

    def fake_runtime(**kwargs):
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(factory_module, "ONNXStaticINT8CrossingRuntime", fake_runtime)
    artifact = tmp_path / "int8"
    runtime_factory = build_crossing_runtime_factory(
        CrossingRuntimeFactoryConfig(
            backend="onnxruntime-int8",
            checkpoint_path=tmp_path / "best.pt",
            artifact_path=artifact,
            cpu_threads=2,
            interop_threads=1,
        )
    )

    assert runtime_factory(_checkpoint()) is sentinel
    assert captured["output_directory"] == artifact
    assert captured["preprocessing"] == PreprocessConfig(width=8, height=6)
    assert captured["cpu_threads"] == 2
    assert captured["checkpoint_binding"].model_state_sha256


def test_executorch_int8_factory_is_bound_and_uses_verified_thread_control(tmp_path, monkeypatch):
    captured = {}
    sentinel = object()

    def fake_runtime(**kwargs):
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(factory_module, "ExecuTorchINT8CrossingRuntime", fake_runtime)
    artifact = tmp_path / "model.int8.pte"
    runtime_factory = build_crossing_runtime_factory(
        CrossingRuntimeFactoryConfig(
            backend="executorch-xnnpack-int8",
            checkpoint_path=tmp_path / "best.pt",
            artifact_path=artifact,
            cpu_threads=1,
        )
    )

    assert runtime_factory(_checkpoint()) is sentinel
    assert captured["artifact_path"] == artifact
    assert captured["cpu_threads"] == 1
    assert captured["checkpoint_binding"].checkpoint_sha256 == "a" * 64


def test_executorch_fp32_factory_forwards_explicit_verified_thread_control(tmp_path, monkeypatch):
    captured = {}
    sentinel = object()

    def fake_runtime(**kwargs):
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(factory_module, "ExecuTorchCrossingRuntime", fake_runtime)
    artifact = tmp_path / "model.pte"
    runtime_factory = build_crossing_runtime_factory(
        CrossingRuntimeFactoryConfig(
            backend="executorch-xnnpack",
            checkpoint_path=tmp_path / "best.pt",
            artifact_path=artifact,
            cpu_threads=1,
        )
    )

    assert runtime_factory(_checkpoint()) is sentinel
    assert captured["artifact_path"] == artifact
    assert captured["cpu_threads"] == 1
    assert captured["checkpoint_binding"].checkpoint_sha256 == "a" * 64


@pytest.mark.parametrize(
    "kwargs",
    [
        {"backend": "onnxruntime-cpu"},
        {"backend": "onnxruntime-int8"},
        {"backend": "executorch-xnnpack"},
        {"backend": "executorch-xnnpack-int8"},
        {"backend": "torch-cpu", "execution_mode": "torchscript"},
        {
            "backend": "onnxruntime-cpu",
            "artifact_path": "model.onnx",
            "execution_mode": "eager",
        },
        {
            "backend": "torch-cpu",
            "onnx_exporter": "legacy",
        },
        {
            "backend": "executorch-xnnpack",
            "artifact_path": "model.pte",
        },
        {
            "backend": "executorch-xnnpack-int8",
            "artifact_path": "model.int8.pte",
        },
        {
            "backend": "executorch-xnnpack",
            "artifact_path": "model.pte",
            "cpu_threads": 1,
            "interop_threads": 1,
        },
        {
            "backend": "executorch-xnnpack-int8",
            "artifact_path": "model.int8.pte",
            "cpu_threads": 1,
            "interop_threads": 1,
        },
    ],
)
def test_runtime_factory_rejects_missing_or_irrelevant_backend_controls(tmp_path, kwargs):
    with pytest.raises(ValueError):
        CrossingRuntimeFactoryConfig(checkpoint_path=tmp_path / "best.pt", **kwargs)
