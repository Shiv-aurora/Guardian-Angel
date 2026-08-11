import hashlib
from functools import partial

import numpy as np
import pytest
import torch

from deadlineai.crossing.preprocess import PreprocessConfig, preprocess_rgb
from deadlineai.crossing.runtime.torch_runtime import TorchCrossingRuntime

from .runtime_test_helpers import checkpoint_binding


class MeanLogitModel(torch.nn.Module):
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return image.mean().reshape(1, 1)


def normalized_chw(frame: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(frame.transpose(2, 0, 1), dtype=np.float32) / 255.0


def current_thread_counts() -> tuple[int, int]:
    return torch.get_num_threads(), torch.get_num_interop_threads()


def test_torch_eager_runtime_is_cpu_only_and_returns_one_logit(tmp_path):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"frozen-checkpoint")
    model = MeanLogitModel()
    preprocessing = PreprocessConfig(width=7, height=4)
    binding = checkpoint_binding(
        model,
        preprocessing,
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    )
    cpu_threads, interop_threads = current_thread_counts()
    runtime = TorchCrossingRuntime(
        model=model,
        preprocessor=partial(
            preprocess_rgb,
            config=preprocessing,
        ),
        execution_mode="eager",
        cpu_threads=cpu_threads,
        interop_threads=interop_threads,
        checkpoint_path=checkpoint,
        checkpoint_binding=binding,
    )
    frame = np.full((4, 7, 3), 255, dtype=np.uint8)

    model_input = runtime.preprocess(frame)
    logit = runtime.infer(model_input)

    assert model_input.shape == (1, 3, 4, 7)
    assert model_input.dtype == torch.float32
    assert model_input.device.type == "cpu"
    assert logit == pytest.approx(model_input.mean().item())
    assert runtime.metadata.device == "cpu"
    assert runtime.metadata.precision == "fp32"
    assert runtime.metadata.artifact_sha256 == hashlib.sha256(b"frozen-checkpoint").hexdigest()
    assert runtime.metadata.artifact_size_bytes == len(b"frozen-checkpoint")
    assert runtime.metadata.startup_ns >= runtime.metadata.conversion_ns >= 0
    assert runtime.metadata.to_dict()["backend"] == "torch-cpu"


def test_torchscript_conversion_is_outside_inference_and_serialized(tmp_path):
    cpu_threads, interop_threads = current_thread_counts()
    artifact = tmp_path / "crossing.pt"
    model = MeanLogitModel()
    binding = checkpoint_binding(model, PreprocessConfig(width=5, height=2))
    runtime = TorchCrossingRuntime(
        model=model,
        preprocessor=normalized_chw,
        execution_mode="torchscript",
        cpu_threads=cpu_threads,
        interop_threads=interop_threads,
        torchscript_artifact_path=artifact,
        checkpoint_binding=binding,
    )
    frame = np.full((2, 5, 3), 64, dtype=np.uint8)

    assert runtime.infer(runtime.preprocess(frame)) == pytest.approx(64 / 255)
    assert artifact.is_file()
    assert runtime.metadata.execution_mode == "torchscript"
    assert runtime.metadata.artifact_path == str(artifact.resolve())
    assert runtime.metadata.artifact_sha256 == hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert runtime.metadata.artifact_size_bytes == artifact.stat().st_size
    assert runtime.metadata.conversion_ns > 0
    assert (tmp_path / "crossing.pt.binding.json").is_file()

    with pytest.raises(ValueError, match="different checkpoint identity"):
        TorchCrossingRuntime(
            model=MeanLogitModel(),
            preprocessor=normalized_chw,
            execution_mode="torchscript",
            cpu_threads=cpu_threads,
            interop_threads=interop_threads,
            torchscript_artifact_path=artifact,
            checkpoint_binding=checkpoint_binding(
                MeanLogitModel(),
                PreprocessConfig(width=5, height=2),
                checkpoint_sha256="d" * 64,
            ),
        )


def test_torch_runtime_rejects_non_fp32_shared_preprocessing():
    cpu_threads, interop_threads = current_thread_counts()
    runtime = TorchCrossingRuntime(
        model=MeanLogitModel(),
        preprocessor=lambda frame: frame.transpose(2, 0, 1),
        cpu_threads=cpu_threads,
        interop_threads=interop_threads,
    )

    with pytest.raises(ValueError, match="FP32"):
        runtime.preprocess(np.zeros((4, 7, 3), dtype=np.uint8))


def test_torch_runtime_rejects_multi_logit_models():
    class TwoLogits(torch.nn.Module):
        def forward(self, image: torch.Tensor) -> torch.Tensor:
            return torch.zeros((1, 2), dtype=image.dtype)

    cpu_threads, interop_threads = current_thread_counts()
    runtime = TorchCrossingRuntime(
        model=TwoLogits(),
        preprocessor=normalized_chw,
        cpu_threads=cpu_threads,
        interop_threads=interop_threads,
    )

    with pytest.raises(ValueError, match="expected one raw logit"):
        runtime.infer(runtime.preprocess(np.zeros((4, 7, 3), dtype=np.uint8)))


def test_closed_torch_runtime_refuses_inference():
    cpu_threads, interop_threads = current_thread_counts()
    runtime = TorchCrossingRuntime(
        model=MeanLogitModel(),
        preprocessor=normalized_chw,
        cpu_threads=cpu_threads,
        interop_threads=interop_threads,
    )
    model_input = runtime.preprocess(np.zeros((4, 7, 3), dtype=np.uint8))
    runtime.close()

    with pytest.raises(RuntimeError, match="closed"):
        runtime.infer(model_input)
