"""Validated runtime factories used by the additive crossing benchmark CLI."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal

from deadlineai.crossing.executorch_quantization import ExecuTorchINT8CrossingRuntime
from deadlineai.crossing.model import LoadedCrossingCheckpoint
from deadlineai.crossing.preprocess import preprocess_rgb
from deadlineai.crossing.quantization import ONNXStaticINT8CrossingRuntime
from deadlineai.crossing.runtime.base import CrossingRuntime
from deadlineai.crossing.runtime.binding import CheckpointArtifactBinding
from deadlineai.crossing.runtime.executorch_runtime import ExecuTorchCrossingRuntime
from deadlineai.crossing.runtime.onnx_runtime import ONNXCrossingRuntime
from deadlineai.crossing.runtime.torch_runtime import TorchCrossingRuntime

CrossingBackend = Literal[
    "torch-cpu",
    "onnxruntime-cpu",
    "executorch-xnnpack",
    "executorch-xnnpack-int8",
    "onnxruntime-int8",
]


@dataclass(frozen=True, slots=True)
class CrossingRuntimeFactoryConfig:
    """Backend controls whose relevance is checked before expensive model initialization."""

    backend: CrossingBackend
    checkpoint_path: Path
    artifact_path: Path | None = None
    execution_mode: Literal["eager", "torchscript"] | None = None
    cpu_threads: int | None = None
    interop_threads: int | None = None
    onnx_exporter: Literal["dynamo", "legacy"] | None = None

    def __post_init__(self) -> None:
        if self.backend not in {
            "torch-cpu",
            "onnxruntime-cpu",
            "executorch-xnnpack",
            "executorch-xnnpack-int8",
            "onnxruntime-int8",
        }:
            raise ValueError(f"unsupported crossing backend: {self.backend}")
        if not isinstance(self.checkpoint_path, Path):
            object.__setattr__(self, "checkpoint_path", Path(self.checkpoint_path))
        if self.artifact_path is not None and not isinstance(self.artifact_path, Path):
            object.__setattr__(self, "artifact_path", Path(self.artifact_path))
        if self.execution_mode not in {None, "eager", "torchscript"}:
            raise ValueError("execution_mode must be eager or torchscript when provided")
        if self.onnx_exporter not in {None, "dynamo", "legacy"}:
            raise ValueError("onnx_exporter must be dynamo or legacy when provided")
        for name, value in (
            ("cpu_threads", self.cpu_threads),
            ("interop_threads", self.interop_threads),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer when provided")

        if self.backend == "torch-cpu":
            if self.onnx_exporter is not None:
                raise ValueError("--exporter is valid only for onnxruntime-cpu")
            mode = self.execution_mode or "eager"
            if mode == "eager" and self.artifact_path is not None:
                raise ValueError("--artifact is valid for torch-cpu only with torchscript")
            if mode == "torchscript" and self.artifact_path is None:
                raise ValueError("torch-cpu torchscript requires --artifact for bound evidence")
        else:
            if self.execution_mode is not None:
                raise ValueError("--execution-mode is valid only for torch-cpu")
            if self.artifact_path is None:
                raise ValueError(f"backend {self.backend} requires --artifact")
            if self.backend != "onnxruntime-cpu" and self.onnx_exporter is not None:
                raise ValueError("--exporter is valid only for onnxruntime-cpu")

        if self.backend in {"executorch-xnnpack", "executorch-xnnpack-int8"}:
            if self.cpu_threads is None:
                raise ValueError(
                    "ExecuTorch/XNNPACK requires explicit --cpu-threads so the process-global "
                    "pool can be configured and verified before PTE loading"
                )
            if self.interop_threads is not None:
                raise ValueError(
                    "ExecuTorch/XNNPACK does not expose a separate interop-thread control; "
                    "omit --interop-threads"
                )


def build_crossing_runtime_factory(config: CrossingRuntimeFactoryConfig):
    """Return a factory invoked with the already-verified CPU checkpoint."""
    cpu_threads = config.cpu_threads or 1
    interop_threads = config.interop_threads or 1

    def factory(checkpoint: LoadedCrossingCheckpoint) -> CrossingRuntime:
        metadata = checkpoint.metadata
        checkpoint_binding = CheckpointArtifactBinding.from_checkpoint(checkpoint)
        preprocessing = metadata.preprocessing
        preprocessor = partial(preprocess_rgb, config=preprocessing)
        input_shape = (1, 3, preprocessing.height, preprocessing.width)
        model_name = metadata.model.architecture

        if config.backend == "torch-cpu":
            execution_mode = config.execution_mode or "eager"
            return TorchCrossingRuntime(
                model=checkpoint.model,
                preprocessor=preprocessor,
                model_name=model_name,
                execution_mode=execution_mode,
                cpu_threads=cpu_threads,
                interop_threads=interop_threads,
                checkpoint_path=config.checkpoint_path,
                checkpoint_binding=checkpoint_binding,
                torchscript_artifact_path=(
                    config.artifact_path if execution_mode == "torchscript" else None
                ),
            )
        if config.backend == "onnxruntime-cpu":
            assert config.artifact_path is not None
            return ONNXCrossingRuntime(
                artifact_path=config.artifact_path,
                input_shape=input_shape,
                preprocessor=preprocessor,
                checkpoint_binding=checkpoint_binding,
                model=checkpoint.model,
                model_name=model_name,
                cpu_threads=cpu_threads,
                interop_threads=interop_threads,
                exporter=config.onnx_exporter or "dynamo",
            )
        if config.backend == "executorch-xnnpack":
            assert config.artifact_path is not None
            return ExecuTorchCrossingRuntime(
                artifact_path=config.artifact_path,
                input_shape=input_shape,
                preprocessor=preprocessor,
                checkpoint_binding=checkpoint_binding,
                cpu_threads=cpu_threads,
                model=checkpoint.model,
                model_name=model_name,
            )
        if config.backend == "executorch-xnnpack-int8":
            assert config.artifact_path is not None
            return ExecuTorchINT8CrossingRuntime(
                artifact_path=config.artifact_path,
                preprocessing=preprocessing,
                checkpoint_binding=checkpoint_binding,
                cpu_threads=cpu_threads,
            )
        if config.backend == "onnxruntime-int8":
            assert config.artifact_path is not None
            return ONNXStaticINT8CrossingRuntime(
                output_directory=config.artifact_path,
                preprocessing=preprocessing,
                checkpoint_binding=checkpoint_binding,
                cpu_threads=cpu_threads,
                interop_threads=interop_threads,
            )
        raise ValueError(f"unsupported crossing backend: {config.backend}")

    return factory
