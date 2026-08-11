"""PyTorch eager and TorchScript CPU runtimes for crossing classification."""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np

from deadlineai.crossing.runtime.base import (
    CrossingRuntime,
    PreprocessorCallable,
    RuntimeMetadata,
    artifact_identity,
    validate_decoded_rgb,
)
from deadlineai.crossing.runtime.binding import (
    CheckpointArtifactBinding,
    artifact_binding_sidecar_path,
    load_and_verify_artifact_binding,
    write_artifact_binding_sidecar,
)

TorchExecutionMode = Literal["eager", "torchscript"]


def _configure_torch_threads(torch: Any, cpu_threads: int, interop_threads: int) -> None:
    """Configure global CPU pools, rejecting an already-fixed conflicting inter-op pool."""
    torch.set_num_threads(cpu_threads)
    try:
        torch.set_num_interop_threads(interop_threads)
    except RuntimeError as exc:
        actual = int(torch.get_num_interop_threads())
        if actual != interop_threads:
            raise RuntimeError(
                "PyTorch inter-op threads were already initialized to "
                f"{actual}; requested {interop_threads}. Start a fresh process for this run."
            ) from exc


def _single_torch_logit(torch: Any, output: Any) -> float:
    if not isinstance(output, torch.Tensor):
        raise TypeError("crossing model must return one Tensor containing one raw logit")
    if output.numel() != 1:
        raise ValueError(f"crossing model returned {output.numel()} values; expected one raw logit")
    value = float(output.detach().cpu().reshape(-1)[0].item())
    if not np.isfinite(value):
        raise ValueError("crossing model returned a non-finite logit")
    return value


class TorchCrossingRuntime(CrossingRuntime):
    """Explicit CPU-only PyTorch runtime with conversion outside frame timing."""

    backend_name = "torch-cpu"

    def __init__(
        self,
        *,
        model: Any,
        preprocessor: PreprocessorCallable,
        model_name: str = "mobilenet_v3_small_crossing",
        execution_mode: TorchExecutionMode = "eager",
        cpu_threads: int = 1,
        interop_threads: int = 1,
        checkpoint_path: str | Path | None = None,
        torchscript_artifact_path: str | Path | None = None,
        checkpoint_binding: CheckpointArtifactBinding | None = None,
        freeze_torchscript: bool = True,
    ) -> None:
        if execution_mode not in {"eager", "torchscript"}:
            raise ValueError(f"unsupported PyTorch execution mode: {execution_mode}")
        if cpu_threads < 1 or interop_threads < 1:
            raise ValueError("PyTorch thread counts must be positive")
        if execution_mode == "eager" and torchscript_artifact_path is not None:
            raise ValueError("torchscript_artifact_path requires execution_mode='torchscript'")
        if execution_mode == "torchscript" and checkpoint_binding is None:
            raise ValueError("TorchScript export/load requires an exact checkpoint binding")
        if not callable(preprocessor):
            raise TypeError("preprocessor must be callable")

        import torch

        startup_start = time.perf_counter_ns()
        _configure_torch_threads(torch, cpu_threads, interop_threads)
        self._torch = torch
        self._preprocessor = preprocessor
        self._device = torch.device("cpu")
        self._closed = False
        self.execution_mode = execution_mode
        self.checkpoint_binding = checkpoint_binding

        eager_model = model.eval().to(self._device)
        if checkpoint_binding is not None:
            checkpoint_binding.assert_model(eager_model)
        if checkpoint_path is not None and checkpoint_binding is not None:
            checkpoint_sha256, _ = artifact_identity(path=checkpoint_path)
            if checkpoint_sha256 != checkpoint_binding.checkpoint_sha256:
                raise ValueError("checkpoint path does not match the runtime checkpoint binding")
        serialized_artifact: bytes | None = None
        artifact_path: Path | None = None
        if execution_mode == "torchscript":
            assert checkpoint_binding is not None
            conversion_start = time.perf_counter_ns()
            if torchscript_artifact_path is not None:
                artifact_path = Path(torchscript_artifact_path).expanduser().resolve()
                artifact_path.parent.mkdir(parents=True, exist_ok=True)
                sidecar_path = artifact_binding_sidecar_path(artifact_path)
                if not artifact_path.exists() and sidecar_path.exists():
                    raise FileExistsError(
                        f"orphan TorchScript checkpoint binding already exists: {sidecar_path}"
                    )
                if artifact_path.exists():
                    load_and_verify_artifact_binding(artifact_path, checkpoint_binding)
                    serialized_artifact = artifact_path.read_bytes()
                    self._model = torch.jit.load(
                        str(artifact_path), map_location=self._device
                    ).eval()
                else:
                    scripted = torch.jit.script(eager_model)
                    if freeze_torchscript:
                        # Disabling numeric optimizations makes freezing an inference-structure
                        # operation; output consistency is verified by the benchmark harness.
                        scripted = torch.jit.freeze(scripted, optimize_numerics=False)
                    self._model = scripted
                    buffer = io.BytesIO()
                    torch.jit.save(scripted, buffer)
                    serialized_artifact = buffer.getvalue()
                    artifact_path.write_bytes(serialized_artifact)
                    write_artifact_binding_sidecar(artifact_path, checkpoint_binding)
            else:
                scripted = torch.jit.script(eager_model)
                if freeze_torchscript:
                    scripted = torch.jit.freeze(scripted, optimize_numerics=False)
                self._model = scripted
                buffer = io.BytesIO()
                torch.jit.save(scripted, buffer)
                serialized_artifact = buffer.getvalue()
            conversion_ns = time.perf_counter_ns() - conversion_start
        else:
            self._model = eager_model
            conversion_ns = 0

        if serialized_artifact is not None:
            artifact_sha256, artifact_size_bytes = artifact_identity(payload=serialized_artifact)
        elif checkpoint_path is not None:
            artifact_path = Path(checkpoint_path).expanduser().resolve()
            artifact_sha256, artifact_size_bytes = artifact_identity(path=artifact_path)
        else:
            artifact_sha256 = None
            artifact_size_bytes = None

        self._metadata = RuntimeMetadata(
            backend=self.backend_name,
            execution_mode=execution_mode,
            model_name=model_name,
            device=str(self._device),
            precision="fp32",
            cpu_threads=cpu_threads,
            interop_threads=interop_threads,
            startup_ns=time.perf_counter_ns() - startup_start,
            conversion_ns=conversion_ns,
            artifact_path=str(artifact_path) if artifact_path is not None else None,
            artifact_sha256=artifact_sha256,
            artifact_size_bytes=artifact_size_bytes,
        )

    @property
    def metadata(self) -> RuntimeMetadata:
        return self._metadata

    def preprocess(self, frame: np.ndarray) -> Any:
        validate_decoded_rgb(frame)
        processed = self._preprocessor(frame)
        if isinstance(processed, np.ndarray):
            if processed.dtype != np.float32:
                raise ValueError("shared preprocessor must return FP32 values")
            tensor = self._torch.from_numpy(processed)
        elif isinstance(processed, self._torch.Tensor):
            if processed.dtype != self._torch.float32:
                raise ValueError("shared preprocessor must return FP32 values")
            tensor = processed
        else:
            raise TypeError("shared preprocessor must return a numpy array or torch Tensor")

        if tensor.ndim == 3:
            if tensor.shape[0] != 3:
                raise ValueError("shared preprocessor must return CHW or NCHW RGB data")
            tensor = tensor.unsqueeze(0)
        elif tensor.ndim != 4 or tensor.shape[0] != 1 or tensor.shape[1] != 3:
            raise ValueError("shared preprocessor must return one CHW or NCHW RGB image")
        return tensor.to(device=self._device, dtype=self._torch.float32).contiguous()

    def infer(self, model_input: Any) -> float:
        if self._closed:
            raise RuntimeError("PyTorch crossing runtime is closed")
        with self._torch.inference_mode():
            output = self._model(model_input)
        # Reading the scalar makes completion explicit even though CPU execution is synchronous.
        return _single_torch_logit(self._torch, output)

    def close(self) -> None:
        self._closed = True
        self._model = None
