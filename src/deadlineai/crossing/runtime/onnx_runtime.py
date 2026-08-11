"""ONNX Runtime CPU adapter for the frozen crossing classifier."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Literal

import numpy as np

from deadlineai.crossing.runtime.base import (
    CrossingRuntime,
    LogitConsistency,
    PreprocessorCallable,
    RuntimeMetadata,
    artifact_identity,
    compare_logits,
    validate_decoded_rgb,
)
from deadlineai.crossing.runtime.binding import (
    CheckpointArtifactBinding,
    artifact_binding_sidecar_path,
    load_and_verify_artifact_binding,
    write_artifact_binding_sidecar,
)


def _validate_input_shape(input_shape: tuple[int, int, int, int]) -> None:
    if len(input_shape) != 4 or any(
        isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in input_shape
    ):
        raise ValueError("ONNX input shape must contain four positive integers")
    if input_shape[0] != 1 or input_shape[1] != 3:
        raise ValueError("ONNX crossing runtime requires fixed input shape 1x3xHxW")


def _single_numpy_logit(output: Any) -> float:
    values = np.asarray(output)
    if values.size != 1:
        raise ValueError(f"crossing model returned {values.size} values; expected one raw logit")
    value = float(values.reshape(-1)[0])
    if not np.isfinite(value):
        raise ValueError("crossing model returned a non-finite logit")
    return value


class ONNXCrossingRuntime(CrossingRuntime):
    """Fixed-shape ONNX Runtime adapter using only the synchronous CPU provider."""

    backend_name = "onnxruntime-cpu"

    def __init__(
        self,
        *,
        artifact_path: str | Path,
        input_shape: tuple[int, int, int, int],
        preprocessor: PreprocessorCallable,
        checkpoint_binding: CheckpointArtifactBinding,
        model: Any | None = None,
        model_name: str = "mobilenet_v3_small_crossing",
        cpu_threads: int = 1,
        interop_threads: int = 1,
        opset_version: int = 18,
        exporter: Literal["dynamo", "legacy"] = "dynamo",
        overwrite_artifact: bool = False,
        verify_export: bool = True,
    ) -> None:
        _validate_input_shape(input_shape)
        if cpu_threads < 1 or interop_threads < 1:
            raise ValueError("ONNX Runtime thread counts must be positive")
        if opset_version < 10:
            raise ValueError("ONNX opset must be at least 10")
        if exporter not in {"dynamo", "legacy"}:
            raise ValueError(f"unsupported ONNX exporter: {exporter}")
        if not callable(preprocessor):
            raise TypeError("preprocessor must be callable")
        if not isinstance(checkpoint_binding, CheckpointArtifactBinding):
            raise TypeError("checkpoint_binding must be an exact CheckpointArtifactBinding")

        startup_start = time.perf_counter_ns()
        self.artifact_path = Path(artifact_path).expanduser().resolve()
        self.input_shape = input_shape
        self._preprocessor = preprocessor
        self._closed = False
        self.checkpoint_binding = checkpoint_binding
        conversion_ns = 0

        should_export = overwrite_artifact or not self.artifact_path.is_file()
        if should_export:
            if model is None:
                raise FileNotFoundError(
                    f"ONNX artifact does not exist and no export model was provided: "
                    f"{self.artifact_path}"
                )
            checkpoint_binding.assert_model(model)
            binding_sidecar = artifact_binding_sidecar_path(self.artifact_path)
            if (
                not overwrite_artifact
                and not self.artifact_path.exists()
                and binding_sidecar.exists()
            ):
                raise FileExistsError(
                    f"orphan ONNX checkpoint binding already exists: {binding_sidecar}"
                )
            conversion_start = time.perf_counter_ns()
            self._export(
                model,
                opset_version=opset_version,
                exporter=exporter,
                verify_export=verify_export,
                cpu_threads=cpu_threads,
                interop_threads=interop_threads,
            )
            checkpoint_binding.assert_model(model)
            write_artifact_binding_sidecar(
                self.artifact_path,
                checkpoint_binding,
                overwrite=overwrite_artifact,
            )
            conversion_ns = time.perf_counter_ns() - conversion_start
        else:
            load_and_verify_artifact_binding(self.artifact_path, checkpoint_binding)

        self._load_session(cpu_threads=cpu_threads, interop_threads=interop_threads)
        artifact_sha256, artifact_size_bytes = artifact_identity(path=self.artifact_path)
        self._metadata = RuntimeMetadata(
            backend=self.backend_name,
            execution_mode="onnxruntime",
            model_name=model_name,
            device="cpu",
            precision="fp32",
            cpu_threads=cpu_threads,
            interop_threads=interop_threads,
            startup_ns=time.perf_counter_ns() - startup_start,
            conversion_ns=conversion_ns,
            artifact_path=str(self.artifact_path),
            artifact_sha256=artifact_sha256,
            artifact_size_bytes=artifact_size_bytes,
        )

    @property
    def metadata(self) -> RuntimeMetadata:
        return self._metadata

    def _export(
        self,
        model: Any,
        *,
        opset_version: int,
        exporter: Literal["dynamo", "legacy"],
        verify_export: bool,
        cpu_threads: int,
        interop_threads: int,
    ) -> None:
        import onnx
        import torch

        from deadlineai.crossing.runtime.torch_runtime import (
            _configure_torch_threads,
            _single_torch_logit,
        )

        _configure_torch_threads(torch, cpu_threads, interop_threads)
        export_model = model.eval().to(torch.device("cpu"))
        example_input = torch.zeros(self.input_shape, dtype=torch.float32)
        with torch.inference_mode():
            _single_torch_logit(torch, export_model(example_input))

        self.artifact_path.parent.mkdir(parents=True, exist_ok=True)
        export_options: dict[str, Any] = {
            "input_names": ["image"],
            "output_names": ["logit"],
            "opset_version": opset_version,
            "dynamo": exporter == "dynamo",
            "external_data": False,
        }
        if exporter == "dynamo":
            export_options["verify"] = verify_export
        try:
            torch.onnx.export(
                export_model,
                (example_input,),
                self.artifact_path,
                **export_options,
            )
        except ModuleNotFoundError as exc:
            if exporter == "dynamo" and exc.name == "onnxscript":
                raise RuntimeError(
                    "the current torch.export-based ONNX exporter requires onnxscript; "
                    "install it in the runtime environment or explicitly select exporter='legacy'"
                ) from exc
            raise
        onnx.checker.check_model(onnx.load(self.artifact_path))

    def _load_session(self, *, cpu_threads: int, interop_threads: int) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = cpu_threads
        options.inter_op_num_threads = interop_threads
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self._session = ort.InferenceSession(
            str(self.artifact_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        providers = self._session.get_providers()
        if providers != ["CPUExecutionProvider"]:
            raise RuntimeError(f"unexpected ONNX Runtime providers: {providers}")
        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("ONNX crossing artifact must have exactly one input and one output")
        model_shape = tuple(inputs[0].shape)
        if model_shape != self.input_shape:
            raise ValueError(
                f"ONNX artifact shape {model_shape} does not match configured {self.input_shape}"
            )
        self._input_name = str(inputs[0].name)
        self._output_name = str(outputs[0].name)

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        validate_decoded_rgb(frame)
        processed = self._preprocessor(frame)
        if hasattr(processed, "detach") and hasattr(processed, "cpu"):
            processed = processed.detach().cpu().numpy()
        values = np.asarray(processed)
        if values.dtype != np.float32:
            raise ValueError("shared preprocessor must return FP32 values")
        if values.ndim == 3:
            if values.shape[0] != 3:
                raise ValueError("shared preprocessor must return CHW or NCHW RGB data")
            values = values[np.newaxis, ...]
        if values.shape != self.input_shape:
            raise ValueError(
                f"preprocessed input shape {values.shape} does not match fixed {self.input_shape}"
            )
        return np.ascontiguousarray(values, dtype=np.float32)

    def infer(self, model_input: np.ndarray) -> float:
        if self._closed:
            raise RuntimeError("ONNX crossing runtime is closed")
        if not isinstance(model_input, np.ndarray) or model_input.shape != self.input_shape:
            raise ValueError(f"ONNX model input must have shape {self.input_shape}")
        output = self._session.run(
            [self._output_name],
            {self._input_name: model_input},
        )[0]
        return _single_numpy_logit(output)

    def check_numeric_consistency(
        self,
        model_input: np.ndarray,
        reference_model: Any,
        *,
        atol: float = 1e-5,
        rtol: float = 1e-4,
    ) -> LogitConsistency:
        """Compare this runtime with an eager CPU model on identical tensor values."""
        import torch

        from deadlineai.crossing.runtime.torch_runtime import _single_torch_logit

        tensor = torch.from_numpy(np.ascontiguousarray(model_input)).to(dtype=torch.float32)
        eager_model = reference_model.eval().to(torch.device("cpu"))
        with torch.inference_mode():
            reference_logit = _single_torch_logit(torch, eager_model(tensor))
        candidate_logit = self.infer(model_input)
        return compare_logits(
            reference_logit,
            candidate_logit,
            atol=atol,
            rtol=rtol,
        )

    def close(self) -> None:
        self._closed = True
        self._session = None
