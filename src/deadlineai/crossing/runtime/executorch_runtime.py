"""Optional ExecuTorch 1.3 FP32 runtime lowered to the XNNPACK CPU delegate."""

from __future__ import annotations

import importlib.metadata
import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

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
from deadlineai.crossing.runtime.executorch_threading import (
    EXECUTORCH_THREAD_COUNT_API,
    EXECUTORCH_THREAD_COUNT_API_STATUS,
    EXECUTORCH_THREAD_COUNT_SOURCE,
    configure_executorch_threadpool,
    validate_executorch_cpu_threads,
)


class ExecuTorchUnavailableError(RuntimeError):
    """Raised when the optional runtime/export package is not usable."""


@dataclass(frozen=True, slots=True)
class _ExecuTorchBindings:
    torch: Any
    export: Any
    lower: Any
    partitioner_factory: Any
    compile_config_factory: Any
    runtime_get: Any
    reset_threadpool: Any
    get_thread_count: Any
    version: str


@dataclass(frozen=True, slots=True)
class ExecuTorchExportResult:
    artifact_path: Path
    delegation_manifest_path: Path
    artifact_sha256: str
    artifact_size_bytes: int
    xnnpack_delegate_call_count: int
    conversion_ns: int
    executorch_version: str


@dataclass(frozen=True, slots=True)
class ExecuTorchRuntimeMetadata(RuntimeMetadata):
    """Runtime metadata that proves XNNPACK was present in the lowered graph and runtime."""

    xnnpack_delegate_call_count: int
    xnnpack_backend_registered: bool
    delegation_manifest_path: str
    executorch_version: str
    runtime_thread_count_source: str = EXECUTORCH_THREAD_COUNT_SOURCE
    runtime_thread_count_api: str = EXECUTORCH_THREAD_COUNT_API
    runtime_thread_count_api_status: str = EXECUTORCH_THREAD_COUNT_API_STATUS

    def __post_init__(self) -> None:
        RuntimeMetadata.__post_init__(self)
        if self.xnnpack_delegate_call_count < 1:
            raise ValueError("XNNPACK delegate call count must be positive")
        if not self.xnnpack_backend_registered:
            raise ValueError("XNNPACK backend must be registered")

    def to_dict(self) -> dict[str, str | int | bool | None]:
        return asdict(self)


def _load_runtime_bindings() -> _ExecuTorchBindings:
    try:
        import torch
        from executorch.extension.pybindings.portable_lib import (
            _threadpool_get_thread_count,
            _unsafe_reset_threadpool,
        )
        from executorch.runtime import Runtime
    except (ImportError, ModuleNotFoundError, OSError) as exc:
        raise ExecuTorchUnavailableError(
            "ExecuTorch 1.3 with the Python runtime and XNNPACK backend is an optional "
            "dependency. Install a compatible `executorch` package explicitly; Guardian Angel "
            "will not fall back to PyTorch eager execution."
        ) from exc
    try:
        version = importlib.metadata.version("executorch")
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"
    return _ExecuTorchBindings(
        torch=torch,
        export=None,
        lower=None,
        partitioner_factory=None,
        compile_config_factory=None,
        runtime_get=Runtime.get,
        reset_threadpool=_unsafe_reset_threadpool,
        get_thread_count=_threadpool_get_thread_count,
        version=version,
    )


def _load_bindings() -> _ExecuTorchBindings:
    """Load export bindings only when a new PTE must be produced."""
    runtime = _load_runtime_bindings()
    try:
        from executorch.backends.xnnpack.partition.xnnpack_partitioner import (
            XnnpackPartitioner,
        )
        from executorch.backends.xnnpack.utils.configs import (
            get_xnnpack_edge_compile_config,
        )
        from executorch.exir import to_edge_transform_and_lower
    except (ImportError, ModuleNotFoundError, OSError) as exc:
        raise ExecuTorchUnavailableError(
            "ExecuTorch 1.3 export with the XNNPACK partitioner requires its optional export "
            "dependencies. Install a compatible `executorch` package explicitly; Guardian Angel "
            "will not fall back to PyTorch eager execution."
        ) from exc
    return replace(
        runtime,
        export=runtime.torch.export.export,
        lower=to_edge_transform_and_lower,
        partitioner_factory=XnnpackPartitioner,
        compile_config_factory=get_xnnpack_edge_compile_config,
    )


def _validate_input_shape(input_shape: tuple[int, int, int, int]) -> None:
    if len(input_shape) != 4 or any(
        isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in input_shape
    ):
        raise ValueError("ExecuTorch input shape must contain four positive integers")
    if input_shape[0] != 1 or input_shape[1] != 3:
        raise ValueError("ExecuTorch crossing runtime requires fixed input shape 1x3xHxW")


def _delegation_manifest_path(artifact_path: Path) -> Path:
    return Path(f"{artifact_path}.delegation.json")


def _delegate_call_count(edge_program: Any) -> int:
    """Count the actual call sites that replace XNNPACK-lowered graph partitions."""
    try:
        graph = edge_program.exported_program().graph_module.graph
    except AttributeError as exc:
        raise RuntimeError(
            "ExecuTorch lowering did not expose the expected 1.3 EdgeProgram graph"
        ) from exc
    return sum(
        node.op == "call_function" and "executorch_call_delegate" in str(node.target)
        for node in graph.nodes
    )


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        temporary.write_bytes(payload)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    _atomic_write_bytes(path, payload)


def _single_torch_logit(torch: Any, output: Any) -> float:
    if not isinstance(output, torch.Tensor):
        raise TypeError("ExecuTorch crossing model must return one Tensor raw logit")
    if output.numel() != 1:
        raise ValueError(
            f"ExecuTorch crossing model returned {output.numel()} values; expected one raw logit"
        )
    value = float(output.detach().cpu().reshape(-1)[0].item())
    if not np.isfinite(value):
        raise ValueError("ExecuTorch crossing model returned a non-finite logit")
    return value


def export_xnnpack_pte(
    *,
    model: Any,
    artifact_path: str | Path,
    input_shape: tuple[int, int, int, int],
    checkpoint_binding: CheckpointArtifactBinding,
    overwrite: bool = False,
    _bindings: _ExecuTorchBindings | None = None,
) -> ExecuTorchExportResult:
    """Export a fixed-shape FP32 model and refuse artifacts with zero XNNPACK calls."""
    _validate_input_shape(input_shape)
    destination = Path(artifact_path).expanduser().resolve()
    delegation_path = _delegation_manifest_path(destination)
    binding_path = artifact_binding_sidecar_path(destination)
    if not destination.name.endswith(".pte"):
        raise ValueError("ExecuTorch artifact path must end with .pte")
    if not isinstance(checkpoint_binding, CheckpointArtifactBinding):
        raise TypeError("checkpoint_binding must be an exact CheckpointArtifactBinding")
    if not overwrite and (
        destination.exists() or delegation_path.exists() or binding_path.exists()
    ):
        raise FileExistsError(
            "refusing to overwrite ExecuTorch artifact, delegation manifest, or checkpoint "
            f"binding: {destination}"
        )
    bindings = _bindings or _load_bindings()
    torch = bindings.torch
    conversion_start = time.perf_counter_ns()
    export_model = model.eval().to(torch.device("cpu"))
    checkpoint_binding.assert_model(export_model)
    example_input = torch.zeros(input_shape, dtype=torch.float32, device="cpu")
    with torch.inference_mode():
        _single_torch_logit(torch, export_model(example_input))
    exported = bindings.export(export_model, (example_input,), strict=True)
    edge_program = bindings.lower(
        exported,
        partitioner=[bindings.partitioner_factory()],
        compile_config=bindings.compile_config_factory(),
    )
    delegate_call_count = _delegate_call_count(edge_program)
    if delegate_call_count < 1:
        raise RuntimeError(
            "XNNPACK lowering produced zero executorch_call_delegate sites; refusing to save "
            "an undelegated portable/eager-equivalent artifact"
        )
    executorch_program = edge_program.to_executorch()
    payload = bytes(executorch_program.buffer)
    if not payload:
        raise RuntimeError("ExecuTorch conversion produced an empty .pte payload")
    checkpoint_binding.assert_model(export_model)
    _atomic_write_bytes(destination, payload)
    artifact_sha256, artifact_size_bytes = artifact_identity(path=destination)
    assert artifact_sha256 is not None and artifact_size_bytes is not None
    _atomic_write_json(
        delegation_path,
        {
            "schema_version": 1,
            "backend": "XnnpackBackend",
            "precision": "fp32",
            "input_shape": list(input_shape),
            "xnnpack_delegate_call_count": delegate_call_count,
            "artifact_sha256": artifact_sha256,
            "artifact_size_bytes": artifact_size_bytes,
            "executorch_version": bindings.version,
            "export_flow": (
                "torch.export.export -> to_edge_transform_and_lower(XnnpackPartitioner) "
                "-> to_executorch"
            ),
        },
    )
    write_artifact_binding_sidecar(destination, checkpoint_binding, overwrite=overwrite)
    return ExecuTorchExportResult(
        artifact_path=destination,
        delegation_manifest_path=delegation_path,
        artifact_sha256=artifact_sha256,
        artifact_size_bytes=artifact_size_bytes,
        xnnpack_delegate_call_count=delegate_call_count,
        conversion_ns=time.perf_counter_ns() - conversion_start,
        executorch_version=bindings.version,
    )


def _load_delegation_manifest(
    artifact_path: Path,
    input_shape: tuple[int, int, int, int],
) -> dict[str, Any]:
    path = _delegation_manifest_path(artifact_path)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"ExecuTorch artifact lacks its required XNNPACK delegation manifest: {path}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"invalid XNNPACK delegation manifest: {path}") from exc
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise RuntimeError("unsupported XNNPACK delegation manifest schema")
    if value.get("backend") != "XnnpackBackend" or value.get("precision") != "fp32":
        raise RuntimeError("delegation manifest does not identify FP32 XnnpackBackend")
    if value.get("input_shape") != list(input_shape):
        raise RuntimeError("delegation manifest input shape does not match configured shape")
    count = value.get("xnnpack_delegate_call_count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise RuntimeError("delegation manifest reports zero XNNPACK delegate calls")
    artifact_sha256, artifact_size = artifact_identity(path=artifact_path)
    if (
        value.get("artifact_sha256") != artifact_sha256
        or value.get("artifact_size_bytes") != artifact_size
    ):
        raise RuntimeError("delegation manifest does not match the .pte artifact bytes")
    return value


class ExecuTorchCrossingRuntime(CrossingRuntime):
    """Synchronous fixed-shape FP32 execution through registered XNNPACK delegation."""

    backend_name = "executorch-xnnpack-cpu"

    def __init__(
        self,
        *,
        artifact_path: str | Path,
        input_shape: tuple[int, int, int, int],
        preprocessor: PreprocessorCallable,
        checkpoint_binding: CheckpointArtifactBinding,
        cpu_threads: int,
        model: Any | None = None,
        model_name: str = "mobilenet_v3_small_crossing",
        overwrite_artifact: bool = False,
        _bindings: _ExecuTorchBindings | None = None,
    ) -> None:
        _validate_input_shape(input_shape)
        validate_executorch_cpu_threads(cpu_threads)
        if not callable(preprocessor):
            raise TypeError("preprocessor must be callable")
        if not isinstance(checkpoint_binding, CheckpointArtifactBinding):
            raise TypeError("checkpoint_binding must be an exact CheckpointArtifactBinding")
        self.artifact_path = Path(artifact_path).expanduser().resolve()
        self.input_shape = input_shape
        self._preprocessor = preprocessor
        self._closed = False
        self.checkpoint_binding = checkpoint_binding
        startup_start = time.perf_counter_ns()
        needs_export = overwrite_artifact or not self.artifact_path.is_file()
        bindings = _bindings or (_load_bindings() if needs_export else _load_runtime_bindings())
        conversion_ns = 0
        if needs_export:
            if model is None:
                raise FileNotFoundError(
                    "ExecuTorch artifact does not exist and no export model was provided: "
                    f"{self.artifact_path}"
                )
            exported = export_xnnpack_pte(
                model=model,
                artifact_path=self.artifact_path,
                input_shape=input_shape,
                checkpoint_binding=checkpoint_binding,
                overwrite=overwrite_artifact,
                _bindings=bindings,
            )
            conversion_ns = exported.conversion_ns
        else:
            load_and_verify_artifact_binding(self.artifact_path, checkpoint_binding)
        delegation = _load_delegation_manifest(self.artifact_path, input_shape)

        self._torch = bindings.torch
        effective_threads = configure_executorch_threadpool(
            cpu_threads=cpu_threads,
            reset_threadpool=bindings.reset_threadpool,
            get_thread_count=bindings.get_thread_count,
        )
        self._runtime = bindings.runtime_get()
        registry = self._runtime.backend_registry
        if not registry.is_available("XnnpackBackend"):
            raise RuntimeError(
                "ExecuTorch runtime does not have XnnpackBackend registered; refusing portable "
                "operator fallback"
            )
        self._program = self._runtime.load_program(self.artifact_path)
        if "forward" not in self._program.method_names:
            raise RuntimeError("ExecuTorch crossing artifact has no forward method")
        self._method = self._program.load_method("forward")
        artifact_sha256, artifact_size_bytes = artifact_identity(path=self.artifact_path)
        assert artifact_sha256 is not None and artifact_size_bytes is not None
        self._metadata = ExecuTorchRuntimeMetadata(
            backend=self.backend_name,
            execution_mode="executorch-xnnpack",
            model_name=model_name,
            device="cpu",
            precision="fp32",
            cpu_threads=effective_threads,
            interop_threads=1,
            startup_ns=time.perf_counter_ns() - startup_start,
            conversion_ns=conversion_ns,
            artifact_path=str(self.artifact_path),
            artifact_sha256=artifact_sha256,
            artifact_size_bytes=artifact_size_bytes,
            xnnpack_delegate_call_count=delegation["xnnpack_delegate_call_count"],
            xnnpack_backend_registered=True,
            delegation_manifest_path=str(_delegation_manifest_path(self.artifact_path)),
            executorch_version=str(delegation.get("executorch_version", bindings.version)),
        )

    @property
    def metadata(self) -> ExecuTorchRuntimeMetadata:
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
            tensor = processed.detach().cpu()
        else:
            raise TypeError("shared preprocessor must return a numpy array or torch Tensor")
        if tensor.ndim == 3:
            if tensor.shape[0] != 3:
                raise ValueError("shared preprocessor must return CHW or NCHW RGB data")
            tensor = tensor.unsqueeze(0)
        if tuple(tensor.shape) != self.input_shape:
            raise ValueError(
                f"preprocessed input shape {tuple(tensor.shape)} does not match fixed "
                f"{self.input_shape}"
            )
        return tensor.to(device="cpu", dtype=self._torch.float32).contiguous()

    def infer(self, model_input: Any) -> float:
        if self._closed:
            raise RuntimeError("ExecuTorch crossing runtime is closed")
        if not isinstance(model_input, self._torch.Tensor):
            raise TypeError("ExecuTorch model input must be a torch Tensor")
        if tuple(model_input.shape) != self.input_shape:
            raise ValueError(f"ExecuTorch model input must have shape {self.input_shape}")
        if model_input.dtype != self._torch.float32 or model_input.device.type != "cpu":
            raise ValueError("ExecuTorch model input must be an FP32 CPU Tensor")
        outputs = self._method.execute([model_input])
        if not isinstance(outputs, list | tuple) or len(outputs) != 1:
            raise RuntimeError("ExecuTorch forward must return exactly one output")
        return _single_torch_logit(self._torch, outputs[0])

    def close(self) -> None:
        self._closed = True
        self._method = None
        self._program = None
        self._runtime = None
