"""Verified static INT8 PT2E export for the ExecuTorch 1.3 XNNPACK backend."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import re
import shutil
import tempfile
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from deadlineai.crossing.data import CrossingDataError, CrossingFrameRecord, SplitName
from deadlineai.crossing.preprocess import PreprocessConfig, preprocess_rgb_tensor
from deadlineai.crossing.quantization import (
    select_training_calibration_records,
    select_training_calibration_sample,
)
from deadlineai.crossing.runtime.base import CrossingRuntime, RuntimeMetadata, artifact_identity
from deadlineai.crossing.runtime.binding import (
    CheckpointArtifactBinding,
    make_artifact_envelope,
    model_state_sha256,
    verify_artifact_envelope,
)
from deadlineai.crossing.runtime.executorch_threading import (
    EXECUTORCH_THREAD_COUNT_API,
    EXECUTORCH_THREAD_COUNT_API_STATUS,
    EXECUTORCH_THREAD_COUNT_SOURCE,
    configure_executorch_threadpool,
    validate_executorch_cpu_threads,
)

MAX_CALIBRATION_SAMPLES = 4096
MAX_CALIBRATION_STRIDE = 4096
_TECHNIQUE = "executorch_xnnpack_pt2e_static_int8"
_CALIBRATION_ORDER = "train_hierarchical_stratified_temporal_spread_v1"
_SIDECAR_SUFFIX = ".int8.json"
_VERSION_PREFIX = re.compile(r"^(\d+)\.(\d+)")
_OFFICIAL_API_REFERENCE = (
    "https://docs.pytorch.org/executorch/stable/backends/xnnpack/xnnpack-quantization.html"
)


class ExecuTorchINT8UnavailableError(RuntimeError):
    """Raised when the real ExecuTorch 1.3 + torchao PT2E path is unavailable."""


@dataclass(frozen=True, slots=True)
class _ExecuTorchINT8Bindings:
    torch: Any
    export: Any
    quantizer_factory: Any
    quantization_config_factory: Any
    prepare_pt2e: Any
    convert_pt2e: Any
    partitioner_factory: Any
    compile_config_factory: Any
    lower: Any
    runtime_get: Any
    reset_threadpool: Any
    get_thread_count: Any
    executorch_version: str
    torchao_version: str


@dataclass(frozen=True, slots=True)
class ExecuTorchINT8Config:
    """Frozen controls for one static PT2E INT8 XNNPACK artifact."""

    artifact_path: Path
    preprocessing: PreprocessConfig
    checkpoint_binding: CheckpointArtifactBinding
    model_name: str = "mobilenet_v3_small_crossing"
    max_calibration_samples: int = 128
    calibration_stride: int = 1
    per_channel: bool = True
    overwrite: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.artifact_path, Path):
            object.__setattr__(self, "artifact_path", Path(self.artifact_path))
        if not self.artifact_path.name.endswith(".pte"):
            raise ValueError("ExecuTorch INT8 artifact path must end with .pte")
        if not isinstance(self.preprocessing, PreprocessConfig):
            raise TypeError("preprocessing must be the shared frozen PreprocessConfig")
        if not isinstance(self.checkpoint_binding, CheckpointArtifactBinding):
            raise TypeError("checkpoint_binding must be an exact CheckpointArtifactBinding")
        if (
            _canonical_sha256(asdict(self.preprocessing))
            != self.checkpoint_binding.preprocessing_config_sha256
        ):
            raise ValueError("quantization preprocessing does not match the checkpoint binding")
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name must be a nonempty string")
        _bounded_integer(
            self.max_calibration_samples,
            "max_calibration_samples",
            MAX_CALIBRATION_SAMPLES,
        )
        _bounded_integer(
            self.calibration_stride,
            "calibration_stride",
            MAX_CALIBRATION_STRIDE,
        )
        if not isinstance(self.per_channel, bool):
            raise TypeError("per_channel must be a boolean")
        if not isinstance(self.overwrite, bool):
            raise TypeError("overwrite must be a boolean")

    @property
    def input_shape(self) -> tuple[int, int, int, int]:
        return (1, 3, self.preprocessing.height, self.preprocessing.width)


@dataclass(frozen=True, slots=True)
class PT2EINT8GraphEvidence:
    quantize_per_tensor_nodes: int
    quantize_per_channel_nodes: int
    dequantize_per_tensor_nodes: int
    dequantize_per_channel_nodes: int
    observer_nodes: int
    int8_state_tensors: int
    int8_dtype_references: int
    operator_histogram: dict[str, int]

    @property
    def quantize_nodes(self) -> int:
        return self.quantize_per_tensor_nodes + self.quantize_per_channel_nodes

    @property
    def dequantize_nodes(self) -> int:
        return self.dequantize_per_tensor_nodes + self.dequantize_per_channel_nodes

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "quantize_nodes": self.quantize_nodes,
            "dequantize_nodes": self.dequantize_nodes,
        }


@dataclass(frozen=True, slots=True)
class ExecuTorchINT8Artifact:
    artifact_path: Path
    sidecar_path: Path
    artifact_sha256: str
    artifact_size_bytes: int
    sidecar_sha256: str
    calibration_source_sha256: str
    calibration_tensor_sha256: str
    quantization_config_sha256: str
    xnnpack_delegate_call_count: int
    graph_evidence: PT2EINT8GraphEvidence
    conversion_ns: int
    executorch_version: str
    torchao_version: str


@dataclass(frozen=True, slots=True)
class ExecuTorchINT8RuntimeMetadata(RuntimeMetadata):
    xnnpack_delegate_call_count: int
    xnnpack_backend_registered: bool
    sidecar_path: str
    sidecar_sha256: str
    quantization_config_sha256: str
    calibration_source_sha256: str
    calibration_tensor_sha256: str
    executorch_version: str
    artifact_conversion_ns: int
    runtime_thread_count_source: str = EXECUTORCH_THREAD_COUNT_SOURCE
    runtime_thread_count_api: str = EXECUTORCH_THREAD_COUNT_API
    runtime_thread_count_api_status: str = EXECUTORCH_THREAD_COUNT_API_STATUS

    def __post_init__(self) -> None:
        RuntimeMetadata.__post_init__(self)
        if self.precision != "int8":
            raise ValueError("ExecuTorch INT8 runtime metadata precision must be int8")
        if self.xnnpack_delegate_call_count < 1:
            raise ValueError("XNNPACK delegate call count must be positive")
        if not self.xnnpack_backend_registered:
            raise ValueError("XNNPACK backend must be registered")


def _bounded_integer(value: Any, name: str, maximum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
        raise ValueError(f"{name} must be an integer between 1 and {maximum}")


def _path_exists(path: Path) -> bool:
    return os.path.lexists(path)


def _canonical_sha256(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _hash_field(digest: Any, value: str | bytes | int) -> None:
    encoded = value if isinstance(value, bytes) else str(value).encode("utf-8")
    digest.update(len(encoded).to_bytes(8, "big"))
    digest.update(encoded)


def _sha256_file_bytes(path: Path) -> tuple[bytes, int]:
    digest = hashlib.sha256()
    size = 0
    try:
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
                size += len(chunk)
    except FileNotFoundError as exc:
        raise CrossingDataError(f"calibration frame does not exist: {path}") from exc
    return digest.digest(), size


def _installed_version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _load_bindings() -> _ExecuTorchINT8Bindings:
    try:
        import torch
        from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
    except (ImportError, ModuleNotFoundError, OSError) as exc:
        raise ExecuTorchINT8UnavailableError(
            "ExecuTorch XNNPACK static INT8 requires a compatible optional `torchao` PT2E "
            "package. No eager or FP32 fallback is permitted."
        ) from exc
    try:
        from executorch.backends.xnnpack.partition.xnnpack_partitioner import (
            XnnpackPartitioner,
        )
        from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
            XNNPACKQuantizer,
            get_symmetric_quantization_config,
        )
        from executorch.backends.xnnpack.utils.configs import (
            get_xnnpack_edge_compile_config,
        )
        from executorch.exir import to_edge_transform_and_lower
        from executorch.extension.pybindings.portable_lib import (
            _threadpool_get_thread_count,
            _unsafe_reset_threadpool,
        )
        from executorch.runtime import Runtime
    except (ImportError, ModuleNotFoundError, OSError) as exc:
        raise ExecuTorchINT8UnavailableError(
            "ExecuTorch XNNPACK static INT8 requires optional `executorch==1.3.*` with the "
            "XNNPACK export/backend and Python runtime. No eager or FP32 fallback is permitted."
        ) from exc

    executorch_version = _installed_version("executorch")
    match = _VERSION_PREFIX.match(executorch_version)
    if match is not None and (int(match.group(1)), int(match.group(2))) != (1, 3):
        raise ExecuTorchINT8UnavailableError(
            f"verified PT2E bindings target ExecuTorch 1.3, but found {executorch_version}; "
            "refusing an unverified compatibility guess"
        )
    return _ExecuTorchINT8Bindings(
        torch=torch,
        export=torch.export.export,
        quantizer_factory=XNNPACKQuantizer,
        quantization_config_factory=get_symmetric_quantization_config,
        prepare_pt2e=prepare_pt2e,
        convert_pt2e=convert_pt2e,
        partitioner_factory=XnnpackPartitioner,
        compile_config_factory=get_xnnpack_edge_compile_config,
        lower=to_edge_transform_and_lower,
        runtime_get=Runtime.get,
        reset_threadpool=_unsafe_reset_threadpool,
        get_thread_count=_threadpool_get_thread_count,
        executorch_version=executorch_version,
        torchao_version=_installed_version("torchao"),
    )


def select_executorch_calibration_records(
    records: Sequence[CrossingFrameRecord],
    *,
    max_samples: int,
    stride: int,
) -> tuple[CrossingFrameRecord, ...]:
    """Select deterministic current-frame calibration inputs from TRAIN only."""
    return select_training_calibration_records(
        records,
        max_samples=max_samples,
        stride=stride,
    )


def _calibration_source_evidence(
    records: Sequence[CrossingFrameRecord],
) -> tuple[str, list[dict[str, Any]]]:
    digest = hashlib.sha256()
    _hash_field(digest, "deadlineai-executorch-int8-calibration-sources-v1")
    evidence: list[dict[str, Any]] = []
    for record in records:
        file_digest, size = _sha256_file_bytes(record.path)
        for value in (
            record.sequence_id,
            record.frame_index,
            record.label,
            record.source_category.value,
            record.split.value,
            record.path.name,
            size,
            file_digest,
        ):
            _hash_field(digest, value)
        evidence.append(
            {
                "sequence_id": record.sequence_id,
                "frame_index": record.frame_index,
                "source_frame": record.path.name,
                "source_category": record.source_category.value,
                "source_sha256": file_digest.hex(),
                "source_size_bytes": size,
            }
        )
    return digest.hexdigest(), evidence


def _decode_calibration_tensor(
    record: CrossingFrameRecord,
    preprocessing: PreprocessConfig,
) -> Any:
    if record.split is not SplitName.TRAIN:
        raise ValueError("ExecuTorch calibration accepts TRAIN records only")
    bgr = cv2.imread(str(record.path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise CrossingDataError(f"JPEG calibration frame cannot be decoded: {record.path}")
    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return preprocess_rgb_tensor(rgb, preprocessing).unsqueeze(0).contiguous()


def _single_logit(torch: Any, output: Any, *, context: str) -> float:
    if not isinstance(output, torch.Tensor) or output.numel() != 1:
        raise ValueError(f"{context} must return exactly one Tensor raw logit")
    value = float(output.detach().cpu().reshape(-1)[0].item())
    if not math.isfinite(value):
        raise ValueError(f"{context} returned a non-finite raw logit")
    return value


def inspect_pt2e_int8_graph(
    model: Any, *, torch_module: Any | None = None
) -> PT2EINT8GraphEvidence:
    """Require converted Q/DQ nodes and reject observer-only or FP32 graphs."""
    torch = torch_module
    try:
        nodes = tuple(model.graph.nodes)
    except AttributeError as exc:
        raise ValueError("converted PT2E model does not expose an FX graph") from exc
    targets = [str(node.target) for node in nodes]
    histogram = dict(sorted(Counter(targets).items()))

    def count(fragment: str) -> int:
        return sum(fragment in target for target in targets)

    int8_state_tensors = 0
    if torch is not None:
        int8_state_tensors = sum(
            isinstance(value, torch.Tensor) and value.dtype == torch.int8
            for value in model.state_dict().values()
        )
    evidence = PT2EINT8GraphEvidence(
        quantize_per_tensor_nodes=count("quantized_decomposed.quantize_per_tensor"),
        quantize_per_channel_nodes=count("quantized_decomposed.quantize_per_channel"),
        dequantize_per_tensor_nodes=count("quantized_decomposed.dequantize_per_tensor"),
        dequantize_per_channel_nodes=count("quantized_decomposed.dequantize_per_channel"),
        observer_nodes=sum(
            "activation_post_process" in target or "observer" in target.lower()
            for target in targets
        ),
        int8_state_tensors=int8_state_tensors,
        int8_dtype_references=sum("int8" in repr(node.args) for node in nodes),
        operator_histogram=histogram,
    )
    if evidence.quantize_nodes < 1 or evidence.dequantize_nodes < 1:
        raise ValueError(
            "converted PT2E graph has no verified quantize/dequantize pair; refusing an "
            "FP32 artifact labeled INT8"
        )
    if evidence.observer_nodes:
        raise ValueError("converted PT2E graph still contains calibration observers")
    return evidence


def _delegate_call_count(edge_program: Any) -> int:
    try:
        graph = edge_program.exported_program().graph_module.graph
    except AttributeError as exc:
        raise RuntimeError("ExecuTorch 1.3 lowering did not expose its EdgeProgram graph") from exc
    return sum(
        node.op == "call_function" and "executorch_call_delegate" in str(node.target)
        for node in graph.nodes
    )


def _sidecar_path(artifact_path: Path) -> Path:
    return Path(f"{artifact_path}{_SIDECAR_SUFFIX}")


def _publish_artifact_bundle(
    destination: Path,
    sidecar: Path,
    artifact_payload: bytes,
    sidecar_payload: bytes,
    *,
    overwrite: bool,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and (_path_exists(destination) or _path_exists(sidecar)):
        raise FileExistsError(
            f"refusing to overwrite ExecuTorch INT8 artifact or sidecar: {destination}"
        )
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.staging-", dir=destination.parent))
    staged_artifact = staging / destination.name
    staged_sidecar = staging / sidecar.name
    published_artifact = False
    try:
        staged_artifact.write_bytes(artifact_payload)
        staged_sidecar.write_bytes(sidecar_payload)
        if not overwrite and (_path_exists(destination) or _path_exists(sidecar)):
            raise FileExistsError(
                f"refusing to overwrite ExecuTorch INT8 artifact or sidecar: {destination}"
            )
        os.replace(staged_artifact, destination)
        published_artifact = True
        os.replace(staged_sidecar, sidecar)
    except BaseException:
        if published_artifact and not overwrite:
            destination.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def export_xnnpack_int8_pte(
    *,
    model: Any,
    calibration_records: Sequence[CrossingFrameRecord],
    config: ExecuTorchINT8Config,
    _bindings: _ExecuTorchINT8Bindings | None = None,
) -> ExecuTorchINT8Artifact:
    """Calibrate, convert, lower, and persist only verified XNNPACK-delegated INT8."""
    destination = config.artifact_path.expanduser().resolve()
    sidecar_path = _sidecar_path(destination)
    if not config.overwrite and (_path_exists(destination) or _path_exists(sidecar_path)):
        raise FileExistsError(
            f"refusing to overwrite ExecuTorch INT8 artifact or sidecar: {destination}"
        )
    selection = select_training_calibration_sample(
        calibration_records,
        max_samples=config.max_calibration_samples,
        stride=config.calibration_stride,
    )
    selected = selection.records
    calibration_source_sha256, source_evidence = _calibration_source_evidence(selected)
    bindings = _bindings or _load_bindings()
    torch = bindings.torch
    conversion_start = time.perf_counter_ns()

    source_model = model.eval().to(torch.device("cpu"))
    config.checkpoint_binding.assert_model(source_model)
    source_model_state_sha256 = model_state_sha256(source_model)
    example_input = torch.zeros(config.input_shape, dtype=torch.float32, device="cpu")
    with torch.inference_mode():
        _single_logit(torch, source_model(example_input), context="source crossing model")

    training_export = bindings.export(source_model, (example_input,), strict=True)
    quantization_model = training_export.module()
    quantizer = bindings.quantizer_factory()
    symmetric_config = bindings.quantization_config_factory(
        is_per_channel=config.per_channel,
        is_dynamic=False,
    )
    configured_quantizer = quantizer.set_global(symmetric_config)
    if configured_quantizer is not None:
        quantizer = configured_quantizer
    prepared_model = bindings.prepare_pt2e(quantization_model, quantizer)

    tensor_digest = hashlib.sha256()
    _hash_field(tensor_digest, "deadlineai-executorch-int8-calibration-tensors-v1")
    with torch.inference_mode():
        for record in selected:
            tensor = _decode_calibration_tensor(record, config.preprocessing).to(
                device="cpu", dtype=torch.float32
            )
            if tuple(tensor.shape) != config.input_shape:
                raise RuntimeError(
                    f"shared preprocessing returned {tuple(tensor.shape)}, expected "
                    f"{config.input_shape}"
                )
            prepared_model(tensor)
            _hash_field(tensor_digest, record.sequence_id)
            _hash_field(tensor_digest, record.frame_index)
            _hash_field(
                tensor_digest,
                tensor.detach().cpu().contiguous().numpy().tobytes(),
            )
    calibration_tensor_sha256 = tensor_digest.hexdigest()
    quantized_model = bindings.convert_pt2e(prepared_model)
    graph_evidence = inspect_pt2e_int8_graph(quantized_model, torch_module=torch)
    with torch.inference_mode():
        _single_logit(torch, quantized_model(example_input), context="converted INT8 model")

    final_export = bindings.export(quantized_model, (example_input,), strict=True)
    edge_program = bindings.lower(
        final_export,
        partitioner=[bindings.partitioner_factory()],
        compile_config=bindings.compile_config_factory(),
    )
    delegate_call_count = _delegate_call_count(edge_program)
    if delegate_call_count < 1:
        raise RuntimeError(
            "XNNPACK lowering produced zero executorch_call_delegate sites; refusing portable "
            "operators or FP32/eager fallback"
        )
    executorch_program = edge_program.to_executorch()
    artifact_payload = bytes(executorch_program.buffer)
    if not artifact_payload:
        raise RuntimeError("ExecuTorch INT8 conversion produced an empty .pte artifact")

    source_sha256_after, _ = _calibration_source_evidence(selected)
    if source_sha256_after != calibration_source_sha256:
        raise CrossingDataError("TRAIN calibration sources changed during PT2E conversion")
    if model_state_sha256(source_model) != source_model_state_sha256:
        raise RuntimeError("source crossing model state changed during PT2E conversion")
    config.checkpoint_binding.assert_model(source_model)

    artifact_sha256 = hashlib.sha256(artifact_payload).hexdigest()
    quantization_controls = {
        "technique": _TECHNIQUE,
        "quantizer": "XNNPACKQuantizer",
        "quantization_config_factory": "get_symmetric_quantization_config",
        "static_activations": True,
        "per_channel_weights": config.per_channel,
        "input_shape": list(config.input_shape),
        "preprocessing": asdict(config.preprocessing),
        "source_model_state_sha256": source_model_state_sha256,
        "calibration_order": _CALIBRATION_ORDER,
        "max_calibration_samples": config.max_calibration_samples,
        "calibration_stride": config.calibration_stride,
        "calibration_source_sha256": calibration_source_sha256,
        "calibration_tensor_sha256": calibration_tensor_sha256,
    }
    quantization_config_sha256 = _canonical_sha256(quantization_controls)
    conversion_ns = time.perf_counter_ns() - conversion_start
    metadata = {
        "schema_version": 1,
        "technique": _TECHNIQUE,
        "claim_scope": (
            "verified PT2E Q/DQ graph and nonzero XNNPACK delegation; no speedup, quality, "
            "or Arm-kernel claim is made until measured"
        ),
        "official_api_reference": _OFFICIAL_API_REFERENCE,
        "model_name": config.model_name,
        "source_model_state_sha256": source_model_state_sha256,
        "checkpoint_artifact_binding": make_artifact_envelope(
            artifact_sha256=artifact_sha256,
            artifact_size_bytes=len(artifact_payload),
            binding=config.checkpoint_binding,
        ),
        "artifact": {
            "filename": destination.name,
            "sha256": artifact_sha256,
            "size_bytes": len(artifact_payload),
            "precision": "int8",
        },
        "input": {
            "shape": list(config.input_shape),
            "dtype": "float32",
            "preprocessing": asdict(config.preprocessing),
        },
        "quantization": {
            **quantization_controls,
            "config_sha256": quantization_config_sha256,
            "weight_scheme": (
                "symmetric_int8_per_channel" if config.per_channel else "symmetric_int8_per_tensor"
            ),
            "activation_scheme": "static_int8_backend_configured",
            "graph_evidence": graph_evidence.to_dict(),
        },
        "calibration": {
            "required_split": SplitName.TRAIN.value,
            "selection_order": _CALIBRATION_ORDER,
            "selected_sample_count": len(selected),
            "source_sha256": calibration_source_sha256,
            "tensor_sha256": calibration_tensor_sha256,
            "selection": selection.evidence,
            "records": source_evidence,
        },
        "delegation": {
            "backend": "XnnpackBackend",
            "executorch_call_delegate_count": delegate_call_count,
            "portable_or_eager_fallback_allowed": False,
        },
        "versions": {
            "torch": str(torch.__version__),
            "executorch": bindings.executorch_version,
            "torchao": bindings.torchao_version,
        },
        "conversion_ns": conversion_ns,
        "export_flow": (
            "torch.export.export.module -> XNNPACKQuantizer symmetric config -> prepare_pt2e "
            "-> TRAIN calibration -> convert_pt2e -> torch.export.export -> "
            "to_edge_transform_and_lower(XnnpackPartitioner) -> to_executorch"
        ),
    }
    sidecar_payload = (
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    _publish_artifact_bundle(
        destination,
        sidecar_path,
        artifact_payload,
        sidecar_payload,
        overwrite=config.overwrite,
    )
    return ExecuTorchINT8Artifact(
        artifact_path=destination,
        sidecar_path=sidecar_path,
        artifact_sha256=artifact_sha256,
        artifact_size_bytes=len(artifact_payload),
        sidecar_sha256=hashlib.sha256(sidecar_payload).hexdigest(),
        calibration_source_sha256=calibration_source_sha256,
        calibration_tensor_sha256=calibration_tensor_sha256,
        quantization_config_sha256=quantization_config_sha256,
        xnnpack_delegate_call_count=delegate_call_count,
        graph_evidence=graph_evidence,
        conversion_ns=conversion_ns,
        executorch_version=bindings.executorch_version,
        torchao_version=bindings.torchao_version,
    )


def _load_verified_sidecar(artifact_path: Path) -> tuple[dict[str, Any], str]:
    sidecar = _sidecar_path(artifact_path)
    try:
        payload = sidecar.read_bytes()
        value = json.loads(payload)
    except FileNotFoundError as exc:
        raise RuntimeError(f"ExecuTorch INT8 artifact lacks its sidecar: {sidecar}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"invalid ExecuTorch INT8 sidecar: {sidecar}") from exc
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise RuntimeError("unsupported ExecuTorch INT8 sidecar schema")
    if value.get("technique") != _TECHNIQUE:
        raise RuntimeError("sidecar does not identify ExecuTorch XNNPACK PT2E static INT8")
    artifact = value.get("artifact")
    delegation = value.get("delegation")
    quantization = value.get("quantization")
    calibration = value.get("calibration")
    if not all(
        isinstance(item, dict) for item in (artifact, delegation, quantization, calibration)
    ):
        raise RuntimeError("ExecuTorch INT8 sidecar is missing verification sections")
    digest, size = artifact_identity(path=artifact_path)
    if artifact.get("sha256") != digest or artifact.get("size_bytes") != size:
        raise RuntimeError("ExecuTorch INT8 sidecar does not match artifact bytes")
    if artifact.get("precision") != "int8":
        raise RuntimeError("ExecuTorch artifact sidecar does not verify INT8 precision")
    delegate_count = delegation.get("executorch_call_delegate_count")
    if (
        isinstance(delegate_count, bool)
        or not isinstance(delegate_count, int)
        or delegate_count < 1
    ):
        raise RuntimeError("ExecuTorch INT8 sidecar reports zero XNNPACK delegate calls")
    if (
        delegation.get("backend") != "XnnpackBackend"
        or delegation.get("portable_or_eager_fallback_allowed") is not False
    ):
        raise RuntimeError("ExecuTorch INT8 sidecar does not enforce XNNPACK-only execution")
    graph = quantization.get("graph_evidence")
    if (
        not isinstance(graph, dict)
        or graph.get("quantize_nodes", 0) < 1
        or graph.get("dequantize_nodes", 0) < 1
    ):
        raise RuntimeError("ExecuTorch INT8 sidecar lacks quantized graph evidence")
    return value, hashlib.sha256(payload).hexdigest()


class ExecuTorchINT8CrossingRuntime(CrossingRuntime):
    """Synchronous XNNPACK runtime that accepts only a verified static INT8 bundle."""

    backend_name = "executorch-xnnpack-int8-cpu"

    def __init__(
        self,
        *,
        artifact_path: str | Path,
        preprocessing: PreprocessConfig,
        checkpoint_binding: CheckpointArtifactBinding,
        cpu_threads: int,
        _bindings: _ExecuTorchINT8Bindings | None = None,
    ) -> None:
        validate_executorch_cpu_threads(cpu_threads)
        if not isinstance(preprocessing, PreprocessConfig):
            raise TypeError("preprocessing must be the shared frozen PreprocessConfig")
        if not isinstance(checkpoint_binding, CheckpointArtifactBinding):
            raise TypeError("checkpoint_binding must be an exact CheckpointArtifactBinding")
        startup_start = time.perf_counter_ns()
        self.artifact_path = Path(artifact_path).expanduser().resolve()
        self.preprocessing = preprocessing
        self.input_shape = (1, 3, preprocessing.height, preprocessing.width)
        sidecar, sidecar_sha256 = _load_verified_sidecar(self.artifact_path)
        if sidecar.get("input", {}).get("shape") != list(self.input_shape):
            raise RuntimeError("ExecuTorch INT8 artifact input shape differs from preprocessing")
        if _canonical_sha256(sidecar.get("input", {}).get("preprocessing", {})) != (
            _canonical_sha256(asdict(preprocessing))
        ):
            raise RuntimeError("ExecuTorch INT8 artifact preprocessing identity differs")
        binding_envelope = sidecar.get("checkpoint_artifact_binding")
        if not isinstance(binding_envelope, Mapping):
            raise RuntimeError("ExecuTorch INT8 sidecar lacks its checkpoint artifact binding")
        verify_artifact_envelope(
            binding_envelope,
            artifact_path=self.artifact_path,
            expected_binding=checkpoint_binding,
        )
        self.checkpoint_binding = checkpoint_binding
        bindings = _bindings or _load_bindings()
        self._torch = bindings.torch
        effective_threads = configure_executorch_threadpool(
            cpu_threads=cpu_threads,
            reset_threadpool=bindings.reset_threadpool,
            get_thread_count=bindings.get_thread_count,
        )
        self._runtime = bindings.runtime_get()
        if not self._runtime.backend_registry.is_available("XnnpackBackend"):
            raise RuntimeError(
                "ExecuTorch runtime lacks XnnpackBackend; portable/eager fallback is forbidden"
            )
        self._program = self._runtime.load_program(self.artifact_path)
        if "forward" not in self._program.method_names:
            raise RuntimeError("ExecuTorch INT8 artifact has no forward method")
        self._method = self._program.load_method("forward")
        self._closed = False
        artifact_sha256, artifact_size = artifact_identity(path=self.artifact_path)
        delegation = sidecar["delegation"]
        calibration = sidecar["calibration"]
        quantization = sidecar["quantization"]
        self._metadata = ExecuTorchINT8RuntimeMetadata(
            backend=self.backend_name,
            execution_mode="executorch-xnnpack-static-int8",
            model_name=sidecar["model_name"],
            device="cpu",
            precision="int8",
            cpu_threads=effective_threads,
            interop_threads=1,
            startup_ns=time.perf_counter_ns() - startup_start,
            conversion_ns=0,
            artifact_path=str(self.artifact_path),
            artifact_sha256=artifact_sha256,
            artifact_size_bytes=artifact_size,
            xnnpack_delegate_call_count=delegation["executorch_call_delegate_count"],
            xnnpack_backend_registered=True,
            sidecar_path=str(_sidecar_path(self.artifact_path)),
            sidecar_sha256=sidecar_sha256,
            quantization_config_sha256=quantization["config_sha256"],
            calibration_source_sha256=calibration["source_sha256"],
            calibration_tensor_sha256=calibration["tensor_sha256"],
            executorch_version=sidecar["versions"]["executorch"],
            artifact_conversion_ns=sidecar["conversion_ns"],
        )

    @property
    def metadata(self) -> ExecuTorchINT8RuntimeMetadata:
        return self._metadata

    def preprocess(self, frame: np.ndarray) -> Any:
        tensor = preprocess_rgb_tensor(frame, self.preprocessing).unsqueeze(0).contiguous()
        if tuple(tensor.shape) != self.input_shape:
            raise RuntimeError("shared preprocessing returned an unexpected fixed input shape")
        return tensor.to(device="cpu", dtype=self._torch.float32)

    def infer(self, model_input: Any) -> float:
        if self._closed:
            raise RuntimeError("ExecuTorch INT8 runtime is closed")
        if not isinstance(model_input, self._torch.Tensor):
            raise TypeError("ExecuTorch INT8 input must be a torch Tensor")
        if tuple(model_input.shape) != self.input_shape:
            raise ValueError(f"ExecuTorch INT8 input must have shape {self.input_shape}")
        if model_input.dtype != self._torch.float32 or model_input.device.type != "cpu":
            raise ValueError("ExecuTorch PT2E INT8 graph requires an FP32 CPU boundary tensor")
        outputs = self._method.execute([model_input])
        if not isinstance(outputs, list | tuple) or len(outputs) != 1:
            raise RuntimeError("ExecuTorch INT8 forward must return exactly one output")
        return _single_logit(self._torch, outputs[0], context="ExecuTorch INT8 runtime")

    def close(self) -> None:
        self._closed = True
        self._method = None
        self._program = None
        self._runtime = None
