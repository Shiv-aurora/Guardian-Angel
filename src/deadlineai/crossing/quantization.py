"""Auditable ONNX Runtime static INT8 QDQ quantization for crossing classification."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from deadlineai.crossing.data import CrossingDataError, CrossingFrameRecord, SplitName
from deadlineai.crossing.metrics import ScoredFrame, quality_summary
from deadlineai.crossing.model import CrossingCheckpointMetadata
from deadlineai.crossing.preprocess import PreprocessConfig, preprocess_rgb
from deadlineai.crossing.runtime.base import CrossingRuntime, RuntimeMetadata, artifact_identity
from deadlineai.crossing.runtime.binding import (
    CheckpointArtifactBinding,
    load_and_verify_artifact_binding,
    make_artifact_envelope,
    verify_artifact_envelope,
    write_artifact_binding_sidecar,
)
from deadlineai.crossing.runtime.onnx_runtime import ONNXCrossingRuntime
from deadlineai.evidence import write_json
from deadlineai.metrics import percentile

MAX_CALIBRATION_SAMPLES = 4096
MAX_CALIBRATION_STRIDE = 4096
QUANTIZED_MODEL_FILENAME = "model.int8.qdq.onnx"
QUANTIZATION_METADATA_FILENAME = "quantization.json"
_CALIBRATION_ORDER = "train_hierarchical_stratified_temporal_spread_v1"
_TECHNIQUE = "onnxruntime_static_int8_qdq_s8s8"
_CLAIM_SCOPE = (
    "generic ONNX Runtime static QDQ quantization; Arm kernel use is not claimed until measured "
    "and independently verified"
)


@dataclass(frozen=True, slots=True)
class StaticINT8QuantizationConfig:
    """Frozen controls for one static S8S8 QDQ artifact build."""

    source_model: Path
    output_directory: Path
    preprocessing: PreprocessConfig
    checkpoint_binding: CheckpointArtifactBinding
    input_name: str = "image"
    model_name: str = "mobilenet_v3_small_crossing"
    max_calibration_samples: int = 128
    calibration_stride: int = 1
    per_channel: bool = True
    op_types_to_quantize: tuple[str, ...] = ("Conv", "Gemm", "MatMul")

    def __post_init__(self) -> None:
        for name in ("source_model", "output_directory"):
            value = getattr(self, name)
            if not isinstance(value, Path):
                object.__setattr__(self, name, Path(value))
        if not isinstance(self.preprocessing, PreprocessConfig):
            raise TypeError("preprocessing must be the frozen shared PreprocessConfig")
        if not isinstance(self.checkpoint_binding, CheckpointArtifactBinding):
            raise TypeError("checkpoint_binding must be an exact CheckpointArtifactBinding")
        if (
            _canonical_sha256(asdict(self.preprocessing))
            != self.checkpoint_binding.preprocessing_config_sha256
        ):
            raise ValueError("quantization preprocessing does not match the checkpoint binding")
        if not isinstance(self.input_name, str) or not self.input_name.strip():
            raise ValueError("input_name must be a nonempty string")
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name must be a nonempty string")
        _bounded_integer(
            self.max_calibration_samples,
            "max_calibration_samples",
            maximum=MAX_CALIBRATION_SAMPLES,
        )
        _bounded_integer(
            self.calibration_stride,
            "calibration_stride",
            maximum=MAX_CALIBRATION_STRIDE,
        )
        if not isinstance(self.per_channel, bool):
            raise TypeError("per_channel must be a boolean")
        if not self.op_types_to_quantize or any(
            not isinstance(value, str) or not value.strip() for value in self.op_types_to_quantize
        ):
            raise ValueError("op_types_to_quantize must contain nonempty operator names")
        if len(set(self.op_types_to_quantize)) != len(self.op_types_to_quantize):
            raise ValueError("op_types_to_quantize must not contain duplicates")

    @property
    def input_shape(self) -> tuple[int, int, int, int]:
        return (1, 3, self.preprocessing.height, self.preprocessing.width)


@dataclass(frozen=True, slots=True)
class StaticQDQGraphEvidence:
    quantize_linear_nodes: int
    dequantize_linear_nodes: int
    signed_activation_quantizers: int
    signed_weight_dequantizers: int
    int8_initializers: int
    quantized_operator_nodes: int
    operator_histogram: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class StaticINT8Artifact:
    output_directory: Path
    model_path: Path
    metadata_path: Path
    artifact_sha256: str
    artifact_size_bytes: int
    metadata_sha256: str
    calibration_source_sha256: str
    calibration_tensor_sha256: str
    quantization_config_sha256: str
    graph_evidence: StaticQDQGraphEvidence


@dataclass(frozen=True, slots=True)
class QuantizedRuntimeMetadata(RuntimeMetadata):
    """Runtime identity extended with the evidence that justified the INT8 label."""

    quantization_config_sha256: str
    calibration_source_sha256: str
    calibration_tensor_sha256: str
    quantization_metadata_sha256: str


@dataclass(frozen=True, slots=True)
class CalibrationSelection:
    """Selected TRAIN records and auditable coverage evidence for static calibration."""

    records: tuple[CrossingFrameRecord, ...]
    evidence: dict[str, Any]


def _bounded_integer(value: Any, name: str, *, maximum: int) -> None:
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


def _temporal_spread_order(
    records: Sequence[CrossingFrameRecord],
    *,
    stride: int,
) -> tuple[CrossingFrameRecord, ...]:
    ordered = tuple(sorted(records, key=lambda item: (item.frame_index, item.path.as_posix())))
    candidates = list(ordered[::stride])
    if ordered[-1] not in candidates:
        candidates.append(ordered[-1])
    count = len(candidates)
    if count < 2:
        return tuple(candidates)
    indices: list[int] = []

    def add(index: int) -> None:
        if index not in indices:
            indices.append(index)

    add(0)
    add(count - 1)
    denominator = 2
    while len(indices) < count and denominator <= count * 4:
        for numerator in range(1, denominator, 2):
            add(int(numerator * (count - 1) / denominator + 0.5))
        denominator *= 2
    for index in range(count):
        add(index)
    return tuple(candidates[index] for index in indices)


def _count_values(records: Sequence[CrossingFrameRecord], field: str) -> dict[str, int]:
    if field == "sequence":
        values = (record.sequence_id for record in records)
    elif field == "source_category":
        values = (record.source_category.value for record in records)
    elif field == "label":
        values = (str(record.label) for record in records)
    else:  # pragma: no cover - internal programming guard
        raise ValueError(f"unsupported calibration evidence field: {field}")
    return dict(sorted(Counter(values).items()))


def _temporal_bucket(
    record: CrossingFrameRecord,
    bounds: Mapping[tuple[str, str, int], tuple[int, int]],
) -> str:
    minimum, maximum = bounds[(record.sequence_id, record.source_category.value, record.label)]
    if maximum == minimum:
        return "only"
    position = (record.frame_index - minimum) / (maximum - minimum)
    if position <= 1.0 / 3.0:
        return "early"
    if position >= 2.0 / 3.0:
        return "late"
    return "middle"


def select_training_calibration_sample(
    records: Sequence[CrossingFrameRecord],
    *,
    max_samples: int,
    stride: int,
) -> CalibrationSelection:
    """Select a deterministic TRAIN-only sample balanced across task-relevant strata."""
    _bounded_integer(max_samples, "max_samples", maximum=MAX_CALIBRATION_SAMPLES)
    _bounded_integer(stride, "stride", maximum=MAX_CALIBRATION_STRIDE)
    values = tuple(records)
    if not values:
        raise ValueError("static calibration requires at least one TRAIN frame")
    invalid = [record for record in values if record.split is not SplitName.TRAIN]
    if invalid:
        names = sorted({record.split.value for record in invalid})
        raise ValueError(
            f"static calibration accepts TRAIN records only; rejected split(s): {', '.join(names)}"
        )
    ordered = tuple(sorted(values, key=lambda record: (record.sequence_id, record.frame_index)))
    identities = [(record.sequence_id, record.frame_index) for record in ordered]
    if len(set(identities)) != len(identities):
        raise ValueError("calibration records contain duplicate sequence/frame identities")
    strata: dict[tuple[str, int, str], tuple[CrossingFrameRecord, ...]] = {}
    grouped: dict[tuple[str, int, str], list[CrossingFrameRecord]] = defaultdict(list)
    for record in ordered:
        grouped[(record.source_category.value, record.label, record.sequence_id)].append(record)
    for key, group in grouped.items():
        strata[key] = _temporal_spread_order(group, stride=stride)

    primary_groups: dict[tuple[str, int], list[tuple[str, int, str]]] = defaultdict(list)
    for key in strata:
        primary_groups[key[:2]].append(key)
    for keys in primary_groups.values():
        keys.sort(key=lambda item: item[2])
    primary_order = sorted(primary_groups)
    stratum_offsets = {key: 0 for key in strata}
    primary_offsets = {
        key: index % len(primary_groups[key]) for index, key in enumerate(primary_order)
    }
    selected: list[CrossingFrameRecord] = []
    while len(selected) < min(max_samples, sum(map(len, strata.values()))):
        progress = False
        for primary in primary_order:
            keys = primary_groups[primary]
            for _ in range(len(keys)):
                key_index = primary_offsets[primary] % len(keys)
                primary_offsets[primary] += 1
                key = keys[key_index]
                offset = stratum_offsets[key]
                if offset >= len(strata[key]):
                    continue
                selected.append(strata[key][offset])
                stratum_offsets[key] += 1
                progress = True
                break
            if len(selected) >= max_samples:
                break
        if not progress:
            break
    if not selected:
        raise ValueError("calibration selection produced no frames")

    bounds: dict[tuple[str, str, int], tuple[int, int]] = {}
    for record in ordered:
        key = (record.sequence_id, record.source_category.value, record.label)
        prior = bounds.get(key)
        bounds[key] = (
            min(prior[0], record.frame_index) if prior else record.frame_index,
            max(prior[1], record.frame_index) if prior else record.frame_index,
        )
    temporal_counts = dict(
        sorted(Counter(_temporal_bucket(record, bounds) for record in selected).items())
    )
    selected_identity = [
        {
            "sequence_id": record.sequence_id,
            "frame_index": record.frame_index,
            "source_category": record.source_category.value,
            "label": record.label,
            "filename": record.path.name,
        }
        for record in selected
    ]
    evidence = {
        "strategy": _CALIBRATION_ORDER,
        "required_split": SplitName.TRAIN.value,
        "input_record_count": len(ordered),
        "candidate_record_count": sum(map(len, strata.values())),
        "selected_sample_count": len(selected),
        "max_samples": max_samples,
        "within_stratum_stride": stride,
        "selection_sha256": _canonical_sha256({"records": selected_identity}),
        "input_distribution": {
            "sequences": _count_values(ordered, "sequence"),
            "source_categories": _count_values(ordered, "source_category"),
            "labels": _count_values(ordered, "label"),
        },
        "selected_distribution": {
            "sequences": _count_values(selected, "sequence"),
            "source_categories": _count_values(selected, "source_category"),
            "labels": _count_values(selected, "label"),
            "temporal_positions": temporal_counts,
        },
        "records": selected_identity,
    }
    return CalibrationSelection(records=tuple(selected), evidence=evidence)


def select_training_calibration_records(
    records: Sequence[CrossingFrameRecord],
    *,
    max_samples: int,
    stride: int,
) -> tuple[CrossingFrameRecord, ...]:
    """Compatibility wrapper returning records from the auditable stratified sample."""
    return select_training_calibration_sample(
        records,
        max_samples=max_samples,
        stride=stride,
    ).records


def _calibration_source_sha256(records: Sequence[CrossingFrameRecord]) -> str:
    digest = hashlib.sha256()
    _hash_field(digest, "deadlineai-crossing-static-calibration-sources-v1")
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
    return digest.hexdigest()


def _decode_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise CrossingDataError(f"JPEG calibration frame cannot be decoded: {path}")
    return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


class CrossingCalibrationDataReader:
    """Streaming ORT calibration reader using only the shared frozen preprocessing path."""

    def __init__(
        self,
        records: Sequence[CrossingFrameRecord],
        *,
        preprocessing: PreprocessConfig,
        input_name: str,
    ) -> None:
        if not records:
            raise ValueError("calibration reader requires selected TRAIN records")
        if any(record.split is not SplitName.TRAIN for record in records):
            raise ValueError("calibration reader accepts TRAIN records only")
        self.records = tuple(records)
        self.preprocessing = preprocessing
        self.input_name = input_name
        self._range_start = 0
        self._range_end = len(self.records)
        self._cursor = 0
        self._tensor_hashes: dict[int, bytes] = {}

    def __len__(self) -> int:
        return len(self.records)

    @property
    def consumed_count(self) -> int:
        return len(self._tensor_hashes)

    @property
    def tensor_sha256(self) -> str:
        if self.consumed_count != len(self.records):
            raise RuntimeError(
                "quantizer did not consume every selected calibration tensor; "
                f"consumed={self.consumed_count}, selected={len(self.records)}"
            )
        digest = hashlib.sha256()
        _hash_field(digest, "deadlineai-crossing-static-calibration-tensors-v1")
        for index, record in enumerate(self.records):
            _hash_field(digest, record.sequence_id)
            _hash_field(digest, record.frame_index)
            _hash_field(digest, self._tensor_hashes[index])
        return digest.hexdigest()

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._cursor >= self._range_end:
            return None
        index = self._cursor
        record = self.records[index]
        self._cursor += 1
        values = preprocess_rgb(_decode_rgb(record.path), self.preprocessing)
        values = np.ascontiguousarray(values[np.newaxis, ...], dtype=np.float32)
        if values.shape != (
            1,
            3,
            self.preprocessing.height,
            self.preprocessing.width,
        ):
            raise RuntimeError(f"shared preprocessing returned unexpected shape {values.shape}")
        self._tensor_hashes.setdefault(index, hashlib.sha256(values.tobytes()).digest())
        return {self.input_name: values}

    def rewind(self) -> None:
        self._cursor = self._range_start

    def set_range(self, start_index: int, end_index: int) -> None:
        if (
            isinstance(start_index, bool)
            or isinstance(end_index, bool)
            or not isinstance(start_index, int)
            or not isinstance(end_index, int)
            or not 0 <= start_index <= end_index <= len(self.records)
        ):
            raise ValueError("calibration range must be within the selected records")
        self._range_start = start_index
        self._range_end = end_index
        self._cursor = start_index


def _require_onnx_dependency() -> Any:
    try:
        import onnx
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(
            "ONNX INT8 verification requires the optional ONNX dependencies; "
            "install Guardian Angel's stable 'deadlineai' package with the 'onnx' extra"
        ) from exc
    return onnx


def _require_quantization_dependencies() -> tuple[Any, Any, Any, Any, Any]:
    onnx = _require_onnx_dependency()
    try:
        from onnxruntime.quantization import (
            CalibrationMethod,
            QuantFormat,
            QuantType,
            quantize_static,
        )
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(
            "ONNX Runtime static INT8 quantization requires the optional ONNX dependencies; "
            "install Guardian Angel's stable 'deadlineai' package with the 'onnx' extra"
        ) from exc
    return onnx, quantize_static, QuantFormat, QuantType, CalibrationMethod


def _fixed_input_shape(value_info: Any) -> tuple[int | None, ...]:
    dimensions = value_info.type.tensor_type.shape.dim
    return tuple(int(item.dim_value) if item.HasField("dim_value") else None for item in dimensions)


def _validate_source_model(
    onnx: Any,
    path: Path,
    *,
    input_name: str,
    input_shape: tuple[int, int, int, int],
) -> None:
    model = onnx.load(path)
    onnx.checker.check_model(model)
    inputs = [value for value in model.graph.input if value.name == input_name]
    if len(inputs) != 1:
        raise ValueError(f"source ONNX model must contain one input named {input_name!r}")
    actual_shape = _fixed_input_shape(inputs[0])
    if actual_shape != input_shape:
        raise ValueError(
            f"source ONNX input shape {actual_shape} does not match frozen {input_shape}"
        )
    if len(model.graph.output) != 1:
        raise ValueError("source ONNX crossing model must contain exactly one logits output")


def verify_static_qdq_int8_artifact(path: str | Path) -> StaticQDQGraphEvidence:
    """Require signed activation and weight QDQ evidence, rejecting label-only INT8 claims."""
    onnx = _require_onnx_dependency()
    source = Path(path).expanduser().resolve()
    model = onnx.load(source)
    onnx.checker.check_model(model)
    histogram = Counter(node.op_type for node in model.graph.node)
    initializers = {initializer.name: initializer for initializer in model.graph.initializer}
    int8_type = int(onnx.TensorProto.INT8)
    int8_names = {
        name
        for name, initializer in initializers.items()
        if int(initializer.data_type) == int8_type
    }

    signed_activation_quantizers = 0
    signed_weight_dequantizers = 0
    for node in model.graph.node:
        if node.op_type == "QuantizeLinear" and node.input:
            # Static activation quantization consumes a computed tensor, not a constant weight.
            activation_input = node.input[0]
            zero_point_name = node.input[2] if len(node.input) > 2 else ""
            zero_point = initializers.get(zero_point_name)
            if (
                activation_input not in initializers
                and zero_point is not None
                and int(zero_point.data_type) == int8_type
            ):
                signed_activation_quantizers += 1
        elif node.op_type == "DequantizeLinear" and node.input and node.input[0] in int8_names:
            signed_weight_dequantizers += 1

    quantized_operator_names = {
        "QLinearConv",
        "QGemm",
        "QLinearMatMul",
        "ConvInteger",
        "MatMulInteger",
    }
    quantized_operator_nodes = sum(
        count for name, count in histogram.items() if name in quantized_operator_names
    )
    evidence = StaticQDQGraphEvidence(
        quantize_linear_nodes=histogram["QuantizeLinear"],
        dequantize_linear_nodes=histogram["DequantizeLinear"],
        signed_activation_quantizers=signed_activation_quantizers,
        signed_weight_dequantizers=signed_weight_dequantizers,
        int8_initializers=len(int8_names),
        quantized_operator_nodes=quantized_operator_nodes,
        operator_histogram=dict(sorted(histogram.items())),
    )
    failures = []
    if evidence.quantize_linear_nodes == 0 or evidence.dequantize_linear_nodes == 0:
        failures.append("nonzero QuantizeLinear and DequantizeLinear nodes")
    if evidence.signed_activation_quantizers == 0:
        failures.append("a signed INT8 activation QuantizeLinear node")
    if evidence.signed_weight_dequantizers == 0 or evidence.int8_initializers == 0:
        failures.append("signed INT8 quantized weight initializers and DequantizeLinear nodes")
    if failures:
        raise ValueError("artifact is not verified static S8S8 QDQ: missing " + "; ".join(failures))
    return evidence


def _quantization_controls(config: StaticINT8QuantizationConfig) -> dict[str, Any]:
    return {
        "technique": _TECHNIQUE,
        "quant_format": "QDQ",
        "activation_type": "QInt8",
        "weight_type": "QInt8",
        "calibration_method": "MinMax",
        "per_channel": config.per_channel,
        "reduce_range": False,
        "op_types_to_quantize": list(config.op_types_to_quantize),
        "use_external_data_format": False,
        "calibration_providers": ["CPUExecutionProvider"],
    }


def quantize_onnx_static_int8(
    config: StaticINT8QuantizationConfig,
    calibration_records: Sequence[CrossingFrameRecord],
) -> StaticINT8Artifact:
    """Build and atomically publish a verified static QDQ S8S8 ONNX artifact directory."""
    source_model = config.source_model.expanduser().resolve()
    output_directory = config.output_directory.expanduser().resolve()
    if not source_model.is_file():
        raise FileNotFoundError(f"source FP32 ONNX model does not exist: {source_model}")
    if _path_exists(output_directory):
        raise FileExistsError(f"refusing to overwrite quantization output: {output_directory}")

    load_and_verify_artifact_binding(source_model, config.checkpoint_binding)
    selection = select_training_calibration_sample(
        calibration_records,
        max_samples=config.max_calibration_samples,
        stride=config.calibration_stride,
    )
    selected = selection.records
    source_sha256, source_size = artifact_identity(path=source_model)
    assert source_sha256 is not None and source_size is not None
    calibration_source_sha256 = _calibration_source_sha256(selected)
    onnx, quantize_static, QuantFormat, QuantType, CalibrationMethod = (
        _require_quantization_dependencies()
    )
    _validate_source_model(
        onnx,
        source_model,
        input_name=config.input_name,
        input_shape=config.input_shape,
    )
    controls = _quantization_controls(config)
    quantization_config_sha256 = _canonical_sha256(
        {
            **controls,
            "source_model_sha256": source_sha256,
            "preprocessing": asdict(config.preprocessing),
            "input_name": config.input_name,
            "input_shape": list(config.input_shape),
            "max_calibration_samples": config.max_calibration_samples,
            "calibration_stride": config.calibration_stride,
            "calibration_order": _CALIBRATION_ORDER,
            "calibration_source_sha256": calibration_source_sha256,
        }
    )
    reader = CrossingCalibrationDataReader(
        selected,
        preprocessing=config.preprocessing,
        input_name=config.input_name,
    )

    staging: Path | None = None
    try:
        output_directory.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{output_directory.name}.staging-",
                dir=output_directory.parent,
            )
        )
        staged_model = staging / QUANTIZED_MODEL_FILENAME
        quantize_static(
            model_input=source_model,
            model_output=staged_model,
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            per_channel=config.per_channel,
            reduce_range=False,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=list(config.op_types_to_quantize),
            use_external_data_format=False,
            calibrate_method=CalibrationMethod.MinMax,
            calibration_providers=["CPUExecutionProvider"],
        )
        calibration_tensor_sha256 = reader.tensor_sha256
        evidence = verify_static_qdq_int8_artifact(staged_model)
        artifact_sha256, artifact_size = artifact_identity(path=staged_model)
        assert artifact_sha256 is not None and artifact_size is not None
        write_artifact_binding_sidecar(staged_model, config.checkpoint_binding)

        # Inputs are immutable evidence: fail rather than publish if any changed during the build.
        source_sha256_after, _ = artifact_identity(path=source_model)
        if source_sha256_after != source_sha256:
            raise RuntimeError("source FP32 ONNX artifact changed during quantization")
        if _calibration_source_sha256(selected) != calibration_source_sha256:
            raise RuntimeError("calibration source frames changed during quantization")

        metadata = {
            "schema_version": 1,
            "technique": _TECHNIQUE,
            "claim_scope": _CLAIM_SCOPE,
            "model_name": config.model_name,
            "source_model": {
                "path": str(source_model),
                "sha256": source_sha256,
                "size_bytes": source_size,
                "precision": "fp32",
            },
            "artifact": {
                "filename": QUANTIZED_MODEL_FILENAME,
                "sha256": artifact_sha256,
                "size_bytes": artifact_size,
                "precision": "int8",
            },
            "preprocessing": asdict(config.preprocessing),
            "preprocessing_sha256": _canonical_sha256(asdict(config.preprocessing)),
            "checkpoint_artifact_binding": make_artifact_envelope(
                artifact_sha256=artifact_sha256,
                artifact_size_bytes=artifact_size,
                binding=config.checkpoint_binding,
            ),
            "calibration": {
                "required_split": "train",
                "order": _CALIBRATION_ORDER,
                "input_record_count": len(calibration_records),
                "selected_sample_count": len(selected),
                "max_samples": config.max_calibration_samples,
                "stride": config.calibration_stride,
                "source_sha256": calibration_source_sha256,
                "tensor_sha256": calibration_tensor_sha256,
                "selection": selection.evidence,
                "selected_records": [
                    {
                        "sequence_id": record.sequence_id,
                        "frame_index": record.frame_index,
                        "label": record.label,
                        "source_category": record.source_category.value,
                        "filename": record.path.name,
                    }
                    for record in selected
                ],
            },
            "quantization": {
                **controls,
                "config_sha256": quantization_config_sha256,
            },
            "graph_verification": evidence.to_dict(),
        }
        metadata_path = staging / QUANTIZATION_METADATA_FILENAME
        write_json(metadata_path, metadata)
        metadata_sha256 = hashlib.sha256(metadata_path.read_bytes()).hexdigest()

        if _path_exists(output_directory):
            raise FileExistsError(f"refusing to overwrite quantization output: {output_directory}")
        staging.rename(output_directory)
        staging = None
        return StaticINT8Artifact(
            output_directory=output_directory,
            model_path=output_directory / QUANTIZED_MODEL_FILENAME,
            metadata_path=output_directory / QUANTIZATION_METADATA_FILENAME,
            artifact_sha256=artifact_sha256,
            artifact_size_bytes=artifact_size,
            metadata_sha256=metadata_sha256,
            calibration_source_sha256=calibration_source_sha256,
            calibration_tensor_sha256=calibration_tensor_sha256,
            quantization_config_sha256=quantization_config_sha256,
            graph_evidence=evidence,
        )
    except BaseException:
        if staging is not None and staging.exists():
            shutil.rmtree(staging)
        raise


def _load_quantization_metadata(output_directory: Path) -> tuple[dict[str, Any], str]:
    metadata_path = output_directory / QUANTIZATION_METADATA_FILENAME
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"quantization metadata does not exist: {metadata_path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid quantization metadata JSON: {metadata_path}") from exc
    if not isinstance(metadata, dict) or metadata.get("schema_version") != 1:
        raise ValueError("unsupported quantization metadata")
    if metadata.get("technique") != _TECHNIQUE:
        raise ValueError("quantization metadata does not describe static S8S8 QDQ")
    return metadata, hashlib.sha256(metadata_path.read_bytes()).hexdigest()


class ONNXStaticINT8CrossingRuntime(ONNXCrossingRuntime):
    """CPU-only ORT runtime whose INT8 label is gated by artifact and graph evidence."""

    def __init__(
        self,
        *,
        output_directory: str | Path,
        preprocessing: PreprocessConfig,
        checkpoint_binding: CheckpointArtifactBinding,
        cpu_threads: int = 1,
        interop_threads: int = 1,
    ) -> None:
        directory = Path(output_directory).expanduser().resolve()
        metadata, metadata_sha256 = _load_quantization_metadata(directory)
        if not isinstance(checkpoint_binding, CheckpointArtifactBinding):
            raise TypeError("checkpoint_binding must be an exact CheckpointArtifactBinding")
        if _canonical_sha256(asdict(preprocessing)) != metadata.get("preprocessing_sha256"):
            raise ValueError("runtime preprocessing does not match quantization metadata")
        artifact = directory / QUANTIZED_MODEL_FILENAME
        artifact_sha256, artifact_size = artifact_identity(path=artifact)
        artifact_metadata = metadata.get("artifact")
        if not isinstance(artifact_metadata, dict):
            raise ValueError("quantization metadata is missing artifact identity")
        if artifact_sha256 != artifact_metadata.get(
            "sha256"
        ) or artifact_size != artifact_metadata.get("size_bytes"):
            raise ValueError("quantized artifact identity does not match its metadata")
        binding_envelope = metadata.get("checkpoint_artifact_binding")
        if not isinstance(binding_envelope, Mapping):
            raise ValueError("quantization metadata is missing its checkpoint artifact binding")
        verify_artifact_envelope(
            binding_envelope,
            artifact_path=artifact,
            expected_binding=checkpoint_binding,
        )
        load_and_verify_artifact_binding(artifact, checkpoint_binding)
        evidence = verify_static_qdq_int8_artifact(artifact)
        if evidence.to_dict() != metadata.get("graph_verification"):
            raise ValueError("current quantized graph evidence does not match build metadata")

        try:
            super().__init__(
                artifact_path=artifact,
                input_shape=(1, 3, preprocessing.height, preprocessing.width),
                preprocessor=lambda frame: preprocess_rgb(frame, preprocessing),
                checkpoint_binding=checkpoint_binding,
                model_name=str(metadata.get("model_name", "mobilenet_v3_small_crossing")),
                cpu_threads=cpu_threads,
                interop_threads=interop_threads,
            )
        except (ImportError, ModuleNotFoundError) as exc:
            raise RuntimeError(
                "ONNX INT8 inference requires the optional ONNX dependencies; "
                "install Guardian Angel's stable 'deadlineai' package with the 'onnx' extra"
            ) from exc
        base = self._metadata
        calibration = metadata.get("calibration")
        quantization = metadata.get("quantization")
        if not isinstance(calibration, dict) or not isinstance(quantization, dict):
            raise ValueError("quantization metadata is missing calibration/config hashes")
        values = base.to_dict()
        values["execution_mode"] = "onnxruntime-static-qdq"
        values["precision"] = "int8"
        self._metadata = QuantizedRuntimeMetadata(
            **values,
            quantization_config_sha256=str(quantization["config_sha256"]),
            calibration_source_sha256=str(calibration["source_sha256"]),
            calibration_tensor_sha256=str(calibration["tensor_sha256"]),
            quantization_metadata_sha256=metadata_sha256,
        )
        self.graph_evidence = evidence
        self.quantization_metadata = metadata


def evaluate_fp32_int8_quality(
    reference_runtime: CrossingRuntime,
    quantized_runtime: CrossingRuntime,
    records: Sequence[CrossingFrameRecord],
    *,
    checkpoint_metadata: CrossingCheckpointMetadata,
    nominal_fps: float | None,
) -> dict[str, Any]:
    """Compare logits and quality at the checkpoint threshold without selecting a new one."""
    if quantized_runtime.metadata.precision != "int8":
        raise ValueError("candidate runtime must carry verified precision='int8' metadata")
    if nominal_fps is not None and (not math.isfinite(nominal_fps) or nominal_fps <= 0.0):
        raise ValueError("nominal_fps must be positive and finite when provided")
    ordered = tuple(sorted(records, key=lambda record: (record.sequence_id, record.frame_index)))
    if not ordered:
        raise ValueError("quality evaluation requires at least one frame")

    reference_frames: list[ScoredFrame] = []
    quantized_frames: list[ScoredFrame] = []
    absolute_errors: list[float] = []
    threshold_disagreements = 0
    threshold = checkpoint_metadata.alert_threshold
    for record in ordered:
        frame = _decode_rgb(record.path)
        reference_input = reference_runtime.preprocess(frame)
        reference_runtime.synchronize()
        reference_logit = reference_runtime.infer(reference_input)
        reference_runtime.synchronize()
        quantized_input = quantized_runtime.preprocess(frame)
        quantized_runtime.synchronize()
        quantized_logit = quantized_runtime.infer(quantized_input)
        quantized_runtime.synchronize()
        reference_probability = _sigmoid(reference_logit)
        quantized_probability = _sigmoid(quantized_logit)
        absolute_errors.append(abs(quantized_logit - reference_logit))
        threshold_disagreements += (reference_probability >= threshold) != (
            quantized_probability >= threshold
        )
        frame_fields = {
            "sequence_id": record.sequence_id,
            "frame_index": record.frame_index,
            "label": record.label,
            "source_category": record.source_category.value,
        }
        reference_frames.append(ScoredFrame(probability=reference_probability, **frame_fields))
        quantized_frames.append(ScoredFrame(probability=quantized_probability, **frame_fields))

    return {
        "threshold": threshold,
        "threshold_source": "frozen checkpoint metadata; no test-set threshold selection",
        "numeric": {
            "evaluated_frames": len(ordered),
            "mean_absolute_logit_error": sum(absolute_errors) / len(absolute_errors),
            "max_absolute_logit_error": max(absolute_errors),
            "p50_absolute_logit_error": percentile(absolute_errors, 50),
            "p95_absolute_logit_error": percentile(absolute_errors, 95),
            "p99_absolute_logit_error": percentile(absolute_errors, 99),
            "threshold_prediction_disagreements": threshold_disagreements,
        },
        "reference_quality": quality_summary(
            reference_frames,
            threshold,
            nominal_fps=nominal_fps,
        ),
        "int8_quality": quality_summary(
            quantized_frames,
            threshold,
            nominal_fps=nominal_fps,
        ),
    }


def _sigmoid(logit: float) -> float:
    if not math.isfinite(logit):
        raise ValueError("runtime returned a non-finite logit during quality evaluation")
    if logit >= 0.0:
        value = math.exp(-logit)
        return 1.0 / (1.0 + value)
    value = math.exp(logit)
    return value / (1.0 + value)
