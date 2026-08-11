import hashlib
import json
import os
import sys
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

import deadlineai.crossing.quantization as quantization_module
from deadlineai.crossing.data import (
    CrossingFrameRecord,
    SourceCategory,
    SplitName,
)
from deadlineai.crossing.model import CrossingCheckpointMetadata, CrossingModelConfig
from deadlineai.crossing.preprocess import PreprocessConfig
from deadlineai.crossing.quantization import (
    CrossingCalibrationDataReader,
    ONNXStaticINT8CrossingRuntime,
    StaticINT8QuantizationConfig,
    StaticQDQGraphEvidence,
    evaluate_fp32_int8_quality,
    quantize_onnx_static_int8,
    select_training_calibration_records,
    select_training_calibration_sample,
    verify_static_qdq_int8_artifact,
)
from deadlineai.crossing.runtime.base import CrossingRuntime, RuntimeMetadata

from .runtime_test_helpers import checkpoint_binding, write_bound_artifact


def _record(root, sequence, index, label, *, split=SplitName.TRAIN, category=None):
    directory = root / sequence
    directory.mkdir(exist_ok=True)
    path = directory / f"{index}-{label}.jpg"
    image = np.full((4, 6, 3), 255 if label else index * 20, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)
    return CrossingFrameRecord(
        sequence_id=sequence,
        frame_index=index,
        label=label,
        path=path,
        source_category=category or SourceCategory.STANDARD,
        split=split,
    )


def _training_records(tmp_path):
    return [
        _record(tmp_path, "b-sequence", 1, 1),
        _record(tmp_path, "a-sequence", 1, 0),
        _record(tmp_path, "b-sequence", 0, 0),
        _record(tmp_path, "a-sequence", 0, 1),
    ]


def _evidence():
    return StaticQDQGraphEvidence(
        quantize_linear_nodes=2,
        dequantize_linear_nodes=4,
        signed_activation_quantizers=2,
        signed_weight_dequantizers=2,
        int8_initializers=6,
        quantized_operator_nodes=0,
        operator_histogram={"Conv": 1, "DequantizeLinear": 4, "QuantizeLinear": 2},
    )


def _source_binding(source, preprocessing, *, model=None):
    binding = checkpoint_binding(model or torch.nn.Linear(1, 1), preprocessing)
    write_bound_artifact(source, source.read_bytes(), binding)
    return binding


def test_calibration_selection_is_deterministic_bounded_and_train_only(tmp_path):
    records = _training_records(tmp_path)

    selected = select_training_calibration_records(records, max_samples=2, stride=2)
    repeated = select_training_calibration_records(list(reversed(records)), max_samples=2, stride=2)

    assert {(item.sequence_id, item.label) for item in selected} == {
        ("a-sequence", 0),
        ("b-sequence", 1),
    }
    assert selected == repeated
    validation = _record(
        tmp_path,
        "validation",
        0,
        0,
        split=SplitName.VALIDATION,
    )
    with pytest.raises(ValueError, match="TRAIN records only"):
        select_training_calibration_records(
            [*records, validation],
            max_samples=1,
            stride=1,
        )


def test_calibration_selection_records_balanced_coverage_and_temporal_spread(tmp_path):
    records = []
    for sequence, category in (
        ("sequence-a", SourceCategory.STANDARD),
        ("sequence-b", SourceCategory.ADVERSE_WEATHER),
    ):
        for index in range(8):
            records.append(
                _record(
                    tmp_path,
                    sequence,
                    index,
                    index % 2,
                    category=category,
                )
            )

    selection = select_training_calibration_sample(records, max_samples=12, stride=1)

    evidence = selection.evidence
    assert evidence["strategy"] == "train_hierarchical_stratified_temporal_spread_v1"
    assert set(evidence["selected_distribution"]["sequences"]) == {
        "sequence-a",
        "sequence-b",
    }
    assert set(evidence["selected_distribution"]["source_categories"]) == {
        "standard",
        "adverse_weather",
    }
    assert set(evidence["selected_distribution"]["labels"]) == {"0", "1"}
    assert {"early", "late"} <= set(evidence["selected_distribution"]["temporal_positions"])
    assert len(evidence["selection_sha256"]) == 64
    assert selection == select_training_calibration_sample(
        list(reversed(records)), max_samples=12, stride=1
    )


def test_calibration_reader_uses_shared_fp32_preprocessing_and_hashes_all_tensors(tmp_path):
    selected = select_training_calibration_records(
        _training_records(tmp_path), max_samples=3, stride=1
    )
    preprocessing = PreprocessConfig(width=8, height=6)
    reader = CrossingCalibrationDataReader(
        selected,
        preprocessing=preprocessing,
        input_name="image",
    )

    with pytest.raises(RuntimeError, match="did not consume every"):
        _ = reader.tensor_sha256
    batches = []
    while (batch := reader.get_next()) is not None:
        batches.append(batch)
    first_digest = reader.tensor_sha256
    reader.rewind()
    while reader.get_next() is not None:
        pass

    assert len(batches) == 3
    assert all(value["image"].shape == (1, 3, 6, 8) for value in batches)
    assert all(value["image"].dtype == np.float32 for value in batches)
    assert len(first_digest) == 64
    assert reader.tensor_sha256 == first_digest


def test_static_quantization_calls_qdq_s8s8_and_atomically_records_hashes(tmp_path, monkeypatch):
    source = tmp_path / "source.onnx"
    source.write_bytes(b"fp32-source")
    output = tmp_path / "int8-artifact"
    records = _training_records(tmp_path)
    preprocessing = PreprocessConfig(width=8, height=6)
    binding = _source_binding(source, preprocessing)
    calls = {}
    quant_format = SimpleNamespace(QDQ=object())
    quant_type = SimpleNamespace(QInt8=object())
    calibration_method = SimpleNamespace(MinMax=object())

    def fake_quantize_static(**kwargs):
        calls.update(kwargs)
        reader = kwargs["calibration_data_reader"]
        while reader.get_next() is not None:
            pass
        kwargs["model_output"].write_bytes(b"verified-static-s8s8-qdq")

    monkeypatch.setattr(
        quantization_module,
        "_require_quantization_dependencies",
        lambda: (
            object(),
            fake_quantize_static,
            quant_format,
            quant_type,
            calibration_method,
        ),
    )
    monkeypatch.setattr(quantization_module, "_validate_source_model", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        quantization_module,
        "verify_static_qdq_int8_artifact",
        lambda path: _evidence(),
    )
    config = StaticINT8QuantizationConfig(
        source_model=source,
        output_directory=output,
        preprocessing=preprocessing,
        checkpoint_binding=binding,
        max_calibration_samples=3,
        calibration_stride=1,
    )

    artifact = quantize_onnx_static_int8(config, records)

    assert calls["quant_format"] is quant_format.QDQ
    assert calls["activation_type"] is quant_type.QInt8
    assert calls["weight_type"] is quant_type.QInt8
    assert calls["calibration_providers"] == ["CPUExecutionProvider"]
    assert calls["op_types_to_quantize"] == ["Conv", "Gemm", "MatMul"]
    assert calls["reduce_range"] is False
    assert artifact.output_directory == output.resolve()
    assert artifact.model_path.read_bytes() == b"verified-static-s8s8-qdq"
    assert artifact.artifact_sha256 == hashlib.sha256(artifact.model_path.read_bytes()).hexdigest()
    metadata = json.loads(artifact.metadata_path.read_text(encoding="utf-8"))
    assert metadata["technique"] == "onnxruntime_static_int8_qdq_s8s8"
    assert metadata["calibration"]["required_split"] == "train"
    assert metadata["calibration"]["selected_sample_count"] == 3
    assert metadata["calibration"]["source_sha256"] == artifact.calibration_source_sha256
    assert metadata["calibration"]["tensor_sha256"] == artifact.calibration_tensor_sha256
    assert metadata["calibration"]["selection"]["strategy"].endswith("spread_v1")
    assert metadata["checkpoint_artifact_binding"]["checkpoint_binding_sha256"] == binding.sha256()
    assert metadata["quantization"]["quant_format"] == "QDQ"
    assert metadata["quantization"]["activation_type"] == "QInt8"
    assert metadata["quantization"]["weight_type"] == "QInt8"
    assert "Arm kernel use is not claimed" in metadata["claim_scope"]
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        quantize_onnx_static_int8(config, records)


def test_quantization_failure_removes_staging_and_destination(tmp_path, monkeypatch):
    source = tmp_path / "source.onnx"
    source.write_bytes(b"fp32-source")
    output = tmp_path / "failed"
    records = _training_records(tmp_path)
    preprocessing = PreprocessConfig(width=8, height=6)
    binding = _source_binding(source, preprocessing)

    def fail_quantization(**kwargs):
        kwargs["model_output"].write_bytes(b"partial")
        raise RuntimeError("quantizer failed")

    enums = SimpleNamespace(QDQ="qdq", QInt8="qint8", MinMax="minmax")
    monkeypatch.setattr(
        quantization_module,
        "_require_quantization_dependencies",
        lambda: (object(), fail_quantization, enums, enums, enums),
    )
    monkeypatch.setattr(quantization_module, "_validate_source_model", lambda *args, **kwargs: None)
    config = StaticINT8QuantizationConfig(
        source_model=source,
        output_directory=output,
        preprocessing=preprocessing,
        checkpoint_binding=binding,
    )

    with pytest.raises(RuntimeError, match="quantizer failed"):
        quantize_onnx_static_int8(config, records)

    assert not output.exists()
    assert not list(tmp_path.glob(".failed.staging-*"))


def _fake_onnx(nodes):
    int8 = 3
    initializers = [
        SimpleNamespace(name="activation_zero_point", data_type=int8),
        SimpleNamespace(name="weight_quantized", data_type=int8),
        SimpleNamespace(name="weight_scale", data_type=1),
        SimpleNamespace(name="weight_zero_point", data_type=int8),
    ]
    model = SimpleNamespace(
        graph=SimpleNamespace(node=nodes, initializer=initializers),
    )
    return SimpleNamespace(
        TensorProto=SimpleNamespace(INT8=int8),
        load=lambda path: model,
        checker=SimpleNamespace(check_model=lambda value: None),
    )


def test_graph_verifier_requires_signed_activation_and_weight_qdq(monkeypatch, tmp_path):
    artifact = tmp_path / "model.onnx"
    artifact.write_bytes(b"graph")
    valid_nodes = [
        SimpleNamespace(
            op_type="QuantizeLinear",
            input=["activation", "activation_scale", "activation_zero_point"],
        ),
        SimpleNamespace(
            op_type="DequantizeLinear",
            input=["weight_quantized", "weight_scale", "weight_zero_point"],
        ),
        SimpleNamespace(op_type="Conv", input=["activation_qdq", "weight_dq"]),
    ]
    monkeypatch.setattr(
        quantization_module,
        "_require_onnx_dependency",
        lambda: _fake_onnx(valid_nodes),
    )

    evidence = verify_static_qdq_int8_artifact(artifact)

    assert evidence.quantize_linear_nodes == 1
    assert evidence.dequantize_linear_nodes == 1
    assert evidence.signed_activation_quantizers == 1
    assert evidence.signed_weight_dequantizers == 1

    weight_only_nodes = [valid_nodes[1], valid_nodes[2]]
    monkeypatch.setattr(
        quantization_module,
        "_require_onnx_dependency",
        lambda: _fake_onnx(weight_only_nodes),
    )
    with pytest.raises(ValueError, match="not verified static S8S8 QDQ"):
        verify_static_qdq_int8_artifact(artifact)


def _fake_onnxruntime(input_shape=(1, 3, 6, 8)):
    class SessionOptions:
        intra_op_num_threads = 0
        inter_op_num_threads = 0
        execution_mode = None

    class InferenceSession:
        def __init__(self, path, sess_options, providers):
            self.path = path
            self.options = sess_options
            self.providers = providers

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def get_inputs(self):
            return [SimpleNamespace(name="image", shape=list(input_shape))]

        def get_outputs(self):
            return [SimpleNamespace(name="logit")]

        def run(self, output_names, inputs):
            return [np.asarray([[inputs["image"].mean()]], dtype=np.float32)]

    return SimpleNamespace(
        SessionOptions=SessionOptions,
        InferenceSession=InferenceSession,
        ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL="sequential"),
    )


def test_verified_int8_runtime_loads_cpu_only_and_cannot_hide_artifact_changes(
    tmp_path, monkeypatch
):
    source = tmp_path / "source.onnx"
    source.write_bytes(b"source")
    output = tmp_path / "built"
    records = _training_records(tmp_path)
    enums = SimpleNamespace(QDQ="qdq", QInt8="qint8", MinMax="minmax")

    def build(**kwargs):
        while kwargs["calibration_data_reader"].get_next() is not None:
            pass
        kwargs["model_output"].write_bytes(b"signed-qdq-model")

    monkeypatch.setattr(
        quantization_module,
        "_require_quantization_dependencies",
        lambda: (object(), build, enums, enums, enums),
    )
    monkeypatch.setattr(quantization_module, "_validate_source_model", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        quantization_module,
        "verify_static_qdq_int8_artifact",
        lambda path: _evidence(),
    )
    preprocessing = PreprocessConfig(width=8, height=6)
    binding = _source_binding(source, preprocessing)
    quantize_onnx_static_int8(
        StaticINT8QuantizationConfig(
            source_model=source,
            output_directory=output,
            preprocessing=preprocessing,
            checkpoint_binding=binding,
        ),
        records,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_onnxruntime())

    runtime = ONNXStaticINT8CrossingRuntime(
        output_directory=output,
        preprocessing=preprocessing,
        checkpoint_binding=binding,
        cpu_threads=2,
    )

    assert runtime.metadata.device == "cpu"
    assert runtime.metadata.precision == "int8"
    assert runtime.metadata.execution_mode == "onnxruntime-static-qdq"
    assert runtime.metadata.cpu_threads == 2
    assert len(runtime.metadata.quantization_config_sha256) == 64
    assert np.isfinite(runtime.infer(runtime.preprocess(np.zeros((4, 6, 3), dtype=np.uint8))))
    runtime.close()

    with pytest.raises(ValueError, match="different checkpoint identity"):
        ONNXStaticINT8CrossingRuntime(
            output_directory=output,
            preprocessing=preprocessing,
            checkpoint_binding=replace(binding, checkpoint_sha256="d" * 64),
        )

    (output / "model.int8.qdq.onnx").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="identity does not match"):
        ONNXStaticINT8CrossingRuntime(
            output_directory=output,
            preprocessing=preprocessing,
            checkpoint_binding=binding,
        )


class EvaluationRuntime(CrossingRuntime):
    backend_name = "evaluation"

    def __init__(self, precision, offset=0.0):
        self.offset = offset
        self._metadata = RuntimeMetadata(
            backend="evaluation",
            execution_mode="mock",
            model_name="mock",
            device="cpu",
            precision=precision,
            cpu_threads=1,
            interop_threads=1,
            startup_ns=0,
            conversion_ns=0,
            artifact_path=None,
            artifact_sha256=None,
            artifact_size_bytes=None,
        )

    @property
    def metadata(self):
        return self._metadata

    def preprocess(self, frame):
        return float(frame.mean())

    def infer(self, model_input):
        return (4.0 if model_input > 127.0 else -4.0) + self.offset


def test_quality_hook_uses_checkpoint_threshold_without_test_tuning(tmp_path):
    records = [
        _record(tmp_path, "test-standard", 0, 0, split=SplitName.TEST),
        _record(
            tmp_path,
            "test-weather",
            0,
            1,
            split=SplitName.TEST,
            category=SourceCategory.ADVERSE_WEATHER,
        ),
    ]
    metadata = CrossingCheckpointMetadata(
        model=CrossingModelConfig(input_width=8, input_height=6, weights_id=None),
        preprocessing=PreprocessConfig(width=8, height=6),
        alert_threshold=0.73,
        training_seed=1,
        selected_epoch=1,
    )

    evaluation = evaluate_fp32_int8_quality(
        EvaluationRuntime("fp32"),
        EvaluationRuntime("int8", offset=-0.1),
        records,
        checkpoint_metadata=metadata,
        nominal_fps=20.0,
    )

    assert evaluation["threshold"] == 0.73
    assert "no test-set threshold selection" in evaluation["threshold_source"]
    assert evaluation["numeric"]["evaluated_frames"] == 2
    assert evaluation["reference_quality"]["frame"]["evaluated_frames"] == 2
    assert evaluation["int8_quality"]["frame"]["evaluated_frames"] == 2
    assert set(evaluation["int8_quality"]["by_source_category"]) == {
        "standard",
        "adverse_weather",
    }


def test_missing_optional_onnx_dependency_has_targeted_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "onnx", None)
    with pytest.raises(RuntimeError, match="optional ONNX dependencies"):
        quantization_module._require_onnx_dependency()


@pytest.mark.skipif(
    os.environ.get("DEADLINEAI_RUN_ORT_INT8_SMOKE") != "1",
    reason="set DEADLINEAI_RUN_ORT_INT8_SMOKE=1 for real ORT static INT8 smoke",
)
def test_real_static_int8_export_calibration_and_cpu_inference_smoke(tmp_path):
    class TinyCrossingModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 2, kernel_size=3, padding=1)
            self.relu = torch.nn.ReLU()
            self.pool = torch.nn.AdaptiveAvgPool2d((1, 1))
            self.output = torch.nn.Linear(2, 1)

        def forward(self, image):
            values = self.pool(self.relu(self.conv(image))).flatten(1)
            return self.output(values)

    source = tmp_path / "tiny.fp32.onnx"
    model = TinyCrossingModel().eval()
    torch.onnx.export(
        model,
        (torch.zeros((1, 3, 8, 8), dtype=torch.float32),),
        source,
        input_names=["image"],
        output_names=["logit"],
        opset_version=18,
        dynamo=False,
        external_data=False,
    )
    records = [
        _record(tmp_path, "train", index, index % 2, split=SplitName.TRAIN) for index in range(4)
    ]
    preprocessing = PreprocessConfig(width=8, height=8)
    binding = checkpoint_binding(model, preprocessing)
    write_bound_artifact(source, source.read_bytes(), binding)
    output = tmp_path / "tiny-int8"

    artifact = quantize_onnx_static_int8(
        StaticINT8QuantizationConfig(
            source_model=source,
            output_directory=output,
            preprocessing=preprocessing,
            checkpoint_binding=binding,
            max_calibration_samples=4,
        ),
        records,
    )
    runtime = ONNXStaticINT8CrossingRuntime(
        output_directory=artifact.output_directory,
        preprocessing=preprocessing,
        checkpoint_binding=binding,
    )
    value = runtime.infer(runtime.preprocess(np.zeros((4, 6, 3), dtype=np.uint8)))

    assert np.isfinite(value)
    assert runtime.metadata.precision == "int8"
    assert artifact.graph_evidence.signed_activation_quantizers > 0
    assert artifact.graph_evidence.signed_weight_dequantizers > 0
    runtime.close()
