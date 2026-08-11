import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from deadlineai.crossing.preprocess import PreprocessConfig
from deadlineai.crossing.runtime.onnx_runtime import ONNXCrossingRuntime

from .runtime_test_helpers import checkpoint_binding, write_bound_artifact


class MeanLogitModel(torch.nn.Module):
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return image.mean().reshape(1, 1)


def normalized_chw(frame: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(frame.transpose(2, 0, 1), dtype=np.float32) / 255.0


def _binding(model=None, *, checkpoint_sha256="a" * 64):
    return checkpoint_binding(
        model or MeanLogitModel(),
        PreprocessConfig(width=7, height=4),
        checkpoint_sha256=checkpoint_sha256,
    )


def fake_onnxruntime(
    *,
    input_shape: tuple[int, int, int, int] = (1, 3, 4, 7),
    providers: list[str] | None = None,
):
    requested_providers = providers or ["CPUExecutionProvider"]

    class SessionOptions:
        intra_op_num_threads = 0
        inter_op_num_threads = 0
        execution_mode = None

    class InferenceSession:
        def __init__(self, path, sess_options, providers):
            self.path = path
            self.options = sess_options
            self.requested = providers

        def get_providers(self):
            return requested_providers

        def get_inputs(self):
            return [SimpleNamespace(name="image", shape=list(input_shape))]

        def get_outputs(self):
            return [SimpleNamespace(name="logit")]

        def run(self, output_names, inputs):
            assert output_names == ["logit"]
            return [np.asarray([[inputs["image"].mean()]], dtype=np.float32)]

    return SimpleNamespace(
        SessionOptions=SessionOptions,
        InferenceSession=InferenceSession,
        ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL="sequential"),
    )


def test_onnx_runtime_is_fixed_shape_cpu_only_and_synchronous(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_onnxruntime())
    artifact = tmp_path / "crossing.onnx"
    binding = _binding()
    write_bound_artifact(artifact, b"onnx-model", binding)
    runtime = ONNXCrossingRuntime(
        artifact_path=artifact,
        input_shape=(1, 3, 4, 7),
        preprocessor=normalized_chw,
        checkpoint_binding=binding,
        cpu_threads=2,
        interop_threads=1,
    )
    frame = np.full((4, 7, 3), 255, dtype=np.uint8)

    model_input = runtime.preprocess(frame)
    logit = runtime.infer(model_input)

    assert model_input.shape == (1, 3, 4, 7)
    assert model_input.dtype == np.float32
    assert model_input.flags.c_contiguous
    assert logit == pytest.approx(1.0)
    assert runtime.metadata.backend == "onnxruntime-cpu"
    assert runtime.metadata.device == "cpu"
    assert runtime.metadata.cpu_threads == 2
    assert runtime.metadata.interop_threads == 1
    assert runtime.metadata.conversion_ns == 0


def test_onnx_numeric_consistency_uses_identical_tensor_values(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_onnxruntime())
    artifact = tmp_path / "crossing.onnx"
    binding = _binding()
    write_bound_artifact(artifact, b"onnx-model", binding)
    runtime = ONNXCrossingRuntime(
        artifact_path=artifact,
        input_shape=(1, 3, 4, 7),
        preprocessor=normalized_chw,
        checkpoint_binding=binding,
    )
    model_input = runtime.preprocess(np.full((4, 7, 3), 127, dtype=np.uint8))

    consistency = runtime.check_numeric_consistency(model_input, MeanLogitModel())

    assert consistency.consistent
    assert consistency.absolute_error == pytest.approx(0.0)


def test_onnx_runtime_rejects_unexpected_provider_fallback(monkeypatch, tmp_path):
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        fake_onnxruntime(providers=["CPUExecutionProvider", "CoreMLExecutionProvider"]),
    )
    artifact = tmp_path / "crossing.onnx"
    binding = _binding()
    write_bound_artifact(artifact, b"onnx-model", binding)

    with pytest.raises(RuntimeError, match="unexpected ONNX Runtime providers"):
        ONNXCrossingRuntime(
            artifact_path=artifact,
            input_shape=(1, 3, 4, 7),
            preprocessor=normalized_chw,
            checkpoint_binding=binding,
        )


def test_onnx_runtime_does_not_silently_accept_shape_changes(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_onnxruntime())
    artifact = tmp_path / "crossing.onnx"
    binding = _binding()
    write_bound_artifact(artifact, b"onnx-model", binding)
    runtime = ONNXCrossingRuntime(
        artifact_path=artifact,
        input_shape=(1, 3, 4, 7),
        preprocessor=normalized_chw,
        checkpoint_binding=binding,
    )

    with pytest.raises(ValueError, match="does not match fixed"):
        runtime.preprocess(np.zeros((4, 8, 3), dtype=np.uint8))


def test_onnx_export_is_fixed_shape_logits_only(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_onnxruntime())
    checker_calls = []
    fake_onnx = SimpleNamespace(
        load=lambda path: path,
        checker=SimpleNamespace(check_model=lambda model: checker_calls.append(model)),
    )
    monkeypatch.setitem(sys.modules, "onnx", fake_onnx)
    export_call = {}

    def fake_export(model, args, path, **kwargs):
        export_call.update(kwargs)
        export_call["input_shape"] = tuple(args[0].shape)
        path.write_bytes(b"exported-onnx")

    monkeypatch.setattr(torch.onnx, "export", fake_export)
    artifact = tmp_path / "crossing.onnx"
    model = MeanLogitModel()
    binding = _binding(model)
    runtime = ONNXCrossingRuntime(
        artifact_path=artifact,
        input_shape=(1, 3, 4, 7),
        preprocessor=normalized_chw,
        checkpoint_binding=binding,
        model=model,
        cpu_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),
    )

    assert export_call["input_shape"] == (1, 3, 4, 7)
    assert export_call["input_names"] == ["image"]
    assert export_call["output_names"] == ["logit"]
    assert export_call["dynamo"] is True
    assert export_call["external_data"] is False
    assert export_call["verify"] is True
    assert checker_calls == [artifact]
    assert runtime.metadata.conversion_ns > 0
    assert (tmp_path / "crossing.onnx.binding.json").is_file()


def test_legacy_onnx_export_is_explicit_and_does_not_claim_runtime_verification(
    monkeypatch, tmp_path
):
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_onnxruntime())
    monkeypatch.setitem(
        sys.modules,
        "onnx",
        SimpleNamespace(
            load=lambda path: path,
            checker=SimpleNamespace(check_model=lambda model: None),
        ),
    )
    export_call = {}

    def fake_export(model, args, path, **kwargs):
        export_call.update(kwargs)
        path.write_bytes(b"legacy-onnx")

    monkeypatch.setattr(torch.onnx, "export", fake_export)

    model = MeanLogitModel()
    ONNXCrossingRuntime(
        artifact_path=tmp_path / "crossing.onnx",
        input_shape=(1, 3, 4, 7),
        preprocessor=normalized_chw,
        checkpoint_binding=_binding(model),
        model=model,
        exporter="legacy",
        cpu_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),
    )

    assert export_call["dynamo"] is False
    assert "verify" not in export_call


def test_missing_onnx_artifact_requires_export_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="no export model"):
        ONNXCrossingRuntime(
            artifact_path=tmp_path / "missing.onnx",
            input_shape=(1, 3, 4, 7),
            preprocessor=normalized_chw,
            checkpoint_binding=_binding(),
        )


def test_onnx_runtime_rejects_artifact_from_different_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_onnxruntime())
    artifact = tmp_path / "crossing.onnx"
    write_bound_artifact(artifact, b"onnx-model", _binding())

    with pytest.raises(ValueError, match="different checkpoint identity"):
        ONNXCrossingRuntime(
            artifact_path=artifact,
            input_shape=(1, 3, 4, 7),
            preprocessor=normalized_chw,
            checkpoint_binding=_binding(checkpoint_sha256="d" * 64),
        )
