import hashlib
import importlib.util
import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from deadlineai.crossing.data import CrossingFrameRecord, SourceCategory, SplitName
from deadlineai.crossing.executorch_quantization import (
    ExecuTorchINT8Config,
    ExecuTorchINT8CrossingRuntime,
    ExecuTorchINT8UnavailableError,
    _ExecuTorchINT8Bindings,
    _load_bindings,
    export_xnnpack_int8_pte,
    select_executorch_calibration_records,
)
from deadlineai.crossing.preprocess import PreprocessConfig

from .runtime_test_helpers import checkpoint_binding


def _record(
    root: Path,
    sequence: str,
    index: int,
    label: int,
    *,
    split: SplitName = SplitName.TRAIN,
) -> CrossingFrameRecord:
    directory = root / sequence
    directory.mkdir(exist_ok=True)
    path = directory / f"{index}-{label}.jpg"
    image = np.full((6, 8, 3), 220 if label else 20 + index, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)
    return CrossingFrameRecord(
        sequence_id=sequence,
        frame_index=index,
        label=label,
        path=path,
        source_category=SourceCategory.STANDARD,
        split=split,
    )


def _training_records(tmp_path: Path) -> list[CrossingFrameRecord]:
    return [
        _record(tmp_path, "b", 1, 1),
        _record(tmp_path, "a", 1, 0),
        _record(tmp_path, "b", 0, 0),
        _record(tmp_path, "a", 0, 1),
    ]


class _SourceModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, inputs):
        return (inputs.mean(dim=(1, 2, 3)) * self.scale).unsqueeze(1)


class _Node:
    op = "call_function"

    def __init__(self, target, *, args=()):
        self.target = target
        self.args = args


class _Prepared(torch.nn.Module):
    def __init__(self, source, calls):
        super().__init__()
        self.source = source
        self.calls = calls

    def forward(self, inputs):
        self.calls.append(inputs.detach().clone())
        return self.source(inputs)


class _Quantized(torch.nn.Module):
    def __init__(self, prepared, *, quantized_graph=True, observers=False):
        super().__init__()
        self.prepared = prepared
        nodes = []
        if quantized_graph:
            nodes.extend(
                [
                    _Node(
                        "quantized_decomposed.quantize_per_tensor.default",
                        args=(torch.int8,),
                    ),
                    _Node(
                        "quantized_decomposed.dequantize_per_tensor.default",
                        args=(torch.int8,),
                    ),
                    _Node(
                        "quantized_decomposed.dequantize_per_channel.default",
                        args=(torch.int8,),
                    ),
                ]
            )
        if observers:
            nodes.append(_Node("activation_post_process_0"))
        self.graph = SimpleNamespace(nodes=nodes)

    def forward(self, inputs):
        return self.prepared.source(inputs)


class _EdgeProgram:
    def __init__(self, delegates):
        self.nodes = [
            _Node(f"torch.ops.higher_order.executorch_call_delegate_{index}")
            for index in range(delegates)
        ]

    def exported_program(self):
        return SimpleNamespace(
            graph_module=SimpleNamespace(graph=SimpleNamespace(nodes=self.nodes))
        )

    def to_executorch(self):
        return SimpleNamespace(buffer=b"verified-xnnpack-static-int8-pte")


class _Method:
    def execute(self, inputs):
        return [inputs[0].mean().reshape(1, 1)]


class _Program:
    def __init__(self):
        self.method_names = {"forward"}

    def load_method(self, name):
        assert name == "forward"
        return _Method()


class _Runtime:
    def __init__(self, xnnpack_available=True):
        self.backend_registry = SimpleNamespace(
            is_available=lambda name: name == "XnnpackBackend" and xnnpack_available
        )

    def load_program(self, path):
        assert path.is_file()
        return _Program()


def _bindings(
    *,
    delegates=2,
    quantized_graph=True,
    observers=False,
    xnnpack_available=True,
    reported_threads=None,
):
    calls = {
        "export": [],
        "calibration": [],
        "quantization_config": [],
        "lower": [],
        "thread_events": [],
    }
    thread_state = {"count": 6}

    class Quantizer:
        def set_global(self, config):
            calls["global_config"] = config
            return self

    def export(model, inputs, *, strict):
        calls["export"].append({"model": model, "inputs": inputs, "strict": strict})
        return SimpleNamespace(module=lambda: model)

    def config_factory(**kwargs):
        calls["quantization_config"].append(kwargs)
        return "symmetric-static-int8-config"

    def prepare(model, quantizer):
        assert isinstance(quantizer, Quantizer)
        return _Prepared(model, calls["calibration"])

    def convert(prepared):
        return _Quantized(
            prepared,
            quantized_graph=quantized_graph,
            observers=observers,
        )

    def lower(exported, *, partitioner, compile_config):
        calls["lower"].append(
            {"exported": exported, "partitioner": partitioner, "compile_config": compile_config}
        )
        return _EdgeProgram(delegates)

    def reset_threadpool(cpu_threads):
        calls["thread_events"].append(("reset", cpu_threads))
        thread_state["count"] = cpu_threads

    def get_thread_count():
        effective = thread_state["count"] if reported_threads is None else reported_threads
        calls["thread_events"].append(("get", effective))
        return effective

    def runtime_get():
        calls["thread_events"].append(("runtime_get", thread_state["count"]))
        return _Runtime(xnnpack_available=xnnpack_available)

    return (
        _ExecuTorchINT8Bindings(
            torch=torch,
            export=export,
            quantizer_factory=Quantizer,
            quantization_config_factory=config_factory,
            prepare_pt2e=prepare,
            convert_pt2e=convert,
            partitioner_factory=lambda: "xnnpack-partitioner",
            compile_config_factory=lambda: "xnnpack-compile-config",
            lower=lower,
            runtime_get=runtime_get,
            reset_threadpool=reset_threadpool,
            get_thread_count=get_thread_count,
            executorch_version="1.3.0-test",
            torchao_version="0.17.0-test",
        ),
        calls,
    )


def test_calibration_selection_is_deterministic_bounded_and_train_only(tmp_path):
    records = _training_records(tmp_path)

    selected = select_executorch_calibration_records(records, max_samples=2, stride=2)
    repeated = select_executorch_calibration_records(
        list(reversed(records)), max_samples=2, stride=2
    )

    assert {(record.sequence_id, record.label) for record in selected} == {
        ("a", 0),
        ("b", 1),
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
        select_executorch_calibration_records([*records, validation], max_samples=2, stride=1)


def test_missing_optional_dependencies_have_targeted_no_fallback_blocker():
    if (
        importlib.util.find_spec("executorch") is not None
        and importlib.util.find_spec("torchao") is not None
    ):
        pytest.skip("real ExecuTorch and torchao are installed")

    with pytest.raises(ExecuTorchINT8UnavailableError, match="No eager or FP32 fallback"):
        _load_bindings()


def test_static_pt2e_export_calibrates_shared_inputs_and_persists_verified_evidence(tmp_path):
    bindings, calls = _bindings(delegates=2)
    artifact_path = tmp_path / "crossing.int8.pte"
    preprocessing = PreprocessConfig(width=8, height=6)
    model = _SourceModel()
    binding = checkpoint_binding(model, preprocessing)
    config = ExecuTorchINT8Config(
        artifact_path=artifact_path,
        preprocessing=preprocessing,
        checkpoint_binding=binding,
        max_calibration_samples=3,
        calibration_stride=1,
        per_channel=True,
    )

    artifact = export_xnnpack_int8_pte(
        model=model,
        calibration_records=_training_records(tmp_path),
        config=config,
        _bindings=bindings,
    )

    assert len(calls["export"]) == 2
    assert all(call["strict"] is True for call in calls["export"])
    assert calls["quantization_config"] == [{"is_per_channel": True, "is_dynamic": False}]
    assert calls["global_config"] == "symmetric-static-int8-config"
    assert len(calls["calibration"]) == 3
    assert all(tuple(tensor.shape) == (1, 3, 6, 8) for tensor in calls["calibration"])
    assert all(tensor.dtype == torch.float32 for tensor in calls["calibration"])
    assert calls["lower"][0]["partitioner"] == ["xnnpack-partitioner"]
    assert artifact.artifact_path.read_bytes() == b"verified-xnnpack-static-int8-pte"
    assert (
        artifact.artifact_sha256 == hashlib.sha256(artifact.artifact_path.read_bytes()).hexdigest()
    )
    assert artifact.xnnpack_delegate_call_count == 2
    assert artifact.graph_evidence.quantize_nodes > 0
    assert artifact.graph_evidence.dequantize_nodes > 0
    assert len(artifact.calibration_source_sha256) == 64
    assert len(artifact.calibration_tensor_sha256) == 64
    metadata = json.loads(artifact.sidecar_path.read_text(encoding="utf-8"))
    assert metadata["technique"] == "executorch_xnnpack_pt2e_static_int8"
    assert metadata["calibration"]["required_split"] == "train"
    assert metadata["calibration"]["selected_sample_count"] == 3
    assert metadata["calibration"]["selection"]["strategy"] == (
        "train_hierarchical_stratified_temporal_spread_v1"
    )
    assert metadata["checkpoint_artifact_binding"]["checkpoint_binding_sha256"] == (
        binding.sha256()
    )
    assert metadata["delegation"]["executorch_call_delegate_count"] == 2
    assert metadata["delegation"]["portable_or_eager_fallback_allowed"] is False
    assert metadata["quantization"]["quantization_config_factory"] == (
        "get_symmetric_quantization_config"
    )
    assert metadata["quantization"]["graph_evidence"]["quantize_nodes"] > 0
    assert "no speedup" in metadata["claim_scope"]
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        export_xnnpack_int8_pte(
            model=model,
            calibration_records=_training_records(tmp_path),
            config=config,
            _bindings=bindings,
        )


@pytest.mark.parametrize(
    ("bindings_kwargs", "message"),
    [
        ({"quantized_graph": False}, "no verified quantize/dequantize"),
        ({"observers": True}, "still contains calibration observers"),
        ({"delegates": 0}, "zero executorch_call_delegate"),
    ],
)
def test_unverified_quantization_or_delegation_never_publishes_artifacts(
    tmp_path, bindings_kwargs, message
):
    bindings, _ = _bindings(**bindings_kwargs)
    artifact_path = tmp_path / "rejected.pte"
    preprocessing = PreprocessConfig(width=8, height=6)
    model = _SourceModel()

    with pytest.raises((ValueError, RuntimeError), match=message):
        export_xnnpack_int8_pte(
            model=model,
            calibration_records=_training_records(tmp_path),
            config=ExecuTorchINT8Config(
                artifact_path=artifact_path,
                preprocessing=preprocessing,
                checkpoint_binding=checkpoint_binding(model, preprocessing),
            ),
            _bindings=bindings,
        )

    assert not artifact_path.exists()
    assert not Path(f"{artifact_path}.int8.json").exists()


def test_verified_int8_runtime_requires_sidecar_xnnpack_and_returns_raw_logit(tmp_path):
    bindings, calls = _bindings(delegates=1)
    preprocessing = PreprocessConfig(width=8, height=6)
    model = _SourceModel()
    binding = checkpoint_binding(model, preprocessing)
    artifact = export_xnnpack_int8_pte(
        model=model,
        calibration_records=_training_records(tmp_path),
        config=ExecuTorchINT8Config(
            artifact_path=tmp_path / "runtime.pte",
            preprocessing=preprocessing,
            checkpoint_binding=binding,
        ),
        _bindings=bindings,
    )
    runtime = ExecuTorchINT8CrossingRuntime(
        artifact_path=artifact.artifact_path,
        preprocessing=preprocessing,
        checkpoint_binding=binding,
        cpu_threads=1,
        _bindings=bindings,
    )

    model_input = runtime.preprocess(np.full((6, 8, 3), 255, dtype=np.uint8))
    logit = runtime.infer(model_input)

    assert np.isfinite(logit)
    assert runtime.metadata.precision == "int8"
    assert runtime.metadata.backend == "executorch-xnnpack-int8-cpu"
    assert runtime.metadata.cpu_threads == 1
    assert runtime.metadata.runtime_thread_count_source == (
        "executorch_preload_reset_getter_verified"
    )
    assert calls["thread_events"] == [
        ("reset", 1),
        ("get", 1),
        ("runtime_get", 1),
    ]
    assert runtime.metadata.xnnpack_delegate_call_count == 1
    assert runtime.metadata.xnnpack_backend_registered is True
    runtime.close()
    with pytest.raises(RuntimeError, match="closed"):
        runtime.infer(model_input)

    unavailable_bindings, _ = _bindings(xnnpack_available=False)
    with pytest.raises(RuntimeError, match="fallback is forbidden"):
        ExecuTorchINT8CrossingRuntime(
            artifact_path=artifact.artifact_path,
            preprocessing=preprocessing,
            checkpoint_binding=binding,
            cpu_threads=1,
            _bindings=unavailable_bindings,
        )

    with pytest.raises(ValueError, match="different checkpoint identity"):
        ExecuTorchINT8CrossingRuntime(
            artifact_path=artifact.artifact_path,
            preprocessing=preprocessing,
            checkpoint_binding=replace(binding, checkpoint_sha256="d" * 64),
            cpu_threads=1,
            _bindings=bindings,
        )


def test_int8_runtime_fails_before_loading_when_threadpool_getter_disagrees(tmp_path):
    export_bindings, _ = _bindings(delegates=1)
    preprocessing = PreprocessConfig(width=8, height=6)
    model = _SourceModel()
    binding = checkpoint_binding(model, preprocessing)
    artifact = export_xnnpack_int8_pte(
        model=model,
        calibration_records=_training_records(tmp_path),
        config=ExecuTorchINT8Config(
            artifact_path=tmp_path / "runtime-mismatch.pte",
            preprocessing=preprocessing,
            checkpoint_binding=binding,
        ),
        _bindings=export_bindings,
    )
    runtime_bindings, calls = _bindings(reported_threads=2)

    with pytest.raises(RuntimeError, match="requested 1, reported 2"):
        ExecuTorchINT8CrossingRuntime(
            artifact_path=artifact.artifact_path,
            preprocessing=preprocessing,
            checkpoint_binding=binding,
            cpu_threads=1,
            _bindings=runtime_bindings,
        )

    assert calls["thread_events"] == [("reset", 1), ("get", 2)]


@pytest.mark.skipif(
    os.environ.get("DEADLINEAI_RUN_EXECUTORCH_INT8_SMOKE") != "1",
    reason="set DEADLINEAI_RUN_EXECUTORCH_INT8_SMOKE=1 for real ExecuTorch/XNNPACK INT8 PT2E",
)
def test_real_executorch_xnnpack_int8_pt2e_smoke(tmp_path):
    if (
        importlib.util.find_spec("executorch") is None
        or importlib.util.find_spec("torchao") is None
    ):
        pytest.skip("ExecuTorch 1.3 and compatible torchao are not installed")

    class TinyCrossing(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, kernel_size=3, padding=1)
            self.relu = torch.nn.ReLU()
            self.pool = torch.nn.AdaptiveAvgPool2d((1, 1))
            self.head = torch.nn.Linear(4, 1)

        def forward(self, inputs):
            return self.head(self.pool(self.relu(self.conv(inputs))).flatten(1))

    preprocessing = PreprocessConfig(width=32, height=32)
    model = TinyCrossing()
    binding = checkpoint_binding(model, preprocessing)
    artifact = export_xnnpack_int8_pte(
        model=model,
        calibration_records=[
            _record(tmp_path, "real-train", index, index % 2) for index in range(4)
        ],
        config=ExecuTorchINT8Config(
            artifact_path=tmp_path / "tiny.int8.pte",
            preprocessing=preprocessing,
            checkpoint_binding=binding,
            max_calibration_samples=4,
        ),
    )

    assert artifact.artifact_size_bytes > 0
    assert artifact.graph_evidence.quantize_nodes > 0
    assert artifact.xnnpack_delegate_call_count > 0
