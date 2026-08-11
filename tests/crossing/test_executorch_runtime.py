import hashlib
import importlib.util
import json
import os
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from deadlineai.crossing.model import CrossingModelConfig, build_crossing_model
from deadlineai.crossing.preprocess import PreprocessConfig, preprocess_rgb
from deadlineai.crossing.runtime.executorch_runtime import (
    ExecuTorchCrossingRuntime,
    ExecuTorchUnavailableError,
    _ExecuTorchBindings,
    _load_bindings,
    export_xnnpack_pte,
)

from .runtime_test_helpers import checkpoint_binding


class MeanLogitModel(torch.nn.Module):
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return image.mean().reshape(1, 1)


def normalized_chw(frame: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(frame.transpose(2, 0, 1), dtype=np.float32) / 255.0


def _binding(model=None):
    return checkpoint_binding(
        model or MeanLogitModel(),
        PreprocessConfig(width=7, height=4),
    )


class _FakeNode:
    op = "call_function"

    def __init__(self, target):
        self.target = target


class _FakeEdgeProgram:
    def __init__(self, delegate_calls: int):
        self._nodes = [
            _FakeNode(f"torch.ops.higher_order.executorch_call_delegate_{index}")
            for index in range(delegate_calls)
        ]

    def exported_program(self):
        graph = SimpleNamespace(nodes=self._nodes)
        return SimpleNamespace(graph_module=SimpleNamespace(graph=graph))

    def to_executorch(self):
        return SimpleNamespace(buffer=b"xnnpack-pte-program")


class _FakeMethod:
    def execute(self, inputs):
        return [inputs[0].mean().reshape(1, 1)]


class _FakeProgram:
    def __init__(self):
        self.method_names = {"forward"}

    def load_method(self, name):
        assert name == "forward"
        return _FakeMethod()


class _FakeRuntime:
    def __init__(self, *, xnnpack_available: bool):
        self.backend_registry = SimpleNamespace(
            is_available=lambda name: name == "XnnpackBackend" and xnnpack_available
        )

    def load_program(self, path):
        assert path.is_file()
        return _FakeProgram()


def _bindings(
    *,
    delegate_calls: int = 1,
    xnnpack_available: bool = True,
    reported_threads: int | None = None,
):
    export_call = {"thread_events": []}
    thread_state = {"count": 6}

    def export(model, inputs, *, strict):
        export_call.update(model=model, inputs=inputs, strict=strict)
        return "exported-program"

    def lower(exported, *, partitioner, compile_config):
        assert exported == "exported-program"
        assert len(partitioner) == 1
        assert compile_config == "xnnpack-compile-config"
        return _FakeEdgeProgram(delegate_calls)

    def reset_threadpool(cpu_threads):
        export_call["thread_events"].append(("reset", cpu_threads))
        thread_state["count"] = cpu_threads

    def get_thread_count():
        effective = thread_state["count"] if reported_threads is None else reported_threads
        export_call["thread_events"].append(("get", effective))
        return effective

    def runtime_get():
        export_call["thread_events"].append(("runtime_get", thread_state["count"]))
        return _FakeRuntime(xnnpack_available=xnnpack_available)

    bindings = _ExecuTorchBindings(
        torch=torch,
        export=export,
        lower=lower,
        partitioner_factory=lambda: "xnnpack-partitioner",
        compile_config_factory=lambda: "xnnpack-compile-config",
        runtime_get=runtime_get,
        reset_threadpool=reset_threadpool,
        get_thread_count=get_thread_count,
        version="1.3.0-test",
    )
    return bindings, export_call


def test_missing_optional_dependency_has_targeted_no_fallback_error():
    if importlib.util.find_spec("executorch") is not None:
        pytest.skip("real ExecuTorch is installed in this environment")

    with pytest.raises(ExecuTorchUnavailableError, match="will not fall back"):
        _load_bindings()


def test_export_and_runtime_require_verified_xnnpack_and_return_raw_logit(tmp_path):
    bindings, export_call = _bindings(delegate_calls=2)
    artifact = tmp_path / "crossing.pte"
    model = MeanLogitModel()
    runtime = ExecuTorchCrossingRuntime(
        artifact_path=artifact,
        input_shape=(1, 3, 4, 7),
        preprocessor=normalized_chw,
        checkpoint_binding=_binding(model),
        cpu_threads=1,
        model=model,
        _bindings=bindings,
    )
    frame = np.full((4, 7, 3), 255, dtype=np.uint8)

    model_input = runtime.preprocess(frame)
    logit = runtime.infer(model_input)

    assert export_call["strict"] is True
    assert tuple(export_call["inputs"][0].shape) == (1, 3, 4, 7)
    assert logit == pytest.approx(1.0)
    assert runtime.metadata.backend == "executorch-xnnpack-cpu"
    assert runtime.metadata.precision == "fp32"
    assert runtime.metadata.cpu_threads == 1
    assert runtime.metadata.runtime_thread_count_source == (
        "executorch_preload_reset_getter_verified"
    )
    assert export_call["thread_events"] == [
        ("reset", 1),
        ("get", 1),
        ("runtime_get", 1),
    ]
    assert runtime.metadata.xnnpack_delegate_call_count == 2
    assert runtime.metadata.xnnpack_backend_registered is True
    assert runtime.metadata.artifact_sha256 == hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert runtime.metadata.artifact_size_bytes == artifact.stat().st_size
    assert runtime.metadata.conversion_ns > 0
    assert runtime.metadata.startup_ns >= runtime.metadata.conversion_ns
    assert runtime.metadata.to_dict()["xnnpack_delegate_call_count"] == 2


def test_zero_delegate_lowering_fails_before_artifact_is_saved(tmp_path):
    bindings, _ = _bindings(delegate_calls=0)
    artifact = tmp_path / "crossing.pte"
    model = MeanLogitModel()

    with pytest.raises(RuntimeError, match="zero executorch_call_delegate"):
        export_xnnpack_pte(
            model=model,
            artifact_path=artifact,
            input_shape=(1, 3, 4, 7),
            checkpoint_binding=_binding(model),
            _bindings=bindings,
        )

    assert not artifact.exists()
    assert not (tmp_path / "crossing.pte.delegation.json").exists()


def test_runtime_rejects_unregistered_xnnpack_instead_of_portable_fallback(tmp_path):
    bindings, _ = _bindings(xnnpack_available=False)
    model = MeanLogitModel()

    with pytest.raises(RuntimeError, match="refusing portable operator fallback"):
        ExecuTorchCrossingRuntime(
            artifact_path=tmp_path / "crossing.pte",
            input_shape=(1, 3, 4, 7),
            preprocessor=normalized_chw,
            checkpoint_binding=_binding(model),
            cpu_threads=1,
            model=model,
            _bindings=bindings,
        )


def test_delegation_manifest_is_required_and_bound_to_exact_artifact(tmp_path):
    bindings, _ = _bindings()
    artifact = tmp_path / "crossing.pte"
    model = MeanLogitModel()
    binding = _binding(model)
    export_xnnpack_pte(
        model=model,
        artifact_path=artifact,
        input_shape=(1, 3, 4, 7),
        checkpoint_binding=binding,
        _bindings=bindings,
    )
    manifest_path = tmp_path / "crossing.pte.delegation.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["xnnpack_delegate_call_count"] = 0
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(RuntimeError, match="zero XNNPACK delegate calls"):
        ExecuTorchCrossingRuntime(
            artifact_path=artifact,
            input_shape=(1, 3, 4, 7),
            preprocessor=normalized_chw,
            checkpoint_binding=binding,
            cpu_threads=1,
            _bindings=bindings,
        )

    manifest["xnnpack_delegate_call_count"] = 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    artifact.write_bytes(artifact.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="artifact bytes do not match"):
        ExecuTorchCrossingRuntime(
            artifact_path=artifact,
            input_shape=(1, 3, 4, 7),
            preprocessor=normalized_chw,
            checkpoint_binding=binding,
            cpu_threads=1,
            _bindings=bindings,
        )


def test_runtime_fails_before_loading_when_threadpool_getter_disagrees(tmp_path):
    bindings, evidence = _bindings(reported_threads=2)
    model = MeanLogitModel()

    with pytest.raises(RuntimeError, match="requested 1, reported 2"):
        ExecuTorchCrossingRuntime(
            artifact_path=tmp_path / "crossing.pte",
            input_shape=(1, 3, 4, 7),
            preprocessor=normalized_chw,
            checkpoint_binding=_binding(model),
            cpu_threads=1,
            model=model,
            _bindings=bindings,
        )

    assert evidence["thread_events"] == [("reset", 1), ("get", 2)]


def test_export_refuses_to_overwrite_pte_or_delegation_evidence(tmp_path):
    bindings, _ = _bindings()
    artifact = tmp_path / "crossing.pte"
    model = MeanLogitModel()
    binding = _binding(model)
    export_xnnpack_pte(
        model=model,
        artifact_path=artifact,
        input_shape=(1, 3, 4, 7),
        checkpoint_binding=binding,
        _bindings=bindings,
    )

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        export_xnnpack_pte(
            model=model,
            artifact_path=artifact,
            input_shape=(1, 3, 4, 7),
            checkpoint_binding=binding,
            _bindings=bindings,
        )


@pytest.mark.model_smoke
@pytest.mark.skipif(
    os.environ.get("DEADLINEAI_RUN_EXECUTORCH_SMOKE") != "1",
    reason="set DEADLINEAI_RUN_EXECUTORCH_SMOKE=1 for real ExecuTorch/XNNPACK export",
)
def test_real_executorch_xnnpack_smoke(tmp_path):
    pytest.importorskip("executorch")
    config = CrossingModelConfig(
        input_width=64,
        input_height=64,
        weights_id=None,
    )
    model = build_crossing_model(config, load_pretrained=False)
    preprocessing = PreprocessConfig(width=64, height=64)
    runtime = ExecuTorchCrossingRuntime(
        artifact_path=tmp_path / "crossing.pte",
        input_shape=(1, 3, 64, 64),
        preprocessor=partial(
            preprocess_rgb,
            config=preprocessing,
        ),
        checkpoint_binding=checkpoint_binding(model, preprocessing),
        cpu_threads=1,
        model=model,
    )

    logit = runtime.infer(runtime.preprocess(np.zeros((64, 64, 3), dtype=np.uint8)))

    assert np.isfinite(logit)
    assert runtime.metadata.xnnpack_delegate_call_count > 0
