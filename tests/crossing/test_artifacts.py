import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

import deadlineai.crossing.artifacts as artifact_module
from deadlineai.crossing.artifacts import (
    CrossingINT8ArtifactBuildConfig,
    build_crossing_int8_artifact,
)
from deadlineai.crossing.data import (
    CrossingDataError,
    CrossingFrameRecord,
    SourceCategory,
    SplitName,
)
from deadlineai.crossing.model import (
    CrossingCheckpointMetadata,
    CrossingModelConfig,
    LoadedCrossingCheckpoint,
)
from deadlineai.crossing.preprocess import PreprocessConfig
from deadlineai.crossing.runtime.binding import (
    CheckpointArtifactBinding,
    write_artifact_binding_sidecar,
)


def _fingerprint():
    return {
        "algorithm": "sha256",
        "dataset_identifier": "crossing-v1",
        "digest": "d" * 64,
        "manifest_sha256": "1" * 64,
        "split_sha256": "e" * 64,
        "frames_sha256": "2" * 64,
        "sequence_count": 3,
        "frame_count": 3,
        "frame_bytes": 30,
    }


def _loaded(checkpoint_path):
    preprocessing = PreprocessConfig(width=8, height=6)
    metadata = CrossingCheckpointMetadata(
        model=CrossingModelConfig(
            input_width=8,
            input_height=6,
            weights_id=None,
        ),
        preprocessing=preprocessing,
        alert_threshold=0.5,
        training_seed=1,
        selected_epoch=2,
        dataset_fingerprint_sha256="d" * 64,
        split_fingerprint_sha256="e" * 64,
    )
    return LoadedCrossingCheckpoint(
        model=torch.nn.Linear(1, 1),
        metadata=metadata,
        artifact_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
    )


def _record(tmp_path, split=SplitName.TRAIN):
    path = tmp_path / f"{split.value}.jpg"
    path.write_bytes(b"fixture-only")
    return CrossingFrameRecord(
        sequence_id=f"{split.value}-sequence",
        frame_index=0,
        label=1,
        path=path,
        source_category=SourceCategory.STANDARD,
        split=split,
    )


def _patch_preflight(monkeypatch, tmp_path, records):
    checkpoint_path = tmp_path / "best.pt"
    checkpoint_path.write_bytes(b"frozen-checkpoint")
    loaded = _loaded(checkpoint_path)
    report = object()
    calls = {"fingerprints": 0, "requested_splits": []}

    monkeypatch.setattr(
        artifact_module,
        "validate_crossing_dataset",
        lambda manifest, split, *, decode_images: report,
    )

    def fingerprint(value):
        assert value is report
        calls["fingerprints"] += 1
        return _fingerprint()

    def iterate(value, *, splits):
        assert value is report
        calls["requested_splits"].append(tuple(splits))
        return iter(records)

    monkeypatch.setattr(artifact_module, "compute_crossing_fingerprint", fingerprint)
    monkeypatch.setattr(artifact_module, "iter_frame_records", iterate)
    monkeypatch.setattr(
        artifact_module,
        "enforce_crossing_protocol_identity",
        lambda value, fingerprint, protocol: {"verified": True},
    )
    monkeypatch.setattr(
        artifact_module,
        "load_crossing_checkpoint",
        lambda path, *, device: loaded,
    )
    return checkpoint_path, loaded, calls


def test_ort_artifact_build_uses_train_only_and_publishes_bound_evidence(tmp_path, monkeypatch):
    records = [_record(tmp_path)]
    checkpoint, loaded, calls = _patch_preflight(monkeypatch, tmp_path, records)
    source = tmp_path / "source.fp32.onnx"
    source.write_bytes(b"bound-fp32-onnx")
    binding = CheckpointArtifactBinding.from_checkpoint(loaded)
    write_artifact_binding_sidecar(source, binding)
    captured = {}

    def fake_quantize(config, selected):
        captured["config"] = config
        captured["records"] = tuple(selected)
        config.output_directory.mkdir()
        model = config.output_directory / "model.int8.qdq.onnx"
        metadata = config.output_directory / "quantization.json"
        model.write_bytes(b"static-int8-model")
        metadata.write_text('{"technique":"test-static-int8"}\n', encoding="utf-8")
        return SimpleNamespace(model_path=model, metadata_path=metadata)

    monkeypatch.setattr(artifact_module, "quantize_onnx_static_int8", fake_quantize)
    output = tmp_path / "ort-int8"
    result = build_crossing_int8_artifact(
        CrossingINT8ArtifactBuildConfig(
            manifest=tmp_path / "manifest.json",
            split=tmp_path / "split.json",
            checkpoint=checkpoint,
            output=output,
            backend="onnxruntime-int8",
            source_onnx=source,
            max_calibration_samples=1,
        )
    )

    assert calls["requested_splits"] == [(SplitName.TRAIN,)]
    assert calls["fingerprints"] == 2
    assert captured["records"] == tuple(records)
    assert captured["config"].checkpoint_binding == binding
    assert result.artifact_path.read_bytes() == b"static-int8-model"
    evidence = json.loads(result.build_evidence_path.read_text(encoding="utf-8"))
    assert evidence["calibration"]["required_split"] == "train"
    assert evidence["calibration"]["validation_or_test_records_allowed"] is False
    assert evidence["pinned_protocol_identity"] == {"verified": True}
    assert evidence["checkpoint"]["binding_sha256"] == binding.sha256()
    assert evidence["source_onnx"]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert not list(tmp_path.glob(".ort-int8.build-*"))


def test_executorch_artifact_build_uses_checkpoint_model_and_atomic_bundle(tmp_path, monkeypatch):
    records = [_record(tmp_path)]
    checkpoint, loaded, _ = _patch_preflight(monkeypatch, tmp_path, records)
    captured = {}

    def fake_export(*, model, calibration_records, config):
        captured["model"] = model
        captured["records"] = tuple(calibration_records)
        captured["config"] = config
        config.artifact_path.write_bytes(b"xnnpack-int8-pte")
        sidecar = config.artifact_path.with_name(f"{config.artifact_path.name}.int8.json")
        sidecar.write_text('{"technique":"test-pt2e-int8"}\n', encoding="utf-8")
        return SimpleNamespace(sidecar_path=sidecar)

    monkeypatch.setattr(artifact_module, "export_xnnpack_int8_pte", fake_export)
    output = tmp_path / "executorch-int8"
    result = build_crossing_int8_artifact(
        CrossingINT8ArtifactBuildConfig(
            manifest=tmp_path / "manifest.json",
            split=tmp_path / "split.json",
            checkpoint=checkpoint,
            output=output,
            backend="executorch-xnnpack-int8",
            max_calibration_samples=1,
        )
    )

    assert captured["model"] is loaded.model
    assert captured["records"] == tuple(records)
    assert captured["config"].checkpoint_binding == CheckpointArtifactBinding.from_checkpoint(
        loaded
    )
    assert result.artifact_path.name == "model.int8.pte"
    assert result.metadata_path.name == "model.int8.pte.int8.json"
    assert result.output_directory == output.resolve()


def test_artifact_build_rejects_non_train_records_without_creating_output(tmp_path, monkeypatch):
    checkpoint, _, _ = _patch_preflight(
        monkeypatch,
        tmp_path,
        [_record(tmp_path, SplitName.VALIDATION)],
    )
    output = tmp_path / "must-not-exist"

    with pytest.raises(CrossingDataError, match="escaped the TRAIN split"):
        build_crossing_int8_artifact(
            CrossingINT8ArtifactBuildConfig(
                manifest=tmp_path / "manifest.json",
                split=tmp_path / "split.json",
                checkpoint=checkpoint,
                output=output,
                backend="executorch-xnnpack-int8",
            )
        )

    assert not output.exists()


def test_artifact_build_config_requires_backend_specific_inputs(tmp_path):
    common = {
        "manifest": tmp_path / "manifest.json",
        "split": tmp_path / "split.json",
        "checkpoint": tmp_path / "best.pt",
        "output": tmp_path / "output",
    }
    with pytest.raises(ValueError, match="requires --source-onnx"):
        CrossingINT8ArtifactBuildConfig(backend="onnxruntime-int8", **common)
    with pytest.raises(ValueError, match="valid only"):
        CrossingINT8ArtifactBuildConfig(
            backend="executorch-xnnpack-int8",
            source_onnx=tmp_path / "source.onnx",
            **common,
        )
    with pytest.raises(ValueError, match="between 1 and 4096"):
        CrossingINT8ArtifactBuildConfig(
            backend="executorch-xnnpack-int8",
            max_calibration_samples=4097,
            **common,
        )
