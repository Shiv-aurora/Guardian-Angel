import hashlib
from dataclasses import replace

import pytest
import torch

from deadlineai.crossing.model import (
    CrossingCheckpointMetadata,
    CrossingModelConfig,
    LoadedCrossingCheckpoint,
)
from deadlineai.crossing.preprocess import PreprocessConfig
from deadlineai.crossing.runtime.binding import (
    CheckpointArtifactBinding,
    artifact_binding_sidecar_path,
    load_and_verify_artifact_binding,
    model_state_sha256,
    write_artifact_binding_sidecar,
)


def _loaded_checkpoint(model: torch.nn.Module) -> LoadedCrossingCheckpoint:
    preprocessing = PreprocessConfig(width=8, height=6)
    metadata = CrossingCheckpointMetadata(
        model=CrossingModelConfig(
            input_width=preprocessing.width,
            input_height=preprocessing.height,
            weights_id=None,
        ),
        preprocessing=preprocessing,
        alert_threshold=0.41,
        training_seed=7,
        selected_epoch=3,
        dataset_fingerprint_sha256="d" * 64,
        split_fingerprint_sha256="e" * 64,
    )
    return LoadedCrossingCheckpoint(
        model=model,
        metadata=metadata,
        artifact_sha256="a" * 64,
    )


def test_checkpoint_binding_captures_each_frozen_source_identity():
    model = torch.nn.Linear(3, 1)
    checkpoint = _loaded_checkpoint(model)

    binding = CheckpointArtifactBinding.from_checkpoint(checkpoint)

    assert binding.checkpoint_sha256 == checkpoint.artifact_sha256
    assert binding.checkpoint_metadata_sha256 == checkpoint.metadata.sha256()
    assert binding.model_config_sha256 == checkpoint.metadata.model.sha256()
    assert binding.model_state_sha256 == model_state_sha256(model)
    assert len(binding.preprocessing_config_sha256) == 64
    assert len(binding.sha256()) == 64


def test_bound_artifact_rejects_checkpoint_identity_and_byte_changes(tmp_path):
    binding = CheckpointArtifactBinding.from_checkpoint(_loaded_checkpoint(torch.nn.Linear(3, 1)))
    artifact = tmp_path / "runtime.bin"
    artifact.write_bytes(b"frozen-runtime-artifact")
    sidecar = write_artifact_binding_sidecar(artifact, binding)

    assert sidecar == artifact_binding_sidecar_path(artifact)
    assert load_and_verify_artifact_binding(artifact, binding) == binding
    with pytest.raises(ValueError, match="different checkpoint identity"):
        load_and_verify_artifact_binding(
            artifact,
            replace(binding, checkpoint_sha256="f" * 64),
        )

    artifact.write_bytes(b"tampered-runtime-artifact")
    with pytest.raises(ValueError, match="artifact bytes"):
        load_and_verify_artifact_binding(artifact, binding)


def test_checkpoint_model_state_binding_changes_with_one_parameter():
    model = torch.nn.Linear(3, 1)
    before = model_state_sha256(model)
    with torch.no_grad():
        model.weight[0, 0] += 1

    after = model_state_sha256(model)

    assert before != after
    assert hashlib.sha256(b"unrelated").hexdigest() not in {before, after}
