from dataclasses import asdict
from pathlib import Path
from typing import Any

from deadlineai.crossing.preprocess import PreprocessConfig
from deadlineai.crossing.runtime.binding import (
    CheckpointArtifactBinding,
    canonical_sha256,
    model_state_sha256,
    write_artifact_binding_sidecar,
)


def checkpoint_binding(
    model: Any,
    preprocessing: PreprocessConfig,
    *,
    checkpoint_sha256: str = "a" * 64,
) -> CheckpointArtifactBinding:
    return CheckpointArtifactBinding(
        checkpoint_sha256=checkpoint_sha256,
        checkpoint_metadata_sha256="b" * 64,
        model_config_sha256="c" * 64,
        model_state_sha256=model_state_sha256(model),
        preprocessing_config_sha256=canonical_sha256(asdict(preprocessing)),
    )


def write_bound_artifact(
    path: Path,
    payload: bytes,
    binding: CheckpointArtifactBinding,
) -> Path:
    path.write_bytes(payload)
    write_artifact_binding_sidecar(path, binding)
    return path
