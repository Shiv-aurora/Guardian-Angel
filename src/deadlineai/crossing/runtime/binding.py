"""Cryptographic source identity for exported crossing runtime artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from deadlineai.crossing.model import LoadedCrossingCheckpoint

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_BINDING_SCHEMA = "deadlineai-crossing-checkpoint-artifact-binding-v1"
_ENVELOPE_SCHEMA = "deadlineai-crossing-runtime-artifact-envelope-v1"


def canonical_sha256(value: Mapping[str, Any]) -> str:
    """Hash one JSON mapping with a stable, finite canonical representation."""
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _hash_field(digest: Any, value: str | bytes) -> None:
    encoded = value if isinstance(value, bytes) else value.encode("utf-8")
    digest.update(len(encoded).to_bytes(8, "big"))
    digest.update(encoded)


def model_state_sha256(model: Any) -> str:
    """Hash ordered tensor names, types, shapes, and exact values."""
    import torch

    digest = hashlib.sha256()
    _hash_field(digest, "deadlineai-crossing-model-state-v1")
    for name, tensor in sorted(model.state_dict().items()):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"model state {name!r} is not a Tensor")
        value = tensor.detach().cpu().contiguous()
        _hash_field(digest, name)
        _hash_field(digest, str(value.dtype))
        _hash_field(digest, json.dumps(list(value.shape), separators=(",", ":")))
        _hash_field(digest, value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _file_identity(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest(), path.stat().st_size


@dataclass(frozen=True, slots=True)
class CheckpointArtifactBinding:
    """Exact checkpoint identities that every derived runtime artifact must preserve."""

    checkpoint_sha256: str
    checkpoint_metadata_sha256: str
    model_config_sha256: str
    model_state_sha256: str
    preprocessing_config_sha256: str
    schema: str = _BINDING_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != _BINDING_SCHEMA:
            raise ValueError("unsupported checkpoint artifact binding schema")
        for name in (
            "checkpoint_sha256",
            "checkpoint_metadata_sha256",
            "model_config_sha256",
            "model_state_sha256",
            "preprocessing_config_sha256",
        ):
            if _SHA256.fullmatch(getattr(self, name)) is None:
                raise ValueError(f"{name} must be a lowercase SHA-256 digest")

    @classmethod
    def from_checkpoint(cls, checkpoint: LoadedCrossingCheckpoint) -> CheckpointArtifactBinding:
        metadata = checkpoint.metadata
        return cls(
            checkpoint_sha256=checkpoint.artifact_sha256,
            checkpoint_metadata_sha256=metadata.sha256(),
            model_config_sha256=metadata.model.sha256(),
            model_state_sha256=model_state_sha256(checkpoint.model),
            preprocessing_config_sha256=canonical_sha256(asdict(metadata.preprocessing)),
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CheckpointArtifactBinding:
        try:
            return cls(
                schema=str(value["schema"]),
                checkpoint_sha256=str(value["checkpoint_sha256"]),
                checkpoint_metadata_sha256=str(value["checkpoint_metadata_sha256"]),
                model_config_sha256=str(value["model_config_sha256"]),
                model_state_sha256=str(value["model_state_sha256"]),
                preprocessing_config_sha256=str(value["preprocessing_config_sha256"]),
            )
        except KeyError as exc:
            raise ValueError("artifact binding is missing checkpoint identity fields") from exc

    def to_dict(self) -> dict[str, str]:
        return asdict(self)

    def sha256(self) -> str:
        return canonical_sha256(self.to_dict())

    def assert_model(self, model: Any) -> None:
        actual = model_state_sha256(model)
        if actual != self.model_state_sha256:
            raise ValueError("export model state does not match the checkpoint artifact binding")


def artifact_binding_sidecar_path(path: str | Path) -> Path:
    artifact = Path(path).expanduser().resolve()
    return Path(f"{artifact}.binding.json")


def make_artifact_envelope(
    *,
    artifact_sha256: str,
    artifact_size_bytes: int,
    binding: CheckpointArtifactBinding,
) -> dict[str, Any]:
    if _SHA256.fullmatch(artifact_sha256) is None:
        raise ValueError("artifact_sha256 must be a lowercase SHA-256 digest")
    if isinstance(artifact_size_bytes, bool) or artifact_size_bytes < 1:
        raise ValueError("artifact_size_bytes must be positive")
    return {
        "schema": _ENVELOPE_SCHEMA,
        "artifact_sha256": artifact_sha256,
        "artifact_size_bytes": artifact_size_bytes,
        "checkpoint_binding": binding.to_dict(),
        "checkpoint_binding_sha256": binding.sha256(),
    }


def verify_artifact_envelope(
    envelope: Mapping[str, Any],
    *,
    artifact_path: str | Path,
    expected_binding: CheckpointArtifactBinding,
) -> CheckpointArtifactBinding:
    artifact = Path(artifact_path).expanduser().resolve()
    if envelope.get("schema") != _ENVELOPE_SCHEMA:
        raise ValueError("unsupported runtime artifact binding envelope")
    raw_binding = envelope.get("checkpoint_binding")
    if not isinstance(raw_binding, Mapping):
        raise ValueError("runtime artifact binding envelope is missing checkpoint identity")
    observed = CheckpointArtifactBinding.from_dict(raw_binding)
    if envelope.get("checkpoint_binding_sha256") != observed.sha256():
        raise ValueError("runtime artifact checkpoint binding SHA-256 mismatch")
    if observed != expected_binding:
        raise ValueError("runtime artifact was exported from a different checkpoint identity")
    artifact_sha256, artifact_size = _file_identity(artifact)
    if (
        envelope.get("artifact_sha256") != artifact_sha256
        or envelope.get("artifact_size_bytes") != artifact_size
    ):
        raise ValueError("runtime artifact bytes do not match their checkpoint binding")
    return observed


def write_artifact_binding_sidecar(
    artifact_path: str | Path,
    binding: CheckpointArtifactBinding,
    *,
    overwrite: bool = False,
) -> Path:
    artifact = Path(artifact_path).expanduser().resolve()
    artifact_sha256, artifact_size = _file_identity(artifact)
    payload = (
        json.dumps(
            make_artifact_envelope(
                artifact_sha256=artifact_sha256,
                artifact_size_bytes=artifact_size,
                binding=binding,
            ),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    sidecar = artifact_binding_sidecar_path(artifact)
    if sidecar.exists():
        if sidecar.read_bytes() == payload:
            return sidecar
        if not overwrite:
            raise FileExistsError(f"refusing to overwrite runtime artifact binding: {sidecar}")
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{sidecar.name}.", suffix=".tmp", dir=sidecar.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(handle, "wb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, sidecar)
    finally:
        temporary.unlink(missing_ok=True)
    return sidecar


def load_and_verify_artifact_binding(
    artifact_path: str | Path,
    expected_binding: CheckpointArtifactBinding,
) -> CheckpointArtifactBinding:
    sidecar = artifact_binding_sidecar_path(artifact_path)
    try:
        value = json.loads(sidecar.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"runtime artifact binding does not exist: {sidecar}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid runtime artifact binding JSON: {sidecar}") from exc
    if not isinstance(value, Mapping):
        raise ValueError("runtime artifact binding must contain a JSON object")
    return verify_artifact_envelope(
        value,
        artifact_path=artifact_path,
        expected_binding=expected_binding,
    )
