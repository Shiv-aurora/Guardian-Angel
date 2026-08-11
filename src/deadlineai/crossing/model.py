"""Compact MobileNetV3 crossing classifier and auditable checkpoints."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from deadlineai.crossing.preprocess import PreprocessConfig

MOBILENET_V3_SMALL_ARCHITECTURE = "mobilenet_v3_small"
IMAGENET_WEIGHTS_ID = "MobileNet_V3_Small_Weights.IMAGENET1K_V1"
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class CrossingModelConfig:
    """Architecture choices required to reconstruct the one-logit classifier."""

    architecture: str = MOBILENET_V3_SMALL_ARCHITECTURE
    input_width: int = 320
    input_height: int = 128
    weights_id: str | None = IMAGENET_WEIGHTS_ID
    output_logits: int = 1
    initialization_seed: int = 0

    def __post_init__(self) -> None:
        if self.architecture != MOBILENET_V3_SMALL_ARCHITECTURE:
            raise ValueError(f"unsupported architecture: {self.architecture}")
        for name, value in (("input_width", self.input_width), ("input_height", self.input_height)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.weights_id not in {None, IMAGENET_WEIGHTS_ID}:
            raise ValueError(f"unsupported weights_id: {self.weights_id}")
        if self.output_logits != 1:
            raise ValueError("crossing classifier must produce exactly one logit")
        if (
            isinstance(self.initialization_seed, bool)
            or not isinstance(self.initialization_seed, int)
            or self.initialization_seed < 0
        ):
            raise ValueError("initialization_seed must be a nonnegative integer")

    def canonical_dict(self) -> dict[str, Any]:
        return asdict(self)

    def sha256(self) -> str:
        return _canonical_sha256(self.canonical_dict())


@dataclass(frozen=True, slots=True)
class CrossingCheckpointMetadata:
    """Frozen model, input, and decision identity stored beside CPU tensors."""

    model: CrossingModelConfig
    preprocessing: PreprocessConfig
    alert_threshold: float
    training_seed: int
    selected_epoch: int
    dataset_fingerprint_sha256: str | None = None
    split_fingerprint_sha256: str | None = None
    threshold_selection: str = "selected on validation data"
    schema_version: int = 1

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("checkpoint metadata schema_version must be 1")
        if not 0.0 <= self.alert_threshold <= 1.0:
            raise ValueError("alert_threshold must be between 0 and 1")
        for name, value in (
            ("training_seed", self.training_seed),
            ("selected_epoch", self.selected_epoch),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name, value in (
            ("dataset_fingerprint_sha256", self.dataset_fingerprint_sha256),
            ("split_fingerprint_sha256", self.split_fingerprint_sha256),
        ):
            if value is not None and _SHA256_PATTERN.fullmatch(value) is None:
                raise ValueError(f"{name} must be a lowercase SHA-256 digest when provided")
        if not isinstance(self.threshold_selection, str) or not self.threshold_selection.strip():
            raise ValueError("threshold_selection must be a nonempty string")
        if (
            self.preprocessing.width != self.model.input_width
            or self.preprocessing.height != self.model.input_height
        ):
            raise ValueError("model and preprocessing input dimensions must match")

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model": self.model.canonical_dict(),
            "preprocessing": asdict(self.preprocessing),
            "alert_threshold": self.alert_threshold,
            "training_seed": self.training_seed,
            "selected_epoch": self.selected_epoch,
            "dataset_fingerprint_sha256": self.dataset_fingerprint_sha256,
            "split_fingerprint_sha256": self.split_fingerprint_sha256,
            "threshold_selection": self.threshold_selection,
        }

    def sha256(self) -> str:
        return _canonical_sha256(self.canonical_dict())

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> CrossingCheckpointMetadata:
        try:
            model = CrossingModelConfig(**value["model"])
            preprocessing = PreprocessConfig(**value["preprocessing"])
            return cls(
                model=model,
                preprocessing=preprocessing,
                alert_threshold=value["alert_threshold"],
                training_seed=value["training_seed"],
                selected_epoch=value["selected_epoch"],
                dataset_fingerprint_sha256=value.get("dataset_fingerprint_sha256"),
                split_fingerprint_sha256=value.get("split_fingerprint_sha256"),
                threshold_selection=value["threshold_selection"],
                schema_version=value["schema_version"],
            )
        except (KeyError, TypeError) as exc:
            raise ValueError("invalid crossing checkpoint metadata") from exc


@dataclass(frozen=True, slots=True)
class LoadedCrossingCheckpoint:
    model: Any
    metadata: CrossingCheckpointMetadata
    artifact_sha256: str


def _canonical_sha256(value: dict[str, Any]) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_device(device: str):
    """Resolve only an explicitly selected CPU or MPS training device."""
    import torch

    if device == "cpu":
        return torch.device("cpu")
    if device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was explicitly requested but is not available")
        return torch.device("mps")
    raise ValueError("device must be explicitly set to 'cpu' or 'mps'")


def build_crossing_model(
    config: CrossingModelConfig | None = None,
    *,
    device: str = "cpu",
    load_pretrained: bool = True,
):
    """Build MobileNetV3 Small with a deterministic one-logit classification head.

    ``load_pretrained=False`` is used for offline tests and checkpoint restoration. The default
    resolves the frozen official ImageNet weights and may populate torchvision's local cache.
    """
    import torch
    from torch import nn
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    selected = config or CrossingModelConfig()
    selected_device = resolve_device(device)
    weights = None
    if load_pretrained and selected.weights_id is not None:
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1

    # Keep head initialization reproducible without permanently replacing the caller's CPU RNG.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(selected.initialization_seed)
        model = mobilenet_v3_small(weights=weights)
        final_layer = model.classifier[-1]
        if not isinstance(final_layer, nn.Linear):
            raise RuntimeError("unexpected torchvision MobileNetV3 classifier structure")
        model.classifier[-1] = nn.Linear(final_layer.in_features, selected.output_logits)
    return model.to(selected_device)


def save_crossing_checkpoint(
    path: str | Path,
    model: Any,
    metadata: CrossingCheckpointMetadata,
    *,
    overwrite: bool = False,
) -> str:
    """Atomically save CPU state tensors plus canonical metadata and return artifact SHA-256."""
    import torch

    destination = Path(path).expanduser().resolve()
    if destination.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite crossing checkpoint: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    state_dict = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    payload = {
        "schema_version": 1,
        "metadata": metadata.canonical_dict(),
        "metadata_sha256": metadata.sha256(),
        "state_dict": state_dict,
    }
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return sha256_file(destination)


def load_crossing_checkpoint(
    path: str | Path,
    *,
    device: str = "cpu",
) -> LoadedCrossingCheckpoint:
    """Restore a checkpoint through CPU memory, moving it only when MPS is explicit."""
    import torch

    source = Path(path).expanduser().resolve()
    try:
        payload = torch.load(source, map_location="cpu", weights_only=True)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"crossing checkpoint does not exist: {source}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("unsupported crossing checkpoint payload")
    raw_metadata = payload.get("metadata")
    state_dict = payload.get("state_dict")
    if not isinstance(raw_metadata, dict) or not isinstance(state_dict, dict):
        raise ValueError("crossing checkpoint is missing metadata or state_dict")
    metadata = CrossingCheckpointMetadata.from_dict(raw_metadata)
    if payload.get("metadata_sha256") != metadata.sha256():
        raise ValueError("crossing checkpoint metadata SHA-256 mismatch")
    model = build_crossing_model(metadata.model, device="cpu", load_pretrained=False)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    selected_device = resolve_device(device)
    if selected_device.type != "cpu":
        model.to(selected_device)
    return LoadedCrossingCheckpoint(
        model=model,
        metadata=metadata,
        artifact_sha256=sha256_file(source),
    )
