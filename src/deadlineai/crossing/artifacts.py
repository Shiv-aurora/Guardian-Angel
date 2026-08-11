"""Reproducible TRAIN-only builders for verified crossing INT8 runtime artifacts."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from deadlineai.crossing.data import (
    CANONICAL_CROSSING_V1_PROTOCOL,
    CrossingDataError,
    CrossingProtocolIdentity,
    SplitName,
    compute_crossing_fingerprint,
    enforce_crossing_protocol_identity,
    iter_frame_records,
    validate_crossing_dataset,
)
from deadlineai.crossing.executorch_quantization import (
    ExecuTorchINT8Config,
    export_xnnpack_int8_pte,
)
from deadlineai.crossing.model import load_crossing_checkpoint, sha256_file
from deadlineai.crossing.quantization import (
    QUANTIZATION_METADATA_FILENAME,
    QUANTIZED_MODEL_FILENAME,
    StaticINT8QuantizationConfig,
    quantize_onnx_static_int8,
)
from deadlineai.crossing.runtime.base import artifact_identity
from deadlineai.crossing.runtime.binding import (
    CheckpointArtifactBinding,
    load_and_verify_artifact_binding,
)
from deadlineai.evidence import write_json

CrossingINT8Backend = Literal["onnxruntime-int8", "executorch-xnnpack-int8"]
EXECUTORCH_INT8_MODEL_FILENAME = "model.int8.pte"
ARTIFACT_BUILD_EVIDENCE_FILENAME = "build.json"


@dataclass(frozen=True, slots=True)
class CrossingINT8ArtifactBuildConfig:
    """Inputs and bounded calibration controls for one immutable INT8 bundle."""

    manifest: Path
    split: Path
    checkpoint: Path
    output: Path
    backend: CrossingINT8Backend
    source_onnx: Path | None = None
    max_calibration_samples: int = 128
    calibration_stride: int = 1
    per_channel: bool = True
    protocol_identity: CrossingProtocolIdentity | None = CANONICAL_CROSSING_V1_PROTOCOL

    def __post_init__(self) -> None:
        for name in ("manifest", "split", "checkpoint", "output"):
            value = getattr(self, name)
            if not isinstance(value, Path):
                object.__setattr__(self, name, Path(value))
        if self.source_onnx is not None and not isinstance(self.source_onnx, Path):
            object.__setattr__(self, "source_onnx", Path(self.source_onnx))
        if self.backend not in {"onnxruntime-int8", "executorch-xnnpack-int8"}:
            raise ValueError(f"unsupported INT8 artifact backend: {self.backend}")
        if self.backend == "onnxruntime-int8" and self.source_onnx is None:
            raise ValueError("onnxruntime-int8 artifact building requires --source-onnx")
        if self.backend == "executorch-xnnpack-int8" and self.source_onnx is not None:
            raise ValueError("--source-onnx is valid only for onnxruntime-int8")
        for name, value in (
            ("max_calibration_samples", self.max_calibration_samples),
            ("calibration_stride", self.calibration_stride),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 4096:
                raise ValueError(f"{name} must be an integer between 1 and 4096")
        if not isinstance(self.per_channel, bool):
            raise TypeError("per_channel must be a boolean")
        if self.protocol_identity is not None and not isinstance(
            self.protocol_identity, CrossingProtocolIdentity
        ):
            raise TypeError("protocol_identity must be a CrossingProtocolIdentity or None")


@dataclass(frozen=True, slots=True)
class CrossingINT8ArtifactBuildResult:
    output_directory: Path
    artifact_path: Path
    metadata_path: Path
    build_evidence_path: Path
    artifact_sha256: str
    artifact_size_bytes: int
    build_evidence_sha256: str
    dataset_fingerprint_sha256: str
    checkpoint_binding_sha256: str
    backend: CrossingINT8Backend


def _path_exists(path: Path) -> bool:
    return os.path.lexists(path)


def _validate_checkpoint_fingerprints(
    metadata: Any,
    dataset_fingerprint: Mapping[str, Any],
) -> None:
    expected_dataset = metadata.dataset_fingerprint_sha256
    expected_split = metadata.split_fingerprint_sha256
    if expected_dataset is None:
        raise ValueError("checkpoint metadata is missing the dataset fingerprint")
    if expected_split is None:
        raise ValueError("checkpoint metadata is missing the split fingerprint")
    if expected_dataset != dataset_fingerprint["digest"]:
        raise ValueError("checkpoint dataset fingerprint does not match the supplied dataset")
    if expected_split != dataset_fingerprint["split_sha256"]:
        raise ValueError("checkpoint split fingerprint does not match the supplied split")


def _sha256_json_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_build_evidence(
    path: Path,
    *,
    config: CrossingINT8ArtifactBuildConfig,
    dataset_fingerprint: Mapping[str, Any],
    pinned_protocol: Mapping[str, Any] | None,
    checkpoint_path: Path,
    checkpoint_binding: CheckpointArtifactBinding,
    training_record_count: int,
    artifact_path: Path,
    metadata_path: Path,
    source_onnx: Path | None,
) -> None:
    artifact_sha256, artifact_size = artifact_identity(path=artifact_path)
    assert artifact_sha256 is not None and artifact_size is not None
    source_identity = None
    if source_onnx is not None:
        source_sha256, source_size = artifact_identity(path=source_onnx)
        source_identity = {
            "path": str(source_onnx),
            "sha256": source_sha256,
            "size_bytes": source_size,
            "precision": "fp32",
        }
    write_json(
        path,
        {
            "schema_version": 1,
            "purpose": "crossing_train_only_int8_runtime_artifact_build",
            "backend": config.backend,
            "precision": "int8",
            "claim_scope": (
                "artifact construction evidence only; no latency, quality, Arm-kernel, or "
                "optimization-performance claim"
            ),
            "dataset_fingerprint": dict(dataset_fingerprint),
            "pinned_protocol_identity": (
                dict(pinned_protocol) if pinned_protocol is not None else None
            ),
            "checkpoint": {
                "path": str(checkpoint_path),
                "sha256": checkpoint_binding.checkpoint_sha256,
                "binding": checkpoint_binding.to_dict(),
                "binding_sha256": checkpoint_binding.sha256(),
            },
            "calibration": {
                "required_split": SplitName.TRAIN.value,
                "available_train_record_count": training_record_count,
                "max_samples": config.max_calibration_samples,
                "within_stratum_stride": config.calibration_stride,
                "per_channel_weights": config.per_channel,
                "validation_or_test_records_allowed": False,
            },
            "source_onnx": source_identity,
            "artifact": {
                "filename": artifact_path.name,
                "sha256": artifact_sha256,
                "size_bytes": artifact_size,
                "metadata_filename": metadata_path.name,
                "metadata_sha256": _sha256_json_file(metadata_path),
            },
        },
    )


def build_crossing_int8_artifact(
    config: CrossingINT8ArtifactBuildConfig,
) -> CrossingINT8ArtifactBuildResult:
    """Build one bound INT8 bundle using only TRAIN records for calibration.

    Canonical full-dataset fingerprinting hashes every split for integrity, but validation and
    TEST frames are never selected, decoded, or passed to a model by this builder.
    """
    destination = config.output.expanduser().resolve()
    if _path_exists(destination):
        raise FileExistsError(f"refusing to overwrite INT8 artifact bundle: {destination}")

    report = validate_crossing_dataset(config.manifest, config.split, decode_images=False)
    dataset_fingerprint = compute_crossing_fingerprint(report)
    pinned_protocol = (
        enforce_crossing_protocol_identity(report, dataset_fingerprint, config.protocol_identity)
        if config.protocol_identity is not None
        else None
    )
    training_records = tuple(iter_frame_records(report, splits=[SplitName.TRAIN]))
    if not training_records:
        raise CrossingDataError("TRAIN split contains no calibration frames")
    if any(record.split is not SplitName.TRAIN for record in training_records):
        raise CrossingDataError("artifact calibration record selection escaped the TRAIN split")

    checkpoint_path = config.checkpoint.expanduser().resolve()
    checkpoint_sha256 = sha256_file(checkpoint_path)
    loaded = load_crossing_checkpoint(checkpoint_path, device="cpu")
    if loaded.artifact_sha256 != checkpoint_sha256:
        raise ValueError("loaded checkpoint SHA-256 does not match the checkpoint file")
    _validate_checkpoint_fingerprints(loaded.metadata, dataset_fingerprint)
    binding = CheckpointArtifactBinding.from_checkpoint(loaded)
    if binding.checkpoint_sha256 != checkpoint_sha256:
        raise ValueError("checkpoint binding does not match the supplied checkpoint")

    source_onnx = (
        config.source_onnx.expanduser().resolve() if config.source_onnx is not None else None
    )
    if source_onnx is not None:
        if not source_onnx.is_file():
            raise FileNotFoundError(f"source FP32 ONNX artifact does not exist: {source_onnx}")
        load_and_verify_artifact_binding(source_onnx, binding)

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.build-", dir=destination.parent)
    )
    bundle = staging_root / "bundle"
    try:
        if config.backend == "onnxruntime-int8":
            assert source_onnx is not None
            built = quantize_onnx_static_int8(
                StaticINT8QuantizationConfig(
                    source_model=source_onnx,
                    output_directory=bundle,
                    preprocessing=loaded.metadata.preprocessing,
                    checkpoint_binding=binding,
                    model_name=loaded.metadata.model.architecture,
                    max_calibration_samples=config.max_calibration_samples,
                    calibration_stride=config.calibration_stride,
                    per_channel=config.per_channel,
                ),
                training_records,
            )
            staged_artifact = built.model_path
            staged_metadata = built.metadata_path
            expected_artifact_name = QUANTIZED_MODEL_FILENAME
            expected_metadata_name = QUANTIZATION_METADATA_FILENAME
        else:
            bundle.mkdir()
            staged_artifact = bundle / EXECUTORCH_INT8_MODEL_FILENAME
            built = export_xnnpack_int8_pte(
                model=loaded.model,
                calibration_records=training_records,
                config=ExecuTorchINT8Config(
                    artifact_path=staged_artifact,
                    preprocessing=loaded.metadata.preprocessing,
                    checkpoint_binding=binding,
                    model_name=loaded.metadata.model.architecture,
                    max_calibration_samples=config.max_calibration_samples,
                    calibration_stride=config.calibration_stride,
                    per_channel=config.per_channel,
                ),
            )
            staged_metadata = built.sidecar_path
            expected_artifact_name = EXECUTORCH_INT8_MODEL_FILENAME
            expected_metadata_name = staged_metadata.name

        if staged_artifact.name != expected_artifact_name:
            raise RuntimeError("INT8 builder returned an unexpected artifact filename")
        if staged_metadata.name != expected_metadata_name:
            raise RuntimeError("INT8 builder returned an unexpected metadata filename")
        binding.assert_model(loaded.model)
        if sha256_file(checkpoint_path) != checkpoint_sha256:
            raise CrossingDataError("checkpoint changed during INT8 artifact construction")
        if compute_crossing_fingerprint(report) != dataset_fingerprint:
            raise CrossingDataError("dataset changed during INT8 artifact construction")

        build_evidence = bundle / ARTIFACT_BUILD_EVIDENCE_FILENAME
        _write_build_evidence(
            build_evidence,
            config=config,
            dataset_fingerprint=dataset_fingerprint,
            pinned_protocol=pinned_protocol,
            checkpoint_path=checkpoint_path,
            checkpoint_binding=binding,
            training_record_count=len(training_records),
            artifact_path=staged_artifact,
            metadata_path=staged_metadata,
            source_onnx=source_onnx,
        )
        if _path_exists(destination):
            raise FileExistsError(f"refusing to overwrite INT8 artifact bundle: {destination}")
        bundle.rename(destination)

        artifact_path = destination / expected_artifact_name
        metadata_path = destination / expected_metadata_name
        build_evidence_path = destination / ARTIFACT_BUILD_EVIDENCE_FILENAME
        artifact_sha256, artifact_size = artifact_identity(path=artifact_path)
        assert artifact_sha256 is not None and artifact_size is not None
        return CrossingINT8ArtifactBuildResult(
            output_directory=destination,
            artifact_path=artifact_path,
            metadata_path=metadata_path,
            build_evidence_path=build_evidence_path,
            artifact_sha256=artifact_sha256,
            artifact_size_bytes=artifact_size,
            build_evidence_sha256=_sha256_json_file(build_evidence_path),
            dataset_fingerprint_sha256=str(dataset_fingerprint["digest"]),
            checkpoint_binding_sha256=binding.sha256(),
            backend=config.backend,
        )
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)
