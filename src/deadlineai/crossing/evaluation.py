"""One-time, held-out TEST evaluation for the frozen crossing classifier."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from deadlineai.crossing.data import (
    CANONICAL_CROSSING_V1_PROTOCOL,
    CrossingDataError,
    CrossingFrameRecord,
    CrossingProtocolIdentity,
    CrossingValidationReport,
    SourceCategory,
    SplitName,
    compute_crossing_fingerprint,
    enforce_crossing_protocol_identity,
    iter_frame_records,
)
from deadlineai.crossing.metrics import ScoredFrame, event_metrics, frame_metrics, quality_summary
from deadlineai.crossing.model import (
    CrossingCheckpointMetadata,
    load_crossing_checkpoint,
    sha256_file,
)
from deadlineai.crossing.training import score_frame_records
from deadlineai.environment import collect_environment
from deadlineai.evidence import write_json, write_jsonl, write_summary_csv

_FINGERPRINT_FIELDS = (
    "algorithm",
    "dataset_identifier",
    "digest",
    "manifest_sha256",
    "split_sha256",
    "frames_sha256",
    "sequence_count",
    "frame_count",
    "frame_bytes",
)


@dataclass(frozen=True, slots=True)
class FrozenTestEvaluationConfig:
    """Controls that cannot select a model, architecture, or decision threshold."""

    checkpoint: Path
    output: Path
    receipt_directory: Path | None = None
    batch_size: int = 64
    num_workers: int = 0
    bug_recheck: bool = False
    bug_recheck_reason: str | None = None
    protocol_identity: CrossingProtocolIdentity | None = CANONICAL_CROSSING_V1_PROTOCOL

    def __post_init__(self) -> None:
        for name in ("checkpoint", "output"):
            value = getattr(self, name)
            if not isinstance(value, Path):
                object.__setattr__(self, name, Path(value))
        if self.receipt_directory is not None and not isinstance(self.receipt_directory, Path):
            object.__setattr__(self, "receipt_directory", Path(self.receipt_directory))
        for name, value, minimum in (
            ("batch_size", self.batch_size, 1),
            ("num_workers", self.num_workers, 0),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not isinstance(self.bug_recheck, bool):
            raise ValueError("bug_recheck must be a boolean")
        reason = self.bug_recheck_reason
        if self.bug_recheck and (not isinstance(reason, str) or not reason.strip()):
            raise ValueError("bug_recheck requires a nonempty bug_recheck_reason")
        if not self.bug_recheck and reason is not None:
            raise ValueError("bug_recheck_reason is valid only when bug_recheck is enabled")
        if self.protocol_identity is not None and not isinstance(
            self.protocol_identity, CrossingProtocolIdentity
        ):
            raise ValueError("protocol_identity must be a CrossingProtocolIdentity or None")


@dataclass(frozen=True, slots=True)
class FrozenTestEvaluationResult:
    output_directory: Path
    receipt_path: Path
    quality: dict[str, Any]
    quality_gate_passed: bool


def _path_exists(path: Path) -> bool:
    return os.path.lexists(path)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _canonical_sha256(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_supplied_fingerprint(
    report: CrossingValidationReport,
    supplied: Mapping[str, Any],
) -> dict[str, Any]:
    missing = [field for field in _FINGERPRINT_FIELDS if field not in supplied]
    if missing:
        raise ValueError(f"supplied fingerprint evidence is missing: {', '.join(missing)}")
    supplied_copy = dict(supplied)
    actual = compute_crossing_fingerprint(report)
    if supplied_copy != actual:
        raise ValueError("supplied fingerprint evidence does not match the validated dataset")
    return actual


def _validate_checkpoint_fingerprints(
    metadata: CrossingCheckpointMetadata,
    fingerprint: Mapping[str, Any],
) -> None:
    if metadata.dataset_fingerprint_sha256 is None:
        raise ValueError("checkpoint metadata is missing the dataset fingerprint")
    if metadata.split_fingerprint_sha256 is None:
        raise ValueError("checkpoint metadata is missing the split fingerprint")
    if metadata.dataset_fingerprint_sha256 != fingerprint["digest"]:
        raise ValueError("checkpoint dataset fingerprint does not match supplied evidence")
    if metadata.split_fingerprint_sha256 != fingerprint["split_sha256"]:
        raise ValueError("checkpoint split fingerprint does not match supplied evidence")


def frozen_test_receipt_identity(
    *, checkpoint_sha256: str, dataset_sha256: str, split_sha256: str
) -> str:
    """Return the stable identity shared by evaluation and TEST benchmark evidence."""

    return _canonical_sha256(
        {
            "schema": "deadlineai-frozen-test-evaluation-receipt-v1",
            "checkpoint_sha256": checkpoint_sha256,
            "dataset_fingerprint_sha256": dataset_sha256,
            "split_sha256": split_sha256,
        }
    )


def frozen_test_receipt_registry(report: CrossingValidationReport) -> Path:
    """Anchor the one-time receipt registry to the frozen split, never an output parent."""

    return report.manifest.split_path.parent / ".deadlineai-evaluation-receipts"


def _write_exclusive_json(path: Path, value: Mapping[str, Any]) -> None:
    """Create a receipt once; ``x`` mode is the cross-process reservation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with path.open("x", encoding="utf-8") as output:
            created = True
            json.dump(value, output, indent=2, sort_keys=True, allow_nan=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
    except BaseException:
        # A serialization or fsync failure must not leave a corrupt reservation.
        if created:
            path.unlink(missing_ok=True)
        raise


def _replace_json(path: Path, value: Mapping[str, Any]) -> None:
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as output:
            json.dump(value, output, indent=2, sort_keys=True, allow_nan=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _reserve_receipt(
    *,
    config: FrozenTestEvaluationConfig,
    report: CrossingValidationReport,
    output: Path,
    checkpoint_sha256: str,
    fingerprint: Mapping[str, Any],
) -> tuple[Path, dict[str, Any]]:
    anchored_directory = frozen_test_receipt_registry(report).resolve()
    requested_directory = (
        config.receipt_directory.expanduser().resolve()
        if config.receipt_directory is not None
        else anchored_directory
    )
    if config.protocol_identity is not None and requested_directory != anchored_directory:
        raise ValueError(
            "authoritative frozen TEST receipts are anchored beside the frozen split at "
            f"{anchored_directory}; receipt_directory cannot redirect the registry"
        )
    receipt_directory = requested_directory
    identity = frozen_test_receipt_identity(
        checkpoint_sha256=checkpoint_sha256,
        dataset_sha256=str(fingerprint["digest"]),
        split_sha256=str(fingerprint["split_sha256"]),
    )
    primary = receipt_directory / f"{identity}.json"
    if config.bug_recheck:
        if not _path_exists(primary):
            raise ValueError("bug recheck requires an existing primary evaluation receipt")
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        receipt_path = receipt_directory / f"{identity}.recheck-{stamp}-{uuid.uuid4().hex}.json"
    else:
        if _path_exists(primary):
            raise FileExistsError(
                "held-out evidence already exists for this checkpoint, dataset, and split; "
                "use a documented bug recheck with a new destination only when justified"
            )
        receipt_path = primary

    receipt = {
        "schema_version": 1,
        "receipt_identity_sha256": identity,
        "status": "reserved",
        "reserved_at_utc": _utc_now(),
        "evaluation_kind": "frozen_held_out_test",
        "checkpoint_sha256": checkpoint_sha256,
        "dataset_fingerprint_sha256": fingerprint["digest"],
        "split_sha256": fingerprint["split_sha256"],
        "output_directory": str(output),
        "bug_recheck": config.bug_recheck,
        "bug_recheck_reason": (
            config.bug_recheck_reason.strip() if config.bug_recheck_reason else None
        ),
        "primary_receipt": str(primary),
    }
    _write_exclusive_json(receipt_path, receipt)
    return receipt_path, receipt


def _quality_with_required_subgroups(
    scored: Sequence[ScoredFrame], threshold: float, *, nominal_fps: float | None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    quality = quality_summary(scored, threshold, nominal_fps=nominal_fps)
    categories = quality["by_source_category"]
    for category in SourceCategory:
        if category.value not in categories:
            categories[category.value] = {
                "frame": frame_metrics((), threshold),
                "events": event_metrics((), threshold, nominal_fps=nominal_fps),
            }

    event_records = list(quality["events"].pop("events"))
    for category in categories.values():
        category["events"].pop("events", None)

    frame = quality["frame"]
    majority = quality["majority_baseline"]
    balanced_accuracy = frame["balanced_accuracy"]
    majority_balanced_accuracy = majority["balanced_accuracy"]
    checks = {
        "beats_always_clear_balanced_accuracy": (
            balanced_accuracy is not None
            and majority_balanced_accuracy is not None
            and balanced_accuracy > majority_balanced_accuracy
        ),
        "predicts_both_classes": (
            frame["positive_predictions"] > 0 and frame["negative_predictions"] > 0
        ),
        "crossing_recall_above_zero": (
            frame["crossing_recall"] is not None and frame["crossing_recall"] > 0.0
        ),
        "event_recall_above_zero": (
            quality["events"]["event_recall"] is not None
            and quality["events"]["event_recall"] > 0.0
        ),
    }
    quality["quality_gate"] = {
        "passed": all(checks.values()),
        "checks": checks,
        "policy": (
            "strictly beat the always-CLEAR balanced accuracy, predict both classes, and "
            "achieve nonzero crossing-frame and event recall"
        ),
    }
    return quality, event_records


def _prediction_records(
    records: Sequence[CrossingFrameRecord],
    scored: Sequence[ScoredFrame],
    *,
    threshold: float,
) -> list[dict[str, Any]]:
    if len(records) != len(scored):
        raise RuntimeError("scoring returned a different number of frames than requested")
    output: list[dict[str, Any]] = []
    for record, score in zip(records, scored, strict=True):
        if (record.sequence_id, record.frame_index, record.label) != (
            score.sequence_id,
            score.frame_index,
            score.label,
        ):
            raise RuntimeError("scoring changed frozen TEST frame order or identity")
        prediction = int(score.probability >= threshold)
        output.append(
            {
                "sequence_id": record.sequence_id,
                "frame_index": record.frame_index,
                "source_frame": record.path.name,
                "source_category": record.source_category.value,
                "split": SplitName.TEST.value,
                "label": record.label,
                "ground_truth_state": "CROSSING_ALERT" if record.label else "CLEAR",
                "probability": score.probability,
                "prediction": prediction,
                "predicted_state": "CROSSING_ALERT" if prediction else "CLEAR",
                "correct": prediction == record.label,
                "alert_threshold": threshold,
                "threshold_source": "frozen_checkpoint_metadata",
            }
        )
    return output


def _artifact_manifest(directory: Path) -> dict[str, dict[str, Any]]:
    artifacts: dict[str, dict[str, Any]] = {}
    for path in sorted(item for item in directory.iterdir() if item.is_file()):
        artifacts[path.name] = {
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
    return artifacts


def validate_completed_frozen_test_receipt(
    report: CrossingValidationReport,
    fingerprint: Mapping[str, Any],
    checkpoint_sha256: str,
    receipt_path: str | Path,
    *,
    protocol_identity: CrossingProtocolIdentity | None = CANONICAL_CROSSING_V1_PROTOCOL,
) -> dict[str, Any]:
    """Verify a completed held-out evaluation and every artifact it attests to."""

    path = Path(receipt_path).expanduser()
    if path.is_symlink():
        raise ValueError("frozen TEST evaluation receipt must not be a symbolic link")
    path = path.resolve()
    if protocol_identity is not None:
        enforce_crossing_protocol_identity(report, fingerprint, protocol_identity)
        expected_registry = frozen_test_receipt_registry(report).resolve()
        if path.parent != expected_registry:
            raise ValueError(
                "frozen TEST evaluation receipt is outside the split-anchored registry"
            )
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"frozen TEST evaluation receipt does not exist: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid frozen TEST evaluation receipt JSON: {path}") from exc
    if not isinstance(receipt, dict):
        raise ValueError("frozen TEST evaluation receipt must be a JSON object")

    expected_identity = frozen_test_receipt_identity(
        checkpoint_sha256=checkpoint_sha256,
        dataset_sha256=str(fingerprint["digest"]),
        split_sha256=str(fingerprint["split_sha256"]),
    )
    expected_fields = {
        "schema_version": 1,
        "receipt_identity_sha256": expected_identity,
        "status": "complete",
        "evaluation_kind": "frozen_held_out_test",
        "checkpoint_sha256": checkpoint_sha256,
        "dataset_fingerprint_sha256": fingerprint["digest"],
        "split_sha256": fingerprint["split_sha256"],
    }
    mismatches = [
        f"{name}: actual={receipt.get(name)!r}, expected={expected!r}"
        for name, expected in expected_fields.items()
        if receipt.get(name) != expected
    ]
    if mismatches:
        raise ValueError(
            "frozen TEST evaluation receipt identity/completion mismatch; " + "; ".join(mismatches)
        )
    if receipt.get("quality_gate_passed") is not True:
        raise ValueError(
            "TEST benchmarking requires a completed evaluation whose quality gate passed"
        )

    primary = path.parent / f"{expected_identity}.json"
    raw_primary = receipt.get("primary_receipt")
    portable_primary = isinstance(raw_primary, str) and tuple(Path(raw_primary).parts[-3:]) == (
        "splits",
        ".deadlineai-evaluation-receipts",
        primary.name,
    )
    local_primary = (
        isinstance(raw_primary, str) and Path(raw_primary).expanduser().resolve() == primary
    )
    if not local_primary and not (protocol_identity is not None and portable_primary):
        raise ValueError("frozen TEST evaluation receipt has an invalid primary_receipt")
    bug_recheck = receipt.get("bug_recheck")
    if not isinstance(bug_recheck, bool):
        raise ValueError("frozen TEST evaluation receipt must record bug_recheck as a boolean")
    if bug_recheck:
        reason = receipt.get("bug_recheck_reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("bug-recheck receipt must include a nonempty reason")
        if path == primary or not path.name.startswith(f"{expected_identity}.recheck-"):
            raise ValueError("bug-recheck receipt filename is inconsistent with its identity")
        if not primary.is_file():
            raise ValueError("bug-recheck receipt is missing its primary receipt")
    elif path != primary:
        raise ValueError("primary frozen TEST evaluation receipt has a noncanonical filename")

    output_value = receipt.get("output_directory")
    if not isinstance(output_value, str) or not output_value.strip():
        raise ValueError("completed receipt is missing output_directory")
    output = Path(output_value).expanduser()
    if not output.is_dir() and protocol_identity is not None:
        # Canonical receipts record an absolute path for provenance, but that host-specific prefix
        # must not prevent the same receipt and attested bytes from being verified on another Arm
        # machine. Only the frozen repository-relative evidence location is relocatable.
        canonical_suffix = ("results", "crossing", "frozen-test")
        if tuple(output.parts[-3:]) == canonical_suffix:
            repository_root = report.manifest.split_path.parent.parent
            output = repository_root.joinpath(*canonical_suffix)
    output = output.resolve()
    if not output.is_dir():
        raise ValueError(f"held-out evaluation output directory does not exist: {output}")
    artifacts = receipt.get("evidence_artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("completed receipt is missing evidence_artifacts")
    required_artifacts = {
        "environment.json",
        "events.jsonl",
        "identity.json",
        "quality.json",
        "raw_predictions.jsonl",
        "summary.csv",
    }
    if not required_artifacts.issubset(artifacts):
        missing = sorted(required_artifacts - set(artifacts))
        raise ValueError(f"completed receipt is missing evidence artifacts: {missing}")
    for name, evidence in artifacts.items():
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError("receipt evidence artifact names must not contain paths")
        if not isinstance(evidence, dict):
            raise ValueError(f"receipt evidence for {name!r} must be an object")
        artifact = output / name
        if artifact.is_symlink() or not artifact.is_file():
            raise ValueError(f"receipt evidence artifact is missing or not a file: {artifact}")
        expected_sha = evidence.get("sha256")
        expected_size = evidence.get("size_bytes")
        if sha256_file(artifact) != expected_sha or artifact.stat().st_size != expected_size:
            raise ValueError(f"receipt evidence artifact changed after evaluation: {artifact}")

    identity = json.loads((output / "identity.json").read_text(encoding="utf-8"))
    identity_fields = {
        "evaluation_kind": "frozen_held_out_test",
        "receipt_identity_sha256": expected_identity,
        "dataset_identifier": report.manifest.identifier,
        "evaluation_split": SplitName.TEST.value,
        "checkpoint_sha256": checkpoint_sha256,
    }
    if not isinstance(identity, dict) or any(
        identity.get(name) != expected for name, expected in identity_fields.items()
    ):
        raise ValueError("held-out evaluation identity.json does not match its receipt")
    return receipt


def run_frozen_test_evaluation(
    report: CrossingValidationReport,
    dataset_fingerprint: Mapping[str, Any],
    config: FrozenTestEvaluationConfig,
    *,
    repository: str | Path | None = None,
) -> FrozenTestEvaluationResult:
    """Evaluate TEST once using only the checkpoint's already-frozen threshold.

    The supplied fingerprint is independently recomputed before checkpoint loading. The receipt
    is then reserved before any image decode, making every access to held-out pixels auditable.
    """
    output = config.output.expanduser().resolve()
    if _path_exists(output):
        raise FileExistsError(f"refusing to overwrite held-out evaluation evidence: {output}")

    fingerprint = _validate_supplied_fingerprint(report, dataset_fingerprint)
    if report.manifest.identifier != fingerprint["dataset_identifier"]:
        raise ValueError("validated report identifier does not match fingerprint evidence")
    pinned_protocol = (
        enforce_crossing_protocol_identity(report, fingerprint, config.protocol_identity)
        if config.protocol_identity is not None
        else None
    )

    checkpoint_path = config.checkpoint.expanduser().resolve()
    checkpoint_sha256 = sha256_file(checkpoint_path)
    loaded = load_crossing_checkpoint(checkpoint_path, device="cpu")
    if loaded.artifact_sha256 != checkpoint_sha256:
        raise ValueError("loaded checkpoint SHA-256 does not match the checkpoint file")
    _validate_checkpoint_fingerprints(loaded.metadata, fingerprint)

    records = tuple(iter_frame_records(report, splits=[SplitName.TEST]))
    if not records:
        raise CrossingDataError("held-out TEST split contains no frames")
    if any(record.split is not SplitName.TEST for record in records):
        raise CrossingDataError("held-out evaluator received a non-TEST frame")

    receipt_path, receipt = _reserve_receipt(
        config=config,
        report=report,
        output=output,
        checkpoint_sha256=checkpoint_sha256,
        fingerprint=fingerprint,
    )
    staging: Path | None = None
    try:
        # There is intentionally no caller-provided threshold or architecture-selection path.
        threshold = loaded.metadata.alert_threshold
        scored = score_frame_records(
            loaded.model,
            records,
            loaded.metadata.preprocessing,
            device="cpu",
            batch_size=config.batch_size,
            num_workers=config.num_workers,
        )
        predictions = _prediction_records(records, scored, threshold=threshold)
        quality, event_records = _quality_with_required_subgroups(
            scored,
            threshold,
            nominal_fps=report.manifest.nominal_fps,
        )

        post_evaluation_fingerprint = compute_crossing_fingerprint(report)
        if post_evaluation_fingerprint != fingerprint:
            raise CrossingDataError("dataset changed during held-out evaluation")

        sequence_categories = {
            record.sequence_id: record.source_category.value for record in records
        }
        events = [
            {
                "split": SplitName.TEST.value,
                "source_category": sequence_categories[event["sequence_id"]],
                "alert_threshold": threshold,
                "threshold_source": "frozen_checkpoint_metadata",
                **event,
            }
            for event in event_records
        ]
        identity = {
            "schema_version": 1,
            "evaluation_kind": "frozen_held_out_test",
            "receipt_identity_sha256": receipt["receipt_identity_sha256"],
            "receipt_path": str(receipt_path),
            "dataset_identifier": report.manifest.identifier,
            "dataset_fingerprint": fingerprint,
            "pinned_protocol_identity": pinned_protocol,
            "evaluation_split": SplitName.TEST.value,
            "evaluated_frames": len(records),
            "evaluated_sequences": sorted({record.sequence_id for record in records}),
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_sha256,
            "checkpoint_metadata_sha256": loaded.metadata.sha256(),
            "model": loaded.metadata.model.canonical_dict(),
            "preprocessing": asdict(loaded.metadata.preprocessing),
            "alert_threshold": threshold,
            "threshold_source": "frozen_checkpoint_metadata",
            "threshold_selection_provenance": loaded.metadata.threshold_selection,
            "device": "cpu",
            "precision": "fp32",
            "bug_recheck": config.bug_recheck,
            "bug_recheck_reason": receipt["bug_recheck_reason"],
        }
        environment = collect_environment(
            repository=Path(repository or Path.cwd()).resolve(),
            backend="torch-cpu",
            model_name=loaded.metadata.model.architecture,
            weights_id=loaded.metadata.model.weights_id,
            preprocess_mode="letterbox-imagenet-fp32",
            execution_mode="eager-synchronous",
            experiment="frozen-held-out-test-evaluation",
            device="cpu",
            precision="fp32",
            dataset_fingerprint_sha256=str(fingerprint["digest"]),
        )
        environment["crossing_evaluation"] = {
            "evaluation_split": SplitName.TEST.value,
            "checkpoint_sha256": checkpoint_sha256,
            "receipt_identity_sha256": receipt["receipt_identity_sha256"],
        }

        output.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))
        write_jsonl(staging / "raw_predictions.jsonl", predictions)
        write_jsonl(staging / "events.jsonl", events)
        write_json(staging / "quality.json", quality)
        write_summary_csv(staging / "summary.csv", {"identity": identity, "quality": quality})
        write_json(staging / "identity.json", identity)
        write_json(staging / "environment.json", environment)
        artifacts = _artifact_manifest(staging)

        if _path_exists(output):
            raise FileExistsError(f"refusing to overwrite held-out evaluation evidence: {output}")
        staging.rename(output)
        staging = None

        receipt.update(
            {
                "status": "complete",
                "completed_at_utc": _utc_now(),
                "quality_gate_passed": quality["quality_gate"]["passed"],
                "evidence_artifacts": artifacts,
            }
        )
        _replace_json(receipt_path, receipt)
        return FrozenTestEvaluationResult(
            output_directory=output,
            receipt_path=receipt_path,
            quality=quality,
            quality_gate_passed=bool(quality["quality_gate"]["passed"]),
        )
    except BaseException as exc:
        if staging is not None and staging.exists():
            shutil.rmtree(staging)
        receipt.update(
            {
                "status": "failed",
                "failed_at_utc": _utc_now(),
                "failure": {"type": type(exc).__name__, "message": str(exc)},
            }
        )
        _replace_json(receipt_path, receipt)
        raise
