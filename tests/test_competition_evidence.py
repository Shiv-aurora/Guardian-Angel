from __future__ import annotations

import gzip
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from deadlineai.competition_evidence import (
    EvidenceVerificationError,
    _read_json,
    _resolve_historical_evidence,
    render_verification,
    verify_evidence_package,
)

REPOSITORY = Path(__file__).resolve().parents[1]
CANONICAL_EVIDENCE = REPOSITORY / "evidence"
PUBLIC_EVIDENCE = REPOSITORY / "guardian-angel-evidence"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _clone(tmp_path: Path) -> Path:
    destination = tmp_path / "evidence"
    shutil.copytree(CANONICAL_EVIDENCE, destination)
    return destination


def _reseal(root: Path) -> None:
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for relative, record in manifest["artifacts"].items():
        path = root / relative
        if path.is_file():
            record["sha256"] = _sha256(path)
            record["size_bytes"] = path.stat().st_size
    _write_json(manifest_path, manifest)
    lines = []
    for path in sorted(
        item for item in root.rglob("*") if item.is_file() and item.name != "SHA256SUMS"
    ):
        lines.append(f"{_sha256(path)}  {path.relative_to(root).as_posix()}")
    (root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _mutate_raw(root: Path, *, prediction: bool) -> None:
    relative = "m1-max/eager/raw/raw_frames.jsonl.gz"
    path = root / relative
    with gzip.open(path, "rb") as source:
        lines = source.readlines()
    row = json.loads(lines[0])
    if prediction:
        row["probability"] = 0.99
        row["state"] = "CROSSING_ALERT"
    else:
        row["preprocessing_ns"] += 1
        row["decoded_rgb_to_decision_ns"] += 1
    lines[0] = (json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode()
    raw = b"".join(lines)
    with (
        path.open("wb") as target,
        gzip.GzipFile(filename="", mode="wb", fileobj=target, mtime=0) as zipped,
    ):
        zipped.write(raw)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(raw).hexdigest()
    manifest["runs"]["m1_eager"]["raw_source_sha256"] = digest
    manifest["runs"]["m1_eager"]["raw_source_size_bytes"] = len(raw)
    artifact = manifest["artifacts"][relative]
    artifact["source_sha256"] = digest
    artifact["source_size_bytes"] = len(raw)
    _write_json(manifest_path, manifest)
    _reseal(root)


def test_canonical_quick_evidence_verifies() -> None:
    result = verify_evidence_package(CANONICAL_EVIDENCE, quick=True)
    assert result["status"] == "VERIFIED"
    assert result["cross_hardware_eager_state_mismatches"] == 87
    assert render_verification(result).startswith("Guardian Angel Evidence Verification")


def test_guardian_angel_public_layer_authenticates_frozen_historical_evidence() -> None:
    manifest = _read_json(PUBLIC_EVIDENCE / "manifest.json")

    historical_root, public_files = _resolve_historical_evidence(PUBLIC_EVIDENCE, manifest)
    assert historical_root == CANONICAL_EVIDENCE
    assert public_files == 5
    assert manifest["project"] == "Guardian Angel"
    assert manifest["historical_benchmark"]["project"] == "DeadlineAI"
    assert manifest["historical_benchmark"]["python_namespace"] == "deadlineai"


@pytest.mark.parametrize("prediction", [False, True], ids=["latency", "prediction"])
def test_semantic_raw_tampering_is_rejected(tmp_path: Path, prediction: bool) -> None:
    root = _clone(tmp_path)
    _mutate_raw(root, prediction=prediction)

    with pytest.raises(EvidenceVerificationError, match="mismatch"):
        verify_evidence_package(root, quick=True)


@pytest.mark.parametrize(
    "mutation",
    ["dataset_hash", "platform_architecture", "summary_metric"],
)
def test_resealed_metadata_tampering_is_rejected(tmp_path: Path, mutation: str) -> None:
    root = _clone(tmp_path)
    if mutation == "dataset_hash":
        path = root / "manifest.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        value["dataset"]["sha256"] = "0" * 64
        value["benchmark_identity"]["dataset_fingerprint_sha256"] = "0" * 64
    elif mutation == "platform_architecture":
        path = root / "m1-max/platform.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        value["architecture"] = "x86_64"
    else:
        path = root / "m1-max/eager/summary.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        value["performance"]["decoded_rgb_to_decision_latency"]["p95_ms"] += 1.0
    _write_json(path, value)
    _reseal(root)

    with pytest.raises(EvidenceVerificationError):
        verify_evidence_package(root, quick=True)


def test_removed_artifact_is_rejected(tmp_path: Path) -> None:
    root = _clone(tmp_path)
    (root / "graviton4/perf/eager_t1_perf_stat.csv").unlink()

    with pytest.raises(EvidenceVerificationError, match="inventory"):
        verify_evidence_package(root, quick=True)


def test_inconsistent_sha256sums_is_rejected(tmp_path: Path) -> None:
    root = _clone(tmp_path)
    sums = root / "SHA256SUMS"
    text = sums.read_text(encoding="utf-8")
    sums.write_text(("0" * 64) + text[64:], encoding="utf-8")

    with pytest.raises(EvidenceVerificationError, match="SHA-256 mismatch"):
        verify_evidence_package(root, quick=True)
