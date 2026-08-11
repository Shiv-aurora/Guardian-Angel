import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

import deadlineai.crossing.evaluation as evaluation
from deadlineai.crossing.data import (
    DEFAULT_SPLIT_RATIOS,
    SPLIT_STRATEGY,
    SplitName,
    compute_crossing_fingerprint,
    iter_frame_records,
    validate_crossing_dataset,
)
from deadlineai.crossing.evaluation import (
    FrozenTestEvaluationConfig,
    run_frozen_test_evaluation,
)
from deadlineai.crossing.model import (
    CrossingCheckpointMetadata,
    CrossingModelConfig,
    LoadedCrossingCheckpoint,
    sha256_file,
)
from deadlineai.crossing.preprocess import PreprocessConfig


class _MeanLogit(torch.nn.Module):
    def forward(self, inputs):
        return inputs.mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1)


def _write_sequence(
    root: Path,
    sequence_id: str,
    labels: tuple[int, ...],
    *,
    real_jpegs: bool,
) -> Path:
    sequence = root / sequence_id
    sequence.mkdir()
    for index, label in enumerate(labels):
        path = sequence / f"{index}-{label}.jpg"
        if real_jpegs:
            # JPEG pixels intentionally encode only the current frame's binary fixture label.
            image = np.full((12, 18, 3), 255 if label else 0, dtype=np.uint8)
            assert cv2.imwrite(str(path), image)
        else:
            # If the evaluator accidentally decodes TRAIN/validation, the test fails loudly.
            path.write_bytes(b"deliberately-not-a-jpeg")
    return sequence


def _dataset(tmp_path: Path):
    specs = (
        ("train", (0, 1), "standard", SplitName.TRAIN, False),
        ("validation", (0, 1), "adverse_weather", SplitName.VALIDATION, False),
        ("test-standard", (0, 1, 1, 0), "standard", SplitName.TEST, True),
        ("test-adverse", (0, 1, 0), "adverse_weather", SplitName.TEST, True),
    )
    paths = {
        sequence_id: _write_sequence(
            tmp_path,
            sequence_id,
            labels,
            real_jpegs=real_jpegs,
        )
        for sequence_id, labels, _, _, real_jpegs in specs
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_name": "crossing-test-fixture",
                "dataset_version": "1.0.0",
                "nominal_fps": 30.0,
                "sequences": [
                    {
                        "id": sequence_id,
                        "image_sequence": paths[sequence_id].relative_to(tmp_path).as_posix(),
                        "source_category": category,
                    }
                    for sequence_id, _, category, _, _ in specs
                ],
            }
        ),
        encoding="utf-8",
    )
    split = tmp_path / "split.json"
    split.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_identifier": "crossing-test-fixture@1.0.0",
                "seed": 8,
                "strategy": SPLIT_STRATEGY,
                "ratios": DEFAULT_SPLIT_RATIOS,
                "splits": {
                    split_name.value: [
                        sequence_id
                        for sequence_id, _, _, assigned, _ in specs
                        if assigned is split_name
                    ]
                    for split_name in SplitName
                },
            }
        ),
        encoding="utf-8",
    )
    report = validate_crossing_dataset(manifest, split, decode_images=False)
    return report, compute_crossing_fingerprint(report)


def _checkpoint_loader(
    checkpoint: Path,
    fingerprint: dict,
    *,
    threshold: float = 0.5,
    dataset_digest: str | None = None,
):
    metadata = CrossingCheckpointMetadata(
        model=CrossingModelConfig(
            input_width=8,
            input_height=8,
            weights_id=None,
        ),
        preprocessing=PreprocessConfig(width=8, height=8),
        alert_threshold=threshold,
        training_seed=12,
        selected_epoch=3,
        dataset_fingerprint_sha256=dataset_digest or fingerprint["digest"],
        split_fingerprint_sha256=fingerprint["split_sha256"],
    )

    def load(path, *, device):
        assert Path(path) == checkpoint.resolve()
        assert device == "cpu"
        return LoadedCrossingCheckpoint(_MeanLogit(), metadata, sha256_file(checkpoint))

    return load


def _prepare(tmp_path: Path):
    report, fingerprint = _dataset(tmp_path)
    checkpoint = tmp_path / "frozen.pt"
    checkpoint.write_bytes(b"opaque frozen checkpoint fixture")
    return report, fingerprint, checkpoint


def test_frozen_evaluation_scores_only_test_and_writes_complete_evidence(tmp_path, monkeypatch):
    report, fingerprint, checkpoint = _prepare(tmp_path)
    calls = []

    def test_only_iterator(selected_report, *, splits):
        calls.append(tuple(splits))
        yield from iter_frame_records(selected_report, splits=splits)

    monkeypatch.setattr(evaluation, "iter_frame_records", test_only_iterator)
    monkeypatch.setattr(
        evaluation,
        "load_crossing_checkpoint",
        _checkpoint_loader(checkpoint, fingerprint),
    )
    output = tmp_path / "held-out-evidence"
    receipts = tmp_path / "receipts"

    result = run_frozen_test_evaluation(
        report,
        fingerprint,
        FrozenTestEvaluationConfig(
            checkpoint=checkpoint,
            output=output,
            receipt_directory=receipts,
            batch_size=2,
            protocol_identity=None,
        ),
        repository=tmp_path,
    )

    assert calls == [(SplitName.TEST,)]
    assert result.output_directory == output.resolve()
    assert result.quality_gate_passed is True
    assert {path.name for path in output.iterdir()} == {
        "raw_predictions.jsonl",
        "events.jsonl",
        "quality.json",
        "summary.csv",
        "identity.json",
        "environment.json",
    }
    predictions = [
        json.loads(line) for line in (output / "raw_predictions.jsonl").read_text().splitlines()
    ]
    assert predictions
    assert {item["split"] for item in predictions} == {"test"}
    assert {item["sequence_id"] for item in predictions} == {
        "test-standard",
        "test-adverse",
    }
    assert {item["threshold_source"] for item in predictions} == {"frozen_checkpoint_metadata"}
    quality = json.loads((output / "quality.json").read_text())
    assert quality["frame"]["positive_predictions"] > 0
    assert quality["frame"]["negative_predictions"] > 0
    assert set(quality["by_source_category"]) == {"standard", "adverse_weather"}
    receipt = json.loads(result.receipt_path.read_text())
    assert receipt["status"] == "complete"
    assert receipt["checkpoint_sha256"] == sha256_file(checkpoint)
    assert set(receipt["evidence_artifacts"]) == {
        "raw_predictions.jsonl",
        "events.jsonl",
        "quality.json",
        "summary.csv",
        "identity.json",
        "environment.json",
    }


def test_fingerprint_preflight_failure_creates_no_output_or_receipt(tmp_path, monkeypatch):
    report, fingerprint, checkpoint = _prepare(tmp_path)
    supplied = {**fingerprint, "digest": "0" * 64}

    def forbidden_loader(*_args, **_kwargs):
        raise AssertionError("checkpoint must not load after fingerprint preflight failure")

    monkeypatch.setattr(evaluation, "load_crossing_checkpoint", forbidden_loader)
    output = tmp_path / "must-not-exist"
    receipts = tmp_path / "receipts"

    with pytest.raises(ValueError, match="does not match the validated dataset"):
        run_frozen_test_evaluation(
            report,
            supplied,
            FrozenTestEvaluationConfig(checkpoint, output, receipts, protocol_identity=None),
        )

    assert not output.exists()
    assert not receipts.exists()
    assert not list(tmp_path.glob(".must-not-exist.staging-*"))


def test_authoritative_evaluation_rejects_noncanonical_protocol_identity(tmp_path, monkeypatch):
    report, fingerprint, checkpoint = _prepare(tmp_path)

    def forbidden_loader(*_args, **_kwargs):
        raise AssertionError("checkpoint must not load after protocol identity failure")

    monkeypatch.setattr(evaluation, "load_crossing_checkpoint", forbidden_loader)
    with pytest.raises(ValueError, match="pinned crossing protocol identity"):
        run_frozen_test_evaluation(
            report,
            fingerprint,
            FrozenTestEvaluationConfig(checkpoint, tmp_path / "output"),
        )

    assert not (tmp_path / ".deadlineai-evaluation-receipts").exists()


def test_checkpoint_fingerprint_preflight_failure_does_not_score_or_write(tmp_path, monkeypatch):
    report, fingerprint, checkpoint = _prepare(tmp_path)
    monkeypatch.setattr(
        evaluation,
        "load_crossing_checkpoint",
        _checkpoint_loader(checkpoint, fingerprint, dataset_digest="f" * 64),
    )

    def forbidden_score(*_args, **_kwargs):
        raise AssertionError("TEST pixels must not be decoded after checkpoint mismatch")

    monkeypatch.setattr(evaluation, "score_frame_records", forbidden_score)
    output = tmp_path / "must-not-exist"
    receipts = tmp_path / "receipts"

    with pytest.raises(ValueError, match="checkpoint dataset fingerprint"):
        run_frozen_test_evaluation(
            report,
            fingerprint,
            FrozenTestEvaluationConfig(checkpoint, output, receipts, protocol_identity=None),
        )

    assert not output.exists()
    assert not receipts.exists()


def test_receipt_blocks_duplicate_evidence_and_documented_recheck_uses_new_destination(
    tmp_path, monkeypatch
):
    report, fingerprint, checkpoint = _prepare(tmp_path)
    monkeypatch.setattr(
        evaluation,
        "load_crossing_checkpoint",
        _checkpoint_loader(checkpoint, fingerprint),
    )
    receipts = tmp_path / "receipts"
    first = tmp_path / "first"
    run_frozen_test_evaluation(
        report,
        fingerprint,
        FrozenTestEvaluationConfig(
            checkpoint, first, receipts, batch_size=2, protocol_identity=None
        ),
        repository=tmp_path,
    )

    duplicate = tmp_path / "duplicate"
    with pytest.raises(FileExistsError, match="already exists"):
        run_frozen_test_evaluation(
            report,
            fingerprint,
            FrozenTestEvaluationConfig(
                checkpoint,
                duplicate,
                receipts,
                batch_size=2,
                protocol_identity=None,
            ),
        )
    assert not duplicate.exists()

    with pytest.raises(ValueError, match="requires a nonempty"):
        FrozenTestEvaluationConfig(
            checkpoint,
            tmp_path / "bad-recheck",
            receipts,
            bug_recheck=True,
            protocol_identity=None,
        )

    recheck = tmp_path / "documented-recheck"
    result = run_frozen_test_evaluation(
        report,
        fingerprint,
        FrozenTestEvaluationConfig(
            checkpoint,
            recheck,
            receipts,
            batch_size=2,
            bug_recheck=True,
            bug_recheck_reason="corrected an evaluation serializer defect",
            protocol_identity=None,
        ),
        repository=tmp_path,
    )
    receipt = json.loads(result.receipt_path.read_text())
    assert receipt["bug_recheck"] is True
    assert receipt["bug_recheck_reason"] == "corrected an evaluation serializer defect"
    assert len(list(receipts.glob("*.json"))) == 2


def test_default_receipt_registry_is_split_anchored_across_output_parents(tmp_path, monkeypatch):
    report, fingerprint, checkpoint = _prepare(tmp_path)
    monkeypatch.setattr(
        evaluation,
        "load_crossing_checkpoint",
        _checkpoint_loader(checkpoint, fingerprint),
    )
    first_output = tmp_path / "first-parent" / "evidence"
    first = run_frozen_test_evaluation(
        report,
        fingerprint,
        FrozenTestEvaluationConfig(
            checkpoint,
            first_output,
            batch_size=2,
            protocol_identity=None,
        ),
        repository=tmp_path,
    )
    assert first.receipt_path.parent == (
        split_registry := tmp_path / ".deadlineai-evaluation-receipts"
    )

    with pytest.raises(FileExistsError, match="already exists"):
        run_frozen_test_evaluation(
            report,
            fingerprint,
            FrozenTestEvaluationConfig(
                checkpoint,
                tmp_path / "second-parent" / "evidence",
                batch_size=2,
                protocol_identity=None,
            ),
        )
    assert len(list(split_registry.glob("*.json"))) == 1


def test_existing_destination_is_never_overwritten_even_for_bug_recheck(tmp_path, monkeypatch):
    report, fingerprint, checkpoint = _prepare(tmp_path)
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "sentinel.txt"
    sentinel.write_text("preserve me", encoding="utf-8")

    def forbidden_loader(*_args, **_kwargs):
        raise AssertionError("destination preflight must happen before loading")

    monkeypatch.setattr(evaluation, "load_crossing_checkpoint", forbidden_loader)
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        run_frozen_test_evaluation(
            report,
            fingerprint,
            FrozenTestEvaluationConfig(
                checkpoint,
                output,
                tmp_path / "receipts",
                protocol_identity=None,
            ),
        )
    assert sentinel.read_text(encoding="utf-8") == "preserve me"


def test_quality_gate_records_failure_instead_of_fabricating_a_pass(tmp_path, monkeypatch):
    report, fingerprint, checkpoint = _prepare(tmp_path)
    monkeypatch.setattr(
        evaluation,
        "load_crossing_checkpoint",
        _checkpoint_loader(checkpoint, fingerprint, threshold=1.0),
    )

    result = run_frozen_test_evaluation(
        report,
        fingerprint,
        FrozenTestEvaluationConfig(
            checkpoint,
            tmp_path / "evidence",
            tmp_path / "receipts",
            batch_size=2,
            protocol_identity=None,
        ),
        repository=tmp_path,
    )

    assert result.quality_gate_passed is False
    assert result.quality["frame"]["positive_predictions"] == 0
    assert result.quality["quality_gate"]["checks"]["predicts_both_classes"] is False
    assert json.loads(result.receipt_path.read_text())["quality_gate_passed"] is False
