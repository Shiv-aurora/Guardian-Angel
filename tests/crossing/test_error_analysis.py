import hashlib
import json
from pathlib import Path

import pytest
import torch

import deadlineai.cli as cli_module
import deadlineai.crossing.error_analysis as error_analysis_module
import deadlineai.crossing.evaluation as evaluation
from deadlineai.cli import build_parser, main
from deadlineai.crossing.data import (
    DEFAULT_SPLIT_RATIOS,
    SPLIT_STRATEGY,
    SplitName,
    compute_crossing_fingerprint,
    validate_crossing_dataset,
)
from deadlineai.crossing.error_analysis import (
    CrossingErrorAnalysisError,
    CrossingErrorAnalysisResult,
    generate_crossing_error_analysis,
)
from deadlineai.crossing.evaluation import FrozenTestEvaluationConfig, run_frozen_test_evaluation
from deadlineai.crossing.metrics import ScoredFrame
from deadlineai.crossing.model import (
    CrossingCheckpointMetadata,
    CrossingModelConfig,
    LoadedCrossingCheckpoint,
    sha256_file,
)
from deadlineai.crossing.preprocess import PreprocessConfig


def _write_dataset(tmp_path: Path):
    specs = (
        ("train", (0, 1), "standard", SplitName.TRAIN),
        ("validation", (0, 1), "adverse_weather", SplitName.VALIDATION),
        ("test-standard", (0, 0, 1, 1, 0), "standard", SplitName.TEST),
        ("test-adverse", (0, 1, 0), "adverse_weather", SplitName.TEST),
    )
    sequences = []
    for sequence_id, labels, category, _ in specs:
        directory = tmp_path / "frames" / sequence_id
        directory.mkdir(parents=True)
        for index, label in enumerate(labels):
            (directory / f"{index}-{label}.jpg").write_bytes(
                f"synthetic-test-fixture:{sequence_id}:{index}:{label}".encode()
            )
        sequences.append(
            {
                "id": sequence_id,
                "image_sequence": directory.relative_to(tmp_path).as_posix(),
                "source_category": category,
            }
        )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_name": "crossing-error-analysis-test-fixture",
                "dataset_version": "1.0.0",
                "nominal_fps": 30.0,
                "sequences": sequences,
            }
        ),
        encoding="utf-8",
    )
    split = tmp_path / "split.json"
    split.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_identifier": "crossing-error-analysis-test-fixture@1.0.0",
                "seed": 17,
                "strategy": SPLIT_STRATEGY,
                "ratios": DEFAULT_SPLIT_RATIOS,
                "splits": {
                    split_name.value: [
                        sequence_id
                        for sequence_id, _, _, assigned in specs
                        if assigned is split_name
                    ]
                    for split_name in SplitName
                },
            }
        ),
        encoding="utf-8",
    )
    report = validate_crossing_dataset(manifest, split)
    fingerprint = compute_crossing_fingerprint(report)
    fingerprint_path = tmp_path / "fingerprint.json"
    fingerprint_path.write_text(json.dumps(fingerprint), encoding="utf-8")
    return report, fingerprint, manifest, split, fingerprint_path


def _frozen_evidence(tmp_path: Path, monkeypatch):
    source_root = tmp_path / "source"
    report, fingerprint, manifest, split, fingerprint_path = _write_dataset(source_root)
    checkpoint = source_root / "checkpoint.pt"
    checkpoint.write_bytes(b"synthetic opaque checkpoint")
    metadata = CrossingCheckpointMetadata(
        model=CrossingModelConfig(input_width=8, input_height=8, weights_id=None),
        preprocessing=PreprocessConfig(width=8, height=8),
        alert_threshold=0.5,
        training_seed=17,
        selected_epoch=1,
        dataset_fingerprint_sha256=fingerprint["digest"],
        split_fingerprint_sha256=fingerprint["split_sha256"],
        threshold_selection=(
            "validation-only: maximize crossing recall subject to specificity floor; "
            "checkpoint ranked by AUPRC then crossing recall"
        ),
    )

    def fake_load(path, *, device):
        assert device == "cpu"
        return LoadedCrossingCheckpoint(
            torch.nn.Identity(), metadata, sha256_file(Path(path).resolve())
        )

    probabilities = {
        "test-standard": (0.1, 0.5, 0.4, 0.9, 0.2),
        "test-adverse": (0.3, 0.2, 0.1),
    }

    def fake_score(_model, records, _preprocessing, **kwargs):
        assert kwargs["device"] == "cpu"
        return [
            ScoredFrame(
                record.sequence_id,
                record.frame_index,
                record.label,
                probabilities[record.sequence_id][record.frame_index],
                record.source_category.value,
            )
            for record in records
        ]

    monkeypatch.setattr(evaluation, "load_crossing_checkpoint", fake_load)
    monkeypatch.setattr(evaluation, "score_frame_records", fake_score)
    output = source_root / "frozen-test"
    evaluated = run_frozen_test_evaluation(
        report,
        fingerprint,
        FrozenTestEvaluationConfig(
            checkpoint=checkpoint,
            output=output,
            receipt_directory=source_root / "receipts",
            protocol_identity=None,
        ),
        repository=source_root,
    )
    identity = json.loads((output / "identity.json").read_text(encoding="utf-8"))
    canonical_sha256 = lambda value: hashlib.sha256(  # noqa: E731
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    model_freeze = source_root / "model-freeze.json"
    model_freeze.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "frozen_before_held_out_test_model_scoring",
                "dataset": {
                    "identifier": report.manifest.identifier,
                    "fingerprint_sha256": fingerprint["digest"],
                    "split_sha256": fingerprint["split_sha256"],
                    "selection_split": "validation",
                    "test_used_for_selection": False,
                },
                "model": {
                    **{
                        key: identity["model"][key]
                        for key in (
                            "architecture",
                            "weights_id",
                            "output_logits",
                            "input_width",
                            "input_height",
                        )
                    },
                    "parameters": 1,
                    "precision": "fp32",
                },
                "preprocessing": {
                    "mode": "letterbox_imagenet_fp32",
                    "pad_rgb": identity["preprocessing"]["pad_rgb"],
                    "mean": identity["preprocessing"]["mean"],
                    "std": identity["preprocessing"]["std"],
                },
                "decision": {
                    "alert_threshold": identity["alert_threshold"],
                    "threshold_source": "validation_only",
                },
                "checkpoint": {
                    "sha256": identity["checkpoint_sha256"],
                    "metadata_sha256": identity["checkpoint_metadata_sha256"],
                    "model_config_sha256": canonical_sha256(identity["model"]),
                    "preprocessing_config_sha256": canonical_sha256(identity["preprocessing"]),
                },
                "held_out_test_protocol": {
                    "runtime_or_model_selection_from_test": False,
                },
            }
        ),
        encoding="utf-8",
    )
    return {
        "evaluation": output,
        "receipt": evaluated.receipt_path,
        "manifest": manifest,
        "split": split,
        "fingerprint": fingerprint_path,
        "model_freeze": model_freeze,
    }


def _generate(paths, tmp_path):
    return generate_crossing_error_analysis(
        frozen_evaluation=paths["evaluation"],
        manifest=paths["manifest"],
        split=paths["split"],
        fingerprint=paths["fingerprint"],
        model_freeze=paths["model_freeze"],
        output_directory=tmp_path / "outputs" / "audit",
        protocol_identity=None,
    )


def _reattest(paths, artifact: Path) -> None:
    receipt = json.loads(paths["receipt"].read_text())
    receipt["evidence_artifacts"][artifact.name] = {
        "sha256": sha256_file(artifact),
        "size_bytes": artifact.stat().st_size,
    }
    paths["receipt"].write_text(json.dumps(receipt), encoding="utf-8")


def test_error_analysis_is_evidence_only_and_deterministic(tmp_path, monkeypatch):
    paths = _frozen_evidence(tmp_path, monkeypatch)
    monkeypatch.setattr(
        evaluation,
        "load_crossing_checkpoint",
        lambda *_args, **_kwargs: pytest.fail("error analysis must not load a checkpoint"),
    )

    result = _generate(paths, tmp_path)
    second = generate_crossing_error_analysis(
        frozen_evaluation=paths["evaluation"],
        manifest=paths["manifest"],
        split=paths["split"],
        fingerprint=paths["fingerprint"],
        model_freeze=paths["model_freeze"],
        output_directory=tmp_path / "outputs" / "audit-second",
        protocol_identity=None,
    )

    assert result.report["scope"] == {
        "evaluation_split": "test",
        "post_freeze_descriptive_analysis": True,
        "inference_performed": False,
        "threshold_tuning_performed": False,
        "relabeling_performed": False,
        "model_selection_performed": False,
        "runtime_selection_performed": False,
        "performance_claims_supported": False,
    }
    assert result.report["counts"]["confusion_matrix"] == {
        "true_positive": 1,
        "false_positive": 1,
        "true_negative": 4,
        "false_negative": 2,
    }
    distributions = result.report["probability_distributions"]
    assert distributions["by_true_label"]["CLEAR"]["count"] == 5
    assert distributions["by_true_label"]["CROSSING_ALERT"]["count"] == 3
    assert distributions["by_source_category"]["adverse_weather"]["overall"]["count"] == 3
    assert result.report["error_concentration"]["by_source_category"] == {
        "standard": {"false_positives": 1, "false_negatives": 1},
        "adverse_weather": {"false_positives": 0, "false_negatives": 1},
    }
    assert result.report["error_concentration"]["total_error_count"] == 3
    assert result.report["error_concentration"]["all_error_concentration"][
        "top_1_share"
    ] == pytest.approx(2 / 3)
    assert result.report["shortcut_diagnostic"]["sequence_counts"] == {
        "mixed": 2,
        "all_clear": 0,
    }
    assert result.report["boundary_distance"]["false_positives_within_boundary"]["1"] == 1
    assert (
        result.report["hardest_distinct_sequence_examples"]["highest_probability_false_positives"][
            0
        ]["frame_index"]
        == 1
    )
    assert result.report["coverage_replay_candidate"]["sequence_id"] == "test-standard"
    assert result.report["coverage_replay_candidate"]["selection_uses_error_rate"] is False
    assert set(result.report["source_evidence"]) == {
        "manifest",
        "split",
        "fingerprint",
        "model_freeze",
        "identity",
        "quality",
        "raw_predictions",
        "events",
        "environment",
        "summary",
        "receipt",
    }
    assert json.loads(result.json_path.read_text()) == result.report
    markdown = result.markdown_path.read_text()
    assert "performed no inference" in markdown
    assert "Frozen crossing-score distributions" in markdown
    assert "Error concentration" in markdown
    assert "Hardest distinct-sequence examples" in markdown
    assert result.json_path.read_bytes() == second.json_path.read_bytes()
    assert result.markdown_path.read_bytes() == second.markdown_path.read_bytes()


def test_error_analysis_rejects_receipt_covered_row_tampering_without_outputs(
    tmp_path, monkeypatch
):
    paths = _frozen_evidence(tmp_path, monkeypatch)
    raw = paths["evaluation"] / "raw_predictions.jsonl"
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    rows[0]["prediction"] = 1
    raw.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    _reattest(paths, raw)

    with pytest.raises(CrossingErrorAnalysisError, match="violates frozen identity"):
        _generate(paths, tmp_path)

    assert not (tmp_path / "outputs" / "audit").exists()


def test_error_analysis_refuses_overwrite_and_bad_fingerprint(tmp_path, monkeypatch):
    paths = _frozen_evidence(tmp_path, monkeypatch)
    output = tmp_path / "outputs" / "audit"
    output.parent.mkdir(parents=True)
    output.write_text("preserve me", encoding="utf-8")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        _generate(paths, tmp_path)
    assert output.read_text() == "preserve me"

    output.unlink()
    fingerprint = json.loads(paths["fingerprint"].read_text())
    fingerprint["digest"] = "0" * 64
    paths["fingerprint"].write_text(json.dumps(fingerprint), encoding="utf-8")
    with pytest.raises(CrossingErrorAnalysisError, match="fingerprint"):
        _generate(paths, tmp_path)
    assert not output.exists()


def test_analyze_errors_cli_defaults_and_forwarding(tmp_path, monkeypatch, capsys):
    defaults = build_parser().parse_args(["crossing", "analyze-errors"])
    assert defaults.frozen_evaluation.as_posix() == "results/crossing/frozen-test"
    assert defaults.manifest.as_posix() == "data/crossing-v1/manifest.json"
    assert defaults.split.as_posix() == "splits/crossing-v1.json"
    assert defaults.fingerprint.as_posix() == "data/crossing-v1/fingerprint.json"
    assert defaults.model_freeze.as_posix() == "models/crossing-v1-baseline.json"
    assert defaults.output.as_posix() == "reports/crossing_error_analysis"

    captured = {}

    def fake_generate(**kwargs):
        captured.update(kwargs)
        report = {
            "identity": {"evaluated_frames": 8},
            "counts": {"confusion_matrix": {"false_positive": 1, "false_negative": 2}},
            "coverage_replay_candidate": {"sequence_id": "test-standard"},
        }
        output = Path(kwargs["output_directory"])
        return CrossingErrorAnalysisResult(report, output / "report.json", output / "report.md")

    monkeypatch.setattr(cli_module, "generate_crossing_error_analysis", fake_generate)
    output = tmp_path / "report"
    assert (
        main(
            [
                "crossing",
                "analyze-errors",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "complete"
    assert payload["inference_performed"] is False
    assert payload["threshold_tuning_performed"] is False
    assert payload["coverage_replay_sequence_id"] == "test-standard"
    assert captured["frozen_evaluation"] == Path("results/crossing/frozen-test")
    assert captured["fingerprint"] == Path("data/crossing-v1/fingerprint.json")
    assert captured["model_freeze"] == Path("models/crossing-v1-baseline.json")
    assert captured["output_directory"] == output.resolve()


def test_error_analysis_authenticates_receipt_before_source_byte_hash(tmp_path, monkeypatch):
    paths = _frozen_evidence(tmp_path, monkeypatch)
    receipt = json.loads(paths["receipt"].read_text(encoding="utf-8"))
    receipt["quality_gate_passed"] = False
    paths["receipt"].write_text(json.dumps(receipt), encoding="utf-8")
    monkeypatch.setattr(
        error_analysis_module,
        "compute_crossing_fingerprint",
        lambda *_args, **_kwargs: pytest.fail("source bytes must not be hashed first"),
    )

    with pytest.raises(CrossingErrorAnalysisError, match="quality gate"):
        _generate(paths, tmp_path)


def test_error_analysis_requires_stored_quality_gate_true(tmp_path, monkeypatch):
    paths = _frozen_evidence(tmp_path, monkeypatch)
    quality = paths["evaluation"] / "quality.json"
    value = json.loads(quality.read_text(encoding="utf-8"))
    value["quality_gate"]["passed"] = False
    quality.write_text(json.dumps(value), encoding="utf-8")
    _reattest(paths, quality)

    with pytest.raises(CrossingErrorAnalysisError, match="stored frozen TEST quality gate"):
        _generate(paths, tmp_path)


def test_error_analysis_rejects_model_freeze_checkpoint_mismatch(tmp_path, monkeypatch):
    paths = _frozen_evidence(tmp_path, monkeypatch)
    freeze = json.loads(paths["model_freeze"].read_text(encoding="utf-8"))
    freeze["checkpoint"]["sha256"] = "0" * 64
    paths["model_freeze"].write_text(json.dumps(freeze), encoding="utf-8")

    with pytest.raises(CrossingErrorAnalysisError, match=r"checkpoint.*identity mismatch"):
        _generate(paths, tmp_path)


def test_error_analysis_rejects_test_selected_threshold_provenance(tmp_path, monkeypatch):
    paths = _frozen_evidence(tmp_path, monkeypatch)
    identity = paths["evaluation"] / "identity.json"
    value = json.loads(identity.read_text(encoding="utf-8"))
    value["threshold_selection_provenance"] = "selected on TEST data"
    identity.write_text(json.dumps(value), encoding="utf-8")
    _reattest(paths, identity)

    with pytest.raises(CrossingErrorAnalysisError, match="provenance must be validation-only"):
        _generate(paths, tmp_path)


def test_error_analysis_rejects_identity_that_claims_bug_recheck(tmp_path, monkeypatch):
    paths = _frozen_evidence(tmp_path, monkeypatch)
    identity_path = paths["evaluation"] / "identity.json"
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    identity["bug_recheck"] = True
    identity["bug_recheck_reason"] = "conflicts with primary receipt"
    identity_path.write_text(json.dumps(identity), encoding="utf-8")
    _reattest(paths, identity_path)

    with pytest.raises(CrossingErrorAnalysisError, match="frozen evaluation identity mismatch"):
        _generate(paths, tmp_path)


def test_error_analysis_rejects_protected_outputs_and_broken_symlink(tmp_path, monkeypatch):
    paths = _frozen_evidence(tmp_path, monkeypatch)

    for protected in (
        paths["evaluation"] / "audit",
        paths["evaluation"].parent / "other-benchmark-evidence" / "audit",
        paths["manifest"].parent / "frames" / "train" / "audit",
        paths["receipt"].parent / "audit",
    ):
        with pytest.raises(CrossingErrorAnalysisError, match="protected"):
            generate_crossing_error_analysis(
                frozen_evaluation=paths["evaluation"],
                manifest=paths["manifest"],
                split=paths["split"],
                fingerprint=paths["fingerprint"],
                model_freeze=paths["model_freeze"],
                output_directory=protected,
                protocol_identity=None,
            )
        assert not protected.exists()

    output = tmp_path / "outputs" / "audit"
    output.parent.mkdir(parents=True)
    missing_target = tmp_path / "missing-target"
    output.symlink_to(missing_target, target_is_directory=True)
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        _generate(paths, tmp_path)
    assert output.is_symlink()
    assert not missing_target.exists()


def test_error_analysis_rejects_duplicate_json_keys(tmp_path, monkeypatch):
    paths = _frozen_evidence(tmp_path, monkeypatch)
    raw = paths["evaluation"] / "raw_predictions.jsonl"
    lines = raw.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    duplicate = json.dumps(first, sort_keys=True)
    duplicate = duplicate.replace(
        '"sequence_id":', f'"sequence_id": {json.dumps(first["sequence_id"])}, "sequence_id":', 1
    )
    lines[0] = duplicate
    raw.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _reattest(paths, raw)

    with pytest.raises(CrossingErrorAnalysisError, match="duplicate JSON object key"):
        _generate(paths, tmp_path)


def test_error_analysis_rejects_duplicate_receipt_keys(tmp_path, monkeypatch):
    paths = _frozen_evidence(tmp_path, monkeypatch)
    receipt = paths["receipt"]
    value = receipt.read_text(encoding="utf-8")
    value = value.replace('"status": "complete"', '"status": "complete", "status": "complete"')
    receipt.write_text(value, encoding="utf-8")

    with pytest.raises(CrossingErrorAnalysisError, match="duplicate JSON object key"):
        _generate(paths, tmp_path)


def test_error_analysis_staging_failure_leaves_no_visible_bundle(tmp_path, monkeypatch):
    paths = _frozen_evidence(tmp_path, monkeypatch)
    original = error_analysis_module._write_text_fsync
    calls = 0

    def fail_second_write(path, text):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("simulated second-file write failure")
        original(path, text)

    monkeypatch.setattr(error_analysis_module, "_write_text_fsync", fail_second_write)

    with pytest.raises(OSError, match="simulated second-file write failure"):
        _generate(paths, tmp_path)

    output_parent = tmp_path / "outputs"
    assert not (output_parent / "audit").exists()
    assert not list(output_parent.glob(".audit.*.staging"))


def test_error_analysis_atomic_publish_never_replaces_racing_destination(tmp_path, monkeypatch):
    paths = _frozen_evidence(tmp_path, monkeypatch)
    original = error_analysis_module._rename_directory_noreplace
    racing_inode = None

    def create_racing_destination(source, destination):
        nonlocal racing_inode
        destination.mkdir()
        racing_inode = destination.stat().st_ino
        original(source, destination)

    monkeypatch.setattr(
        error_analysis_module, "_rename_directory_noreplace", create_racing_destination
    )

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        _generate(paths, tmp_path)

    output = tmp_path / "outputs" / "audit"
    assert output.stat().st_ino == racing_inode
    assert not list(output.iterdir())
    assert not list(output.parent.glob(".audit.*.staging"))


def test_linux_atomic_publish_uses_linux_at_fdcwd(tmp_path, monkeypatch):
    calls = []

    class FakeRename:
        argtypes = None
        restype = None

        def __call__(self, *args):
            calls.append(args)
            return 0

    class FakeLibc:
        renameat2 = FakeRename()

    monkeypatch.setattr(error_analysis_module.sys, "platform", "linux")
    monkeypatch.setattr(error_analysis_module.ctypes, "CDLL", lambda *_args, **_kwargs: FakeLibc())

    error_analysis_module._rename_directory_noreplace(
        tmp_path / "staging", tmp_path / "destination"
    )

    assert calls == [
        (
            -100,
            bytes(tmp_path / "staging"),
            -100,
            bytes(tmp_path / "destination"),
            1,
        )
    ]


def test_error_analysis_revalidates_receipt_after_rendering(tmp_path, monkeypatch):
    paths = _frozen_evidence(tmp_path, monkeypatch)
    raw = paths["evaluation"] / "raw_predictions.jsonl"
    original = error_analysis_module._markdown

    def mutate_after_render(report):
        rendered = original(report)
        raw.write_text(raw.read_text(encoding="utf-8") + '{"changed": true}\n', encoding="utf-8")
        return rendered

    monkeypatch.setattr(error_analysis_module, "_markdown", mutate_after_render)

    with pytest.raises(CrossingErrorAnalysisError, match="changed during error analysis"):
        _generate(paths, tmp_path)

    assert not (tmp_path / "outputs" / "audit").exists()


def test_error_analysis_binds_model_freeze_before_dataset_hashing(tmp_path, monkeypatch):
    paths = _frozen_evidence(tmp_path, monkeypatch)
    original = error_analysis_module.compute_crossing_fingerprint
    calls = 0

    def mutate_freeze_after_first_dataset_hash(report):
        nonlocal calls
        result = original(report)
        calls += 1
        if calls == 1:
            freeze = json.loads(paths["model_freeze"].read_text(encoding="utf-8"))
            freeze["model"]["parameters"] += 1
            paths["model_freeze"].write_text(json.dumps(freeze), encoding="utf-8")
        return result

    monkeypatch.setattr(
        error_analysis_module,
        "compute_crossing_fingerprint",
        mutate_freeze_after_first_dataset_hash,
    )

    with pytest.raises(CrossingErrorAnalysisError, match="model freeze changed"):
        _generate(paths, tmp_path)

    assert not (tmp_path / "outputs" / "audit").exists()


def test_error_analysis_rejects_valid_bug_recheck_receipt(tmp_path, monkeypatch):
    paths = _frozen_evidence(tmp_path, monkeypatch)
    primary_path = paths["receipt"]
    receipt = json.loads(primary_path.read_text(encoding="utf-8"))
    identity_path = paths["evaluation"] / "identity.json"
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    recheck_path = primary_path.with_name(
        f"{receipt['receipt_identity_sha256']}.recheck-fixture.json"
    )
    identity["receipt_path"] = str(recheck_path)
    identity_path.write_text(json.dumps(identity), encoding="utf-8")
    receipt["bug_recheck"] = True
    receipt["bug_recheck_reason"] = "fixture-only documented recheck"
    receipt["evidence_artifacts"]["identity.json"] = {
        "sha256": sha256_file(identity_path),
        "size_bytes": identity_path.stat().st_size,
    }
    recheck_path.write_text(json.dumps(receipt), encoding="utf-8")

    with pytest.raises(CrossingErrorAnalysisError, match="primary frozen TEST receipt"):
        _generate(paths, tmp_path)


def test_error_analysis_requires_recomputed_quality_gate_true(tmp_path, monkeypatch):
    paths = _frozen_evidence(tmp_path, monkeypatch)
    original = error_analysis_module._recomputed_quality

    def failing_gate(*args, **kwargs):
        quality, events = original(*args, **kwargs)
        quality["quality_gate"]["passed"] = False
        return quality, events

    monkeypatch.setattr(error_analysis_module, "_recomputed_quality", failing_gate)

    with pytest.raises(CrossingErrorAnalysisError, match="recomputed frozen TEST quality gate"):
        _generate(paths, tmp_path)


def test_analyze_errors_cli_missing_inputs_fail_without_output(tmp_path, capsys):
    output = tmp_path / "output"

    assert (
        main(
            [
                "crossing",
                "analyze-errors",
                "--manifest",
                str(tmp_path / "missing-manifest.json"),
                "--split",
                str(tmp_path / "missing-split.json"),
                "--fingerprint",
                str(tmp_path / "missing-fingerprint.json"),
                "--model-freeze",
                str(tmp_path / "missing-model-freeze.json"),
                "--frozen-evaluation",
                str(tmp_path / "missing-evaluation"),
                "--output",
                str(output),
            ]
        )
        == 2
    )
    assert "deadlineai: error:" in capsys.readouterr().err
    assert not output.exists()
