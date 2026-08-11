import json
from types import SimpleNamespace

import pytest

import deadlineai.cli as cli_module
from deadlineai.cli import build_parser, main


def _write_crossing_fixture(tmp_path):
    sequences = []
    for number, labels in enumerate(([0, 1], [0, 0], [0, 1, 1], [0])):
        sequence_id = f"sequence-{number}"
        directory = tmp_path / "source" / sequence_id
        directory.mkdir(parents=True)
        for index, label in enumerate(labels):
            (directory / f"{index}-{label}.jpg").write_bytes(
                f"{sequence_id}-{index}-{label}".encode()
            )
        sequences.append(
            {
                "id": sequence_id,
                "image_sequence": directory.relative_to(tmp_path).as_posix(),
                "source_category": "standard",
            }
        )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_name": "crossing-v1",
                "dataset_version": "1.0.0",
                "nominal_fps": 30.0,
                "sequences": sequences,
            }
        ),
        encoding="utf-8",
    )
    return manifest


def test_crossing_cli_defaults_point_to_full_source_and_frozen_metadata():
    prepare = build_parser().parse_args(["crossing", "prepare"])
    split = build_parser().parse_args(["crossing", "split"])
    validate = build_parser().parse_args(["crossing", "validate"])

    assert prepare.archive.as_posix().endswith("DVS_PedX_CARLA_FULL.tar.xz")
    assert prepare.extraction_root.as_posix() == "data/source/dvs-pedx/full-extracted"
    assert prepare.output.as_posix() == "data/crossing-v1"
    assert prepare.overwrite_extracted is False
    assert split.manifest.as_posix() == "data/crossing-v1/manifest.json"
    assert split.output.as_posix() == "splits/crossing-v1.json"
    assert validate.manifest == split.manifest
    assert validate.split == split.output
    assert validate.decode_images is False


def test_crossing_prepare_json_reports_real_preparer_fields(monkeypatch, tmp_path, capsys):
    prepared = SimpleNamespace(
        manifest=tmp_path / "manifest.json",
        archive=tmp_path / "source.tar.xz",
        source_root=tmp_path / "source",
        sequence_count=198,
        frame_count=178_200,
        negative_frame_count=150_000,
        positive_frame_count=28_200,
        crossing_event_count=80,
        category_counts={
            "standard": {"sequences": 117, "frames": 105_300},
            "adverse_weather": {"sequences": 81, "frames": 72_900},
        },
        published_count_discrepancies={},
        written_frame_count=178_200,
        reused_frame_count=0,
    )
    captured = {}

    def fake_prepare(**kwargs):
        captured.update(kwargs)
        return prepared

    monkeypatch.setattr(cli_module, "prepare_crossing_v1", fake_prepare)

    assert main(["crossing", "prepare", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["status"] == "PREPARED"
    assert payload["sequences"] == 198
    assert payload["category_counts"]["adverse_weather"]["sequences"] == 81
    assert captured["overwrite_extracted"] is False


def test_crossing_split_validate_audit_and_fingerprint_json_lifecycle(tmp_path, capsys):
    manifest = _write_crossing_fixture(tmp_path)
    split = tmp_path / "crossing-v1.json"

    assert (
        main(
            [
                "crossing",
                "split",
                "--manifest",
                str(manifest),
                "--output",
                str(split),
                "--seed",
                "12",
                "--json",
            ]
        )
        == 0
    )
    split_payload = json.loads(capsys.readouterr().out)
    assert split_payload["status"] == "SPLIT"
    assert sum(split_payload["sequence_counts"].values()) == 4
    assert split.is_file()

    # Identical regeneration is idempotent; a conflicting frozen seed is not overwritten.
    assert (
        main(
            [
                "crossing",
                "split",
                "--manifest",
                str(manifest),
                "--output",
                str(split),
                "--seed",
                "12",
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        main(
            [
                "crossing",
                "split",
                "--manifest",
                str(manifest),
                "--output",
                str(split),
                "--seed",
                "13",
                "--json",
            ]
        )
        == 2
    )
    assert "refusing to replace nonmatching split" in capsys.readouterr().err

    common = ["--manifest", str(manifest), "--split", str(split), "--json"]
    assert main(["crossing", "validate", *common]) == 0
    validation = json.loads(capsys.readouterr().out)
    assert validation == {
        "dataset_identifier": "crossing-v1@1.0.0",
        "decoded_images": False,
        "frames": 8,
        "sequences": 4,
        "status": "VALID",
    }

    assert main(["crossing", "audit", *common]) == 0
    audit = json.loads(capsys.readouterr().out)
    assert audit["status"] == "AUDIT"
    assert audit["positive_frames"] == 3
    assert audit["crossing_events"] == 2

    assert main(["crossing", "fingerprint", *common]) == 0
    fingerprint = json.loads(capsys.readouterr().out)
    assert fingerprint["status"] == "FINGERPRINT"
    assert fingerprint["frame_count"] == 8
    assert len(fingerprint["digest"]) == 64
    assert "files" not in fingerprint


def test_crossing_validate_forwards_explicit_decode_flag(monkeypatch, tmp_path, capsys):
    calls = []
    report = SimpleNamespace(manifest=SimpleNamespace(identifier="crossing-v1@1.0.0"))

    def fake_validate(manifest, split, *, decode_images):
        calls.append((manifest, split, decode_images))
        return report

    monkeypatch.setattr(cli_module, "validate_crossing_dataset", fake_validate)
    monkeypatch.setattr(
        cli_module,
        "audit_crossing_dataset",
        lambda _report: {"sequences": 2, "frames": 4},
    )

    assert (
        main(
            [
                "crossing",
                "validate",
                "--manifest",
                str(tmp_path / "manifest.json"),
                "--split",
                str(tmp_path / "split.json"),
                "--decode-images",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["decoded_images"] is True
    assert calls[0][2] is True


@pytest.mark.parametrize("command", ["validate", "audit", "fingerprint"])
def test_crossing_read_commands_return_nonzero_for_missing_inputs(command, tmp_path, capsys):
    code = main(
        [
            "crossing",
            command,
            "--manifest",
            str(tmp_path / "missing-manifest.json"),
            "--split",
            str(tmp_path / "missing-split.json"),
            "--json",
        ]
    )

    assert code == 2
    assert capsys.readouterr().err.startswith("INVALID:")


def test_crossing_train_defaults_to_cpu_and_forwards_frozen_fingerprints(
    tmp_path, monkeypatch, capsys
):
    report = SimpleNamespace(manifest=SimpleNamespace(identifier="crossing-v1@fixture"))
    fingerprint = {"digest": "a" * 64, "split_sha256": "b" * 64}
    captured = {}

    monkeypatch.setattr(
        cli_module,
        "validate_crossing_dataset",
        lambda manifest, split, *, decode_images: report,
    )
    monkeypatch.setattr(cli_module, "compute_crossing_fingerprint", lambda value: fingerprint)

    def fake_train(value, **kwargs):
        captured["report"] = value
        captured.update(kwargs)
        return SimpleNamespace(
            output_directory=tmp_path / "training",
            checkpoint_path=tmp_path / "training" / "best.pt",
            checkpoint_sha256="c" * 64,
            validation_predictions_path=tmp_path / "training" / "validation_predictions.jsonl",
            best_alert_threshold=0.61,
            best_epoch=4,
            training_elapsed_s=12.5,
        )

    monkeypatch.setattr(cli_module, "train_crossing_model", fake_train)
    code = main(
        [
            "crossing",
            "train",
            "--manifest",
            str(tmp_path / "manifest.json"),
            "--split",
            str(tmp_path / "split.json"),
            "--output",
            str(tmp_path / "training"),
            "--epochs",
            "7",
            "--batch-size",
            "8",
            "--lr",
            "0.002",
            "--wd",
            "0.0002",
            "--patience",
            "3",
            "--specificity",
            "0.9",
            "--flip",
            "0.25",
            "--workers",
            "2",
            "--train-stride",
            "4",
            "--input-width",
            "160",
            "--input-height",
            "96",
        ]
    )

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["checkpoint_sha256"] == "c" * 64
    assert payload["alert_threshold"] == 0.61
    assert payload["training_elapsed_s"] == 12.5
    assert payload["validation_predictions"].endswith("validation_predictions.jsonl")
    assert payload["device"] == "cpu"
    assert captured["report"] is report
    assert captured["training"].device == "cpu"
    assert captured["training"].epochs == 7
    assert captured["training"].train_frame_stride == 4
    assert captured["model_config"].input_width == 160
    assert captured["preprocessing"].height == 96
    assert captured["dataset_fingerprint_sha256"] == "a" * 64
    assert captured["split_fingerprint_sha256"] == "b" * 64


def test_crossing_evaluate_requires_fingerprint_and_enables_only_explicit_bug_recheck(
    tmp_path, monkeypatch, capsys
):
    report = SimpleNamespace(manifest=SimpleNamespace(identifier="crossing-v1@fixture"))
    fingerprint = {
        "status": "FINGERPRINT",
        "digest": "d" * 64,
        "split_sha256": "e" * 64,
    }
    fingerprint_path = tmp_path / "fingerprint.json"
    fingerprint_path.write_text(json.dumps(fingerprint), encoding="utf-8")
    captured = {}
    monkeypatch.setattr(
        cli_module,
        "validate_crossing_dataset",
        lambda manifest, split, *, decode_images: report,
    )

    def fake_evaluate(value, supplied, config):
        captured.update(report=value, fingerprint=supplied, config=config)
        return SimpleNamespace(
            output_directory=tmp_path / "evaluation",
            receipt_path=tmp_path / "receipts" / "receipt.json",
            quality_gate_passed=True,
            quality={"frame": {"threshold": 0.47}},
        )

    monkeypatch.setattr(cli_module, "run_frozen_test_evaluation", fake_evaluate)
    code = main(
        [
            "crossing",
            "evaluate",
            "--manifest",
            str(tmp_path / "manifest.json"),
            "--split",
            str(tmp_path / "split.json"),
            "--fingerprint",
            str(fingerprint_path),
            "--checkpoint",
            str(tmp_path / "best.pt"),
            "--output",
            str(tmp_path / "evaluation"),
            "--bug-recheck-reason",
            "corrected JPEG decoder bug",
        ]
    )

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["device"] == "cpu"
    assert payload["alert_threshold"] == 0.47
    assert payload["threshold_source"] == "frozen_checkpoint_metadata"
    assert captured["report"] is report
    assert captured["fingerprint"] == {
        "digest": "d" * 64,
        "split_sha256": "e" * 64,
    }
    assert captured["config"].bug_recheck is True
    assert captured["config"].bug_recheck_reason == "corrected JPEG decoder bug"


def test_crossing_benchmark_builds_test_only_cpu_runtime_factory(tmp_path, monkeypatch, capsys):
    artifact = tmp_path / "crossing.ts"
    captured = {}
    sentinel_factory = object()

    def fake_build(config):
        captured["runtime_config"] = config
        return sentinel_factory

    def fake_benchmark(config, *, runtime_factory):
        captured["benchmark_config"] = config
        captured["factory"] = runtime_factory
        return SimpleNamespace(
            output_directory=(tmp_path / "benchmark").resolve(),
            summary={
                "runtime": {
                    "backend": "torch-cpu",
                    "device": "cpu",
                    "precision": "fp32",
                },
                "run": {
                    "evaluation_split": config.evaluation_split.value,
                    "evaluated_frames_total": 12,
                    "alert_threshold": 0.58,
                },
            },
        )

    monkeypatch.setattr(cli_module, "build_crossing_runtime_factory", fake_build)
    monkeypatch.setattr(cli_module, "run_crossing_benchmark", fake_benchmark)
    code = main(
        [
            "crossing",
            "benchmark",
            "--checkpoint",
            str(tmp_path / "best.pt"),
            "--output",
            str(tmp_path / "benchmark"),
            "--evaluation-split",
            "validation",
            "--backend",
            "torch-cpu",
            "--execution-mode",
            "torchscript",
            "--artifact",
            str(artifact),
            "--cpu-threads",
            "4",
            "--interop-threads",
            "1",
            "--warmup",
            "3",
            "--runs",
            "2",
            "--deadline-ms",
            "15",
        ]
    )

    captured_output = capsys.readouterr()
    payload = json.loads(captured_output.out)
    assert code == 0
    assert payload["summary"].endswith("benchmark/summary.json")
    assert payload["device"] == "cpu"
    assert payload["evaluation_split"] == "validation"
    assert "fresh CLI process" in captured_output.err
    runtime_config = captured["runtime_config"]
    assert runtime_config.backend == "torch-cpu"
    assert runtime_config.execution_mode == "torchscript"
    assert runtime_config.artifact_path == artifact
    assert runtime_config.cpu_threads == 4
    benchmark_config = captured["benchmark_config"]
    assert benchmark_config.evaluation_split.value == "validation"
    assert benchmark_config.warmup == 3
    assert benchmark_config.runs == 2
    assert benchmark_config.deadline_ms == 15.0
    assert captured["factory"] is sentinel_factory


@pytest.mark.parametrize("command", ["train", "evaluate", "benchmark"])
def test_crossing_production_commands_refuse_existing_output_before_expensive_work(
    command, tmp_path, monkeypatch, capsys
):
    output = tmp_path / "existing"
    output.mkdir()
    (output / "sentinel").write_text("keep", encoding="utf-8")

    def forbidden(*args, **kwargs):
        raise AssertionError("expensive work must not start")

    monkeypatch.setattr(cli_module, "validate_crossing_dataset", forbidden)
    monkeypatch.setattr(cli_module, "build_crossing_runtime_factory", forbidden)
    common = ["crossing", command, "--output", str(output)]
    if command == "evaluate":
        common.extend(
            [
                "--fingerprint",
                str(tmp_path / "fingerprint.json"),
                "--checkpoint",
                str(tmp_path / "best.pt"),
            ]
        )
    elif command == "benchmark":
        common.extend(["--checkpoint", str(tmp_path / "best.pt")])

    assert main(common) == 2
    assert (output / "sentinel").read_text(encoding="utf-8") == "keep"
    assert "refusing to overwrite" in capsys.readouterr().err


def test_crossing_device_and_backend_relevance_are_validated(tmp_path, capsys):
    parser = build_parser()
    train = parser.parse_args(["crossing", "train", "--output", str(tmp_path / "train")])
    assert train.device == "cpu"
    assert train.input_width == 320
    assert train.input_height == 128
    benchmark = parser.parse_args(
        [
            "crossing",
            "benchmark",
            "--checkpoint",
            "best.pt",
            "--output",
            "benchmark",
        ]
    )
    assert benchmark.evaluation_split == "validation"
    receipt = tmp_path / "frozen-test-receipt.json"
    test_benchmark = parser.parse_args(
        [
            "crossing",
            "benchmark",
            "--checkpoint",
            "best.pt",
            "--output",
            "benchmark",
            "--evaluation-split",
            "test",
            "--frozen-test-receipt",
            str(receipt),
        ]
    )
    assert test_benchmark.frozen_test_receipt == receipt
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "crossing",
                "benchmark",
                "--checkpoint",
                "best.pt",
                "--output",
                "benchmark",
                "--evaluation-split",
                "train",
            ]
        )
    capsys.readouterr()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "crossing",
                "evaluate",
                "--fingerprint",
                "fingerprint.json",
                "--checkpoint",
                "best.pt",
                "--output",
                "evaluation",
                "--device",
                "mps",
            ]
        )
    capsys.readouterr()

    code = main(
        [
            "crossing",
            "benchmark",
            "--checkpoint",
            "best.pt",
            "--output",
            str(tmp_path / "benchmark"),
            "--backend",
            "onnxruntime-cpu",
        ]
    )
    assert code == 2
    assert "requires --artifact" in capsys.readouterr().err


def test_crossing_benchmark_executorch_requires_explicit_cpu_threads(tmp_path, capsys):
    base = [
        "crossing",
        "benchmark",
        "--checkpoint",
        "best.pt",
        "--backend",
        "executorch-xnnpack",
        "--artifact",
        "model.pte",
    ]

    assert main([*base, "--output", str(tmp_path / "missing-threads")]) == 2
    assert "requires explicit --cpu-threads" in capsys.readouterr().err

    assert (
        main(
            [
                *base,
                "--output",
                str(tmp_path / "unsupported-interop"),
                "--cpu-threads",
                "1",
                "--interop-threads",
                "1",
            ]
        )
        == 2
    )
    assert "omit --interop-threads" in capsys.readouterr().err


def test_crossing_build_artifact_is_train_only_and_forwards_bounded_controls(
    tmp_path, monkeypatch, capsys
):
    captured = {}
    output = tmp_path / "int8-bundle"
    artifact = output / "model.int8.pte"

    def fake_build(config):
        captured["config"] = config
        return SimpleNamespace(
            backend=config.backend,
            output_directory=output,
            artifact_path=artifact,
            artifact_sha256="a" * 64,
            metadata_path=output / "model.int8.pte.int8.json",
            build_evidence_path=output / "build.json",
            dataset_fingerprint_sha256="b" * 64,
            checkpoint_binding_sha256="c" * 64,
        )

    monkeypatch.setattr(cli_module, "build_crossing_int8_artifact", fake_build)
    code = main(
        [
            "crossing",
            "build-artifact",
            "--checkpoint",
            str(tmp_path / "best.pt"),
            "--output",
            str(output),
            "--backend",
            "executorch-xnnpack-int8",
            "--max-calibration-samples",
            "64",
            "--calibration-stride",
            "3",
            "--per-tensor-weights",
        ]
    )

    assert code == 0
    config = captured["config"]
    assert config.backend == "executorch-xnnpack-int8"
    assert config.max_calibration_samples == 64
    assert config.calibration_stride == 3
    assert config.per_channel is False
    payload = json.loads(capsys.readouterr().out)
    assert payload["calibration_split"] == "train"
    assert payload["artifact"] == str(artifact)


def test_crossing_build_artifact_requires_onnx_source_and_refuses_existing_output(
    tmp_path, monkeypatch, capsys
):
    def forbidden(config):
        raise AssertionError("must not build")

    monkeypatch.setattr(cli_module, "build_crossing_int8_artifact", forbidden)

    assert (
        main(
            [
                "crossing",
                "build-artifact",
                "--checkpoint",
                str(tmp_path / "best.pt"),
                "--output",
                str(tmp_path / "onnx-int8"),
                "--backend",
                "onnxruntime-int8",
            ]
        )
        == 2
    )
    assert "requires --source-onnx" in capsys.readouterr().err

    existing = tmp_path / "existing"
    existing.mkdir()
    assert (
        main(
            [
                "crossing",
                "build-artifact",
                "--checkpoint",
                str(tmp_path / "best.pt"),
                "--output",
                str(existing),
                "--backend",
                "executorch-xnnpack-int8",
            ]
        )
        == 2
    )
    assert "refusing to overwrite" in capsys.readouterr().err


def test_crossing_report_and_demo_defaults_are_canonical_and_strict(tmp_path, capsys):
    parser = build_parser()
    report = parser.parse_args(["crossing", "report"])

    assert report.dataset_audit.as_posix() == "data/crossing-v1/audit.json"
    assert report.dataset_fingerprint.as_posix() == "data/crossing-v1/fingerprint.json"
    assert report.training_summary.as_posix().endswith("training-final/training_summary.json")
    assert report.training_config.as_posix().endswith("training-final/training_config.json")
    assert report.model_freeze.as_posix() == "models/crossing-v1-baseline.json"
    assert report.frozen_evaluation.as_posix() == "results/crossing/frozen-test"
    assert report.candidate_metadata.as_posix() == "configs/crossing_candidates.json"
    assert report.validation_evidence_root.as_posix() == "results/crossing/validation-final"
    assert report.test_evidence_root.as_posix() == "results/crossing/test"
    assert report.screen_evidence_root is None
    assert report.no_plots is False

    with pytest.raises(SystemExit):
        parser.parse_args(["crossing", "demo"])
    capsys.readouterr()
    demo = parser.parse_args(
        [
            "crossing",
            "demo",
            "--baseline-evidence",
            str(tmp_path / "baseline"),
            "--optimized-evidence",
            str(tmp_path / "optimized"),
            "--sequence-id",
            "held-out-sequence",
        ]
    )
    assert demo.manifest.as_posix() == "data/crossing-v1/manifest.json"
    assert demo.split.as_posix() == "splits/crossing-v1.json"
    assert demo.port == 8000
    assert demo.no_open is False

    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "crossing",
                "demo",
                "--baseline-evidence",
                "baseline",
                "--optimized-evidence",
                "optimized",
                "--sequence-id",
                "test-sequence",
                "--port",
                "0",
            ]
        )


def test_crossing_report_forwards_explicit_evidence_and_no_plots(tmp_path, monkeypatch, capsys):
    captured = {}
    json_output = tmp_path / "report.json"
    markdown_output = tmp_path / "report.md"

    def fake_generate(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            report={
                "identity": {"timing_scope": "decoded_rgb_to_decision"},
                "selection": {"winner_key": "xnnpack", "source_split": "validation"},
                "heldout_test_confirmation": {
                    "source_split": "test",
                    "reranking_performed": False,
                },
                "exploratory_validation_screens": {"rows": [{"key": "screen-eager-t2"}]},
            },
            json_path=json_output.resolve(),
            markdown_path=markdown_output.resolve(),
            plot_paths=(),
        )

    monkeypatch.setattr(cli_module, "generate_crossing_report", fake_generate)
    arguments = [
        "crossing",
        "report",
        "--dataset-audit",
        str(tmp_path / "audit.json"),
        "--dataset-fingerprint",
        str(tmp_path / "fingerprint.json"),
        "--training-summary",
        str(tmp_path / "training-summary.json"),
        "--training-config",
        str(tmp_path / "training-config.json"),
        "--frozen-evaluation",
        str(tmp_path / "frozen-test"),
        "--candidate-metadata",
        str(tmp_path / "candidates.json"),
        "--validation-evidence-root",
        str(tmp_path / "validation"),
        "--test-evidence-root",
        str(tmp_path / "test"),
        "--screen-evidence-root",
        str(tmp_path / "screen"),
        "--json-output",
        str(json_output),
        "--markdown-output",
        str(markdown_output),
        "--no-plots",
    ]

    assert main(arguments) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "confirmation_split": "test",
        "json_output": str(json_output.resolve()),
        "markdown_output": str(markdown_output.resolve()),
        "plots": [],
        "screen_count": 1,
        "selection_split": "validation",
        "status": "complete",
        "test_reranking_performed": False,
        "timing_scope": "decoded_rgb_to_decision",
        "winner_key": "xnnpack",
    }
    assert captured["dataset_audit"] == tmp_path / "audit.json"
    assert captured["evidence_root"] == tmp_path / "validation"
    assert captured["test_evidence_root"] == tmp_path / "test"
    assert captured["screen_evidence_root"] == tmp_path / "screen"
    assert captured["render_plots"] is False
    assert captured["output_json"] == json_output.resolve()
    assert captured["output_markdown"] == markdown_output.resolve()


def test_crossing_report_refuses_existing_or_overlapping_outputs_before_generation(
    tmp_path, monkeypatch, capsys
):
    existing = tmp_path / "report.json"
    existing.write_text("preserve", encoding="utf-8")

    def forbidden(**kwargs):
        raise AssertionError("report generation must not start")

    monkeypatch.setattr(cli_module, "generate_crossing_report", forbidden)
    assert (
        main(
            [
                "crossing",
                "report",
                "--json-output",
                str(existing),
                "--markdown-output",
                str(tmp_path / "report.md"),
                "--no-plots",
            ]
        )
        == 2
    )
    assert existing.read_text(encoding="utf-8") == "preserve"
    assert "refusing to overwrite" in capsys.readouterr().err

    same = tmp_path / "same"
    assert (
        main(
            [
                "crossing",
                "report",
                "--json-output",
                str(same),
                "--markdown-output",
                str(same),
                "--no-plots",
            ]
        )
        == 2
    )
    assert "must be distinct" in capsys.readouterr().err


def test_crossing_demo_builds_test_replay_and_honors_no_open(tmp_path, monkeypatch, capsys):
    captured = {}
    payload = SimpleNamespace(
        dataset_identifier="crossing-v1@1.0.0",
        sequence_id="test-sequence",
        frames=({"frame_index": 0}, {"frame_index": 1}),
    )

    def fake_build(*args, **kwargs):
        captured["build_args"] = args
        captured["build_kwargs"] = kwargs
        return payload

    def fake_serve(value, **kwargs):
        captured["served_payload"] = value
        captured["serve_kwargs"] = kwargs

    monkeypatch.setattr(cli_module, "build_demo_payload", fake_build)
    monkeypatch.setattr(cli_module, "serve_demo", fake_serve)
    assert (
        main(
            [
                "crossing",
                "demo",
                "--manifest",
                str(tmp_path / "manifest.json"),
                "--split",
                str(tmp_path / "split.json"),
                "--baseline-evidence",
                str(tmp_path / "baseline"),
                "--optimized-evidence",
                str(tmp_path / "optimized"),
                "--sequence-id",
                "test-sequence",
                "--deadline-ms",
                "20",
                "--port",
                "8123",
                "--no-open",
            ]
        )
        == 0
    )

    assert captured["build_args"] == (
        tmp_path / "manifest.json",
        tmp_path / "split.json",
        tmp_path / "baseline",
        tmp_path / "optimized",
        "test-sequence",
    )
    assert captured["build_kwargs"] == {"deadline_ms": 20.0}
    assert captured["served_payload"] is payload
    assert captured["serve_kwargs"] == {
        "host": "127.0.0.1",
        "port": 8123,
        "open_browser": False,
    }
    output = json.loads(capsys.readouterr().out)
    assert output["evaluation_split"] == "test"
    assert output["timing_scope"] == "decoded_rgb_to_decision"
    assert output["inference"] is False
    assert output["browser_open"] is False
