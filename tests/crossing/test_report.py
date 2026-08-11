import copy
import hashlib
import json
from pathlib import Path

import pytest

import deadlineai.crossing.report as report_module
from deadlineai.crossing.report import (
    CrossingReportError,
    apply_quality_guardrails,
    generate_crossing_report,
    render_report_plots,
)


def _write_json(path: Path, value: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return path


def _canonical_sha(value: dict) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _rate(numerator: int, denominator: int):
    return numerator / denominator if denominator else None


def _frame_quality(confusion: dict[str, int], *, auprc: float, threshold: float = 0.5):
    tp = confusion["true_positive"]
    fp = confusion["false_positive"]
    tn = confusion["true_negative"]
    fn = confusion["false_negative"]
    evaluated = tp + fp + tn + fn
    recall = _rate(tp, tp + fn)
    specificity = _rate(tn, tn + fp)
    return {
        "evaluated_frames": evaluated,
        "threshold": threshold,
        "confusion_matrix": confusion,
        "positive_labels": tp + fn,
        "negative_labels": tn + fp,
        "positive_predictions": tp + fp,
        "negative_predictions": tn + fn,
        "accuracy": _rate(tp + tn, evaluated),
        "balanced_accuracy": (recall + specificity) / 2,
        "auroc": 0.95,
        "auprc": auprc,
        "precision": _rate(tp, tp + fp),
        "crossing_recall": recall,
        "specificity": specificity,
        "f1": _rate(2 * tp, 2 * tp + fp + fn),
    }


def _event_quality(distinct: int, detected: int):
    return {
        "distinct_events": distinct,
        "detected_events": detected,
        "event_recall": _rate(detected, distinct),
        "false_alert_segments": 1,
        "detection_delay_frames": {"count": detected, "p50": 0.0},
        "detection_delay_ms_nominal": {"count": detected, "p50": 0.0},
    }


def _quality(
    *,
    confusion: dict[str, int] | None = None,
    auprc: float = 0.94,
    detected_events: int = 9,
    quality_gate: bool = False,
):
    selected = confusion or {
        "true_positive": 90,
        "false_positive": 5,
        "true_negative": 95,
        "false_negative": 10,
    }
    standard_confusion = {key: value // 2 for key, value in selected.items()}
    weather_confusion = {key: selected[key] - standard_confusion[key] for key in selected}
    value = {
        "frame": _frame_quality(selected, auprc=auprc),
        "events": _event_quality(10, detected_events),
        "by_source_category": {
            "standard": {
                "frame": _frame_quality(standard_confusion, auprc=auprc),
                "events": _event_quality(5, min(5, detected_events)),
            },
            "adverse_weather": {
                "frame": _frame_quality(weather_confusion, auprc=auprc),
                "events": _event_quality(5, max(0, detected_events - 5)),
            },
        },
    }
    if quality_gate:
        value["quality_gate"] = {"passed": True, "checks": {"fixture": True}}
    return value


def _effective_config(config: dict) -> dict:
    runtime = config["runtime"]
    return {
        "schema_version": config["schema_version"],
        "experiment": config["experiment"],
        "optimization_stage": config["optimization_stage"],
        "evaluation_split": config["evaluation_split"],
        "deadline_ms": config["deadline_ms"],
        "report_deadlines_ms": config["report_deadlines_ms"],
        "warmup": config["warmup"],
        "runs": config["runs"],
        "seed": config["seed"],
        "opencv_threads": config["opencv_threads"],
        "alert_threshold": config["alert_threshold"],
        "model": config["model"],
        "preprocessing": config["preprocessing"],
        "runtime": {
            key: value
            for key, value in runtime.items()
            if key not in {"startup_ns", "conversion_ns", "artifact_path"}
        },
        "identities": config["identities"],
    }


def _benchmark_evidence(
    directory: Path,
    *,
    key: str,
    stage: int,
    mode: str,
    quality: dict,
    p95_ms: float,
    p99_ms: float,
    dataset: dict,
    model: dict,
    preprocessing: dict,
    identities_base: dict,
    artifact_character: str,
    evaluation_split: str,
):
    runtime = {
        "backend": "torch-cpu" if mode in {"eager", "torchscript"} else mode,
        "execution_mode": mode,
        "model_name": "mobilenet_v3_small_crossing",
        "device": "cpu",
        "precision": "fp32",
        "cpu_threads": 1,
        "interop_threads": 1,
        "startup_ns": 100,
        "conversion_ns": 0,
        "artifact_path": f"/evidence/{key}.bin",
        "artifact_sha256": artifact_character * 64,
        "artifact_size_bytes": 1_000_000 + stage,
    }
    identities = {
        **identities_base,
        "runtime_artifact_sha256": runtime["artifact_sha256"],
    }
    receipt_identity = _canonical_sha(
        {
            "schema": "deadlineai-frozen-test-evaluation-receipt-v1",
            "checkpoint_sha256": identities_base["checkpoint_sha256"],
            "dataset_fingerprint_sha256": dataset["digest"],
            "split_sha256": dataset["split_sha256"],
        }
    )
    if evaluation_split == "test":
        identities["frozen_test_evaluation_receipt_identity_sha256"] = receipt_identity
    config = {
        "schema_version": 1,
        "experiment": key,
        "optimization_stage": stage,
        "evaluation_split": evaluation_split,
        "deadline_ms": 20.0,
        "report_deadlines_ms": [20.0, 100.0],
        "warmup": 20,
        "runs": 5,
        "seed": 0,
        "opencv_threads": 10,
        "alert_threshold": 0.5,
        "model": model,
        "preprocessing": preprocessing,
        "runtime": runtime,
        "identities": identities,
        "dataset_identifier": dataset["dataset_identifier"],
        "dataset_fingerprint": dataset,
        "checkpoint_size_bytes": 2_000_000,
        "timing": {
            "clock": "time.perf_counter_ns",
            "jpeg_decode_in_decoded_rgb_to_decision_timing": False,
            "decoded_rgb_to_decision_scope": (
                "decoded RGB through deterministic threshold decision"
            ),
        },
        "frozen_test_evaluation_receipt": (
            {
                "receipt_identity_sha256": receipt_identity,
                "status": "complete",
                "quality_gate_passed": True,
                "bug_recheck": False,
                "path": "/split-anchored/receipt.json",
            }
            if evaluation_split == "test"
            else None
        ),
    }
    config["effective_config_sha256"] = _canonical_sha(_effective_config(config))
    total_frames = 1000
    deadline_rows = [
        {
            "deadline_ms": 20.0,
            "violations": 10,
            "violation_rate": 0.01,
            "violation_percentage": 1.0,
            "crossing_frames": 500,
            "crossing_frame_violations": 5,
            "crossing_frame_violation_rate": 0.01,
        },
        {
            "deadline_ms": 100.0,
            "violations": 0,
            "violation_rate": 0.0,
            "violation_percentage": 0.0,
            "crossing_frames": 500,
            "crossing_frame_violations": 0,
            "crossing_frame_violation_rate": 0.0,
        },
    ]
    summary = {
        "schema_version": 1,
        "run": {
            "experiment": key,
            "optimization_stage": stage,
            "dataset_identifier": dataset["dataset_identifier"],
            "evaluation_split": evaluation_split,
            "evaluated_frames_per_run": 200,
            "evaluated_frames_total": total_frames,
            "quality_scored_run_index": 0,
            "runs": 5,
            "warmup": 20,
            "alert_threshold": 0.5,
            "effective_config_sha256": config["effective_config_sha256"],
            **identities,
        },
        "runtime": runtime,
        "performance": {
            "decoded_rgb_to_decision_latency": {
                "count": total_frames,
                "p50_ms": p95_ms * 0.7,
                "p95_ms": p95_ms,
                "p99_ms": p99_ms,
                "mean_ms": p95_ms * 0.75,
                "min_ms": p95_ms * 0.5,
                "max_ms": p99_ms * 1.2,
            },
            "throughput_fps": 1000.0 / p95_ms,
        },
        "deadline": {
            **deadline_rows[0],
            "timing_scope": "decoded_rgb_to_decision",
            "thresholds": deadline_rows,
        },
        "quality": quality,
        "measurement_notes": {
            "decoded_rgb_to_decision_scope": (
                "shared preprocessing, synchronous raw-logit inference, and deterministic "
                "sigmoid plus checkpoint-threshold decision"
            )
        },
    }
    _write_json(directory / "config.json", config)
    _write_json(directory / "summary.json", summary)
    return config, summary


def _report_fixture(tmp_path: Path):
    dataset = {
        "algorithm": "sha256",
        "dataset_identifier": "crossing-v1@1.0.0",
        "digest": "d" * 64,
        "manifest_sha256": "a" * 64,
        "split_sha256": "b" * 64,
        "frames_sha256": "c" * 64,
        "sequence_count": 8,
        "frame_count": 800,
        "frame_bytes": 123456,
    }
    audit = {
        "schema_version": 1,
        "dataset_identifier": dataset["dataset_identifier"],
        "nominal_fps": 30.0,
        "sequences": 8,
        "frames": 800,
        "by_split": {
            "train": {"sequences": 2, "frames": 400},
            "validation": {"sequences": 2, "frames": 200},
            "test": {"sequences": 4, "frames": 200},
        },
    }
    model = {
        "architecture": "mobilenet_v3_small",
        "input_width": 320,
        "input_height": 128,
        "weights_id": "MobileNet_V3_Small_Weights.IMAGENET1K_V1",
        "output_logits": 1,
        "initialization_seed": 0,
    }
    preprocessing = {
        "width": 320,
        "height": 128,
        "pad_rgb": [124, 116, 104],
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    }
    checkpoint_sha = "e" * 64
    checkpoint_metadata_sha = "f" * 64
    receipt_identity = _canonical_sha(
        {
            "schema": "deadlineai-frozen-test-evaluation-receipt-v1",
            "checkpoint_sha256": checkpoint_sha,
            "dataset_fingerprint_sha256": dataset["digest"],
            "split_sha256": dataset["split_sha256"],
        }
    )
    training_config = {
        "schema_version": 1,
        "model": model,
        "preprocessing": preprocessing,
        "training": {"seed": 0},
        "dataset_fingerprint_sha256": dataset["digest"],
        "split_fingerprint_sha256": dataset["split_sha256"],
        "test_data_used_for_selection": False,
    }
    training_summary = {
        "schema_version": 1,
        "selection_source": "validation_only",
        "best_alert_threshold": 0.5,
        "checkpoint_sha256": checkpoint_sha,
    }
    reference_quality = _quality(quality_gate=True)
    evaluation_identity = {
        "schema_version": 1,
        "evaluation_kind": "frozen_held_out_test",
        "dataset_identifier": dataset["dataset_identifier"],
        "dataset_fingerprint": dataset,
        "evaluation_split": "test",
        "evaluated_frames": 200,
        "evaluated_sequences": ["test-1", "test-2", "test-3", "test-4"],
        "checkpoint_sha256": checkpoint_sha,
        "receipt_identity_sha256": receipt_identity,
        "checkpoint_metadata_sha256": checkpoint_metadata_sha,
        "model": model,
        "preprocessing": preprocessing,
        "alert_threshold": 0.5,
        "device": "cpu",
        "precision": "fp32",
    }
    paths = {
        "dataset_audit": _write_json(tmp_path / "audit.json", audit),
        "dataset_fingerprint": _write_json(tmp_path / "fingerprint.json", dataset),
        "training_config": _write_json(
            tmp_path / "training" / "training_config.json", training_config
        ),
        "training_summary": _write_json(
            tmp_path / "training" / "training_summary.json", training_summary
        ),
        "frozen_evaluation": tmp_path / "evaluation",
        "candidate_metadata": tmp_path / "attempts.json",
        "output_json": tmp_path / "reports" / "report.json",
        "output_markdown": tmp_path / "reports" / "CROSSING_MODEL_ARM_OPTIMIZATION.md",
    }
    _write_json(paths["frozen_evaluation"] / "identity.json", evaluation_identity)
    _write_json(paths["frozen_evaluation"] / "quality.json", reference_quality)
    identities_base = {
        "dataset_fingerprint_sha256": dataset["digest"],
        "manifest_sha256": dataset["manifest_sha256"],
        "split_sha256": dataset["split_sha256"],
        "frames_sha256": dataset["frames_sha256"],
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_metadata_sha256": checkpoint_metadata_sha,
        "model_config_sha256": _canonical_sha(model),
        "model_state_sha256": "1" * 64,
        "preprocessing_config_sha256": _canonical_sha(preprocessing),
    }
    specifications = [
        {
            "key": "eager_fp32",
            "label": "PyTorch eager FP32",
            "optimization_class": "generic",
            "portability": "portable",
            "stage": 0,
            "mode": "eager",
            "quality": _quality(),
            "p95": 10.0,
            "p99": 12.0,
            "character": "2",
        },
        {
            "key": "fast_valid",
            "label": "Fast valid runtime",
            "optimization_class": "arm_relevant",
            "portability": "portable",
            "stage": 2,
            "mode": "onnxruntime",
            "quality": _quality(
                confusion={
                    "true_positive": 89,
                    "false_positive": 5,
                    "true_negative": 95,
                    "false_negative": 11,
                },
                auprc=0.931,
            ),
            "p95": 5.0,
            "p99": 7.0,
            "character": "3",
        },
        {
            "key": "portable_tie",
            "label": "Portable tie",
            "optimization_class": "generic",
            "portability": "portable",
            "stage": 1,
            "mode": "torchscript",
            "quality": _quality(),
            "p95": 6.0,
            "p99": 8.0,
            "character": "4",
        },
        {
            "key": "apple_tie",
            "label": "Apple-specific tie",
            "optimization_class": "arm_relevant",
            "portability": "apple_specific",
            "stage": 1,
            "mode": "torchscript",
            "quality": _quality(),
            "p95": 6.0,
            "p99": 8.0,
            "character": "5",
        },
        {
            "key": "quality_regression",
            "label": "Fast but invalid",
            "optimization_class": "arm_relevant",
            "portability": "portable",
            "stage": 3,
            "mode": "onnxruntime",
            "quality": _quality(
                confusion={
                    "true_positive": 85,
                    "false_positive": 5,
                    "true_negative": 95,
                    "false_negative": 15,
                },
                auprc=0.90,
                detected_events=8,
            ),
            "p95": 3.0,
            "p99": 4.0,
            "character": "6",
        },
    ]
    evidence_root = tmp_path / "evidence" / "validation"
    for specification in specifications:
        _benchmark_evidence(
            evidence_root / specification["key"],
            key=specification["key"],
            stage=specification["stage"],
            mode=specification["mode"],
            quality=specification["quality"],
            p95_ms=specification["p95"],
            p99_ms=specification["p99"],
            dataset=dataset,
            model=model,
            preprocessing=preprocessing,
            identities_base=identities_base,
            artifact_character=specification["character"],
            evaluation_split="validation",
        )
    test_evidence_root = tmp_path / "evidence" / "test"
    for specification in specifications[:2]:
        _benchmark_evidence(
            test_evidence_root / specification["key"],
            key=specification["key"],
            stage=specification["stage"],
            mode=specification["mode"],
            quality=specification["quality"],
            p95_ms=50.0 if specification["key"] == "fast_valid" else 9.0,
            p99_ms=55.0 if specification["key"] == "fast_valid" else 11.0,
            dataset=dataset,
            model=model,
            preprocessing=preprocessing,
            identities_base=identities_base,
            artifact_character=specification["character"],
            evaluation_split="test",
        )
    metadata = {
        "schema_version": 1,
        "reference_key": "eager_fp32",
        "frozen_candidate_key": "fast_valid",
        "test_candidate_keys": ["eager_fp32", "fast_valid"],
        "candidates": [
            {
                "key": specification["key"],
                "label": specification["label"],
                "optimization_class": specification["optimization_class"],
                "portability": specification["portability"],
            }
            for specification in specifications
        ],
        "attempts": [
            {
                "key": "unsupported_prototype",
                "status": "failed",
                "reason": "recorded fixture failure; not benchmark evidence",
            }
        ],
    }
    _write_json(paths["candidate_metadata"], metadata)
    paths["evidence_root"] = evidence_root
    paths["test_evidence_root"] = test_evidence_root
    return paths


def _generate(paths: dict[str, Path]):
    return generate_crossing_report(
        dataset_audit=paths["dataset_audit"],
        dataset_fingerprint=paths["dataset_fingerprint"],
        training_summary=paths["training_summary"],
        training_config=paths["training_config"],
        frozen_evaluation=paths["frozen_evaluation"],
        candidate_metadata=paths["candidate_metadata"],
        evidence_root=paths["evidence_root"],
        test_evidence_root=paths["test_evidence_root"],
        output_json=paths["output_json"],
        output_markdown=paths["output_markdown"],
        render_plots=False,
    )


def test_validation_selects_winner_even_when_test_latency_would_choose_reference(tmp_path):
    paths = _report_fixture(tmp_path)

    result = _generate(paths)

    assert result.report["selection"]["winner_key"] == "fast_valid"


def test_test_guardrail_failure_cannot_promote_a_runner_up(tmp_path):
    paths = _report_fixture(tmp_path)
    summary_path = paths["test_evidence_root"] / "fast_valid" / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["quality"] = _quality(
        confusion={
            "true_positive": 75,
            "false_positive": 5,
            "true_negative": 95,
            "false_negative": 25,
        },
        auprc=0.80,
        detected_events=7,
    )
    _write_json(summary_path, summary)

    result = _generate(paths)

    assert result.report["selection"]["winner_key"] == "fast_valid"
    confirmation = result.report["heldout_test_confirmation"]
    assert confirmation["frozen_candidate_guardrails_passed"] is False
    assert confirmation["reranking_performed"] is False
    assert result.report["selection"]["ranking"] == [
        "fast_valid",
        "portable_tie",
        "apple_tie",
        "eager_fp32",
    ]
    invalid = next(
        candidate
        for candidate in result.report["validation_candidates"]
        if candidate["key"] == "quality_regression"
    )
    assert invalid["valid"] is False
    failed_metrics = {
        check["metric"] for check in invalid["guardrails"]["checks"] if not check["passed"]
    }
    assert {"crossing_recall", "event_recall", "auprc"} <= failed_metrics
    recall_check = next(
        check for check in invalid["guardrails"]["checks"] if check["metric"] == "crossing_recall"
    )
    assert recall_check["reference_raw_counts"] == {
        "true_positive": 90,
        "false_negative": 10,
    }
    assert result.report["attempts"][0]["status"] == "failed"
    confirmation = result.report["heldout_test_confirmation"]
    assert confirmation["reranking_performed"] is False
    assert confirmation["frozen_candidate_key"] == "fast_valid"
    test_rows = {candidate["key"]: candidate for candidate in confirmation["candidates"]}
    assert test_rows["fast_valid"]["performance"]["p95_ms"] == 50.0
    assert test_rows["eager_fp32"]["performance"]["p95_ms"] == 9.0
    assert result.report["selection"]["winner_key"] == "fast_valid"


def test_report_plot_payload_comes_from_selected_evidence_and_is_deterministic(tmp_path):
    paths = _report_fixture(tmp_path)

    first = _generate(paths)
    first_json = first.json_path.read_bytes()
    first_markdown = first.markdown_path.read_bytes()
    second = _generate(paths)

    assert second.json_path.read_bytes() == first_json
    assert second.markdown_path.read_bytes() == first_markdown
    plot_data = first.report["plot_data"]
    selected = next(row for row in plot_data["latency"] if row["key"] == "fast_valid")
    assert selected["p95_ms"] == 5.0
    assert selected["p99_ms"] == 7.0
    assert plot_data["final_confusion_matrix"] == {
        "source_candidate": "fast_valid",
        "source_split": "test",
        "labels": ["CLEAR", "CROSSING_ALERT"],
        "matrix": [[95, 5], [11, 89]],
        "raw_counts": {
            "true_positive": 89,
            "false_positive": 5,
            "true_negative": 95,
            "false_negative": 11,
        },
    }
    assert "Generated only from recorded" in first.markdown_path.read_text()


def test_report_rejects_mixed_split_identity(tmp_path):
    paths = _report_fixture(tmp_path)
    candidate_config_path = paths["evidence_root"] / "fast_valid" / "config.json"
    candidate_config = json.loads(candidate_config_path.read_text())
    candidate_config["identities"]["split_sha256"] = "9" * 64
    _write_json(candidate_config_path, candidate_config)

    with pytest.raises(CrossingReportError, match=r"mixed evidence.*split_sha256"):
        _generate(paths)


def test_report_rejects_test_labeled_evidence_in_validation_set(tmp_path):
    paths = _report_fixture(tmp_path)
    candidate_config_path = paths["evidence_root"] / "fast_valid" / "config.json"
    candidate_config = json.loads(candidate_config_path.read_text())
    candidate_config["evaluation_split"] = "test"
    _write_json(candidate_config_path, candidate_config)

    with pytest.raises(CrossingReportError, match="must use the validation split"):
        _generate(paths)


def test_report_rejects_legacy_ambiguous_latency_key(tmp_path):
    paths = _report_fixture(tmp_path)
    summary_path = paths["evidence_root"] / "eager_fp32" / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["performance"]["end_to_end_latency"] = summary["performance"].pop(
        "decoded_rgb_to_decision_latency"
    )
    _write_json(summary_path, summary)

    with pytest.raises(CrossingReportError, match="decoded-RGB-to-decision latency"):
        _generate(paths)


def test_report_rejects_test_benchmark_without_frozen_receipt(tmp_path):
    paths = _report_fixture(tmp_path)
    config_path = paths["test_evidence_root"] / "eager_fp32" / "config.json"
    config = json.loads(config_path.read_text())
    config["frozen_test_evaluation_receipt"] = None
    _write_json(config_path, config)

    with pytest.raises(CrossingReportError, match="frozen TEST receipt"):
        _generate(paths)


def test_frozen_candidate_key_must_equal_validation_winner(tmp_path):
    paths = _report_fixture(tmp_path)
    metadata = json.loads(paths["candidate_metadata"].read_text())
    metadata["frozen_candidate_key"] = "eager_fp32"
    metadata["test_candidate_keys"] = ["eager_fp32", "fast_valid"]
    _write_json(paths["candidate_metadata"], metadata)

    with pytest.raises(CrossingReportError, match="evidence-derived VALIDATION winner"):
        _generate(paths)


def test_report_requires_explicit_candidate_classification(tmp_path):
    paths = _report_fixture(tmp_path)
    metadata = json.loads(paths["candidate_metadata"].read_text())
    del metadata["candidates"][0]["optimization_class"]
    _write_json(paths["candidate_metadata"], metadata)

    with pytest.raises(CrossingReportError, match="optimization_class"):
        _generate(paths)


def test_guardrail_allows_exact_one_point_recall_drop():
    reference = _quality()
    boundary = _quality(
        confusion={
            "true_positive": 89,
            "false_positive": 5,
            "true_negative": 95,
            "false_negative": 11,
        },
        auprc=0.931,
    )

    guardrails = apply_quality_guardrails(reference, boundary)

    recall = next(check for check in guardrails["checks"] if check["metric"] == "crossing_recall")
    assert recall["observed_drop"] == pytest.approx(0.01)
    assert recall["passed"] is True
    assert guardrails["passed"] is True


def test_plot_renderer_has_targeted_optional_dependency_error(monkeypatch, tmp_path):
    original_import = report_module.importlib.import_module

    def unavailable(name):
        if name == "matplotlib":
            raise ModuleNotFoundError("matplotlib")
        return original_import(name)

    monkeypatch.setattr(report_module.importlib, "import_module", unavailable)

    with pytest.raises(CrossingReportError, match="optional matplotlib"):
        render_report_plots({}, tmp_path)


def test_report_rejects_reference_that_differs_from_frozen_test(tmp_path):
    paths = _report_fixture(tmp_path)
    summary_path = paths["test_evidence_root"] / "eager_fp32" / "summary.json"
    summary = json.loads(summary_path.read_text())
    changed = copy.deepcopy(summary["quality"])
    changed["frame"] = _frame_quality(
        {
            "true_positive": 89,
            "false_positive": 5,
            "true_negative": 95,
            "false_negative": 11,
        },
        auprc=0.931,
    )
    changed["by_source_category"] = _quality(
        confusion={
            "true_positive": 89,
            "false_positive": 5,
            "true_negative": 95,
            "false_negative": 11,
        },
        auprc=0.931,
    )["by_source_category"]
    summary["quality"] = changed
    _write_json(summary_path, summary)

    with pytest.raises(CrossingReportError, match="eager reference frozen TEST"):
        _generate(paths)
