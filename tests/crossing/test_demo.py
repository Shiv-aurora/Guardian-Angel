import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from deadlineai.crossing.data import (
    DEFAULT_SPLIT_RATIOS,
    SPLIT_STRATEGY,
    SplitName,
    compute_crossing_fingerprint,
    iter_frame_records,
    validate_crossing_dataset,
)
from deadlineai.crossing.demo import (
    DemoEvidenceError,
    build_demo_payload,
    create_demo_server,
    render_demo_html,
    resolve_demo_request,
)


def _write_sequence(root: Path, sequence_id: str, labels: tuple[int, ...]) -> Path:
    sequence = root / sequence_id
    sequence.mkdir()
    for index, label in enumerate(labels):
        image = np.full((10, 16, 3), 240 if label else 15, dtype=np.uint8)
        assert cv2.imwrite(str(sequence / f"{index}-{label}.jpg"), image)
    return sequence


def _write_dataset(root: Path) -> tuple[Path, Path]:
    test = _write_sequence(root, "held-out-sequence", (0, 1, 1, 0))
    train = _write_sequence(root, "train-sequence", (0, 1))
    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_name": "crossing-demo-fixture",
                "dataset_version": "1.0.0",
                "nominal_fps": 20.0,
                "sequences": [
                    {
                        "id": "held-out-sequence",
                        "image_sequence": test.name,
                        "source_category": "standard",
                    },
                    {
                        "id": "train-sequence",
                        "image_sequence": train.name,
                        "source_category": "adverse_weather",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    split = root / "split.json"
    split.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_identifier": "crossing-demo-fixture@1.0.0",
                "seed": 19,
                "strategy": SPLIT_STRATEGY,
                "ratios": DEFAULT_SPLIT_RATIOS,
                "splits": {
                    "train": ["train-sequence"],
                    "validation": [],
                    "test": ["held-out-sequence"],
                },
            }
        ),
        encoding="utf-8",
    )
    return manifest, split


def _write_evidence(
    root: Path,
    label: str,
    manifest: Path,
    split: Path,
    *,
    decoded_rgb_to_decision_ns: int,
    inference_ns: int,
) -> Path:
    report = validate_crossing_dataset(manifest, split)
    fingerprint = compute_crossing_fingerprint(report)
    records = tuple(iter_frame_records(report, splits=[SplitName.TEST]))
    directory = root / label.lower()
    directory.mkdir()
    runtime = {
        "backend": "torch-cpu" if label == "BASELINE" else "xnnpack-cpu",
        "execution_mode": "eager" if label == "BASELINE" else "delegated",
        "model_name": "mobilenet_v3_small",
        "device": "cpu",
        "precision": "fp32",
        "cpu_threads": 1,
        "interop_threads": 1,
        "startup_ns": 10,
        "conversion_ns": 0,
        "artifact_path": None,
        "artifact_sha256": ("a" if label == "BASELINE" else "b") * 64,
        "artifact_size_bytes": 10,
    }
    receipt_identity = hashlib.sha256(
        json.dumps(
            {
                "schema": "deadlineai-frozen-test-evaluation-receipt-v1",
                "checkpoint_sha256": "1" * 64,
                "dataset_fingerprint_sha256": fingerprint["digest"],
                "split_sha256": fingerprint["split_sha256"],
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    identities = {
        "dataset_fingerprint_sha256": fingerprint["digest"],
        "manifest_sha256": fingerprint["manifest_sha256"],
        "split_sha256": fingerprint["split_sha256"],
        "frames_sha256": fingerprint["frames_sha256"],
        "checkpoint_sha256": "1" * 64,
        "checkpoint_metadata_sha256": "2" * 64,
        "model_config_sha256": "3" * 64,
        "model_state_sha256": "4" * 64,
        "preprocessing_config_sha256": "5" * 64,
        "runtime_artifact_sha256": runtime["artifact_sha256"],
        "frozen_test_evaluation_receipt_identity_sha256": receipt_identity,
    }
    config = {
        "schema_version": 1,
        "dataset_identifier": report.manifest.identifier,
        "dataset_fingerprint": fingerprint,
        "evaluation_split": "test",
        "deadline_ms": 1.0,
        "alert_threshold": 0.6,
        "model": {
            "architecture": "mobilenet_v3_small",
            "input_width": 320,
            "input_height": 128,
            "weights_id": "MobileNet_V3_Small_Weights.IMAGENET1K_V1",
            "output_logits": 1,
            "initialization_seed": 0,
        },
        "preprocessing": {
            "width": 320,
            "height": 128,
            "pad_rgb": [124, 116, 104],
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "identities": identities,
        "runtime": runtime,
        "timing": {
            "clock": "time.perf_counter_ns",
            "jpeg_decode_in_decoded_rgb_to_decision_timing": False,
            "decoded_rgb_to_decision_scope": (
                "decoded RGB through deterministic threshold decision"
            ),
        },
        "frozen_test_evaluation_receipt": {
            "receipt_identity_sha256": receipt_identity,
            "status": "complete",
            "quality_gate_passed": True,
            "bug_recheck": False,
            "path": "/split-anchored/receipt.json",
        },
    }
    summary = {
        "schema_version": 1,
        "run": {"evaluation_split": "test", "evaluated_frames_per_run": len(records)},
        "runtime": runtime,
        "deadline": {"timing_scope": "decoded_rgb_to_decision"},
        "measurement_notes": {
            "decoded_rgb_to_decision_scope": (
                "shared preprocessing, synchronous inference, and deterministic decision"
            )
        },
    }
    environment = {
        "schema_version": 1,
        "benchmark_runtime": {
            "backend": runtime["backend"],
            "execution_mode": runtime["execution_mode"],
            "device": runtime["device"],
            "precision": runtime["precision"],
            "dataset_fingerprint_sha256": fingerprint["digest"],
        },
    }
    raw = []
    for record in records:
        probability = 0.9 if record.label else 0.1
        raw.append(
            {
                "run_index": 0,
                "sequence_id": record.sequence_id,
                "frame_index": record.frame_index,
                "source_frame": record.path.name,
                "source_category": record.source_category.value,
                "split": record.split.value,
                "label": record.label,
                "probability": probability,
                "state": "CROSSING_ALERT" if probability >= 0.6 else "CLEAR",
                "alert_threshold": 0.6,
                "preprocessing_ns": decoded_rgb_to_decision_ns - inference_ns - 10,
                "inference_ns": inference_ns,
                "decision_ns": 10,
                "decoded_rgb_to_decision_ns": decoded_rgb_to_decision_ns,
            }
        )
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (directory / "environment.json").write_text(json.dumps(environment), encoding="utf-8")
    (directory / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (directory / "summary.csv").write_text("metric,value\n", encoding="utf-8")
    (directory / "events.jsonl").write_text("", encoding="utf-8")
    (directory / "raw_frames.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in raw),
        encoding="utf-8",
    )
    return directory


def _fixture(tmp_path: Path):
    manifest, split = _write_dataset(tmp_path)
    baseline = _write_evidence(
        tmp_path,
        "BASELINE",
        manifest,
        split,
        decoded_rgb_to_decision_ns=2_000_000,
        inference_ns=1_500_000,
    )
    optimized = _write_evidence(
        tmp_path,
        "OPTIMIZED",
        manifest,
        split,
        decoded_rgb_to_decision_ns=600_000,
        inference_ns=400_000,
    )
    return manifest, split, baseline, optimized


def _rewrite_json(path: Path, mutate) -> None:
    value = json.loads(path.read_text(encoding="utf-8"))
    mutate(value)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_payload_is_aligned_deterministic_and_contains_recorded_toggle_evidence(tmp_path):
    manifest, split, baseline, optimized = _fixture(tmp_path)

    payload = build_demo_payload(
        manifest,
        split,
        baseline,
        optimized,
        "held-out-sequence",
        deadline_ms=1.0,
    )
    public = payload.to_dict()

    assert public["evaluation_split"] == "test"
    assert public["nominal_fps"] == 20.0
    assert public["selected_deadline_ms"] == 1.0
    assert set(public["runs"]) == {"BASELINE", "OPTIMIZED"}
    assert public["runs"]["BASELINE"]["backend"] == "torch-cpu"
    assert public["runs"]["OPTIMIZED"]["execution_mode"] == "delegated"
    assert len(public["frames"]) == 4
    frame = public["frames"][1]
    assert frame["sequence_time_seconds"] == 0.05
    assert frame["ground_truth_state"] == "CROSSING_ALERT"
    assert frame["measurements"]["BASELINE"]["deadline_status"] == "MISSED"
    assert frame["measurements"]["OPTIMIZED"]["deadline_status"] == "MET"
    assert frame["measurements"]["BASELINE"]["decoded_rgb_to_decision_latency_ms"] == 2.0
    assert "evidence_directory" not in public["runs"]["BASELINE"]
    assert render_demo_html(payload) == render_demo_html(payload)
    assert "BASELINE" in render_demo_html(payload)


def test_demo_html_has_synchronized_playback_and_parallel_arm_runtime_panels(tmp_path):
    manifest, split, baseline, optimized = _fixture(tmp_path)
    payload = build_demo_payload(manifest, split, baseline, optimized, "held-out-sequence")

    page = render_demo_html(payload)

    assert "▶ PLAY" in page
    assert "PyTorch eager" in page
    assert "ExecuTorch / XNNPACK" in page
    assert "ARM CPU BASELINE" in page
    assert "ARM-OPTIMIZED XNNPACK" in page
    assert '"CROSSING DETECTED · "+path' in page
    assert "First alert" in page
    assert "REACTION SLOW-MO · 75&times;" in page
    assert "SAME DECISION" in page
    assert "REACTION_SCALE=75" in page
    assert "DATA.nominal_fps" in page
    assert 'id="baselineFrame"' in page
    assert 'id="optimizedFrame"' in page


def test_http_routes_serve_only_page_payload_and_declared_source_jpegs(tmp_path, monkeypatch):
    manifest, split, baseline, optimized = _fixture(tmp_path)
    payload = build_demo_payload(manifest, split, baseline, optimized, "held-out-sequence")
    page = resolve_demo_request(payload, "/")
    assert page.status == 200
    assert b"Guardian Angel" in page.body

    expected = (tmp_path / "held-out-sequence" / "1-1.jpg").read_bytes()
    image = resolve_demo_request(payload, "/frames/1.jpg")
    assert image.status == 200
    assert image.content_type == "image/jpeg"
    assert image.body == expected
    assert resolve_demo_request(payload, "/frames/../manifest.json").status == 404
    assert resolve_demo_request(payload, "/frames/%2e%2e/manifest.json").status == 404
    assert resolve_demo_request(payload, "/frames/999.jpg").status == 404

    captured = {}

    class FakeServer:
        def __init__(self, address, handler):
            captured["address"] = address
            captured["handler"] = handler

    monkeypatch.setattr("deadlineai.crossing.demo._DemoServer", FakeServer)
    server = create_demo_server(payload)
    assert captured["address"] == ("127.0.0.1", 0)
    assert server.payload is payload


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda value: value.update(evaluation_split="validation"), "not produced on"),
        (
            lambda value: value["model"].update(input_width=224),
            "model identities differ",
        ),
        (
            lambda value: value.update(alert_threshold=0.5),
            "threshold differs from frozen config",
        ),
    ],
)
def test_rejects_non_test_or_nonidentical_evidence(tmp_path, mutation, message):
    manifest, split, baseline, optimized = _fixture(tmp_path)
    _rewrite_json(optimized / "config.json", mutation)

    with pytest.raises(DemoEvidenceError, match=message):
        build_demo_payload(manifest, split, baseline, optimized, "held-out-sequence")


def test_rejects_non_test_sequence_and_missing_run_zero_frame(tmp_path):
    manifest, split, baseline, optimized = _fixture(tmp_path)
    with pytest.raises(DemoEvidenceError, match="belongs to train"):
        build_demo_payload(manifest, split, baseline, optimized, "train-sequence")

    lines = (optimized / "raw_frames.jsonl").read_text(encoding="utf-8").splitlines()
    (optimized / "raw_frames.jsonl").write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(DemoEvidenceError, match="frame order/identity"):
        build_demo_payload(manifest, split, baseline, optimized, "held-out-sequence")


def test_rejects_legacy_ambiguous_raw_timing_key(tmp_path):
    manifest, split, baseline, optimized = _fixture(tmp_path)
    lines = [json.loads(line) for line in (optimized / "raw_frames.jsonl").read_text().splitlines()]
    lines[0]["total_ns"] = lines[0].pop("decoded_rgb_to_decision_ns")
    (optimized / "raw_frames.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in lines), encoding="utf-8"
    )

    with pytest.raises(DemoEvidenceError, match="decoded_rgb_to_decision_ns"):
        build_demo_payload(manifest, split, baseline, optimized, "held-out-sequence")


def test_rejects_test_evidence_without_passing_frozen_receipt(tmp_path):
    manifest, split, baseline, optimized = _fixture(tmp_path)
    _rewrite_json(
        optimized / "config.json",
        lambda value: value["frozen_test_evaluation_receipt"].update(quality_gate_passed=False),
    )

    with pytest.raises(DemoEvidenceError, match="completed, passing frozen TEST receipt"):
        build_demo_payload(manifest, split, baseline, optimized, "held-out-sequence")


def test_rejects_run_zero_alignment_difference_and_incomplete_evidence(tmp_path):
    manifest, split, baseline, optimized = _fixture(tmp_path)
    lines = [json.loads(line) for line in (optimized / "raw_frames.jsonl").read_text().splitlines()]
    lines[0]["source_category"] = "adverse_weather"
    (optimized / "raw_frames.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in lines), encoding="utf-8"
    )
    with pytest.raises(DemoEvidenceError, match="frame order/identity"):
        build_demo_payload(manifest, split, baseline, optimized, "held-out-sequence")

    (optimized / "summary.csv").unlink()
    with pytest.raises(DemoEvidenceError, match="incomplete"):
        build_demo_payload(manifest, split, baseline, optimized, "held-out-sequence")
