import json
from pathlib import Path

import pytest

from deadlineai.crossing.cross_platform import (
    CrossPlatformReportError,
    build_cross_platform_report,
    write_cross_platform_report,
)


def _summary(*, experiment, backend, threads, p95, split_sha="split"):
    latency = {
        "count": 2,
        "min_ms": p95,
        "max_ms": p95,
        "mean_ms": p95,
        "p50_ms": p95,
        "p95_ms": p95,
        "p99_ms": p95,
    }
    quality = {
        "frame": {
            "confusion_matrix": {
                "true_positive": 1,
                "false_positive": 0,
                "true_negative": 1,
                "false_negative": 0,
            },
            "crossing_recall": 1.0,
            "f1": 1.0,
        },
        "events": {"event_recall": 1.0, "detected_events": 1, "distinct_events": 1},
        "by_source_category": {
            "standard": {"frame": {"crossing_recall": 1.0}},
            "adverse_weather": {"frame": {"crossing_recall": 0.5}},
        },
    }
    return {
        "schema_version": 1,
        "run": {
            "experiment": experiment,
            "dataset_fingerprint_sha256": "dataset",
            "dataset_identifier": "crossing-v1@1.0.0",
            "split_sha256": split_sha,
            "frames_sha256": "frames",
            "checkpoint_sha256": "checkpoint",
            "checkpoint_metadata_sha256": "checkpoint-metadata",
            "model_config_sha256": "model-config",
            "model_state_sha256": "model-state",
            "preprocessing_config_sha256": "preprocess",
            "alert_threshold": 0.8,
            "evaluation_split": "test",
            "evaluated_frames_per_run": 2,
            "runs": 1,
            "warmup": 1,
        },
        "runtime": {
            "backend": backend,
            "execution_mode": "eager" if backend == "torch-cpu" else "executorch-xnnpack",
            "cpu_threads": threads,
            "precision": "fp32",
            "artifact_path": "/home/test/deadlineai/results/crossing/artifacts/model.pte",
        },
        "performance": {
            "decoded_rgb_to_decision_latency": latency,
            "throughput_fps": 1000 / p95,
            "observed_wall_throughput_fps": 900 / p95,
        },
        "memory": {"peak_process_rss_bytes": 100 * 2**20},
        "deadline": {
            "timing_scope": "decoded_rgb_to_decision",
            "thresholds": [
                {"deadline_ms": 5.0, "violations": int(p95 > 5) * 2},
                {"deadline_ms": 10.0, "violations": int(p95 > 10) * 2},
                {"deadline_ms": 20.0, "violations": 0},
            ],
        },
        "quality": quality,
    }


def _write_evidence(
    path: Path, *, experiment, backend, threads, p95, states=None, split_sha="split"
):
    path.mkdir()
    summary = _summary(
        experiment=experiment,
        backend=backend,
        threads=threads,
        p95=p95,
        split_sha=split_sha,
    )
    environment = {
        "machine": {"architecture": "arm64"},
        "operating_system": {"system": "TestOS"},
        "python": {"version": "3.13"},
        "dependencies": {"torch": "2", "torchvision": "0.1"},
    }
    (path / "summary.json").write_text(json.dumps(summary))
    (path / "environment.json").write_text(json.dumps(environment))
    (path / "config.json").write_text("{}")
    (path / "events.jsonl").write_text("{}\n")
    (path / "summary.csv").write_text("metric,value\n")
    states = states or ("CLEAR", "CROSSING_ALERT")
    rows = []
    for index, (label, state, probability) in enumerate(
        zip((0, 1), states, (0.1, 0.9), strict=True)
    ):
        rows.append(
            json.dumps(
                {
                    "run_index": 0,
                    "sequence_id": "sequence",
                    "frame_index": index,
                    "source_frame": f"{index}-{label}.jpg",
                    "label": label,
                    "state": state,
                    "probability": probability,
                }
            )
        )
    (path / "raw_frames.jsonl").write_text("\n".join(rows) + "\n")
    return path


def test_cross_platform_report_selects_fastest_quality_preserving_candidate_and_plots(tmp_path):
    m1_eager = _write_evidence(
        tmp_path / "m1-eager", experiment="m1-eager", backend="torch-cpu", threads=1, p95=10
    )
    m1_optimized = _write_evidence(
        tmp_path / "m1-et", experiment="m1-et", backend="executorch", threads=2, p95=2
    )
    graviton_eager = _write_evidence(
        tmp_path / "g-eager", experiment="g-eager", backend="torch-cpu", threads=1, p95=8
    )
    graviton_t1 = _write_evidence(
        tmp_path / "g-et-t1", experiment="g-et-t1", backend="executorch", threads=1, p95=3
    )
    graviton_t2 = _write_evidence(
        tmp_path / "g-et-t2", experiment="g-et-t2", backend="executorch", threads=2, p95=1.5
    )
    run_root = tmp_path / "run-root"
    (run_root / "run").mkdir(parents=True)
    (run_root / "run" / "lscpu.json").write_text('{"lscpu": []}')
    aws_run = tmp_path / "aws-run.json"
    aws_run.write_text(
        json.dumps(
            {
                "hardware": {
                    "instance_type": "c8g.xlarge",
                    "graviton_generation": "Graviton4",
                    "vcpu_count": 4,
                    "memory_mib": 8192,
                    "ami": "Amazon Linux",
                    "root_ebs": {"size_gib": 40},
                },
                "timing": {"elapsed_hours": 1.0},
                "cost": {"estimated_compute_plus_ebs_usd": 0.2},
            }
        )
    )

    report = build_cross_platform_report(
        m1_eager=m1_eager,
        m1_optimized=m1_optimized,
        graviton_eager=graviton_eager,
        graviton_candidates=[graviton_t1, graviton_t2],
        graviton_run_root=run_root,
        aws_run_metadata=aws_run,
    )

    assert report["graviton"]["selected"]["metrics"]["cpu_threads"] == 2
    assert report["graviton"]["gain"]["p95_speedup"] == pytest.approx(8 / 1.5)
    assert report["conclusion"]["reproduction"] == "strongly_reproduced"
    assert report["m1"]["prediction_agreement"]["state_mismatches"] == 0
    assert (
        report["graviton"]["platform"]["runtime"]["artifact_path"]
        == "results/crossing/artifacts/model.pte"
    )

    json_path, markdown_path, plots = write_cross_platform_report(
        report,
        json_path=tmp_path / "report.json",
        markdown_path=tmp_path / "report.md",
        plots_directory=tmp_path / "plots",
    )
    assert json_path.is_file()
    assert "within-platform" in markdown_path.read_text()
    assert len(plots) == 8
    assert all(path.is_file() for path in plots)

    _, _, repeated_plots = write_cross_platform_report(
        report,
        json_path=tmp_path / "report-repeat.json",
        markdown_path=tmp_path / "report-repeat.md",
        plots_directory=tmp_path / "plots-repeat",
    )
    assert [path.read_bytes() for path in plots] == [path.read_bytes() for path in repeated_plots]
    assert all(
        not any(line.endswith((b" ", b"\t")) for line in path.read_bytes().splitlines())
        for path in plots
    )


def test_cross_platform_report_rejects_mixed_frozen_identity(tmp_path):
    common = _write_evidence(
        tmp_path / "m1-eager", experiment="m1-eager", backend="torch-cpu", threads=1, p95=10
    )
    changed = _write_evidence(
        tmp_path / "m1-et",
        experiment="m1-et",
        backend="executorch",
        threads=2,
        p95=2,
        split_sha="different",
    )
    graviton = _write_evidence(
        tmp_path / "g-eager", experiment="g-eager", backend="torch-cpu", threads=1, p95=8
    )
    candidate = _write_evidence(
        tmp_path / "g-et", experiment="g-et", backend="executorch", threads=2, p95=1.5
    )
    run_root = tmp_path / "run-root"
    (run_root / "run").mkdir(parents=True)
    (run_root / "run" / "lscpu.json").write_text("{}")

    with pytest.raises(CrossPlatformReportError, match="mixed dataset/model"):
        build_cross_platform_report(
            m1_eager=common,
            m1_optimized=changed,
            graviton_eager=graviton,
            graviton_candidates=[candidate],
            graviton_run_root=run_root,
        )
