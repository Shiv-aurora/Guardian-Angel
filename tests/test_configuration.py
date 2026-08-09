from pathlib import Path

from deadlineai.cli import _benchmark_config, build_parser
from deadlineai.configuration import load_benchmark_config

REPOSITORY = Path(__file__).resolve().parents[1]


def test_frozen_baseline_config_is_cpu_fp32_stage_zero(tmp_path):
    config = load_benchmark_config(
        REPOSITORY / "configs" / "baseline.toml",
        manifest=tmp_path / "manifest.json",
        output=tmp_path / "results",
    )

    assert config.experiment == "baseline"
    assert config.optimization_stage == 0
    assert config.backend == "torch-cpu"
    assert config.device == "cpu"
    assert config.precision == "fp32"
    assert config.model_name == "ssdlite320_mobilenet_v3_large"
    assert config.weights_id == "SSDLite320_MobileNet_V3_Large_Weights.COCO_V1"
    assert config.deadline_ms == 100.0
    assert config.report_deadlines_ms == (50.0, 100.0, 150.0, 200.0)
    assert config.confidence_threshold == 0.5
    assert config.iou_threshold == 0.5
    assert config.warmup == 20
    assert config.runs == 5
    assert config.cpu_threads == 1
    assert config.warning_region.x_min == 0.15
    assert config.critical_region.x_min == 0.30


def test_canonical_baseline_cli_loads_frozen_toml(tmp_path):
    manifest = tmp_path / "manifest.json"
    output = tmp_path / "baseline"
    args = build_parser().parse_args(
        [
            "benchmark",
            "--manifest",
            str(manifest),
            "--config",
            str(REPOSITORY / "configs" / "baseline.toml"),
            "--output",
            str(output),
        ]
    )

    config = _benchmark_config(args)

    assert config.manifest == manifest
    assert config.output == output
    assert config.config_path == (REPOSITORY / "configs" / "baseline.toml").resolve()
    assert config.backend == "torch-cpu"
    assert config.precision == "fp32"


def test_cli_can_override_primary_and_reported_deadlines(tmp_path):
    args = build_parser().parse_args(
        [
            "benchmark",
            "--manifest",
            str(tmp_path / "manifest.json"),
            "--deadline-ms",
            "75",
            "--report-deadlines-ms",
            "50",
            "75",
            "125",
        ]
    )

    config = _benchmark_config(args)

    assert config.deadline_ms == 75.0
    assert config.report_deadlines_ms == (50.0, 75.0, 125.0)
