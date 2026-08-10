import json

import pytest

from deadlineai.cli import build_parser, main


def test_missing_dataset_is_helpful_and_produces_nothing(tmp_path, capsys):
    output = tmp_path / "results"
    code = main(
        [
            "benchmark",
            "--manifest",
            str(tmp_path / "missing.json"),
            "--output",
            str(output),
        ]
    )

    captured = capsys.readouterr()
    assert code == 2
    assert "does not include or generate benchmark data" in captured.err
    assert "No benchmark results were produced" in captured.err
    assert not output.exists()


def test_environment_command_outputs_json(capsys):
    assert main(["environment"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert "architecture" in report["machine"]


@pytest.mark.parametrize(
    "arguments",
    [
        ["benchmark", "--deadline-ms", "0"],
        ["benchmark", "--warmup", "-1"],
        ["benchmark", "--runs", "0"],
        ["benchmark", "--cpu-threads", "0"],
        ["benchmark", "--confidence-threshold", "1.1"],
        ["benchmark", "--iou-threshold", "1.1"],
        ["benchmark", "--backend", "unknown"],
    ],
)
def test_cli_argument_validation(arguments):
    with pytest.raises(SystemExit) as exc_info:
        build_parser().parse_args(arguments)
    assert exc_info.value.code == 2


def test_help_is_available(capsys):
    with pytest.raises(SystemExit) as exc_info:
        build_parser().parse_args(["--help"])
    assert exc_info.value.code == 0
    assert "Physical AI" in capsys.readouterr().out


def test_aeb_manifest_is_the_default():
    args = build_parser().parse_args(["benchmark"])

    assert args.manifest.as_posix() == "data/aeb-v1/manifest.json"


def test_m1_report_defaults_to_preserved_local_evidence():
    args = build_parser().parse_args(["report-m1"])

    assert args.results_root.as_posix() == "results/m1_max"
    assert args.json_output.as_posix() == "reports/m1_max_optimization.json"
