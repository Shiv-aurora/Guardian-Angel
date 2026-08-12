"""Guardian Angel command-line interface over the stable ``deadlineai`` namespace."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from deadlineai import __version__
from deadlineai.benchmark import BenchmarkConfig, run_benchmark
from deadlineai.competition_evidence import (
    EvidenceVerificationError,
    render_verification,
    verify_evidence_package,
)
from deadlineai.configuration import load_benchmark_config
from deadlineai.crossing.artifacts import (
    CrossingINT8ArtifactBuildConfig,
    build_crossing_int8_artifact,
)
from deadlineai.crossing.benchmark import (
    CrossingBenchmarkConfig,
    run_crossing_benchmark,
)
from deadlineai.crossing.data import (
    DEFAULT_SPLIT_SEED,
    CrossingDataError,
    SplitName,
    audit_crossing_dataset,
    build_stratified_split,
    compute_crossing_fingerprint,
    load_crossing_sources,
    validate_crossing_dataset,
    write_split_definition,
)
from deadlineai.crossing.demo import build_demo_payload, serve_demo
from deadlineai.crossing.error_analysis import generate_crossing_error_analysis
from deadlineai.crossing.evaluation import (
    FrozenTestEvaluationConfig,
    run_frozen_test_evaluation,
)
from deadlineai.crossing.model import CrossingModelConfig
from deadlineai.crossing.prepare import prepare_crossing_v1
from deadlineai.crossing.preprocess import PreprocessConfig
from deadlineai.crossing.report import generate_crossing_report
from deadlineai.crossing.runtime.factory import (
    CrossingRuntimeFactoryConfig,
    build_crossing_runtime_factory,
)
from deadlineai.crossing.training import TrainingConfig, train_crossing_model
from deadlineai.dataset import DatasetError
from deadlineai.dataset_tools import (
    audit_dataset,
    compute_dataset_fingerprint,
    validate_dataset_files,
)
from deadlineai.decision import NormalizedRegion
from deadlineai.environment import collect_environment
from deadlineai.logging_utils import configure_logging
from deadlineai.prepare import prepare_aeb_v1
from deadlineai.report import generate_m1_report


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return parsed


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def _tcp_port(value: str) -> int:
    parsed = int(value)
    if not 1 <= parsed <= 65535:
        raise argparse.ArgumentTypeError("must be between 1 and 65535")
    return parsed


def _nonnegative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return parsed


def _probability(value: str) -> float:
    parsed = float(value)
    if not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return parsed


def _region(values: Sequence[float]) -> NormalizedRegion:
    return NormalizedRegion(*values)


def _invoked_program_name() -> str:
    """Return the public executable name while preserving module/test compatibility."""
    return "guardian-angel" if Path(sys.argv[0]).name == "guardian-angel" else "deadlineai"


def build_parser(*, prog: str = "deadlineai") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description=(
            "Guardian Angel — Millisecond pedestrian awareness for EVs. "
            "Arm-optimized pedestrian-crossing perception for the Physical AI track."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    benchmark = subparsers.add_parser(
        "benchmark",
        help="run the baseline benchmark against an external dataset",
    )
    benchmark.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/aeb-v1/manifest.json"),
        help="dataset manifest (default: data/aeb-v1/manifest.json)",
    )
    benchmark.add_argument("--config", type=Path, help="strict benchmark TOML configuration")
    benchmark.add_argument(
        "--backend",
        choices=["torch-cpu", "onnxruntime-cpu"],
        default=None,
        help="inference backend; Phase 1 provides an explicit CPU backend only",
    )
    benchmark.add_argument("--deadline-ms", type=_positive_float)
    benchmark.add_argument(
        "--report-deadlines-ms",
        nargs="+",
        type=_positive_float,
        help="additional latency budgets reported alongside the primary deadline",
    )
    benchmark.add_argument("--warmup", type=_nonnegative_int)
    benchmark.add_argument("--runs", type=_positive_int)
    benchmark.add_argument("--cpu-threads", type=_positive_int)
    benchmark.add_argument("--interop-threads", type=_positive_int)
    benchmark.add_argument("--preprocess-mode", choices=["baseline", "direct-tensor"])
    benchmark.add_argument("--execution-mode", choices=["eager", "torchscript", "onnxruntime"])
    benchmark.add_argument("--confidence-threshold", type=_probability)
    benchmark.add_argument("--iou-threshold", type=_probability)
    benchmark.add_argument("--seed", type=int)
    benchmark.add_argument(
        "--warning-region",
        nargs=4,
        type=float,
        metavar=("X_MIN", "Y_MIN", "X_MAX", "Y_MAX"),
        default=None,
    )
    benchmark.add_argument(
        "--critical-region",
        nargs=4,
        type=float,
        metavar=("X_MIN", "Y_MIN", "X_MAX", "Y_MAX"),
        default=None,
    )
    benchmark.add_argument(
        "--output",
        type=Path,
        help="new or empty evidence directory (default: results/<UTC run id>)",
    )

    validate = subparsers.add_parser(
        "validate-dataset", help="validate a manifest and every referenced input file"
    )
    validate.add_argument("--manifest", type=Path, required=True)

    dataset = subparsers.add_parser(
        "dataset", help="validate, audit, or fingerprint external benchmark inputs"
    )
    dataset_subparsers = dataset.add_subparsers(dest="dataset_command", required=True)
    for command_name, command_help in (
        ("validate", "validate structure and video-relative bounds without inference"),
        ("audit", "summarize media, labels, events, and telemetry without inference"),
        ("fingerprint", "compute a canonical SHA-256 over every dataset source file"),
    ):
        command = dataset_subparsers.add_parser(command_name, help=command_help)
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    prepare = dataset_subparsers.add_parser(
        "prepare-aeb-v1",
        help="reconstruct aeb-v1 metadata from the verified official DVS-PedX CARLA sample",
    )
    prepare.add_argument(
        "--archive",
        type=Path,
        default=Path("data/source/dvs-pedx/downloads/DVS_PedX_CARLA_SAMPLE.tar.xz"),
    )
    prepare.add_argument(
        "--extraction-root",
        type=Path,
        default=Path("data/source/dvs-pedx/extracted"),
    )
    prepare.add_argument("--output", type=Path, default=Path("data/aeb-v1"))
    prepare.add_argument("--force", action="store_true")
    prepare.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    crossing = subparsers.add_parser(
        "crossing",
        help="prepare, train, evaluate, and benchmark the crossing task",
    )
    crossing_subparsers = crossing.add_subparsers(dest="crossing_command", required=True)

    crossing_prepare = crossing_subparsers.add_parser(
        "prepare", help="verify and selectively prepare the full DVS-PedX CARLA RGB source"
    )
    crossing_prepare.add_argument(
        "--archive",
        type=Path,
        default=Path("data/source/dvs-pedx/downloads/DVS_PedX_CARLA_FULL.tar.xz"),
    )
    crossing_prepare.add_argument(
        "--extraction-root",
        type=Path,
        default=Path("data/source/dvs-pedx/full-extracted"),
    )
    crossing_prepare.add_argument("--output", type=Path, default=Path("data/crossing-v1"))
    crossing_prepare.add_argument(
        "--overwrite-extracted",
        action="store_true",
        help="replace extracted RGB frames with verified archive bytes",
    )
    crossing_prepare.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    crossing_split = crossing_subparsers.add_parser(
        "split", help="freeze a deterministic sequence-level stratified split"
    )
    crossing_split.add_argument(
        "--manifest", type=Path, default=Path("data/crossing-v1/manifest.json")
    )
    crossing_split.add_argument("--output", type=Path, default=Path("splits/crossing-v1.json"))
    crossing_split.add_argument("--seed", type=_nonnegative_int, default=DEFAULT_SPLIT_SEED)
    crossing_split.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    for command_name, command_help in (
        ("validate", "validate frame sources and frozen split integrity without a model"),
        ("audit", "summarize labels, events, categories, and splits without a model"),
        ("fingerprint", "hash manifest, split, and every source frame byte"),
    ):
        command = crossing_subparsers.add_parser(command_name, help=command_help)
        command.add_argument(
            "--manifest", type=Path, default=Path("data/crossing-v1/manifest.json")
        )
        command.add_argument("--split", type=Path, default=Path("splits/crossing-v1.json"))
        if command_name == "validate":
            command.add_argument(
                "--decode-images",
                action="store_true",
                help="decode every JPEG and validate per-sequence dimensions",
            )
        command.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    crossing_train = crossing_subparsers.add_parser(
        "train", help="train MobileNetV3 Small using only TRAIN and validation sequences"
    )
    crossing_train.add_argument(
        "--manifest", type=Path, default=Path("data/crossing-v1/manifest.json")
    )
    crossing_train.add_argument("--split", type=Path, default=Path("splits/crossing-v1.json"))
    crossing_train.add_argument("--output", type=Path, required=True)
    crossing_train.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    crossing_train.add_argument("--epochs", type=_positive_int, default=20)
    crossing_train.add_argument("--batch-size", type=_positive_int, default=64)
    crossing_train.add_argument(
        "--learning-rate", "--lr", dest="learning_rate", type=_positive_float, default=1e-3
    )
    crossing_train.add_argument(
        "--weight-decay", "--wd", dest="weight_decay", type=_nonnegative_float, default=1e-4
    )
    crossing_train.add_argument("--patience", type=_positive_int, default=5)
    crossing_train.add_argument("--specificity", type=_probability, default=0.95)
    crossing_train.add_argument("--flip", type=_probability, default=0.5)
    crossing_train.add_argument("--seed", type=_nonnegative_int, default=20260810)
    crossing_train.add_argument("--workers", type=_nonnegative_int, default=0)
    crossing_train.add_argument("--train-stride", type=_positive_int, default=1)
    crossing_train.add_argument("--input-width", type=_positive_int, default=320)
    crossing_train.add_argument("--input-height", type=_positive_int, default=128)

    crossing_evaluate = crossing_subparsers.add_parser(
        "evaluate", help="perform the auditable one-time frozen held-out TEST evaluation"
    )
    crossing_evaluate.add_argument(
        "--manifest", type=Path, default=Path("data/crossing-v1/manifest.json")
    )
    crossing_evaluate.add_argument("--split", type=Path, default=Path("splits/crossing-v1.json"))
    crossing_evaluate.add_argument("--fingerprint", type=Path, required=True)
    crossing_evaluate.add_argument("--checkpoint", type=Path, required=True)
    crossing_evaluate.add_argument("--output", type=Path, required=True)
    crossing_evaluate.add_argument(
        "--receipt-directory",
        type=Path,
        help=(
            "optional receipt mirror; authoritative TEST receipts remain anchored beside the "
            "frozen split file"
        ),
    )
    crossing_evaluate.add_argument("--device", choices=["cpu"], default="cpu")
    crossing_evaluate.add_argument("--batch-size", type=_positive_int, default=64)
    crossing_evaluate.add_argument("--workers", type=_nonnegative_int, default=0)
    crossing_evaluate.add_argument(
        "--bug-recheck-reason",
        help="explicit justification for a new evaluation after a primary receipt exists",
    )

    crossing_error_analysis = crossing_subparsers.add_parser(
        "analyze-errors",
        help="audit immutable frozen TEST predictions without inference or tuning",
    )
    crossing_error_analysis.add_argument(
        "--frozen-evaluation",
        type=Path,
        default=Path("results/crossing/frozen-test"),
        help="receipt-protected frozen TEST evaluation directory",
    )
    crossing_error_analysis.add_argument(
        "--manifest", type=Path, default=Path("data/crossing-v1/manifest.json")
    )
    crossing_error_analysis.add_argument(
        "--split", type=Path, default=Path("splits/crossing-v1.json")
    )
    crossing_error_analysis.add_argument(
        "--fingerprint",
        type=Path,
        default=Path("data/crossing-v1/fingerprint.json"),
        help="frozen dataset fingerprint JSON authenticated and recomputed during analysis",
    )
    crossing_error_analysis.add_argument(
        "--model-freeze",
        type=Path,
        default=Path("models/crossing-v1-baseline.json"),
        help="tracked pre-TEST model, checkpoint, preprocessing, and threshold freeze",
    )
    crossing_error_analysis.add_argument(
        "--output",
        type=Path,
        default=Path("reports/crossing_error_analysis"),
        help="new atomic report-bundle directory containing report.json and report.md",
    )

    crossing_benchmark = crossing_subparsers.add_parser(
        "benchmark",
        help="benchmark crossing VALIDATION or receipt-gated frozen TEST on a CPU backend",
    )
    crossing_benchmark.add_argument(
        "--manifest", type=Path, default=Path("data/crossing-v1/manifest.json")
    )
    crossing_benchmark.add_argument("--split", type=Path, default=Path("splits/crossing-v1.json"))
    crossing_benchmark.add_argument("--checkpoint", type=Path, required=True)
    crossing_benchmark.add_argument("--output", type=Path, required=True)
    crossing_benchmark.add_argument(
        "--evaluation-split",
        choices=["validation", "test"],
        default="validation",
        help=(
            "benchmark VALIDATION while selecting an implementation; use TEST only for "
            "the canonical frozen baseline/final comparison"
        ),
    )
    crossing_benchmark.add_argument(
        "--frozen-test-receipt",
        type=Path,
        help="required completed, split-anchored evaluation receipt for TEST benchmarking",
    )
    crossing_benchmark.add_argument(
        "--backend",
        choices=[
            "torch-cpu",
            "onnxruntime-cpu",
            "executorch-xnnpack",
            "executorch-xnnpack-int8",
            "onnxruntime-int8",
        ],
        default="torch-cpu",
    )
    crossing_benchmark.add_argument("--device", choices=["cpu"], default="cpu")
    crossing_benchmark.add_argument("--execution-mode", choices=["eager", "torchscript"])
    crossing_benchmark.add_argument(
        "--cpu-threads",
        type=_positive_int,
        help=(
            "CPU worker count; required for ExecuTorch and reset/getter-verified before PTE load"
        ),
    )
    crossing_benchmark.add_argument(
        "--interop-threads",
        type=_positive_int,
        help="PyTorch/ONNX interop count; unsupported and must be omitted for ExecuTorch",
    )
    crossing_benchmark.add_argument("--warmup", type=_nonnegative_int, default=20)
    crossing_benchmark.add_argument("--runs", type=_positive_int, default=5)
    crossing_benchmark.add_argument("--deadline-ms", type=_positive_float, default=20.0)
    crossing_benchmark.add_argument(
        "--report-deadlines-ms",
        nargs="+",
        type=_positive_float,
        default=(5.0, 10.0, 20.0, 30.0, 50.0, 100.0),
    )
    crossing_benchmark.add_argument(
        "--artifact",
        type=Path,
        help=(
            "TorchScript/ONNX/.pte artifact path, or the verified INT8 artifact directory; "
            "required by non-PyTorch backends"
        ),
    )
    crossing_benchmark.add_argument("--exporter", choices=["dynamo", "legacy"])
    crossing_benchmark.add_argument("--seed", type=_nonnegative_int, default=0)
    crossing_benchmark.add_argument("--experiment", default="baseline")
    crossing_benchmark.add_argument("--optimization-stage", type=_nonnegative_int, default=0)

    crossing_artifact = crossing_subparsers.add_parser(
        "build-artifact",
        help="build a checkpoint-bound static INT8 artifact using TRAIN frames only",
    )
    crossing_artifact.add_argument(
        "--manifest", type=Path, default=Path("data/crossing-v1/manifest.json")
    )
    crossing_artifact.add_argument("--split", type=Path, default=Path("splits/crossing-v1.json"))
    crossing_artifact.add_argument("--checkpoint", type=Path, required=True)
    crossing_artifact.add_argument("--output", type=Path, required=True)
    crossing_artifact.add_argument(
        "--backend",
        choices=["onnxruntime-int8", "executorch-xnnpack-int8"],
        required=True,
    )
    crossing_artifact.add_argument(
        "--source-onnx",
        type=Path,
        help="required checkpoint-bound FP32 ONNX source for onnxruntime-int8",
    )
    crossing_artifact.add_argument("--max-calibration-samples", type=_positive_int, default=128)
    crossing_artifact.add_argument("--calibration-stride", type=_positive_int, default=1)
    crossing_artifact.add_argument(
        "--per-tensor-weights",
        action="store_true",
        help="use per-tensor weights instead of the default per-channel static INT8 scheme",
    )

    crossing_report = crossing_subparsers.add_parser(
        "report",
        help="select on VALIDATION and report receipt-gated held-out TEST confirmation",
    )
    crossing_report.add_argument(
        "--dataset-audit",
        type=Path,
        default=Path("data/crossing-v1/audit.json"),
        help="frozen crossing dataset composition JSON",
    )
    crossing_report.add_argument(
        "--dataset-fingerprint",
        type=Path,
        default=Path("data/crossing-v1/fingerprint.json"),
        help="frozen combined dataset/split/frame SHA-256 JSON",
    )
    crossing_report.add_argument(
        "--training-summary",
        type=Path,
        default=Path("results/crossing/training-final/training_summary.json"),
        help="validation-selected training summary JSON",
    )
    crossing_report.add_argument(
        "--training-config",
        type=Path,
        default=Path("results/crossing/training-final/training_config.json"),
        help="effective frozen training configuration JSON",
    )
    crossing_report.add_argument(
        "--model-freeze",
        type=Path,
        default=Path("models/crossing-v1-baseline.json"),
        help="pre-TEST model/checkpoint/threshold freeze record",
    )
    crossing_report.add_argument(
        "--frozen-evaluation",
        type=Path,
        default=Path("results/crossing/frozen-test"),
        help="receipt-protected frozen TEST quality evidence directory",
    )
    crossing_report.add_argument(
        "--candidate-metadata",
        type=Path,
        default=Path("configs/crossing_candidates.json"),
        help="explicit candidate classification and frozen-winner metadata JSON",
    )
    crossing_report.add_argument(
        "--validation-evidence-root",
        type=Path,
        default=Path("results/crossing/validation-final"),
        help="root containing complete VALIDATION benchmark evidence directories",
    )
    crossing_report.add_argument(
        "--test-evidence-root",
        type=Path,
        default=Path("results/crossing/test"),
        help="root containing only the predeclared receipt-gated TEST evidence set",
    )
    crossing_report.add_argument(
        "--screen-evidence-root",
        type=Path,
        help=(
            "optional root of linked one-run VALIDATION screens; reported descriptively and "
            "never ranked (recommended: results/crossing/screen-final)"
        ),
    )
    crossing_report.add_argument(
        "--json-output",
        type=Path,
        default=Path("reports/crossing_model_arm_optimization.json"),
        help="new machine-readable report path; existing paths are refused",
    )
    crossing_report.add_argument(
        "--markdown-output",
        type=Path,
        default=Path("reports/CROSSING_MODEL_ARM_OPTIMIZATION.md"),
        help="new Markdown report path; existing paths are refused",
    )
    crossing_report.add_argument(
        "--plots-directory",
        type=Path,
        help=("new SVG directory (default: reports/crossing_model_arm_optimization_plots)"),
    )
    crossing_report.add_argument(
        "--no-plots",
        action="store_true",
        help="validate and write JSON/Markdown without importing matplotlib or creating SVGs",
    )

    crossing_demo = crossing_subparsers.add_parser(
        "demo",
        help="serve a read-only replay of aligned receipt-gated held-out TEST evidence",
    )
    crossing_demo.add_argument(
        "--manifest", type=Path, default=Path("data/crossing-v1/manifest.json")
    )
    crossing_demo.add_argument("--split", type=Path, default=Path("splits/crossing-v1.json"))
    crossing_demo.add_argument(
        "--baseline-evidence",
        type=Path,
        required=True,
        help="canonical eager FP32 receipt-gated TEST benchmark directory",
    )
    crossing_demo.add_argument(
        "--optimized-evidence",
        type=Path,
        required=True,
        help="report-selected frozen candidate TEST benchmark directory",
    )
    crossing_demo.add_argument(
        "--sequence-id",
        required=True,
        help="exact sequence ID assigned to the frozen TEST split",
    )
    crossing_demo.add_argument(
        "--deadline-ms",
        type=_positive_float,
        help="display deadline; defaults to the baseline evidence primary deadline",
    )
    crossing_demo.add_argument("--port", type=_tcp_port, default=8000)
    crossing_demo.add_argument(
        "--no-open",
        action="store_true",
        help="serve on loopback without opening the default browser",
    )

    subparsers.add_parser("environment", help="print machine-readable environment metadata")
    evidence = subparsers.add_parser(
        "evidence", help="verify the frozen public competition evidence package"
    )
    evidence_commands = evidence.add_subparsers(dest="evidence_command", required=True)
    evidence_verify = evidence_commands.add_parser(
        "verify", help="recompute hashes, metrics, quality, and Arm platform claims"
    )
    default_evidence_root = (
        Path("guardian-angel-evidence") if prog == "guardian-angel" else Path("evidence")
    )
    evidence_verify.add_argument(
        "--evidence-root",
        type=Path,
        default=default_evidence_root,
        help=(
            "public evidence layer (default: guardian-angel-evidence for guardian-angel; "
            "historical evidence for deadlineai)"
        ),
    )
    evidence_verify.add_argument(
        "--quick",
        action="store_true",
        help="verify the self-contained public package without local dataset/model files",
    )
    report = subparsers.add_parser(
        "report-m1", help="regenerate the M1 Max optimization report from preserved evidence"
    )
    report.add_argument("--results-root", type=Path, default=Path("results/m1_max"))
    report.add_argument("--attempts", type=Path, default=Path("reports/m1_max_attempts.json"))
    report.add_argument(
        "--json-output", type=Path, default=Path("reports/m1_max_optimization.json")
    )
    report.add_argument(
        "--markdown-output", type=Path, default=Path("reports/M1_MAX_OPTIMIZATION.md")
    )
    return parser


def _helpful_missing_manifest(path: Path) -> str:
    return (
        f"Dataset manifest not found: {path.resolve()}\n"
        "Guardian Angel does not include or generate benchmark data. Create the manifest, videos, "
        "annotations, and optional telemetry described in data/README.md, then pass "
        "--manifest PATH. No benchmark results were produced."
    )


def _benchmark_config(args: argparse.Namespace) -> BenchmarkConfig:
    if args.config is not None:
        config = load_benchmark_config(
            args.config,
            manifest=args.manifest,
            output=args.output,
        )
    else:
        config = BenchmarkConfig(manifest=args.manifest, output=args.output)

    overrides: dict[str, object] = {}
    for argument_name, field_name in (
        ("backend", "backend"),
        ("deadline_ms", "deadline_ms"),
        ("report_deadlines_ms", "report_deadlines_ms"),
        ("warmup", "warmup"),
        ("runs", "runs"),
        ("cpu_threads", "cpu_threads"),
        ("interop_threads", "interop_threads"),
        ("preprocess_mode", "preprocess_mode"),
        ("execution_mode", "execution_mode"),
        ("confidence_threshold", "confidence_threshold"),
        ("iou_threshold", "iou_threshold"),
        ("seed", "seed"),
    ):
        value = getattr(args, argument_name)
        if value is not None:
            overrides[field_name] = value
    if args.warning_region is not None:
        overrides["warning_region"] = _region(args.warning_region)
    if args.critical_region is not None:
        overrides["critical_region"] = _region(args.critical_region)
    if "report_deadlines_ms" in overrides:
        overrides["report_deadlines_ms"] = tuple(overrides["report_deadlines_ms"])
    return replace(config, **overrides)


def _run_dataset_command(args: argparse.Namespace) -> int:
    command = "validate" if args.command == "validate-dataset" else args.dataset_command
    json_output = bool(getattr(args, "json", False))
    try:
        if command == "prepare-aeb-v1":
            prepared = prepare_aeb_v1(
                archive=args.archive,
                extraction_root=args.extraction_root,
                output_directory=args.output,
                force=args.force,
            )
            payload = {
                "status": "PREPARED",
                "manifest": str(prepared.manifest),
                "sequences": prepared.sequence_count,
                "frames": prepared.frame_count,
                "events": prepared.event_count,
                "action_counts": prepared.action_counts,
            }
            print(json.dumps(payload, indent=2 if json_output else None, sort_keys=True))
            return 0
        if command == "validate":
            report = validate_dataset_files(args.manifest)
            payload = {
                "status": "VALID",
                "dataset_identifier": report.manifest.identifier,
                "clips": len(report.manifest.clips),
            }
            if json_output:
                print(json.dumps(payload, indent=2, sort_keys=True))
            else:
                print(
                    f"VALID dataset={report.manifest.identifier} clips={len(report.manifest.clips)}"
                )
            return 0
        if command == "audit":
            payload = audit_dataset(args.manifest)
            if json_output:
                print(json.dumps(payload, indent=2, sort_keys=True))
            else:
                print("DATASET AUDIT")
                print(json.dumps(payload, indent=2, sort_keys=True))
            return 0
        if command == "fingerprint":
            payload = compute_dataset_fingerprint(args.manifest)
            if json_output:
                print(json.dumps(payload, indent=2, sort_keys=True))
            else:
                print(f"SHA256 {payload['digest']}")
            return 0
    except DatasetError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 2
    raise ValueError(f"unknown dataset command: {command}")


def _print_crossing_payload(payload: dict[str, object], *, json_output: bool) -> None:
    if json_output:
        print(json.dumps(payload, indent=2, sort_keys=True))


def _refuse_existing_crossing_output(path: Path, *, purpose: str) -> None:
    requested = path.expanduser()
    if os.path.lexists(requested):
        raise FileExistsError(f"refusing to overwrite {purpose}: {requested}")
    destination = requested.resolve()
    if destination != requested and os.path.lexists(destination):
        raise FileExistsError(f"refusing to overwrite {purpose}: {destination}")


def _read_json_object(path: Path, *, purpose: str) -> dict[str, object]:
    source = path.expanduser().resolve()
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{purpose} does not exist: {source}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {purpose}: {source}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{purpose} must contain a JSON object: {source}")
    return value


def _run_crossing_train(args: argparse.Namespace) -> int:
    _refuse_existing_crossing_output(args.output, purpose="training output")
    report = validate_crossing_dataset(args.manifest, args.split, decode_images=False)
    fingerprint = compute_crossing_fingerprint(report)
    model_config = CrossingModelConfig(
        input_width=args.input_width,
        input_height=args.input_height,
    )
    preprocessing = PreprocessConfig(width=args.input_width, height=args.input_height)
    training = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        early_stopping_patience=args.patience,
        minimum_validation_specificity=args.specificity,
        horizontal_flip_probability=args.flip,
        seed=args.seed,
        num_workers=args.workers,
        device=args.device,
        train_frame_stride=args.train_stride,
    )
    result = train_crossing_model(
        report,
        model_config=model_config,
        preprocessing=preprocessing,
        training=training,
        output_directory=args.output,
        dataset_fingerprint_sha256=fingerprint["digest"],
        split_fingerprint_sha256=fingerprint["split_sha256"],
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "output_directory": str(result.output_directory),
                "checkpoint": str(result.checkpoint_path),
                "checkpoint_sha256": result.checkpoint_sha256,
                "validation_predictions": str(result.validation_predictions_path),
                "alert_threshold": result.best_alert_threshold,
                "best_epoch": result.best_epoch,
                "training_elapsed_s": result.training_elapsed_s,
                "device": args.device,
                "dataset_fingerprint_sha256": fingerprint["digest"],
                "split_sha256": fingerprint["split_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


def _run_crossing_evaluate(args: argparse.Namespace) -> int:
    _refuse_existing_crossing_output(args.output, purpose="held-out evaluation evidence")
    supplied_fingerprint = _read_json_object(
        args.fingerprint,
        purpose="dataset fingerprint evidence",
    )
    if supplied_fingerprint.get("status") == "FINGERPRINT":
        supplied_fingerprint.pop("status")
    report = validate_crossing_dataset(args.manifest, args.split, decode_images=False)
    reason = args.bug_recheck_reason
    config = FrozenTestEvaluationConfig(
        checkpoint=args.checkpoint,
        output=args.output,
        receipt_directory=args.receipt_directory,
        batch_size=args.batch_size,
        num_workers=args.workers,
        bug_recheck=reason is not None,
        bug_recheck_reason=reason,
    )
    result = run_frozen_test_evaluation(report, supplied_fingerprint, config)
    print(
        json.dumps(
            {
                "status": "complete",
                "output_directory": str(result.output_directory),
                "receipt": str(result.receipt_path),
                "quality_gate_passed": result.quality_gate_passed,
                "alert_threshold": result.quality["frame"]["threshold"],
                "threshold_source": "frozen_checkpoint_metadata",
                "device": "cpu",
                "summary": str(result.output_directory / "summary.csv"),
            },
            sort_keys=True,
        )
    )
    return 0


def _run_crossing_benchmark(args: argparse.Namespace) -> int:
    _refuse_existing_crossing_output(args.output, purpose="benchmark evidence")
    runtime_config = CrossingRuntimeFactoryConfig(
        backend=args.backend,
        checkpoint_path=args.checkpoint,
        artifact_path=args.artifact,
        execution_mode=args.execution_mode,
        cpu_threads=args.cpu_threads,
        interop_threads=args.interop_threads,
        onnx_exporter=args.exporter,
    )
    runtime_factory = build_crossing_runtime_factory(runtime_config)
    config = CrossingBenchmarkConfig(
        manifest=args.manifest,
        split=args.split,
        checkpoint=args.checkpoint,
        output=args.output,
        evaluation_split=SplitName(args.evaluation_split),
        experiment=args.experiment,
        optimization_stage=args.optimization_stage,
        deadline_ms=args.deadline_ms,
        report_deadlines_ms=tuple(args.report_deadlines_ms),
        warmup=args.warmup,
        runs=args.runs,
        seed=args.seed,
        frozen_test_receipt=args.frozen_test_receipt,
    )
    print(
        "guardian-angel: note: run each CPU thread configuration in a fresh CLI process so "
        "process-global runtime thread pools cannot leak between experiments",
        file=sys.stderr,
    )
    result = run_crossing_benchmark(config, runtime_factory=runtime_factory)
    print(
        json.dumps(
            {
                "status": "complete",
                "output_directory": str(result.output_directory),
                "summary": str(result.output_directory / "summary.json"),
                "backend": result.summary["runtime"]["backend"],
                "device": result.summary["runtime"]["device"],
                "precision": result.summary["runtime"]["precision"],
                "evaluation_split": result.summary["run"]["evaluation_split"],
                "evaluated_frames": result.summary["run"]["evaluated_frames_total"],
                "alert_threshold": result.summary["run"]["alert_threshold"],
            },
            sort_keys=True,
        )
    )
    return 0


def _run_crossing_build_artifact(args: argparse.Namespace) -> int:
    _refuse_existing_crossing_output(args.output, purpose="INT8 artifact bundle")
    result = build_crossing_int8_artifact(
        CrossingINT8ArtifactBuildConfig(
            manifest=args.manifest,
            split=args.split,
            checkpoint=args.checkpoint,
            output=args.output,
            backend=args.backend,
            source_onnx=args.source_onnx,
            max_calibration_samples=args.max_calibration_samples,
            calibration_stride=args.calibration_stride,
            per_channel=not args.per_tensor_weights,
        )
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "backend": result.backend,
                "precision": "int8",
                "calibration_split": "train",
                "output_directory": str(result.output_directory),
                "artifact": str(result.artifact_path),
                "artifact_sha256": result.artifact_sha256,
                "metadata": str(result.metadata_path),
                "build_evidence": str(result.build_evidence_path),
                "dataset_fingerprint_sha256": result.dataset_fingerprint_sha256,
                "checkpoint_binding_sha256": result.checkpoint_binding_sha256,
            },
            sort_keys=True,
        )
    )
    return 0


def _run_crossing_report(args: argparse.Namespace) -> int:
    json_output = args.json_output.expanduser().resolve()
    markdown_output = args.markdown_output.expanduser().resolve()
    plots_directory = (
        args.plots_directory.expanduser().resolve()
        if args.plots_directory is not None
        else markdown_output.parent / "crossing_model_arm_optimization_plots"
    )
    destinations = [json_output, markdown_output]
    if not args.no_plots:
        destinations.append(plots_directory)
    if len(set(destinations)) != len(destinations):
        raise ValueError("crossing report output paths must be distinct")
    for destination, purpose in (
        (json_output, "crossing report JSON"),
        (markdown_output, "crossing report Markdown"),
    ):
        _refuse_existing_crossing_output(destination, purpose=purpose)
    if not args.no_plots:
        _refuse_existing_crossing_output(
            plots_directory,
            purpose="crossing report plot directory",
        )

    result = generate_crossing_report(
        dataset_audit=args.dataset_audit,
        dataset_fingerprint=args.dataset_fingerprint,
        training_summary=args.training_summary,
        training_config=args.training_config,
        model_freeze=args.model_freeze,
        frozen_evaluation=args.frozen_evaluation,
        candidate_metadata=args.candidate_metadata,
        evidence_root=args.validation_evidence_root,
        test_evidence_root=args.test_evidence_root,
        screen_evidence_root=args.screen_evidence_root,
        output_json=json_output,
        output_markdown=markdown_output,
        plots_directory=plots_directory,
        render_plots=not args.no_plots,
    )
    selection = result.report["selection"]
    confirmation = result.report["heldout_test_confirmation"]
    print(
        json.dumps(
            {
                "status": "complete",
                "winner_key": selection["winner_key"],
                "selection_split": selection["source_split"],
                "confirmation_split": confirmation["source_split"],
                "test_reranking_performed": confirmation["reranking_performed"],
                "screen_count": len(result.report["exploratory_validation_screens"]["rows"]),
                "timing_scope": result.report["identity"]["timing_scope"],
                "json_output": str(result.json_path),
                "markdown_output": str(result.markdown_path),
                "plots": [str(path) for path in result.plot_paths],
            },
            sort_keys=True,
        )
    )
    return 0


def _run_crossing_demo(args: argparse.Namespace) -> int:
    payload = build_demo_payload(
        args.manifest,
        args.split,
        args.baseline_evidence,
        args.optimized_evidence,
        args.sequence_id,
        deadline_ms=args.deadline_ms,
    )
    print(
        json.dumps(
            {
                "status": "ready",
                "url": f"http://127.0.0.1:{args.port}/",
                "dataset_identifier": payload.dataset_identifier,
                "evaluation_split": "test",
                "sequence_id": payload.sequence_id,
                "frames": len(payload.frames),
                "timing_scope": "decoded_rgb_to_decision",
                "browser_open": not args.no_open,
                "inference": False,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    serve_demo(
        payload,
        host="127.0.0.1",
        port=args.port,
        open_browser=not args.no_open,
    )
    return 0


def _run_crossing_error_analysis(args: argparse.Namespace) -> int:
    output = args.output.expanduser()
    _refuse_existing_crossing_output(output, purpose="crossing error-analysis bundle")
    result = generate_crossing_error_analysis(
        frozen_evaluation=args.frozen_evaluation,
        manifest=args.manifest,
        split=args.split,
        fingerprint=args.fingerprint,
        model_freeze=args.model_freeze,
        output_directory=output,
    )
    confusion = result.report["counts"]["confusion_matrix"]
    print(
        json.dumps(
            {
                "status": "complete",
                "evaluation_split": "test",
                "evaluated_frames": result.report["identity"]["evaluated_frames"],
                "false_positives": confusion["false_positive"],
                "false_negatives": confusion["false_negative"],
                "coverage_replay_sequence_id": result.report["coverage_replay_candidate"][
                    "sequence_id"
                ],
                "json_output": str(result.json_path),
                "markdown_output": str(result.markdown_path),
                "inference_performed": False,
                "threshold_tuning_performed": False,
            },
            sort_keys=True,
        )
    )
    return 0


def _run_crossing_command(args: argparse.Namespace) -> int:
    json_output = bool(getattr(args, "json", False))
    try:
        if args.crossing_command == "prepare":
            prepared = prepare_crossing_v1(
                archive=args.archive,
                extraction_root=args.extraction_root,
                output_directory=args.output,
                overwrite_extracted=args.overwrite_extracted,
            )
            payload: dict[str, object] = {
                "status": "PREPARED",
                "manifest": str(prepared.manifest),
                "archive": str(prepared.archive),
                "source_root": str(prepared.source_root),
                "sequences": prepared.sequence_count,
                "frames": prepared.frame_count,
                "negative_frames": prepared.negative_frame_count,
                "positive_frames": prepared.positive_frame_count,
                "crossing_events": prepared.crossing_event_count,
                "category_counts": prepared.category_counts,
                "published_count_discrepancies": prepared.published_count_discrepancies,
                "written_frames": prepared.written_frame_count,
                "reused_frames": prepared.reused_frame_count,
            }
            _print_crossing_payload(payload, json_output=json_output)
            if not json_output:
                print(
                    f"PREPARED manifest={prepared.manifest} "
                    f"sequences={prepared.sequence_count} frames={prepared.frame_count}"
                )
            return 0
        if args.crossing_command == "split":
            sources = load_crossing_sources(args.manifest)
            definition = build_stratified_split(
                sources.sequences,
                dataset_identifier=sources.identifier,
                seed=args.seed,
            )
            output = write_split_definition(definition, args.output)
            assignments = definition.assignment_map()
            split_counts = {
                split_name: sum(split.value == split_name for split in assignments.values())
                for split_name in ("train", "validation", "test")
            }
            payload = {
                "status": "SPLIT",
                "dataset_identifier": sources.identifier,
                "output": str(output),
                "seed": definition.seed,
                "strategy": definition.strategy,
                "sequence_counts": split_counts,
            }
            _print_crossing_payload(payload, json_output=json_output)
            if not json_output:
                print(
                    f"SPLIT dataset={sources.identifier} output={output} "
                    f"train={split_counts['train']} validation={split_counts['validation']} "
                    f"test={split_counts['test']}"
                )
            return 0

        if args.crossing_command == "train":
            return _run_crossing_train(args)
        if args.crossing_command == "evaluate":
            return _run_crossing_evaluate(args)
        if args.crossing_command == "analyze-errors":
            return _run_crossing_error_analysis(args)
        if args.crossing_command == "benchmark":
            return _run_crossing_benchmark(args)
        if args.crossing_command == "build-artifact":
            return _run_crossing_build_artifact(args)
        if args.crossing_command == "report":
            return _run_crossing_report(args)
        if args.crossing_command == "demo":
            return _run_crossing_demo(args)

        report = validate_crossing_dataset(
            args.manifest,
            args.split,
            decode_images=bool(getattr(args, "decode_images", False)),
        )
        audit = audit_crossing_dataset(report)
        if args.crossing_command == "validate":
            payload = {
                "status": "VALID",
                "dataset_identifier": report.manifest.identifier,
                "sequences": audit["sequences"],
                "frames": audit["frames"],
                "decoded_images": bool(args.decode_images),
            }
            _print_crossing_payload(payload, json_output=json_output)
            if not json_output:
                print(
                    f"VALID dataset={report.manifest.identifier} "
                    f"sequences={audit['sequences']} frames={audit['frames']}"
                )
            return 0
        if args.crossing_command == "audit":
            payload = {"status": "AUDIT", **audit}
            _print_crossing_payload(payload, json_output=json_output)
            if not json_output:
                print("CROSSING DATASET AUDIT")
                print(json.dumps(payload, indent=2, sort_keys=True))
            return 0
        if args.crossing_command == "fingerprint":
            payload = {"status": "FINGERPRINT", **compute_crossing_fingerprint(report)}
            _print_crossing_payload(payload, json_output=json_output)
            if not json_output:
                print(f"SHA256 {payload['digest']}")
            return 0
    except (CrossingDataError, OSError) as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 2
    raise ValueError(f"unknown crossing command: {args.crossing_command}")


def main(argv: Sequence[str] | None = None, *, prog: str | None = None) -> int:
    parser = build_parser(prog=prog or _invoked_program_name())
    args = parser.parse_args(argv)

    try:
        if args.command == "environment":
            print(json.dumps(collect_environment(), indent=2, sort_keys=True))
            return 0
        if args.command == "evidence":
            if args.evidence_command != "verify":
                raise ValueError(f"unknown evidence command: {args.evidence_command}")
            result = verify_evidence_package(args.evidence_root, quick=args.quick)
            print(render_verification(result))
            return 0
        if args.command == "report-m1":
            report = generate_m1_report(
                results_root=args.results_root,
                attempts_path=args.attempts,
                json_output=args.json_output,
                markdown_output=args.markdown_output,
            )
            print(
                json.dumps(
                    {
                        "status": "complete",
                        "recommendation": report["recommendation"]["key"],
                        "json_output": str(args.json_output),
                        "markdown_output": str(args.markdown_output),
                    },
                    sort_keys=True,
                )
            )
            return 0
        if args.command in {"validate-dataset", "dataset"}:
            return _run_dataset_command(args)
        if args.command == "crossing":
            return _run_crossing_command(args)
        if args.command == "benchmark":
            if not args.manifest.is_file():
                print(_helpful_missing_manifest(args.manifest), file=sys.stderr)
                return 2
            configure_logging()
            config = _benchmark_config(args)
            result = run_benchmark(config)
            print(
                json.dumps(
                    {
                        "status": "complete",
                        "output_directory": str(result.output_directory),
                        "evaluated_frames": result.summary["deadline"]["evaluated_frames"],
                    },
                    sort_keys=True,
                )
            )
            return 0
    except (
        DatasetError,
        EvidenceVerificationError,
        FileExistsError,
        RuntimeError,
        ValueError,
    ) as exc:
        print(f"{parser.prog}: error: {exc}", file=sys.stderr)
        return 2
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
