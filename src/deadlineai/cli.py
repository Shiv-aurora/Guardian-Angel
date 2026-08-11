"""DeadlineAI command-line interface."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from deadlineai import __version__
from deadlineai.benchmark import BenchmarkConfig, run_benchmark
from deadlineai.configuration import load_benchmark_config
from deadlineai.crossing.data import (
    DEFAULT_SPLIT_SEED,
    CrossingDataError,
    audit_crossing_dataset,
    build_stratified_split,
    compute_crossing_fingerprint,
    load_crossing_sources,
    validate_crossing_dataset,
    write_split_definition,
)
from deadlineai.crossing.prepare import prepare_crossing_v1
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
    if parsed <= 0:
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


def _probability(value: str) -> float:
    parsed = float(value)
    if not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return parsed


def _region(values: Sequence[float]) -> NormalizedRegion:
    return NormalizedRegion(*values)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="deadlineai",
        description=(
            "Benchmark a simulated Physical AI AEB pedestrian perception-and-decision pipeline "
            "on Arm CPUs."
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
        help="prepare, split, validate, audit, or fingerprint the crossing task dataset",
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

    subparsers.add_parser("environment", help="print machine-readable environment metadata")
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
        "DeadlineAI does not include or generate benchmark data. Create the manifest, videos, "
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


def _run_crossing_command(args: argparse.Namespace) -> int:
    json_output = bool(args.json)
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "environment":
            print(json.dumps(collect_environment(), indent=2, sort_keys=True))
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
    except (DatasetError, FileExistsError, RuntimeError, ValueError) as exc:
        print(f"deadlineai: error: {exc}", file=sys.stderr)
        return 2
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
