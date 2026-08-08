"""DeadlineAI command-line interface."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from deadlineai import __version__
from deadlineai.benchmark import BenchmarkConfig, run_benchmark
from deadlineai.dataset import DatasetError, validate_dataset
from deadlineai.decision import NormalizedRegion
from deadlineai.environment import collect_environment
from deadlineai.logging_utils import configure_logging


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
        description="Benchmark deadline-sensitive Physical AI perception pipelines on Arm CPUs.",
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
        default=Path("data/manifest.json"),
        help="dataset manifest (default: data/manifest.json)",
    )
    benchmark.add_argument(
        "--backend",
        choices=["torch-cpu"],
        default="torch-cpu",
        help="inference backend; Phase 1 provides an explicit CPU backend only",
    )
    benchmark.add_argument("--deadline-ms", type=_positive_float, default=100.0)
    benchmark.add_argument("--warmup", type=_nonnegative_int, default=20)
    benchmark.add_argument("--runs", type=_positive_int, default=5)
    benchmark.add_argument("--cpu-threads", type=_positive_int, default=1)
    benchmark.add_argument("--confidence-threshold", type=_probability, default=0.5)
    benchmark.add_argument("--seed", type=int, default=0)
    benchmark.add_argument(
        "--slow-region",
        nargs=4,
        type=float,
        metavar=("X_MIN", "Y_MIN", "X_MAX", "Y_MAX"),
        default=[0.15, 0.20, 0.85, 1.00],
    )
    benchmark.add_argument(
        "--stop-region",
        nargs=4,
        type=float,
        metavar=("X_MIN", "Y_MIN", "X_MAX", "Y_MAX"),
        default=[0.30, 0.45, 0.70, 1.00],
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

    subparsers.add_parser("environment", help="print machine-readable environment metadata")
    return parser


def _helpful_missing_manifest(path: Path) -> str:
    return (
        f"Dataset manifest not found: {path.resolve()}\n"
        "DeadlineAI does not include or generate benchmark data. Create the manifest, videos, "
        "annotations, and optional telemetry described in data/README.md, then pass "
        "--manifest PATH. No benchmark results were produced."
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "environment":
            print(json.dumps(collect_environment(), indent=2, sort_keys=True))
            return 0
        if args.command == "validate-dataset":
            if not args.manifest.is_file():
                print(_helpful_missing_manifest(args.manifest), file=sys.stderr)
                return 2
            manifest = validate_dataset(args.manifest)
            print(
                json.dumps(
                    {
                        "status": "valid",
                        "dataset_identifier": manifest.identifier,
                        "clips": len(manifest.clips),
                    },
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "benchmark":
            if not args.manifest.is_file():
                print(_helpful_missing_manifest(args.manifest), file=sys.stderr)
                return 2
            configure_logging()
            config = BenchmarkConfig(
                manifest=args.manifest,
                output=args.output,
                backend=args.backend,
                deadline_ms=args.deadline_ms,
                warmup=args.warmup,
                runs=args.runs,
                confidence_threshold=args.confidence_threshold,
                cpu_threads=args.cpu_threads,
                seed=args.seed,
                slow_region=_region(args.slow_region),
                stop_region=_region(args.stop_region),
            )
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
