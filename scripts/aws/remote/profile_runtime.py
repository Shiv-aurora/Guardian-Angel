#!/usr/bin/env python3
"""Small fixed-workload process used only as a perf-stat target."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2

from deadlineai.crossing.model import load_crossing_checkpoint
from deadlineai.crossing.runtime.factory import (
    CrossingRuntimeFactoryConfig,
    build_crossing_runtime_factory,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["torch-cpu", "executorch-xnnpack"], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--cpu-threads", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=1000)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.cpu_threads < 1 or args.warmup < 0 or args.iterations < 1:
        raise SystemExit("thread, warmup, and iteration counts must be valid positive controls")
    bgr = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"could not decode profiling image: {args.image}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    checkpoint = load_crossing_checkpoint(args.checkpoint, device="cpu")
    factory = build_crossing_runtime_factory(
        CrossingRuntimeFactoryConfig(
            backend=args.backend,
            checkpoint_path=args.checkpoint,
            artifact_path=args.artifact,
            execution_mode="eager" if args.backend == "torch-cpu" else None,
            cpu_threads=args.cpu_threads,
            interop_threads=1 if args.backend == "torch-cpu" else None,
        )
    )
    runtime = factory(checkpoint)
    try:
        runtime.prepare(rgb)
        model_input = runtime.preprocess(rgb)
        for _ in range(args.warmup):
            runtime.infer(model_input)
            runtime.synchronize()
        started = time.perf_counter_ns()
        checksum = 0.0
        for _ in range(args.iterations):
            checksum += runtime.infer(model_input)
            runtime.synchronize()
        elapsed = time.perf_counter_ns() - started
        if not math.isfinite(checksum):
            raise RuntimeError("non-finite profiling checksum")
        print(
            json.dumps(
                {
                    "backend": args.backend,
                    "cpu_threads": args.cpu_threads,
                    "warmup": args.warmup,
                    "iterations": args.iterations,
                    "scope": "fixed_input_synchronous_inference_only",
                    "elapsed_ns": elapsed,
                    "mean_inference_ns": elapsed / args.iterations,
                    "checksum": checksum,
                    "runtime": runtime.metadata.to_dict(),
                },
                indent=2,
                sort_keys=True,
            )
        )
    finally:
        runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
