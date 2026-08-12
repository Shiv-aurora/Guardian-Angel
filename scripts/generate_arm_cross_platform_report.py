#!/usr/bin/env python3
"""Regenerate the Guardian Angel M1/Graviton report from benchmark evidence."""

from __future__ import annotations

import argparse
from pathlib import Path

from deadlineai.crossing.cross_platform import (
    build_cross_platform_report,
    write_cross_platform_report,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--m1-eager", type=Path, required=True)
    parser.add_argument("--m1-optimized", type=Path, required=True)
    parser.add_argument("--graviton-eager", type=Path, required=True)
    parser.add_argument("--graviton-candidate", type=Path, action="append", required=True)
    parser.add_argument("--graviton-run-root", type=Path, required=True)
    parser.add_argument("--aws-run-metadata", type=Path, required=True)
    parser.add_argument("--json-output", type=Path, required=True)
    parser.add_argument("--markdown-output", type=Path, required=True)
    parser.add_argument("--plots-directory", type=Path, required=True)
    args = parser.parse_args()
    report = build_cross_platform_report(
        m1_eager=args.m1_eager,
        m1_optimized=args.m1_optimized,
        graviton_eager=args.graviton_eager,
        graviton_candidates=args.graviton_candidate,
        graviton_run_root=args.graviton_run_root,
        aws_run_metadata=args.aws_run_metadata,
    )
    json_path, markdown_path, plots = write_cross_platform_report(
        report,
        json_path=args.json_output,
        markdown_path=args.markdown_output,
        plots_directory=args.plots_directory,
    )
    print(f"WROTE {json_path}")
    print(f"WROTE {markdown_path}")
    print(f"WROTE {len(plots)} plots")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
