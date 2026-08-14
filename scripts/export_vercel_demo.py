#!/usr/bin/env python3
"""Export the receipt-gated Guardian Angel replay as a static Vercel site."""

# ruff: noqa: E501

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from deadlineai.crossing.demo import build_demo_payload, render_demo_html

DEFAULT_SEQUENCE = "b705cb3a-ebac-465b-a809-30e2317cadd7-0"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _credits_html(sequence_id: str) -> str:
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Guardian Angel data attribution</title><style>body{{max-width:760px;margin:48px auto;padding:0 22px;font:16px/1.55 system-ui,sans-serif;color:#15212b}}a{{color:#087f75}}code{{overflow-wrap:anywhere}}</style></head>
<body><h1>Data attribution</h1><p>The replay frames come from <strong>DVS-PedX: Dynamic Vision Sensor Pedestrian eXploration Dataset</strong>, distributed under <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>.</p>
<ul><li><a href="https://doi.org/10.5281/zenodo.18226882">Version-specific dataset DOI</a></li><li><a href="https://doi.org/10.1038/s41597-026-06969-y">Scientific Data descriptor</a></li><li>Selected source sequence: <code>{sequence_id}</code></li></ul>
<p>Guardian Angel replays the source JPEGs and frozen benchmark measurements without modifying labels or generating replacement frames.</p><p><a href="/">Return to the demo</a></p></body></html>
"""


def export_demo_site(
    *,
    output_directory: Path,
    manifest: Path,
    split: Path,
    baseline_evidence: Path,
    optimized_evidence: Path,
    sequence_id: str,
    deadline_ms: float,
) -> dict[str, object]:
    """Build one immutable static replay directory from validated local evidence."""
    output = output_directory.expanduser().resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing to overwrite static demo output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    payload = build_demo_payload(
        manifest,
        split,
        baseline_evidence,
        optimized_evidence,
        sequence_id,
        deadline_ms=deadline_ms,
    )
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        frames_directory = staging / "frames"
        frames_directory.mkdir()
        frame_hashes: dict[str, str] = {}
        for frame in payload.frames:
            frame_index = int(frame["frame_index"])
            source = payload.source_frame(frame_index)
            if source is None or not source.is_file() or source.is_symlink():
                raise ValueError(f"invalid validated source frame for index {frame_index}")
            destination = frames_directory / f"{frame_index}.jpg"
            shutil.copyfile(source, destination)
            frame_hashes[destination.name] = _sha256(destination)

        html = render_demo_html(payload)
        html = html.replace(
            "</style>",
            ".attribution{position:fixed;right:10px;bottom:7px;color:#9eb0bf;font:11px system-ui,sans-serif;text-decoration:none;opacity:.72}.attribution:hover{opacity:1}</style>",
            1,
        ).replace(
            "</main>",
            '<a class="attribution" href="/credits.html">DVS-PedX · CC BY 4.0</a></main>',
            1,
        )
        (staging / "index.html").write_text(html, encoding="utf-8")
        (staging / "credits.html").write_text(_credits_html(sequence_id), encoding="utf-8")
        (staging / "payload.json").write_text(
            json.dumps(payload.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (staging / "vercel.json").write_text(
            json.dumps(
                {
                    "cleanUrls": True,
                    "headers": [
                        {
                            "source": "/frames/(.*)",
                            "headers": [
                                {
                                    "key": "Cache-Control",
                                    "value": "public, max-age=31536000, immutable",
                                }
                            ],
                        },
                        {
                            "source": "/(.*)",
                            "headers": [
                                {"key": "X-Content-Type-Options", "value": "nosniff"},
                                {"key": "Referrer-Policy", "value": "no-referrer"},
                            ],
                        },
                    ],
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        deployment_identity = {
            "schema_version": 1,
            "dataset": "DVS-PedX",
            "dataset_license": "CC BY 4.0",
            "dataset_doi": "10.5281/zenodo.18226882",
            "sequence_id": sequence_id,
            "frame_count": len(payload.frames),
            "deadline_ms": payload.deadline_ms,
            "nominal_fps": payload.nominal_fps,
            "identities": payload.identities,
            "frame_content_sha256": hashlib.sha256(
                json.dumps(frame_hashes, sort_keys=True, separators=(",", ":")).encode("ascii")
            ).hexdigest(),
        }
        (staging / "deployment-identity.json").write_text(
            json.dumps(deployment_identity, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.rename(staging, output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return deployment_identity


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".vercel-demo"))
    parser.add_argument("--manifest", type=Path, default=Path("data/crossing-v1/manifest.json"))
    parser.add_argument("--split", type=Path, default=Path("splits/crossing-v1.json"))
    parser.add_argument(
        "--baseline-evidence", type=Path, default=Path("results/crossing/test/eager_fp32")
    )
    parser.add_argument(
        "--optimized-evidence",
        type=Path,
        default=Path("results/crossing/test/executorch_xnnpack_fp32_t2"),
    )
    parser.add_argument("--sequence-id", default=DEFAULT_SEQUENCE)
    parser.add_argument("--deadline-ms", type=float, default=10.0)
    return parser


def main() -> int:
    args = _parser().parse_args()
    identity = export_demo_site(
        output_directory=args.output,
        manifest=args.manifest,
        split=args.split,
        baseline_evidence=args.baseline_evidence,
        optimized_evidence=args.optimized_evidence,
        sequence_id=args.sequence_id,
        deadline_ms=args.deadline_ms,
    )
    print(json.dumps({"output": str(args.output), **identity}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
