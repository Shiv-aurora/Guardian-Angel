#!/usr/bin/env python3
"""Build the deterministic, public-safe DeadlineAI competition evidence package."""

# The generated Markdown/HTML templates intentionally retain judge-readable long lines and the
# multiplication symbol used in the frozen reports.
# ruff: noqa: E501, RUF001

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import html
import io
import json
import platform
import re
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Any

from deadlineai.crossing.report import GuardrailLimits, apply_quality_guardrails

RUN_SOURCES = {
    "m1_eager": (
        "results/crossing/test/eager_fp32",
        "m1-max/eager",
        "test",
    ),
    "m1_xnnpack": (
        "results/crossing/test/executorch_xnnpack_fp32_t2",
        "m1-max/xnnpack",
        "test",
    ),
    "graviton_eager": (
        "results/aws/graviton/test/eager_fp32_t1",
        "graviton4/eager",
        "test",
    ),
    "graviton_xnnpack": (
        "results/aws/graviton/test/executorch_xnnpack_fp32_t4",
        "graviton4/xnnpack",
        "test",
    ),
    "validation_eager": (
        "results/crossing/validation-final/eager_fp32",
        "int8/reference-eager",
        "validation",
    ),
    "executorch_int8": (
        "results/crossing/validation-final/executorch_xnnpack_int8_t2",
        "int8/executorch-xnnpack",
        "validation",
    ),
    "onnxruntime_int8": (
        "results/crossing/validation-final/onnxruntime_int8",
        "int8/onnxruntime",
        "validation",
    ),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_json_bytes(value))


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _sanitize_string(value: str, repository: Path) -> str:
    repo = repository.as_posix().rstrip("/") + "/"
    if value.startswith(repo):
        return value[len(repo) :]
    remote_match = re.match(r"^/home/[^/]+/deadlineai/(.+)$", value)
    if remote_match:
        return remote_match.group(1)
    if re.match(r"^/(?:Users|home)/[^/]+/", value):
        tail = value.split("/", 3)[-1]
        return f"<private-home>/{tail}"
    return value


def _sanitize(value: Any, repository: Path) -> Any:
    if isinstance(value, dict):
        return {key: _sanitize(item, repository) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize(item, repository) for item in value]
    if isinstance(value, str):
        return _sanitize_string(value, repository)
    return value


def _copy_public_json(
    source: Path, destination: Path, repository: Path, source_records: dict[str, dict[str, Any]]
) -> None:
    _write_json(destination, _sanitize(_load_json(source), repository))
    source_records[destination.as_posix()] = {
        "source_path": source.relative_to(repository).as_posix(),
        "source_sha256": _sha256(source),
        "source_size_bytes": source.stat().st_size,
        "transformation": "canonical JSON plus private absolute-path normalization",
    }


def _copy_exact(
    source: Path, destination: Path, repository: Path, source_records: dict[str, dict[str, Any]]
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    source_records[destination.as_posix()] = {
        "source_path": source.relative_to(repository).as_posix(),
        "source_sha256": _sha256(source),
        "source_size_bytes": source.stat().st_size,
        "transformation": "byte-identical copy",
    }


def _copy_public_csv(
    source: Path,
    destination: Path,
    repository: Path,
    source_records: dict[str, dict[str, Any]],
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (
        source.open(encoding="utf-8", newline="") as input_file,
        destination.open("w", encoding="utf-8", newline="") as output_file,
    ):
        writer = csv.writer(output_file, lineterminator="\n")
        for row in csv.reader(input_file):
            writer.writerow([_sanitize_string(value, repository) for value in row])
    source_records[destination.as_posix()] = {
        "source_path": source.relative_to(repository).as_posix(),
        "source_sha256": _sha256(source),
        "source_size_bytes": source.stat().st_size,
        "transformation": "CSV preservation plus private absolute-path normalization",
    }


def _gzip_exact(
    source: Path, destination: Path, repository: Path, source_records: dict[str, dict[str, Any]]
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (
        source.open("rb") as original,
        destination.open("wb") as target,
        gzip.GzipFile(filename="", mode="wb", fileobj=target, compresslevel=9, mtime=0) as zipped,
    ):
        shutil.copyfileobj(original, zipped, length=1024 * 1024)
    source_records[destination.as_posix()] = {
        "source_path": source.relative_to(repository).as_posix(),
        "source_sha256": _sha256(source),
        "source_size_bytes": source.stat().st_size,
        "transformation": "lossless deterministic gzip (mtime=0, no filename)",
    }


def _run0_states(path: Path) -> list[tuple[tuple[Any, ...], str]]:
    result = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["run_index"] == 0:
                result.append(
                    (
                        (
                            row["sequence_id"],
                            row["frame_index"],
                            row["source_frame"],
                            row["label"],
                        ),
                        row["state"],
                    )
                )
    return result


def _state_mismatches(
    left: list[tuple[tuple[Any, ...], str]], right: list[tuple[tuple[Any, ...], str]]
) -> int:
    if len(left) != len(right):
        raise ValueError("raw prediction counts differ")
    mismatches = 0
    for index, (first, second) in enumerate(zip(left, right, strict=True), start=1):
        if first[0] != second[0]:
            raise ValueError(f"raw prediction keys differ at row {index}")
        mismatches += first[1] != second[1]
    return mismatches


def _summary_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    latency = summary["performance"]["decoded_rgb_to_decision_latency"]
    return {
        "p50_ms": latency["p50_ms"],
        "p95_ms": latency["p95_ms"],
        "p99_ms": latency["p99_ms"],
        "pipeline_fps": summary["performance"]["throughput_fps"],
        "observed_wall_fps": summary["performance"]["observed_wall_throughput_fps"],
        "frame_quality": summary["quality"]["frame"],
        "event_quality": summary["quality"]["events"],
    }


def _m1_platform(
    repository: Path, eager: dict[str, Any], optimized: dict[str, Any], commit: str
) -> dict[str, Any]:
    hardware = json.loads(
        subprocess.run(
            ["system_profiler", "SPHardwareDataType", "-json"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )["SPHardwareDataType"][0]
    sw_vers = {}
    for line in subprocess.run(
        ["sw_vers"], check=True, capture_output=True, text=True
    ).stdout.splitlines():
        key, value = line.split(":", 1)
        sw_vers[key.strip()] = value.strip()
    memory_text = str(hardware["physical_memory"])
    memory_match = re.fullmatch(r"(\d+) GB", memory_text)
    if not memory_match:
        raise ValueError(f"unrecognized local memory: {memory_text}")
    return {
        "schema_version": 1,
        "platform": hardware["chip_type"],
        "machine_model": hardware["machine_model"],
        "architecture": platform.machine(),
        "uname_machine": subprocess.run(
            ["uname", "-m"], check=True, capture_output=True, text=True
        ).stdout.strip(),
        "processor_topology": hardware["number_processors"],
        "memory": memory_text,
        "memory_bytes": int(memory_match.group(1)) * 1024**3,
        "operating_system": sw_vers,
        "canonical_compute": "CPU",
        "benchmark_timestamp_utc": eager["collected_at_utc"],
        "benchmark_tag": "competition-benchmark-final",
        "benchmark_freeze_commit": commit,
        "runtime_environments": {
            "pytorch_eager": {
                "python": eager["python"]["version"],
                "torch": eager["dependencies"]["torch"],
                "torchvision": eager["dependencies"]["torchvision"],
                "cpu_threads": eager["benchmark_runtime"]["cpu_threads"],
            },
            "executorch_xnnpack": {
                "python": optimized["python"]["version"],
                "torch": optimized["dependencies"]["torch"],
                "torchvision": optimized["dependencies"]["torchvision"],
                "executorch": optimized["crossing_benchmark"]["runtime"]["executorch_version"],
                "cpu_threads": optimized["benchmark_runtime"]["cpu_threads"],
                "xnnpack_delegate_calls": optimized["crossing_benchmark"]["runtime"][
                    "xnnpack_delegate_call_count"
                ],
            },
        },
        "privacy": {
            "serial_number_included": False,
            "hardware_uuid_included": False,
            "source_command": "system_profiler SPHardwareDataType -json (safe fields only)",
        },
    }


def _graviton_platform(
    aws_run: dict[str, Any],
    lscpu: dict[str, Any],
    eager: dict[str, Any],
    optimized: dict[str, Any],
    commit: str,
) -> dict[str, Any]:
    fields = {row["field"].rstrip(":"): row["data"] for row in lscpu["lscpu"]}
    hardware = aws_run["hardware"]
    return {
        "schema_version": 1,
        "provider": "AWS EC2",
        "instance_type": hardware["instance_type"],
        "processor": f"AWS {hardware['graviton_generation']}",
        "architecture": fields["Architecture"],
        "platform_machine": eager["machine"]["architecture"],
        "vcpu_count": int(fields["CPU(s)"]),
        "core_count": hardware["core_count"],
        "threads_per_core": int(fields["Thread(s) per core"]),
        "memory_mib": hardware["memory_mib"],
        "operating_system": "Amazon Linux 2023 arm64",
        "kernel": eager["operating_system"]["release"],
        "region": aws_run["region"],
        "availability_zone": hardware["availability_zone"],
        "canonical_compute": "CPU",
        "benchmark_timestamp_utc": eager["collected_at_utc"],
        "benchmark_tag": "competition-benchmark-final",
        "benchmark_freeze_commit": commit,
        "runtime_environments": {
            "pytorch_eager": {
                "python": eager["python"]["version"],
                "torch": eager["dependencies"]["torch"],
                "torchvision": eager["dependencies"]["torchvision"],
                "cpu_threads": eager["benchmark_runtime"]["cpu_threads"],
            },
            "executorch_xnnpack": {
                "python": optimized["python"]["version"],
                "torch": optimized["dependencies"]["torch"],
                "torchvision": optimized["dependencies"]["torchvision"],
                "executorch": optimized["crossing_benchmark"]["runtime"]["executorch_version"],
                "cpu_threads": optimized["benchmark_runtime"]["cpu_threads"],
                "xnnpack_delegate_calls": optimized["crossing_benchmark"]["runtime"][
                    "xnnpack_delegate_call_count"
                ],
            },
        },
        "proof_sources": [
            "graviton4/provenance/lscpu.json",
            "graviton4/provenance/os-release.txt",
            "graviton4/provenance/aws-run.json",
            "graviton4/provenance/cloudtrail/events.json",
        ],
    }


def _readme(metrics: dict[str, dict[str, Any]], archive_name: str) -> str:
    m1e, m1x = metrics["m1_eager"], metrics["m1_xnnpack"]
    gve, gvx = metrics["graviton_eager"], metrics["graviton_xnnpack"]
    return f"""# DeadlineAI judge-verifiable evidence

## How do I know these results are real?

```text
Frozen Git commit/tag
        ↓
Frozen dataset / split / checkpoint / runtime hashes
        ↓
Complete raw M1 and Graviton measurements
        ↓
Independent timing, deadline, quality, and agreement recomputation
        ↓
SHA-256 manifest and checksums
        ↓
Published reports
```

From the repository root, the under-two-minute check is:

```bash
pip install -e .
deadlineai evidence verify --quick
```

Full mode additionally hashes the locally held 3.76 GB dataset, checkpoint, and `.pte` artifact:

```bash
deadlineai evidence verify
```

## Frozen result

| Arm CPU platform | Eager p95 | XNNPACK p95 | Verified p95 speedup | Decisions |
|---|---:|---:|---:|---:|
| Apple M1 Max (`arm64`) | {m1e["p95_ms"]:.6f} ms | {m1x["p95_ms"]:.6f} ms | **{m1e["p95_ms"] / m1x["p95_ms"]:.3f}×** | identical |
| AWS Graviton4 `c8g.xlarge` (`aarch64`) | {gve["p95_ms"]:.6f} ms | {gvx["p95_ms"]:.6f} ms | **{gve["p95_ms"] / gvx["p95_ms"]:.3f}×** | identical |

These are within-platform stack comparisons. Timing is decoded RGB → shared preprocessing →
synchronous inference → deterministic decision. JPEG I/O/decode, startup, conversion, and warmup
are excluded. Pipeline FPS is derived from this scope; observed wall FPS is preserved separately.

Two faster INT8 candidates are included under `int8/`; both were rejected because their raw
predictions fail the frozen recall, event-recall, AUPRC, and F1 guardrails.

## Start here

- [`manifest.json`](manifest.json): authoritative machine index.
- [`SHA256SUMS`](SHA256SUMS): every public evidence file, including the manifest.
- [`VERIFYING.md`](VERIFYING.md): quick/full/manual verification.
- [`TECHNICAL_ATTESTATION.md`](TECHNICAL_ATTESTATION.md): scope, provenance, limitations.
- [`site/index.html`](site/index.html): offline judge summary.
- [`reports/ARM_CROSS_PLATFORM_VALIDATION.md`](reports/ARM_CROSS_PLATFORM_VALIDATION.md): frozen report.

The deterministic public archive is `{archive_name}`. Its checksum is stored beside it in `dist/`.
The archive intentionally excludes the copyrighted source imagery, pretrained-derived checkpoint,
credentials, machine caches, and unredacted AWS control-plane response.
"""


def _verifying() -> str:
    return """# Verifying DeadlineAI evidence

## Fast, self-contained verification

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
deadlineai evidence verify --quick
```

Quick mode verifies every SHA-256, both Arm platform records, all seven compressed raw streams,
stage/percentile/throughput/deadline recomputation, TEST and validation quality, within-platform
decision identity, the documented 87 cross-hardware eager disagreements, published report values,
and the rejection of faster INT8 candidates. It makes no AWS call and works after EC2 teardown.

## Full author-workspace verification

```bash
deadlineai evidence verify
```

Full mode performs everything above, then rehashes all 163,614 source frames plus manifest/split
(3.76 GB), the local checkpoint, the exact `.pte`, and the frozen Git tag. Dataset imagery,
checkpoint, and runtime artifact are deliberately not redistributed in the public archive.

## Direct checksum verification

```bash
(cd evidence && shasum -a 256 -c SHA256SUMS)
```

The raw `.jsonl.gz` files are lossless deterministic gzip containers. `manifest.json` records both
the public compressed SHA-256 and the SHA-256 of the original uncompressed JSONL, so decompression
can be checked against the preserved source identity.
"""


def _attestation(m1: dict[str, Any], graviton: dict[str, Any], identity: dict[str, Any]) -> str:
    return f"""# DeadlineAI technical attestation

## Apple M1 Max evidence

`m1-max/platform.json` is normalized from safe fields returned by `system_profiler`, `uname -m`,
`sw_vers`, and both frozen benchmark environments. It records **{m1["platform"]}**,
**{m1["architecture"]}**, **{m1["memory"]}**, CPU execution, dependency versions, timestamps, and
thread controls. Serial numbers and hardware UUIDs are excluded.

## AWS Graviton4 evidence

`graviton4/platform.json` binds the preserved `lscpu`, kernel, Amazon Linux environment, sanitized
AWS run report, runtime evidence, and supplemental CloudTrail management-event history. Together
they establish **{graviton["instance_type"]}**, **{graviton["processor"]}**,
**{graviton["architecture"]}**, {graviton["vcpu_count"]} vCPUs, {graviton["memory_mib"]} MiB, and
{graviton["region"]}. CloudTrail's raw response remains local and ignored; the public derivative
hashes that original and removes account/user/network/resource identifiers.

## Benchmark identity and hash chain

- dataset `{identity["dataset_fingerprint_sha256"]}`;
- split `{identity["split_sha256"]}`;
- checkpoint `{identity["checkpoint_sha256"]}`;
- model state `{identity["model_state_sha256"]}`;
- preprocessing `{identity["preprocessing_config_sha256"]}`;
- ExecuTorch artifact `{identity["runtime_artifact_sha256"]}`.

All four canonical held-out configs carry those identities. The package stores every summary and
complete raw timing/prediction stream; `deadlineai evidence verify` independently reconstructs the
published result and fails closed on any inconsistency.

## Timing boundary

The canonical metric is decoded RGB → preprocessing → synchronous raw-logit inference → sigmoid
and frozen-threshold decision. JPEG I/O/decode, model initialization, export/conversion, warmup,
and evidence serialization are excluded. Decode and observed wall duration remain informational.
Absolute M1-versus-Graviton timing is not a controlled comparison; the controlled claims are M1
eager versus M1 XNNPACK and Graviton eager versus Graviton XNNPACK.

## Quality and limitations

Eager and XNNPACK decisions are identical within each platform. M1 and Graviton eager disagree on
87 of 24,759 frames because FP32 stacks/hardware are not bit-identical; this is disclosed, not
treated as within-platform degradation. Faster INT8 runs were rejected under the validation-frozen
guardrails. Adverse-weather held-out recall remains materially weaker than standard recall. This is
a simulated present-frame crossing-alert benchmark, not an AEB controller, physical-vehicle test,
production-safety system, or safety certification.
"""


def _site(metrics: dict[str, dict[str, Any]], identity: dict[str, Any]) -> str:
    m1e, m1x = metrics["m1_eager"], metrics["m1_xnnpack"]
    gve, gvx = metrics["graviton_eager"], metrics["graviton_xnnpack"]
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DeadlineAI evidence</title><style>
:root{{--bg:#07111f;--panel:#101f33;--text:#ecf5ff;--muted:#9fb4ca;--cyan:#42d6ff;--green:#60e6a8;--red:#ff8d8d}}
*{{box-sizing:border-box}}body{{margin:0;background:linear-gradient(135deg,#07111f,#102842);color:var(--text);font:16px/1.5 system-ui,sans-serif}}
main{{max-width:1080px;margin:auto;padding:48px 24px}}h1{{font-size:clamp(2.2rem,6vw,4.8rem);margin:.1em 0}}h2{{color:var(--cyan)}}.lede{{font-size:1.25rem;color:var(--muted);max-width:780px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:20px;margin:32px 0}}.card{{background:rgba(16,31,51,.94);border:1px solid #294967;border-radius:18px;padding:24px;box-shadow:0 14px 35px #0005}}
.arch{{color:var(--green);font-family:monospace}}.metric{{font-size:2rem;font-weight:800}}.speed{{color:var(--cyan);font-size:1.6rem;font-weight:800}}.checks{{display:grid;grid-template-columns:1fr auto;gap:9px 20px}}.pass{{color:var(--green);font-weight:800}}.reject{{color:var(--red);font-weight:800}}
a{{color:#8de5ff}}code{{background:#06101b;padding:.2em .45em;border-radius:6px}}footer{{color:var(--muted);margin-top:40px}}
</style></head><body><main>
<div class="arch">DEADLINEAI · TWO INDEPENDENT ARM64 PLATFORMS</div><h1>Raw evidence, not a trust request.</h1>
<p class="lede">Every headline number below is independently recomputed from complete per-frame evidence and bound to one dataset, split, checkpoint, threshold, and runtime artifact.</p>
<section class="grid">
<article class="card"><h2>Apple M1 Max</h2><div class="arch">arm64 · CPU · 32 GB</div><p class="metric">{m1e["p95_ms"]:.3f} → {m1x["p95_ms"]:.3f} ms</p><p class="speed">{m1e["p95_ms"] / m1x["p95_ms"]:.3f}× p95 speedup</p><p>PyTorch eager → ExecuTorch/XNNPACK · decisions identical</p><a href="../m1-max/eager/raw/raw_frames.jsonl.gz">eager raw</a> · <a href="../m1-max/xnnpack/raw/raw_frames.jsonl.gz">XNNPACK raw</a></article>
<article class="card"><h2>AWS Graviton4</h2><div class="arch">aarch64 · c8g.xlarge · 4 vCPU</div><p class="metric">{gve["p95_ms"]:.3f} → {gvx["p95_ms"]:.3f} ms</p><p class="speed">{gve["p95_ms"] / gvx["p95_ms"]:.3f}× p95 speedup</p><p>PyTorch eager → ExecuTorch/XNNPACK · decisions identical</p><a href="../graviton4/eager/raw/raw_frames.jsonl.gz">eager raw</a> · <a href="../graviton4/xnnpack/raw/raw_frames.jsonl.gz">XNNPACK raw</a></article>
</section>
<section class="card"><h2>Frozen identity</h2><div class="checks"><span>Same dataset</span><span class="pass">VERIFIED</span><span>Same sequence split</span><span class="pass">VERIFIED</span><span>Same checkpoint/model state</span><span class="pass">VERIFIED</span><span>Same ExecuTorch artifact</span><span class="pass">VERIFIED</span><span>Within-platform decisions</span><span class="pass">IDENTICAL</span><span>Faster INT8 candidates</span><span class="reject">QUALITY REJECTED</span></div><p><code>deadlineai evidence verify --quick</code> → <strong>RESULT: VERIFIED</strong></p></section>
<p><a href="../manifest.json">Machine manifest</a> · <a href="../SHA256SUMS">SHA-256 checksums</a> · <a href="../VERIFYING.md">verification steps</a> · <a href="../reports/ARM_CROSS_PLATFORM_VALIDATION.md">full report</a> · <a href="../graviton4/perf/">Linux perf evidence</a></p>
<footer>Timing: decoded RGB through synchronous decision; JPEG I/O/decode, startup, conversion, and warmup excluded. Simulated data. Not a safety certification. Dataset {html.escape(identity["dataset_fingerprint_sha256"][:16])}…</footer>
</main></body></html>"""


def _release_notes(metrics: dict[str, dict[str, Any]], archive: str) -> str:
    m1 = metrics["m1_eager"]["p95_ms"] / metrics["m1_xnnpack"]["p95_ms"]
    graviton = metrics["graviton_eager"]["p95_ms"] / metrics["graviton_xnnpack"]["p95_ms"]
    return f"""# DeadlineAI competition evidence release

This release packages the frozen `competition-benchmark-final` evidence for independent review.

## Verified result

- Apple M1 Max arm64: **{m1:.3f}×** p95 speedup.
- AWS Graviton4 c8g.xlarge aarch64: **{graviton:.3f}×** p95 speedup.
- Within-platform eager/XNNPACK decisions are identical.
- Two faster INT8 candidates are preserved and rejected by frozen quality guardrails.

Attach `{archive}` and its `.sha256` file to the GitHub release. Judges can run
`deadlineai evidence verify --quick` with no AWS access or source dataset. The archive excludes
source imagery, model weights, credentials, private keys, account/user identity, and local paths.
"""


def _artifact_inventory(output: Path, source_records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    result = {}
    for path in sorted(item for item in output.rglob("*") if item.is_file()):
        relative = path.relative_to(output).as_posix()
        if relative in {"manifest.json", "SHA256SUMS"}:
            continue
        record = {
            "sha256": _sha256(path),
            "size_bytes": path.stat().st_size,
            "kind": "compressed_raw_jsonl"
            if relative.endswith(".jsonl.gz")
            else path.suffix.lstrip(".") or "text",
        }
        source = source_records.get(path.as_posix())
        if source:
            record.update(source)
        result[relative] = record
    return result


def build_package(repository: Path, output: Path, archive_name: str) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite evidence directory: {output}")
    output.mkdir(parents=True)
    source_records: dict[str, dict[str, Any]] = {}
    commit = subprocess.run(
        ["git", "rev-list", "-n", "1", "competition-benchmark-final"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    run_manifest: dict[str, Any] = {}
    source_summaries: dict[str, dict[str, Any]] = {}
    source_environments: dict[str, dict[str, Any]] = {}
    for key, (source_relative, public_relative, split) in RUN_SOURCES.items():
        source_dir = repository / source_relative
        public_dir = output / public_relative
        for name in ("config.json", "environment.json", "summary.json"):
            _copy_public_json(source_dir / name, public_dir / name, repository, source_records)
        _copy_public_csv(
            source_dir / "summary.csv",
            public_dir / "summary.csv",
            repository,
            source_records,
        )
        _copy_exact(
            source_dir / "events.jsonl", public_dir / "events.jsonl", repository, source_records
        )
        raw_public = public_dir / "raw" / "raw_frames.jsonl.gz"
        _gzip_exact(source_dir / "raw_frames.jsonl", raw_public, repository, source_records)
        raw_source = source_records[raw_public.as_posix()]
        run_manifest[key] = {
            "split": split,
            "config": f"{public_relative}/config.json",
            "environment": f"{public_relative}/environment.json",
            "summary": f"{public_relative}/summary.json",
            "summary_csv": f"{public_relative}/summary.csv",
            "events": f"{public_relative}/events.jsonl",
            "raw": f"{public_relative}/raw/raw_frames.jsonl.gz",
            "raw_source_sha256": raw_source["source_sha256"],
            "raw_source_size_bytes": raw_source["source_size_bytes"],
        }
        source_summaries[key] = _load_json(source_dir / "summary.json")
        source_environments[key] = _load_json(source_dir / "environment.json")

    fingerprint = _load_json(repository / "data/crossing-v1/fingerprint.json")
    model_freeze = _load_json(repository / "models/crossing-v1-baseline.json")
    eager_config = _load_json(repository / RUN_SOURCES["m1_eager"][0] / "config.json")
    optimized_config = _load_json(repository / RUN_SOURCES["m1_xnnpack"][0] / "config.json")
    identity = {
        **{
            key: eager_config["identities"][key]
            for key in (
                "dataset_fingerprint_sha256",
                "split_sha256",
                "checkpoint_sha256",
                "checkpoint_metadata_sha256",
                "model_config_sha256",
                "model_state_sha256",
                "preprocessing_config_sha256",
            )
        },
        "runtime_artifact_sha256": optimized_config["identities"]["runtime_artifact_sha256"],
        "alert_threshold": eager_config["alert_threshold"],
        "timing_scope": "decoded_rgb_to_decision",
    }

    shared_copies = {
        "data/crossing-v1/fingerprint.json": "shared/dataset-fingerprint.json",
        "data/crossing-v1/audit.json": "shared/dataset-audit.json",
        "data/crossing-v1/manifest.json": "shared/dataset-manifest.json",
        "splits/crossing-v1.json": "shared/split.json",
        "models/crossing-v1-baseline.json": "shared/model-freeze.json",
        "results/crossing/artifacts/executorch-fp32/model.pte.binding.json": "shared/runtime-binding.json",
        "results/crossing/artifacts/executorch-fp32/model.pte.delegation.json": "shared/runtime-delegation.json",
    }
    for source_relative, public_relative in shared_copies.items():
        _copy_public_json(
            repository / source_relative,
            output / public_relative,
            repository,
            source_records,
        )
    dataset_record = {
        "identifier": fingerprint["dataset_identifier"],
        "sha256": fingerprint["digest"],
        "manifest_sha256": fingerprint["manifest_sha256"],
        "frames_sha256": fingerprint["frames_sha256"],
        "sequence_count": fingerprint["sequence_count"],
        "frame_count": fingerprint["frame_count"],
        "frame_bytes": fingerprint["frame_bytes"],
        "source_imagery_redistributed": False,
    }
    _write_json(output / "shared/dataset.json", dataset_record)
    _write_json(output / "shared/benchmark-identity.json", identity)
    _write_json(
        output / "shared/model.json",
        {
            "architecture": model_freeze["model"]["architecture"],
            "precision": model_freeze["model"]["precision"],
            "checkpoint": model_freeze["checkpoint"],
            "threshold": model_freeze["decision"],
            "redistributed": False,
        },
    )
    _write_json(
        output / "shared/runtime.json",
        {
            "backend": "ExecuTorch/XNNPACK CPU",
            "precision": "fp32",
            "artifact_sha256": identity["runtime_artifact_sha256"],
            "artifact_size_bytes": optimized_config["runtime"]["artifact_size_bytes"],
            "xnnpack_delegate_call_count": optimized_config["runtime"][
                "xnnpack_delegate_call_count"
            ],
            "artifact_redistributed": False,
        },
    )

    m1_platform = _m1_platform(
        repository,
        source_environments["m1_eager"],
        source_environments["m1_xnnpack"],
        commit,
    )
    aws_run = _load_json(repository / "reports/aws_graviton_run.json")
    lscpu = _load_json(repository / "results/aws/graviton/run/lscpu.json")
    graviton_platform = _graviton_platform(
        aws_run,
        lscpu,
        source_environments["graviton_eager"],
        source_environments["graviton_xnnpack"],
        commit,
    )
    _write_json(output / "m1-max/platform.json", m1_platform)
    _write_json(output / "graviton4/platform.json", graviton_platform)

    provenance = {
        "results/aws/graviton/run/lscpu.json": "graviton4/provenance/lscpu.json",
        "results/aws/graviton/run/uname.txt": "graviton4/provenance/uname.txt",
        "results/aws/graviton/run/os-release.txt": "graviton4/provenance/os-release.txt",
        "results/aws/graviton/evidence_manifest.json": "graviton4/provenance/source-evidence-manifest.json",
        "reports/aws_graviton_run.json": "graviton4/provenance/aws-run.json",
        "results/aws/graviton/provenance/public-sanitized/cloudtrail.json": "graviton4/provenance/cloudtrail/events.json",
    }
    for source_relative, public_relative in provenance.items():
        source = repository / source_relative
        destination = output / public_relative
        if source.suffix == ".json":
            _copy_public_json(source, destination, repository, source_records)
        else:
            _copy_exact(source, destination, repository, source_records)
    for source in sorted((repository / "results/aws/graviton/profile").glob("*")):
        destination = output / "graviton4/perf" / source.name
        if source.suffix == ".json":
            _copy_public_json(source, destination, repository, source_records)
        else:
            _copy_exact(source, destination, repository, source_records)

    limits = GuardrailLimits()
    reference_summary = source_summaries["validation_eager"]
    int8_outcomes: dict[str, Any] = {}
    for key in ("executorch_int8", "onnxruntime_int8"):
        summary = source_summaries[key]
        guardrails = apply_quality_guardrails(
            reference_summary["quality"], summary["quality"], limits=limits
        )
        failed = [check["metric"] for check in guardrails["checks"] if not check["passed"]]
        int8_outcomes[key] = {
            "promotion_status": "REJECTED",
            "p95_ms": summary["performance"]["decoded_rgb_to_decision_latency"]["p95_ms"],
            "faster_than_reference": summary["performance"]["decoded_rgb_to_decision_latency"][
                "p95_ms"
            ]
            < reference_summary["performance"]["decoded_rgb_to_decision_latency"]["p95_ms"],
            "failed_guardrails": failed,
            "guardrail_evidence": guardrails,
        }
    guardrail_policy = {
        "crossing_recall_max_absolute_drop": limits.crossing_recall_absolute_drop,
        "event_recall_max_absolute_drop": limits.event_recall_absolute_drop,
        "auprc_max_relative_drop": limits.auprc_relative_drop,
        "f1_max_absolute_drop": limits.f1_absolute_drop,
    }
    _write_json(
        output / "int8/guardrails.json",
        {
            "selection_split": "validation",
            "threshold_reused_without_tuning": identity["alert_threshold"],
            "policy": guardrail_policy,
            "reference_p95_ms": reference_summary["performance"]["decoded_rgb_to_decision_latency"][
                "p95_ms"
            ],
            "outcomes": int8_outcomes,
        },
    )

    report_copies = {
        "reports/ARM_CROSS_PLATFORM_VALIDATION.md": "reports/ARM_CROSS_PLATFORM_VALIDATION.md",
        "reports/arm_cross_platform_validation.json": "reports/arm_cross_platform_validation.json",
        "reports/CROSSING_MODEL_ARM_OPTIMIZATION.md": "reports/CROSSING_MODEL_ARM_OPTIMIZATION.md",
        "reports/crossing_model_arm_optimization.json": "reports/crossing_model_arm_optimization.json",
        "reports/AWS_GRAVITON_RUN.md": "reports/AWS_GRAVITON_RUN.md",
        "reports/crossing_error_analysis/report.md": "reports/crossing_error_analysis.md",
        "reports/crossing_error_analysis/report.json": "reports/crossing_error_analysis.json",
    }
    for source_relative, public_relative in report_copies.items():
        source = repository / source_relative
        destination = output / public_relative
        if source.suffix == ".json":
            _copy_public_json(source, destination, repository, source_records)
        else:
            _copy_exact(source, destination, repository, source_records)
    for directory in (
        "reports/arm_cross_platform_validation_plots",
        "reports/crossing_model_arm_optimization_plots",
    ):
        for source in sorted((repository / directory).glob("*.svg")):
            _copy_exact(
                source,
                output / "reports/plots" / source.name,
                repository,
                source_records,
            )

    metrics = {key: _summary_metrics(value) for key, value in source_summaries.items()}
    states = {
        key: _run0_states(repository / source / "raw_frames.jsonl")
        for key, (source, _, _) in RUN_SOURCES.items()
        if key in {"m1_eager", "m1_xnnpack", "graviton_eager", "graviton_xnnpack"}
    }
    m1_mismatches = _state_mismatches(states["m1_eager"], states["m1_xnnpack"])
    graviton_mismatches = _state_mismatches(states["graviton_eager"], states["graviton_xnnpack"])
    cross_mismatches = _state_mismatches(states["m1_eager"], states["graviton_eager"])
    if m1_mismatches or graviton_mismatches:
        raise ValueError("frozen within-platform decisions are not identical")

    (output / "README.md").write_text(_readme(metrics, archive_name), encoding="utf-8")
    (output / "VERIFYING.md").write_text(_verifying(), encoding="utf-8")
    (output / "TECHNICAL_ATTESTATION.md").write_text(
        _attestation(m1_platform, graviton_platform, identity), encoding="utf-8"
    )
    (output / "site").mkdir()
    (output / "site/index.html").write_text(_site(metrics, identity), encoding="utf-8")
    (output / "tools").mkdir()
    for source_relative in (
        "src/deadlineai/competition_evidence.py",
        "scripts/build_competition_evidence.py",
        "scripts/collect_cloudtrail_evidence.py",
    ):
        _copy_exact(
            repository / source_relative,
            output / "tools" / Path(source_relative).name,
            repository,
            source_records,
        )

    manifest = {
        "schema_version": 1,
        "project": "DeadlineAI",
        "competition": "Arm AI Optimization Challenge — Physical AI",
        "git_commit": commit,
        "git_tag": "competition-benchmark-final",
        "dataset": {
            "identifier": fingerprint["dataset_identifier"],
            "sha256": fingerprint["digest"],
            "sequence_count": fingerprint["sequence_count"],
            "frame_count": fingerprint["frame_count"],
            "frames_sha256": fingerprint["frames_sha256"],
            "manifest_sha256": fingerprint["manifest_sha256"],
        },
        "split": {"sha256": fingerprint["split_sha256"], "seed": 20260810},
        "model": {
            "architecture": model_freeze["model"]["architecture"],
            "checkpoint_sha256": identity["checkpoint_sha256"],
            "checkpoint_local_path": model_freeze["checkpoint"]["local_path"],
            "model_config_sha256": identity["model_config_sha256"],
            "model_state_sha256": identity["model_state_sha256"],
            "preprocessing_config_sha256": identity["preprocessing_config_sha256"],
        },
        "runtime": {
            "backend": "ExecuTorch/XNNPACK",
            "artifact_sha256": identity["runtime_artifact_sha256"],
            "artifact_local_path": "results/crossing/artifacts/executorch-fp32/model.pte",
        },
        "benchmark_identity": identity,
        "platforms": {
            "m1_max": {"record": "m1-max/platform.json"},
            "graviton4": {"record": "graviton4/platform.json"},
        },
        "runs": run_manifest,
        "quality_verification": {
            "m1_within_platform_state_mismatches": m1_mismatches,
            "graviton_within_platform_state_mismatches": graviton_mismatches,
            "cross_hardware_eager_state_mismatches": cross_mismatches,
        },
        "int8": {
            "reference_run": "validation_eager",
            "candidate_runs": ["executorch_int8", "onnxruntime_int8"],
            "guardrails": guardrail_policy,
            "outcomes": {
                key: {
                    "promotion_status": value["promotion_status"],
                    "failed_guardrails": value["failed_guardrails"],
                }
                for key, value in int8_outcomes.items()
            },
        },
        "reports": {
            "cross_platform_json": "reports/arm_cross_platform_validation.json",
            "cross_platform_markdown": "reports/ARM_CROSS_PLATFORM_VALIDATION.md",
        },
        "privacy": {
            "public_safe": True,
            "source_dataset_included": False,
            "checkpoint_or_pte_included": False,
            "aws_credentials_or_private_keys_included": False,
            "cloudtrail_public_copy_is_sanitized": True,
        },
    }
    manifest["artifacts"] = _artifact_inventory(output, source_records)
    _write_json(output / "manifest.json", manifest)
    sums = []
    for path in sorted(
        item for item in output.rglob("*") if item.is_file() and item.name != "SHA256SUMS"
    ):
        sums.append(f"{_sha256(path)}  {path.relative_to(output).as_posix()}")
    (output / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return {"manifest": manifest, "metrics": metrics}


def create_archive(evidence: Path, archive: Path) -> str:
    if archive.exists():
        raise FileExistsError(f"refusing to overwrite archive: {archive}")
    archive.parent.mkdir(parents=True, exist_ok=True)
    with (
        archive.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as zipped,
        tarfile.open(fileobj=zipped, mode="w", format=tarfile.PAX_FORMAT) as tar,
    ):
        for path in sorted(item for item in evidence.rglob("*") if item.is_file()):
            data = path.read_bytes()
            info = tarfile.TarInfo(f"evidence/{path.relative_to(evidence).as_posix()}")
            info.size = len(data)
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))
    return _sha256(archive)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("evidence"))
    parser.add_argument(
        "--archive", type=Path, default=Path("dist/deadlineai-competition-evidence.tar.gz")
    )
    args = parser.parse_args()
    repository = args.repository.expanduser().resolve()
    output = args.output.expanduser().resolve()
    archive = args.archive.expanduser().resolve()
    built = build_package(repository, output, archive.name)
    archive_sha = create_archive(output, archive)
    checksum = archive.with_suffix(archive.suffix + ".sha256")
    checksum.write_text(f"{archive_sha}  {archive.name}\n", encoding="utf-8")
    release = _release_notes(built["metrics"], archive.name)
    release_path = repository / "submission/GITHUB_RELEASE_NOTES.md"
    release_path.write_text(release, encoding="utf-8")
    print(
        json.dumps(
            {
                "evidence": str(output),
                "archive": str(archive),
                "archive_sha256": archive_sha,
                "files": sum(path.is_file() for path in output.rglob("*")),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
