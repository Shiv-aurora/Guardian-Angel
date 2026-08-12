#!/usr/bin/env python3
"""Build the Guardian Angel public layer around frozen DeadlineAI benchmark evidence."""

# The generated Markdown/HTML templates intentionally keep judge-readable table and markup lines.
# ruff: noqa: E501, RUF001

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path
from typing import Any

from deadlineai.competition_evidence import verify_evidence_package


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def _write_json(path: Path, value: Any) -> None:
    path.write_bytes(_json_bytes(value))


def _p95(summary: dict[str, Any]) -> float:
    return float(summary["performance"]["decoded_rgb_to_decision_latency"]["p95_ms"])


def _metrics(evidence: Path) -> dict[str, dict[str, float]]:
    sources = {
        "m1": ("m1-max/eager/summary.json", "m1-max/xnnpack/summary.json"),
        "graviton": ("graviton4/eager/summary.json", "graviton4/xnnpack/summary.json"),
    }
    result: dict[str, dict[str, float]] = {}
    for platform, (eager_path, xnnpack_path) in sources.items():
        eager = _p95(_read_json(evidence / eager_path))
        xnnpack = _p95(_read_json(evidence / xnnpack_path))
        result[platform] = {
            "eager_p95_ms": eager,
            "xnnpack_p95_ms": xnnpack,
            "p95_speedup": eager / xnnpack,
        }
    return result


def _readme(metrics: dict[str, dict[str, float]], archive_name: str) -> str:
    return f"""# Guardian Angel

**Millisecond pedestrian awareness for EVs**

Guardian Angel is a low-latency pedestrian-crossing perception system for intelligent vehicles,
optimized for Arm CPUs with ExecuTorch/XNNPACK and validated on Apple M1 Max and AWS Graviton4.

| Arm platform | PyTorch eager p95 | ExecuTorch/XNNPACK p95 | Verified speedup |
|---|---:|---:|---:|
| Apple M1 Max (`arm64`) | {metrics["m1"]["eager_p95_ms"]:.3f} ms | {metrics["m1"]["xnnpack_p95_ms"]:.3f} ms | **{metrics["m1"]["p95_speedup"]:.3f}×** |
| AWS Graviton4 (`aarch64`) | {metrics["graviton"]["eager_p95_ms"]:.3f} ms | {metrics["graviton"]["xnnpack_p95_ms"]:.3f} ms | **{metrics["graviton"]["p95_speedup"]:.3f}×** |

This directory is a public branding and navigation layer. It references the byte-preserved
`../evidence` tree produced under the historical project name DeadlineAI. That frozen tree retains
its original manifest, checksums, raw timing files, dataset/split/model/runtime identities, and Git
tag. The rename did not rewrite technical history.

Verify the branded layer and frozen benchmark beneath it:

```bash
guardian-angel evidence verify --quick
guardian-angel evidence verify
```

The stable `deadlineai` command and Python namespace remain available for compatibility. The new
deterministic public archive is `{archive_name}`; the historical
`deadlineai-competition-evidence.tar.gz` remains unchanged.

Timing covers decoded RGB → preprocessing → synchronous inference → deterministic decision. It
excludes JPEG decode/I/O, startup, conversion, and warmup. The workload uses simulated CARLA data,
is not a complete AEB system or vehicle controller, and is not safety certified. Adverse-weather
recall remains a material limitation.
"""


def _verifying() -> str:
    return """# Verify Guardian Angel evidence

The public layer authenticates and delegates to the frozen DeadlineAI-era evidence tree. Quick mode
rehashes the public layer and every frozen public artifact, reconstructs metrics from compressed raw
streams, checks quality and decision agreement, and validates both Arm platform attestations:

```bash
pip install -e .
guardian-angel evidence verify --quick
```

Full mode additionally rehashes the locally held source dataset, checkpoint, runtime artifact, and
the frozen benchmark Git tag:

```bash
guardian-angel evidence verify
```

The compatibility command remains valid:

```bash
deadlineai evidence verify --quick
```
"""


def _attestation(metrics: dict[str, dict[str, float]], historical_manifest: dict[str, Any]) -> str:
    identity = historical_manifest["benchmark_identity"]
    return f"""# Guardian Angel — Technical Attestation

Guardian Angel is the public name of the system benchmarked under the historical name DeadlineAI.
This public layer does not alter or replace the frozen evidence. It authenticates the original
manifest and checksum ledger, then delegates verification to the same complete raw timing and
prediction streams.

## Verified result

| Arm platform | Eager p95 | XNNPACK p95 | p95 speedup |
|---|---:|---:|---:|
| Apple M1 Max (`arm64`) | {metrics["m1"]["eager_p95_ms"]:.6f} ms | {metrics["m1"]["xnnpack_p95_ms"]:.6f} ms | {metrics["m1"]["p95_speedup"]:.6f}× |
| AWS Graviton4 (`aarch64`) | {metrics["graviton"]["eager_p95_ms"]:.6f} ms | {metrics["graviton"]["xnnpack_p95_ms"]:.6f} ms | {metrics["graviton"]["p95_speedup"]:.6f}× |

Within each platform, every selected XNNPACK decision matches its eager reference. Cross-hardware
floating-point outputs are not claimed to be identical.

## Frozen technical identity

- Dataset SHA-256: `{identity["dataset_fingerprint_sha256"]}`
- Split SHA-256: `{identity["split_sha256"]}`
- Checkpoint SHA-256: `{identity["checkpoint_sha256"]}`
- Model-state SHA-256: `{identity["model_state_sha256"]}`
- Preprocessing SHA-256: `{identity["preprocessing_config_sha256"]}`
- ExecuTorch artifact SHA-256: `{identity["runtime_artifact_sha256"]}`
- Historical benchmark tag: `{historical_manifest["git_tag"]}`
- Historical Python namespace: `deadlineai`

## Claim boundary

Latency covers preprocessing, synchronous inference, and deterministic decision from decoded RGB;
JPEG I/O/decode, startup, conversion, and warmup are excluded. The workload uses simulated CARLA
data and is a crossing-alert perception component—not a complete AEB system, vehicle controller,
physical-vehicle validation, safety certification, or guarantee. Adverse-weather recall remains a
material limitation, and sampled peak RSS increased on both systems.
"""


def _site(metrics: dict[str, dict[str, float]]) -> str:
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Guardian Angel — verified Arm evidence</title><style>
:root{{--bg:#08111f;--panel:#101d30;--text:#eef6ff;--muted:#a8b7cb;--accent:#5eead4;--pass:#86efac}}
*{{box-sizing:border-box}}body{{margin:0;background:linear-gradient(145deg,#07101d,#10233b);color:var(--text);font:16px system-ui,sans-serif}}
main{{max-width:980px;margin:auto;padding:48px 24px}}h1{{font-size:48px;margin:0}}.tag{{color:var(--accent);font-weight:700;margin:8px 0 4px}}.sub{{color:var(--muted);margin-bottom:28px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:18px}}.card{{background:var(--panel);border:1px solid #29405e;border-radius:14px;padding:22px}}h2{{margin-top:0}}.metric{{font-size:26px;font-weight:800;color:var(--accent)}}table{{width:100%;border-collapse:collapse}}td{{padding:7px 0;border-bottom:1px solid #24364d}}td:last-child{{text-align:right;color:var(--pass);font-weight:700}}code{{color:#c4b5fd}}a{{color:var(--accent)}}
</style></head><body><main>
<h1>Guardian Angel</h1><div class="tag">Millisecond pedestrian awareness for EVs</div>
<div class="sub">Verified Arm performance evidence</div>
<div class="grid">
<section class="card"><h2>Apple M1 Max</h2><p><code>arm64</code></p><p>PyTorch eager: <strong>{metrics["m1"]["eager_p95_ms"]:.3f} ms p95</strong><br>ExecuTorch/XNNPACK: <strong>{metrics["m1"]["xnnpack_p95_ms"]:.3f} ms p95</strong></p><div class="metric">{metrics["m1"]["p95_speedup"]:.3f}× faster</div></section>
<section class="card"><h2>AWS Graviton4</h2><p><code>aarch64</code></p><p>PyTorch eager: <strong>{metrics["graviton"]["eager_p95_ms"]:.3f} ms p95</strong><br>ExecuTorch/XNNPACK: <strong>{metrics["graviton"]["xnnpack_p95_ms"]:.3f} ms p95</strong></p><div class="metric">{metrics["graviton"]["p95_speedup"]:.3f}× faster</div></section>
</div>
<section class="card" style="margin-top:18px"><h2>Frozen identity</h2><table>
<tr><td>Dataset hash</td><td>VERIFIED</td></tr><tr><td>Split hash</td><td>VERIFIED</td></tr>
<tr><td>Model hash</td><td>VERIFIED</td></tr><tr><td>Runtime artifact</td><td>VERIFIED</td></tr>
<tr><td>Decisions</td><td>PRESERVED WITHIN PLATFORM</td></tr></table>
<p><code>guardian-angel evidence verify --quick</code> → <strong>RESULT: VERIFIED</strong></p>
<p><a href="../../evidence/reports/ARM_CROSS_PLATFORM_VALIDATION.md">Open frozen cross-platform evidence</a></p></section>
</main></body></html>
"""


def _inventory(output: Path) -> dict[str, dict[str, Any]]:
    return {
        path.relative_to(output).as_posix(): {
            "sha256": _sha256(path),
            "size_bytes": path.stat().st_size,
        }
        for path in sorted(item for item in output.rglob("*") if item.is_file())
    }


def build_public_layer(repository: Path, output: Path, archive_name: str) -> dict[str, Any]:
    """Create the branding layer without modifying the historical evidence tree."""
    if output.exists():
        raise FileExistsError(f"refusing to overwrite public evidence layer: {output}")
    historical = repository / "evidence"
    if not historical.is_dir() or historical.is_symlink():
        raise FileNotFoundError("frozen evidence directory is missing")
    verify_evidence_package(historical, quick=True, repository_root=repository)
    historical_manifest = _read_json(historical / "manifest.json")
    if historical_manifest.get("project") != "DeadlineAI":
        raise ValueError("historical evidence no longer has the frozen DeadlineAI identity")
    metrics = _metrics(historical)
    output.mkdir(parents=True)
    (output / "README.md").write_text(_readme(metrics, archive_name), encoding="utf-8")
    (output / "VERIFYING.md").write_text(_verifying(), encoding="utf-8")
    (output / "TECHNICAL_ATTESTATION.md").write_text(
        _attestation(metrics, historical_manifest), encoding="utf-8"
    )
    (output / "site").mkdir()
    (output / "site/index.html").write_text(_site(metrics), encoding="utf-8")
    old_archive = repository / "dist/deadlineai-competition-evidence.tar.gz"
    manifest = {
        "schema": "guardian-angel-public-evidence-v1",
        "schema_version": 1,
        "project": "Guardian Angel",
        "tagline": "Millisecond pedestrian awareness for EVs",
        "description": (
            "Low-latency pedestrian-crossing perception for intelligent vehicles, optimized "
            "for Arm CPUs with ExecuTorch/XNNPACK and validated on M1 Max and Graviton4."
        ),
        "competition": historical_manifest["competition"],
        "historical_benchmark": {
            "project": "DeadlineAI",
            "python_namespace": "deadlineai",
            "evidence_path": "../evidence",
            "manifest_sha256": _sha256(historical / "manifest.json"),
            "sha256sums_sha256": _sha256(historical / "SHA256SUMS"),
            "git_commit": historical_manifest["git_commit"],
            "git_tag": historical_manifest["git_tag"],
            "archive_path": "dist/deadlineai-competition-evidence.tar.gz",
            "archive_sha256": _sha256(old_archive),
        },
        "benchmark_identity": historical_manifest["benchmark_identity"],
        "claims": metrics,
        "archive": archive_name,
        "artifacts": _inventory(output),
    }
    _write_json(output / "manifest.json", manifest)
    sums = [
        f"{_sha256(path)}  {path.relative_to(output).as_posix()}"
        for path in sorted(item for item in output.rglob("*") if item.is_file())
    ]
    (output / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return manifest


def create_public_archive(public_layer: Path, historical: Path, archive: Path) -> str:
    """Create one deterministic archive containing the wrapper and byte-identical evidence."""
    if archive.exists():
        raise FileExistsError(f"refusing to overwrite archive: {archive}")
    archive.parent.mkdir(parents=True, exist_ok=True)
    roots = (("guardian-angel-evidence", public_layer), ("evidence", historical))
    with (
        archive.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as zipped,
        tarfile.open(fileobj=zipped, mode="w", format=tarfile.PAX_FORMAT) as tar,
    ):
        for prefix, root in roots:
            for path in sorted(item for item in root.rglob("*") if item.is_file()):
                data = path.read_bytes()
                info = tarfile.TarInfo(f"{prefix}/{path.relative_to(root).as_posix()}")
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
    parser.add_argument("--output", type=Path, default=Path("guardian-angel-evidence"))
    parser.add_argument(
        "--archive", type=Path, default=Path("dist/guardian-angel-competition-evidence.tar.gz")
    )
    args = parser.parse_args()
    repository = args.repository.expanduser().resolve()
    output = args.output.expanduser().resolve()
    archive = args.archive.expanduser().resolve()
    build_public_layer(repository, output, archive.name)
    archive_sha = create_public_archive(output, repository / "evidence", archive)
    checksum = archive.with_suffix(archive.suffix + ".sha256")
    checksum.write_text(f"{archive_sha}  {archive.name}\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "public_evidence": str(output),
                "archive": str(archive),
                "archive_sha256": archive_sha,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
