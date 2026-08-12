# DeadlineAI judge-verifiable evidence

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
| Apple M1 Max (`arm64`) | 11.650425 ms | 2.239875 ms | **5.201×** | identical |
| AWS Graviton4 `c8g.xlarge` (`aarch64`) | 8.134052 ms | 2.149505 ms | **3.784×** | identical |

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

The deterministic public archive is `deadlineai-competition-evidence.tar.gz`. Its checksum is stored beside it in `dist/`.
The archive intentionally excludes the copyrighted source imagery, pretrained-derived checkpoint,
credentials, machine caches, and unredacted AWS control-plane response.
