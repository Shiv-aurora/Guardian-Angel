# DeadlineAI

DeadlineAI is a reproducible Physical AI benchmark/runtime for deadline-sensitive perception
pipelines on Arm hardware. The Phase 1 scenario is a simulated warehouse robot whose forward-facing
camera feeds a person detector and a deterministic hazard-zone policy that produces `GO`, `SLOW`, or
`STOP`.

> **Current status: PHASE 1.5 — FROZEN STAGE 0 BASELINE PROTOCOL.** Optimization work has not
> started. This repository contains no benchmark dataset and makes no performance, quality, or
> safety claims. The governing methodology is [`docs/BENCHMARK_PROTOCOL.md`](docs/BENCHMARK_PROTOCOL.md).

## Research question

Can end-to-end reaction latency and deadline violations on Arm hardware be reduced without materially
reducing detection or decision quality?

Latency deadlines matter because a perception result that arrives after a control deadline may no
longer describe the world in time for a physical system to react. DeadlineAI therefore preserves
quality metrics alongside stage-level latency and deadline violations. It is a controlled benchmark,
not a production robotics controller or safety-certified system.

## Phase 1 architecture

```text
decoded video frame
  -> backend preprocessing
  -> torchvision SSDLite320 MobileNetV3 detector (COCO weights, CPU only)
  -> person detections
  -> deterministic normalized SLOW/STOP regions
  -> GO / SLOW / STOP
  -> raw evidence + aggregate metrics
```

The detector implements a backend-neutral interface with explicit preprocessing, inference,
synchronization, and cleanup hooks. The baseline backend is
`torchvision.models.detection.ssdlite320_mobilenet_v3_large` with official
`SSDLite320_MobileNet_V3_Large_Weights.COCO_V1` weights. It hard-codes `torch.device("cpu")` and does
not silently use or fall back to MPS/GPU.

The decision policy checks the centroid of each qualifying COCO `person` bounding box. A centroid in
the inner region yields `STOP`; one in the outer region yields `SLOW`; otherwise the action is `GO`.
Regions and the confidence threshold are configurable. Robot speed telemetry is carried to the
decision interface but intentionally does not change the auditable Phase 1 policy.

## Install on Apple Silicon macOS

Python 3.11–3.13 is supported. PyTorch/torchvision wheel availability is the reason Python 3.14 is
not accepted yet. Confirm that the selected interpreter and machine are native Arm:

```bash
uname -m                         # must print arm64 on Apple Silicon
python3.13 -m venv .venv        # use python3.11 or python3.12 if preferred
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
pytest
deadlineai --help
deadlineai environment          # inspect machine.architecture; do not assume it is Arm
```

The official model weights are downloaded by torchvision on the first real benchmark/smoke run.
The core tests mock detector outputs and never download or run the model.

## Dataset

No videos, labels, telemetry, or fabricated benchmark values are included. The complete manifest,
annotation, event, and telemetry JSON contracts are documented in [`data/README.md`](data/README.md).
The empty placement contract for the externally supplied working dataset is in
[`data/warehouse-v1/README.md`](data/warehouse-v1/README.md). Validate, audit, and fingerprint it
before benchmarking:

```bash
deadlineai dataset validate --manifest data/warehouse-v1/manifest.json
deadlineai dataset audit --manifest data/warehouse-v1/manifest.json --json
deadlineai dataset fingerprint --manifest data/warehouse-v1/manifest.json --json
```

Sparse frame annotations are allowed. Performance is measured on every decoded frame, while quality
denominators only include frames/events with the required ground truth. Missing denominators are
serialized as `null`, never as invented precision.

## Benchmark

```bash
deadlineai benchmark \
  --manifest data/warehouse-v1/manifest.json \
  --config configs/baseline.toml \
  --output results/baseline
```

The output directory must be new or empty; existing evidence is never overwritten. If the manifest
is absent, the CLI lists the required inputs and exits without initializing the model or writing
results. Benchmark lifecycle logs are structured JSON on stderr; the final machine-readable status
is printed on stdout.

The frozen configuration identifies this implementation as experiment `baseline`, backend
`torch-cpu`, device `cpu`, precision `fp32`, and optimization Stage 0. The benchmark validates and
fingerprints all dataset source files before constructing the model.

Each run writes:

```text
results/<run-id>/
├── config.json
├── environment.json
├── raw_frames.jsonl
├── events.jsonl
├── summary.json
└── summary.csv
```

`raw_frames.jsonl` preserves nanosecond preprocessing, inference, decision, and end-to-end timings,
decisions, qualifying person detections, annotation joins, telemetry joins, deadline status, and
sampled RSS. `events.jsonl` preserves per-run hazard-event outcomes and detection delays.
`summary.json` reports p50/p95/p99 latency, FPS, sampled peak RSS, overall and hazard-specific
deadline violations, detection precision/recall, decision accuracy, false/missed STOP rates,
hazard-event recall, and event delay when the corresponding labels exist.

Person precision/recall is frame-level. When an optional ground-truth box is supplied, a person
detection must reach IoU 0.5 to match that positive frame; otherwise presence/absence labels are used.

## Reproducibility methodology

- Model construction and official-weight loading occur outside timed inference.
- Configurable warmups run before measured frames.
- Stage boundaries use `time.perf_counter_ns()`; accelerator backends must implement synchronization.
- Runs repeat the complete clip sequence and retain every measured frame.
- Aggregates are calculated only after raw measurements have been collected.
- The environment report records UTC time, Git commit/dirty state, Python/macOS/architecture/CPU,
  dependency versions, backend, model, weights, and thread count.
- The config records dataset identifier, a canonical SHA-256 over the manifest and every referenced
  video/annotation/telemetry file, seed, thresholds, regions, deadline, warmup, repeat count, and
  timing scope.
- Throughput covers the measured frame loop (including decode/orchestration); per-frame end-to-end
  latency begins with preprocessing and ends after the deterministic decision.
- RSS is sampled after measured frames; it is explicitly labeled as sampled process RSS.

## Licensing and third-party components

DeadlineAI source code is MIT licensed. That license does **not** relicense PyTorch, torchvision,
OpenCV, NumPy, psutil, their transitive dependencies, the COCO dataset, or torchvision model weights.
Users must review and comply with each third-party component's license and model-weight metadata.

## Planned later phases (not implemented)

- quantization and alternate Arm-friendly runtimes (ONNX Runtime, ExecuTorch/XNNPACK, possibly Core ML)
- thread tuning, memory reuse, and preprocessing improvements
- asynchronous or pipelined execution and deadline-aware adaptive scheduling
- Arm performance profiling
- validation on a second Arm64 hardware platform

No Phase 2 optimization should be inferred from the current code or documentation.
