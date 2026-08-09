# DeadlineAI AEB

DeadlineAI is a reproducible Physical AI benchmark for measuring and optimizing the
latency-critical pedestrian perception path of a simulated Automatic Emergency Braking system on
Arm hardware.

> **Current status: PHASE 1.5 — FROZEN STAGE 0 BASELINE PROTOCOL.** Optimization has not started.
> This repository contains no benchmark dataset and makes no performance, production-safety, or
> automotive-certification claims. The governing methodology is
> [`docs/BENCHMARK_PROTOCOL.md`](docs/BENCHMARK_PROTOCOL.md).

DeadlineAI AEB is one narrow, controlled ADAS perception benchmark. It is not a full autonomous
driving stack, does not control a real vehicle, and is not a production or certified automotive
safety system. Camera-only input creates a reproducible benchmark; it is not presented as a
complete modern automotive sensor suite.

## Research question

> How much can the AEB perception-and-decision path be accelerated on Arm hardware without
> materially reducing pedestrian detection or braking-decision quality?

DeadlineAI preserves quality evidence alongside stage latency and deadline violations. A fast
answer is not useful if the detector misses a pedestrian or the deterministic policy fails to emit
the expected braking action.

## Stage 0 pipeline

```text
forward-facing camera video
      ↓
torchvision SSDLite320 MobileNetV3 pedestrian detector
      ↓
deterministic normalized AEB risk-region policy
      ↓
CLEAR / WARN / BRAKE
      ↓
raw latency, deadline, detection, and braking-quality evidence
```

- `CLEAR`: no detected pedestrian currently creates meaningful collision risk.
- `WARN`: a detected pedestrian is inside the outer warning region but outside the critical region.
- `BRAKE`: a detected pedestrian is inside the inner critical collision-risk region.

The policy uses the centroid of each qualifying COCO `person` bounding box. The inner critical
region takes precedence over the outer warning region, and the most conservative qualifying action
wins when several people are detected. Regions and confidence are configurable. Optional simulated
vehicle telemetry is joined to each frame but does not change the deliberately simple Stage 0
policy. DeadlineAI does not model vehicle dynamics, predict trajectories, or perform sensor fusion.

## Frozen baseline

The backend-neutral detector interface has explicit preprocessing, inference, synchronization, and
cleanup hooks. Stage 0 uses:

- `torchvision.models.detection.ssdlite320_mobilenet_v3_large`;
- official `SSDLite320_MobileNet_V3_Large_Weights.COCO_V1` weights;
- COCO `person` class ID 1;
- PyTorch on CPU only;
- FP32;
- no MPS, quantization, ONNX, ExecuTorch, Core ML, custom NEON kernels, concurrency, or pipelining.

The CPU device is explicit; the implementation does not silently use or fall back to MPS/GPU.
Configuration is frozen in [`configs/baseline.toml`](configs/baseline.toml). No values have been
tuned for speed.

## Install on Apple Silicon macOS

Python 3.11–3.13 is supported. PyTorch/torchvision wheel availability is why Python 3.14 is not yet
accepted.

```bash
uname -m                         # must print arm64 on Apple Silicon
python3.13 -m venv .venv        # Python 3.11 or 3.12 also works
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
pytest
deadlineai --help
deadlineai environment          # verify machine.architecture; do not assume Arm
```

Official weights are downloaded by torchvision only on the first real model run. Normal tests mock
detector outputs and never download or execute the model.

## Dataset

No videos, annotations, telemetry, manifests, or fabricated benchmark values are included. The
external `aeb-v1` contract is documented in [`data/README.md`](data/README.md) and the empty
placement directory is [`data/aeb-v1/`](data/aeb-v1/README.md).

When reviewed data is supplied later, run the read-only gates before inference:

```bash
deadlineai dataset validate --manifest data/aeb-v1/manifest.json
deadlineai dataset audit --manifest data/aeb-v1/manifest.json --json
deadlineai dataset fingerprint --manifest data/aeb-v1/manifest.json --json
```

Fingerprinting covers the manifest and every referenced video, annotation, and telemetry byte.
Sparse frame labels are permitted: performance is measured on every decoded frame, while quality
denominators include only frames or events with the required ground truth. Missing denominators are
serialized as `null`, never invented.

## Run the benchmark later

Only after a real dataset passes the gates:

```bash
deadlineai benchmark \
  --manifest data/aeb-v1/manifest.json \
  --config configs/baseline.toml \
  --output results/baseline
```

The output directory must be new or empty; evidence is never overwritten. If the manifest is
missing, DeadlineAI explains which inputs are required and exits before model initialization or
result creation.

Each completed run writes:

```text
results/<run-id>/
├── config.json
├── environment.json
├── raw_frames.jsonl
├── events.jsonl
├── summary.json
└── summary.csv
```

Raw evidence retains preprocessing, inference, deterministic decision, and end-to-end nanosecond
timings; person detections; joined annotations and vehicle telemetry; actions; deadline status; and
sampled RSS. Aggregates include p50/p95/p99 latency, throughput, sampled peak RSS, pedestrian
precision/recall, action accuracy, false/missed BRAKE rates, hazard-event recall, and event-detection
delay in frames and milliseconds.

The canonical `--deadline-ms` remains the primary experimental latency budget. It defaults to
100 ms, which is a benchmark control—not a universal automotive safety standard. The baseline also
reports compliance at configurable 50, 100, 150, and 200 ms thresholds, including overall,
hazard-frame, and expected-BRAKE-frame violation counts.

## Reproducibility controls

- Model construction and official-weight loading occur outside timed inference.
- Configurable warmups run before measured frames.
- Stage boundaries use `time.perf_counter_ns()`; future asynchronous backends must synchronize.
- Runs repeat the complete clip sequence and retain every measured frame.
- Aggregates are calculated only after raw measurements are collected.
- Environment evidence records UTC time, Git commit/dirty state, Python, macOS, architecture, CPU,
  dependency versions, backend, model, weights, and thread count.
- Configuration records dataset identity and canonical fingerprint, seed, thresholds, regions,
  primary and reported deadlines, warmup, repetitions, and timing scope.
- Throughput covers decode/orchestration and the measured frame loop; per-frame end-to-end timing
  begins with preprocessing and ends after the deterministic policy.
- RSS is labeled as sampled process RSS rather than a precise allocator measurement.

## Licensing

DeadlineAI source is MIT licensed. This does not relicense PyTorch, torchvision, OpenCV, NumPy,
psutil, their dependencies, COCO, model weights, or any future external dataset. Review each
component's terms, dataset provenance, labeling method, and redistribution rights separately.

## Planned later phases—not implemented

- quantization and alternate Arm-friendly runtimes;
- thread tuning, memory reuse, or preprocessing changes;
- asynchronous/pipelined execution or adaptive scheduling;
- Arm performance profiling;
- future radar or sensor-fusion research;
- validation on a second Arm64 platform.

No Phase 2 optimization or benchmark claim should be inferred from this repository.
