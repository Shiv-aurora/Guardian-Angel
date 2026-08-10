# DeadlineAI AEB

DeadlineAI is a reproducible Physical AI benchmark for measuring and optimizing the
latency-critical pedestrian perception path of a simulated Automatic Emergency Braking system on
Arm hardware.

> **Current status: `aeb-v1` FROZEN; M1 MAX CPU MILESTONE MEASURED.** Stage 0 and controlled FP32
> runtime ablations have preserved local evidence. TorchScript is the current local winner under
> the frozen quality guardrails; see [`reports/M1_MAX_OPTIMIZATION.md`](reports/M1_MAX_OPTIMIZATION.md).
> The governing methodology remains [`docs/BENCHMARK_PROTOCOL.md`](docs/BENCHMARK_PROTOCOL.md).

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
decoded forward-camera RGB frame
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

## Frozen dataset

`aeb-v1@1.0.0` uses all six RGB image sequences in the official DVS-PedX CARLA sample: 4,083
400×150 JPEG frames and three upstream crossing events. Source imagery remains outside Git under
CC BY 4.0; the repository versions only provenance, deterministic annotations, and the manifest.
No bounding boxes, timestamps, FPS, or vehicle telemetry are invented.

Reconstruct the metadata from the verified local archive, then run the read-only gates:

```bash
deadlineai dataset prepare-aeb-v1 \
  --archive data/source/dvs-pedx/downloads/DVS_PedX_CARLA_SAMPLE.tar.xz \
  --extraction-root data/source/dvs-pedx/extracted \
  --output data/aeb-v1
```

```bash
deadlineai dataset validate --manifest data/aeb-v1/manifest.json
deadlineai dataset audit --manifest data/aeb-v1/manifest.json --json
deadlineai dataset fingerprint --manifest data/aeb-v1/manifest.json --json
```

The frozen fingerprint is
`fce0c8e1875655cc824017c06b5b60cdf4b5e65d8e364ab252a418d911478344`.
Fingerprinting covers the manifest, annotations, and every referenced source-frame byte.
Sparse frame labels are permitted: performance is measured on every decoded frame, while quality
denominators include only frames or events with the required ground truth. Missing denominators are
serialized as `null`, never invented.

## Run the Stage-0 baseline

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

Raw evidence retains informational JPEG decode time plus canonical preprocessing, inference,
deterministic decision, and decoded-RGB-to-decision nanosecond timings. Decode is outside canonical
pipeline latency. Because DVS-PedX provides neither bounding boxes nor authoritative source time,
pedestrian precision/recall and event delay in source milliseconds are `null`; frame-based event
delay remains valid.

## Measured M1 Max result

The frozen five-run Stage-0 result measured 52.682 ms p50, 59.027 ms p95, 68.669 ms p99, and
18.686 canonical FPS. The strongest valid local candidate uses TorchScript with the same CPU,
FP32 model, weights, inputs, thresholds, and actions: 50.069 ms p50, 53.610 ms p95, 59.150 ms p99,
and 19.827 FPS. This is a 9.177% p95 reduction and 6.105% throughput increase, accompanied by a
12.952% increase in sampled peak RSS. These are measurements on this Apple M1 Max, not universal
performance claims.

All candidates retained 100% action and detection-count agreement with Stage 0. That is behavioral
consistency, not ground-truth detection accuracy. The fixed baseline detected zero of three distinct
BRAKE events and missed every expected-BRAKE frame, so its absolute AEB behavior is not adequate;
runtime optimization does not repair that limitation.

Regenerate the lightweight reports from ignored local evidence:

```bash
deadlineai report-m1
```

Thread tuning was measured on the M1 Max and is Arm-relevant evidence, but two and four threads
regressed. Direct-tensor preprocessing and TorchScript are generic software optimizations measured
on arm64; neither is claimed as Arm-specific kernel work. ONNX Runtime arm64 CPU worked faithfully
but its one-run screen regressed. Quantization and ExecuTorch were not presented as results because
a faithful full-detector path was not established. AWS and Graviton validation have not started.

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
- Canonical throughput is derived from decoded-RGB-to-decision timings. Observed wall throughput and
  JPEG decode latency are separately labeled informational measurements.
- RSS is labeled as sampled process RSS rather than a precise allocator measurement.

## Licensing

DeadlineAI source is MIT licensed. This does not relicense PyTorch, torchvision, OpenCV, NumPy,
psutil, their dependencies, COCO, model weights, or any future external dataset. Review each
component's terms, dataset provenance, labeling method, and redistribution rights separately.

## Optimization milestone boundaries

- reproduce the strongest portable candidate on Linux arm64 / AWS Graviton;
- revisit quantization and alternate Arm-friendly runtimes only when technically valid;
- asynchronous/pipelined execution or adaptive scheduling;
- Arm performance profiling;
- future radar or sensor-fusion research;
- validation on a second Arm64 platform.

MPS, the Apple Neural Engine, CUDA, remote inference, and AWS remain outside the local CPU milestone.
