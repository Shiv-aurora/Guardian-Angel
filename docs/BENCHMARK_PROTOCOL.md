# DeadlineAI frozen benchmark protocol

Status: **Phase 1.5 — Stage 0 baseline protocol**

This protocol governs every future DeadlineAI baseline and optimization experiment. It freezes the
measurement methodology before the externally supplied benchmark dataset exists. No values in this
document are benchmark results, and no optimization has started.

## Research boundary

DeadlineAI asks whether end-to-end reaction latency and deadline violations can be reduced on Arm
hardware without materially reducing person detection or deterministic decision quality. It is a
controlled Physical AI benchmark, not a production controller, safety system, or certification
claim.

AWS or other second-platform validation will happen later. Cloud infrastructure, cross-platform
comparisons, and all optimization stages are out of scope for Phase 1.5.

## Frozen Stage 0 hardware

The primary baseline machine is:

- Apple M1 Max
- 32 GB unified memory
- native `arm64`
- macOS

Every run must preserve the machine-readable environment report. The operator must verify the
reported architecture rather than infer Arm execution from the machine name.

## Frozen Stage 0 model and runtime

- Model: `torchvision.models.detection.ssdlite320_mobilenet_v3_large`
- Weights: official `SSDLite320_MobileNet_V3_Large_Weights.COCO_V1`
- Primary hazard class: COCO `person` (class ID 1)
- Runtime/backend: PyTorch `torch-cpu`
- Device: CPU only
- Precision: FP32
- Model initialization: outside measured inference

Stage 0 explicitly has no MPS, quantization, ONNX Runtime, ExecuTorch, Core ML, custom native
kernels, image-resolution changes, concurrency, or pipelining. The fixed thread count in
`configs/baseline.toml` is a reference control, not a performance-tuned result.

## Dataset contract and target coverage

The working dataset identifier is `warehouse-v1`. The dataset will be supplied externally; this
repository must not create, download, scrape, infer, or repair its source files or labels.

The documentation target is approximately 5,000–10,000 evaluated frames, 30–50 hazard events, and
multiple positive and negative clips. These are coverage goals only, not statements about an
existing dataset.

Expected scenario coverage includes:

- no person present;
- a single pedestrian;
- multiple pedestrians;
- partial occlusion;
- slow and fast crossings;
- a person near a hazard boundary;
- entry into the STOP zone;
- entry into the SLOW zone without entering STOP; and
- backgrounds that challenge false-positive behavior.

The final dataset, labeling procedure, provenance, and redistribution rights must be reviewed
separately. The manifest, annotation, telemetry, and directory contracts are documented in
`data/README.md` and `data/warehouse-v1/README.md`.

## Frozen metrics

### Performance

- preprocessing latency;
- inference latency;
- deterministic decision latency;
- end-to-end frame latency;
- p50, p95, and p99 latency;
- FPS/throughput; and
- peak sampled process RSS where available.

Raw nanosecond measurements must be preserved. Aggregates are calculated only after measurement.
Model loading and warmup are excluded from timed inference. Stage boundaries use
`time.perf_counter_ns()`, and any future asynchronous backend must synchronize before its timer ends.

### Deadlines

The primary deadline is **100 ms**. Every run reports:

- evaluated frame count;
- overall deadline violations and percentage;
- hazard-frame count; and
- hazard-frame deadline violations and rate.

### Quality

- person precision and recall;
- hazard-event recall;
- GO/SLOW/STOP decision accuracy;
- false STOP count and rate;
- missed STOP count and rate;
- event detection delay in frames; and
- event detection delay in milliseconds.

Person metrics use frame-level presence. Where a ground-truth box exists, a person detection must
meet the frozen IoU threshold in `configs/baseline.toml`. Missing labels produce `null` metrics, not
invented values. Accuracy degradation may never be hidden behind a performance metric.

## Experimental controls

All implementation comparisons **must** use the exact same:

- dataset bytes and dataset SHA-256 fingerprint;
- manifest, videos, annotations, and telemetry;
- hazard-zone configuration;
- confidence threshold, unless threshold is the sole declared variable under study;
- IoU threshold;
- run count;
- warmup count;
- deadline; and
- quality calculations.

Only the declared independent variable may change. If a threshold study changes confidence, that
change must be named in experiment metadata and must not be conflated with a runtime optimization.
Any run whose dataset fingerprint or controls differ is not a like-for-like comparison and must be
reported separately.

Run order, background workload, thermal/power conditions, connected power state, and relevant OS
state should be recorded by the operator when real measurements begin. Raw evidence must be retained;
failed or anomalous runs must not be silently discarded.

## Dataset gate before benchmarking

Before any baseline measurement:

```bash
deadlineai dataset validate --manifest data/warehouse-v1/manifest.json
deadlineai dataset audit --manifest data/warehouse-v1/manifest.json --json
deadlineai dataset fingerprint --manifest data/warehouse-v1/manifest.json --json
```

Validation is read-only, does not run the detector, and must return `VALID`. Audit describes label
coverage without inference. Fingerprinting hashes the manifest and every referenced annotation,
telemetry, and video file using SHA-256. Malformed data is rejected rather than repaired.

## Canonical Stage 0 command

After the real dataset passes the gate, the canonical baseline invocation is:

```bash
deadlineai benchmark \
  --manifest data/warehouse-v1/manifest.json \
  --config configs/baseline.toml \
  --output results/baseline
```

The output directory must be new or empty. Evidence must contain the exact configuration,
environment and Git identity, canonical dataset fingerprint, per-frame raw measurements, per-event
records, and aggregate JSON/CSV summaries.

## Experiment identity and future stages

Stage 0 evidence identifies itself as:

```json
{
  "experiment": "baseline",
  "backend": "torch-cpu",
  "precision": "fp32",
  "optimization_stage": 0
}
```

Reserved future labels are Stage 1 quantization, Stage 2 runtime change, Stage 3
preprocessing/threading, and Stage 4 scheduling/pipelining. These labels are a roadmap only. Stages
1–4 are not implemented and must not begin until a trustworthy real Stage 0 measurement exists.

