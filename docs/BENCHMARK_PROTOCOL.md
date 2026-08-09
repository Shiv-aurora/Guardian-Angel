# DeadlineAI AEB frozen benchmark protocol

Status: **Phase 1.5 — Stage 0 baseline protocol**

This protocol freezes the measurement methodology before an externally supplied benchmark dataset
exists. No value in this document is a benchmark result, and no optimization has started.

## Workload, input, and output

**Workload:** one simulated Automatic Emergency Braking pedestrian perception-and-decision path.

**Input:** prerecorded or simulated forward-facing camera video plus optional simulated vehicle
telemetry.

**Output:** `CLEAR`, `WARN`, or `BRAKE` from a deterministic normalized risk-region policy.

This is a reproducible Physical AI benchmark for one latency-critical ADAS/AEB subsystem. It is:

- not a full autonomous-vehicle stack;
- not connected to production vehicle control;
- not a production or certified automotive safety system;
- not evidence that camera-only perception is a complete modern automotive sensor stack; and
- not a collision-physics, trajectory-prediction, radar, or sensor-fusion implementation.

Camera video is used to make the pedestrian perception workload reproducible. Future sensor-fusion
work is explicitly outside the Stage 0 baseline.

## Research boundary

DeadlineAI asks whether the end-to-end AEB perception-and-decision path can be accelerated on Arm
hardware without materially reducing pedestrian detection or braking-decision quality. Every
future optimization comparison must preserve quality metrics alongside latency and deadline
compliance.

AWS, second-platform validation, cloud infrastructure, cross-platform comparisons, data acquisition,
and optimization stages are outside Phase 1.5.

## Frozen Stage 0 hardware

The primary baseline machine is:

- Apple M1 Max;
- 32 GB unified memory;
- native `arm64`;
- macOS.

Every run must retain its machine-readable environment report. Operators must verify reported
architecture rather than infer Arm execution from the machine name.

## Frozen Stage 0 model and runtime

- Model: `torchvision.models.detection.ssdlite320_mobilenet_v3_large`
- Weights: official `SSDLite320_MobileNet_V3_Large_Weights.COCO_V1`
- Perception class: COCO `person` (class ID 1)
- Runtime/backend: PyTorch `torch-cpu`
- Device: CPU only
- Precision: FP32
- Model initialization: outside measured inference

Stage 0 has no MPS, quantization, ONNX Runtime, ExecuTorch, Core ML, custom native/NEON kernels,
image-resolution changes, concurrency, or pipelining. The fixed thread count in
`configs/baseline.toml` is a reference control, not a tuned result.

## Deterministic AEB decision policy

Qualifying pedestrian detections must meet the configured confidence threshold. The policy maps a
person bounding-box centroid to configurable normalized image regions:

```text
outside warning region  -> CLEAR
inside warning region   -> WARN
inside critical region  -> BRAKE
```

The critical region must be contained by the warning region and takes precedence. When multiple
people qualify, the most conservative action wins. Optional vehicle speed is accepted by the policy
interface for future controlled studies but intentionally does not change Stage 0 behavior.

## Dataset contract and target coverage

The working dataset identifier is `aeb-v1`. It will be supplied externally; this repository must not
create, download, scrape, infer, or repair its source videos, labels, telemetry, or manifest.

The documentation target is approximately 5,000–10,000 evaluated frames, 30–50 hazard events, and
multiple positive and negative clips. These are future coverage goals, not claims about existing
data.

Expected scenario coverage includes:

- no pedestrian present;
- a single pedestrian;
- multiple pedestrians;
- partial occlusion;
- slow and fast pedestrian crossings;
- a pedestrian near a risk-region boundary;
- entry into the critical BRAKE region;
- entry into the WARN region without entering BRAKE; and
- backgrounds that challenge false-positive behavior.

Dataset provenance, labeling, licensing, and redistribution rights require separate review. The
machine-readable contracts are in `data/README.md` and `data/aeb-v1/README.md`.

## Frozen metrics

### Performance

- preprocessing latency;
- inference latency;
- deterministic decision latency;
- end-to-end frame latency;
- p50, p95, and p99 latency;
- FPS/throughput; and
- peak sampled process RSS where available.

Raw nanosecond measurements are retained and aggregates are computed afterward. Model loading and
warmup are excluded from timed inference. Stage boundaries use `time.perf_counter_ns()`.

### Deadlines

The canonical primary latency budget defaults to **100 ms**. It is the primary experimental latency
budget for this benchmark—not a universal automotive safety standard.

Every run reports primary-budget frame count, violation count and percentage, hazard-frame
violations, and expected-BRAKE-frame violations. The frozen baseline additionally reports the same
compliance evidence at configurable 50, 100, 150, and 200 ms thresholds. `--deadline-ms` remains the
canonical primary-budget override; `--report-deadlines-ms` changes the additional report thresholds.

### Quality

- pedestrian precision and recall;
- action/decision accuracy over `CLEAR / WARN / BRAKE`;
- false BRAKE count and rate;
- missed BRAKE count and rate;
- hazard-event recall;
- event detection delay in frames; and
- event detection delay in milliseconds.

Pedestrian metrics use frame-level presence. When a ground-truth pedestrian box exists, a detection
must meet the IoU threshold in `configs/baseline.toml`. Missing annotations produce `null` metrics,
not fabricated values. Quality degradation may never be hidden by a latency improvement.

## Experimental controls

All like-for-like comparisons must use the same:

- dataset bytes and canonical SHA-256 fingerprint;
- manifest, videos, annotations, and telemetry;
- warning and critical regions;
- confidence threshold unless threshold is the declared independent variable;
- IoU threshold;
- run and warmup counts;
- primary and reported deadlines; and
- quality calculations.

Only the declared independent variable may change. Run order, background workload, thermal/power
conditions, connected power state, and relevant OS state should be recorded when measurements begin.
Raw evidence must be retained; failed or anomalous runs cannot be silently discarded.

## Dataset gate before benchmarking

```bash
deadlineai dataset validate --manifest data/aeb-v1/manifest.json
deadlineai dataset audit --manifest data/aeb-v1/manifest.json --json
deadlineai dataset fingerprint --manifest data/aeb-v1/manifest.json --json
```

Validation is read-only, does not construct the detector, and must return `VALID`. Audit summarizes
label coverage without inference. Fingerprinting hashes the manifest and every referenced video,
annotation, and telemetry file using SHA-256. Malformed data is rejected rather than repaired.

## Canonical Stage 0 command

After real data independently passes the gate:

```bash
deadlineai benchmark \
  --manifest data/aeb-v1/manifest.json \
  --config configs/baseline.toml \
  --output results/baseline
```

The output directory must be new or empty. Evidence must preserve configuration, environment and Git
identity, canonical dataset fingerprint, per-frame measurements, per-event records, and aggregate
JSON/CSV summaries.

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

Stage 1 quantization, Stage 2 runtime changes, Stage 3 preprocessing/threading, and Stage 4
scheduling/pipelining are roadmap labels only. They must not begin until trustworthy real Stage 0
measurements exist.
