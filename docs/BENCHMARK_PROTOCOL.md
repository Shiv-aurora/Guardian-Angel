# Guardian Angel AEB frozen benchmark protocol

Status: **`aeb-v1@1.0.0` FROZEN — Stage 0 frozen and M1 Max ablations measured**

This protocol freezes the dataset and measurement methodology before the first real Stage-0 run.
Dataset counts below are structural facts, not model-performance results.

## Workload, input, and output

**Workload:** one simulated Automatic Emergency Braking pedestrian perception-and-decision path.

**Input:** decoded RGB frames from ordered simulated forward-camera JPEG sequences. Vehicle
telemetry is absent because DVS-PedX does not supply it.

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

Guardian Angel asks whether the end-to-end AEB perception-and-decision path can be accelerated on Arm
hardware without materially reducing pedestrian detection or braking-decision quality. Every
future optimization comparison must preserve quality metrics alongside latency and deadline
compliance.

AWS, second-platform validation, cloud infrastructure, and cross-platform comparisons remain out of
scope for the M1 Max milestone.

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

## Frozen dataset

The benchmark identifier is `aeb-v1@1.0.0`. It uses all six synthetic RGB sequences in the official
DVS-PedX CARLA sample: 4,083 400×150 JPEGs, 617 upstream crossing frames, 3,466 non-crossing frames,
and three contiguous crossing events. Source JPEGs remain unmodified and outside Git under CC BY
4.0. No JAAD or DVS/event-camera data is used.

The fixed expected-action derivation is independent of model predictions:

- `BRAKE`: every frame with upstream filename label `1`;
- `WARN`: up to 30 immediately preceding label-`0` frames for each contiguous label-`1` segment;
- `CLEAR`: every remaining frame; and
- `BRAKE` wins any overlap.

The result is 3,386 `CLEAR`, 80 `WARN`, and 617 `BRAKE` frames. Thirty frames is a benchmark-defined
pre-hazard window, not a real automotive safety standard. Original crossing labels and source
filenames remain in every frame annotation. The three all-negative sequences remain entirely
`CLEAR`.

The canonical dataset SHA-256 is:

```text
fce0c8e1875655cc824017c06b5b60cdf4b5e65d8e364ab252a418d911478344
```

The generator verifies the official archive digest, extracts only CARLA RGB paths when needed,
parses source filenames, and emits deterministic annotations and a manifest. It never runs the
detector, creates bounding boxes or telemetry, or modifies source frames.

### Source-time rule

DVS-PedX does not provide authoritative FPS, timestamps, or temporal spacing for these sequences.
No source timestamps are synthesized. Event detection delay in frames is valid; event delay in
source milliseconds is `null`. Real compute latency remains measured in milliseconds using
`time.perf_counter_ns()`.

### Image decode boundary

JPEG disk I/O, decode, and conversion into a decoded RGB array occur before canonical pipeline
timing. Canonical end-to-end latency begins with the decoded RGB array, includes model preprocessing,
inference/backend postprocessing, and deterministic AEB decision, and ends after the action is
selected. JPEG decode latency and observed wall throughput are retained as separately labeled
informational values. Canonical throughput is derived from canonical pipeline timings.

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

- pedestrian precision and recall when bounding-box/presence ground truth exists;
- action/decision accuracy over `CLEAR / WARN / BRAKE`;
- false BRAKE count and rate;
- missed BRAKE count and rate;
- hazard-event recall;
- event detection delay in frames; and
- event detection delay in source milliseconds when authoritative timing exists.

`aeb-v1` has no ground-truth boxes or authoritative person-presence labels, so pedestrian
precision/recall are `null`, not inferred from crossing intent. When a future ground-truth box exists, a detection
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
guardian-angel dataset validate --manifest data/aeb-v1/manifest.json
guardian-angel dataset audit --manifest data/aeb-v1/manifest.json --json
guardian-angel dataset fingerprint --manifest data/aeb-v1/manifest.json --json
```

Validation is read-only, does not construct the detector, and must return `VALID`. Audit summarizes
label coverage without inference. Fingerprinting hashes the manifest and every referenced video,
annotation, and telemetry file using SHA-256. Malformed data is rejected rather than repaired.

## Canonical Stage 0 command

```bash
guardian-angel benchmark \
  --manifest data/aeb-v1/manifest.json \
  --config configs/baseline.toml \
  --output results/baseline
```

The output directory must be new or empty. Evidence must preserve configuration, environment and Git
identity, canonical dataset fingerprint, per-frame measurements, per-event records, and aggregate
JSON/CSV summaries.

## Controlled optimization stages

Stage 0 evidence identifies itself as:

```json
{
  "experiment": "baseline",
  "backend": "torch-cpu",
  "precision": "fp32",
  "optimization_stage": 0
}
```

Stage 0 is the frozen PyTorch FP32 CPU reference with one intra-op and one inter-op thread and the
baseline preprocessing path. After Stage 0 evidence is preserved, each optimization is measured as
an ablation using identical dataset bytes, annotations, model weights, thresholds, regions, warmup,
runs, and deadlines. Failed experiments remain documented.

A candidate is ineligible for the recommended configuration if BRAKE-event recall drops by more
than one percentage point, missed-BRAKE rate rises by more than one point, false-BRAKE rate rises by
more than two points, or action agreement with Stage 0 falls below 98%. Because only three distinct
events exist, reports must show raw event counts alongside percentages and discuss this limitation.

The primary ranking objective is minimum p95 canonical end-to-end latency subject to those quality
guardrails. Secondary objectives are p99, deadline violations, throughput, sampled peak RSS,
artifact size, generic Linux arm64 portability, and implementation complexity.

## Recorded M1 Max milestone

The canonical Stage-0 evidence is preserved locally under
`results/m1_max/stage0_baseline_fp32` and identified by tag `m1-baseline-fp32`. The lightweight
frozen snapshot is `reports/m1_max_baseline.json`. Controlled five-run experiments changed one
declared variable at a time; one-run screening experiments are retained but excluded from ranking.

The generated comparison is `reports/M1_MAX_OPTIMIZATION.md`, with machine-readable companion
`reports/m1_max_optimization.json`. Run `guardian-angel report-m1` to recalculate it from preserved raw
frames and summaries. The generator verifies frame identities, control equivalence, action
agreement, detection counts, detection IoU, confidence differences, and quality guardrails before
ranking by p95.

The measured local winner is the FP32 CPU TorchScript execution mode. Its conversion occurs before
warmup and measurement and is disclosed separately. It does not change the model, weights,
resolution, confidence threshold, IoU threshold, risk regions, annotations, or decision policy.
The direct-tensor preprocessing ablation is the most portable valid change because it only removes
one redundant contiguous copy.

### Arm relevance

- The M1 Max thread sweep and macOS arm64 runtime measurements are Arm-relevant experimental
  evidence. More intra-op threads regressed for this workload and environment.
- ONNX Runtime's CPU provider executed the full exported model on macOS arm64, including NMS, but
  its bounded screen regressed and it was not promoted to a five-run candidate.
- TorchScript and direct-tensor preprocessing are generic software optimizations measured on Arm;
  they are not Arm-specific kernels.
- No winner uses NEON intrinsics, XNNPACK, QNNPACK, INT8, MPS, the Apple Neural Engine, a GPU, or a
  custom native kernel. No such capability is claimed.

### Honest quality boundary

Stage 0 produced zero BRAKE detections for the three distinct source events and missed every
expected-BRAKE frame. Every rankable optimization preserved that output exactly. The milestone is
therefore valid as a controlled fixed-workload runtime comparison, but not as evidence of adequate
AEB decision quality. Policy or threshold changes were prohibited after the baseline freeze.

AWS, Graviton, Linux arm64 reproduction, submission visualization, and any later quality-improvement
study remain future work and were not started in this milestone.
