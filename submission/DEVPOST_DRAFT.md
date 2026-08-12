# Guardian Angel — Devpost submission draft

## Submission metadata

- **Project:** Guardian Angel
- **Track:** Physical AI
- **Tagline:** Millisecond pedestrian awareness for EVs
- **Repository:** `<PUBLIC_REPOSITORY_URL>`
- **Demo video:** `<PUBLIC_YOUTUBE_OR_VIMEO_URL>`
- **Thumbnail:** `<UPLOAD_GUARDIAN_ANGEL_PROJECT_ARTWORK>` (no licensed local artwork is committed)
- **License:** MIT for original Guardian Angel code; third-party data, models, and runtimes retain their
  own terms.
- **Challenge deadline:** August 14, 2026 at 4:00 PM PDT / 7:00 PM EDT.

## Project overview

Guardian Angel watches forward-facing road scenes and produces a low-latency alert when a pedestrian
is actively crossing the vehicle path. It asks a simple Physical AI question: **what good is a
correct perception result if it arrives too late?**

We built a reproducible pedestrian-crossing perception workload from the full synthetic CARLA RGB
component of DVS-PedX. A compact MobileNetV3 Small classifier observes one forward-camera frame and
emits `CLEAR` or `CROSSING_ALERT`. We then froze the dataset, sequence-level split, checkpoint,
preprocessing, threshold, quality calculations, and held-out behavior before optimizing the Arm CPU
inference path.

The baseline is PyTorch eager FP32 on CPU. The portable optimized path is ExecuTorch/XNNPACK FP32
with verified XNNPACK delegation and explicit runtime thread control. We validated it independently
on Apple M1 Max and AWS Graviton4/Linux arm64.

## The result

| Arm platform | PyTorch eager p95 | ExecuTorch/XNNPACK p95 | p95 speedup | Within-platform decisions |
|---|---:|---:|---:|---:|
| Apple M1 Max | 11.650 ms, 1 thread | 2.240 ms, 2 threads | **5.201×** | **24,759/24,759 match** |
| AWS Graviton4 `c8g.xlarge` | 8.134 ms, 1 thread | 2.150 ms, 4 threads | **3.784×** | **24,759/24,759 match** |

On Graviton, decoded-RGB pipeline throughput increased from 127.104 to 479.012 FPS; observed wall
throughput increased from 117.994 to 372.423 FPS. The optimized runtime recorded zero violations
at the experimental 5, 10, and 20 ms budgets across 74,277 timing observations. The eager baseline
recorded 74,277 violations at 5 ms, two at 10 ms, and zero at 20 ms.

These are within-platform stack comparisons, not an M1-versus-Graviton hardware race. Timing starts
with an already decoded RGB frame and includes shared preprocessing, synchronous raw-logit
inference, and the deterministic sigmoid/threshold decision. JPEG I/O/decode, startup, conversion,
and warmup are excluded. Observed wall throughput is reported separately.

## Verifiable evidence

The repository includes a cryptographically hashed, public-safe evidence package with M1
Max/arm64 and Graviton4/aarch64 platform proof, all four complete held-out raw timing/prediction
streams, Linux `perf` counters, sanitized AWS lifecycle provenance, and the frozen
dataset/split/checkpoint/runtime identities. `guardian-angel evidence verify --quick` independently
recomputes the headline percentiles, throughput, deadline counts, frame/event quality, exact
within-platform decision agreement, the disclosed 87 cross-hardware eager differences, and the
rejection of faster INT8 candidates. It works offline after EC2 teardown. Start at
[`guardian-angel-evidence/README.md`](../guardian-angel-evidence/README.md) or the branded
[offline evidence page](../guardian-angel-evidence/site/index.html). The wrapper references the
unchanged benchmark evidence produced under the historical DeadlineAI name.

## Quality was a hard constraint

The optimized runtime did not buy speed by changing decisions. On each Arm platform, every
optimized held-out decision matched that platform's eager reference. Graviton held-out quality was:

- crossing recall: **0.717035**;
- F1: **0.795644**;
- event recall: **19/20 = 0.95**;
- confusion counts: TP 3,763, FP 448, TN 19,063, FN 1,485.

We also rejected two INT8 candidates during validation because they failed all four frozen quality
guardrails. They were not revived on AWS just because quantization would make the speed chart look
better.

The quality limitations are equally visible: standard-scenario recall was 0.920244, but
adverse-weather recall was only 0.327778. Guardian Angel is a simulated present-frame crossing-alert
benchmark—not a complete AEB controller, trajectory predictor, physical-vehicle test, or safety
certification.

## What it does

Guardian Angel provides a complete evidence pipeline rather than a one-off timing script:

1. verifies the official DVS-PedX archive before selective RGB extraction;
2. validates a sequence-level train/validation/test split with no adjacent-frame leakage;
3. fingerprints every frame plus the manifest and split with SHA-256;
4. trains a compact one-logit classifier while reserving TEST from model/threshold selection;
5. freezes the checkpoint and validation-selected threshold before TEST;
6. evaluates TEST once through a receipt-protected quality path;
7. benchmarks eager, TorchScript, ONNX Runtime, and delegated ExecuTorch/XNNPACK adapters with raw
   per-frame timings and explicit synchronization;
8. applies quality guardrails before latency ranking;
9. generates machine-readable reports and SVG figures only from bound evidence; and
10. replays aligned held-out evidence locally for an immediate baseline/optimized demo.

## Why Arm

Physical AI workloads often execute near sensors, where latency, power, deployment portability,
and predictable CPU execution matter. XNNPACK is portable, but it is highly optimized for mobile
and Arm CPU deployment. Guardian Angel verifies that the `.pte` graph contains an XNNPACK delegate call,
checks that the backend is registered, binds the artifact SHA-256 to the exact frozen checkpoint,
and fails closed instead of falling back to eager execution.

The second-platform validation matters as much as the local speedup. The same frozen artifact and
dataset identities reproduced a substantial relative gain on a different Arm microarchitecture,
OS, dependency environment, and thread topology. Within-platform predictions remained exact; M1
and Graviton eager scores were not falsely described as numerically identical (87 of 24,759 states
differed across hardware).

## How we built it

- Python 3.13, PyTorch, torchvision MobileNetV3 Small
- ExecuTorch 1.3.1 with XNNPACK delegation
- NumPy and OpenCV for canonical preprocessing
- DVS-PedX CARLA RGB camera sequences
- pytest and Ruff
- AWS Graviton4 / Amazon Linux 2023 for independent Linux arm64 validation
- `perf stat` for available Linux CPU counters

The M1 eager environment used PyTorch 2.13/torchvision 0.28. The ExecuTorch environment was isolated
at PyTorch 2.12/torchvision 0.27/ExecuTorch 1.3.1 because mixing ExecuTorch 1.3.1 with the PyTorch
2.13 environment produced a real `libc10` ABI error. That incompatibility is documented rather than
hidden behind a fallback.

## Technical implementation — 40 points

- Immutable evidence binds dataset, split, checkpoint, model state, preprocessing, threshold,
  runtime artifact, environment, and raw outputs by SHA-256.
- Model initialization and warmup are outside timing; measurements use `perf_counter_ns()` and
  preserve three complete runs (74,277 observations).
- The decision threshold is selected on validation only; TEST is receipt-gated and cannot select a
  replacement model/runtime.
- XNNPACK delegation and getter-verified thread counts are recorded. Backend failure never silently
  changes the runtime.
- The independent Graviton run reconstructed the exact dataset and verified every frozen identity
  before benchmarking.
- AWS safety used one capped xlarge instance, SSM with zero ingress, an exact-instance 12-hour
  termination schedule, an automatic exact-instance budget action, normal termination, and a final
  zero-resource verification.

## Developer experience — 15 points

- Professional typed Python package, focused CLI, unit/integration tests, and explicit optional
  dependencies.
- Documented Apple Silicon and Linux Arm64 flows.
- Reproducible AWS scripts for preflight, provision, schedule verification, setup, benchmark,
  collection, teardown, and post-teardown validation.
- Create-once evidence/report destinations prevent accidental rewriting.
- A judge quick-start, under-three-minute storyboard, frozen protocol, third-party notices, and
  evidence-only local replay are included.

## Potential impact — 20 points

Guardian Angel is reusable beyond this classifier. Its core contribution is a template for optimizing
latency-sensitive Physical AI without allowing benchmark leakage or quality erosion: freeze
semantics first, benchmark raw system stages, reject quality failures, verify runtime delegation,
and reproduce the relative gain on a second Arm platform.

The same method applies to robot perception, industrial inspection, smart cameras, drones, and
other sensor-to-decision workloads where a late correct answer can be operationally useless.

## “WOW” factor — 25 points

The demo makes the result visible in seconds: the same held-out camera frame, ground truth,
probability, and `CLEAR`/`CROSSING_ALERT` decision are shown under `PYTORCH EAGER` and
`EXECUTORCH / XNNPACK`. The behavior is unchanged while the Arm CPU latency collapses. The result is
not a single-device trick: the relative optimization strongly reproduced on both M1 Max and
Graviton4.

## Challenges we ran into

- The published DVS-PedX descriptor count differs from the acquired archive by 14,586 frames. We
  recorded the discrepancy and used the verified archive without fabrication or repair.
- Temporally adjacent frames make random frame splitting misleading, so we froze a deterministic
  sequence-level split.
- ExecuTorch dependency/ABI compatibility required a separate environment and a runtime-only loader
  for an already exported artifact.
- ExecuTorch's default thread metadata was initially unreliable. We invalidated that evidence,
  added pre-load reset/get verification, and reran validation before opening TEST.
- INT8 was faster but degraded quality. We rejected it.
- Cross-hardware FP32 drift changed 87 discrete decisions, so we report within-platform agreement
  separately and never claim universal bit identity.

## What we learned

Optimization evidence is only persuasive when it survives adversarial bookkeeping. A speedup is
not enough; the dataset, behavior, timing boundary, backend, thread controls, and evidence files all
need identities. We also learned that the most interesting limitation is semantic, not systems:
adverse-weather perception still needs real model improvement in a future, separately frozen
study.

## What's next

- A new training/quality phase focused on adverse-weather generalization, without reusing the
  current TEST holdout for tuning.
- Validation on additional real edge hardware and camera pipelines.
- Incorporating decode/capture and bounded asynchronous scheduling into a separately scoped
  end-to-end controller benchmark.
- Hardware energy measurement and physical-vehicle research before any safety-oriented claim.

## Evidence links

- [`guardian-angel-evidence/README.md`](../guardian-angel-evidence/README.md)
- [`guardian-angel-evidence/site/index.html`](../guardian-angel-evidence/site/index.html)
- [`evidence/TECHNICAL_ATTESTATION.md`](../evidence/TECHNICAL_ATTESTATION.md)
- [`evidence/manifest.json`](../evidence/manifest.json)
- [`README.md`](../README.md)
- [`reports/ARM_CROSS_PLATFORM_VALIDATION.md`](../reports/ARM_CROSS_PLATFORM_VALIDATION.md)
- [`reports/arm_cross_platform_validation.json`](../reports/arm_cross_platform_validation.json)
- [`reports/AWS_GRAVITON_RUN.md`](../reports/AWS_GRAVITON_RUN.md)
- [`reports/CROSSING_MODEL_ARM_OPTIMIZATION.md`](../reports/CROSSING_MODEL_ARM_OPTIMIZATION.md)
- [`reports/crossing_error_analysis/report.md`](../reports/crossing_error_analysis/report.md)
- [`docs/CROSSING_PROTOCOL.md`](../docs/CROSSING_PROTOCOL.md)
- [`docs/THIRD_PARTY_NOTICES.md`](../docs/THIRD_PARTY_NOTICES.md)
