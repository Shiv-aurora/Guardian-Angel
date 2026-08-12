# Guardian Angel crossing-v1 frozen protocol

Status: **governing protocol for the completed local present-frame crossing milestone**

This document froze the task, dataset boundary, training/evaluation separation, quality gates,
benchmark timing scope, and candidate-selection policy before final competition measurements were
interpreted. The completed evidence-derived result is published in
[`CROSSING_MODEL_ARM_OPTIMIZATION.md`](../reports/CROSSING_MODEL_ARM_OPTIMIZATION.md); the selected
local candidate is `executorch_xnnpack_fp32_t2`. Structural dataset counts are provenance facts.
Performance and model-quality values come from generated evidence, not invented protocol values.

## 1. Scope and semantic contract

Guardian Angel consumes one decoded forward-camera RGB frame and returns one binary state:

```text
source filename label 0  →  CLEAR
source filename label 1  →  CROSSING_ALERT
```

The target asks whether at least one pedestrian is actively crossing **in the current frame**. A
sample contains no future frame, previous frame, optical-flow window, inferred intention, vehicle
speed, distance, time-to-collision, or model-generated pseudo-label.

The following are prohibited in `crossing-v1`:

- shifting labels earlier or later;
- constructing a pre-crossing `WARN` window;
- interpreting `CROSSING_ALERT` as a brake command;
- deriving labels from future frames;
- splitting adjacent frames from one source sequence across dataset partitions;
- selecting a threshold, checkpoint, architecture, or preprocessing from TEST; and
- presenting test fixtures, mocks, pilot runs, or historical AEB outputs as final evidence.

`CROSSING_ALERT` is a benchmark perception state. Guardian Angel is not a controller, collision-risk
model, autonomous-driving stack, or production/certified safety system.

## 2. Source dataset and immutable identity

The working dataset is `crossing-v1@1.0.0`, derived without label modification from the full CARLA
RGB component of DVS-PedX:

- version-specific DOI: [10.5281/zenodo.18226882](https://doi.org/10.5281/zenodo.18226882);
- archive: `DVS_PedX_CARLA_FULL.tar.xz`;
- source license reported by Zenodo: CC BY 4.0;
- official archive size: 9,024,759,492 bytes;
- official SHA-256:
  `c94f291d88a4dce058e0319ac2cdb497aec2f5d7042b04217072be3ad89df805`; and
- official MD5: `a97a58fb1d87aa82cb81c69da6c5e777`.

Preparation consumes a locally supplied archive. It does not download or generate data. It must
verify the frozen size and both digests, reject path traversal and non-regular RGB members, extract
only the `dataset_rgb` and `dataset_weather_rgb` trees, and refuse differing existing files unless
replacement is explicit.

The verified local source contains 198 sequences and 163,614 contiguous RGB frames:

| Acquired root | Source category | Sequences |
|---|---|---:|
| `dataset_rgb` | `standard` | 117 |
| `dataset_weather_rgb` | `adverse_weather` | 81 |

The descriptor summarizes 178,200 frames. The acquired archive therefore contains 14,586 fewer
frames than that summary. Guardian Angel retains this discrepancy in source and audit documentation.
It must never create or duplicate frames to match a published total.

Every file must satisfy `<index>-<0|1>.jpg`, and every sequence must contain exactly one frame for
each contiguous index `0..N-1`. Label semantics are read from that current filename only. Exact
rain, fog, lighting, or paired-scenario identities are not inferred from opaque sequence IDs.

The manifest, split, and all frame bytes are covered by a canonical combined SHA-256. Every
training, evaluation, benchmark, report, and replay artifact must retain that dataset fingerprint
and the component manifest, split, and frame hashes.

## 3. Published nominal timebase

The DVS-PedX descriptor states that CARLA RGB was recorded at a nominal 30 Hz. Guardian Angel records:

```text
nominal_fps = 30.0
nominal frame period = 1000 / 30 ≈ 33.333 ms
```

This provides an explicitly provenance-labeled nominal conversion for event-delay frames. It does
not create source JPEG timestamps or prove actual inter-frame sensor timing. The descriptor's
rounded 33 ms event-camera accumulation interval must not replace the RGB frame period.

## 4. Frozen sequence-level split

The canonical split is `splits/crossing-v1.json`, generated with seed `20260810` and ratios:

```text
TRAIN       0.70
validation  0.15
TEST        0.15
```

The unit of assignment is a complete source sequence. Every frame from a sequence remains in one
partition, and split integrity validation rejects duplicate or missing sequence IDs. Assignment is
deterministically stratified by only:

- `standard` versus `adverse_weather`; and
- whether a sequence has at least one positive current-frame label.

TRAIN updates model parameters. Validation may select a checkpoint and threshold. TEST is sealed
from all model, preprocessing, augmentation, epoch, threshold, and runtime-selection feedback.

Before model freeze, a model-free integrity pass decoded every JPEG across all three partitions,
including TEST, solely to verify image decodability, the observed 400×150 dimensions, and source
counts. It produced no predictions or quality feedback. Thus the holdout policy does not pretend
TEST bytes were physically unread; it forbids using TEST images or labels for model, threshold, or
runtime selection.

## 5. Frozen input representation

The acquired JPEGs were decoded and verified at 400×150, an 8:3 aspect ratio. Guardian Angel records
the observed stored resolution rather than substituting an upstream simulator-camera setting.

The model input is frozen at 320×128 because it preserves the wide field of view and remains
stride-32 friendly:

1. decode JPEG to RGB `uint8` outside canonical benchmark timing;
2. resize 400×150 to 320×120 with aspect ratio preserved and bilinear interpolation;
3. add four RGB padding pixels above and below to reach 320×128;
4. use padding `(124, 116, 104)`, near the ImageNet mean in 8-bit RGB;
5. scale samples to `[0, 1]`;
6. normalize with ImageNet mean `(0.485, 0.456, 0.406)` and standard deviation
   `(0.229, 0.224, 0.225)`; and
7. return contiguous FP32 CHW input.

No candidate may change image dimensions, letterboxing, interpolation, RGB channel order,
normalization, or padding while claiming a runtime-only comparison. A declared preprocessing study
must use a distinct stage and demonstrate mathematically and numerically equivalent model input or
be evaluated as a model-quality change.

## 6. Model and pretrained-weight identity

The frozen classifier is:

- implementation: `torchvision.models.mobilenet_v3_small`;
- initialization: `MobileNet_V3_Small_Weights.IMAGENET1K_V1`;
- input: 320×128 RGB-derived FP32 tensor;
- output: one raw crossing logit; and
- decision: deterministic sigmoid followed by the frozen alert threshold.

The final torchvision classifier layer is replaced with a one-output linear layer using the frozen
initialization seed. Checkpoints store CPU tensors plus canonical model, preprocessing, threshold,
training seed, selected epoch, dataset fingerprint, and split fingerprint metadata. Evidence must
record checkpoint bytes, checkpoint-metadata, model-configuration, model-state, and preprocessing
SHA-256 identities separately.

Torchvision code is BSD-3-Clause licensed, but torchvision explicitly warns that pretrained models
may inherit separate terms from their training data. The official weight documentation identifies
this enum as ImageNet-1K V1. Guardian Angel's MIT license does not relicense the pretrained parameters
or ImageNet-derived rights. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## 7. Frozen training controls

The tracked recipe is `configs/crossing_training.toml`:

| Control | Frozen value |
|---|---:|
| device | `mps` |
| epochs | 8 |
| batch size | 128 |
| learning rate | 0.0003 |
| AdamW weight decay | 0.0001 |
| early-stopping patience | 3 epochs |
| minimum validation specificity | 0.95 |
| deterministic horizontal-flip probability | 0.5 |
| seed | 20260810 |
| data-loader workers | 4 |
| TRAIN frame stride | 6 |
| input | 320×128 |

MPS is an explicit Apple GPU training device. It reduces offline training cost; it is not a
competition inference backend and must not be described as Arm CPU acceleration. There is no
silent MPS/CPU fallback.

The TRAIN stride retains frames whose within-sequence `frame_index % 6 == 0`. It applies only to
TRAIN, is recorded in emitted configuration, and does not change validation or TEST. Horizontal
flip is deterministic from seed, epoch, and sample index and applies only to TRAIN. The loss is
binary cross entropy with logits and a positive-class weight calculated from sampled TRAIN labels
only. Optimization uses AdamW.

At every epoch:

1. validation scores every validation frame in stable sequence/frame order;
2. threshold selection maximizes validation crossing recall subject to specificity ≥0.95;
3. ties are broken by validation F1, balanced accuracy, then the higher threshold;
4. if no threshold meets the specificity floor, the fallback is explicit and
   `constraint_satisfied=false` in evidence; and
5. checkpoint rank is validation AUPRC, then validation crossing recall.

Early stopping uses only that validation ranking. The selected threshold is written into immutable
checkpoint metadata. Test quality must use that threshold without accepting a caller override.

Seeds and deterministic-algorithm requests improve reproducibility but do not justify a claim of
bit-for-bit equality across dependency versions or hardware. The environment record remains part
of the evidence.

## 8. One-time held-out TEST policy

The final model architecture, input representation, checkpoint, validation-selected threshold,
and runtime candidate freeze must be complete before any TEST model inference or quality scoring.
The held-out evaluator:

- accepts the canonical dataset fingerprint as supplied evidence and recomputes it;
- verifies checkpoint dataset and split identities;
- accepts only the `test` split;
- reserves a receipt keyed by checkpoint, dataset fingerprint, and split fingerprint before its
  TEST decode/inference loop;
- uses CPU FP32 and the checkpoint's frozen threshold;
- preserves raw per-frame predictions, event records, quality JSON/CSV, environment, identity, and
  artifact hashes; and
- refuses a second primary receipt for the same identity.

A repeated TEST evaluation is allowed only to verify a documented implementation bug. It requires
a nonempty reason, a new destination, and a separate recheck receipt. Rechecks must be disclosed
and may not create an iterative TEST-driven model-selection loop.

The prior full-JPEG decode was an integrity gate with no model execution or selection feedback;
it does not consume this one-time evaluation. The receipt protects the first TEST model inference
and quality scoring. Separately, final CPU runtime confirmation may benchmark only the eager
reference, the validation-frozen candidate, and any finalists explicitly predeclared before TEST
access. That confirmation repeats TEST frames for timing stability but cannot change the model,
threshold, candidate set, or selected winner.

The held-out quality gate requires all of:

- balanced accuracy strictly above the honest always-`CLEAR` baseline;
- predictions from both classes;
- crossing-frame recall above zero; and
- crossing-event recall above zero.

Passing this minimal gate is not a safety claim; it only prevents benchmarking a degenerate
classifier as the competition solution.

## 9. Frozen Stage-0 CPU benchmark

The reference recipe is `configs/crossing_baseline.toml`:

- experiment: `eager_fp32`, optimization stage 0;
- evaluation partition: TEST;
- backend: PyTorch CPU;
- execution: eager and synchronous;
- device: CPU;
- precision: FP32;
- intra-op threads: 1;
- inter-op threads: 1;
- warmup frames: 50;
- complete repeated runs: 3;
- seed: 0;
- primary experimental deadline: 20 ms; and
- reported deadlines: 5, 10, 20, 30, 50, and 100 ms.

These deadlines are experimental controls, not automotive reaction-time standards. Every runtime
or thread configuration must execute in a fresh process so process-global thread pools cannot leak
between candidates.

ExecuTorch/XNNPACK runs must pass an explicit CPU-thread count. In the isolated ExecuTorch 1.3.1
Python environment, Guardian Angel applies that value through the wheel's experimental process-global
`_unsafe_reset_threadpool` binding before loading the PTE, immediately verifies the effective
count through `_threadpool_get_thread_count`, and fails closed on any mismatch. This follows
ExecuTorch's [official performance-troubleshooting guidance](https://docs.pytorch.org/executorch/stable/using-executorch-faqs.html),
which requires the reset before model load or execution. The underlying API is private,
experimental, and deprecated in the bundled C++ header, so its exact name, lifecycle status, and
verified effective count remain evidence metadata; it is not presented as a stable application
API. `os.cpu_count()` is not an ExecuTorch thread-count measurement.

PyTorch intra-op and inter-op counts are explicit protocol controls. Guardian Angel calls the OpenCV
disable-threading convention `cv2.setNumThreads(0)`, then queries and records the effective getter
count. The canonical macOS evidence reports an effective count of one. Guardian Angel does not infer
the applied value from the request; like-for-like report validation requires the recorded effective
count and control string to match across candidates.

## 10. Measurement boundary

Model/checkpoint loading, graph conversion/export, runtime initialization, source-image decode, and
warmup are outside canonical per-frame latency. Conversion and startup duration remain separately
recorded metadata.

For each already-decoded RGB frame, canonical timing is:

```text
start time.perf_counter_ns()
    shared preprocessing
    explicit synchronization
    synchronous raw-logit inference
    explicit synchronization
    deterministic sigmoid + threshold decision
end time.perf_counter_ns()
```

The crossing evidence schema names this boundary `decoded_rgb_to_decision`, not the ambiguous
`end_to_end`. Configuration records
`jpeg_decode_in_decoded_rgb_to_decision_timing=false` and a nonempty
`decoded_rgb_to_decision_scope`; measurement notes use that same scope key. Raw frame records use
`decoded_rgb_to_decision_ns`, and aggregate performance uses
`decoded_rgb_to_decision_latency`. Crossing consumers must reject legacy keys rather than silently
aliasing incomparable evidence. The historical AEB schema remains unchanged.

The raw record preserves:

- JPEG decode duration, informational and excluded from canonical
  `decoded_rgb_to_decision` latency;
- preprocessing, inference, decision, and `decoded_rgb_to_decision_ns`;
- run, sequence, frame, category, split, current-frame label, logit, probability, and state;
- threshold and deadline status; and
- sampled process RSS and delta from post-warmup RSS.

Canonical throughput is derived from the sum of decoded-RGB-to-decision timings. Observed wall
throughput includes JPEG decode and loop orchestration and is labeled separately. Peak RSS is a
sampled process measurement, not an exact allocator high-water mark.

All aggregate p50, p95, and p99 values are calculated after raw measurements using the documented
linear interpolation method. Failed runs must not publish a partial evidence directory.

## 11. Deadline evidence

For the primary and every reported threshold, evidence contains:

- evaluated frame count;
- violation count, rate, and percentage;
- positive/crossing frame count; and
- crossing-frame violation count and rate.

The rule is exact: a violation occurs when `decoded_rgb_to_decision_ns` is greater than
`deadline_ms × 1,000,000`. Deadline summaries must declare
`timing_scope="decoded_rgb_to_decision"`. Repeated runs multiply performance denominators but do
not multiply the quality sample: quality is scored from run 0 only.

## 12. Frozen quality metrics

Frame quality on the current-frame binary target includes raw confusion counts and:

- accuracy and balanced accuracy;
- AUROC and AUPRC;
- precision;
- crossing recall;
- specificity; and
- F1.

Event quality treats every contiguous positive-label segment within one source sequence as one
crossing event. It includes:

- distinct and detected event counts;
- event recall;
- false alert segments; and
- first-detection delay in frames and nominal milliseconds.

The same frame and event metrics are reported separately for `standard` and `adverse_weather`.
Missing denominators serialize as `null`; they must not be replaced with zero or invented
precision. Percentages never replace raw frame, event, or confusion counts.

## 13. Runtime quality guardrails and ranking

Every optimization candidate is first compared with the eager FP32 Stage-0 reference on exactly
the same **validation** frames and frozen threshold. A candidate is invalid if any condition is
true:

- crossing recall drops by more than 0.01 absolute (one percentage point);
- crossing-event recall decreases at all;
- AUPRC drops by more than 0.01 relative (one percent relative); or
- F1 drops by more than 0.01 absolute (one percentage point).

Each guardrail must include the candidate and reference value plus supporting raw confusion/event
counts. Faster invalid candidates remain documented but cannot win.

Valid candidates are ranked by:

1. lowest canonical decoded-RGB-to-decision p95;
2. lowest canonical decoded-RGB-to-decision p99;
3. explicit portability (`portable` before `apple_specific`); and
4. a stable candidate key only to make an otherwise exact tie deterministic.

Deadline violations, throughput, artifact size, memory, implementation complexity, and weather
quality remain visible even when they are not earlier ranking keys. The report generator must
reject mixed dataset, split, checkpoint, model state, model configuration, preprocessing,
threshold, run count, warmup, deadline, or mislabeled split identities before ranking.

The evidence-derived validation winner must be written as an explicit `frozen_candidate_key` in
candidate metadata before TEST confirmation. TEST evidence is a separate, predeclared set
containing at least the eager reference and frozen candidate. Optional finalists must also be
named before TEST access and must already be validation-eligible.

The same guardrails are calculated on held-out TEST as confirmation. A failure invalidates the
frozen candidate's final quality claim, but TEST performance or quality must never rerank
candidates or promote a runner-up. The report records `reranking_performed=false` and preserves
the original validation ranking regardless of TEST latency order.

Candidate metadata uses an explicit freeze contract. The structure below is a format example, not
benchmark evidence:

```json
{
  "schema_version": 1,
  "reference_key": "<eager-fp32-key>",
  "frozen_candidate_key": "<validation-winner-key>",
  "test_candidate_keys": ["<eager-fp32-key>", "<validation-winner-key>"],
  "candidates": [
    {
      "key": "<candidate-key>",
      "label": "<display-label>",
      "optimization_class": "generic",
      "portability": "portable"
    }
  ]
}
```

Allowed optimization classes are `generic` and `arm_relevant`; portability is `portable` or
`apple_specific`. Additional TEST finalists are allowed only when listed in `test_candidate_keys`
before TEST evidence is collected.

## 14. Generic, Arm-relevant, and platform-specific claims

Candidate metadata must explicitly declare both optimization class and portability. The reporter
must never infer Arm relevance merely from an `arm64` environment string.

Examples of **generic** changes include removing redundant copies, graph/script execution,
runtime-neutral memory reuse, or ordinary quantization without an identified Arm mechanism.

Examples that may be **Arm-relevant when evidence verifies the mechanism** include an Arm CPU
thread/core study, successful ExecuTorch/XNNPACK delegation on Arm, KleidiAI/Arm Compute Library
paths, or an explicit compiler/kernel feature. Running generic code on an M1 does not by itself
make that code Arm-specific.

`apple_specific` and `portable` are separate from Arm relevance. MPS or Core ML is Apple-specific;
Linux-compatible XNNPACK may be portable. Backend initialization, export/delegation success,
artifact identity, and numerical/quality consistency must all be recorded before making a runtime
claim.

The current ExecuTorch compatibility record is deliberately narrow: an isolated PyTorch 2.12.0,
torchvision 0.27.0, ExecuTorch 1.3.1 environment with ExecuTorch's bundled `flatc` on `PATH` passed
real checkpoint FP32 and PT2E INT8 XNNPACK smoke tests. ExecuTorch 1.3.1 in the main PyTorch 2.13.0
environment failed to load because of a `libc10` ABI symbol mismatch. Isolation is therefore a
reproducibility requirement for that candidate. A smoke pass is not a latency measurement,
verified operator-delegation report, quality result, or winner claim.

## 15. Like-for-like experiment controls

Only the declared independent variable may change. Unless a study explicitly declares otherwise,
all candidates use the exact same:

- dataset, manifest, split, frame bytes, and fingerprints;
- selection split, validation frame order, and validation frame count;
- model architecture, trained checkpoint, and model state;
- 320×128 preprocessing;
- validation-selected decision threshold;
- warmup, complete-run count, seed, recorded effective OpenCV thread count, primary deadline, and
  reported deadlines;
- per-frame timing boundaries and synchronization rules; and
- quality implementation and guardrails.

Within final held-out confirmation, the predeclared reference/frozen-candidate set uses the same
TEST frame order and count. Validation and TEST necessarily have different frame identities;
their dataset, split definition, model, preprocessing, threshold, timing controls, and runtime
implementation identities must still match. Test results do not feed candidate selection.

Benchmark image loading is stricter than the one-time dataset-integrity pass: VALIDATION candidate
runs decode and score only the selected validation split, and final confirmation runs decode and
score only TEST. The earlier full-source decode remains separately labeled integrity evidence and
must never be reused as model or runtime feedback.

Run order, connected power, background load, temperature/thermal state, macOS version, Python and
dependency versions, CPU thread controls, backend, artifact, and Git identity should be retained in
environment/config evidence. An anomaly or regression may be discussed but not silently discarded.

## 16. Reports and evidence replay

The authoritative crossing report consumes dataset audit/fingerprint JSON, training config and
summary, the tracked pre-TEST model freeze at `models/crossing-v1-baseline.json`, frozen TEST
identity/quality, explicit candidate classification/freeze metadata, complete VALIDATION benchmark
directories, and a separate predeclared TEST evidence set. It
derives ranking and the winner only from VALIDATION, asserts that the metadata freeze agrees, and
labels TEST as confirmation without reranking. It emits deterministic machine-readable JSON,
Markdown, and evidence-only SVG plots. It must not hardcode measurements. Every TEST benchmark
must carry the completed, passing receipt identity derived from the exact checkpoint, dataset
fingerprint, and split fingerprint; VALIDATION evidence must not carry a TEST receipt.

The reporter is invoked with `--model-freeze models/crossing-v1-baseline.json` and records its
SHA-256 (`5ada4fb64483aa04975c7eaf98ccb461e413605733642cb317d5062518733ced`)
alongside every other source-evidence identity.

Exploratory screening evidence is a quarantined input, not part of the canonical comparison set.
If `--screen-evidence-root` is supplied, the report may describe completed VALIDATION screens only
when each row is linked from `candidate_metadata.attempts`. Screens must contain exactly one run;
their recorded warmup and thread settings may differ from canonical runs. They must still match the
frozen dataset, split, checkpoint/model, preprocessing, threshold, decoded-RGB timing, and quality
identities. TEST screens are prohibited. Screen latency and quality are not evaluated by report
guardrails, do not enter candidate ranking or plots, and cannot support final claims.

This is a FORMAT EXAMPLE for a screen attempt, not benchmark evidence:

```json
{
  "key": "screen-eager-t2-attempt",
  "status": "not_promoted",
  "reason": "one-run exploratory screen; not selected for a canonical rerun",
  "screen_experiment": "screen-eager-t2",
  "screen_evidence_directory": "eager-t2"
}
```

Either screen reference is sufficient. If both are present, they must identify the same completed
evidence directory below the supplied screen root.

The demo is a read-only aligned replay. It verifies baseline and selected-candidate identities and
serves only declared TEST JPEGs plus recorded run-0 probabilities, decisions, timings, and deadline
status. It requires that same receipt identity and canonical `decoded_rgb_to_decision` timing
contract. It performs no model execution and cannot substitute mocked values. The CLI binds only
to loopback, and report output paths are create-once rather than silently overwritten.

## 17. Historical evidence preservation

The earlier AEB/SSDLite workload is preserved under its existing source modules, configurations,
`docs/BENCHMARK_PROTOCOL.md`, `reports/M1_MAX_OPTIMIZATION.md`, and companion evidence. It used a
different dataset subset, model, output space, annotations, and quality contract.

Historical artifacts must not be deleted, rewritten as crossing results, mixed into the crossing
leaderboard, or used to claim current-model performance. New crossing artifacts use distinct paths
and identities.

## 18. Second Arm64 platform

Linux Arm64 reproduction is complete on one AWS Graviton4 `c8g.xlarge`. The run reconstructed and
verified the exact dataset fingerprint, split, checkpoint/model identity, preprocessing, threshold,
warmup, run count, deadlines, and quality implementation before benchmarking. It preserved raw
per-frame evidence and kept platform/runtime dependency differences visible.

The Graviton experiment first reproduced PyTorch eager FP32 at one thread, then measured the
portable ExecuTorch/XNNPACK FP32 runtime at one, two, and four getter-verified threads. This narrow
thread ablation changed system execution only; it did not retrain, recalibrate, change the model
threshold, alter TEST labels, or resurrect the locally rejected INT8 paths. All three XNNPACK
configurations preserved every discrete Graviton eager decision. The four-thread configuration was
the fastest quality-valid Graviton candidate and is not retroactively declared the frozen M1
winner.

The authoritative cross-platform outputs are
`reports/ARM_CROSS_PLATFORM_VALIDATION.md` and
`reports/arm_cross_platform_validation.json`. Claims compare eager→XNNPACK within each platform;
absolute M1 and Graviton speed is not treated as a controlled hardware comparison. The report
records numerical drift and 87 cross-hardware decision differences instead of claiming identical
floating-point behavior across machines. The sanitized resource/cost/teardown record is
`reports/aws_graviton_run.json`; bulk raw AWS evidence stays local and Git-ignored.
