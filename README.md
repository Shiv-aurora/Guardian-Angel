# Guardian Angel

**Millisecond pedestrian awareness for EVs**

Guardian Angel is a low-latency pedestrian-crossing perception system for intelligent vehicles,
optimized for Arm CPUs with ExecuTorch/XNNPACK and validated on Apple M1 Max and AWS Graviton4.
Given one forward-camera RGB frame, its compact MobileNetV3 crossing classifier emits exactly one
deterministic state:

- `CLEAR`: no pedestrian is actively crossing in the current frame;
- `CROSSING_ALERT`: at least one pedestrian is actively crossing in the current frame.

The research question is deliberately narrow:

> How much can we reduce decoded-RGB-to-decision latency and deadline violations on Arm CPU
> runtimes without materially reducing held-out crossing quality?

Guardian Angel is a benchmark and evidence pipeline, not a vehicle controller. It does not estimate
collision risk, predict trajectories, command braking, provide sensor fusion, or claim production
safety or certification.

## Current competition workload

![Guardian Angel system and timing architecture](assets/figures/guardian-angel-system-timing.png)

*Figure 1. One frozen perception pipeline is measured through two interchangeable Arm CPU runtime
paths. The timing boundary and exclusions are explicit. [Open scalable SVG.](assets/figures/guardian-angel-system-timing.svg)*

The model is `torchvision.models.mobilenet_v3_small` initialized from the official
`MobileNet_V3_Small_Weights.IMAGENET1K_V1` parameters. Guardian Angel replaces the final classifier
with one logit and fine-tunes it; it does not train an architecture from scratch. Training may use
Apple MPS, but frozen evaluation and every competition latency benchmark use an explicit CPU
runtime. MPS training time is not presented as Arm CPU inference performance.

The implementation keeps dataset preparation, preprocessing, training, evaluation, runtime
adapters, measurement, reporting, and replay separate:

```text
src/deadlineai/crossing/
├── prepare.py             verified source acquisition and RGB-only extraction
├── data.py                manifest, split, audit, validation, and fingerprint contracts
├── preprocess.py          shared 320×128 letterbox and normalization
├── model.py               MobileNetV3 Small and auditable checkpoints
├── training.py            TRAIN/validation-only optimization and threshold selection
├── evaluation.py          receipt-protected frozen TEST quality evaluation
├── runtime/               explicit CPU runtime adapters
├── benchmark.py           raw synchronous latency and deadline evidence
├── metrics.py             frame, event, and weather quality metrics
├── report.py              identity checks, guardrails, ranking, and evidence-only plots
├── error_analysis.py      evidence-only confidence, concentration, and shortcut diagnostics
└── demo.py                read-only aligned evidence replay
```

The full governing methodology is [docs/CROSSING_PROTOCOL.md](docs/CROSSING_PROTOCOL.md).

## Frozen competition result

The portable FP32 ExecuTorch/XNNPACK path reproduced on two independent Arm64 systems using the
same dataset, split, checkpoint, preprocessing, and frozen threshold:

![Held-out p95 latency on Apple M1 Max and AWS Graviton4](assets/figures/guardian-angel-arm-latency.png)

*Figure 2. Within-platform held-out p95 comparisons on two Arm systems. Every selected XNNPACK
decision matches its platform's eager reference. [Open scalable SVG.](assets/figures/guardian-angel-arm-latency.svg)*

| Platform | Eager p95 | XNNPACK p95 | p95 speedup | Discrete agreement |
|---|---:|---:|---:|---:|
| Apple M1 Max | 11.650 ms (1 thread) | 2.240 ms (2 threads) | 5.201× | 24,759/24,759 |
| AWS Graviton4 `c8g.xlarge` | 8.134 ms (1 thread) | 2.150 ms (4 threads) | 3.784× | 24,759/24,759 |

These are within-platform stack comparisons, not an absolute M1-versus-Graviton hardware race.
The timing scope starts with an already decoded RGB frame and includes shared preprocessing,
synchronous inference, and the deterministic decision. It excludes JPEG I/O/decode, startup,
conversion, and warmup. The selected Graviton runtime records one XNNPACK delegate call and four
getter-verified runtime threads; it does not silently fall back.

On Graviton, all three tested XNNPACK thread counts preserved the eager runtime's 24,759 discrete
TEST decisions. The four-thread result reduced p95 by 73.57%, raised decoded-RGB pipeline
throughput from 127.104 to 479.012 FPS, and raised observed wall throughput from 117.994 to
372.423 FPS. Sampled peak RSS increased by 9.26%, so Guardian Angel claims no memory reduction.
Overall Graviton crossing recall was 0.717035, F1 was 0.795644, and event recall was 19/20. The
standard/adverse-weather recall split (0.920244 versus 0.327778) remains the project's clearest
quality limitation. Two local INT8 candidates were rejected by the frozen validation guardrails
and were not revived on AWS.

![Quality-constrained runtime selection and held-out weather limitation](assets/figures/guardian-angel-quality-guardrails.png)

*Figure 3. Validation quality guardrails reject faster INT8 candidates before latency ranking;
the inset reports the held-out weather limitation. [Open scalable SVG.](assets/figures/guardian-angel-quality-guardrails.svg)*

See the [cross-platform review](reports/ARM_CROSS_PLATFORM_VALIDATION.md),
[machine-readable evidence summary](reports/arm_cross_platform_validation.json), and
[sanitized AWS run/teardown record](reports/AWS_GRAVITON_RUN.md). Complete public-safe raw timing
and prediction streams for both platforms are preserved losslessly under the historical
[evidence/](evidence/) tree. The branded [Guardian Angel evidence layer](guardian-angel-evidence/)
authenticates and references those same frozen bytes. The source imagery, checkpoint, and runtime
binary remain local and are represented by their frozen SHA-256 identities.

## Verify the evidence yourself

The `competition-benchmark-final` tag remains the immutable benchmark state, and
`competition-evidence-final` preserves the historical evidence package. The public Guardian Angel
layer verifies that exact evidence without rewriting it:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
guardian-angel evidence verify --quick
```

Quick mode verifies every public artifact hash and independently recomputes the headline timing,
throughput, deadlines, quality, decision-agreement, and INT8-rejection results from the compressed
raw JSONL. Full mode (`guardian-angel evidence verify`) additionally rehashes the locally available
3.76 GB dataset, checkpoint, `.pte` artifact, and benchmark tag. Neither mode requires AWS access.

- [Guardian Angel evidence README](guardian-angel-evidence/README.md)
- [Guardian Angel offline evidence page](guardian-angel-evidence/site/index.html)
- [Historical frozen evidence manifest](evidence/manifest.json)
- [Historical frozen technical attestation](evidence/TECHNICAL_ATTESTATION.md)
- [Cross-platform report](reports/ARM_CROSS_PLATFORM_VALIDATION.md)

## Historical AEB prototype

Guardian Angel originally evaluated an SSDLite detector plus a handcrafted `CLEAR / WARN / BRAKE`
mapping on the small DVS-PedX sample. That AEB mapping is now **historical and superseded** for the
competition workload: upstream crossing labels do not establish braking intent, collision risk,
or a future warning window.

The original implementation, evidence, and
[AEB protocol](docs/BENCHMARK_PROTOCOL.md) remain preserved for auditability, including
[the historical M1 report](reports/M1_MAX_OPTIMIZATION.md). Those measurements answer a different
question and must not be merged with or relabeled as `crossing-v1` results.

## Dataset truth and provenance

`crossing-v1@1.0.0` consumes the full synthetic CARLA RGB component of
[DVS-PedX](https://doi.org/10.5281/zenodo.18226882). Source frames stay local and Git-ignored under
the upstream CC BY 4.0 license. Guardian Angel tracks the lightweight manifest, split, audit, source
identity, and combined SHA-256 fingerprint.

The verified archive contains:

- 198 RGB sequences: 117 `standard` and 81 `adverse_weather`;
- 163,614 contiguous JPEG frames that decode at 400×150;
- labels encoded by strict filenames `<frame-index>-<0|1>.jpg`; and
- a published nominal RGB rate of 30 Hz, corresponding to about 33.333 ms per frame.

The data descriptor summarizes 178,200 frames, which is 14,586 more than the verified archive.
Guardian Angel records that discrepancy; it does not synthesize, duplicate, interpolate, or silently
repair frames. The nominal 30 Hz value is a published timebase, not proof of per-frame timestamps.
Exact source and checksum details are in
[data/crossing-v1/SOURCES.md](data/crossing-v1/SOURCES.md), while measured composition and the
combined byte identity are in
[audit.json](data/crossing-v1/audit.json) and
[fingerprint.json](data/crossing-v1/fingerprint.json).

Every source sequence belongs wholly to `train`, `validation`, or `test`; adjacent video frames
are never randomly split. Assignment is deterministic and stratified by source category and
whether the sequence contains any positive current-frame label. The split does not infer exact
weather, pair simulated scenarios, inspect model predictions, or use future labels. See
[splits/README.md](splits/README.md).

## Install on Apple Silicon macOS

Guardian Angel supports Python 3.11–3.13. Start in a native Apple Silicon shell and verify the reported
architecture instead of assuming it:

```bash
uname -m                         # expected: arm64 on Apple Silicon
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
pytest
guardian-angel --help
guardian-angel environment
```

The distribution and import namespace intentionally remain `deadlineai` for reproducibility and
backwards compatibility. `guardian-angel` is the primary public CLI; `deadlineai --help` and
`python -m deadlineai` remain supported aliases over the same implementation.

Optional components are installed only when needed:

```bash
pip install -e ".[dev,report]"       # matplotlib SVG evidence plots
pip install -e ".[dev,onnx]"         # ONNX export and ONNX Runtime experiments
```

ExecuTorch has platform- and version-specific installation requirements, so Guardian Angel does not
pretend that the base environment silently provides it. A missing optional runtime produces a
targeted error rather than falling back to a different backend.

The verified compatibility setup for the current ExecuTorch work is an isolated environment with
PyTorch 2.12.0, torchvision 0.27.0, ExecuTorch 1.3.1, and ExecuTorch's bundled `flatc` on `PATH`.
Real checkpoint FP32 and PT2E INT8 XNNPACK smoke tests both passed there. Loading ExecuTorch 1.3.1
in the main PyTorch 2.13.0 environment instead failed with a `libc10` ABI symbol error, so the
isolation requirement is explicit. Those smoke checks alone are not performance evidence; the
selected runtime's delegated artifact identity, verified thread controls, raw timings, quality,
and environment are bound separately in the canonical report.

## Prepare and freeze `crossing-v1`

Guardian Angel does not download or generate benchmark data. Obtain the official full archive under
its source terms and place the exact file here:

```text
data/source/dvs-pedx/downloads/DVS_PedX_CARLA_FULL.tar.xz
```

Then run the read-only/controlled lifecycle:

```bash
guardian-angel crossing prepare --json
guardian-angel crossing split --json
guardian-angel crossing validate --decode-images --json
guardian-angel crossing audit --json
guardian-angel crossing fingerprint --json
```

Preparation verifies the frozen official size, SHA-256, and MD5 before extracting only regular
RGB JPEG members. It rejects archive traversal and refuses to replace differing files by default.
Validation runs no model and never repairs malformed inputs. Fingerprinting hashes the manifest,
split, and every frame byte into a deterministic combined identity.

The integrity validation has already decoded every JPEG across TRAIN, validation, and TEST to
verify decodability, the observed 400×150 resolution, and the acquired counts. That operation ran
no model, emitted no predictions or quality feedback, and was not used for model, threshold, or
runtime selection. The TEST holdout therefore means sealed from selection feedback—not that its
bytes were never read for source-integrity checks.

## Frozen training recipe

[configs/crossing_training.toml](configs/crossing_training.toml) is the reviewable training
recipe. The current CLI records effective controls directly in `training_config.json`, so the
canonical equivalent invocation is explicit:

```bash
guardian-angel crossing train \
  --manifest data/crossing-v1/manifest.json \
  --split splits/crossing-v1.json \
  --output results/crossing/training-final \
  --device mps \
  --epochs 8 \
  --batch-size 128 \
  --lr 0.0003 \
  --wd 0.0001 \
  --patience 3 \
  --specificity 0.95 \
  --flip 0.5 \
  --seed 20260810 \
  --workers 4 \
  --train-stride 6 \
  --input-width 320 \
  --input-height 128
```

Only TRAIN frames update weights. Validation selects the checkpoint and alert threshold; TEST is
not used to choose architecture, preprocessing, weights, epochs, or threshold. The stride applies
only to TRAIN sampling. Validation and TEST retain every frame in stable sequence/frame order.

Training output directories must be new. They contain the effective configuration, per-epoch
history, selected checkpoint, checkpoint metadata, and hashes. Those emitted artifacts—not this
README—are authoritative about what actually ran.

The canonical run's pre-TEST freeze record is tracked at
[models/crossing-v1-baseline.json](models/crossing-v1-baseline.json). It binds the selected
checkpoint digest, model state, preprocessing, validation-selected threshold, dataset/split
fingerprints, training environment, and validation quality. The binary checkpoint remains a
local Git-ignored artifact and is not relicensed by Guardian Angel's MIT license.

## VALIDATION-only runtime selection

Runtime and implementation candidates are first measured on the validation split. For example,
the eager reference uses the frozen benchmark controls with only the declared selection split
changed:

```bash
guardian-angel crossing benchmark \
  --manifest data/crossing-v1/manifest.json \
  --split splits/crossing-v1.json \
  --checkpoint results/crossing/training-final/best.pt \
  --output results/crossing/validation-final/eager_fp32 \
  --evaluation-split validation \
  --backend torch-cpu \
  --device cpu \
  --execution-mode eager \
  --cpu-threads 1 \
  --interop-threads 1 \
  --warmup 50 \
  --runs 3 \
  --deadline-ms 20 \
  --report-deadlines-ms 5 10 20 30 50 100 \
  --seed 0 \
  --experiment eager_fp32 \
  --optimization-stage 0
```

Every candidate receives the same validation frames and controls; only its declared implementation
variable changes. Quality guardrails and p95/p99/portability ranking use these VALIDATION runs.
The resulting `frozen_candidate_key` and any optional finalists permitted to reach TEST must be
written into candidate metadata before canonical TEST benchmark evidence is accepted.

## One-time frozen TEST quality

The one-time held-out quality evaluation was recorded with this provenance invocation after the
model, preprocessing, checkpoint, and validation-selected threshold were frozen:

```bash
guardian-angel crossing evaluate \
  --manifest data/crossing-v1/manifest.json \
  --split splits/crossing-v1.json \
  --fingerprint data/crossing-v1/fingerprint.json \
  --checkpoint results/crossing/training-final/best.pt \
  --output results/crossing/frozen-test \
  --device cpu
```

Do not rerun this primary evaluation. The evaluator reserves a receipt keyed by checkpoint,
dataset, and split before the first TEST
model inference and quality scoring. The earlier model-free full-JPEG integrity decode is source
validation, not model evaluation. A second primary evaluation is refused. A recheck is permitted
only for a documented bug, uses a new destination and receipt, and must not become an undeclared
model-selection loop.

TEST does not choose a runtime candidate. After validation selection is frozen, only the eager
reference, the frozen winner, and any explicitly predeclared finalist may receive canonical TEST
benchmark confirmation. A TEST guardrail failure invalidates the frozen candidate's final claim;
it does not trigger selection of a runner-up.

## CPU FP32 baseline benchmark

[configs/crossing_baseline.toml](configs/crossing_baseline.toml) freezes the Stage-0 reference as
PyTorch eager, CPU, FP32, one intra-op thread, and one inter-op thread. The TOML is a tracked
protocol recipe; the current benchmark CLI takes the same controls explicitly:

```bash
guardian-angel crossing benchmark \
  --manifest data/crossing-v1/manifest.json \
  --split splits/crossing-v1.json \
  --checkpoint results/crossing/training-final/best.pt \
  --output results/crossing/test/eager_fp32 \
  --evaluation-split test \
  --frozen-test-receipt splits/.deadlineai-evaluation-receipts/525ae7f6d2a1cee017b2b028f55e0c7c07fe076a177c056a945bfca09c77f4e0.json \
  --backend torch-cpu \
  --device cpu \
  --execution-mode eager \
  --cpu-threads 1 \
  --interop-threads 1 \
  --warmup 50 \
  --runs 3 \
  --deadline-ms 20 \
  --report-deadlines-ms 5 10 20 30 50 100 \
  --seed 0 \
  --experiment eager_fp32 \
  --optimization-stage 0
```

The split-anchored receipt above is the completed, passing receipt from the one-time frozen quality
evaluation. TEST benchmarking refuses a missing, incomplete, mismatched, or quality-gate-failing
receipt before decoding a TEST frame. Only the predeclared eager reference and frozen validation
winner were benchmarked on TEST with this receipt.

Run each thread/runtime configuration in a fresh process. Evidence destinations cannot already
exist. Model loading, conversion, and warmup are outside frame timing. Canonical
`decoded_rgb_to_decision` latency starts with decoded RGB and includes shared preprocessing,
synchronous inference, and the deterministic sigmoid/threshold decision. JPEG I/O and decode
remain separately labeled informational measurements. Raw evidence uses
`decoded_rgb_to_decision_ns`; aggregate evidence uses
`decoded_rgb_to_decision_latency`. Crossing reports and replay reject the older ambiguous timing
keys instead of silently aliasing them. The effective OpenCV thread count is recorded rather than
claiming a requested setting that this macOS build may not apply, and comparison evidence must
match that effective count.

Each completed benchmark retains:

```text
results/<evidence-id>/
├── config.json
├── environment.json
├── raw_frames.jsonl
├── events.jsonl
├── summary.json
└── summary.csv
```

The summary alone is not sufficient evidence: raw per-frame timings, runtime and artifact hashes,
dataset/split/model/preprocessing identities, quality counts, environment metadata, and deadline
counts must remain together.

## Evidence-driven comparison and demo

The crossing report generator rejects mixed dataset, split, checkpoint, model, preprocessing, or
threshold identities. It ranks candidates using only VALIDATION quality and latency, verifies that
the explicit `frozen_candidate_key` equals that evidence-derived winner, and then reports the
predeclared held-out TEST comparison without reranking. TEST values can confirm or fail the frozen
choice but cannot select another implementation. Tables and SVG plots are generated only from
evidence. The canonical targets are:

```text
reports/crossing_model_arm_optimization.json
reports/CROSSING_MODEL_ARM_OPTIMIZATION.md
reports/crossing_model_arm_optimization_plots/*.svg
```

The complete canonical evidence set now passes the protocol. The authoritative
[machine-readable report](reports/crossing_model_arm_optimization.json) and
[review report](reports/CROSSING_MODEL_ARM_OPTIMIZATION.md) identify the frozen local winner as
ExecuTorch/XNNPACK FP32 with two getter-verified runtime threads. This is a measured stack
comparison—one-thread PyTorch 2.13.0 eager versus two-thread ExecuTorch 1.3.1/PyTorch 2.12.0—not
an isolated claim that changing only the runtime caused the whole gain. On held-out TEST it reduced
decoded-RGB-to-decision p95 from 11.6504 ms to 2.2399 ms (5.201×) while preserving every discrete
decision and all event counts across 24,759 unique frames. Latency uses 74,277 measurements (three
complete runs); JPEG decode, model/runtime startup, conversion, and warmup are excluded. Derived
pipeline throughput is 90.870→481.071 FPS, while separately observed wall throughput is
86.289→389.293 FPS (4.512×). Peak process RSS is sampled rather than an allocator high-water mark
and increased by 12.01%, so Guardian Angel makes no memory-reduction claim. At the primary experimental
20 ms budget, violations changed from 1/74,277 to 0/74,277; this is not an automotive requirement.
Adverse-weather recall remains only 0.323889 (583/1,800 frames; 5/6 events), versus 0.920824 in the
standard subset. Thermal probes failed and CPU frequency was uncontrolled. These values are
generated and verified from the bound raw evidence; the report, not this prose summary, is
authoritative.

The authoritative report was generated from the already-frozen metadata and completed evidence
with the recorded provenance invocation below. Its destinations are now occupied and immutable;
do not rerun this exact command. For an independent reproduction, change all three output paths to
new destinations instead of replacing the tracked report:

```bash
guardian-angel crossing report \
  --dataset-audit data/crossing-v1/audit.json \
  --dataset-fingerprint data/crossing-v1/fingerprint.json \
  --training-summary results/crossing/training-final/training_summary.json \
  --training-config results/crossing/training-final/training_config.json \
  --model-freeze models/crossing-v1-baseline.json \
  --frozen-evaluation results/crossing/frozen-test \
  --candidate-metadata configs/crossing_candidates.json \
  --screen-evidence-root results/crossing/screen-final \
  --validation-evidence-root results/crossing/validation-final \
  --test-evidence-root results/crossing/test \
  --json-output reports/crossing_model_arm_optimization.json \
  --markdown-output reports/CROSSING_MODEL_ARM_OPTIMIZATION.md \
  --plots-directory reports/crossing_model_arm_optimization_plots
```

The command refuses to replace any JSON, Markdown, or plot destination. Install `.[report]` for
SVG plots, or add `--no-plots` to validate and write only JSON and Markdown. The metadata file is
not generated from guesses: it must enumerate actual VALIDATION candidates, their explicit
generic/Arm-relevant and portability classifications, the eager reference, the evidence-derived
`frozen_candidate_key`, and the TEST candidates declared before confirmation.

`--screen-evidence-root` is optional. When supplied, completed one-run VALIDATION screens appear
only in a separate **Exploratory VALIDATION screens — not used for final claims** table. A screen
must be linked by a candidate-metadata attempt through `screen_experiment` or a root-relative
`screen_evidence_directory`, with explicit `status` and `reason`. Screens may vary warmup and
thread settings; they are never admitted to guardrails, ranking, plots, or final claims, and TEST
screens are rejected.

The local replay is likewise evidence-only: it aligns the same held-out sequence between a
baseline and selected candidate and serves recorded source frames, probabilities, decisions,
stage timings, and deadline status. A single play control advances synchronized PyTorch-eager and
ExecuTorch/XNNPACK panels, marks the exact clip time of each decision and first crossing alert, and
shows the per-frame response-time difference. The optional reaction slow-motion mode magnifies
both recorded latencies by the same explicitly displayed 75× presentation scale so a viewer can
see which result becomes available first; the cards continue to show the unscaled measurements.
It performs no live inference. Submission demo assets remain derived from the frozen evidence:

**Public synchronized replay:** [guardianangel-demo.vercel.app](https://guardianangel-demo.vercel.app)

| Demo input/artifact | Population rule |
|---|---|
| Baseline evidence directory | canonical Stage-0 run only |
| Optimized evidence directory | `executorch_xnnpack_fp32_t2`, the validation-selected winner |
| Held-out sequence | `b705cb3a-ebac-465b-a809-30e2317cadd7-0`, a declared TEST sequence |
| Deadline toggle | recorded 10 ms secondary experimental budget |
| Screenshot/video | capture from the verified replay; do not mock values |

Serve that replay locally after the report has confirmed the frozen candidate:

```bash
guardian-angel crossing demo \
  --manifest data/crossing-v1/manifest.json \
  --split splits/crossing-v1.json \
  --baseline-evidence results/crossing/test/eager_fp32 \
  --optimized-evidence results/crossing/test/executorch_xnnpack_fp32_t2 \
  --sequence-id b705cb3a-ebac-465b-a809-30e2317cadd7-0 \
  --deadline-ms 10 \
  --port 8000
```

The demo binds only to `127.0.0.1`, validates aligned receipt-gated TEST evidence with canonical
`decoded_rgb_to_decision` timings, and performs no live inference. Both panels use the same source
frame and shared timeline; the Arm CPU runtime path, latency, and deadline status are presented in
parallel. Add `--no-open` when a browser must not be launched. The post-freeze illustrative
900-frame replay has one boundary-adjacent false
alert, detects its single crossing event with zero-frame delay, and records 900/900 eager versus
0/900 optimized
violations at 10 ms. Ten milliseconds is a secondary experimental budget, not an automotive safety
requirement; both implementations meet 20 ms throughout this particular replay. This showcased
sequence was selected after the model/runtime freeze for visual clarity, so it is explicitly not a
representative quality sample and supports no aggregate claim. Full claims use all 24,759 TEST
frames. The diagnostic bundle below separately emits `e6a298e0-e86e-4032-9c83-60ee3668385d-0`
under a deterministic coverage/balance/length rule that never consults error rate or runtime; it is
a neutral robustness replay candidate, not the showcase identity.

The public Vercel site is a static export of the same validated payload. It contains only the
selected 900-frame replay and includes DVS-PedX CC BY 4.0 attribution; source frames remain
Git-ignored. Reproduce the deployment bundle locally with:

```bash
python scripts/export_vercel_demo.py
vercel deploy .vercel-demo --project guardianangel-demo --prod
```

The exporter refuses to overwrite an existing `.vercel-demo` directory. Remove or archive an old
local bundle intentionally before rebuilding it.

The tracked evidence-only diagnostic bundle was generated without running inference or changing
the frozen model, threshold, candidate, or TEST receipt. The command below records that provenance;
after the bundle is present, use a new `--output` directory for an independent reproduction:

```bash
guardian-angel crossing analyze-errors \
  --manifest data/crossing-v1/manifest.json \
  --split splits/crossing-v1.json \
  --fingerprint data/crossing-v1/fingerprint.json \
  --model-freeze models/crossing-v1-baseline.json \
  --frozen-evaluation results/crossing/frozen-test \
  --output reports/crossing_error_analysis
```

The create-once output bundle contains `report.json` and `report.md`. That analysis is
observational. It reports confidence distributions and sequence-level error concentration, but it
neither relabels the source nor uses TEST findings to tune the already-frozen model. In particular,
low adverse-weather recall remains an explicit limitation rather than a post-hoc selection input.

## Arm relevance without marketing shortcuts

- Apple M1 Max is an Arm64 development platform, but an experiment is not “Arm-specific” merely
  because `machine.architecture` says `arm64`.
- MPS is used only to accelerate training. It is Apple GPU execution, not Arm CPU inference.
- Preprocessing cleanup, graph export, TorchScript, and ordinary quantization are generic software
  optimizations unless evidence identifies an Arm-specific mechanism.
- Thread/core experiments on Arm and verified XNNPACK/ExecuTorch delegation are Arm-relevant, but
  portability and backend coverage must be recorded explicitly.
- Apple-specific runtimes are not automatically portable to Linux Arm64.
- Guardian Angel currently claims no custom NEON kernel, CPU frequency control, safety certification,
  or universal speedup.

## AWS Graviton reproduction

The external Linux Arm64 milestone is complete. One On-Demand Graviton4 `c8g.xlarge` in
`us-east-1` reconstructed the exact frozen dataset and ran the eager reference plus XNNPACK FP32
at one, two, and four threads. Dataset, split, checkpoint, preprocessing, and model identities all
matched before benchmarking. `perf stat` captured the counters available to the guest, including
task-clock, cycles, instructions, cache references/misses, branch misses, and context switches;
the `branches` counter was unsupported and is reported as such.

The reproducible workflow is documented in [scripts/aws/README.md](scripts/aws/README.md). It used
SSM with zero inbound rules, an exact-instance 12-hour EventBridge termination schedule, and an
automatic exact-instance $25 Budget Action. Normal teardown terminated the instance and removed
every run-scoped bucket, volume, security group, IAM role/profile, schedule/group, SNS topic, and
budget action. A final independent query found zero temporary Guardian Angel resources; the user's
manual $25 budget was preserved. Estimated compute plus prorated gp3 was about $0.27, not a final
AWS invoice.

The cross-platform JSON, Markdown, and eight SVG figures regenerate from immutable local evidence:

```bash
python scripts/generate_arm_cross_platform_report.py \
  --m1-eager results/crossing/test/eager_fp32 \
  --m1-optimized results/crossing/test/executorch_xnnpack_fp32_t2 \
  --graviton-eager results/aws/graviton/test/eager_fp32_t1 \
  --graviton-candidate results/aws/graviton/test/executorch_xnnpack_fp32_t1 \
  --graviton-candidate results/aws/graviton/test/executorch_xnnpack_fp32_t2 \
  --graviton-candidate results/aws/graviton/test/executorch_xnnpack_fp32_t4 \
  --graviton-run-root results/aws/graviton \
  --aws-run-metadata reports/aws_graviton_run.json \
  --json-output <new-report.json> \
  --markdown-output <new-report.md> \
  --plots-directory <new-plots-directory>
```

Outputs are create-once. Use new destinations to reproduce the report without replacing the
tracked competition artifacts.

## Licensing

Guardian Angel code is MIT licensed. That license does not relicense DVS-PedX, source JPEGs, PyTorch,
torchvision, OpenCV, NumPy, psutil, optional runtimes, ImageNet-derived pretrained parameters, or
their transitive dependencies. See
[docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md) and the upstream terms before use or
redistribution.

## Project naming

The system was developed and benchmarked under the working name DeadlineAI. After the technical
benchmark was frozen, the public project was renamed Guardian Angel. Historical evidence, hashes,
the stable `deadlineai` Python namespace and compatibility CLI, and frozen Git tags retain the
original identifier where changing it would compromise provenance or backwards compatibility. See
[the naming and rename audit](docs/PROJECT_NAMING.md).

Desired GitHub About description:

> Millisecond pedestrian awareness for EVs — Arm-optimized crossing perception validated on M1
> Max and AWS Graviton4.
