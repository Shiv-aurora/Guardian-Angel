# Guardian Angel judge quick-start

## The 30-second version

**Millisecond pedestrian awareness for EVs**

Guardian Angel watches forward-facing road scenes and produces a low-latency alert when a
pedestrian is actively crossing the vehicle path. It freezes model behavior before system
optimization, then compares PyTorch eager FP32 against delegated ExecuTorch/XNNPACK FP32.

- **M1 Max:** p95 11.650 → 2.240 ms, **5.201×**, 24,759/24,759 decisions preserved.
- **Graviton4:** p95 8.134 → 2.150 ms, **3.784×**, 24,759/24,759 decisions preserved.
- **Held-out scope:** 24,759 unique TEST frames; 74,277 latency observations over three runs.
- **Quality:** Graviton recall 0.717035, F1 0.795644, event recall 19/20.
- **Honest limitation:** adverse-weather recall 0.327778; no safety or memory-reduction claim.

Start with [the cross-platform report](../reports/ARM_CROSS_PLATFORM_VALIDATION.md) and its
[machine-readable companion](../reports/arm_cross_platform_validation.json).

Or verify the full public chain immediately, offline:

```bash
pip install -e .
guardian-angel evidence verify --quick
```

This recomputes the frozen results from the complete public raw streams. See the
[Guardian Angel evidence README](../guardian-angel-evidence/README.md) and
[technical attestation](../evidence/TECHNICAL_ATTESTATION.md).

## What to inspect

1. [Cross-platform result](../reports/ARM_CROSS_PLATFORM_VALIDATION.md): the main measured claim,
   timing scope, quality, profiling, deadlines, and cross-hardware drift.
2. [Eight evidence-generated figures](../reports/arm_cross_platform_validation_plots): M1 and
   Graviton latency, speedups, throughput, quality, deadlines, weather, and thread ablation.
3. [Frozen protocol](../docs/CROSSING_PROTOCOL.md): dataset/model freeze, validation selection,
   one-time TEST receipt, timing boundaries, and guardrails.
4. [Local optimization audit](../reports/CROSSING_MODEL_ARM_OPTIMIZATION.md): why the M1 winner was
   frozen before AWS.
5. [AWS safety/teardown](../reports/AWS_GRAVITON_RUN.md): instance, cost estimate, kill switch,
   budget action, evidence collection, and zero-resource verification.
6. [Evidence-only error audit](../reports/crossing_error_analysis/report.md): confidence and
   adverse-weather limitations without post-TEST tuning.
7. [Public evidence package](../guardian-angel-evidence/README.md): branded navigation over the
   unchanged frozen raw streams, SHA-256 manifest, one-command verifier, and offline static page.

## Install and verify the software

On native Arm64 macOS or Linux with Python 3.11–3.13:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev,report]"
ruff check .
ruff format --check .
pytest -q
guardian-angel --help
guardian-angel crossing --help
guardian-angel environment
```

The normal test suite does not download a model or fabricate benchmark data. Optional real runtime
smokes are explicit and may require the documented isolated ExecuTorch environment.

## Dataset and artifact note

The DVS-PedX archive/JPEGs, trained checkpoint, exported `.pte`, and bulk raw timing evidence are
not committed because of size, source terms, and evidence hygiene. The repository contains the
source acquisition identity, preparation code, manifest, sequence split, audit, frozen model
metadata, lightweight reports, source evidence hashes, and complete reproduction commands.

Obtain DVS-PedX from the DOI in
[data/crossing-v1/SOURCES.md](../data/crossing-v1/SOURCES.md), place the exact archive at the
documented ignored path, and run:

```bash
guardian-angel crossing prepare --json
guardian-angel crossing validate --decode-images --json
guardian-angel crossing audit --json
guardian-angel crossing fingerprint --json
```

The expected combined dataset SHA-256 is
`e06bb17fa809c102e1719d8102984d585fc83c8cf9e74285fe853e8790d63359`; the split SHA-256 is
`9f33c362d529862da260eeb7b5a6606d71e0c4d1d24397b9d2fc29e1c247fc26`.

## Evidence-only replay

With the licensed source frames and canonical ignored evidence present locally:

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

Open `http://127.0.0.1:8000`. The replay performs no inference: it verifies and aligns immutable
run-0 evidence, then shows the recorded camera frame, probability, truth, decision, stage latency,
deadline status, backend, and Arm platform. The sequence is a post-freeze presentation sample, not
the source of aggregate claims.

## Reproduce the AWS workflow

The scripts in [`scripts/aws`](../scripts/aws) implement the complete safety-scoped sequence:

```bash
scripts/aws/preflight.sh
scripts/aws/provision_graviton.sh
scripts/aws/verify_schedule.sh
scripts/aws/configure_budget_backstop.sh
scripts/aws/setup_graviton.sh
scripts/aws/run_graviton_validation.sh
scripts/aws/collect_graviton_results.sh
scripts/aws/teardown_graviton.sh
scripts/aws/verify_teardown.sh
```

Do not launch this solely to review the submission—the tracked report and sanitized run record are
the review path. Anyone reproducing it must use their own AWS account, explicitly inspect cost and
budget controls, and retain normal teardown responsibility.

## Claim boundaries

- Compare eager→XNNPACK **within** each Arm platform; do not treat absolute M1 and Graviton speed as
  controlled.
- Pipeline timing begins at decoded RGB. It is not sensor-to-actuator reaction time.
- Experimental deadlines are benchmark budgets, not automotive requirements.
- Sampled RSS increased on both systems.
- The data are simulated CARLA frames; there is no physical vehicle or safety certification.
- XNNPACK is portable and Arm-relevant here because actual delegation and Arm CPU execution were
  verified; Guardian Angel does not claim a custom Arm kernel.
