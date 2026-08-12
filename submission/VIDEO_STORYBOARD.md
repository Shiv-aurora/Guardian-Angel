# Guardian Angel video storyboard — target 2:45

**Public tagline:** Millisecond pedestrian awareness for EVs

The Devpost video must remain under three minutes. Use original narration and screen captures only;
do not add unlicensed music, logos, or third-party footage. Every number below comes from the frozen
reports. Keep a small footer throughout: **Simulated CARLA data · decoded-RGB timing · not a safety
certification**.

## 0:00–0:15 — Hook

**Visual:** Black screen → a held-out CARLA crossing frame → `CROSSING_ALERT`.

**On-screen:** “What good is a correct perception result if it arrives too late?”

**Narration:**

> Physical AI does not only need the right answer. It needs that answer before the system's
> deadline. Guardian Angel measures and optimizes that sensor-to-decision software path on Arm CPUs.

## 0:15–0:35 — The frozen task

**Visual:** Animate the compact pipeline diagram from the README.

**On-screen:** `400×150 RGB → 320×128 → MobileNetV3 Small → CLEAR / CROSSING_ALERT`

**Narration:**

> We trained a compact pedestrian-crossing classifier on real benchmark files from the synthetic
> DVS-PedX CARLA camera dataset. Then we froze the sequence split, checkpoint, preprocessing,
> threshold, quality metrics, and held-out behavior before optimizing anything.

## 0:35–1:20 — The immediate replay

**Visual:** Screen-record the local evidence replay for sequence
`b705cb3a-ebac-465b-a809-30e2317cadd7-0`. Show the same frame and scrub through the event. Toggle or
place side-by-side:

- `PYTORCH EAGER`
- `EXECUTORCH / XNNPACK`

Make sure the UI visibly includes current frame, probability, truth, decision, pipeline latency,
10 ms experimental deadline, met/missed status, backend, and `arm64` platform.

**Narration:**

> This is not mocked and it is not rerunning the model. The demo verifies and replays aligned raw
> held-out evidence. Input, truth, probability, and decision stay aligned. Only the execution path
> changes. On this illustrative sequence, eager misses the secondary 10 millisecond budget on all
> 900 frames; the frozen XNNPACK path misses none. Aggregate claims use all 24,759 TEST frames, not
> this presentation sample.

## 1:20–1:50 — Two independent Arm results

**Visual:** Show `m1_latency.svg`, then `graviton_latency.svg`, then
`relative_p95_speedup.svg` from `reports/arm_cross_platform_validation_plots`.

**On-screen:**

- `M1 Max: 11.650 → 2.240 ms p95 · 5.201×`
- `Graviton4: 8.134 → 2.150 ms p95 · 3.784×`
- `24,759/24,759 decisions preserved within each platform`

**Narration:**

> On Apple M1 Max, p95 fell by 80.77 percent. On an independent Graviton4 Linux system, it fell by
> 73.57 percent. Within each platform, every optimized decision matched eager. We compare relative
> gains within platforms; we do not pretend different hardware and software stacks are controlled.

## 1:50–2:10 — Prove the Arm mechanism

**Visual:** Show the Graviton thread-ablation plot and a compact evidence card:

```text
aarch64 · Graviton4 · 4 vCPU
ExecuTorch 1.3.1 · XNNPACK delegate calls: 1
runtime threads: getter-verified
artifact SHA-256 bound to frozen checkpoint
```

**Narration:**

> The exported graph records an XNNPACK delegate call, the backend is verified at runtime, thread
> counts are reset and read back before loading, and failure never falls back silently. Linux perf
> counters independently show the reduced inference workload.

## 2:10–2:28 — Honesty is part of the result

**Visual:** Show `quality_preservation.svg` then `weather_recall.svg`.

**On-screen:** `INT8 rejected · RSS increased · adverse recall 0.328`

**Narration:**

> We rejected faster INT8 candidates because they failed frozen quality guardrails. Sampled memory
> increased, so there is no memory-reduction claim. And adverse-weather recall remains only 0.328.
> This is a simulated crossing-alert benchmark, not a production AEB controller or safety claim.

## 2:28–2:40 — Verify it, do not trust it

**Visual:** Run `guardian-angel evidence verify --quick` and let the final `RESULT: VERIFIED` remain
visible beside this compact card:

```text
                GUARDIAN ANGEL — TWO ARM PLATFORMS

APPLE M1 MAX                         AWS GRAVITON4
arm64                                aarch64 / c8g.xlarge

11.650 ms → 2.240 ms                 8.134 ms → 2.150 ms
5.201× faster                        3.784× faster

Dataset SHA ✓  Split SHA ✓  Model SHA ✓  Decisions preserved ✓
```

**Narration:**

> Judges do not need to trust those slides. One offline command verifies every evidence hash and
> recomputes the speedups, quality, and decision agreement from complete raw streams.

## 2:40–2:48 — Reproducibility and safe AWS validation

**Visual:** Flash the dataset/checkpoint hashes, test count, raw JSONL evidence, and the AWS teardown
card.

**On-screen:** `Same dataset · same split · same model · raw evidence · zero AWS resources left`

**Narration:**

> CloudTrail, environment, and perf evidence establish the independent Graviton4 run. Its kill
> switch and budget backstop were removed after normal teardown, with zero temporary resources left.

## 2:48–2:58 — Close

**Visual:** Guardian Angel wordmark/title plus both Arm platform silhouettes and the repository URL.

**Narration:**

> Guardian Angel shows that a rigorous Physical AI optimization can be fast, portable, reproducible,
> and honest about what it does not solve. Correct answers matter. On-time correct answers matter
> more.

## Capture checklist

- Keep the final export at or below 2:55.
- Use 1080p, large text, and no terminal text smaller than 28 px at video resolution.
- Record the replay at normal speed; avoid jump cuts that obscure input/decision alignment.
- Verify every visible number against `reports/arm_cross_platform_validation.json`.
- Show the timing-scope disclaimer when presenting latency.
- Upload publicly to YouTube, Vimeo, or Youku and paste the URL into the Devpost form.
