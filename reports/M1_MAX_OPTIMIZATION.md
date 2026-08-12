# Guardian Angel — M1 Max Optimization Report

Status: **measured local Arm CPU milestone; no AWS validation**

## Recommendation

The measured winner is **Stage 3 — TorchScript**. It reduced p95 canonical end-to-end latency by 9.177% and increased canonical throughput by 6.105% versus Stage 0 while preserving every frame action and detection count in the evidence comparison.

This is a generic PyTorch graph-execution optimization measured on Apple arm64, not a claim of Arm-specific kernel engineering. The most portable small code-path improvement was direct-tensor preprocessing; it lowered preprocessing cost but had only a modest end-to-end effect.

## Dataset and baseline environment

- Dataset: `aeb-v1@1.0.0`; 6 sequences, 4,083 frames, 3 distinct BRAKE events
- Expected actions: CLEAR 3,386, WARN 80, BRAKE 617
- Dataset SHA-256: `fce0c8e1875655cc824017c06b5b60cdf4b5e65d8e364ab252a418d911478344`
- Hardware: Apple M1 Max, arm64, 10 CPU cores, 32 GB unified memory
- Software: macOS 26.5.2, Python 3.13.11, PyTorch 2.13.0, torchvision 0.28.0
- Baseline controls: 1 intra-op / 1 inter-op threads, 20 warmups, 5 runs

## Stage 0 baseline

Canonical end-to-end latency was 52.682 ms p50, 59.027 ms p95, and 68.669 ms p99 at 18.686 FPS. Peak sampled RSS was 388.3 MiB.

Deadline violations across all five runs: 18,558 at 50 ms, 40 at 100 ms, 6 at 150 ms, 2 at 200 ms.

Action accuracy was 82.88%; BRAKE-event recall was 0 / 15 repeated-run events; false BRAKE was 0; missed BRAKE was 3,085 / 3,085 expected-BRAKE frames.

Baseline stage latency p50/p95/p99 (ms): preprocessing 0.137 / 0.186 / 0.249; inference 52.517 / 58.867 / 68.461; decision 0.011 / 0.013 / 0.023.

Baseline prediction distribution across five runs: BRAKE 0, CLEAR 20,405, WARN 10. Event detection delay in frames and source milliseconds is N/A because no event was detected; source milliseconds would remain unavailable without authoritative timing.

## Controlled five-run experiments

| Experiment | Backend/mode | Threads | p50/p95/p99 ms | FPS | RSS MiB | 100 ms violations | Event recall | False/missed BRAKE | Agreement | p95 change | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Stage 0 — eager FP32 baseline | torch-cpu/eager FP32 | 1/1 | 52.682 / 59.027 / 68.669 | 18.686 | 388.3 | 40 | 0 / 15 | 0 / 3,085 | 100.00% | +0.000% | valid |
| Stage 1 — two CPU threads | torch-cpu/eager FP32 | 2/1 | 83.770 / 99.302 / 130.077 | 11.649 | 386.1 | 974 | 0 / 15 | 0 / 3,085 | 100.00% | +68.233% | valid |
| Stage 2 — direct tensor preprocessing | torch-cpu/eager FP32 | 1/1 | 52.698 / 57.097 / 68.940 | 18.710 | 379.2 | 34 | 0 / 15 | 0 / 3,085 | 100.00% | -3.269% | valid |
| Stage 3 — TorchScript | torch-cpu/torchscript FP32 | 1/1 | 50.069 / 53.610 / 59.150 | 19.827 | 438.6 | 21 | 0 / 15 | 0 / 3,085 | 100.00% | -9.177% | valid |
| Stage 5 — TorchScript plus direct tensor | torch-cpu/torchscript FP32 | 1/1 | 52.401 / 57.583 / 64.056 | 18.977 | 442.2 | 25 | 0 / 15 | 0 / 3,085 | 100.00% | -2.446% | valid |

All rankable experiments used the same dataset fingerprint, 20 warmups, five runs, FP32 weights, confidence/IoU thresholds, risk regions, and deadline calculations. JPEG decode remained outside canonical latency.

Runtime setup was outside steady-state timing: TorchScript conversion took 0.664 s; the combined candidate took 0.680 s. ONNX export took 2.703 s and session initialization 0.375 s; its artifact was 14,185,181 bytes.

## Ranked candidates

1. **Fastest valid:** Stage 3 — TorchScript.
2. **Most portable valid:** Stage 2 — direct tensor preprocessing — a preprocessing-copy removal with no alternate runtime artifact.
3. **Best overall local competition candidate:** Stage 3 — TorchScript — best p95, p99, throughput, and 100 ms compliance among measured candidates, with a sampled-RSS tradeoff.

The winner changed 100 ms violations from 40 to 21 (-19) and changed peak RSS by +12.952%.

## Screening results and bounded stops

- **Four CPU threads (one-run screen)**: p95 112.335 ms, 9.479 FPS. One-run screen only; not rankable.
- **TorchScript (one-run screen)**: p95 58.416 ms, 19.245 FPS. One-run screen only; not rankable.
- **ONNX Runtime CPU (one-run screen)**: p95 235.421 ms, 5.048 FPS. One-run screen only; not rankable.
- **eight CPU threads** — `not-run`: Stopped after monotonic regressions at two and four threads; avoiding an additional non-promising full measurement was a declared bounded-search decision.
- **torch.compile Inductor** — `blocked`: Compilation generated an arm64 shared object but failed to load it because its libc++ @rpath resolved to a missing /opt/homebrew/lib/libc++.1.dylib. No system libraries were changed.
- **static INT8 quantization** — `not-run`: No supported faithful full-model SSDLite static-quantization path was established. Dynamic quantization of isolated linear layers would not constitute an INT8 convolutional detector, so no misleading result was produced.
- **ExecuTorch XNNPACK** — `blocked`: A bounded torch.export attempt failed in torchvision batched NMS with GuardOnDataDependentSymNode. Exporting only the backbone would change the measured workload and was rejected.
- **Core ML** — `not-run`: Optional and Apple-specific; it was not needed after a valid CPU winner emerged and would not improve generic Linux arm64 portability.

## Quality limitation

Stage 0 detected 0 of 15 repeated-run BRAKE events (zero of three distinct source events) and missed every expected-BRAKE frame. The optimized candidates preserve that behavior; they do not repair it. This benchmark therefore supports controlled runtime comparisons, but the current thresholds/policy do **not** establish adequate AEB quality. Person precision and recall are N/A because the source has no person-presence or bounding-box ground truth.

## Reproducibility

- Dataset: `aeb-v1@1.0.0`
- Dataset SHA-256: `fce0c8e1875655cc824017c06b5b60cdf4b5e65d8e364ab252a418d911478344`
- Baseline Git commit: `55d4e07358da1040a05a91c1dadd552145a88c56`
- Raw evidence remains local under `results/m1_max/` and is intentionally ignored by Git.
- This report is regenerated from preserved `summary.json` and `raw_frames.jsonl` files.
- No MPS, ANE, GPU, AWS, model retraining, policy tuning, resolution change, concurrency, or pipelining was used.
