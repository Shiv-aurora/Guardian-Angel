# Guardian Angel — Arm Cross-Platform Validation

Guardian Angel froze the dataset, split, checkpoint, preprocessing, threshold, and held-out TEST protocol before this comparison. Absolute M1 and Graviton speed is **not** treated as a controlled comparison; the defensible result is the within-platform runtime gain.

## Result

- M1 p95: **11.650 ms → 2.240 ms** (5.201x speedup).
- Graviton p95: **8.134 ms → 2.150 ms** (3.784x speedup).
- M1 discrete agreement: 24,759/24,759 held-out frames.
- Graviton discrete agreement: 24,759/24,759 held-out frames.
- Cross-hardware eager agreement: 24,672/24,759 frames.

**Conclusion: `strongly_reproduced` on the second Arm64 platform.**

## Measurement scope

Latency and pipeline FPS cover shared preprocessing, synchronous raw-logit inference, and deterministic sigmoid/threshold decision from an already decoded RGB frame. JPEG I/O/decode, startup, conversion, and warmup are excluded. Observed wall FPS is reported separately. Quality uses run 0 over unique frames; latency uses all three complete runs.

## Graviton environment and AWS safety

The second platform was `c8g.xlarge` (Graviton4): 4 arm64 vCPUs, 8 GiB RAM, official Amazon Linux 2023 arm64, and encrypted 40 GiB gp3. It ran for 1.6375 hours and was terminated normally.

The independent teardown query found zero remaining temporary resources. The manual $25 budget was preserved; estimated compute plus gp3 was about $0.27.

## Apple M1 Max

| Runtime | Threads | p50 ms | p95 ms | p99 ms | Pipeline FPS | Wall FPS | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager | 1 | 10.932 | 11.650 | 11.970 | 90.870 | 86.289 | 500.1 |
| ExecuTorch/XNNPACK | 2 | 2.078 | 2.240 | 2.355 | 481.071 | 389.293 | 560.2 |

Crossing recall 0.716082; F1 0.796355; event recall 0.950000.

## AWS Graviton

| Runtime | Threads | p50 ms | p95 ms | p99 ms | Pipeline FPS | Wall FPS | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch eager | 1 | 7.859 | 8.134 | 8.254 | 127.104 | 117.994 | 512.4 |
| ExecuTorch/XNNPACK | 4 | 2.086 | 2.150 | 2.188 | 479.012 | 372.423 | 559.9 |

Crossing recall 0.717035; F1 0.795644; event recall 0.950000.

## Graviton XNNPACK thread ablation

| Threads | p95 ms | Pipeline FPS | Frozen behavior |
|---:|---:|---:|---|
| 1 | 3.518 | 289.907 | PASS |
| 2 | 2.667 | 384.064 | PASS |
| 4 | 2.150 | 479.012 | PASS |

## Quality limitation

Standard-scenario crossing recall is 0.920244; adverse-weather recall is 0.327778. This simulated present-frame crossing classifier is not a production AEB controller, physical-vehicle validation, or safety certification.

## Profiling

- `eager_t1`: perf stat available (exit 0); fixed-input mean inference 6.622 ms; supported counters: branch-misses, cache-misses, cache-references, context-switches, cycles, instructions, task-clock; unsupported: branches.
- `executorch_t1`: perf stat available (exit 0); fixed-input mean inference 2.602 ms; supported counters: branch-misses, cache-misses, cache-references, context-switches, cycles, instructions, task-clock; unsupported: branches.
- `executorch_t2`: perf stat available (exit 0); fixed-input mean inference 1.993 ms; supported counters: branch-misses, cache-misses, cache-references, context-switches, cycles, instructions, task-clock; unsupported: branches.
- `executorch_t4`: perf stat available (exit 0); fixed-input mean inference 1.779 ms; supported counters: branch-misses, cache-misses, cache-references, context-switches, cycles, instructions, task-clock; unsupported: branches.

The perf counters cover the whole profiling process, including runtime startup, 50 warmups, and 1,000 fixed-input inferences. The workload mean isolates only those 1,000 synchronous inference calls; neither scope is the full video pipeline.

## Experimental deadline counts

| Platform/runtime | 5 ms | 10 ms | 20 ms |
|---|---:|---:|---:|
| M1 eager | 74,277 | 74,277 | 1 |
| M1 XNNPACK | 5 | 2 | 0 |
| Graviton eager | 74,277 | 2 | 0 |
| Graviton XNNPACK | 0 | 0 | 0 |

Counts cover 74,277 latency observations (24,759 frames x three runs). These are experimental decoded-RGB budgets, not automotive safety requirements.

## Cross-hardware numerical drift

M1 and Graviton eager agree on 24,672/24,759 states; the maximum probability delta is 0.235904. Within each platform, eager and selected XNNPACK agree on every state. This report does not describe cross-hardware floating-point scores as identical.

## Reproducibility identity

- Dataset SHA-256: `e06bb17fa809c102e1719d8102984d585fc83c8cf9e74285fe853e8790d63359`
- Split SHA-256: `9f33c362d529862da260eeb7b5a6606d71e0c4d1d24397b9d2fc29e1c247fc26`
- Checkpoint SHA-256: `72d498eabb89781f08f967027cc0b385926bb23669dff4d3d2bb0c610e0b847f`
- Preprocessing SHA-256: `e65a3113cb6a393530e286f93f28ce34d6fd2116298a1cbe78469eb0ea03e00d`
