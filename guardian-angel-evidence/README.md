# Guardian Angel

**Millisecond pedestrian awareness for EVs**

Guardian Angel is a low-latency pedestrian-crossing perception system for intelligent vehicles,
optimized for Arm CPUs with ExecuTorch/XNNPACK and validated on Apple M1 Max and AWS Graviton4.

| Arm platform | PyTorch eager p95 | ExecuTorch/XNNPACK p95 | Verified speedup |
|---|---:|---:|---:|
| Apple M1 Max (`arm64`) | 11.650 ms | 2.240 ms | **5.201×** |
| AWS Graviton4 (`aarch64`) | 8.134 ms | 2.150 ms | **3.784×** |

This directory is a public branding and navigation layer. It references the byte-preserved
`../evidence` tree produced under the historical project name DeadlineAI. That frozen tree retains
its original manifest, checksums, raw timing files, dataset/split/model/runtime identities, and Git
tag. The rename did not rewrite technical history.

Verify the branded layer and frozen benchmark beneath it:

```bash
guardian-angel evidence verify --quick
guardian-angel evidence verify
```

The stable `deadlineai` command and Python namespace remain available for compatibility. The new
deterministic public archive is `guardian-angel-competition-evidence.tar.gz`; the historical
`deadlineai-competition-evidence.tar.gz` remains unchanged.

Timing covers decoded RGB → preprocessing → synchronous inference → deterministic decision. It
excludes JPEG decode/I/O, startup, conversion, and warmup. The workload uses simulated CARLA data,
is not a complete AEB system or vehicle controller, and is not safety certified. Adverse-weather
recall remains a material limitation.
