# Guardian Angel — Technical Attestation

Guardian Angel is the public name of the system benchmarked under the historical name DeadlineAI.
This public layer does not alter or replace the frozen evidence. It authenticates the original
manifest and checksum ledger, then delegates verification to the same complete raw timing and
prediction streams.

## Verified result

| Arm platform | Eager p95 | XNNPACK p95 | p95 speedup |
|---|---:|---:|---:|
| Apple M1 Max (`arm64`) | 11.650425 ms | 2.239875 ms | 5.201373× |
| AWS Graviton4 (`aarch64`) | 8.134052 ms | 2.149505 ms | 3.784151× |

Within each platform, every selected XNNPACK decision matches its eager reference. Cross-hardware
floating-point outputs are not claimed to be identical.

## Frozen technical identity

- Dataset SHA-256: `e06bb17fa809c102e1719d8102984d585fc83c8cf9e74285fe853e8790d63359`
- Split SHA-256: `9f33c362d529862da260eeb7b5a6606d71e0c4d1d24397b9d2fc29e1c247fc26`
- Checkpoint SHA-256: `72d498eabb89781f08f967027cc0b385926bb23669dff4d3d2bb0c610e0b847f`
- Model-state SHA-256: `e04efb02dbd8271342b997447414319d833e6a09fea9577fa1038778003dffb2`
- Preprocessing SHA-256: `e65a3113cb6a393530e286f93f28ce34d6fd2116298a1cbe78469eb0ea03e00d`
- ExecuTorch artifact SHA-256: `7e298540489d4a74b655958436bef6d09b7cee76c8e69f0906f515a911f48fc2`
- Historical benchmark tag: `competition-benchmark-final`
- Historical Python namespace: `deadlineai`

## Claim boundary

Latency covers preprocessing, synchronous inference, and deterministic decision from decoded RGB;
JPEG I/O/decode, startup, conversion, and warmup are excluded. The workload uses simulated CARLA
data and is a crossing-alert perception component—not a complete AEB system, vehicle controller,
physical-vehicle validation, safety certification, or guarantee. Adverse-weather recall remains a
material limitation, and sampled peak RSS increased on both systems.
