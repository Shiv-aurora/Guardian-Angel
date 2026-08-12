# DeadlineAI technical attestation

## Apple M1 Max evidence

`m1-max/platform.json` is normalized from safe fields returned by `system_profiler`, `uname -m`,
`sw_vers`, and both frozen benchmark environments. It records **Apple M1 Max**,
**arm64**, **32 GB**, CPU execution, dependency versions, timestamps, and
thread controls. Serial numbers and hardware UUIDs are excluded.

## AWS Graviton4 evidence

`graviton4/platform.json` binds the preserved `lscpu`, kernel, Amazon Linux environment, sanitized
AWS run report, runtime evidence, and supplemental CloudTrail management-event history. Together
they establish **c8g.xlarge**, **AWS Graviton4**,
**aarch64**, 4 vCPUs, 8192 MiB, and
us-east-1. CloudTrail's raw response remains local and ignored; the public derivative
hashes that original and removes account/user/network/resource identifiers.

## Benchmark identity and hash chain

- dataset `e06bb17fa809c102e1719d8102984d585fc83c8cf9e74285fe853e8790d63359`;
- split `9f33c362d529862da260eeb7b5a6606d71e0c4d1d24397b9d2fc29e1c247fc26`;
- checkpoint `72d498eabb89781f08f967027cc0b385926bb23669dff4d3d2bb0c610e0b847f`;
- model state `e04efb02dbd8271342b997447414319d833e6a09fea9577fa1038778003dffb2`;
- preprocessing `e65a3113cb6a393530e286f93f28ce34d6fd2116298a1cbe78469eb0ea03e00d`;
- ExecuTorch artifact `7e298540489d4a74b655958436bef6d09b7cee76c8e69f0906f515a911f48fc2`.

All four canonical held-out configs carry those identities. The package stores every summary and
complete raw timing/prediction stream; `deadlineai evidence verify` independently reconstructs the
published result and fails closed on any inconsistency.

## Timing boundary

The canonical metric is decoded RGB → preprocessing → synchronous raw-logit inference → sigmoid
and frozen-threshold decision. JPEG I/O/decode, model initialization, export/conversion, warmup,
and evidence serialization are excluded. Decode and observed wall duration remain informational.
Absolute M1-versus-Graviton timing is not a controlled comparison; the controlled claims are M1
eager versus M1 XNNPACK and Graviton eager versus Graviton XNNPACK.

## Quality and limitations

Eager and XNNPACK decisions are identical within each platform. M1 and Graviton eager disagree on
87 of 24,759 frames because FP32 stacks/hardware are not bit-identical; this is disclosed, not
treated as within-platform degradation. Faster INT8 runs were rejected under the validation-frozen
guardrails. Adverse-weather held-out recall remains materially weaker than standard recall. This is
a simulated present-frame crossing-alert benchmark, not an AEB controller, physical-vehicle test,
production-safety system, or safety certification.
