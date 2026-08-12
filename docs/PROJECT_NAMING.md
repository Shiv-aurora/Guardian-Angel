# Guardian Angel project naming

## Public identity

- Product: **Guardian Angel**
- Tagline: **Millisecond pedestrian awareness for EVs**
- Technical description: Guardian Angel is a low-latency pedestrian-crossing perception system for
  intelligent vehicles, optimized for Arm CPUs with ExecuTorch/XNNPACK and validated on Apple M1
  Max and AWS Graviton4.

## Project history

The system was developed and benchmarked under the working name DeadlineAI. After the technical
benchmark was frozen, the public project was renamed Guardian Angel. Historical evidence, hashes,
Python namespaces, and frozen Git tags retain the original internal identifier where changing them
would compromise provenance or backwards compatibility.

## Rename audit

Judge-facing README, submission materials, report titles, demo UI, CLI help, package metadata, and
the public evidence landing page use Guardian Angel. The following identifiers intentionally remain:

- `deadlineai` Python package, imports, distribution name, module invocation, logger/environment
  keys, and the `deadlineai` compatibility CLI;
- `deadlineai-*` machine-readable schemas, hash domain separators, receipt directories, and frozen
  config fields whose renaming would change identities or break tools;
- DeadlineAI names inside `evidence/`, the historical evidence archive, AWS/CloudTrail tags, and
  frozen Git objects created before the public rename; and
- historical discussion when explicitly labeled as provenance.

The new `guardian-angel-evidence/` layer records and verifies its relationship to the unchanged
historical tree rather than silently rehashing benchmark history.
