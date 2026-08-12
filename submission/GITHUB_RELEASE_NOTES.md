# Guardian Angel competition evidence release

**Millisecond pedestrian awareness for EVs**

This release packages the frozen `competition-benchmark-final` evidence for independent review.

## Verified result

- Apple M1 Max arm64: **5.201×** p95 speedup.
- AWS Graviton4 c8g.xlarge aarch64: **3.784×** p95 speedup.
- Within-platform eager/XNNPACK decisions are identical.
- Two faster INT8 candidates are preserved and rejected by frozen quality guardrails.

Attach `guardian-angel-competition-evidence.tar.gz` and its `.sha256` file to the GitHub release.
This public layer includes and authenticates the unchanged frozen DeadlineAI-era evidence tree;
the historical archive remains byte-for-byte unchanged. Judges can run
`guardian-angel evidence verify --quick` with no AWS access or source dataset. The archive excludes
source imagery, model weights, credentials, private keys, account/user identity, and local paths.
