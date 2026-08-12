# Verifying DeadlineAI evidence

## Fast, self-contained verification

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
deadlineai evidence verify --quick
```

Quick mode verifies every SHA-256, both Arm platform records, all seven compressed raw streams,
stage/percentile/throughput/deadline recomputation, TEST and validation quality, within-platform
decision identity, the documented 87 cross-hardware eager disagreements, published report values,
and the rejection of faster INT8 candidates. It makes no AWS call and works after EC2 teardown.

## Full author-workspace verification

```bash
deadlineai evidence verify
```

Full mode performs everything above, then rehashes all 163,614 source frames plus manifest/split
(3.76 GB), the local checkpoint, the exact `.pte`, and the frozen Git tag. Dataset imagery,
checkpoint, and runtime artifact are deliberately not redistributed in the public archive.

## Direct checksum verification

```bash
(cd evidence && shasum -a 256 -c SHA256SUMS)
```

The raw `.jsonl.gz` files are lossless deterministic gzip containers. `manifest.json` records both
the public compressed SHA-256 and the SHA-256 of the original uncompressed JSONL, so decompression
can be checked against the preserved source identity.
