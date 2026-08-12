# Frozen dataset splits

`crossing-v1.json` is generated from the real `crossing-v1` manifest with:

```bash
guardian-angel crossing split
```

The split is deterministic for its recorded seed and operates at the **source-sequence level**.
Every frame from one sequence belongs to exactly one of `train`, `validation`, or `test`; random
frame splitting is prohibited because adjacent frames are highly correlated.

Assignments are stratified only by information available in the acquired source:

- `standard` versus `adverse_weather` root;
- whether the sequence contains at least one current-frame crossing label.

No paired-scenario relationship, exact weather condition, future crossing state, model output,
or test-set performance is inferred or used. The held-out test split must not select model
architecture, preprocessing, checkpoint, threshold, or runtime optimization.

Split JSON is lightweight and tracked. Images, copied split trees, cached tensors, checkpoints,
and benchmark results remain Git-ignored. A rerun with identical inputs is idempotent; a
nonmatching existing split is refused rather than silently replaced.
