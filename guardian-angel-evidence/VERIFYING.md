# Verify Guardian Angel evidence

The public layer authenticates and delegates to the frozen DeadlineAI-era evidence tree. Quick mode
rehashes the public layer and every frozen public artifact, reconstructs metrics from compressed raw
streams, checks quality and decision agreement, and validates both Arm platform attestations:

```bash
pip install -e .
guardian-angel evidence verify --quick
```

Full mode additionally rehashes the locally held source dataset, checkpoint, runtime artifact, and
the frozen benchmark Git tag:

```bash
guardian-angel evidence verify
```

The compatibility command remains valid:

```bash
deadlineai evidence verify --quick
```
