# Guardian Angel technical figure pack

These paper-style figures are generated exclusively from the frozen machine-readable reports:

- `reports/arm_cross_platform_validation.json`
- `reports/crossing_model_arm_optimization.json`

Each figure is committed as SVG for scalable web/slide use and as a 1920×1080 PNG for Devpost and
video editors. Regenerate them from the repository root with:

```bash
python scripts/generate_paper_figures.py
```

| Figure | Purpose |
|---|---|
| `guardian-angel-system-timing` | Frozen perception pipeline, runtime paths, timing boundary and exclusions |
| `guardian-angel-arm-latency` | Held-out within-platform p95 comparison on M1 Max and Graviton4 |
| `guardian-angel-quality-guardrails` | Validation-only candidate selection, INT8 rejection and weather limitation |

The generator validates the expected candidate set, frozen XNNPACK FP32 winner, decision
preservation, repeated-run population, and latency/speedup arithmetic before rendering.
