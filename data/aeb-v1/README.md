# `aeb-v1` external dataset directory

This is an empty versioned placement contract for externally supplied simulated AEB benchmark data.
It contains source provenance and candidate-source inventory metadata, but no final benchmark videos,
annotations, telemetry, manifest, DeadlineAI labels, hazard events, or measurements.

After provenance, licensing, privacy, and redistribution review, externally supplied files belong in:

```text
data/aeb-v1/
├── SOURCES.md
├── source_inventory.json
├── manifest.json
├── clips/
│   └── <supplied-forward-camera-video-files>
├── annotations/
│   └── <supplied-pedestrian-and-action-label-files>
└── telemetry/
    └── <optional-simulated-vehicle-telemetry-files>
```

Real inputs are ignored by Git. Only documentation, candidate-source inventory metadata, and
empty-directory markers are versioned. `source_inventory.json` describes upstream candidates; it is
not an `aeb-v1` manifest or a declaration that those sequences were selected.

The manifest and detailed annotation/telemetry schemas are documented in `data/README.md`. Once real
files are supplied, run all read-only gates before constructing the detector:

```bash
deadlineai dataset validate --manifest data/aeb-v1/manifest.json
deadlineai dataset audit --manifest data/aeb-v1/manifest.json --json
deadlineai dataset fingerprint --manifest data/aeb-v1/manifest.json --json
```

Validation and audit do not run inference. Fingerprinting never modifies source files. This
directory must not be populated with generated or unreviewed data before the final benchmark
selection protocol is agreed.
