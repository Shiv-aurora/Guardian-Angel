# `aeb-v1` external dataset directory

This is an empty versioned placement contract for externally supplied simulated AEB benchmark data.
It contains no videos, annotations, telemetry, manifest, labels, hazard events, or measurements.

After provenance, licensing, privacy, and redistribution review, externally supplied files belong in:

```text
data/aeb-v1/
├── manifest.json
├── clips/
│   └── <supplied-forward-camera-video-files>
├── annotations/
│   └── <supplied-pedestrian-and-action-label-files>
└── telemetry/
    └── <optional-simulated-vehicle-telemetry-files>
```

Real inputs are ignored by Git; only this README and empty-directory markers are versioned.

The manifest and detailed annotation/telemetry schemas are documented in `data/README.md`. Once real
files are supplied, run all read-only gates before constructing the detector:

```bash
deadlineai dataset validate --manifest data/aeb-v1/manifest.json
deadlineai dataset audit --manifest data/aeb-v1/manifest.json --json
deadlineai dataset fingerprint --manifest data/aeb-v1/manifest.json --json
```

Validation and audit do not run inference. Fingerprinting never modifies source files. This
directory must not be populated with generated or unreviewed data during the scenario-refactor phase.
