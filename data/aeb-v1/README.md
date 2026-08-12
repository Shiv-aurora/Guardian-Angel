# `aeb-v1` external dataset directory

This directory contains the frozen lightweight `aeb-v1@1.0.0` definition. Bulk DVS-PedX JPEGs
remain in the Git-ignored source staging directory and are referenced by the manifest; no source
frames are copied or modified.

Versioned and local-only content is separated as follows:

```text
data/aeb-v1/
├── SOURCES.md
├── source_inventory.json
├── manifest.json                 # versioned
├── annotations/*.json            # versioned deterministic derivations
├── clips/                         # remains empty
├── annotations/
│   └── <supplied-pedestrian-and-action-label-files>
└── telemetry/
    └── <optional-simulated-vehicle-telemetry-files>
```

The manifest selects all six sequences in the acquired CARLA sample. `source_inventory.json`
retains the acquisition-time inventory; `SOURCES.md` records attribution and integrity.

Rebuild the final metadata without transcoding or inference:

```bash
guardian-angel dataset prepare-aeb-v1 \
  --archive data/source/dvs-pedx/downloads/DVS_PedX_CARLA_SAMPLE.tar.xz \
  --extraction-root data/source/dvs-pedx/extracted \
  --output data/aeb-v1
```

The manifest and detailed annotation/telemetry schemas are documented in `data/README.md`. Once real
files are supplied, run all read-only gates before constructing the detector:

```bash
guardian-angel dataset validate --manifest data/aeb-v1/manifest.json
guardian-angel dataset audit --manifest data/aeb-v1/manifest.json --json
guardian-angel dataset fingerprint --manifest data/aeb-v1/manifest.json --json
```

Validation and audit do not run inference. Fingerprinting never modifies source files. This
The canonical fingerprint is
`fce0c8e1875655cc824017c06b5b60cdf4b5e65d8e364ab252a418d911478344`.
