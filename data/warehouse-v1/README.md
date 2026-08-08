# `warehouse-v1` external dataset directory

This directory is an empty, versioned contract for benchmark data supplied outside the repository.
It contains no videos, annotations, telemetry, manifest, labels, hazard events, or benchmark results.

Place reviewed source files as follows:

```text
data/warehouse-v1/
├── manifest.json
├── clips/
│   └── <supplied-video-files>
├── annotations/
│   └── <supplied-annotation-files>
└── telemetry/
    └── <supplied-telemetry-files>
```

Real files are ignored by Git until dataset provenance, licensing, and redistribution rights are
reviewed. The READMEs and empty-directory markers remain versioned.

## FORMAT EXAMPLE — not benchmark data

The following uses placeholders only. Do not copy it as if it described a real clip.

```json
{
  "schema_version": 1,
  "dataset_name": "warehouse-v1",
  "dataset_version": "<externally-supplied-version>",
  "clips": [
    {
      "id": "<clip-id>",
      "video": "clips/<video-file>",
      "telemetry": "telemetry/<telemetry-file>",
      "annotations": "annotations/<annotation-file>"
    }
  ]
}
```

The detailed annotation and telemetry schemas are in `data/README.md`. Once files are supplied, run
the read-only checks before any inference:

```bash
deadlineai dataset validate --manifest data/warehouse-v1/manifest.json
deadlineai dataset audit --manifest data/warehouse-v1/manifest.json --json
deadlineai dataset fingerprint --manifest data/warehouse-v1/manifest.json --json
```

Validation and audit do not run the object detector. Fingerprinting never modifies source files.

