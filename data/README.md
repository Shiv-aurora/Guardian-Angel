# Guardian Angel AEB dataset contract

Bulk benchmark imagery is not committed. The frozen `aeb-v1` manifest and derived annotations are
versioned because they can be deterministically reconstructed from the verified upstream archive.
Test fixtures and mocked detector outputs remain software tests only.

## Manifest

Each clip supplies exactly one of `video` or `image_sequence`. The frozen dataset uses ordered JPEG
image sequences:

```json
{
  "schema_version": 1,
  "dataset_name": "aeb-v1",
  "dataset_version": "<externally-supplied-version>",
  "clips": [
    {
      "id": "<clip-id>",
      "image_sequence": "<path-to-source-sequence>",
      "frame_glob": "*.jpg",
      "annotations": "annotations/<annotation-file>",
      "telemetry": "<optional-telemetry-file>"
    }
  ]
}
```

Paths are relative to the manifest. Clip IDs must be unique. Media and annotations are required;
telemetry is optional. Image filenames need unique, contiguous numeric prefixes beginning at zero.

## Annotation contract

Annotations are UTF-8 JSON. Frame entries may be sparse: unannotated frames remain in performance
measurements but are excluded from quality denominators.

```json
{
  "schema_version": 1,
  "clip_id": "<clip-id>",
  "frames": [
    {
      "frame_index": 42,
      "source_crossing_label": 1,
      "source_frame_filename": "42-1.jpg",
      "expected_action": "BRAKE",
      "event_id": "<hazard-event-id>",
      "hazard_start": true,
      "hazard_end": false,
      "hazard_active": true
    }
  ],
  "events": [
    {
      "id": "<hazard-event-id>",
      "start_frame": 42,
      "end_frame": 63,
      "expected_action": "BRAKE"
    }
  ]
}
```

Each frame requires `frame_index` or `timestamp_ms`. `source_crossing_label` preserves the upstream
DVS-PedX label and must be 0 or 1 when present. `person_present`, the
pixel-space `[x_min, y_min, x_max, y_max]` pedestrian box, and expected action may be omitted when
that ground truth is unavailable. Valid actions are only `CLEAR`, `WARN`, and `BRAKE`; legacy action
strings are rejected.

Events require a stable ID and a complete frame or timestamp range. Explicit `events` are preferred.
When omitted, the loader can derive events from consistent frame `event_id` values or paired
`hazard_start`/`hazard_end` transitions. `hazard_active` identifies frames for hazard-specific
deadline metrics. A frame is also hazardous when linked to an event or inside a declared event
range.

The frozen action mapping is: every upstream label-1 frame is `BRAKE`; up to 30 immediately
preceding label-0 frames per contiguous crossing segment are `WARN`; every remaining frame is
`CLEAR`. `BRAKE` wins overlaps. The 30-frame window is a benchmark definition, not an automotive
safety standard.

## Simulated vehicle telemetry contract

Telemetry is optional UTF-8 JSON Lines ordered by `timestamp`. When a shared timebase exists it is
milliseconds from the start of the clip, matching annotation `timestamp_ms` and decoded frame
timestamps.

```json
{"timestamp": 1400.0, "vehicle_speed_mps": 8.5, "distance_m": 12.0, "relative_speed_mps": -1.2}
```

Required fields:

- `timestamp`: nonnegative numeric milliseconds from clip start;
- `vehicle_speed_mps`: nonnegative simulated ego-vehicle speed.

Optional fields:

- `distance_m`: nonnegative simulated pedestrian distance;
- `relative_speed_mps`: signed relative speed;
- additional numeric fields, retained in `extras` for future controlled studies.

The frozen DVS-PedX benchmark has no telemetry because none is supplied upstream. Optional values
may be absent and are never generated or repaired. The benchmark
joins each frame to the latest telemetry sample at or before the frame timestamp. Telemetry does not
imply radar, sensor fusion, collision physics, or production vehicle control.

## Read-only dataset controls

```bash
guardian-angel dataset validate --manifest data/aeb-v1/manifest.json
guardian-angel dataset audit --manifest data/aeb-v1/manifest.json --json
guardian-angel dataset fingerprint --manifest data/aeb-v1/manifest.json --json
```

`validate-dataset` remains a compatibility alias. Validation checks referenced files, every image
decode, frame ordering, JSON structure, identifiers, timestamps when available, telemetry ordering,
event ranges, bounding boxes, and media-relative bounds. It never runs inference or modifies inputs.

Audit reports media and label coverage. Fingerprinting hashes the manifest and every referenced
video, annotation, and telemetry file. The canonical digest is recorded in benchmark evidence.

Validation cannot establish scientific label correctness. Dataset provenance, labeling methods,
licenses, consent/privacy requirements, and redistribution rights require separate review before any
real data is added.
