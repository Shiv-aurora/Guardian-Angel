# DeadlineAI AEB dataset contract

No benchmark data is included in this repository. Test fixtures and mocked detector outputs are
software tests only and must never be described as benchmark evidence.

## Manifest

The externally supplied dataset will use `data/aeb-v1/manifest.json`. This is a format example with
placeholders, not a manifest or a claim that any clip exists:

```json
{
  "schema_version": 1,
  "dataset_name": "aeb-v1",
  "dataset_version": "<externally-supplied-version>",
  "clips": [
    {
      "id": "<clip-id>",
      "video": "clips/<video-file>",
      "annotations": "annotations/<annotation-file>",
      "telemetry": "telemetry/<telemetry-file>"
    }
  ]
}
```

Paths are relative to the manifest. Clip IDs must be unique. Video and annotations are required;
telemetry is optional.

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
      "timestamp_ms": 1400.0,
      "person_present": true,
      "ground_truth_bbox_xyxy": [120.0, 80.0, 210.0, 300.0],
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
      "start_timestamp_ms": 1400.0,
      "end_timestamp_ms": 2100.0,
      "expected_action": "BRAKE"
    }
  ]
}
```

Each frame requires `frame_index` or `timestamp_ms`; both are recommended. `person_present`, the
pixel-space `[x_min, y_min, x_max, y_max]` pedestrian box, and expected action may be omitted when
that ground truth is unavailable. Valid actions are only `CLEAR`, `WARN`, and `BRAKE`; legacy action
strings are rejected.

Events require a stable ID and a complete frame or timestamp range. Explicit `events` are preferred.
When omitted, the loader can derive events from consistent frame `event_id` values or paired
`hazard_start`/`hazard_end` transitions. `hazard_active` identifies frames for hazard-specific
deadline metrics. A frame is also hazardous when linked to an event or inside a declared event
range.

## Simulated vehicle telemetry contract

Telemetry is optional UTF-8 JSON Lines ordered by `timestamp`. The current shared timebase is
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

Optional values may be absent on any sample and are never generated or repaired. The benchmark
joins each frame to the latest telemetry sample at or before the frame timestamp. Telemetry does not
imply radar, sensor fusion, collision physics, or production vehicle control.

## Read-only dataset controls

```bash
deadlineai dataset validate --manifest data/aeb-v1/manifest.json
deadlineai dataset audit --manifest data/aeb-v1/manifest.json --json
deadlineai dataset fingerprint --manifest data/aeb-v1/manifest.json --json
```

`validate-dataset` remains a compatibility alias for structural validation. Validation checks
referenced files, JSON structure, identifiers, timestamps, telemetry ordering, event ranges,
bounding boxes, video metadata, and video-relative bounds. It never runs inference or modifies
inputs.

Audit reports media and label coverage. Fingerprinting hashes the manifest and every referenced
video, annotation, and telemetry file. The canonical digest is recorded in benchmark evidence.

Validation cannot establish scientific label correctness. Dataset provenance, labeling methods,
licenses, consent/privacy requirements, and redistribution rights require separate review before any
real data is added.
