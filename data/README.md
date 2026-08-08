# DeadlineAI dataset contract

No benchmark data is included in this repository. Do not treat test fixtures or mocked detector
outputs as benchmark evidence.

## Manifest

Create `data/manifest.json` (or pass another path to `--manifest`):

```json
{
  "schema_version": 1,
  "dataset_name": "warehouse-v1",
  "dataset_version": "1.0.0",
  "clips": [
    {
      "id": "clip_001",
      "video": "clips/clip_001.mp4",
      "telemetry": "telemetry/clip_001.jsonl",
      "annotations": "annotations/clip_001.json"
    }
  ]
}
```

Paths are resolved relative to the manifest. Clip IDs must be unique. `telemetry` may be omitted;
`video` and `annotations` are required.

## Annotations

Annotations are JSON. Frame entries may be sparse; omitted frames are evaluated for performance but
are excluded from quality denominators.

```json
{
  "schema_version": 1,
  "clip_id": "clip_001",
  "frames": [
    {
      "frame_index": 42,
      "timestamp_ms": 1400.0,
      "person_present": true,
      "expected_action": "STOP",
      "ground_truth_bbox_xyxy": [120.0, 80.0, 210.0, 300.0],
      "hazard_start": true,
      "hazard_end": false,
      "hazard_active": true,
      "event_id": "event_001"
    }
  ],
  "events": [
    {
      "id": "event_001",
      "start_frame": 42,
      "end_frame": 63,
      "start_timestamp_ms": 1400.0,
      "end_timestamp_ms": 2100.0,
      "expected_action": "STOP"
    }
  ]
}
```

Each frame needs `frame_index` or `timestamp_ms`; providing both is recommended. Valid actions are
`GO`, `SLOW`, and `STOP`. Bounding boxes use pixel-space `[x_min, y_min, x_max, y_max]` coordinates.
Events need a stable ID and at least a start/end frame range or start/end timestamp range.

`hazard_start` and `hazard_end` mark transitions. `hazard_active` explicitly identifies frames for
hazard-specific deadline metrics. A frame is also considered hazardous when it has an `event_id` or
belongs to a declared event range.

## Telemetry

Telemetry is UTF-8 JSON Lines, ordered by timestamp. Every nonblank line is one sample:

```json
{"timestamp_ms": 1400.0, "robot_speed_mps": 0.75, "distance_m": 2.1}
```

`timestamp_ms` is required and must be nonnegative. `robot_speed_mps` is required. Optional
proximity/distance values are accepted as numeric fields in `extras`. The benchmark associates each
video frame with the latest telemetry sample at or before the frame timestamp.

## Validation

```bash
deadlineai validate-dataset --manifest data/manifest.json
```

Validation checks structure and referenced files. It does not assert that labels are scientifically
correct; dataset provenance and labeling methodology must be documented separately.

