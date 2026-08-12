# crossing-v1 source provenance

## Primary dataset

- Dataset: DVS-PedX: Dynamic Vision Sensor Pedestrian eXploration Dataset
- Version-specific DOI: [10.5281/zenodo.18226882](https://doi.org/10.5281/zenodo.18226882)
- Data descriptor: [Scientific Data 13, 614 (2026)](https://doi.org/10.1038/s41597-026-06969-y)
- Data license reported by Zenodo: CC BY 4.0

The Guardian Angel MIT license does not relicense DVS-PedX, its RGB images, or any third-party model
weights.

## Frozen acquisition identity

| Field | Value |
|---|---|
| Archive | `DVS_PedX_CARLA_FULL.tar.xz` |
| Official bytes | `9,024,759,492` |
| SHA-256 | `c94f291d88a4dce058e0319ac2cdb497aec2f5d7042b04217072be3ad89df805` |
| MD5 | `a97a58fb1d87aa82cb81c69da6c5e777` |
| Direct Zenodo endpoint | `https://zenodo.org/api/records/18226882/files/DVS_PedX_CARLA_FULL.tar.xz/content` |

The archive and extracted images remain Git-ignored. The preparation command never downloads
data; it consumes the archive already placed at
`data/source/dvs-pedx/downloads/DVS_PedX_CARLA_FULL.tar.xz`.

## Semantics and organization

The official filename contract is `<frame-index>-<label>.jpg`, where `0` means no pedestrian is
actively crossing in that frame and `1` means at least one pedestrian is actively crossing.
Labels describe the current frame. They are not braking commands or future-intention labels.

Guardian Angel preserves the two acquired RGB roots as authoritative coarse categories:

| Archive root | Guardian Angel category |
|---|---|
| `dataset_rgb` | `standard` |
| `dataset_weather_rgb` | `adverse_weather` |

Exact rain/fog/lighting settings are not inferred from sequence identifiers. Stored files were
verified to decode at 400×150; Guardian Angel records that observed resolution rather than treating
the paper's simulator camera configuration as the stored JPEG resolution.

The verified archive inventory contains 198 sequences—117 `standard` and 81
`adverse_weather`—but 163,614 RGB frames rather than the descriptor's summarized 178,200. The
14,586-frame difference is retained as an explicit provenance discrepancy. No missing frames are
fabricated and no existing frames are duplicated or silently repaired.

The descriptor explicitly states that CARLA RGB was recorded at 30 Hz. Guardian Angel labels this
as a nominal published timebase. It does not claim source JPEG timestamps that are absent from
the filenames.
