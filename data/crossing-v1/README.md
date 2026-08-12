# crossing-v1

`crossing-v1` is Guardian Angel's task-aligned manifest for the full synthetic CARLA RGB
component of DVS-PedX. It supports present-frame pedestrian-crossing classification:

- source label `0` → `CLEAR` / not crossing in the current frame;
- source label `1` → `CROSSING_ALERT` / at least one pedestrian actively crossing in the
  current frame.

The dataset does **not** label emergency braking, collision risk, or a production vehicle
control action. Guardian Angel does not construct `WARN` frames or use future labels for this task.

## Local layout

Bulk source data is local-only and Git-ignored:

```text
data/source/dvs-pedx/
├── downloads/
│   └── DVS_PedX_CARLA_FULL.tar.xz
└── full-extracted/
    └── DVS_PedX_CARLA_FULL/
        ├── dataset_rgb/                  # standard
        │   └── <sequence-id>/
        │       └── <frame-index>-<0|1>.jpg
        └── dataset_weather_rgb/          # adverse_weather
            └── <sequence-id>/
                └── <frame-index>-<0|1>.jpg
```

The acquired JPEG files decode at **400×150**. This is the measured stored resolution of the
full archive, distinct from upstream descriptions of the simulator camera configuration.
The verified local inventory contains 198 sequences (117 standard and 81 adverse-weather) and
163,614 frames. The sequence/category counts match the descriptor, while the frame count is
14,586 below its published 178,200-frame summary. Guardian Angel preserves and reports this source
discrepancy; it does not synthesize or duplicate frames to make the totals agree.

Only the lightweight files below are eligible for source control:

```text
data/crossing-v1/
├── README.md
├── SOURCES.md
├── manifest.json          # generated only from the verified real archive
├── audit.json             # optional generated composition evidence
└── fingerprint.json       # optional generated SHA-256 evidence
```

This repository deliberately contains no placeholder or fabricated manifest. Run preparation
only after acquiring the official archive:

```bash
guardian-angel crossing prepare
guardian-angel crossing split
guardian-angel crossing validate --decode-images
guardian-angel crossing audit --json
guardian-angel crossing fingerprint --json
```

`prepare` verifies both the frozen size and digests, extracts only RGB JPEG frame bytes, and
refuses to overwrite differing local files by default. `split` assigns whole sequences—never
individual frames—to train, validation, and test.

## Timing

The DVS-PedX data descriptor states that the CARLA RGB camera recorded at a nominal 30 Hz.
Guardian Angel therefore records `nominal_fps = 30.0`, corresponding to approximately
33.333 ms per RGB frame. This is a derived nominal timebase, not a fabricated per-frame sensor
timestamp. The paper's rounded 33 ms DVS accumulation window is not substituted for the RGB
frame period.

See [SOURCES.md](SOURCES.md) for immutable source identity and licensing notes. The canonical
split contract is documented in [`splits/README.md`](../../splits/README.md).
