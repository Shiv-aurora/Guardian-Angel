# Candidate data sources

This file records upstream provenance for candidate source imagery. It does not
declare a final Guardian Angel benchmark dataset, and the source imagery was not
created by the Guardian Angel project.

## DVS-PedX CARLA sample

- Dataset: DVS-PedX — Dynamic Vision Sensor Pedestrian eXploration Dataset
- Version: v2
- Creators: Mustafa Sakhai and Maciej Wielgosz
- Data collector: Krzysztof Jędrejasz
- Publisher: Zenodo
- Publication date: 2025-09-03
- DOI: [10.5281/zenodo.18226882](https://doi.org/10.5281/zenodo.18226882)
- Zenodo record: <https://zenodo.org/records/18226882>
- License: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
- Acquired: 2026-08-09
- Component inspected: synthetic CARLA RGB sample only

Suggested citation:

> Sakhai, M., & Wielgosz, M. (2025). DVS-PedX: Dynamic Vision Sensor
> Pedestrian eXploration Dataset (v2) [Data set]. Zenodo.
> https://doi.org/10.5281/zenodo.18226882

The CC BY 4.0 license applies to the upstream dataset. Guardian Angel's MIT license
does not relicense the DVS-PedX files, and users of the source data remain
responsible for the upstream attribution and license terms.

### Acquired files and integrity

Only these two files were downloaded, both from the official Zenodo record API:

| File | Bytes | Zenodo API MD5 | SHA-256 |
| --- | ---: | --- | --- |
| `DVS_PedX_CARLA_SAMPLE.tar.xz` | 178,755,812 | `427910884e7ff6a60dcb8e63b5ff4cf1` | `73cfaf568b960f08936a925e86251e61072269cba39c347972a4e108b807be12` |
| `DVS_PedX_CARLA_SAMPLE.tar.xz.sha256` | 95 | `88a135344b364912532c9d885fc0b4eb` | Not supplied by Zenodo |

The supplied checksum file contains:

```text
73cfaf568b960f08936a925e86251e61072269cba39c347972a4e108b807be12  DVS_PedX_CARLA_SAMPLE.tar.xz
```

Verification with `shasum -a 256 -c` returned `OK`. An independent SHA-256
calculation produced the same digest, and an independent MD5 calculation
matched the archive checksum exposed by the Zenodo API.

The downloaded archive is preserved without modification under the Git-ignored
`data/source/dvs-pedx/downloads/` staging directory. Only these archive paths
were selectively extracted for inspection:

- `Sample_Carla_simulator/frames_dataset_rgb/`
- `Sample_Carla_simulator/frames_dataset_weather_rgb/`

The archive's DVS directories were not extracted. No JAAD archive was
downloaded or extracted.

### Scope and limitations

The sample supplies six RGB sequences and 4,083 frames; only three sequences contain positive
crossing labels. The project subsequently froze all six as `aeb-v1@1.0.0`, explicitly accepting a
smaller benchmark than the earlier 10–20-sequence target. The sample has no sidecar
metadata establishing frame rate, temporal spacing, or named weather and
lighting parameters. The full CARLA archive was therefore not downloaded; a
full-archive acquisition decision remains separate from this milestone.

See [`source_inventory.json`](source_inventory.json) for the machine-readable
per-sequence inventory. No final `aeb-v1` manifest, Guardian Angel action labels,
bounding boxes, or telemetry were created during this acquisition.
