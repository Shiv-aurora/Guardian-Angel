"""Serialization of raw and aggregate benchmark evidence."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")


def flatten_mapping(value: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    for key, item in value.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(item, Mapping):
            flattened.update(flatten_mapping(item, full_key))
        elif isinstance(item, list | tuple):
            flattened[full_key] = json.dumps(item, separators=(",", ":"))
        else:
            flattened[full_key] = item
    return flattened


def write_summary_csv(path: Path, summary: Mapping[str, Any]) -> None:
    flattened = flatten_mapping(summary)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["metric", "value"])
        for key in sorted(flattened):
            value = flattened[key]
            writer.writerow([key, "" if value is None else value])


class EvidenceWriter:
    """Create a self-contained run directory without overwriting prior evidence."""

    def __init__(self, output_directory: str | Path) -> None:
        self.output_directory = Path(output_directory).expanduser().resolve()
        if self.output_directory.exists() and any(self.output_directory.iterdir()):
            raise FileExistsError(
                f"output directory is not empty; refusing to overwrite evidence: "
                f"{self.output_directory}"
            )
        self.output_directory.mkdir(parents=True, exist_ok=True)

    def write(
        self,
        *,
        config: Mapping[str, Any],
        environment: Mapping[str, Any],
        frame_records: Iterable[Mapping[str, Any]],
        event_records: Iterable[Mapping[str, Any]],
        summary: Mapping[str, Any],
    ) -> None:
        write_json(self.output_directory / "config.json", config)
        write_json(self.output_directory / "environment.json", environment)
        write_jsonl(self.output_directory / "raw_frames.jsonl", frame_records)
        write_jsonl(self.output_directory / "events.jsonl", event_records)
        write_json(self.output_directory / "summary.json", summary)
        write_summary_csv(self.output_directory / "summary.csv", summary)
