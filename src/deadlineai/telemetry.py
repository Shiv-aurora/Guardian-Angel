"""Timestamped simulated vehicle telemetry parsing and lookup."""

from __future__ import annotations

import bisect
import json
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

from deadlineai.dataset import DatasetError


@dataclass(frozen=True, slots=True)
class TelemetrySample:
    timestamp: float
    vehicle_speed_mps: float
    distance_m: float | None
    relative_speed_mps: float | None
    extras: dict[str, float]


@dataclass(frozen=True, slots=True)
class TelemetrySeries:
    samples: tuple[TelemetrySample, ...]

    def at_or_before(self, timestamp: float) -> TelemetrySample | None:
        if not self.samples:
            return None
        index = (
            bisect.bisect_right(self.samples, timestamp, key=lambda sample: sample.timestamp)
            - 1
        )
        return self.samples[index] if index >= 0 else None


def _number(value: Any, *, field: str, line_number: int) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise DatasetError(f"telemetry line {line_number}: {field} must be numeric")
    result = float(value)
    if field in {"timestamp", "vehicle_speed_mps", "distance_m"} and result < 0:
        raise DatasetError(f"telemetry line {line_number}: {field} must be nonnegative")
    return result


def load_telemetry(path: str | Path) -> TelemetrySeries:
    source_path = Path(path).expanduser().resolve()
    try:
        lines = source_path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError as exc:
        raise DatasetError(f"required file does not exist: {source_path}") from exc

    samples: list[TelemetrySample] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"invalid telemetry JSON at line {line_number}: {exc}") from exc
        if not isinstance(raw, dict):
            raise DatasetError(f"telemetry line {line_number}: expected an object")
        timestamp = _number(raw.get("timestamp"), field="timestamp", line_number=line_number)
        speed = _number(
            raw.get("vehicle_speed_mps"),
            field="vehicle_speed_mps",
            line_number=line_number,
        )
        distance = (
            _number(raw["distance_m"], field="distance_m", line_number=line_number)
            if raw.get("distance_m") is not None
            else None
        )
        relative_speed = (
            _number(
                raw["relative_speed_mps"],
                field="relative_speed_mps",
                line_number=line_number,
            )
            if raw.get("relative_speed_mps") is not None
            else None
        )
        extras: dict[str, float] = {}
        for key, value in raw.items():
            if key in {
                "timestamp",
                "vehicle_speed_mps",
                "distance_m",
                "relative_speed_mps",
            }:
                continue
            extras[key] = _number(value, field=key, line_number=line_number)
        samples.append(TelemetrySample(timestamp, speed, distance, relative_speed, extras))

    if any(current.timestamp < previous.timestamp for previous, current in pairwise(samples)):
        raise DatasetError("telemetry samples must be ordered by timestamp")
    return TelemetrySeries(tuple(samples))
