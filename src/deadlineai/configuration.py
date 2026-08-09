"""Strict TOML loading for reproducible benchmark configurations."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from deadlineai.benchmark import BenchmarkConfig
from deadlineai.decision import NormalizedRegion


class ConfigurationError(ValueError):
    """Raised when a benchmark TOML file is incomplete or malformed."""


def _table(data: dict[str, Any], name: str) -> dict[str, Any]:
    value = data.get(name)
    if not isinstance(value, dict):
        raise ConfigurationError(f"configuration needs a [{name}] table")
    return value


def _string(table: dict[str, Any], key: str, *, context: str) -> str:
    value = table.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{context}.{key} must be a nonempty string")
    return value


def _optional_string(table: dict[str, Any], key: str, *, context: str) -> str | None:
    value = table.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{context}.{key} must be a nonempty string when provided")
    return value


def _integer(table: dict[str, Any], key: str, *, context: str) -> int:
    value = table.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigurationError(f"{context}.{key} must be an integer")
    return value


def _number(table: dict[str, Any], key: str, *, context: str) -> float:
    value = table.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigurationError(f"{context}.{key} must be numeric")
    return float(value)


def _number_tuple(table: dict[str, Any], key: str, *, context: str) -> tuple[float, ...]:
    value = table.get(key)
    if (
        not isinstance(value, list)
        or not value
        or any(isinstance(item, bool) or not isinstance(item, int | float) for item in value)
    ):
        raise ConfigurationError(f"{context}.{key} must contain one or more numeric values")
    return tuple(float(item) for item in value)


def _region(table: dict[str, Any], key: str) -> NormalizedRegion:
    value = table.get(key)
    if (
        not isinstance(value, list)
        or len(value) != 4
        or any(isinstance(item, bool) or not isinstance(item, int | float) for item in value)
    ):
        raise ConfigurationError(f"decision.{key} must contain four numeric coordinates")
    try:
        return NormalizedRegion(*(float(item) for item in value))
    except ValueError as exc:
        raise ConfigurationError(f"decision.{key}: {exc}") from exc


def load_benchmark_config(
    path: str | Path,
    *,
    manifest: str | Path,
    output: str | Path | None = None,
) -> BenchmarkConfig:
    source_path = Path(path).expanduser().resolve()
    try:
        with source_path.open("rb") as source:
            data = tomllib.load(source)
    except FileNotFoundError as exc:
        raise ConfigurationError(f"configuration file does not exist: {source_path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigurationError(f"invalid TOML in {source_path}: {exc}") from exc

    experiment = _table(data, "experiment")
    benchmark = _table(data, "benchmark")
    detector = _table(data, "detector")
    decision = _table(data, "decision")
    artifact = _optional_string(detector, "artifact", context="detector")
    return BenchmarkConfig(
        manifest=Path(manifest),
        output=Path(output) if output is not None else None,
        config_path=source_path,
        experiment=_string(experiment, "name", context="experiment"),
        optimization_stage=_integer(experiment, "optimization_stage", context="experiment"),
        backend=_string(benchmark, "backend", context="benchmark"),
        device=_string(benchmark, "device", context="benchmark"),
        precision=_string(benchmark, "precision", context="benchmark"),
        deadline_ms=_number(benchmark, "deadline_ms", context="benchmark"),
        report_deadlines_ms=_number_tuple(benchmark, "report_deadlines_ms", context="benchmark"),
        warmup=_integer(benchmark, "warmup", context="benchmark"),
        runs=_integer(benchmark, "runs", context="benchmark"),
        seed=_integer(benchmark, "seed", context="benchmark"),
        cpu_threads=_integer(benchmark, "cpu_threads", context="benchmark"),
        interop_threads=_integer(benchmark, "interop_threads", context="benchmark"),
        preprocess_mode=_string(benchmark, "preprocess_mode", context="benchmark"),
        execution_mode=_string(benchmark, "execution_mode", context="benchmark"),
        model_artifact=(source_path.parent.parent / artifact).resolve() if artifact else None,
        model_name=_string(detector, "model", context="detector"),
        weights_id=_string(detector, "weights", context="detector"),
        confidence_threshold=_number(detector, "confidence_threshold", context="detector"),
        iou_threshold=_number(detector, "iou_threshold", context="detector"),
        warning_region=_region(decision, "warning_region"),
        critical_region=_region(decision, "critical_region"),
    )
