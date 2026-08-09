"""Machine-readable benchmark environment metadata."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _command_output(command: list[str], *, cwd: Path | None = None) -> str | None:
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = completed.stdout.strip()
    return value or None


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_metadata(repository: Path) -> dict[str, Any]:
    commit = _command_output(["git", "rev-parse", "HEAD"], cwd=repository)
    status = _command_output(["git", "status", "--porcelain"], cwd=repository)
    return {
        "commit": commit,
        "dirty": bool(status) if commit is not None else None,
    }


def _cpu_description() -> str | None:
    if sys.platform == "darwin":
        return _command_output(["sysctl", "-n", "machdep.cpu.brand_string"]) or _command_output(
            ["sysctl", "-n", "hw.model"]
        )
    return platform.processor() or None


def _integer_command(command: list[str]) -> int | None:
    value = _command_output(command)
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def collect_environment(
    *,
    repository: str | Path | None = None,
    backend: str | None = None,
    model_name: str | None = None,
    weights_id: str | None = None,
    cpu_threads: int | None = None,
    interop_threads: int | None = None,
    preprocess_mode: str | None = None,
    execution_mode: str | None = None,
    experiment: str | None = None,
    optimization_stage: int | None = None,
    device: str | None = None,
    precision: str | None = None,
    dataset_fingerprint_sha256: str | None = None,
) -> dict[str, Any]:
    repository_path = Path(repository or Path.cwd()).resolve()
    return {
        "schema_version": 1,
        "collected_at_utc": datetime.now(UTC).isoformat(),
        "git": _git_metadata(repository_path),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "operating_system": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "macos_version": platform.mac_ver()[0] or None,
        },
        "machine": {
            "architecture": platform.machine(),
            "processor": platform.processor() or None,
            "cpu_description": _cpu_description(),
            "logical_cpu_count": os.cpu_count(),
            "physical_cpu_count": (
                _integer_command(["sysctl", "-n", "hw.physicalcpu"])
                if sys.platform == "darwin"
                else None
            ),
            "performance_core_count": (
                _integer_command(["sysctl", "-n", "hw.perflevel0.physicalcpu"])
                if sys.platform == "darwin"
                else None
            ),
            "efficiency_core_count": (
                _integer_command(["sysctl", "-n", "hw.perflevel1.physicalcpu"])
                if sys.platform == "darwin"
                else None
            ),
        },
        "dependencies": {
            "torch": _package_version("torch"),
            "torchvision": _package_version("torchvision"),
            "numpy": _package_version("numpy"),
            "opencv_python_headless": _package_version("opencv-python-headless"),
            "psutil": _package_version("psutil"),
            "onnx": _package_version("onnx"),
            "onnxruntime": _package_version("onnxruntime"),
            "deadlineai": _package_version("deadlineai"),
        },
        "benchmark_runtime": {
            "experiment": experiment,
            "optimization_stage": optimization_stage,
            "backend": backend,
            "device": device,
            "precision": precision,
            "model_name": model_name,
            "weights_id": weights_id,
            "cpu_threads": cpu_threads,
            "interop_threads": interop_threads,
            "preprocess_mode": preprocess_mode,
            "execution_mode": execution_mode,
            "dataset_fingerprint_sha256": dataset_fingerprint_sha256,
        },
        "power_and_thermal": {
            "power_source": (
                _command_output(["pmset", "-g", "batt"]) if sys.platform == "darwin" else None
            ),
            "thermal_state": (
                _command_output(["pmset", "-g", "therm"]) if sys.platform == "darwin" else None
            ),
            "settings_modified": False,
        },
    }
