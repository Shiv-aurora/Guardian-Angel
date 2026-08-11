"""Backend-neutral runtime contract for crossing classification."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class RGBPreprocessor(Protocol):
    """Shared decoded-RGB preprocessing callable.

    Implementations must return one normalized FP32 image in CHW or NCHW layout. Runtime
    adapters may make it contiguous and add a batch dimension, but must not otherwise change
    preprocessing semantics.
    """

    def __call__(self, frame: np.ndarray) -> Any:
        """Transform one decoded uint8 RGB frame into a model input."""


@dataclass(frozen=True, slots=True)
class RuntimeMetadata:
    """Reproducibility metadata captured while a runtime is initialized."""

    backend: str
    execution_mode: str
    model_name: str
    device: str
    precision: str
    cpu_threads: int
    interop_threads: int
    startup_ns: int
    conversion_ns: int
    artifact_path: str | None
    artifact_sha256: str | None
    artifact_size_bytes: int | None

    def __post_init__(self) -> None:
        if self.cpu_threads < 1 or self.interop_threads < 1:
            raise ValueError("runtime thread counts must be positive")
        if self.startup_ns < 0 or self.conversion_ns < 0:
            raise ValueError("runtime startup timings cannot be negative")
        if self.artifact_size_bytes is not None and self.artifact_size_bytes < 0:
            raise ValueError("runtime artifact size cannot be negative")

    def to_dict(self) -> dict[str, str | int | None]:
        """Return a JSON-serializable representation."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class LogitConsistency:
    """Numerical comparison between a reference and runtime scalar logit."""

    reference_logit: float
    candidate_logit: float
    absolute_error: float
    relative_error: float
    atol: float
    rtol: float
    consistent: bool


def compare_logits(
    reference_logit: float,
    candidate_logit: float,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> LogitConsistency:
    """Compare two finite scalar logits using explicit absolute and relative tolerances."""
    if atol < 0.0 or rtol < 0.0:
        raise ValueError("numeric consistency tolerances cannot be negative")
    if not np.isfinite(reference_logit) or not np.isfinite(candidate_logit):
        raise ValueError("numeric consistency requires finite logits")

    absolute_error = abs(float(candidate_logit) - float(reference_logit))
    scale = max(abs(float(reference_logit)), abs(float(candidate_logit)))
    relative_error = absolute_error / scale if scale else 0.0
    consistent = absolute_error <= atol + rtol * abs(float(reference_logit))
    return LogitConsistency(
        reference_logit=float(reference_logit),
        candidate_logit=float(candidate_logit),
        absolute_error=absolute_error,
        relative_error=relative_error,
        atol=float(atol),
        rtol=float(rtol),
        consistent=consistent,
    )


def validate_decoded_rgb(frame: np.ndarray) -> np.ndarray:
    """Validate the canonical decoded-frame boundary without copying or repairing it."""
    if not isinstance(frame, np.ndarray):
        raise TypeError("decoded RGB frame must be a numpy array")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("decoded RGB frame must have shape HxWx3")
    if frame.shape[0] < 1 or frame.shape[1] < 1:
        raise ValueError("decoded RGB frame dimensions must be positive")
    if frame.dtype != np.uint8:
        raise ValueError("decoded RGB frame must use uint8 samples")
    return frame


def artifact_identity(
    *,
    path: str | Path | None = None,
    payload: bytes | None = None,
) -> tuple[str | None, int | None]:
    """Return SHA-256 and byte size for exactly one file or in-memory artifact."""
    if (path is None) == (payload is None):
        if path is None:
            return None, None
        raise ValueError("provide either an artifact path or payload, not both")

    digest = hashlib.sha256()
    if payload is not None:
        digest.update(payload)
        return digest.hexdigest(), len(payload)

    artifact_path = Path(path).expanduser().resolve()  # type: ignore[arg-type]
    if not artifact_path.is_file():
        raise FileNotFoundError(f"runtime artifact does not exist: {artifact_path}")
    with artifact_path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest(), artifact_path.stat().st_size


class CrossingRuntime(ABC):
    """Interface implemented by every task-aligned synchronous inference runtime."""

    backend_name: str

    @property
    @abstractmethod
    def metadata(self) -> RuntimeMetadata:
        """Return immutable initialization and artifact metadata."""

    def prepare(self, frame: np.ndarray) -> None:
        """Perform input-dependent setup outside warmup and timed inference."""
        validate_decoded_rgb(frame)

    @abstractmethod
    def preprocess(self, frame: np.ndarray) -> Any:
        """Apply the shared preprocessing specification to decoded RGB."""

    @abstractmethod
    def infer(self, model_input: Any) -> float:
        """Synchronously infer and return exactly one raw crossing logit."""

    def synchronize(self) -> None:
        """Wait for queued work; canonical CPU implementations are synchronous."""
        return None

    def close(self) -> None:
        """Release runtime resources."""
        return None

    def __enter__(self) -> CrossingRuntime:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()


PreprocessorCallable = Callable[[np.ndarray], Any]
