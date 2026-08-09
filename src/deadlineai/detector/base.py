"""Backend-neutral detector contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class Detection:
    """One detector output in pixel-space XYXY coordinates."""

    bbox_xyxy: tuple[float, float, float, float]
    score: float
    class_id: int
    label: str | None = None


class Detector(ABC):
    """Interface implemented by every inference backend."""

    backend_name: str
    model_name: str
    weights_id: str

    @abstractmethod
    def preprocess(self, frame: Any) -> Any:
        """Convert a decoded RGB frame into backend input."""

    @abstractmethod
    def infer(self, model_input: Any) -> list[Detection]:
        """Run one synchronous inference and return detections."""

    def prepare(self, frame: Any) -> None:
        """Perform input-shape-dependent setup outside warmup and measured timing."""
        return None

    def synchronize(self) -> None:
        """Wait for queued backend work, if the backend is asynchronous."""
        return None

    def close(self) -> None:
        """Release backend resources."""
        return None
