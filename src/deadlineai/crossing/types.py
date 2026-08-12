"""Shared crossing-task value types."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class CrossingState(StrEnum):
    """Present-frame crossing state exposed by Guardian Angel."""

    CLEAR = "CLEAR"
    CROSSING_ALERT = "CROSSING_ALERT"


@dataclass(frozen=True, slots=True)
class CrossingPrediction:
    """One raw model score and its deterministic thresholded state."""

    logit: float
    probability: float
    state: CrossingState
