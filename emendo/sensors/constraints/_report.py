# Imports
from dataclasses import dataclass
import numpy as np

# Implementation
@dataclass(frozen=True, kw_only=True)
class ConstraintReport:
    tier: str                              # live | authoritative, mandatory
    grid_rate: float
    violated: bool
    counts: dict[str, int]
    peak_accel_kinematic: tuple[float, float]   # (value, t)
    peak_accel_specific: tuple[float, float]
    spans: list[tuple[float, float]]

    def to_dict(self) -> dict: ...