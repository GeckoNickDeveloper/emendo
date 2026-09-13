# Imports
from dataclasses import dataclass
import numpy as np

# Implementation
@dataclass(frozen=True)
class Timeline:
    t: np.ndarray                # (K,), strictly increasing
    values: np.ndarray           # (K, ...) — shape validated on construction

@dataclass(frozen=True)
class GeneratorData:
    anchor: tuple[float, float, float]
    date: float
    position:  Timeline          # values (K,3)
    roll:      Timeline          # values (M,)
    attitude:  Timeline          # values (M,3) rpy degrees
    orientation_mode: str