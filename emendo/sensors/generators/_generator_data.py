# Imports
from dataclasses import dataclass
import numpy as np

# Implementation
@dataclass(frozen=True, kw_only=True)
class Timeline:
    t: np.ndarray                      # (K,), strictly increasing
    values: np.ndarray                 # (K, ...) shape per construction arg
    value_shape: tuple[int, ...] = ()  # expected trailing shape

    def __post_init__(self):
        ...  # t 1-D, strictly increasing, len(t) == len(values),
             # values.shape[1:] == value_shape


@dataclass(frozen=True, kw_only=True)
class GeneratorData:
    anchor: tuple[float, float, float]     # lat, lon, alt
    date: float                            # decimal year
    position: Timeline                     # values (K,3) ENU metres
    roll: Timeline                         # values (M,) degrees
    attitude: Timeline                     # values (M,3) rpy degrees
    orientation_mode: str                  # independent | velocity_aligned

    def __post_init__(self):
        ...  # lat in [-90,90], alt in range, date within WMM epoch (§5.8),
             # orientation_mode in the registry's enumeration

    @property
    def duration(self) -> float:
        return max(self.position.t[-1], self.attitude.t[-1])