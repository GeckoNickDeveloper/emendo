# Imports
from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np

from .._sensor_config import SensorConfig
from .._sampling_config import SamplingConfig

# Implementation
@dataclass(frozen = True, kw_only = True, eq = False)
class DeviceMeasurement:
    """One device's output. §8.5's clipped count and §15's per-device grid
    have no other return path."""
    channel: str                          # echoes Device.channel
    values: np.ndarray                    # (M,3) — the measured channel
    t: np.ndarray                         # (M,)  — this device's decimated grid
    clipped: tuple[int, int, int]         # per-axis clipped-sample counts



class Device[TConfig: SensorConfig](ABC):
    def __init__(self, config: TConfig, sampling: SamplingConfig):
        pass

    @property
    @abstractmethod
    def channel(self) -> str:
        pass
    @property
    @abstractmethod
    def units(self) -> str:
        pass

    def measure(self, ideal_body, t, seeds):     # never overridden
        pass

    @abstractmethod
    def _apply_offsets(self, x):
        pass
    @abstractmethod
    def _apply_nonlinear(self, x):
        pass

    def _noise(self, n: int, seeds):
        pass
    def _antialias(self, x):
        pass
    def _decimate(self, x):
        pass