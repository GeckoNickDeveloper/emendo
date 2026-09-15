# Imports
from abc import ABC, abstractmethod
from .._sensor_config import SensorConfig
from .._sampling_config import SamplingConfig

# Implementation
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