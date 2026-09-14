# Imports
from abc import ABC, abstractmethod
from .. import SensorConfig, SamplingConfig

# Implementation
class Device[TConfig: SensorConfig](ABC):
    def __init__(self, config: TConfig, sampling: SamplingConfig):
        pass

    #@property @abstractmethod
    #def channel(self) -> str
    #@property @abstractmethod
    #def units(self) -> str

    def measure(self, ideal_body, t, rng):     # never overridden
        pass

    @abstractmethod
    def _apply_offsets(self, x):
        pass
    @abstractmethod
    def _apply_nonlinear(self, x):
        pass

    def _noise(self, shape, rng):
        pass
    def _antialias(self, x):
        pass
    def _decimate(self, x):
        pass