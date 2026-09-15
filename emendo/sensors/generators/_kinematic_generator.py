# Imports
from abc import ABC, abstractmethod
import numpy as np
from . import GeneratorData, GeneratorConfig

# Implementation
class KinematicGenerator(ABC):
    def __init__(self, data: GeneratorData, config: GeneratorConfig):
        pass

    @abstractmethod
    def position(self, t) -> np.ndarray:          # (N,3) ENU
        pass
    @abstractmethod
    def velocity(self, t) -> np.ndarray:
        pass
    @abstractmethod
    def acceleration(self, t) -> np.ndarray:
        pass
    @abstractmethod
    def jerk(self, t) -> np.ndarray:
        pass

    @abstractmethod
    def breakpoints(self) -> np.ndarray:         # knot times
        pass
    @abstractmethod
    def segment_poly(self, i: int, order: int) -> np.ndarray:
        pass