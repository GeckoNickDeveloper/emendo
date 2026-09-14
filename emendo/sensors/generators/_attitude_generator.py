# Imports
from abc import ABC, abstractmethod
import numpy as np

# Implementation
class AttitudeGenerator(ABC):
    @abstractmethod
    def rotation(self, t) -> Rotation:            # body -> world, §5.5
        pass
    @abstractmethod
    def angular_rate(self, t) -> np.ndarray:
        pass


class MagneticGenerator(ABC):
    @abstractmethod
    def magnetic(self, position) -> np.ndarray:    # (N,3) ENU, §5.8
        pass