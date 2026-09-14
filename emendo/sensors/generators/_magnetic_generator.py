# Imports
from abc import ABC, abstractmethod
import numpy as np

# Implementation
class MagneticGenerator(ABC):
    @abstractmethod
    def magnetic(self, position) -> np.ndarray:    # (N,3) ENU, §5.8
        pass