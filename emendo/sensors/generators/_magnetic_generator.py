# Imports
from abc import ABC, abstractmethod
import numpy as np

from ._authored_data import AuthoredData
from ._generator_config import GeneratorConfig

# Implementation
class MagneticGenerator(ABC):
    @abstractmethod
    def magnetic(self, position) -> np.ndarray:    # (N,3) ENU, §5.8
        pass