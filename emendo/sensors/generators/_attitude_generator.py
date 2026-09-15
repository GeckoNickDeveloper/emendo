# Imports
from abc import ABC, abstractmethod
import numpy as np
from scipy.spatial.transform import Rotation

from ._authored_data import AuthoredData
from ._generator_config import GeneratorConfig

# Implementation
class AttitudeGenerator(ABC):
    @abstractmethod
    def rotation(self, t) -> Rotation:            # body -> world, §5.5
        pass
    @abstractmethod
    def angular_rate(self, t) -> np.ndarray:
        pass