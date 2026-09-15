# Imports
from abc import ABC, abstractmethod
import numpy as np

# Implementation
class Noise(ABC):
    @abstractmethod
    def generate(self, n: int, f_os: float, rng) -> np.ndarray:
        pass