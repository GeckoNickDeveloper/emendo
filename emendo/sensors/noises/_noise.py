# Imports
from abc import ABC, abstractmethod
import numpy as np

# Implementation
class Noise(ABC):
    @abstractmethod
    def generate(self, shape, f_os, rng) -> np.ndarray:
        pass