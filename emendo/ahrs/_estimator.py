# Imports
from abc import ABC, abstractmethod
import numpy as np

# Implementation
class Estimator(ABC):
    @abstractmethod
    def reset(self) -> None:
        pass
    @abstractmethod
    def update(self, dt, accel, gyro, mag = None) -> np.ndarray:
        pass
    def run(self, t, accel, gyro, mag = None) -> np.ndarray:   # default loop
        pass