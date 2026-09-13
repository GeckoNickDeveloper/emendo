# Imports
from dataclasses import dataclass
from typing import Optional
import numpy as np

from . import SensorConfig
from .noises import NoiseConfig

# Implementation
@dataclass(frozen = True)
class AccelerometerConfig(SensorConfig):
    """
        noise: [
            {kind, density, f_ref, f_low}, ... ]     §8.4
        bias: [bx, by, bz]
        saturation: float | null                          §8.5
        decimation: int
    """
    noise: NoiseConfig
    bias: np.ndarray # [bx, by, bz]
    saturation: Optional[float]
    decimation: int