# Imports
from dataclasses import dataclass
import numpy as np

from ._sensor_config import SensorConfig

# Implementation
@dataclass(frozen = True, kw_only = True)
class AccelerometerConfig(SensorConfig):
    bias: tuple[float, float, float] = (0.0, 0.0, 0.0)   # m/s²

    def __post_init__(self):
        super().__post_init__()
        ...  # flag saturation < g as degenerate (§8.5)