# Imports
from dataclasses import dataclass
from ._sensor_config import SensorConfig

# Implementation
@dataclass(frozen = True, kw_only = True)
class GyroscopeConfig(SensorConfig):
    bias: tuple[float, float, float] = (0.0, 0.0, 0.0)   # rad/s