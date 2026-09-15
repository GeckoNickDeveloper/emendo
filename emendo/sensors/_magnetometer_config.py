# Imports
from dataclasses import dataclass
import numpy as np

from ._sensor_config import SensorConfig

# Implementation
@dataclass(frozen = True, kw_only = True)
class MagnetometerConfig(SensorConfig):
    hard_iron: tuple[float, float, float] = (0.0, 0.0, 0.0)
    soft_iron: np.ndarray | None = None                  # (3,3), None = identity