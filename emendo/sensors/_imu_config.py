# Imports
from dataclasses import dataclass

from . import SamplingConfig
from . import AccelerometerConfig
from . import GyroscopeConfig
from . import MagnetometerConfig

# Implementation
@dataclass(frozen = True)
class IMUConfig:
    sampling: SamplingConfig
    accelerometer: AccelerometerConfig
    gyroscope: GyroscopeConfig
    magnetometer: MagnetometerConfig       # field order = §8.7 spawn order