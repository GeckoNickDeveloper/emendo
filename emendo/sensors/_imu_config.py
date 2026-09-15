# Imports
from dataclasses import dataclass

from ._sampling_config import SamplingConfig
from ._accelerometer_config import AccelerometerConfig
from ._gyroscope_config import GyroscopeConfig
from ._magnetometer_config import MagnetometerConfig

# Implementation
@dataclass(frozen = True, kw_only = True)
class IMUConfig:
    sampling: SamplingConfig
    accelerometer: AccelerometerConfig
    gyroscope: GyroscopeConfig
    magnetometer: MagnetometerConfig       # field order = §8.7 spawn order