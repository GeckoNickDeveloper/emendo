# Imports
from dataclasses import dataclass

from ._imu_config import IMUConfig
from .devices import Device, DeviceMeasurement
from ._ground_truth import GroundTruthSample

# Implementation
@dataclass(frozen = True, kw_only = True, eq = False)
class IMUMeasurement:
    accelerometer: DeviceMeasurement
    gyroscope: DeviceMeasurement
    magnetometer: DeviceMeasurement       # ImuConfig field order, §8.7

class IMU:
    def __init__(self, config: IMUConfig):
        pass
    def measure(self, sample: GroundTruthSample, seed: int) -> IMUMeasurement:
        pass
    
    @property
    def devices(self) -> tuple[Device, ...]:     # fixed spawn order
        pass