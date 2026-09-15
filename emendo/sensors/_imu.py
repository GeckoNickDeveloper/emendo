# Imports
from ._imu_config import IMUConfig
from .devices import Device
from ._ground_truth import GroundTruthSample

# Implementation
class Measurements: pass

class IMU:
    def __init__(self, config: IMUConfig):
        pass
    def measure(self, sample: GroundTruthSample, seed: int) -> Measurements:
        pass
    
    @property
    def devices(self) -> tuple[Device, ...]:     # fixed spawn order
        pass