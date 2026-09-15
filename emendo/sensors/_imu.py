# Imports
from . import IMUConfig
from .devices import Device

# Implementation
class IMU:
    def __init__(self, config: IMUConfig):
        pass
    def measure(self, sample: GroundTruthSample, seed: int) -> Measurements:
        pass
    
    @property
    def devices(self) -> tuple[Device, ...]:     # fixed spawn order
        pass