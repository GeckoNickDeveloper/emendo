# Imports
from . import ImuConfig
from .devices import Device

# Implementation
class Imu:
    def __init__(self, config: ImuConfig):
        pass
    def measure(self, sample: GroundTruthSample, seed: int) -> Measurements:
        pass
    
    @property
    def devices(self) -> tuple[Device, ...]:     # fixed spawn order
        pass