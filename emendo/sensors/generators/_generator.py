# Imports
from ._generator_config import GeneratorConfig
from ._kinematic_generator import KinematicGenerator
from ._attitude_generator import AttitudeGenerator
from ._magnetic_generator import MagneticGenerator

# Implementation
class Generator:
    _kinematic_map: dict[str, type[KinematicGenerator]] = {}
    _attitude_map:  dict[str, type[AttitudeGenerator]] = {}
    _magnetic_map:  dict[str, type[MagneticGenerator]] = {}

    def __init__(self, config: GeneratorConfig):  # the solve happens here
        pass

    def position(self, t):
        pass
    def velocity(self, t):
        pass
    def acceleration(self, t):
        pass
    def jerk(self, t):
        pass
    def rotation(self, t):
        pass
    def angular_rate(self, t):
        pass
    def magnetic(self, position):
        pass

    def breakpoints(self):
        pass
    def segment_poly(self, i, order):
        pass

    @property
    def duration(self) -> float:
        pass