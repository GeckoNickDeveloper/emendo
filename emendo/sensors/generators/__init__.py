# API
## Config
from ._authored_data import (
    Timeline,
    AuthoredData,
)
from ._generator_config import GeneratorConfig
## Abstract
from ._kinematic_generator import KinematicGenerator
from ._attitude_generator import AttitudeGenerator
from ._magnetic_generator import MagneticGenerator
## Proxy
from ._generator import Generator

# Export
__all__ = [
    # Classes
    ## Config
    'Timeline',
    'AuthoredData',
    'GeneratorConfig',

    ## Abstract
    'KinematicGenerator',
    'AttitudeGenerator',
    'MagneticGenerator',
    
    ## Proxy
    'Generator',
]