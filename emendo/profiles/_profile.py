# Imports
from dataclasses import dataclass
from ..sensors import ImuConfig

# Implementation
@dataclass(frozen = True)
class Profile:
    """
        schema_version
        name
        version
        description

        sampling:
            frequency
            oversampling
            aliasing

        accelerometer:
            noise: [ {kind, density, f_ref, f_low}, ... ]     §8.4
            bias: [bx, by, bz]
            saturation: float | null                          §8.5
            decimation: int
        gyroscope:      as above
        magnetometer:   as above, plus hard_iron, soft_iron
    """
    schema_version: int
    name: str
    version: str
    description: str
    
    config: ImuConfig
    