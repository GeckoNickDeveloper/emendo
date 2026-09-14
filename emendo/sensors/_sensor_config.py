# Imports
from dataclasses import dataclass
from .noises import NoiseConfig

# Implementation
@dataclass(frozen = True, kw_only = True)
class SensorConfig:                      # frozen, kw_only — plain base
    noise: NoiseConfig
    saturation: float | None
    decimation: int
    
    def __post_init__(self):             # guard: reject base construction
        pass