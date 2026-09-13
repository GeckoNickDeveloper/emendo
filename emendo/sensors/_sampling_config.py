# Imports
from dataclasses import dataclass

# Implementation
@dataclass(frozen = True)
class SamplingConfig:
    """
    sampling:
        frequency
        oversampling
        aliasing
    """
    frequency: float
    oversampling: int
    anti_aliasing: bool      # True: perform anti-aliasing