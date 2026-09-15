# Imports
from dataclasses import dataclass

# Implementation
@dataclass(frozen = True, kw_only = True)
class SamplingConfig:
    """
    sampling:
        frequency
        oversampling
        aliasing
    """
    frequency: float
    oversampling: int
    aliasing: bool      # True: do not perform anti-aliasing