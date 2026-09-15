# Imports
from dataclasses import dataclass

# Implementation
@dataclass(frozen = True, kw_only = True)
class NoiseConfig:
    pass