# Imports
from dataclasses import dataclass

# Implementation
@dataclass(frozen = True)
class NoiseConfig:
    name: str