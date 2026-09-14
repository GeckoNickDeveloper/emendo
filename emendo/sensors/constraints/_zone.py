# Imports
from dataclasses import dataclass
import numpy as np

# Implementation
@dataclass(frozen=True, kw_only=True)
class Zone:
    x: tuple[float, float]
    y: tuple[float, float]
    z: tuple[float, float]

    def __post_init__(self):
        ...  # min < max per axis; bounds from _constants.py, never literals