# Imports
from dataclasses import dataclass
from ._zone import Zone

# Implementation
@dataclass(frozen = True, kw_only = True)
class Limits:
    max_velocity: float
    max_acceleration: float
    max_lateral_acceleration: float
    max_jerk: float
    max_angular_rate: float
    zone: Zone
    enforce: str                           # warn | reject

    def __post_init__(self):
        ...  # all positive, ranges from _constants.py,
             # flag max_acceleration < g as degenerate (§6.4) without raising