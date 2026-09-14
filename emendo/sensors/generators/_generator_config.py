# Imports
from dataclasses import dataclass
import numpy as np

from . import GeneratorData

# Implementation
@dataclass(frozen = True, kw_only = True)
class GeneratorConfig:
    data: GeneratorData
    kinematic: str
    attitude: str
    magnetic: str
    spline_order: int
    endpoint_start: str                    # clamped | natural
    endpoint_end: str

    def __post_init__(self):
        ...  # selectors validated against Generator's three registries (§5.3),
             # spline_order in supported set, endpoints in enumeration