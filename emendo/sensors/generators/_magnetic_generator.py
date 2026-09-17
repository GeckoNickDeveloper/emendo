"""
Magnetic field generation interface.

Position-dependent rather than time-dependent, which is what distinguishes it
from the other two: the field is a property of WHERE the body is, and time
enters only through the trajectory. That signature difference is deliberate and
keeps the default implementation — a single anchor lookup — from having to
pretend it varies with t.
"""

# Imports
from __future__ import annotations
from typing import TYPE_CHECKING
from abc import ABC, abstractmethod

import numpy as np

from ._authored_data import AuthoredData

if TYPE_CHECKING:
    # Annotation only. GeneratorConfig imports GeneratorRegistry, which imports
    # this module — a real import here would close that loop. No generator ever
    # CALLS into the config, so the dependency was never real.
    from ._generator_config import GeneratorConfig

# Implementation
class MagneticGenerator(ABC):
    """
    Earth's magnetic field, in the ENU world frame.

    UNIT AND FRAME CONVERSIONS ARE INTERNAL (§5.8). WMM emits nT in NED; this
    interface returns uT in ENU. Both conversions happen inside the
    implementation and neither appears anywhere else in the project. §5.8 exists
    because a leaked NED vector is a sign error on two axes that produces a
    field of the right magnitude pointing somewhere plausible — the class of bug
    a magnitude check cannot catch.
    """

    def __init__(self, data: AuthoredData, config: GeneratorConfig):
        self.data: AuthoredData = data
        self.config: GeneratorConfig = config

    @abstractmethod
    def magnetic(self, position) -> np.ndarray:
        """
        (N,3) ENU microtesla, given (N,3) ENU position in metres.

        The default implementation evaluates ONCE at data.anchor and broadcasts,
        on the same local-tangent-plane grounds as §5.7's anchor-fixed gravity:
        a scenario spanning enough ground for the field to vary meaningfully is
        already outside the ENU world frame's assumption. The signature takes
        position anyway so a position-varying implementation is a new class
        rather than a new interface.
        """