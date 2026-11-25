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

    #: Whether the field model considers this anchor degenerate for magnetic
    #: heading. Declared on the INTERFACE, not left to one implementation, so
    #: GroundTruth can read them without getattr and so "does this field model
    #: have degenerate regions" is part of the contract rather than an accident
    #: of pygeomag exposing the flags.
    #:
    #: Set in __init__ by implementations that can determine them; the defaults
    #: mean "no degeneracy known", which is the honest answer for a model that
    #: does not check.
    in_blackout_zone: bool = False
    in_caution_zone: bool = False

    def __init__(self, data: AuthoredData, config: GeneratorConfig):
        self.data: AuthoredData = data
        self.config: GeneratorConfig = config

    @abstractmethod
    def ambient(self, position) -> np.ndarray:
        """
        (N,3) ENU microtesla, given (N,3) ENU position in metres: the Earth's
        field alone, without the scenario's dipoles.

        The default implementation evaluates ONCE at data.anchor and broadcasts,
        on the same local-tangent-plane grounds as §5.7's anchor-fixed gravity:
        a scenario spanning enough ground for the field to vary meaningfully is
        already outside the ENU world frame's assumption. The signature takes
        position anyway so a position-varying implementation is a new class
        rather than a new interface.
        """

    def elements(self) -> dict:
        """
        The undisturbed field at the anchor as an author reads it (C13):
        {"strength" (uT), "declination" (rad, east of north positive), "dip"
        (rad, below the horizon positive), "blackout", "caution"}.

        From the AMBIENT field at the origin — the field every estimator is
        told to expect — so the scenario's dipoles never move these figures.
        Radians, like every published angle (§5.7); a frontend converts.
        """
        east, north, up = self.ambient(np.zeros((1, 3)))[0]
        horizontal = float(np.hypot(east, north))
        return {"strength": float(np.linalg.norm([east, north, up])),
                "declination": float(np.arctan2(east, north)),
                "dip": float(np.arctan2(-up, horizontal)),
                "blackout": bool(self.in_blackout_zone),
                "caution": bool(self.in_caution_zone)}

    def disturbance(self, position) -> np.ndarray | None:
        """
        (N,3) ENU microtesla from every ENABLED dipole, or None when the
        scenario declares none. Declared but all disabled is zeros, not None:
        the scenario does have disturbances, they are switched off.
        """
        if not self.data.dipoles:
            return None
        position = np.atleast_2d(np.asarray(position, dtype = float))
        total = np.zeros((position.shape[0], 3))
        for dipole in self.data.dipoles:
            if dipole.enabled:
                total += dipole.field(position)
        return total

    def magnetic(self, position) -> np.ndarray:
        """
        (N,3) ENU microtesla: the ambient field plus the enabled dipoles.

        A PURE MAP OF POSITION (ruling): no time, no seed. Without dipoles it
        is the ambient field itself, untouched, so a scenario without them
        produces the arrays it produced before they existed.
        """
        ambient = self.ambient(position)
        disturbance = self.disturbance(position)
        return ambient if disturbance is None else ambient + disturbance