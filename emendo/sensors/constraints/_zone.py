"""
The permitted volume (§4.2, §6.2).

A BOX, PER AXIS — not a radius. Each axis is an independent interval, so a body
can sit well inside by distance while leaving on one axis. That matches how a
test volume is actually bounded: a room, a flight envelope, a net.
"""

# Imports
from dataclasses import dataclass

import numpy as np

from ...constants import ranges
from ...errors import ConfigurationError

# Implementation
@dataclass(frozen = True, kw_only = True, eq = False)
class Zone:
    """Axis-aligned bounds in ENU metres, relative to the anchor."""
    x: tuple[float, float]                 # (min, max) east
    y: tuple[float, float]                 # (min, max) north
    z: tuple[float, float]                 # (min, max) up

    def __post_init__(self):
        for axis, (low, high) in zip("xyz", (self.x, self.y, self.z)):
            if not (low < high):
                raise ConfigurationError(
                    f"zone {axis}: min {low} must be below max {high}"
                )

            extent_low, extent_high = ranges.ZoneRanges.EXTENT
            extent = high - low
            if not (extent_low <= extent <= extent_high):
                raise ConfigurationError(
                    f"zone {axis} extent {extent} outside "
                    f"[{extent_low}, {extent_high}] m"
                )

            # Bounds the box's POSITION as well as its size. Without this an
            # 800 m box centred 900 km from the anchor validates, and then
            # silently violates the local-tangent-plane assumption §5.7's
            # anchor-fixed gravity and §5.8's anchor-fixed field both rest on —
            # a failure that produces plausible numbers rather than an error.
            coord_low, coord_high = ranges.ZoneRanges.COORDINATE
            for value in (low, high):
                if not (coord_low <= value <= coord_high):
                    raise ConfigurationError(
                        f"zone {axis} bound {value} outside "
                        f"[{coord_low}, {coord_high}] m"
                    )

    @property
    def low(self) -> np.ndarray:
        """(3,) lower bounds, for vectorized comparison against position."""
        return np.array([self.x[0], self.y[0], self.z[0]], dtype = float)

    @property
    def high(self) -> np.ndarray:
        """(3,) upper bounds."""
        return np.array([self.x[1], self.y[1], self.z[1]], dtype = float)