"""
A magnetic dipole near the trajectory (ruling of 17 November 2026).

WHAT IS AUTHORED, AND NOTHING ELSE. Two poles as ENU points, the field one pole
produces at its own surface, and whether the dipole is switched on for the run.
Length and axis follow from the two points; nothing else describes the geometry.

TWO UNIFORMLY CHARGED SPHERES. Each pole is a sphere of fixed volume
(physical.Dipoles.POLE_VOLUME, 1 cm^3), north carrying +q and south -q, with
q = B * a^2 / k and k = mu0 / 4 pi. Outside a sphere its field is k q / r^2,
radial; inside it is k q r / a^3. Finite everywhere, so nothing is clamped: a
trajectory through a pole reads a large field, and the sensor's own saturation
stage clips it when the profile sets one.

k NEVER APPEARS IN THE ARITHMETIC. Substituting q gives k q = B a^2, so the
field outside is B (a / r)^2 and inside B r / a, both along r: the authored
surface field and the pole radius are the whole model.
"""

# Imports
from dataclasses import dataclass

import numpy as np

from ...constants import physical, ranges
from ...errors import ConfigurationError

# Implementation
@dataclass(frozen = True, kw_only = True, eq = False)
class Dipole:
    """
    One dipole: poles (2,3) ENU metres as [north, south], intensity in uT,
    enabled for the whole run or not.
    """
    poles: np.ndarray                      # (2,3) ENU m, [north, south]
    intensity: float                       # uT, one pole's surface field
    enabled: bool

    def __post_init__(self):
        poles = self.poles
        if not isinstance(poles, np.ndarray) or poles.shape != (2, 3):
            raise ConfigurationError(
                f"dipole poles must be (2,3) [north, south]; got "
                f"{getattr(poles, 'shape', type(poles).__name__)}"
            )
        if not np.all(np.isfinite(poles)):
            raise ConfigurationError("dipole poles contain NaN or inf")
        low, high = ranges.ZoneRanges.COORDINATE
        if not np.all((low <= poles) & (poles <= high)):
            raise ConfigurationError(
                f"dipole poles outside [{low}, {high}] m"
            )

        low, high = ranges.DipoleRanges.INTENSITY
        if not (low < self.intensity <= high):
            raise ConfigurationError(
                f"dipole intensity {self.intensity} outside ({low}, {high}] uT"
            )

        if not isinstance(self.enabled, (bool, np.bool_)):
            raise ConfigurationError(
                f"dipole enabled must be a bool; got {self.enabled!r}"
            )

        # The two spheres may touch, never overlap.
        minimum = 2.0 * physical.Dipoles.POLE_RADIUS
        if self.length < minimum:
            raise ConfigurationError(
                f"dipole poles are {self.length} m apart; the pole spheres "
                f"overlap below {minimum} m"
            )

    @property
    def length(self) -> float:
        """Distance between the poles, m."""
        return float(np.linalg.norm(self.poles[0] - self.poles[1]))

    def field(self, position: np.ndarray) -> np.ndarray:
        """(N,3) ENU uT at (N,3) ENU positions. Enabled or not: the caller
        decides whether to add it."""
        position = np.atleast_2d(np.asarray(position, dtype = float))
        a = physical.Dipoles.POLE_RADIUS
        total = np.zeros_like(position)
        for pole, sign in zip(self.poles, (1.0, -1.0)):
            offset = position - pole
            r = np.linalg.norm(offset, axis = 1, keepdims = True)
            inside = r < a
            scale = np.where(inside, 1.0 / a,
                             a * a / np.where(inside, 1.0, r) ** 3)
            total += sign * self.intensity * scale * offset
        return total