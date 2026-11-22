"""
A magnetic dipole near the trajectory (ruling of 17 November 2026; a cylinder
since v1.2.0).

WHAT IS AUTHORED, AND NOTHING ELSE. A uniformly magnetised cylinder: its centre
as an ENU point, the direction of its axis, its diameter and length, the field
at its centre, and whether it is switched on for the run.

THE AXIS POINTS FROM THE SOUTH FACE TO THE NORTH FACE (ruling, studio's
convention): heading in degrees clockwise from north, dip in degrees below the
horizontal, as magnetic dip. This is NOT the attitude's yaw, which starts at
East and turns counter-clockwise (§5.7): a dipole is placed like a compass
needle, not flown like a body.

THE FIELD IS CLOSED-FORM. A uniformly magnetised cylinder is an ideal solenoid
whose surface current is its magnetisation M. Derby and Olbert (Am. J. Phys.
78, 229, 2010) give its field everywhere through the generalised complete
elliptic integral C(kc, p, c, s), taken here from scipy's Carlson forms:

    C(kc, p, c, s) = c RF(0, kc^2, 1) + (s - p c) / 3 * RJ(0, kc^2, 1, p)

INTENSITY IS THE FIELD AT THE CENTRE. For radius a and half-length b it is
mu0 M b / sqrt(a^2 + b^2), so the Derby-Olbert prefactor mu0 M / pi is
intensity * sqrt(a^2 + b^2) / (pi b): mu0 never appears in the arithmetic.

THE CAP (ruling). The exact field is singular, logarithmically, on the rims of
the two faces. Each dipole's |B| is clipped at its intensity, direction kept,
so a trajectory passing through or past a dipole never reads more from it than
its centre does. The cap is per dipole, before the dipoles are summed; the
sensor's own saturation stage clips after that, when the profile sets one.
"""

# Imports
from dataclasses import dataclass

import numpy as np
from scipy.special import elliprf, elliprj

from ...constants import ranges
from ...errors import ConfigurationError

# Implementation
@dataclass(frozen = True, kw_only = True, eq = False)
class Dipole:
    """
    One dipole: a cylinder centred at `centre` (3,) ENU m, its south-to-north
    axis given by heading and dip in degrees, diameter and length in m, the
    field at its centre in uT, enabled for the whole run or not.
    """
    centre: np.ndarray                     # (3,) ENU m
    heading: float                         # deg, [0, 360), clockwise from north
    dip: float                             # deg, [-90, 90], positive below
    diameter: float                        # m
    length: float                          # m
    intensity: float                       # uT, |B| at the centre; the cap
    enabled: bool

    def __post_init__(self):
        centre = self.centre
        if not isinstance(centre, np.ndarray) or centre.shape != (3,):
            raise ConfigurationError(
                f"dipole centre must be (3,) ENU; got "
                f"{getattr(centre, 'shape', type(centre).__name__)}",
                loc = ("centre",)
            )
        if not np.all(np.isfinite(centre)):
            raise ConfigurationError("dipole centre contains NaN or inf",
                                     loc = ("centre",))

        low, high = ranges.DipoleRanges.HEADING
        if not (low <= self.heading < high):
            raise ConfigurationError(
                f"dipole heading {self.heading} outside [{low}, {high}) deg",
                loc = ("heading",)
            )
        for value, bounds, name, unit in (
            (self.dip,      ranges.DipoleRanges.DIP,      "dip",      "deg"),
            (self.diameter, ranges.DipoleRanges.DIAMETER, "diameter", "m"),
            (self.length,   ranges.DipoleRanges.LENGTH,   "length",   "m"),
        ):
            low, high = bounds
            if not (low <= value <= high):
                raise ConfigurationError(
                    f"dipole {name} {value} outside [{low}, {high}] {unit}",
                    loc = (name,)
                )

        low, high = ranges.DipoleRanges.INTENSITY
        if not (low < self.intensity <= high):
            raise ConfigurationError(
                f"dipole intensity {self.intensity} outside ({low}, {high}] uT",
                loc = ("intensity",)
            )

        if not isinstance(self.enabled, (bool, np.bool_)):
            raise ConfigurationError(
                f"dipole enabled must be a bool; got {self.enabled!r}",
                loc = ("enabled",)
            )

        # Both faces' centres inside the world, as the poles were. Centre,
        # length and direction share the blame, so it is the dipole's.
        low, high = ranges.ZoneRanges.COORDINATE
        if not np.all((low <= self.faces) & (self.faces <= high)):
            raise ConfigurationError(
                f"dipole faces outside [{low}, {high}] m", loc = ()
            )

    @property
    def radius(self) -> float:
        """Half the diameter, m."""
        return 0.5 * self.diameter

    @property
    def axis(self) -> np.ndarray:
        """(3,) ENU unit vector from the south face to the north face."""
        heading, dip = np.radians(self.heading), np.radians(self.dip)
        return np.array([np.cos(dip) * np.sin(heading),
                         np.cos(dip) * np.cos(heading),
                         -np.sin(dip)])

    @property
    def faces(self) -> np.ndarray:
        """(2,3) ENU m, the centres of the faces as [north, south]."""
        half = 0.5 * self.length * self.axis
        return np.array([self.centre + half, self.centre - half])

    def field(self, position: np.ndarray) -> np.ndarray:
        """(N,3) ENU uT at (N,3) ENU positions, capped at the intensity.
        Enabled or not: the caller decides whether to add it."""
        position = np.atleast_2d(np.asarray(position, dtype = float))
        axis = self.axis
        offset = position - self.centre
        z = offset @ axis
        radial = offset - z[:, None] * axis
        rho = np.linalg.norm(radial, axis = 1)

        a, b = self.radius, 0.5 * self.length
        scale = self.intensity * np.hypot(a, b) / (np.pi * b)
        b_rho, b_z = _solenoid(rho, z, a, b)

        outward = np.divide(radial, rho[:, None], out = np.zeros_like(radial),
                            where = rho[:, None] > 0.0)
        total = scale * (b_rho[:, None] * outward + b_z[:, None] * axis)

        magnitude = np.linalg.norm(total, axis = 1, keepdims = True)
        over = magnitude > self.intensity
        return np.where(over,
                        total * (self.intensity / np.where(over, magnitude, 1.0)),
                        total)


def _cel(kc: np.ndarray, p, c: float, s) -> np.ndarray:
    """
    Bulirsch's generalised complete elliptic integral C(kc, p, c, s), through
    Carlson's RF and RJ.

    p == 0 happens only ON the lateral surface (rho == a), where the sheet
    current makes B_z jump. There s - p c is 0 too and RJ diverges, so the
    term is dropped explicitly: the integral itself is then c RF, finite.
    """
    k2 = kc * kc
    positive = p > 0.0
    rj = elliprj(0.0, k2, 1.0, np.where(positive, p, 1.0))
    return c * elliprf(0.0, k2, 1.0) + np.where(positive, (s - p * c) / 3.0 * rj,
                                                0.0)


def _solenoid(rho: np.ndarray, z: np.ndarray, a: float, b: float):
    """
    Derby-Olbert's bracketed terms, (B_rho, B_z) per unit prefactor, at
    cylindrical (rho, z) about a solenoid of radius a and half-length b.

    kc reaches 0 only on the face rims, where the field is truly singular: it
    is floored at Epsilons.DIPOLE_RIM, so the value there is large and finite
    and the cap takes it from there.
    """
    rho, z = np.asarray(rho, dtype = float), np.asarray(z, dtype = float)
    gamma = (a - rho) / (a + rho)
    b_rho = np.zeros(rho.shape)
    b_z = np.zeros(rho.shape)
    for sign, end in ((1.0, z + b), (-1.0, z - b)):
        denominator = np.sqrt(end * end + (a + rho) ** 2)
        kc = np.sqrt(np.maximum((end * end + (a - rho) ** 2)
                                / (denominator * denominator),
                                ranges.Epsilons.DIPOLE_RIM))
        b_rho += sign * (a / denominator) * _cel(kc, 1.0, 1.0, -1.0)
        b_z += sign * (end / denominator) * _cel(kc, gamma * gamma, 1.0, gamma)
    return b_rho, a / (a + rho) * b_z