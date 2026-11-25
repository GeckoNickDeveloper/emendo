"""
Normal gravity at the scenario anchor.

ONE EVALUATION PER SCENARIO (§5.7). Gravity is a function of the ANCHOR, not of
position along the trajectory. ZoneRanges caps the box at 1 km per axis, over
which normal gravity varies by roughly 3e-4 m/s^2 — below the §5.7 simplification
already accepted and far below the ellipsoid-vs-geoid error inherent in using a
reference ellipsoid at all.

A scenario spanning enough ground for this to matter is already outside the
local-tangent-plane assumption the whole ENU world frame rests on, so making
gravity position-varying would be fixing the smaller of two errors.

NO FRAME CROSSING HERE. This produces a WORLD-frame vector. The rotation into
the body frame happens exactly once, in GroundTruth.evaluate (§7.1), alongside
every other world->body conversion.
"""

# Imports
import numpy as np

from ..constants import conventions, physical

# Implementation
class GravityModel:
    """
    WGS-84 normal gravity: Somigliana on the ellipsoid, second-order free-air
    above it.

    Source: NIMA TR8350.2, 3rd ed., §4. The coefficients live in
    constants/physical.py with their provenance markers and their closing
    identities; this class is the formula, not the data.
    """

    def __init__(self, anchor: tuple[float, float, float]):
        """
        anchor is (latitude deg, longitude deg, altitude m).

        LONGITUDE IS UNUSED and that is correct, not an oversight: normal
        gravity on a rotationally symmetric ellipsoid depends on latitude and
        height only. It is accepted so the signature matches AuthoredData.anchor
        and a caller never has to remember which two of the three to pass.
        """
        latitude, _, altitude = anchor
        self.anchor = anchor
        self._magnitude = self._normal_gravity(latitude, altitude)

        # Sanity, not validation. A value outside MAGNITUDE_RANGE means an error
        # in the formula or a mistranscribed coefficient, not an exotic anchor —
        # AnchorRanges already bounded the inputs. The range is widened past the
        # 9.7803..9.8322 surface span to admit the ~9.68 floor at ALTITUDE's
        # 50 km ceiling.
        low, high = physical.Gravity.MAGNITUDE_RANGE
        if not (low <= self._magnitude <= high):
            raise ValueError(
                f"computed gravity {self._magnitude:.6f} m/s^2 outside "
                f"[{low}, {high}] for anchor {anchor} — check the Somigliana "
                f"and free-air coefficients in constants/physical.py"
            )

    @staticmethod
    def _normal_gravity(latitude_deg: float, altitude_m: float) -> float:
        """
        Normal gravity magnitude, m/s^2.

        Somigliana, exact ON the ellipsoid:

            gamma(phi) = gamma_e * (1 + K sin^2 phi) / sqrt(1 - e^2 sin^2 phi)

        Free-air, SECOND order, for height h above it:

            g = gamma * [1 - (2/a)(1 + f + M - 2 f sin^2 phi) h + (3/a^2) h^2]

        WHY SECOND ORDER AND NOT THIRD — error budget at the 50 km ceiling:
            2nd-order truncation (this model)    ~3e-5  m/s^2
            anchor-fixed gravity (§5.7)          ~1e-3  m/s^2
            ellipsoid vs real geoid              ~1e-3  m/s^2
        A third-order term contributes ~30x below the §5.7 simplification
        already accepted, and its coefficient is not in TR8350.2 — adding it
        would trade a citable constant for a derived one. First order alone
        errs by ~2e-2 m/s^2 at that ceiling, which is why it is not enough.
        """
        e = physical.Ellipsoid
        g = physical.Gravity

        sin2 = np.sin(np.radians(latitude_deg)) ** 2

        gamma = (g.GAMMA_EQUATOR * (1.0 + g.SOMIGLIANA_K * sin2)
                 / np.sqrt(1.0 - e.ECCENTRICITY_SQ * sin2))

        a, f, m = e.SEMI_MAJOR_AXIS, e.FLATTENING, g.GRAVITY_RATIO_M
        h = altitude_m

        linear = (2.0 / a) * (1.0 + f + m - 2.0 * f * sin2) * h
        quadratic = (3.0 / a ** 2) * h ** 2

        return float(gamma * (1.0 - linear + quadratic))

    @property
    def magnitude(self) -> float:
        """Gravity magnitude at the anchor, m/s^2. Always positive."""
        return self._magnitude

    @property
    def world_vector(self) -> np.ndarray:
        """
        (3,) the gravity ACCELERATION vector in ENU, pointing DOWN.

        Negative z: conventions.Frames.GRAVITY_DIRECTION is (0, 0, -1) because
        ENU's z is up and gravity pulls down.

        THIS IS ACCELERATION, NOT SPECIFIC FORCE. An accelerometer at rest reads
        +9.81 UP, because it measures the normal force holding it up, not the
        gravitational pull. That inversion is §7.1's subtraction —
        a_specific = a_kinematic - g_world — and it lives in GroundTruth so
        there is exactly one place to get the sign wrong.
        """
        return self._magnitude * np.array(
            conventions.Frames.GRAVITY_DIRECTION, dtype = float,
        )