"""Named constants for the generation layer.

§2.7 forbids hardcoded values. `constraints/_constants.py` is the single block
for *limit* ranges; this module is its generation-side counterpart, holding
every enumeration, range and epsilon the generators validate against.

It exists as a separate module rather than living in `constraints/_constants.py`
because §2.1 forbids `generators/` from importing `constraints/`. Both the
dataclass defaults and their validators read from here, so a generation setting
can never disagree with itself (§2.7), and the concrete generators read the same
names, so §5.3's rule — no name validated against a list that is not the thing
doing the resolution — holds across the module boundary.
"""

from __future__ import annotations

# --- orientation mode (§5.6) ------------------------------------------------

ORIENTATION_MODE_INDEPENDENT = "independent"
ORIENTATION_MODE_VELOCITY_ALIGNED = "velocity_aligned"

ORIENTATION_MODES: tuple[str, ...] = (
    ORIENTATION_MODE_INDEPENDENT,
    ORIENTATION_MODE_VELOCITY_ALIGNED,
)

# --- endpoint conditions (§5.4) ---------------------------------------------

ENDPOINT_CLAMPED = "clamped"
ENDPOINT_NATURAL = "natural"

ENDPOINT_CONDITIONS: tuple[str, ...] = (ENDPOINT_CLAMPED, ENDPOINT_NATURAL)

# --- spline order (§5.4) ----------------------------------------------------

#: Both are required, not one: cubic and quintic through identical keypoints is
#: what makes §3.1's comparison real. Only odd orders admit the symmetric
#: endpoint-condition split implemented in `_spline_kinematic_generator`.
SUPPORTED_SPLINE_ORDERS: tuple[int, ...] = (3, 5)

DEFAULT_SPLINE_ORDER = 5

#: Minimum keyframe count for an interpolating spline of the given order.
#:
#: An interpolating spline on ``n`` sites with ``k`` odd and ``(k-1)/2``
#: endpoint conditions per end poses ``n + k - 1`` conditions on ``n + k - 1``
#: B-spline coefficients: the system is square for every ``n >= 2``, so the
#: "``k = 5`` requires six knots" rule applies only to scipy's *default* knot
#: placement, which emendo never uses because it always supplies explicit
#: endpoint conditions. The one exception is the all-natural quintic, whose
#: colocation matrix is singular at two sites.
MINIMUM_KNOTS = 2
MINIMUM_KNOTS_OVERRIDES: dict[tuple[int, str, str], int] = {
    (5, ENDPOINT_NATURAL, ENDPOINT_NATURAL): 3,
}


def minimum_knots(order: int, start: str, end: str) -> int:
    """Keyframe count below which a spline of this configuration is singular."""
    return MINIMUM_KNOTS_OVERRIDES.get((order, start, end), MINIMUM_KNOTS)


# --- Euler convention (§5.5) ------------------------------------------------

#: Lowercase is *extrinsic*, equivalent to intrinsic Z-Y-X with the angle order
#: reversed. Array columns are therefore (roll, pitch, yaw), and the rotation
#: maps body -> world.
EULER_SEQUENCE = "xyz"
EULER_DEGREES = True

#: Recorded in output metadata (§13.2) so a consumer never has to infer it.
EULER_CONVENTION = "extrinsic xyz (roll, pitch, yaw), degrees, body->world"
QUATERNION_ORDER = "scalar_last (x, y, z, w)"
QUATERNION_SIGN_CONVENTION = "non_negative_scalar"
QUATERNION_FRAME = "world->body"

# --- anchor (§4.2, §4.10) ---------------------------------------------------

#: §4.10 lists the anchor latitude range among `constraints/_constants.py`'s
#: field ranges, but the object that validates the anchor is `GeneratorData`,
#: and §2.1 forbids it from importing `constraints/`. §4.10's own binding rule —
#: every entry derived from the thing that does the resolution — puts the
#: constant here. Recorded as a divergence.
ANCHOR_LATITUDE_RANGE: tuple[float, float] = (-90.0, 90.0)
ANCHOR_LONGITUDE_RANGE: tuple[float, float] = (-180.0, 180.0)

# --- field units (§5.7) -----------------------------------------------------

#: Chosen once and stated in the metadata. Microtesla, because it is the unit
#: magnetometer datasheets quote noise densities in, which is what makes a
#: profile's noise declaration readable against a part's spec sheet.
FIELD_UNITS = "uT"
NANOTESLA_PER_MICROTESLA = 1e3

# --- numerical thresholds ---------------------------------------------------

#: Tolerance on the domain bound check (§5.2). Absolute, in seconds; the grid is
#: built by `linspace` against the same endpoints, so this only absorbs the last
#: ulp of a derived duration.
TIME_EPSILON = 1e-12

#: §5.6's fallback chain. Deliberately tight: the tangent direction stays
#: accurate in double precision far below any physically meaningful speed, so
#: the fallback fires only where the velocity is genuinely extinct.
VELOCITY_EPSILON = 1e-9
ACCELERATION_EPSILON = 1e-9
JERK_EPSILON = 1e-9

#: Gimbal-lock guard, applied to ``1 - u_z**2`` where ``u`` is the unit tangent.
#: Yaw is undefined when the tangent approaches world up (§5.6).
GIMBAL_LOCK_EPSILON = 1e-12