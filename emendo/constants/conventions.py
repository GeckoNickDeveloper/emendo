"""
Frame, unit and representation conventions.

Everything here is a choice, not a fact. Each one is load-bearing: a reader who
disagrees with any single constant below will misread every published array.
§4.8 requires the ones marked PUBLISHED to be echoed into output metadata, so a
consumer never has to infer them.

Two entries are open rulings, marked RULING. They carry a working default so
Tier 1 is not blocked, but they must be confirmed before a corpus is generated.
"""

# Imports

# Implementation
class Frames:                           # namespace, no instantiation
    """
    Coordinate frames. PUBLISHED (§4.8) — every one of these must appear in
    output metadata, because a consumer who assumes a different convention will
    misread every array in the file and get plausible numbers while doing it.
    """
    WORLD              = "ENU"          # x East, y North, z Up
    BODY               = "FLU"          # x Forward, y Left, z Up
    BODY_AXES          = ("forward", "left", "up")
    HANDEDNESS         = "right"        # both frames

    # FLU, NOT the aerospace FRD. Deliberate, and the reason is consistency
    # with the world frame: ENU is z-up and right-handed, so a z-up body frame
    # means both frames agree on which way is up, and a level east-facing body
    # has an identity rotation. Pairing a z-up world with a z-down body is the
    # mixed-convention trap §5.8 exists to prevent, one level up.
    #
    # An aerospace reader WILL expect FRD (x Forward, y Right, z Down) and will
    # read every gyro sign backwards if they assume it. That is why BODY is
    # published rather than documented.
    #
    # [VERIFIED: probed] VelocityAlignedAttitudeGenerator builds the triad as
    # y = up x forward, z = forward x y. Flying east that gives y = (0,1,0) =
    # north = the pilot's LEFT, and z = (0,0,1) = up. Confirmed numerically
    # rather than asserted; the cross-product ORDER is what decides it, and
    # swapping it mirrors the body frame and inverts every gyro sign.

    # §7.1 — the ONLY place a world<->body crossing occurs is
    # GroundTruth.evaluate, via Rotation.apply(..., inverse=True). Four call
    # sites, no others. A .apply outside _ground_truth.py is a defect by
    # inspection, which makes it the cheapest invariant in the project to grep
    # for in CI.
    GRAVITY_DIRECTION  = (0.0, 0.0, -1.0)   # world; magnitude from physical.py

    # ENU, not NED. Heading is measured from EAST toward NORTH — counter-
    # clockwise seen from above — NOT from north clockwise. Aerospace texts
    # assume NED, and their heading differs by psi_NED = 90 deg - psi_ENU.
    # Anyone cross-checking a result against such a text needs that relation,
    # so it lives here rather than in whichever file rediscovers it.
    HEADING_REFERENCE  = "east"
    HEADING_POSITIVE   = "counter-clockwise"


class Angles:                           # namespace, no instantiation
    AUTHORED           = "deg"          # scenario.json — human-facing
    INTERNAL           = "rad"          # everywhere past the serializer
    PUBLISHED          = "rad"

    # §5.5 — intrinsic (body-fixed, successive) rotations. scipy spelling is
    # uppercase for intrinsic, lowercase for extrinsic; they are NOT the same.
    EULER_SEQUENCE     = "ZYX"          # scipy: Rotation.from_euler("ZYX", ...)
    EULER_INTRINSIC    = True
    # Applied as yaw (about body z), then pitch (about new y), then roll
    # (about new x). AuthoredData.attitude stores (roll, pitch, yaw) — the
    # HUMAN order — so the serializer reverses before handing scipy a sequence.
    AUTHORED_ORDER     = ("roll", "pitch", "yaw")
    SEQUENCE_ORDER     = ("yaw", "pitch", "roll")


class Quaternions:                      # namespace, no instantiation
    # PUBLISHED. §5.5 requires order and sign rule in metadata.
    ORDER              = "wxyz"         # scalar FIRST — the AHRS-literature
                                        #   convention, and what an estimator
                                        #   author will assume of q_ref
    DIRECTION          = "world->body"  # Reference.quat_ref; note this is the
                                        #   INVERSE of AttitudeGenerator.rotation,
                                        #   which is body->world (§5.5)

    # scipy stores scalar-LAST internally. Do not reorder by hand — scipy>=1.14
    # takes the flag, and pyproject floors at 1.17:
    #     r.as_quat(scalar_first=True)
    #     Rotation.from_quat(q, scalar_first=True)
    SCIPY_SCALAR_FIRST = True

    # RULING (§5.5) — q and -q are the same rotation; the published array must
    # pick one. Two candidates, and they differ on any run passing through w=0.
    #
    #   "positive_scalar"  force w >= 0 at every sample. Stateless, trivially
    #                      reproducible, but flips sign mid-array at w=0. Metrics
    #                      survive (geodesic error is sign-invariant); plots and
    #                      any estimator seeded from q_ref[0] do not.
    #   "continuity"       canonicalize sample 0 to w >= 0, then enforce
    #                      dot(q[i], q[i-1]) >= 0 forward. No mid-array flip.
    #                      Sequential, but it is a batch op, so free.
    #
    # Default below is the recommendation: continuity strictly dominates —
    # same cost, no discontinuity. Confirm before Tier 2.
    SIGN_RULE          = "continuity"
    SIGN_SEED          = "positive_scalar"   # applied to sample 0 only


class Channels:                         # namespace, no instantiation
    """
    The three sensor channels. INTERNAL — structural, not an authored choice.

    These exact strings are the keys of Units.NOISE_DENSITY, SensorRanges.*,
    NoiseRanges.DENSITY, the return of Device.channel, and the field order of
    IMUConfig. Five places that must agree; naming them once is what makes a
    typo a load-time failure instead of a KeyError inside device construction.

    ORDER IS LOAD-BEARING — it is IMUConfig's field order, and therefore §8.7's
    level-2 seed spawn order. Reordering this tuple changes every published
    array. It is not alphabetical and must not be sorted.
    """
    ALL = (
        "accelerometer",
        "gyroscope",
        "magnetometer",
    )

    # The same three, as an estimator names them (BaseEstimator.USES and
    # .SKIPPABLE, §12). Short because they are the keyword names of
    # BaseEstimator.update; in ALL's order, so zip(ALL, ESTIMATOR) pairs them.
    ESTIMATOR = (
        "accel",
        "gyro",
        "mag",
    )

class Units:                            # namespace, no instantiation
    # PUBLISHED (§4.8). Device.units returns the matching entry.
    POSITION           = "m"
    VELOCITY           = "m/s"
    ACCELERATION       = "m/s^2"
    JERK               = "m/s^3"

    SPECIFIC_FORCE     = "m/s^2"        # accelerometer channel
    ANGULAR_RATE       = "rad/s"        # gyroscope channel
    MAGNETIC_FIELD     = "uT"           # magnetometer channel

    TIME               = "s"
    FREQUENCY          = "Hz"

    # Noise density is per-root-hertz in the CHANNEL's unit (§8.4.1), never a
    # per-realization standard deviation.
    NOISE_DENSITY      = {
        "accelerometer": "m/s^2/sqrt(Hz)",
        "gyroscope":     "rad/s/sqrt(Hz)",
        "magnetometer":  "uT/sqrt(Hz)",
    }

    # WMM emits nT. §5.8 keeps the conversion inside the magnetic generator;
    # this is the factor it uses, so the number has one home.
    NANOTESLA_TO_MICROTESLA = 1.0e-3


class Spectral:                         # namespace, no instantiation
    # RULING (§8.4.3) — one bit, and it changes every noise realization.
    #
    # Colored noise is synthesized by shaping an rfft spectrum. For EVEN n the
    # bin at index n//2 is Nyquist and must be real for the inverse transform to
    # be real, so it cannot carry independent phase like every other bin. Drawing
    # it anyway makes even-n and odd-n draws differ in variance and in how many
    # independent degrees of freedom they contain — a silent n-dependence in a
    # library whose §8.4.3 contract is that a realization depends on
    # (seed, oversampled rate, n) and nothing else.
    #
    # Zeroing it costs one bin of power out of n//2, at the extreme band edge,
    # which the §8.3 anti-alias filter removes in the next stage regardless.
    NYQUIST_BIN        = "zero"         # "zero" | "real"

    # DC is not noise. A nonzero mean is bias, which is its own stage (§8.3
    # _apply_offsets) with its own parameters (§8.4.5). Leaving DC in the noise
    # draw would give every realization a random offset that no config declares.
    DC_BIN             = "zero"

    # §8.4.1 — density is referenced at f_ref; the shaping exponent is applied
    # as (f / f_ref) ** EXPONENT, with the plateau/rolloff corner at f_low or
    # f_high. Stated here so the six Noise implementations share one formula.
    DENSITY_REFERENCE  = "f_ref"
    SHAPING            = "amplitude"    # exponent applies to AMPLITUDE spectrum,
                                        #   not power. pink => -0.5, brown => -1.0