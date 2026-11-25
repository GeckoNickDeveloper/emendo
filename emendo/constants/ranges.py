"""
Permitted ranges for authored fields.

LAYER NOTE — everything here is a SCHEMA bound, not a runtime check. These
values answer "may an author declare this?", read by __post_init__ at
deserialization. They are never read by ConstraintChecker, which tests a
trajectory against the authored Limits, nor by any device. Editing a bound
here changes which files load, not which samples violate.

Consequence: narrowing a bound is a breaking change to the file format once
scenarios/library/ or profiles/library/ exist (§4.5, schema_version). Until
Tier 12 they are free to move.

Bounds exist to catch typos and physically absurd input. They are deliberately
loose — an over-tight bound blocks a legitimate scenario, which is the worse
failure. §4.10 reflects these into studio's form ranges.

Inclusive on both ends unless noted.

PROVENANCE MARKERS
    [VERIFY: <source>]  transcribed from a named standard; re-check the digits
                        against the primary source before publication.
    [UNSOURCED]         chosen by us. Plausible, not authoritative. Needs a
                        justification or a citation before any number derived
                        from it appears in a methods section.
Both are greppable. An unmarked constant is one whose value is structural
(a count, an index, an exact unit conversion) rather than empirical.
"""

# Imports

# Implementation
class LimitRanges:                      # namespace, no instantiation
    """
    Bounds on scenario.json's `limits` block (§4.2, §6.2).
    Authored values are the constraint thresholds; these bound the thresholds.

    [UNSOURCED] — all five. Chosen as "generously past any plausible IMU
    benchmarking scenario" rather than derived. Ceilings correspond roughly to
    a supersonic aircraft (velocity), a sounding rocket or crash test
    (acceleration), and a spin-stabilized projectile (angular rate). If a
    corpus scenario is ever rejected by one of these, the bound is wrong, not
    the scenario.
    """
    VELOCITY           = (0.0, 1_000.0)     # m/s     ~Mach 3
    ACCELERATION       = (0.0, 500.0)       # m/s^2   ~51 g
    LATERAL            = (0.0, 500.0)       # m/s^2
    JERK               = (0.0, 10_000.0)    # m/s^3
    ANGULAR_RATE       = (0.0, 100.0)       # rad/s   ~5700 deg/s

    # §6.4 — max_acceleration below one g is flagged as degenerate (a body in
    # free fall already exceeds it) but NOT rejected; the threshold is
    # Gravity.NOMINAL, and the flag is a warning, not a range violation.


class ZoneRanges:                       # namespace, no instantiation
    """
    Bounds on the Zone bounding box (§4.2).

    TWO bounds, two failure modes. EXTENT caps the box's SIZE; COORDINATE caps
    its POSITION. Without the second, an 800 m box centred 900 km from the
    anchor passes validation and then silently violates the local-tangent-plane
    assumption that §5.7's anchor-fixed gravity and §5.8's anchor-fixed field
    both rest on — a failure that produces plausible numbers rather than an
    error.

    [UNSOURCED] — both. COORDINATE is deliberately wider than EXTENT so a small
    box may sit legitimately offset from the anchor; the ratio is a judgement,
    not a derivation.
    """
    EXTENT             = (1.0, 1_000.0)        # m, per axis (max - min)
    COORDINATE         = (-1_000.0, 1_000.0)   # m, ENU, relative to anchor

    # Zone.__post_init__ tests min < max per axis, (max - min) within EXTENT,
    # and each endpoint within COORDINATE.


class AnchorRanges:                     # namespace, no instantiation
    """
    Bounds on AuthoredData.anchor (§4.4, §5.7, §5.8).

    LATITUDE and LONGITUDE are definitional, not chosen — they are the domain
    of the coordinate system. ALTITUDE is a modelling limit.

    [VERIFY: NIMA TR8350.2 3rd ed. §4] — the ALTITUDE ceiling is set where the
    2nd-order free-air expansion in Gravity remains accurate to ~3e-5 m/s^2.
    Confirm the truncation figure when the Somigliana coefficients are checked.

    DATE is deliberately NOT here: its window is Magnetic.EPOCH_WINDOW, which
    must track the installed pygeomag rather than a range we choose.
    """
    LATITUDE           = (-90.0, 90.0)      # deg
    LONGITUDE          = (-180.0, 180.0)    # deg
    ALTITUDE           = (0.0, 50_000.0)    # m above WGS-84 ellipsoid

class FieldLineRanges:                  # namespace, no instantiation
    """
    The field-lines query (v1.2.0): what studio may ask to be drawn.

    REACH, m: a line stops once it is farther than this from the surface of
    every enabled dipole. LINES are the seeds per section, SECTIONS the
    concentric circles they sit on, on each dipole's central disc:
    choices, not ranges.

    [UNSOURCED] — REACH and the defaults. 1 cm is the finest drawing worth
    asking for, and 100 m is far past any useful one for magnets of up to
    10 m.
    """
    REACH              = (0.01, 100.0)      # m, from the surface
    LINES              = (4, 6, 8, 12)      # per section
    SECTIONS           = (1, 2, 3)          # concentric circles
    DEFAULT_REACH      = 1.0
    DEFAULT_LINES      = 8
    DEFAULT_SECTIONS   = 2

class TimelineRanges:                   # namespace, no instantiation
    """
    Bounds on authored Timelines (§4.4).

    [UNSOURCED] — DURATION and KEYFRAME_COUNT ceilings are memory-and-patience
    limits, not physics. MIN_KEYFRAME_SPACING is a float-comparison epsilon.
    """
    DURATION           = (1.0e-3, 3_600.0)     # s, AuthoredData.duration, rests included
    KEYFRAME_COUNT     = (2, 10_000)           # per Timeline

    # RULING OPEN (§5.4) — the lower bound is 2 because §13.1's corpus includes
    # two-keyframe trajectories, but a quintic spline (k=5) needs 6 knots. The
    # policy for that gap is undecided: pad with collinear keyframes, raise, or
    # degrade the order. Whichever is chosen, this bound stays 2 and the policy
    # lives in the kinematic generator, not here.

    MIN_KEYFRAME_SPACING = 1.0e-6              # s, strictly-increasing epsilon

    # C5. Each rest phase (Rest.before, Rest.after); 0 is no rest. The total,
    # rests included, is bounded by DURATION.
    REST               = (0.0, 3_600.0)        # s

    # Hard-iron timeline values (AuthoredData.hard_iron), uT per axis, body
    # frame. Moved from SensorRanges with the field itself: hard iron is
    # authored in the scenario now, not declared by the instrument.
    HARD_IRON          = (-500.0, 500.0)

class DipoleRanges:                     # namespace, no instantiation
    """
    Bounds on authored dipoles (AuthoredData.dipoles), uniformly magnetised
    cylinders since v1.2.0.

    HEADING and DIP place the south-to-north axis as a compass needle: heading
    clockwise from north, high end exclusive (360 is 0); dip below the
    horizontal, both ends included.

    DIAMETER and LENGTH: ceiling by ruling, 10 m. [UNSOURCED] The 1 mm floor
    keeps the closed form away from a degenerate cylinder.

    INTENSITY is |B| at the cylinder's centre, strictly positive, and also the
    most a dipole adds anywhere (the cap). Ceiling by ruling: 5 T is past any
    permanent magnet. Small neodymium magnets read 1e5-1e6 uT there.

    [UNSOURCED] MAX_COUNT: a malformed file must not ask for an unbounded sum
    per sample; 32 is generous for a test scenario.
    """
    HEADING            = (0.0, 360.0)       # deg, high exclusive
    DIP                = (-90.0, 90.0)      # deg
    DIAMETER           = (1.0e-3, 10.0)     # m
    LENGTH             = (1.0e-3, 10.0)     # m
    INTENSITY          = (0.0, 5.0e6)       # uT, low exclusive
    MAX_COUNT          = 32

class SamplingRanges:                   # namespace, no instantiation
    """
    Bounds on profile.json's `sampling` block (§4.3, §8.3).

    [UNSOURCED] — FREQUENCY spans hobby IMUs to high-rate test equipment.
    OVERSAMPLING and RATE_DIVISOR ceilings are set by the filter-stability
    argument below rather than by any instrument.
    """
    FREQUENCY          = (1.0, 10_000.0)    # Hz, output rate
    OVERSAMPLING       = (1, 64)            # int, shared across devices
    RATE_DIVISOR       = (1, 64)            # int, per-device (§8.6)

    # [UNSOURCED] Butterworth order for the anti-alias filter. Floor 1 because
    # a first-order filter is a legitimate thing to study even though it aliases
    # badly; ceiling 10 because SOS form stays well conditioned there and higher
    # orders buy little — the residual aliased power is ~4.8% at order 8 and
    # falls slowly from there.
    FILTER_ORDER       = (1, 10)

    # Total decimation = oversampling * rate_divisor, so the worst case is
    # 4096x. The §8.3 anti-alias filter MUST use second-order sections at that
    # ratio; ba form blows up numerically. The bound and the SOS requirement
    # are the same decision seen from two sides — raising either factor's
    # ceiling without re-checking filter conditioning is a defect.
    MAX_TOTAL_DECIMATION = 4_096            # structural: the product above


class SensorRanges:                     # namespace, no instantiation
    """
    Bounds on per-sensor fields (§4.3, §8.5).

    Keyed by channel because the fields carry CHANNEL units — a saturation of
    16 is reasonable in g but absurd in rad/s. Keys match Units.NOISE_DENSITY
    in _conventions.py and Device.channel.

    [UNSOURCED] — all. Derived from the span of commercially available parts
    (MEMS consumer through tactical grade) as remembered, not from a datasheet
    survey. The accelerometer ceiling covers shock-rated parts; the
    magnetometer range is set relative to Earth's 20-70 uT surface field.
    A datasheet survey would firm these up and is worth doing before Tier 12.
    """
    SATURATION = {                          # symmetric, |x| clipped at this
        "accelerometer": (1.0e-2, 2.0e3),   # m/s^2   ~1e-3 g .. ~200 g
        "gyroscope":     (1.0e-3, 1.0e2),   # rad/s   ~0.06 .. ~5700 deg/s
        "magnetometer":  (1.0, 1.0e4),      # uT      Earth field is 20..70
    }

    BIAS = {                                # per-axis, signed
        "accelerometer": (-10.0, 10.0),     # m/s^2
        "gyroscope":     (-1.0, 1.0),       # rad/s
    }

    # C7. Gyroscope bias drift, b(t) = bias + bias_drift * t, clamped per axis
    # at +/- bias_limit. [UNSOURCED] DRIFT: 1e-3 rad/s^2 is ~0.06 deg/s gained
    # per second, generous for MEMS warm-up. LIMIT: the gyroscope's own BIAS
    # ceiling, since the clamp is a ceiling on the bias.
    GYRO_BIAS_DRIFT    = (-1.0e-3, 1.0e-3)  # rad/s^2, per axis, signed
    GYRO_BIAS_LIMIT    = (0.0, 1.0)         # rad/s, applies to every axis
    
    SOFT_IRON_ELEMENT  = (-10.0, 10.0)      # dimensionless, 3x3 entry


class NoiseRanges:                      # namespace, no instantiation
    """
    Bounds on NoiseConfig subclass fields (§8.4.1).

    DENSITY is units/sqrt(Hz) in the channel's unit — never a per-realization
    standard deviation. Channel-keyed for the same reason as SensorRanges.
    Lower bounds are non-zero: a zero-density process is NullNoiseConfig, which
    is a different kind, not a degenerate parameterization.

    [UNSOURCED] — all. DENSITY spans roughly navigation-grade (lower) to poor
    consumer MEMS (upper) as remembered from datasheet noise-density figures.
    These bounds gate what a profile may declare, so an over-tight lower bound
    would block a high-grade instrument; they are set wide for that reason.
    A datasheet survey belongs with SensorRanges' and should cover both.

    F_REF, F_LOW, F_HIGH are frequency-domain housekeeping, not instrument
    properties; their bounds are structural (positive, below any plausible
    oversampled Nyquist).
    """
    DENSITY = {
        "accelerometer": (1.0e-8, 1.0e-1),  # (m/s^2)/sqrt(Hz)
        "gyroscope":     (1.0e-9, 1.0e-2),  # (rad/s)/sqrt(Hz)
        "magnetometer":  (1.0e-6, 1.0e1),   # uT/sqrt(Hz)
    }

    F_REF              = (1.0e-3, 1.0e4)    # Hz, density reference point
    F_LOW              = (1.0e-6, 1.0e3)    # Hz, plateau corner (pink, brown)
    F_HIGH             = (1.0e-3, 1.0e5)    # Hz, rolloff corner (blue, violet)

    # C7. A compound noise (`noises`) sums at least two processes; a single one
    # is declared with `noise`. Structural, not instrument data.
    MIN_COMPONENTS     = 2

    # Three ORDERING constraints these bounds cannot express. Two live in
    # NoiseConfig.__post_init__:
    #     f_low  < f_ref                          (pink, brown)
    #     f_ref  < f_high                         (blue, violet)
    # The third CANNOT:
    #     f_ref <= oversampled Nyquist            (frequency * oversampling / 2)
    # It needs SamplingConfig, which NoiseConfig has no reference to, so it is
    # enforced at Device construction. This is the first validation in the
    # project that crosses a config boundary — NoiseConfig.__post_init__ is
    # therefore NOT the complete statement of noise validity.


class MetricRanges:                     # namespace, no instantiation
    """
    Constants for §11's attitude metrics.

    NOT authored bounds. These are the DEFINITIONS the published numbers are
    computed against, so a paper citing "convergence time from emendo" is
    citing these values. That makes them the most citation-sensitive constants
    in the project.

    [UNSOURCED] — all but the NEES bounds. A 1 degree threshold and a 1 second
    hold window are conventional in the AHRS literature in the loose sense that
    comparable figures appear widely, but there is no standard to point at, and
    the private-dataset problem this library exists to fix is exactly why no
    consensus exists. Before publication these need either a defensible
    argument or a survey of what comparable papers use — and if the survey
    finds no agreement, that finding is itself a result worth stating. The
    same holds for v1.3.0's three thresholds (dynamic, dipole, gimbal).
    """
    CONVERGENCE_THRESHOLD = 0.017453292519943295   # rad, exactly 1.0 deg
    CONVERGENCE_WINDOW    = 1.0                    # s, error must stay below
                                                   #   threshold this long
    STEADY_STATE_FRACTION = 0.2                    # final fraction of the run
                                                   #   averaged for steady state

    # Convergence is the FIRST t where error stays below threshold for the whole
    # window — not the first t where it dips below. A filter that touches 0.9 deg
    # and diverges has not converged. Reporting the dip is the common error in
    # the literature this library exists to make comparable.

    # v1.3.0 (§11.6, §11.7). Defaults of evaluate's keyword arguments: what
    # counts as disturbed depends on the study, so the caller may change them
    # and the report records the values used.
    DYNAMIC_THRESHOLD     = 1.0                    # m/s², |acc_kinematic_body|
                                                   #   above which a sample is
                                                   #   dynamic
    DIPOLE_THRESHOLD      = 1.0                    # µT, |dipole field| above
                                                   #   which a sample is disturbed
    GIMBAL_LIMIT          = 1.4835298641951802     # rad, exactly 85.0 deg: |pitch|
                                                   #   beyond which roll and yaw
                                                   #   are left out

    # §11.8. Two-sided 95 % chi-square bounds for 3 degrees of freedom: a
    # consistent filter's NEES falls inside them 95 % of the time. Statistics,
    # not a choice, and therefore sourced:
    #     scipy.stats.chi2.ppf((0.025, 0.975), NEES_DOF)
    NEES_DOF              = 3                      # an attitude's degrees of freedom
    NEES_BOUNDS           = (0.21579528262389785, 9.348403604496148)


class Epsilons:                         # namespace, no instantiation
    """
    Degeneracy thresholds. Not ranges — these are the magnitudes below which a
    quantity is treated as zero rather than normalized. Each guards a division
    by something that legitimately reaches zero.

    [UNSOURCED] — all. Set well above float64 noise and well below any
    physically meaningful value, which is a wide gap; the exact placement
    within it is arbitrary. Each is a candidate for a sensitivity check: if a
    corpus result changes when one is moved by an order of magnitude, that
    scenario is degenerate and the finding belongs in its documentation.
    """
    # §6.4 — lateral acceleration is the component of a perpendicular to v,
    # which is undefined at rest. Below this speed lateral accel is reported as
    # zero rather than as a large spurious value.
    VELOCITY           = 1.0e-3             # m/s

    # §5.6 — velocity_aligned derives attitude from the velocity direction and
    # falls back down the derivative chain where it vanishes:
    #   |v| > FALLBACK_VELOCITY      -> align to velocity
    #   |a| > FALLBACK_ACCELERATION  -> align to acceleration
    #   |j| > FALLBACK_JERK          -> align to jerk
    #   otherwise                    -> identity
    # The endpoint case uses one-sided limits; the final endpoint requires a
    # sign flip on the acceleration rung (known defect, already fixed).
    FALLBACK_VELOCITY     = 1.0e-6          # m/s
    FALLBACK_ACCELERATION = 1.0e-6          # m/s^2
    FALLBACK_JERK         = 1.0e-6          # m/s^3

    # Quaternion norm drift tolerance before renormalization is considered a
    # defect rather than float noise.
    QUATERNION_NORM    = 1.0e-9             # dimensionless

    # §10.5 — evaluate subsamples every grid onto the slowest channel and
    # checks that the times it picked are the slowest channel's times. A grid
    # built by linspace and sliced agrees to float64 noise; anything larger is
    # a grid that does not nest. Set by ruling (B1 / C1), not unsourced.
    GRID_ALIGNMENT     = 1.0e-9             # s
    
    # §5.10 — a cylinder's field is singular, logarithmically, on the rims of
    # its faces, where the complementary modulus kc of Derby-Olbert's elliptic
    # integrals reaches 0. kc^2 is floored here so the field stays finite; the
    # dipole's cap clips what comes out.
    DIPOLE_RIM         = 1.0e-12            # dimensionless, kc^2