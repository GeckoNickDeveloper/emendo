"""
Physical constants and model coefficients.

Unlike conventions.py, nothing here is a choice — these are measured or
standardized quantities. That makes provenance the important part: every block
below names the standard it came from, so a value can be re-verified without
guessing which edition it was copied from.

PROVENANCE MARKERS
    [VERIFY: <source>]   transcribed from a named standard; digits not yet
                         checked against the primary source.
    [VERIFIED: <how>]    an identity relating these constants has been computed
                         and closes. Read the scope note — most identities prove
                         MUTUAL CONSISTENCY, not agreement with the source. A
                         common-source transcription error closes just as well.
    [UNSOURCED]          chosen by us; needs justification or a citation.

Derived constants are written out rather than computed at import. A computed
value cannot be grepped, and this module must stay inert — it is imported by
every package in the project (§2.1) precisely because it does nothing. Each
derived value carries the identity that reproduces it; tests/test_physical.py
asserts them.
"""

# Imports

# Implementation
class Ellipsoid:                        # namespace, no instantiation
    """
    WGS-84 reference ellipsoid.

    Source: NIMA TR8350.2, 3rd ed., amendment 1 (2000).
      cross-check: https://en.wikipedia.org/wiki/World_Geodetic_System#WGS_84

    [VERIFY: TR8350.2] — the four DEFINING parameters are transcribed from
    memory. They are among the most reproduced numbers in geodesy, but no
    identity relates them to each other, so they cannot be self-checked. A
    single wrong digit here propagates into every derived value below AND into
    Gravity, silently.

    [VERIFIED: internal] — the two DERIVED parameters close against the
    defining pair:
        SEMI_MINOR_AXIS == SEMI_MAJOR_AXIS * (1 - FLATTENING)
        ECCENTRICITY_SQ == 2*FLATTENING - FLATTENING**2
    Scope: proves b and e^2 were derived correctly FROM a and f. Says nothing
    about whether a and f are right.
    """
    NAME               = "WGS-84"

    # Defining
    SEMI_MAJOR_AXIS    = 6378137.0              # a, m
    FLATTENING         = 1.0 / 298.257223563    # f, dimensionless
    GM                 = 3.986004418e14         # m^3/s^2, geocentric gravitational
                                                #   constant (incl. atmosphere)
    ANGULAR_VELOCITY   = 7.292115e-5            # omega, rad/s

    # Derived
    SEMI_MINOR_AXIS    = 6356752.314245         # b, m
    ECCENTRICITY_SQ    = 6.69437999014e-3       # e^2, dimensionless


class Gravity:                          # namespace, no instantiation
    """
    Normal gravity on and above the WGS-84 ellipsoid.

    Source: NIMA TR8350.2, 3rd ed., amendment 1 (2000), §4.
      cross-check: https://en.wikipedia.org/wiki/Theoretical_gravity#Somigliana_equation

    Somigliana, closed form, exact ON the ellipsoid:

        gamma(phi) = GAMMA_EQUATOR * (1 + K * sin^2 phi)
                                   / sqrt(1 - e^2 * sin^2 phi)

    Free-air, SECOND order, for altitude h above it:

        g(phi, h) = gamma(phi) * [ 1 - (2/a)(1 + f + M - 2 f sin^2 phi) h
                                     + (3/a^2) h^2 ]

    [VERIFIED: internal] — the Somigliana coefficient closes to ~1e-12:
        SOMIGLIANA_K == ((b * GAMMA_POLE) - (a * GAMMA_EQUATOR))
                        / (a * GAMMA_EQUATOR)
    Scope: proves GAMMA_EQUATOR, GAMMA_POLE, a and b agree with each other.
    Does NOT prove they match TR8350.2 — four values transcribed from one wrong
    source would close identically.

    [VERIFY: TR8350.2 §4] — GRAVITY_RATIO_M is NOT covered by the above. It has
    its own identity, which uses GM and ANGULAR_VELOCITY (constants the
    Somigliana check never touches), so it is an independent test:
        GRAVITY_RATIO_M == (ANGULAR_VELOCITY**2 * a**2 * b) / GM
    M appears only in the free-air term, so an error there scales WITH
    ALTITUDE — invisible near sea level, worst at AnchorRanges.ALTITUDE's
    50 km ceiling. Check before Tier 3.

    GAMMA_POLE exists SOLELY to make the Somigliana identity checkable. Nothing
    computes with it. Do not remove it as unused.

    WHY SECOND ORDER AND NOT THIRD — [VERIFIED: computed] at the 50 km ceiling:
        linear correction                    1.54e-1 m/s^2
        2nd-order term (kept)                1.81e-3 m/s^2
        3rd-order term (dropped)             1.89e-5 m/s^2
        anchor-fixed gravity (§5.7)          ~1e-3  m/s^2
        ellipsoid vs real geoid              ~1e-3  m/s^2
    Truncating at second order leaves ~1.9e-5, roughly 50x below the §5.7
    simplification already accepted, and the third-order coefficient is not in
    TR8350.2 — adding it would trade a citable constant for a derived one.
    Dropping the SECOND-order term would cost 1.8e-3, ~180x a tactical
    accelerometer's noise floor, as a constant offset indistinguishable from
    instrument bias.
    """
    GAMMA_EQUATOR      = 9.7803253359           # gamma_e, m/s^2
    GAMMA_POLE         = 9.8321849379           # gamma_p, m/s^2  (identity only)
    SOMIGLIANA_K       = 1.931852652410e-3      # K, dimensionless
    GRAVITY_RATIO_M    = 3.449786506841e-3      # M, dimensionless

    # [UNSOURCED] — sanity bounds for GravityModel.magnitude. A computed value
    # outside this is an implementation error, not an exotic anchor. Widened
    # past the true 9.7803..9.8322 surface span to admit the 50 km altitude
    # floor (~9.68). NOT a validation of the anchor, which AnchorRanges covers.
    MAGNITUDE_RANGE    = (9.6, 9.9)             # m/s^2

    # Standard gravity, ISO 80000-3. Exact by definition, not measured.
    #
    # DELIBERATELY SEPARATE from the Somigliana result. §8.5 and §6.4 both test
    # against "one g" as a DEGENERACY FLAG — a saturation below g, a
    # max_acceleration below g. That is a coarse sanity check answering "is this
    # config meaningless", not a measurement, and it must not move with the
    # anchor: the same profile.json would otherwise be flagged at one latitude
    # and not another. Two constants because they answer two questions.
    NOMINAL            = 9.80665                # m/s^2, exact


class Magnetic:                         # namespace, no instantiation
    """
    World Magnetic Model.

    Source: NOAA/NCEI + BGS, WMM2025.
      cross-check: https://www.ncei.noaa.gov/products/world-magnetic-model

    [VERIFY: installed pygeomag] — the epoch window MUST agree with the
    coefficient file bundled in the installed pygeomag, and that is not
    checkable by identity: it requires importing pygeomag and reading its
    model. Two independent things can move it — a new 5-year epoch (WMM2030
    lands 2029-12), or a pygeomag release shipping a different one.

    A date passing this check but rejected by pygeomag is a worse failure than
    either alone, because it surfaces deep inside the generator rather than at
    load. §13.4 pins pygeomag for exactly this reason: treat a pygeomag version
    bump as requiring re-verification of this block, not as a routine update.

    ── OPEN (deferred) ──────────────────────────────────────────────────────
    Reimplementing WMM in-tree, dropping the pygeomag dependency.

    FOR   The epoch window above is the one constant in this module whose
          provenance is a dependency rather than a standard. Embedding the
          coefficient table would make the model part of the hashable artifact
          (§13.4) instead of an external pin. It is tractable and verifiable:
          degree-12 Schmidt semi-normalized spherical harmonics, and NOAA
          publishes test vectors, so correctness is checkable rather than
          assumed.

    AGAINST  It is a correctness-critical numerical implementation in a library
          whose subject is not geomagnetism. Present benefit is ~zero: §5.8's
          default generator evaluates the field ONCE at the anchor, so pygeomag
          is called once per scenario and its per-point cost never appears.

    TRIGGER  Revisit if a position-varying magnetic generator is added — the
          first design in which per-sample cost, and thus pygeomag's scalar
          interface, actually matters. [PROBE: confirm whether pygeomag exposes
          a vectorized entry point before assuming it does not.] Until then,
          keep the dependency and the pin.
    ─────────────────────────────────────────────────────────────────────────
    """
    MODEL              = "WMM2025"
    EPOCH_START        = 2025.0                 # decimal year, inclusive
    EPOCH_END          = 2030.0                 # decimal year, exclusive

    # AuthoredData.date is a decimal year; this is the form __post_init__
    # consumes. AnchorRanges deliberately does NOT carry a DATE entry — this
    # window tracks the installed model, not a range we choose.
    EPOCH_WINDOW       = (EPOCH_START, EPOCH_END)

    # [VERIFY: WMM2025 technical report] — the model's own stated validity
    # ceiling. AnchorRanges.ALTITUDE tops out at 50 km, comfortably inside, but
    # the model's limit belongs with the model rather than with our bound.
    ALTITUDE_RANGE     = (-1000.0, 850_000.0)   # m above WGS-84 ellipsoid

    # [UNSOURCED] — sanity bounds on a computed field magnitude. Earth's
    # surface field spans roughly 22-67 uT; a result outside this is a units
    # error (nT left unconverted reads ~45000) or a frame error, not a real
    # anchor.
    MAGNITUDE_RANGE    = (20.0, 70.0)           # uT

    # WMM emits nT in NED. Both conversions happen inside the magnetic
    # generator and nowhere else (§5.8). The scale factor lives in
    # conventions.Units.NANOTESLA_TO_MICROTESLA; the frame flip is structural,
    # not numeric, so it has no constant.
    SOURCE_UNITS       = "nT"
    SOURCE_FRAME       = "NED"

class Dipoles:                          # namespace, no instantiation
    """
    The model of a magnetic dipole (ruling of 17 November 2026; v1.2.0).

    A uniformly magnetised cylinder whose every dimension is authored (§5.10),
    so the model itself needs no constant. The pole spheres of v1.1.0, and
    their fixed 1 cm^3 volume, are gone with it.

    FIELD-LINE TRACING (v1.2.0), for drawing only: the magnetometer reads the
    summed field and never these. A dipole's SIZE is max(length, diameter).
    [UNSOURCED] — all, chosen for a smooth drawing at modest cost.

    LINE_STEP: the spacing of a line's points, as a fraction of the distance
    to the nearest dipole's surface — fine near magnets, coarse far away,
    which follows how fast the field's direction turns.
    LINE_FLOOR: the smallest spacing, as a fraction of the nearest dipole's
    size, so a line keeps moving through faces and walls instead of slowing
    without end as it nears them.
    LINE_POINTS: the most points per traced half of a line.
    LINE_STAGE: lines are traced this many points at a time, and a line that
    has ended is not traced further; a cost bound, not a drawing setting.
    LINE_NULL: the field vanishes where |sum of B| falls below this fraction
    of the sum of |B| from each dipole: a cancellation, not a weak field.
    LINE_TOLERANCE: the integrator's relative tolerance; its absolute one is
    this times the smallest enabled dipole's size. A drawing needs no more.
    """
    LINE_STEP          = 0.05
    LINE_FLOOR         = 0.05
    LINE_POINTS        = 2_000
    LINE_STAGE         = 200
    LINE_NULL          = 1.0e-9
    LINE_TOLERANCE     = 1.0e-6

class Time:                             # namespace, no instantiation
    """
    Calendar conversions for the decimal-year form AuthoredData.date uses.

    Exact by definition — the Julian year is a defined unit, and it is the one
    WMM's decimal-year convention is built on. Not a measurement.
    """
    DAYS_PER_YEAR      = 365.25                 # Julian year, exact
    SECONDS_PER_DAY    = 86400.0                # exact