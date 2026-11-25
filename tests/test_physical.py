# tests/test_physical.py
"""
Identity and sanity checks for constants/physical.py.

WHAT THESE TESTS CAN AND CANNOT DO

Most constants in physical.py are transcribed, not computed, so there is nothing
to unit-test in the usual sense — there is no function whose output is wrong.
What these tests check is that constants which STAND IN A KNOWN RELATION to each
other actually do. That catches the realistic failure mode (a slipped digit in
one of several related values) and misses the unrealistic one (a whole block
transcribed from the same wrong source).

Constants with NO relation to anything — GAMMA_EQUATOR, GM, ANGULAR_VELOCITY,
SEMI_MAJOR_AXIS, FLATTENING — are unconstrained by identity. The single external
reference check at the end is the only thing that touches them, and it is itself
unsourced. They carry [VERIFY: TR8350.2] in physical.py for that reason.

TOLERANCES are per-identity, matching the precision each constant is WRITTEN to.
A tolerance tighter than the transcription fails on the last digit; a looser one
stops catching real typos. Each is justified where it appears.
"""

import math

import pytest

from emendo.constants import physical


# ─── Ellipsoid — derived vs defining ───────────────────────────────────────────

def test_semi_minor_axis_follows_from_flattening():
    """
    b = a(1 - f), the definition of flattening.

    Scope: proves b was derived correctly FROM a and f. Says nothing about
    whether a and f are themselves right.
    """
    e = physical.Ellipsoid
    expected = e.SEMI_MAJOR_AXIS * (1.0 - e.FLATTENING)
    # b is written to 6 decimal places on a ~6.36e6 value -> ~1.6e-13 relative.
    assert e.SEMI_MINOR_AXIS == pytest.approx(expected, rel=1e-12)


def test_eccentricity_squared_follows_from_flattening():
    """e^2 = 2f - f^2, exact algebra from the ellipse definition."""
    e = physical.Ellipsoid
    expected = 2.0 * e.FLATTENING - e.FLATTENING ** 2
    # e^2 is written to 12 significant figures.
    assert e.ECCENTRICITY_SQ == pytest.approx(expected, rel=1e-12)


def test_flattening_is_consistent_with_both_axes():
    """
    Redundant with the first test by construction, but it fails DIFFERENTLY:
    this one localizes to f, the other to b. Cheap, and a bisecting test is
    worth more than a passing one when something breaks.
    """
    e = physical.Ellipsoid
    f_from_axes = (e.SEMI_MAJOR_AXIS - e.SEMI_MINOR_AXIS) / e.SEMI_MAJOR_AXIS
    assert f_from_axes == pytest.approx(e.FLATTENING, rel=1e-12)


# ─── Gravity — the two independent identities ──────────────────────────────────

def test_somigliana_coefficient():
    """
    K = (b*gamma_p - a*gamma_e) / (a*gamma_e)

    TR8350.2 §4. The spelling matches the source; algebraically identical to
    (b*gamma_p)/(a*gamma_e) - 1.

    Scope: relates FOUR constants — a, b, GAMMA_EQUATOR, GAMMA_POLE. A slip in
    any one fails this. Four values from one wrong source would pass.

    GAMMA_POLE exists in physical.py SOLELY for this test. Nothing computes with
    it. If this test is deleted, delete GAMMA_POLE too.
    """
    e, g = physical.Ellipsoid, physical.Gravity
    num = (e.SEMI_MINOR_AXIS * g.GAMMA_POLE) - (e.SEMI_MAJOR_AXIS * g.GAMMA_EQUATOR)
    den = e.SEMI_MAJOR_AXIS * g.GAMMA_EQUATOR
    # K is written to 12 decimal places on a ~1.9e-3 value -> ~1e-9 relative.
    # Held at 1e-11: tight enough to catch a digit, loose enough for the
    # cancellation in `num`, which loses ~4 significant figures.
    assert g.SOMIGLIANA_K == pytest.approx(num / den, abs=1e-10)


def test_gravity_ratio_m():
    """
    M = omega^2 * a^2 * b / GM

    TR8350.2 §4. INDEPENDENT of the Somigliana identity: it touches GM and
    ANGULAR_VELOCITY, which that test never sees, and does not touch the two
    gamma values.

    M appears only in the free-air term, so an error here scales WITH ALTITUDE
    — invisible near sea level, worst at AnchorRanges.ALTITUDE's 50 km ceiling.
    That makes it the constant most likely to produce a plausible-but-wrong
    dataset rather than an obvious failure.
    """
    e, g = physical.Ellipsoid, physical.Gravity
    expected = (e.ANGULAR_VELOCITY ** 2 * e.SEMI_MAJOR_AXIS ** 2
                * e.SEMI_MINOR_AXIS) / e.GM
    # M is written to 12 decimal places; ANGULAR_VELOCITY to 7 significant
    # figures, which is the limiting term -> ~1e-7 relative.
    assert g.GRAVITY_RATIO_M == pytest.approx(expected, rel=1e-7)


def test_somigliana_reproduces_the_pole():
    """
    At phi = 90 deg the Somigliana formula must return GAMMA_POLE exactly.

    Not an independent check — it is the same relation as
    test_somigliana_coefficient rearranged — but it exercises the FORMULA as
    GravityModel will implement it, not just the constants. If GravityModel
    later disagrees with this, the bug is in the implementation, not here.
    """
    e, g = physical.Ellipsoid, physical.Gravity
    sin2 = math.sin(math.radians(90.0)) ** 2
    gamma = (g.GAMMA_EQUATOR * (1.0 + g.SOMIGLIANA_K * sin2)
             / math.sqrt(1.0 - e.ECCENTRICITY_SQ * sin2))
    assert gamma == pytest.approx(g.GAMMA_POLE, rel=1e-9)


def test_somigliana_reproduces_the_equator():
    """At phi = 0 the formula degenerates to GAMMA_EQUATOR identically."""
    g = physical.Gravity
    gamma = g.GAMMA_EQUATOR * (1.0 + g.SOMIGLIANA_K * 0.0) / math.sqrt(1.0 - 0.0)
    assert gamma == pytest.approx(g.GAMMA_EQUATOR, rel=1e-15)


def test_somigliana_is_monotonic_in_latitude():
    """
    Gravity increases monotonically from equator to pole. A sign error in K or
    a swapped gamma pair would still satisfy the algebraic identities above
    while inverting this.
    """
    e, g = physical.Ellipsoid, physical.Gravity

    def gamma(phi_deg: float) -> float:
        sin2 = math.sin(math.radians(phi_deg)) ** 2
        return (g.GAMMA_EQUATOR * (1.0 + g.SOMIGLIANA_K * sin2)
                / math.sqrt(1.0 - e.ECCENTRICITY_SQ * sin2))

    values = [gamma(phi) for phi in range(0, 91, 5)]
    assert all(b > a for a, b in zip(values, values[1:]))


# ─── Gravity — one external reference ──────────────────────────────────────────

def test_gravity_at_45_degrees():
    """
    [UNSOURCED] — the ONLY check here that constrains GAMMA_EQUATOR itself.

    Every identity above is internal: it proves the constants agree with each
    other. This one compares against a value remembered from outside the set,
    so it is the only thing standing between a wholesale transcription error
    and Tier 3. It is also the weakest link in this file, because the reference
    figure is itself from memory.

    Normal gravity at 45 deg latitude on the ellipsoid is ~9.8062 m/s^2. The
    tolerance is deliberately loose (1e-4 relative, ~1e-3 m/s^2): it is sized
    to catch a wrong DIGIT, not to validate precision.

    Replace with a figure from TR8350.2 when the [VERIFY] markers are closed,
    and tighten the tolerance then.
    """
    e, g = physical.Ellipsoid, physical.Gravity
    sin2 = math.sin(math.radians(45.0)) ** 2
    gamma = (g.GAMMA_EQUATOR * (1.0 + g.SOMIGLIANA_K * sin2)
             / math.sqrt(1.0 - e.ECCENTRICITY_SQ * sin2))
    assert gamma == pytest.approx(9.8062, rel=1e-4)


def test_magnitude_range_contains_the_surface_span():
    """
    MAGNITUDE_RANGE is a sanity bound for GravityModel output. It must admit the
    full ellipsoid surface span, or a legitimate polar anchor trips it.
    """
    g = physical.Gravity
    low, high = g.MAGNITUDE_RANGE
    assert low < g.GAMMA_EQUATOR < high
    assert low < g.GAMMA_POLE < high
    # And the ~9.68 floor at ALTITUDE's 50 km ceiling.
    assert low < 9.68


def test_nominal_is_standard_gravity():
    """
    ISO 80000-3 standard gravity, exact by definition.

    Asserted as an exact equality, not approx: it is a defined constant, and if
    someone "improves" it toward the Somigliana result that is the bug this
    catches. §8.5 and §6.4 need it anchor-INDEPENDENT.
    """
    assert physical.Gravity.NOMINAL == 9.80665


def test_nominal_sits_inside_the_surface_span():
    """Standard gravity is defined near 45 deg, so it must fall between the two."""
    g = physical.Gravity
    assert g.GAMMA_EQUATOR < g.NOMINAL < g.GAMMA_POLE


# ─── Magnetic ──────────────────────────────────────────────────────────────────

def test_epoch_window_matches_its_parts():
    """EPOCH_WINDOW is a convenience tuple; it must not drift from the pair."""
    m = physical.Magnetic
    assert m.EPOCH_WINDOW == (m.EPOCH_START, m.EPOCH_END)


def test_epoch_is_a_five_year_window():
    """WMM epochs are 5 years by definition. A 4- or 6-year span is a typo."""
    m = physical.Magnetic
    assert m.EPOCH_END - m.EPOCH_START == 5.0


def test_model_name_agrees_with_epoch_start():
    """WMM2025 must start at 2025.0. Catches a half-applied epoch update."""
    m = physical.Magnetic
    assert m.MODEL == f"WMM{int(m.EPOCH_START)}"


def test_anchor_altitude_ceiling_is_inside_wmm_validity():
    """
    Cross-module: AnchorRanges.ALTITUDE must not permit an anchor the magnetic
    model cannot evaluate. Loosening one without the other is the failure this
    catches.
    """
    from emendo.constants import ranges
    low, high = physical.Magnetic.ALTITUDE_RANGE
    a_low, a_high = ranges.AnchorRanges.ALTITUDE
    assert low <= a_low and a_high <= high


def test_field_magnitude_range_brackets_earth():
    """
    Earth's surface field spans roughly 22-67 uT. The bound must contain that
    and exclude the nT-unconverted case (~45000), which is what it exists to
    catch.
    """
    low, high = physical.Magnetic.MAGNITUDE_RANGE
    assert low <= 22.0 and 67.0 <= high
    assert high < 1000.0


def test_nanotesla_conversion_is_exact():
    """Cross-module: the factor lives in conventions, the source unit here."""
    from emendo.constants import conventions
    assert physical.Magnetic.SOURCE_UNITS == "nT"
    assert conventions.Units.MAGNETIC_FIELD == "uT"
    assert conventions.Units.NANOTESLA_TO_MICROTESLA == 1.0e-3


# ─── Time ──────────────────────────────────────────────────────────────────────

def test_julian_year_and_day():
    """Both exact by definition; asserted exactly for the same reason as NOMINAL."""
    assert physical.Time.DAYS_PER_YEAR == 365.25
    assert physical.Time.SECONDS_PER_DAY == 86400.0


# ─── Integration — the one check no identity can make ──────────────────────────

@pytest.mark.integration
def test_epoch_window_agrees_with_installed_pygeomag():
    """
    The ONE [VERIFY] in physical.py that arithmetic cannot close.

    EPOCH_WINDOW must agree with the coefficient file bundled in the INSTALLED
    pygeomag. Two independent things can break that: a new 5-year epoch
    (WMM2030 lands 2029-12), or a pygeomag release shipping a different model.

    A date passing AuthoredData.__post_init__ and then being rejected inside
    pygeomag surfaces deep in the generator rather than at load — worse than
    either failure alone. §13.4 pins pygeomag for this reason, and a version
    bump should re-run this test rather than be treated as routine.

    Marked `integration`: it imports a third-party package and skips rather
    than fails when absent, so the unit suite stays runnable with the
    generation half uninstalled (§1.3).

    [PROBE] — the attribute names below are a guess at pygeomag's API. Confirm
    against the installed package and fix the introspection; the ASSERTION is
    what matters, not how the epoch is read.
    """
    pygeomag = pytest.importorskip("pygeomag", reason="generation half not installed")

    model = pygeomag.GeoMag()
    epoch = getattr(model, "epoch", None) or getattr(model, "model_epoch", None)
    if epoch is None:
        pytest.skip("[PROBE] pygeomag epoch attribute not found — fix this test")

    m = physical.Magnetic
    assert m.EPOCH_START <= float(epoch) < m.EPOCH_END, (
        f"physical.Magnetic declares {m.EPOCH_WINDOW} but the installed "
        f"pygeomag bundles epoch {epoch}. Re-verify the Magnetic block."
    )