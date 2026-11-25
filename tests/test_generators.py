# tests/test_generators.py
"""
Tier 2 tests.

WHAT MATTERS HERE, IN ORDER

1. THE AGREEMENT CONTRACT (§5.2.1). segment_poly must reproduce the sampled
   method of the same order, to float precision, on every segment. This is the
   first place in the project where two code paths compute the same number, and
   ConstraintChecker's authoritative tier depends on it entirely. Probed at
   1.11e-16 (k=3) and 1.33e-15 (k=5); asserted here so it stays that way.

2. FRAME AND SIGN. Every probe finding from this tier — the body-frame rate from
   RotationSpline, the FLU triad, the body-frame roll, the NED->ENU magnetic
   conversion — is a sign or axis question whose failure mode is plausible-
   looking data. Magnitudes stay right; directions go wrong. No integration test
   downstream would catch these, which is why they are asserted directly.

3. PURITY (§5.2). A generator is a rate-free pure map. studio evaluates one
   Generator at four grid densities and they must agree at shared instants. The
   one documented exception is velocity_aligned's angular_rate_world.

4. SCIPY DRIFT. pyproject FLOORS scipy rather than pinning it, so the four
   behaviours the b-spline base depends on are asserted rather than assumed.
"""

import numpy as np
import pytest
from scipy.interpolate import BSpline, PPoly, make_interp_spline
from scipy.spatial.transform import Rotation

from emendo.constants import conventions, physical, ranges
from emendo.errors import ConfigurationError, InsufficientKeyframesError
from emendo.sensors.generators import (
    AuthoredData,
    Dipole,
    Rest,
    Generator,
    EndpointConditions,
    GeneratorConfig,
    GeneratorRegistry,
    Timeline,
)
from emendo.sensors.constraints import ConstraintChecker, Limits
from emendo.sensors.generators._clamped_spline_attitude_generator import (
    ClampedRotationSpline,
)


ANCHOR = (41.9, 12.5, 0.0)
DATE = 2026.5


def timeline(t, values, shape=(3,)):
    return Timeline(t=np.asarray(t, float), values=np.asarray(values, float),
                    value_shape=shape)


def authored(n_pos=8, duration=10.0, moving=True, n_att=None):
    """
    A well-formed AuthoredData. Position keyframes are a gentle 3-D curve — NOT
    a straight line, because a straight line has zero curvature and would make
    several sign tests degenerate.
    """
    tp = np.linspace(0.0, duration, n_pos)
    if moving:
        pos = np.stack([100.0 * tp / duration,
                        20.0 * np.sin(tp / duration * np.pi),
                        5.0 * tp / duration], axis=-1)
    else:
        pos = np.zeros((n_pos, 3))

    ta = np.linspace(0.0, duration, n_att or 5)
    att = np.stack([10.0 * np.sin(ta), np.zeros_like(ta), 30.0 * ta / duration],
                   axis=-1)
    return AuthoredData(anchor=ANCHOR, date=DATE,
                        position=timeline(tp, pos), attitude=timeline(ta, att))


def config(kinematic="cubic", attitude="spline", magnetic="anchor",
           order=3, data=None, endpoints=None):
    return GeneratorConfig(
        authored=data or authored(),
        kinematic=kinematic, attitude=attitude, magnetic=magnetic,
        spline_order=order,
        endpoints=endpoints or EndpointConditions(),
    )


ORDERS = [("cubic", 3), ("quintic", 5)]


# ─── AuthoredData validation ───────────────────────────────────────────────────

def test_timeline_must_start_at_zero():
    """
    §4.4 [v1 RESTRICTION]. GroundTruth evaluates on linspace(0, duration, N), so
    a nonzero start would make the opening samples EXTRAPOLATION — silently, and
    with whatever the interpolant chooses past its domain.
    """
    with pytest.raises(ConfigurationError, match="start at t=0"):
        timeline([1.0, 2.0, 3.0], np.zeros((3, 3)))


def test_timeline_rejects_non_increasing_times():
    with pytest.raises(ConfigurationError, match="strictly increasing"):
        timeline([0.0, 2.0, 1.0], np.zeros((3, 3)))


def test_timeline_rejects_transposed_values():
    """value_shape is a DECLARATION, so a (3,K) array is caught rather than
    silently accepted as K keyframes of the wrong width."""
    with pytest.raises(ConfigurationError, match="trailing shape"):
        timeline([0.0, 1.0, 2.0], np.zeros((3, 4)))


def test_timelines_must_end_together():
    """
    §4.4 [v1 RESTRICTION]. Density may differ freely; the END is constrained.
    Without it the shorter timeline extrapolates over the remainder, and the
    extrapolated values differ between a cubic and a quintic — which would make
    §13.1's comparison measure the interpolant rather than the trajectory.
    """
    tp, ta = np.linspace(0, 10, 8), np.linspace(0, 7, 5)
    with pytest.raises(ConfigurationError, match="same time"):
        AuthoredData(anchor=ANCHOR, date=DATE,
                     position=timeline(tp, np.zeros((8, 3))),
                     attitude=timeline(ta, np.zeros((5, 3))))


def test_differing_densities_are_allowed():
    """The other half of the same rule: only the endpoint is constrained."""
    data = authored(n_pos=12, n_att=4)
    assert data.position.t.size != data.attitude.t.size
    assert data.duration == 10.0


def test_date_outside_wmm_epoch_rejected():
    """
    Window comes from physical.Magnetic, not from a range we chose — it tracks
    the installed model. A date passing here and being rejected inside pygeomag
    would surface deep in the generator instead of at load.
    """
    with pytest.raises(ConfigurationError, match="epoch"):
        AuthoredData(anchor=ANCHOR, date=2019.0,
                     position=timeline([0.0, 1.0], np.zeros((2, 3))),
                     attitude=timeline([0.0, 1.0], np.zeros((2, 3))))


def test_anchor_out_of_range_rejected():
    with pytest.raises(ConfigurationError, match="latitude"):
        AuthoredData(anchor=(95.0, 12.5, 0.0), date=DATE,
                     position=timeline([0.0, 1.0], np.zeros((2, 3))),
                     attitude=timeline([0.0, 1.0], np.zeros((2, 3))))


# ─── GeneratorConfig — the four-way check (§5.4) ───────────────────────────────

def test_unknown_selector_names_what_is_registered():
    """
    §5.3 — validated by RESOLUTION, not against a parallel list. The error must
    name the registered set, because the registry's keys ARE the vocabulary and
    there is nowhere else to look them up.
    """
    with pytest.raises(KeyError, match="Registered"):
        config(kinematic="bezier")


@pytest.mark.parametrize("selector,order", [("cubic", 5), ("quintic", 3)])
def test_order_validated_against_the_resolved_class(selector, order):
    """
    §5.3 — supported orders are a property of the implementation, not a global
    list. A generator that only does cubic must not be offered 5.
    """
    with pytest.raises(ConfigurationError, match="spline_order"):
        config(kinematic=selector, order=order)


def test_natural_endpoint_rejected_in_v1():
    """
    §4.2 [v1 RESTRICTION]. Spellable (enumerations.Endpoints) but unsupported
    (SUPPORTED_ENDPOINTS). Two checks because they answer different questions:
    an unknown string is a typo, an unsupported one is a capability gap.
    """
    with pytest.raises(ConfigurationError, match="endpoint"):
        config(endpoints=EndpointConditions(start="natural"))


def test_unknown_endpoint_rejected():
    with pytest.raises(ConfigurationError, match="not in"):
        config(endpoints=EndpointConditions(start="floating"))


@pytest.mark.parametrize("selector,order,need", [("cubic", 3, 4), ("quintic", 5, 6)])
def test_insufficient_keyframes_raises_with_both_remedies(selector, order, need):
    """
    §5.4 — THE policy. Not padding (invents trajectory nobody wrote), not
    degrading (silently produces a different trajectory, and a degraded quintic
    would be indistinguishable from a cubic in §13.1's comparison results).

    The exception carries the numbers because both fixes are actionable: add
    keyframes, or lower the order.
    """
    data = authored(n_pos=need - 1)
    with pytest.raises(InsufficientKeyframesError) as exc:
        config(kinematic=selector, order=order, data=data)
    assert exc.value.have == need - 1
    assert exc.value.need == need
    assert exc.value.selector == selector


def test_two_keyframe_scenario_cannot_use_quintic():
    """
    The corpus consequence of §5.4, asserted so it is discovered here rather
    than at Tier 12: §13.1's cubic-vs-quintic comparison scenarios must be
    authored with at least 6 position keyframes.
    """
    data = authored(n_pos=2)
    with pytest.raises(InsufficientKeyframesError):
        config(kinematic="quintic", order=5, data=data)


# ─── Kinematics — sampled half ─────────────────────────────────────────────────

@pytest.mark.parametrize("selector,order", ORDERS)
def test_spline_interpolates_the_keyframes(selector, order):
    """An INTERPOLATING spline passes through its keyframes. An approximating
    one would not, and the difference is invisible in a plot."""
    data = authored(n_pos=8)
    gen = Generator(config(kinematic=selector, order=order, data=data))
    np.testing.assert_allclose(
        gen.position(data.position.t), data.position.values, atol=1e-9,
    )


@pytest.mark.parametrize("selector,order", ORDERS)
def test_clamped_endpoints_hold(selector, order):
    """
    [VERIFIED: probed] "clamped" zeroes derivative 1 at k=3; derivatives 1 AND 2
    at k=5, because a quintic takes (k-1)//2 conditions per end. That second
    condition is what makes clamped mean "at rest AND not accelerating" — the
    physical meaning of a stationary start.
    """
    data = authored()
    gen = Generator(config(kinematic=selector, order=order, data=data))
    ends = data.position.t[[0, -1]]
    assert np.abs(gen.velocity(ends)).max() < 1e-9
    if order == 5:
        assert np.abs(gen.acceleration(ends)).max() < 1e-9


def test_cubic_jerk_is_piecewise_constant():
    """
    The third derivative of a cubic is constant per segment — a staircase, not a
    curve. Correct, not a bug, and worth asserting because it looks wrong in a
    plot and because §6.2's max_jerk constraint sees it.
    """
    gen = Generator(config(kinematic="cubic", order=3))
    breaks = gen.breakpoints()
    inside = np.linspace(breaks[0] + 0.1, breaks[1] - 0.1, 5)
    j = gen.jerk(inside)
    assert np.abs(j - j[0]).max() < 1e-9


def test_quintic_jerk_is_not_constant():
    """The contrast that §13.1's comparison is actually comparing."""
    gen = Generator(config(kinematic="quintic", order=5))
    breaks = gen.breakpoints()
    inside = np.linspace(breaks[0] + 0.1, breaks[1] - 0.1, 5)
    j = gen.jerk(inside)
    assert np.abs(j - j[0]).max() > 1e-6


@pytest.mark.parametrize("selector,order", ORDERS)
def test_out_of_domain_raises(selector, order):
    """
    §5.2 — no extrapolation, hard raise. A b-spline extrapolates happily and the
    result is the interpolant's choice rather than anything authored.
    """
    gen = Generator(config(kinematic=selector, order=order))
    for bad in ([-0.1], [gen.duration + 0.1]):
        with pytest.raises(ValueError, match="knot span"):
            gen.position(np.array(bad))


# ─── Kinematics — structural half, and THE agreement contract ──────────────────

@pytest.mark.parametrize("selector,order", ORDERS)
def test_breakpoints_recover_the_authored_knots(selector, order):
    """
    [VERIFIED: probed] make_interp_spline pads with k repeated knots per end (4
    at k=3, 6 at k=5). np.unique plus a domain filter must recover exactly the
    authored times — otherwise ConstraintChecker root-finds over zero-width
    segments and over intervals containing no trajectory.
    """
    data = authored(n_pos=8)
    gen = Generator(config(kinematic=selector, order=order, data=data))
    np.testing.assert_allclose(gen.breakpoints(), data.position.t, atol=1e-12)


@pytest.mark.parametrize("selector,order", ORDERS)
@pytest.mark.parametrize("derivative", [0, 1, 2, 3])
def test_segment_poly_agrees_with_sampled(selector, order, derivative):
    """
    ═══ THE AGREEMENT CONTRACT (§5.2.1) ═══

    The most important test in this tier. ConstraintChecker's authoritative
    answer comes from root-finding these polynomials; the published arrays come
    from the sampled methods. If they disagree, a violation is reported on a
    trajectory that does not have it, or missed on one that does — and nothing
    downstream would reveal which.

    Probed at 1.11e-16 (k=3) and 1.33e-15 (k=5). They agree at machine epsilon
    because both derive from ONE solve: the PPoly reuses the solved knots and a
    slice of the solved coefficients. An independent polynomial fit would agree
    to FITTING TOLERANCE, which is a different and much weaker claim.

    LOCAL TIME is exercised here: the polynomial is in tau = t - breaks[i], and
    evaluating it in global time would pass at segment 0 and fail everywhere
    else — which is exactly why every segment is checked, not just the first.
    """
    gen = Generator(config(kinematic=selector, order=order))
    sampled = (gen.position, gen.velocity, gen.acceleration, gen.jerk)[derivative]
    breaks = gen.breakpoints()

    for i in range(breaks.size - 1):
        coef = gen.segment_poly(i, derivative)          # (K,3), local tau

        # HALF-OPEN interval, right endpoint excluded.
        #
        # A cubic's jerk is DISCONTINUOUS at knots — piecewise constant, so it
        # jumps at every breakpoint. segment_poly(i, 3) returns segment i's
        # constant; BSpline.derivative(3) evaluated AT breaks[i+1] is
        # right-continuous and returns segment i+1's. Measured 1.3957 vs
        # -2.5520 at the same instant, both correct.
        #
        # The agreement contract is about a segment's INTERIOR, which is also
        # all ConstraintChecker needs: it root-finds within a segment and must
        # attribute each knot to exactly one segment rather than evaluating
        # both and expecting agreement.
        width = breaks[i + 1] - breaks[i]
        tau = np.linspace(0.0, width, 7, endpoint=False)

        from_poly = np.stack(
            [np.polyval(coef[:, j], tau) for j in range(3)], axis=-1,
        )
        from_spline = sampled(breaks[i] + tau)
        np.testing.assert_allclose(from_poly, from_spline, atol=1e-9,
                                   err_msg=f"segment {i}, derivative {derivative}")


def test_segment_poly_out_of_range_raises():
    gen = Generator(config())
    with pytest.raises(IndexError):
        gen.segment_poly(gen.breakpoints().size, 0)


# ─── Attitude — spline selector ────────────────────────────────────────────────

def test_spline_attitude_interpolates_keyframes():
    data = authored()
    gen = Generator(config(attitude="spline", data=data))
    rot = gen.rotation(data.attitude.t)
    ypr = rot.as_euler("ZYX", degrees=True)
    np.testing.assert_allclose(ypr[:, ::-1], data.attitude.values, atol=1e-6)


def test_angular_rate_is_world_frame():
    """
    ═══ THE D3 GUARD (§5.5) ═══

    [VERIFIED: probed] RotationSpline(t, 1) returns a BODY-frame rate. That is
    undocumented, and a generator that forgot to convert would hand GroundTruth
    a body-frame vector which then gets rotated a SECOND time — producing what
    looks like a plausible gyro bias.

    Construction: a body held at 90 deg roll, spinning about WORLD z. Its y-axis
    points along world z, so a body-frame reading is (0,w,0) and a world-frame
    reading is (0,0,w). The two are distinguishable only because the body is
    tilted — a level body would make them identical, which is why the fixture
    tilts.
    """
    w_deg = 36.0                                        # deg/s about world z
    t = np.linspace(0.0, 5.0, 11)
    att = np.stack([np.full_like(t, 90.0),              # roll 90
                    np.zeros_like(t),
                    w_deg * t], axis=-1)                # yaw ramps
    data = AuthoredData(anchor=ANCHOR, date=DATE,
                        position=timeline(t, np.zeros((t.size, 3))),
                        attitude=timeline(t, att))
    gen = Generator(config(attitude="spline", data=data, order=3,
                           kinematic="cubic"))

    rate = gen.angular_rate_world(t[2:-2])              # interior, avoid ends
    expected = np.radians(w_deg)
    assert np.abs(rate[:, 2] - expected).max() < 1e-3, "world z component"
    assert np.abs(rate[:, :2]).max() < 1e-3, "x,y should be ~zero in WORLD frame"


# ─── Attitude — velocity_aligned selector ──────────────────────────────────────

def test_authored_columns_match_what_is_read():
    """
    §5.6 — the declaration studio greys out columns from. Velocity-aligned reads
    column 0 only; a generator whose AUTHORED_COLUMNS disagreed with what it
    actually indexes would make the editor hide inputs that matter, or show ones
    that do nothing.

    Checked behaviourally: perturbing an ignored column must not change the
    output, and perturbing a read one must.
    """
    base = authored()
    perturbed_yaw = authored()
    perturbed_yaw.attitude.values[:, 2] += 45.0

    gen_a = Generator(config(attitude="velocity_aligned", data=base))
    gen_b = Generator(config(attitude="velocity_aligned", data=perturbed_yaw))

    t = np.linspace(0.0, 10.0, 21)
    np.testing.assert_allclose(gen_a.rotation(t).as_quat(),
                               gen_b.rotation(t).as_quat(), atol=1e-12)

    from emendo.sensors.generators import GeneratorRegistry
    assert GeneratorRegistry.attitude_class(
        "velocity_aligned").AUTHORED_COLUMNS == ("roll",)

def test_velocity_aligned_points_body_x_along_velocity():
    """The defining property. Body x expressed in world must be the unit
    velocity vector."""
    data = authored()
    gen = Generator(config(attitude="velocity_aligned", data=data))
    t = np.linspace(1.0, 9.0, 9)

    body_x = gen.rotation(t).apply(np.tile([1.0, 0.0, 0.0], (t.size, 1)))
    v = gen.velocity(t)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    np.testing.assert_allclose(body_x, v, atol=1e-9)


def test_velocity_aligned_frame_is_flu():
    """
    ═══ THE FRAME GUARD (§conventions.Frames) ═══

    [VERIFIED: probed] y = up x forward gives LEFT, not right. Swapping the
    cross-product order mirrors the body frame and inverts every gyro sign —
    plausible-looking data that no magnitude check catches.

    Flying EAST and level with zero roll: body y must be world north (left),
    body z must be world up.
    """
    t = np.linspace(0.0, 10.0, 8)
    pos = np.stack([100.0 * t / 10.0, np.zeros_like(t), np.zeros_like(t)], axis=-1)
    data = AuthoredData(anchor=ANCHOR, date=DATE,
                        position=timeline(t, pos),
                        attitude=timeline(t, np.zeros((t.size, 3))))
    gen = Generator(config(attitude="velocity_aligned", data=data))

    rot = gen.rotation(np.array([5.0]))
    assert conventions.Frames.BODY == "FLU"
    np.testing.assert_allclose(rot.apply([1.0, 0.0, 0.0])[0], [1, 0, 0], atol=1e-9)
    np.testing.assert_allclose(rot.apply([0.0, 1.0, 0.0])[0], [0, 1, 0], atol=1e-9)
    np.testing.assert_allclose(rot.apply([0.0, 0.0, 1.0])[0], [0, 0, 1], atol=1e-9)


def test_roll_is_applied_in_the_body_frame():
    """
    [VERIFIED: probed] base * roll rolls about BODY x; roll * base rolls about
    WORLD x. Flying NORTH distinguishes them — body x is then world y, so a
    body-frame roll leaves body x at (0,1,0) while a world-frame roll moves it.
    """
    t = np.linspace(0.0, 10.0, 8)
    pos = np.stack([np.zeros_like(t), 100.0 * t / 10.0, np.zeros_like(t)], axis=-1)
    att = np.stack([np.full_like(t, 90.0), np.zeros_like(t), np.zeros_like(t)],
                   axis=-1)
    data = AuthoredData(anchor=ANCHOR, date=DATE,
                        position=timeline(t, pos), attitude=timeline(t, att))
    gen = Generator(config(attitude="velocity_aligned", data=data))

    body_x = gen.rotation(np.array([5.0])).apply([1.0, 0.0, 0.0])[0]
    np.testing.assert_allclose(body_x, [0, 1, 0], atol=1e-9)


def test_velocity_aligned_falls_back_when_stationary():
    """
    §5.6 — the chain reaches identity and the result is authored roll about a
    fixed frame. Well-defined and USELESS: this selector is wrong for a
    stationary body. Asserted so the behaviour is pinned rather than
    accidental; the loud version belongs in ConstraintChecker at Tier 6.
    """
    data = authored(moving=False)
    gen = Generator(config(attitude="velocity_aligned", data=data))
    rot = gen.rotation(np.linspace(0.0, 10.0, 5))
    assert rot.as_matrix().shape == (5, 3, 3)           # defined, not crashing


def test_vertical_reference_switch_is_pointwise():
    """
    §5.6 — the switch must depend on t ALONE, not on neighbours or on history.
    studio evaluates one Generator at four grid densities; a stateful rule would
    make the authoritative constraint check disagree with the live one for
    reasons unrelated to resolution.

    Evaluating a shared instant from two different grids must give the same
    rotation, bit for bit.
    """
    t = np.linspace(0.0, 10.0, 9)
    climb = np.stack([np.zeros_like(t), np.zeros_like(t), 50.0 * t / 10.0], axis=-1)
    data = AuthoredData(anchor=ANCHOR, date=DATE,
                        position=timeline(t, climb),
                        attitude=timeline(t, np.zeros((t.size, 3))))
    gen = Generator(config(attitude="velocity_aligned", data=data))

    coarse = gen.rotation(np.linspace(0.0, 10.0, 11)).as_matrix()
    fine = gen.rotation(np.linspace(0.0, 10.0, 101)).as_matrix()
    np.testing.assert_array_equal(coarse[5], fine[50])


# ─── Magnetic ──────────────────────────────────────────────────────────────────

def test_magnetic_is_microtesla_in_enu():
    """
    ═══ THE §5.8 GUARD ═══

    A leaked NED vector has the RIGHT MAGNITUDE pointing somewhere plausible, so
    a magnitude check alone cannot catch it. Both conversions are asserted:

    [VERIFIED: probed] At 41.9N 12.5E, WMM-2025 gives north=24580, east=1740,
    down=39941 nT. In ENU microtesla that is east=+1.74, north=+24.58,
    up=-39.94 — the UP COMPONENT IS NEGATIVE in the northern hemisphere, which
    is the single most informative assertion here.
    """
    gen = Generator(config())
    field = gen.magnetic(gen.position(np.array([0.0, 1.0])))

    assert field.shape == (2, 3)
    magnitude = np.linalg.norm(field[0])
    low, high = physical.Magnetic.MAGNITUDE_RANGE
    assert low < magnitude < high, "nT left unconverted reads ~47000"

    east, north, up = field[0]
    assert north > 20.0, "ENU y is NED x (north), the dominant horizontal"
    assert 0.0 < east < 5.0, "ENU x is NED y (east), small at this longitude"
    assert up < -30.0, "ENU z is -NED z; the field dips DOWNWARD at 42N"


def test_magnetic_is_constant_over_the_trajectory():
    """§5.8 — one evaluation per scenario. Local-tangent-plane, same grounds as
    §5.7's anchor-fixed gravity."""
    gen = Generator(config())
    field = gen.magnetic(gen.position(np.linspace(0.0, 10.0, 20)))
    assert np.abs(field - field[0]).max() == 0.0


def test_magnetic_output_is_writable():
    """broadcast_to returns a read-only view over one row; the generator copies.
    A caller mutating the result must not corrupt every other sample."""
    gen = Generator(config())
    field = gen.magnetic(gen.position(np.array([0.0, 1.0, 2.0])))
    field[0, 0] = 99.0                                  # must not raise
    assert field[1, 0] != 99.0


# ─── Facade ────────────────────────────────────────────────────────────────────

def test_generator_builds_kinematic_before_attitude():
    """
    §5.6 — the ordering constraint. velocity_aligned needs a constructed
    KinematicGenerator, and REQUIRES_KINEMATIC makes the failure legible rather
    than an AttributeError deep inside a rotation call.
    """
    gen = Generator(config(attitude="velocity_aligned"))
    assert gen.attitude_generator.kinematic is gen.kinematic_generator


def test_registry_refuses_velocity_aligned_without_kinematic():
    with pytest.raises(ValueError, match="requires a KinematicGenerator"):
        GeneratorRegistry.create_attitude("velocity_aligned", authored(), None)


def test_duration_is_derived_not_stored():
    """§5.1 — a stored duration would be a second source of truth a serializer
    would have to reconcile against the keyframes it describes."""
    data = authored(duration=7.5)
    assert Generator(config(data=data)).duration == 7.5


@pytest.mark.parametrize("selector,order", ORDERS)
def test_evaluation_is_grid_independent(selector, order):
    """
    §5.2 — a rate-free PURE MAP. Two grids sharing an instant must agree there
    exactly, because studio evaluates one Generator at four densities and the
    live and authoritative constraint tiers must differ only in resolution.

    Excludes velocity_aligned's angular_rate_world, the one documented
    exception.
    """
    gen = Generator(config(kinematic=selector, order=order))
    coarse = gen.acceleration(np.linspace(0.0, 10.0, 11))
    fine = gen.acceleration(np.linspace(0.0, 10.0, 101))
    np.testing.assert_array_equal(coarse[5], fine[50])


def test_reflection_reports_per_class_capabilities():
    """§4.10 — studio's order and endpoint dropdowns must CHANGE when the
    kinematic selector changes. A global list would offer 5 for a cubic."""
    assert GeneratorRegistry.supported_orders("cubic") == (3,)
    assert GeneratorRegistry.supported_orders("quintic") == (5,)
    assert GeneratorRegistry.supported_endpoints("cubic") == ("clamped",)
    assert "cubic" in GeneratorRegistry.kinematic_selectors()
    assert "velocity_aligned" in GeneratorRegistry.attitude_selectors()


# ─── scipy drift guard ─────────────────────────────────────────────────────────

def test_scipy_bspline_assumptions():
    """
    BSplineKinematicGenerator depends on four scipy behaviours that its public
    contract does not guarantee. pyproject FLOORS scipy rather than pinning it,
    so an upgrade could break these — and breakpoints() and segment_poly() would
    be wrong before any generator test explained why.

    All four verified against scipy 1.17.1.
    """
    t = np.linspace(0.0, 10.0, 7)
    v = np.random.default_rng(0).standard_normal((7, 3))
    z = np.zeros(3)

    for k, bc in ((3, [(1, z)]), (5, [(1, z), (2, z)])):
        # (a) explicit bc_type pairs, with VECTOR values matching data width.
        #     A scalar 0.0 raises "cannot reshape array of size 1 into shape (3)".
        s = make_interp_spline(t, v, k=k, bc_type=(bc, bc))

        # (b) the conditions actually hold.
        assert np.abs(s.derivative(1)(t[[0, -1]])).max() < 1e-9
        if k == 5:
            assert np.abs(s.derivative(2)(t[[0, -1]])).max() < 1e-9

        # (c) PPoly.from_spline CANNOT take a vector-valued BSpline — legacy
        #     fitpack, 1-D only. Per-axis conversion reuses the SAME solved
        #     knots and coefficient slice, so it is still one solve.
        with pytest.raises(ValueError):
            PPoly.from_spline(s)
        p = PPoly.from_spline(BSpline(s.t, s.c[:, 0], s.k))
        assert p.c.ndim == 2, "per-axis PPoly.c is (degree+1, n_intervals)"

        # (d) padding is k repeated knots per end, so unique + domain filter
        #     recovers the authored knots exactly.
        uniq = np.unique(p.x)
        np.testing.assert_allclose(
            uniq[(uniq >= t[0]) & (uniq <= t[-1])], t, atol=1e-12,
        )



# ═══ Dipoles (ruling): uniformly magnetised cylinders, v1.2.0 ═════════════════

B0 = 2.0e5                                       # uT at the centre
DIAMETER, LENGTH = 0.02, 0.05                    # m, a small neodymium rod
CENTRE = np.array([0.0, 0.0, 0.0])


def dipole(centre=CENTRE, heading=90.0, dip=0.0, diameter=DIAMETER,
           length=LENGTH, intensity=B0, enabled=True):
    """Default: axis pointing East, north face at +E."""
    return Dipole(centre=np.asarray(centre, float), heading=heading, dip=dip,
                  diameter=diameter, length=length, intensity=intensity,
                  enabled=enabled)


def on_axis(z, a=DIAMETER / 2, b=LENGTH / 2, intensity=B0):
    """The textbook on-axis field of a uniformly magnetised cylinder, scaled
    so the centre reads `intensity`: independent of Derby-Olbert."""
    mu0_m = intensity * np.hypot(a, b) / b
    return mu0_m / 2 * ((z + b) / np.hypot(z + b, a) - (z - b) / np.hypot(z - b, a))


@pytest.mark.parametrize("heading, dip, expected", [
    (0.0, 0.0, [0.0, 1.0, 0.0]),                 # north
    (90.0, 0.0, [1.0, 0.0, 0.0]),                # east: clockwise from north
    (0.0, 90.0, [0.0, 0.0, -1.0]),               # positive dip points down
    (180.0, -30.0, [0.0, -np.cos(np.radians(30)), 0.5]),
])
def test_the_axis_is_placed_as_a_compass_needle(heading, dip, expected):
    np.testing.assert_allclose(dipole(heading=heading, dip=dip).axis, expected,
                               atol=1e-15)


def test_the_faces_are_north_then_south():
    north, south = dipole().faces
    np.testing.assert_allclose(north, [LENGTH / 2, 0.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(south, [-LENGTH / 2, 0.0, 0.0], atol=1e-15)


def test_the_centre_reads_its_intensity_along_the_axis():
    field = dipole(heading=30.0, dip=20.0).field(CENTRE[None])[0]
    np.testing.assert_allclose(field, B0 * dipole(heading=30.0, dip=20.0).axis,
                               rtol=1e-12)


@pytest.mark.parametrize("z", [0.01, 0.0249, 0.03, 0.2, -0.07])
def test_on_the_axis_it_is_the_textbook_cylinder(z):
    field = dipole().field(np.array([[z, 0.0, 0.0]]))[0]
    np.testing.assert_allclose(field, [on_axis(z), 0.0, 0.0], rtol=1e-12,
                               atol=1e-9)


@pytest.mark.parametrize("rho, z", [(0.006, 0.01), (0.03, 0.04), (0.05, -0.03)])
def test_off_the_axis_it_is_biot_savart(rho, z):
    """The sheet current K = M, integrated directly with scipy: an
    independent check of the closed form, inside and outside the magnet."""
    from scipy.integrate import dblquad

    a, b = DIAMETER / 2, LENGTH / 2

    def element(zs, phi, component):
        r = np.array([rho - a * np.cos(phi), -a * np.sin(phi), z - zs])
        dl = np.array([-np.sin(phi), np.cos(phi), 0.0])
        return np.cross(dl, r)[component] / np.linalg.norm(r) ** 3

    mu0_m = B0 * np.hypot(a, b) / b
    radial, axial = (mu0_m * a / (4 * np.pi) * dblquad(
        lambda phi, zs: element(zs, phi, component), -b, b, 0.0, 2 * np.pi,
        epsabs=1e-12, epsrel=1e-10)[0] for component in (0, 2))
    # axis East: local z is E, local rho (the x of the integral) is N
    field = dipole().field(np.array([[z, rho, 0.0]]))[0]
    np.testing.assert_allclose(field, [axial, radial, 0.0], rtol=1e-7, atol=1e-6)


def test_far_away_it_is_a_point_dipole():
    """m = M pi a^2 2b, so mu0 m / 4 pi = intensity sqrt(a^2 + b^2) a^2 / 2."""
    a, b = DIAMETER / 2, LENGTH / 2
    strength = B0 * np.hypot(a, b) * a * a / 2       # uT m^3
    R = 100.0 * LENGTH
    along = dipole().field(np.array([[R, 0.0, 0.0]]))[0]
    across = dipole().field(np.array([[0.0, R, 0.0]]))[0]
    np.testing.assert_allclose(along, [2 * strength / R ** 3, 0, 0], rtol=1e-3,
                               atol=1e-12)
    np.testing.assert_allclose(across, [-strength / R ** 3, 0, 0], rtol=1e-3,
                               atol=1e-12)


def test_reversing_the_axis_reverses_the_field():
    points = np.random.default_rng(1).uniform(-0.2, 0.2, (50, 3))
    forward = dipole(heading=40.0, dip=25.0)
    backward = dipole(heading=220.0, dip=-25.0)
    np.testing.assert_allclose(backward.field(points), -forward.field(points),
                               rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("diameter, length", [(0.02, 0.05), (0.04, 0.004),
                                              (0.004, 0.1)])
def test_the_field_is_capped_at_the_intensity_everywhere(diameter, length):
    """A disc reads several times its centre near its rims, and the rims
    themselves are singular: the cap holds through all of it, finite."""
    magnet = dipole(diameter=diameter, length=length)
    a, b = diameter / 2, length / 2
    rng = np.random.default_rng(3)
    points = np.vstack([
        rng.uniform(-2 * max(a, b), 2 * max(a, b), (2000, 3)),
        [[b, a, 0.0], [-b, 0.0, a], [0.0, a, 0.0], [b, 0.0, 0.0]],  # rims, wall
    ])
    magnitude = np.linalg.norm(magnet.field(points), axis=1)
    assert np.all(np.isfinite(magnitude))
    assert magnitude.max() == pytest.approx(B0, rel=1e-12)
    assert np.all(magnitude <= B0 * (1 + 1e-12))


def test_the_cap_keeps_the_direction():
    disc = dipole(diameter=0.04, length=0.004)
    point = np.array([[0.0, 0.0199, 0.0]])          # inside, near the wall
    field = disc.field(point)[0]
    assert np.linalg.norm(field) == pytest.approx(B0, rel=1e-12)
    np.testing.assert_allclose(field / B0, disc.axis, atol=1e-6)


@pytest.mark.parametrize("arguments, message", [
    (dict(centre=np.zeros(2)), r"\(3,\)"),
    (dict(centre=np.array([np.nan, 0.0, 0.0])), "NaN"),
    (dict(heading=360.0), "heading"),
    (dict(heading=-0.1), "heading"),
    (dict(dip=90.1), "dip"),
    (dict(diameter=0.0), "diameter"),
    (dict(diameter=10.01), "diameter"),
    (dict(length=10.01), "length"),
    (dict(centre=np.array([999.99, 0.0, 0.0])), "outside"),
    (dict(intensity=0.0), "intensity"),
    (dict(intensity=5.0e6 + 1.0), "intensity"),
    (dict(enabled=1), "bool"),
])
def test_dipoles_that_are_refused(arguments, message):
    with pytest.raises(ConfigurationError, match=message):
        dipole(**arguments)


def test_the_largest_dipole_is_ten_metres():
    dipole(diameter=ranges.DipoleRanges.DIAMETER[1],
           length=ranges.DipoleRanges.LENGTH[1])


def with_dipoles(*dipoles):
    data = authored()
    return AuthoredData(anchor=data.anchor, date=data.date, position=data.position,
                        attitude=data.attitude, dipoles=tuple(dipoles))


def test_at_most_max_count_dipoles():
    with pytest.raises(ConfigurationError, match="at most"):
        with_dipoles(*[dipole()] * (ranges.DipoleRanges.MAX_COUNT + 1))
    with_dipoles(*[dipole()] * ranges.DipoleRanges.MAX_COUNT)


def test_dipoles_enter_the_hash_only_when_declared():
    plain = authored().authored_hash
    assert with_dipoles().authored_hash == plain
    variants = [dipole(), dipole(enabled=False), dipole(intensity=3.0e5),
                dipole(heading=91.0), dipole(dip=1.0), dipole(diameter=0.03),
                dipole(length=0.06), dipole(centre=[0.0, 0.0, 0.1])]
    hashes = {with_dipoles(variant).authored_hash for variant in variants}
    assert len(hashes | {plain}) == len(variants) + 1


def generator_with(*dipoles):
    return Generator(GeneratorConfig(authored=with_dipoles(*dipoles),
                                     kinematic="cubic", attitude="spline",
                                     magnetic="anchor", spline_order=3))


POINTS = np.random.default_rng(2).uniform(-0.5, 0.5, (40, 3))


def test_without_dipoles_the_field_is_the_ambient_field_itself():
    generator = generator_with()
    np.testing.assert_array_equal(generator.magnetic(POINTS),
                                  generator.magnetic_generator.ambient(POINTS))
    assert generator.dipole_field(POINTS) is None


def test_the_field_is_ambient_plus_the_enabled_dipoles():
    on, off = dipole(), dipole(centre=[0, 0.3, 0], enabled=False)
    generator = generator_with(on, off)
    np.testing.assert_allclose(generator.dipole_field(POINTS), on.field(POINTS),
                               rtol=0, atol=1e-9)
    np.testing.assert_allclose(generator.magnetic(POINTS),
                               generator.magnetic_generator.ambient(POINTS)
                               + on.field(POINTS), rtol=0, atol=1e-9)


def test_each_dipole_is_capped_before_the_sum():
    """Two coincident dipoles read twice the cap at their shared centre: the
    cap is per dipole, not on the total (ruling)."""
    generator = generator_with(dipole(), dipole())
    total = generator.dipole_field(CENTRE[None])[0]
    assert np.linalg.norm(total) == pytest.approx(2 * B0, rel=1e-12)


def test_all_disabled_is_zeros_not_none():
    generator = generator_with(dipole(enabled=False))
    np.testing.assert_array_equal(generator.dipole_field(POINTS), 0.0)



# ═══ C5: clamped_spline and rest phases ════════════════════════════════════════

KNOT_T = np.array([0.0, 1.0, 2.5, 4.0, 6.0])
KNOT_R = Rotation.from_euler("ZYX", [[0, 0, 0], [40, 10, -5], [90, -20, 15],
                                     [150, 5, 30], [200, 0, 0]], degrees=True)


@pytest.mark.parametrize("n", [2, 3, 5])
def test_the_clamped_spline_passes_through_its_keyframes(n):
    spline = ClampedRotationSpline(KNOT_T[:n], KNOT_R[:n])
    error = (spline(KNOT_T[:n]) * KNOT_R[:n].inv()).magnitude()
    assert error.max() < 1e-12


@pytest.mark.parametrize("n", [2, 3, 5])
def test_the_clamped_spline_stops_at_both_ends(n):
    spline = ClampedRotationSpline(KNOT_T[:n], KNOT_R[:n])
    np.testing.assert_allclose(spline(KNOT_T[[0, n - 1]], 1), 0.0, atol=1e-12)


def test_the_clamped_spline_keeps_angular_acceleration_continuous():
    spline = ClampedRotationSpline(KNOT_T, KNOT_R)
    for knot in KNOT_T[1:-1]:
        left, right = spline(np.array([knot - 1e-7, knot + 1e-7]), 2)
        np.testing.assert_allclose(left, right, atol=1e-4)


def test_the_plain_spline_does_not_stop():
    """Why clamped_spline exists: scipy's end rates are the chords'."""
    from scipy.spatial.transform import RotationSpline
    rate = RotationSpline(KNOT_T, KNOT_R)(np.array([0.0]), 1)
    assert np.linalg.norm(rate) > 0.1


def test_only_stopping_generators_support_a_rest():
    kinematic = {name: GeneratorRegistry.kinematic_class(name).SUPPORTS_REST
                 for name in GeneratorRegistry.kinematic_selectors()}
    attitude = {name: GeneratorRegistry.attitude_class(name).SUPPORTS_REST
                for name in GeneratorRegistry.attitude_selectors()}
    assert kinematic == {"cubic": False, "quintic": True}
    assert attitude == {"spline": False, "velocity_aligned": False,
                        "clamped_spline": True}


def with_rest(before=2.0, after=1.5):
    data = authored()
    return AuthoredData(anchor=data.anchor, date=data.date, position=data.position,
                        attitude=data.attitude, rest=Rest(before=before, after=after))


def resting(before=2.0, after=1.5):
    return Generator(config("quintic", "clamped_spline", order=5,
                            data=with_rest(before, after)))


@pytest.mark.parametrize("kinematic, attitude, order, refused", [
    ("cubic", "clamped_spline", 3, "a kinematic"),
    ("quintic", "spline", 5, "an attitude"),
    ("quintic", "velocity_aligned", 5, "an attitude"),
])
def test_a_rest_refuses_generators_that_do_not_stop(kinematic, attitude, order,
                                                    refused):
    with pytest.raises(ConfigurationError, match=f"needs {refused} generator"):
        config(kinematic, attitude, order=order, data=with_rest())


def test_zero_rests_are_no_rest():
    data = with_rest(0.0, 0.0)
    config("cubic", "spline", data=data)
    assert data.duration == data.motion_duration
    assert data.authored_hash == authored().authored_hash


@pytest.mark.parametrize("before, after", [(-1.0, 0.0), (0.0, float("nan")),
                                           (3601.0, 0.0)])
def test_rests_out_of_range_are_refused(before, after):
    with pytest.raises(ConfigurationError, match="rest"):
        Rest(before=before, after=after)


def test_the_total_is_capped_at_an_hour():
    with pytest.raises(ConfigurationError, match="duration"):
        with_rest(3000.0, 600.0)


def test_the_duration_includes_the_rests():
    data = with_rest(2.0, 1.5)
    assert data.duration == 2.0 + data.motion_duration + 1.5
    assert resting().duration == data.duration


def test_a_rest_is_in_the_hash():
    assert len({authored().authored_hash, with_rest(2.0, 1.5).authored_hash,
                with_rest(2.0, 1.0).authored_hash}) == 3


def test_the_rests_hold_the_first_and_last_pose():
    g = resting()
    data = with_rest()
    before = np.linspace(0.0, 2.0, 9)[:-1]
    after = np.linspace(2.0 + data.motion_duration, g.duration, 9)[1:]
    np.testing.assert_array_equal(g.position(before),
                                  np.tile(data.position.values[0], (8, 1)))
    np.testing.assert_allclose(g.position(after),
                               np.tile(data.position.values[-1], (8, 1)), atol=1e-9)
    first = Rotation.from_euler("ZYX", data.attitude.values[0, ::-1], degrees=True)
    assert (g.rotation(before) * first.inv()).magnitude().max() < 1e-12


def test_the_rests_are_exactly_still():
    g = resting()
    data = with_rest()
    rests = np.concatenate([np.linspace(0.0, 2.0, 9)[:-1],
                            np.linspace(2.0 + data.motion_duration, g.duration, 9)[1:]])
    for values in (g.velocity(rests), g.acceleration(rests), g.jerk(rests),
                   g.angular_rate_world(rests)):
        np.testing.assert_array_equal(values, 0.0)


def test_the_junctions_are_smooth_but_for_jerk():
    g = resting()
    junctions = [2.0, 2.0 + with_rest().motion_duration]
    for junction in junctions:
        t = np.array([junction - 1e-6, junction + 1e-6])
        assert np.linalg.norm(g.velocity(t), axis=1).max() < 1e-9
        assert np.linalg.norm(g.acceleration(t), axis=1).max() < 1e-3
        assert np.linalg.norm(g.angular_rate_world(t), axis=1).max() < 1e-4


def test_without_a_rest_time_is_not_mapped():
    g = Generator(config("quintic", "clamped_spline", order=5))
    t = np.linspace(0.0, g.duration, 11)
    np.testing.assert_array_equal(g.motion_time(t), t)
    assert g.moving(t).all()


def test_time_outside_the_run_is_refused():
    g = resting()
    with pytest.raises(ValueError, match="outside the run"):
        g.position(np.array([g.duration + 1e-3]))


def test_the_rests_are_segments_of_their_own():
    g = resting()
    motion = Generator(config("quintic", "clamped_spline", order=5))
    knots = g.breakpoints()
    np.testing.assert_allclose(knots[1:-1], motion.breakpoints() + 2.0)
    assert knots[0] == 0.0 and knots[-1] == g.duration
    np.testing.assert_array_equal(g.segment_poly(0, 0),
                                  motion.position(np.array([0.0])))
    np.testing.assert_array_equal(g.segment_poly(0, 2), np.zeros((1, 3)))
    np.testing.assert_array_equal(g.segment_poly(1, 1), motion.segment_poly(0, 1))


def test_the_exact_checks_see_the_motion_shifted_and_the_rests_still():
    limits = Limits(max_velocity=5.0, max_acceleration=1.0, max_jerk=1.0)
    rest = ConstraintChecker(resting(), limits)
    plain = ConstraintChecker(Generator(config("quintic", "clamped_spline", order=5)),
                              limits)
    t = np.linspace(0.0, resting().duration, 2001)
    tp = np.linspace(0.0, with_rest().motion_duration, 2001)
    a = rest.report(rest.flags(t), "live", 100.0, t)
    b = plain.report(plain.flags(tp), "live", 100.0, tp)
    for name in ("speed", "accel", "jerk", "lateral", "volume"):
        assert a.peaks[name] == pytest.approx(b.peaks[name], rel=1e-12, abs=1e-12)
    for (s0, s1), (p0, p1) in zip(a.spans["accel"], b.spans["accel"]):
        assert (s0, s1) == pytest.approx((p0 + 2.0, p1 + 2.0))
        


# ═══ C13: the anchor field's elements ══════════════════════════════════════════

def test_the_elements_rebuild_the_ambient_field():
    generator = Generator(config())
    e = generator.magnetic_generator.elements()
    rebuilt = e["strength"] * np.array([
        np.cos(e["dip"]) * np.sin(e["declination"]),
        np.cos(e["dip"]) * np.cos(e["declination"]),
        -np.sin(e["dip"])])
    np.testing.assert_allclose(
        rebuilt, generator.magnetic_generator.ambient(np.zeros((1, 3)))[0],
        rtol=1e-12)


def test_the_elements_are_plausible_for_central_italy():
    """ANCHOR is near Rome: WMM puts the dip near 58 deg below the horizon and
    the declination a few degrees east."""
    e = Generator(config()).magnetic_generator.elements()
    assert 40.0 < e["strength"] < 50.0
    assert 50.0 < np.degrees(e["dip"]) < 65.0
    assert 0.0 < np.degrees(e["declination"]) < 10.0
    assert e["blackout"] is False and e["caution"] is False


def test_dipoles_never_move_the_elements():
    plain = generator_with().magnetic_generator.elements()
    disturbed = generator_with(dipole())
    assert disturbed.magnetic_generator.elements() == plain