"""
Tier 7 tests.

THE DEFINITIONS ARE THE CONTRIBUTION (§11.5), so these tests are mostly about
whether each metric MEANS what it claims, not whether the arithmetic runs. The
code is a few lines per function; the substance is in the choices, and each test
below pins one.

WHAT MATTERS HERE

1. THE TILT/HEADING SPLIT. A pure yaw error must give zero tilt and a pure roll
   error must give zero heading — those are the limiting cases the split exists
   to separate, and an Euler-based decomposition fails both near gimbal lock.
2. CONVERGENCE IS STRICTER THAN USUAL. A filter that dips below threshold and
   diverges has not converged. That is the common error in the literature, and
   it flatters oscillating filters.
3. NO SENSORS IMPORT (§2.3, §11.5). A researcher with their own recordings must
   be able to adopt these definitions without adopting the framework.
"""

import ast
import inspect
import pathlib

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from emendo import metrics
from emendo.constants import ranges


# ═══ Fixtures ══════════════════════════════════════════════════════════════════

def quats(*euler_zyx_degrees) -> np.ndarray:
    """(N,4) scalar-first quaternions from (yaw, pitch, roll) triples."""
    return Rotation.from_euler(
        "ZYX", np.asarray(euler_zyx_degrees, dtype=float), degrees=True,
    ).as_quat(scalar_first=True)


def identity(n=1) -> np.ndarray:
    return quats(*[(0.0, 0.0, 0.0)] * n)


# ═══ Total error ═══════════════════════════════════════════════════════════════

def test_zero_error_for_identical_attitudes():
    q = quats((30.0, 10.0, -20.0), (45.0, 0.0, 5.0))
    np.testing.assert_allclose(metrics.attitude_error(q, q), 0.0, atol=1e-12)


@pytest.mark.parametrize("axis", ["yaw", "pitch", "roll"])
def test_geodesic_error_equals_the_single_axis_angle(axis):
    """
    A rotation about one axis by 10 degrees has a geodesic error of exactly 10
    degrees, whichever axis it is. Catches a decomposition that weights axes
    differently, which an Euler-difference implementation would.
    """
    index = {"yaw": 0, "pitch": 1, "roll": 2}[axis]
    ref = [0.0, 0.0, 0.0]
    est = [0.0, 0.0, 0.0]
    est[index] = 10.0

    error = metrics.attitude_error(quats(est), quats(ref))
    assert np.degrees(error[0]) == pytest.approx(10.0, abs=1e-9)


def test_error_is_sign_invariant():
    """
    q and -q are the SAME rotation, so the metric must be unaffected by the
    canonicalization conventions.Quaternions.SIGN_RULE applies. This is why a
    sign convention that flips mid-array still gives correct metrics while
    ruining plots — the two failure modes are independent.
    """
    ref = quats((30.0, 10.0, 20.0))
    est = quats((20.0, 5.0, 10.0))
    assert metrics.attitude_error(est, ref) == pytest.approx(
        metrics.attitude_error(-est, ref),
    )
    assert metrics.attitude_error(est, ref) == pytest.approx(
        metrics.attitude_error(est, -ref),
    )


def test_error_never_exceeds_pi():
    """
    The geodesic takes the shorter way round, so no error can exceed 180
    degrees. A 350-degree yaw difference is a 10-degree error, not a 350-degree
    one — which matters because a naive angle subtraction would report the
    latter.
    """
    error = metrics.attitude_error(quats((350.0, 0.0, 0.0)), quats((0.0, 0.0, 0.0)))
    assert np.degrees(error[0]) == pytest.approx(10.0, abs=1e-9)
    assert error[0] <= np.pi


def test_error_is_symmetric_in_magnitude():
    ref, est = quats((30.0, 10.0, 20.0)), quats((20.0, 5.0, 10.0))
    assert metrics.attitude_error(est, ref) == pytest.approx(
        metrics.attitude_error(ref, est),
    )


# ═══ The tilt/heading split ════════════════════════════════════════════════════

def test_pure_yaw_error_is_entirely_heading():
    """
    ═══ THE LIMITING CASE THE SPLIT EXISTS FOR ═══

    Rotation about the vertical leaves gravity unchanged, so an accelerometer
    gives NO information about it. Heading error is where an inertial-only
    solution drifts without bound, and it must be cleanly separated from the
    part a level can see.

    [VERIFIED: computed] tilt is 0.0000 to float precision on a pure 10 deg yaw.
    """
    ref, est = quats((30.0, 0.0, 0.0)), quats((20.0, 0.0, 0.0))
    assert np.degrees(metrics.tilt_error(est, ref)[0]) == pytest.approx(0.0, abs=1e-9)
    assert np.degrees(metrics.heading_error(est, ref)[0]) == pytest.approx(10.0, abs=1e-9)


@pytest.mark.parametrize("axis,index", [("roll", 2), ("pitch", 1)])
def test_pure_tilt_error_has_no_heading(axis, index):
    """
    The mirror case. Roll and pitch both move the body's up axis, so both are
    observable from gravity and both are tilt — which is why the split is
    tilt-versus-heading rather than three separate Euler components.

    [VERIFIED: computed] heading is 0.0000 for a pure 10 deg roll AND for a pure
    10 deg pitch.
    """
    est = [0.0, 0.0, 0.0]
    est[index] = 10.0

    assert np.degrees(metrics.tilt_error(quats(est), identity())[0]) == pytest.approx(
        10.0, abs=1e-9,
    )
    assert np.degrees(metrics.heading_error(quats(est), identity())[0]) == pytest.approx(
        0.0, abs=1e-9,
    )


def test_components_do_not_sum_to_the_total():
    """
    ═══ THE INTUITION THAT IS WRONG ═══

    Rotation angles DO NOT ADD. Composing two 10-degree rotations gives
    somewhere between 0 and 20 depending on their axes.

    [VERIFIED: computed] For a combined error the parts are 11.38 and 8.32
    against a total of 14.09 — the sum overshoots by 40%.

    Asserted so nobody "fixes" heading_error by computing total minus tilt,
    which would be arithmetically tidy and geometrically meaningless.
    """
    ref, est = quats((30.0, 10.0, 20.0)), quats((20.0, 5.0, 10.0))

    total = np.degrees(metrics.attitude_error(est, ref)[0])
    tilt = np.degrees(metrics.tilt_error(est, ref)[0])
    heading = np.degrees(metrics.heading_error(est, ref)[0])

    assert total == pytest.approx(14.0894, abs=1e-3)
    assert tilt == pytest.approx(11.3776, abs=1e-3)
    assert heading == pytest.approx(8.3240, abs=1e-3)
    assert tilt + heading > total * 1.2


def test_each_component_is_bounded_by_the_total():
    """
    They do not sum, but neither exceeds the whole — a useful sanity property,
    and one a broken decomposition would violate.
    """
    rng = np.random.default_rng(7)
    angles = rng.uniform(-180.0, 180.0, size=(50, 3))
    ref = quats(*angles)
    est = quats(*(angles + rng.uniform(-20.0, 20.0, size=(50, 3))))

    total = metrics.attitude_error(est, ref)
    assert np.all(metrics.tilt_error(est, ref) <= total + 1e-9)
    assert np.all(metrics.heading_error(est, ref) <= total + 1e-9)


def test_split_reads_the_body_frame_convention():
    """
    §conventions.Frames — the up axis is read from BODY_AXES, not hardcoded.
    Under FRD the same code would measure the DOWN axis: tilt survives by
    symmetry, heading does not. Asserted so a frame change fails loudly here
    rather than silently flipping a sign downstream.
    """
    from emendo.constants import conventions
    assert "up" in conventions.Frames.BODY_AXES

    source = inspect.getsource(metrics.tilt_error)
    assert "BODY_AXES" in source

# ═══ Blind-axis split (C4) ═════════════════════════════════════════════════════

#: A field with a real dip, so "about the field" and "about the vertical" differ.
FIELD = np.array([0.0, 20.0, -40.0])                 # ENU, uT


def _about(axis, degrees) -> Rotation:
    axis = np.asarray(axis, dtype=float)
    return Rotation.from_rotvec(np.radians(degrees) * axis / np.linalg.norm(axis))


def _perturbed(error: Rotation, n=50, seed=3):
    """(q_est, q_ref): random estimates, and references off by `error`."""
    estimate = Rotation.random(n, random_state=seed)
    return (estimate.as_quat(scalar_first=True),
            (estimate * error).as_quat(scalar_first=True))


@pytest.mark.parametrize("degrees", [10.0, -10.0])
def test_an_error_about_the_field_is_entirely_blind(degrees):
    q_est, q_ref = _perturbed(_about(FIELD, degrees))
    blind, corrected = metrics.field_error_split(q_est, q_ref, FIELD)
    np.testing.assert_allclose(np.degrees(blind), degrees, atol=1e-9)
    np.testing.assert_allclose(np.degrees(corrected), 0.0, atol=1e-6)


def test_an_error_perpendicular_to_the_field_is_entirely_corrected():
    perpendicular = np.cross(FIELD, [1.0, 0.0, 0.0])
    q_est, q_ref = _perturbed(_about(perpendicular, 10.0))
    blind, corrected = metrics.field_error_split(q_est, q_ref, FIELD)
    np.testing.assert_allclose(np.degrees(blind), 0.0, atol=1e-9)
    np.testing.assert_allclose(np.degrees(corrected), 10.0, atol=1e-9)


def test_twist_and_swing_are_recovered_separately():
    perpendicular = np.cross(FIELD, [1.0, 0.0, 0.0])
    error = _about(perpendicular, 7.0) * _about(FIELD, 12.0)
    q_est, q_ref = _perturbed(error)
    blind, corrected = metrics.field_error_split(q_est, q_ref, FIELD)
    np.testing.assert_allclose(np.degrees(blind), 12.0, atol=1e-9)
    np.testing.assert_allclose(np.degrees(corrected), 7.0, atol=1e-9)


def test_the_split_is_sign_invariant():
    q_est, q_ref = _perturbed(Rotation.random(50, random_state=5))
    flipped = metrics.field_error_split(-q_est, q_ref, FIELD)
    for a, b in zip(metrics.field_error_split(q_est, q_ref, FIELD), flipped):
        np.testing.assert_allclose(a, b, atol=1e-12)


def test_blind_stays_in_minus_pi_to_pi():
    q_est, q_ref = _perturbed(Rotation.random(500, random_state=7), n=500)
    blind, corrected = metrics.field_error_split(q_est, q_ref, FIELD)
    assert np.all(blind > -np.pi - 1e-12) and np.all(blind <= np.pi + 1e-12)
    assert np.all(corrected >= 0.0) and np.all(corrected <= np.pi + 1e-12)


def test_each_part_is_bounded_by_the_total():
    q_est, q_ref = _perturbed(Rotation.random(200, random_state=11), n=200)
    total = metrics.attitude_error(q_est, q_ref)
    blind, corrected = metrics.field_error_split(q_est, q_ref, FIELD)
    assert np.all(np.abs(blind) <= total + 1e-9)
    assert np.all(corrected <= total + 1e-9)


def test_a_vertical_field_reduces_to_tilt_and_heading():
    """At the magnetic pole the field is vertical, and the split is the old one."""
    q_est, q_ref = _perturbed(Rotation.random(100, random_state=13), n=100)
    blind, corrected = metrics.field_error_split(q_est, q_ref, [0.0, 0.0, -50.0])
    np.testing.assert_allclose(corrected, metrics.tilt_error(q_est, q_ref),
                               atol=1e-9)
    np.testing.assert_allclose(np.abs(blind), metrics.heading_error(q_est, q_ref),
                               atol=1e-9)


def test_only_the_field_direction_matters():
    q_est, q_ref = _perturbed(Rotation.random(20, random_state=17), n=20)
    small = metrics.field_error_split(q_est, q_ref, FIELD)
    large = metrics.field_error_split(q_est, q_ref, 1e3 * FIELD)
    rows = metrics.field_error_split(q_est, q_ref, np.tile(FIELD, (20, 1)))
    for a, b, c in zip(small, large, rows):
        np.testing.assert_allclose(a, b, atol=1e-12)
        np.testing.assert_allclose(a, c, atol=1e-12)


def test_a_zero_field_is_refused():
    q = identity()
    with pytest.raises(ValueError, match="non-zero field"):
        metrics.field_error_split(q, q, np.zeros(3))

# ═══ Convergence ═══════════════════════════════════════════════════════════════

def test_convergence_requires_a_full_window():
    """
    ═══ THE DEFINITION THAT IS THE CONTRIBUTION (§11.2) ═══

    A filter that touches 0.9 degrees and then diverges has NOT converged.
    Reporting the first dip is the common error in the literature this library
    exists to make comparable, and it systematically flatters filters that
    oscillate.

    Here the error dips below threshold at t=1 for a moment, then rises again,
    and only settles for good at t=5. The dip must not count.
    """
    t = np.linspace(0.0, 10.0, 1001)
    threshold = ranges.MetricRanges.CONVERGENCE_THRESHOLD

    error = np.full_like(t, threshold * 3.0)
    error[(t >= 1.0) & (t < 1.2)] = threshold * 0.5      # the dip
    error[t >= 5.0] = threshold * 0.5                    # the real convergence

    settled = metrics.convergence_time(error, t)
    assert settled == pytest.approx(5.0, abs=0.05)
    assert settled > 1.5, "the dip was mistaken for convergence"


def test_convergence_is_nan_when_never_settled():
    """
    nan, not the run duration. A sentinel large number would average silently
    into a mean; nan propagates and forces the caller to decide what a
    non-converging run means for their summary.
    """
    t = np.linspace(0.0, 10.0, 101)
    error = np.full_like(t, ranges.MetricRanges.CONVERGENCE_THRESHOLD * 5.0)
    assert np.isnan(metrics.convergence_time(error, t))


def test_convergence_is_nan_when_the_run_ends_inside_the_window():
    """
    A run that settles in its final half-second has not DEMONSTRATED
    convergence over the full window, so the tail does not count. Otherwise
    every run could be made to converge by truncating it.
    """
    window = ranges.MetricRanges.CONVERGENCE_WINDOW
    t = np.linspace(0.0, 10.0, 1001)
    error = np.full_like(t, ranges.MetricRanges.CONVERGENCE_THRESHOLD * 3.0)
    error[t >= 10.0 - window / 2.0] = 0.0

    assert np.isnan(metrics.convergence_time(error, t))


def test_convergence_at_the_first_sample():
    """An already-converged filter converges at t=0, not at nan."""
    t = np.linspace(0.0, 10.0, 101)
    error = np.zeros_like(t)
    assert metrics.convergence_time(error, t) == pytest.approx(0.0)


# ═══ Steady state ══════════════════════════════════════════════════════════════

def test_steady_state_uses_the_final_fraction():
    """
    A FRACTION, not a fixed duration. Scenarios differ in length by orders of
    magnitude, and a fixed 5-second tail would be the whole run in one case and
    a rounding error in another.
    """
    fraction = ranges.MetricRanges.STEADY_STATE_FRACTION
    error = np.concatenate([np.full(800, 10.0), np.full(200, 1.0)])

    assert fraction == pytest.approx(0.2)
    assert metrics.steady_state_error(error) == pytest.approx(1.0)


def test_steady_state_ignores_the_transient():
    error = np.concatenate([np.full(500, 100.0), np.full(500, 2.0)])
    assert metrics.steady_state_error(error) == pytest.approx(2.0)


def test_steady_state_of_empty_is_nan():
    assert np.isnan(metrics.steady_state_error(np.array([])))


# ═══ Dynamic partition ═════════════════════════════════════════════════════════

def test_dynamic_partition_uses_kinematic_acceleration():
    """
    ═══ WHY Reference CARRIES A FIELD NO INSTRUMENT PRODUCES (§7.2) ═══

    An accelerometer reads SPECIFIC FORCE, which is ~1 g on a stationary body
    and ~0 in free fall — exactly backwards as a measure of how dynamic the
    motion is. Kinematic acceleration is gravity-free and says what the body is
    actually doing.

    Here the static half is genuinely motionless (zero kinematic acceleration)
    and the dynamic half is accelerating hard. A specific-force partition would
    classify them the other way round.
    """
    n = 100
    error = np.concatenate([np.full(n, 1.0), np.full(n, 5.0)])
    acceleration = np.zeros((2 * n, 3))
    acceleration[n:, 0] = 20.0                    # only the second half moves

    static, dynamic = metrics.dynamic_error(error, acceleration, threshold=1.0)
    assert static == pytest.approx(1.0)
    assert dynamic == pytest.approx(5.0)


def test_dynamic_threshold_is_the_callers():
    """
    What counts as dynamic depends on the study — a walking pedestrian and an
    aerobatic aircraft do not share a boundary — so fixing one here would embed
    an assumption the corpus should be varying.
    """
    error = np.array([1.0, 2.0, 3.0, 4.0])
    acceleration = np.zeros((4, 3))
    acceleration[:, 0] = [0.5, 1.5, 2.5, 3.5]

    low_static, _ = metrics.dynamic_error(error, acceleration, threshold=1.0)
    high_static, _ = metrics.dynamic_error(error, acceleration, threshold=3.0)
    assert low_static != high_static


def test_empty_partition_is_nan_not_zero():
    """
    A scenario with no dynamic phase has no dynamic error. Reporting 0.0 would
    read as perfect performance, which is the opposite of "not measured".
    """
    error = np.ones(10)
    acceleration = np.zeros((10, 3))
    static, dynamic = metrics.dynamic_error(error, acceleration, threshold=1.0)
    assert static == pytest.approx(1.0)
    assert np.isnan(dynamic)


# ═══ Reductions ════════════════════════════════════════════════════════════════

def test_reduction_order_is_fixed():
    """
    §11.4 — the set AND the order. Every published table has the same columns in
    the same places, which is what makes a comparison across papers possible at
    all.
    """
    assert metrics.ORDER == ("rms", "median", "p95", "max")


def test_summarize_keys_match_order():
    assert list(metrics.summarize(np.arange(100.0))) == list(metrics.ORDER)


def test_rms_penalises_excursions_more_than_a_mean():
    """
    Why rms is the default: an estimator with a brief large failure and one with
    a steady small offset should not report the same number, and a mean would
    say they do.

    Both series have mean 3.0 exactly — 100 samples at 3.0, versus 99 zeros and
    a single 300.0. The rms separates them by a factor of ten.
    """
    steady = np.full(100, 3.0)
    spiky = np.concatenate([np.zeros(99), np.array([300.0])])

    assert np.mean(steady) == pytest.approx(np.mean(spiky))
    assert metrics.rms(steady) == pytest.approx(3.0)
    assert metrics.rms(spiky) == pytest.approx(30.0)


def test_median_and_rms_diverge_on_tailed_data():
    """
    A large gap between the two is ITSELF the finding: it says the error is
    dominated by excursions rather than by a steady offset. Reported alongside
    rather than instead.
    """
    values = np.concatenate([np.full(95, 1.0), np.full(5, 50.0)])
    assert metrics.median(values) == pytest.approx(1.0)
    assert metrics.rms(values) > 10.0


@pytest.mark.parametrize("name,function", [
    ("rms", metrics.rms), ("median", metrics.median),
    ("p95", metrics.p95), ("max", metrics.maximum),
])
def test_empty_reductions_are_nan(name, function):
    """
    An empty selection means "no samples met this condition". Zero would read as
    perfect performance.
    """
    assert np.isnan(function(np.array([])))


def test_reductions_take_no_mask():
    """
    A caller wanting a subset slices first. rms(e[dynamic]) says plainly what it
    does; rms(e, mask=dynamic) is the same operation in a second spelling, and
    two call sites doing the same thing should not look different.
    """
    for function in (metrics.rms, metrics.median, metrics.p95, metrics.maximum):
        parameters = inspect.signature(function).parameters
        assert list(parameters) == ["values"]


def test_p95_sits_between_median_and_max():
    values = np.arange(1000.0)
    assert metrics.median(values) < metrics.p95(values) < metrics.maximum(values)

# ═══ §11.6 — Euler errors and the gimbal guard ═════════════════════════════════

def attitudes(*roll_pitch_yaw_degrees) -> np.ndarray:
    """
    (N,4) world -> body quaternions from AUTHORED (roll, pitch, yaw) triples:
    the convention a scenario uses and a run's quat_ref carries.
    """
    rpy = np.atleast_2d(np.asarray(roll_pitch_yaw_degrees, dtype=float))
    return Rotation.from_euler("ZYX", rpy[:, ::-1], degrees=True).inv().as_quat(
        scalar_first=True)


def test_euler_error_reads_back_the_authored_angles():
    """Against a level, north-of-east-zero reference, the error IS the attitude,
    in (roll, pitch, yaw) order: the quaternion's direction is handled."""
    error = metrics.euler_error(attitudes((10.0, 20.0, 30.0)), attitudes((0, 0, 0)))
    np.testing.assert_allclose(np.degrees(error), [[10.0, 20.0, 30.0]], atol=1e-9)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_euler_error_agrees_with_tilt_and_heading_for_small_errors(axis):
    """A small roll or pitch error is tilt and no heading; a small yaw error is
    heading and no tilt — the geometric split and the Euler one agree where
    both are well defined."""
    reference = (0.0, 0.0, 40.0)
    estimate = list(reference)
    estimate[axis] += 0.5
    q_est, q_ref = attitudes(estimate), attitudes(reference)

    euler = np.degrees(metrics.euler_error(q_est, q_ref))[0]
    tilt = np.degrees(metrics.tilt_error(q_est, q_ref))[0]
    heading = np.degrees(metrics.heading_error(q_est, q_ref))[0]

    expected = np.zeros(3)
    expected[axis] = 0.5
    np.testing.assert_allclose(euler, expected, atol=1e-9)
    if axis == 2:
        assert tilt == pytest.approx(0.0, abs=1e-9)
        assert heading == pytest.approx(0.5, rel=1e-9)
    else:
        assert tilt == pytest.approx(0.5, rel=1e-6)
        assert heading == pytest.approx(0.0, abs=1e-6)


def test_euler_error_wraps_across_the_half_turn():
    error = metrics.euler_error(attitudes((0, 0, -179.0)), attitudes((0, 0, 179.0)))
    np.testing.assert_allclose(np.degrees(error), [[0.0, 0.0, 2.0]], atol=1e-9)


def test_euler_error_stays_in_minus_pi_to_pi():
    rng = np.random.default_rng(3)
    q_est = Rotation.random(500, random_state=rng).as_quat(scalar_first=True)
    q_ref = Rotation.random(500, random_state=rng).as_quat(scalar_first=True)
    error = metrics.euler_error(q_est, q_ref)
    assert error.shape == (500, 3)
    assert np.all(error > -np.pi) and np.all(error <= np.pi)


def test_euler_error_is_sign_invariant():
    q_est = attitudes((10.0, -20.0, 130.0), (3.0, 4.0, -60.0))
    q_ref = attitudes((11.0, -19.0, 128.0), (2.0, 5.0, -59.0))
    np.testing.assert_allclose(metrics.euler_error(-q_est, q_ref),
                               metrics.euler_error(q_est, q_ref), atol=1e-12)


def test_gimbal_limit_defaults_to_85_degrees():
    assert ranges.MetricRanges.GIMBAL_LIMIT == np.deg2rad(85.0)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_gimbal_mask_at_its_limit_on_both_sides(sign):
    """Just inside the limit is kept, just outside is masked, nose up or down."""
    limit = np.degrees(ranges.MetricRanges.GIMBAL_LIMIT)
    nudge = np.degrees(1e-6)
    pitches = sign * np.array([limit - nudge, limit + nudge, 90.0, 0.0])
    q_ref = attitudes(*[(15.0, pitch, -70.0) for pitch in pitches])
    assert metrics.gimbal_mask(q_ref).tolist() == [False, True, True, False]


def test_gimbal_mask_takes_a_limit():
    q_ref = attitudes((0.0, 50.0, 0.0), (0.0, 40.0, 0.0))
    assert metrics.gimbal_mask(q_ref, np.deg2rad(45.0)).tolist() == [True, False]


@pytest.mark.parametrize("limit", [0.0, -0.1, np.pi / 2, 2.0])
def test_gimbal_mask_refuses_a_limit_outside_zero_to_ninety(limit):
    with pytest.raises(ValueError, match="limit"):
        metrics.gimbal_mask(attitudes((0, 0, 0)), limit)


# ═══ §11.7 — disturbances and recovery ═════════════════════════════════════════

T10 = np.arange(10.0)


@pytest.mark.parametrize("mask, windows", [
    ([0, 0, 0, 0, 0, 0, 0, 0, 0, 0], []),
    ([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], [[0, 2]]),                 # from the start
    ([0, 0, 0, 0, 1, 0, 0, 0, 0, 0], [[4, 5]]),                 # one sample
    ([0, 0, 0, 0, 0, 0, 0, 0, 1, 1], [[8, 9]]),                 # to the end
    ([1, 0, 1, 1, 0, 0, 1, 0, 0, 1], [[0, 1], [2, 4], [6, 7], [9, 9]]),
    ([1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [[0, 9]]),
])
def test_disturbance_windows_are_the_runs_of_the_mask(mask, windows):
    found = metrics.disturbance_windows(np.array(mask, dtype=bool), T10)
    assert found.shape == (len(windows), 2)
    np.testing.assert_array_equal(found, np.array(windows, dtype=float).reshape(-1, 2))


def test_each_disturbed_sample_owns_one_interval():
    """Away from the record's end, the durations add up to the time spent
    disturbed: the count of disturbed samples times the interval."""
    t = np.linspace(0.0, 2.0, 201)
    mask = np.zeros(201, dtype=bool)
    mask[[10, 11, 12, 50, 120, 121]] = True
    windows = metrics.disturbance_windows(mask, t)
    assert np.sum(windows[:, 1] - windows[:, 0]) == pytest.approx(6 * 0.01)


def test_disturbance_windows_refuse_mismatched_shapes():
    with pytest.raises(ValueError, match="shape"):
        metrics.disturbance_windows(np.zeros(3, dtype=bool), T10)


def test_dipole_mask_is_strictly_above_the_threshold():
    field = np.array([[0.0, 0.0, 0.5], [0.0, 0.6, 0.8], [0.0, 0.0, 1.5]])
    assert metrics.dipole_mask(field).tolist() == [False, False, True]
    assert metrics.dipole_mask(field, threshold=0.4).tolist() == [True, True, True]


def test_hard_iron_mask_marks_any_change_from_the_first_sample():
    offset = np.array([[5.0, 0, 0], [5.0, 0, 0], [5.0, 1e-12, 0], [5.0, 0, 0]])
    assert metrics.hard_iron_mask(offset).tolist() == [False, False, True, False]
    assert metrics.hard_iron_mask(np.zeros((0, 3))).tolist() == []


def test_dynamic_mask_is_dynamic_errors_partition():
    rng = np.random.default_rng(5)
    acceleration = rng.normal(scale=1.0, size=(400, 3))
    error = rng.uniform(size=400)
    mask = metrics.dynamic_mask(acceleration, threshold=1.2)
    static, dynamic = metrics.dynamic_error(error, acceleration, threshold=1.2)
    assert dynamic == pytest.approx(np.mean(error[mask]))
    assert static == pytest.approx(np.mean(error[~mask]))


def _step(settle_at, t_end=10.0):
    """1 kHz record: 5 degrees of error until `settle_at`, 0.1 degree after."""
    t = np.round(np.arange(0.0, t_end + 1e-9, 0.001), 9)
    error = np.where(t < settle_at, np.deg2rad(5.0), np.deg2rad(0.1))
    return t, error


def test_recovery_is_counted_from_the_windows_end():
    t, error = _step(settle_at=4.0)
    windows = np.array([[2.0, 3.0]])
    np.testing.assert_allclose(metrics.recovery_time(error, t, windows), [1.0],
                               atol=1e-9)


def test_an_error_settled_at_the_end_recovers_in_zero():
    t, error = _step(settle_at=2.5)
    np.testing.assert_allclose(metrics.recovery_time(error, t, [[2.0, 3.0]]), [0.0],
                               atol=1e-12)


def test_an_error_that_never_settles_has_no_recovery():
    t, error = _step(settle_at=np.inf)
    assert np.isnan(metrics.recovery_time(error, t, [[2.0, 3.0]])).all()


def test_a_window_that_closes_the_record_has_no_recovery():
    t, error = _step(settle_at=0.0)
    assert np.isnan(metrics.recovery_time(error, t, [[9.5, 10.0]])).all()
    assert np.isnan(metrics.recovery_time(error, t, [[8.0, 9.5]])).all()


def test_recovery_is_measured_per_window():
    t, error = _step(settle_at=4.0)
    recovery = metrics.recovery_time(error, t, [[1.0, 2.0], [2.5, 3.0], [6.0, 7.0]])
    np.testing.assert_allclose(recovery, [2.0, 1.0, 0.0], atol=1e-9)


def test_no_windows_no_recoveries():
    t, error = _step(settle_at=4.0)
    assert metrics.recovery_time(error, t, np.zeros((0, 2))).shape == (0,)


# ═══ §11.8 — gyroscope bias and consistency ════════════════════════════════════

def test_bias_error_is_signed_per_axis():
    b_est = np.array([[0.01, -0.02, 0.0]])
    b_ref = np.array([[0.02, -0.02, 0.005]])
    np.testing.assert_allclose(metrics.bias_error(b_est, b_ref),
                               [[-0.01, 0.0, -0.005]])


@pytest.mark.parametrize("shapes", [((3, 3), (4, 3)), ((3,), (3,)), ((2, 2), (2, 2))])
def test_bias_error_needs_two_matching_n_by_3_arrays(shapes):
    with pytest.raises(ValueError, match="bias_error"):
        metrics.bias_error(np.zeros(shapes[0]), np.zeros(shapes[1]))


def _drawn(n=20000, seed=11):
    """References, covariances, and estimates whose error is drawn from them."""
    rng = np.random.default_rng(seed)
    reference = Rotation.random(n, random_state=rng)
    factors = rng.normal(scale=0.02, size=(n, 3, 3))
    P = factors @ factors.transpose(0, 2, 1) + 1e-5 * np.eye(3)
    e = np.einsum("nij,nj->ni", np.linalg.cholesky(P), rng.normal(size=(n, 3)))
    estimate = reference * Rotation.from_rotvec(e).inv()
    return (estimate.as_quat(scalar_first=True),
            reference.as_quat(scalar_first=True), P, e)


def test_the_nees_error_is_the_world_frame_error_rotation():
    q_est, q_ref, P, e = _drawn(n=50)
    expected = np.einsum("ni,nij,nj->n", e, np.linalg.inv(P), e)
    np.testing.assert_allclose(metrics.nees(q_est, q_ref, P), expected, rtol=1e-6)


def test_nees_of_errors_drawn_from_p_averages_the_degrees_of_freedom():
    q_est, q_ref, P, _ = _drawn()
    summary = metrics.summarize_nees(metrics.nees(q_est, q_ref, P))
    assert summary["mean"] == pytest.approx(ranges.MetricRanges.NEES_DOF, abs=0.1)
    assert summary["in_bounds"] == pytest.approx(0.95, abs=0.01)


@pytest.mark.parametrize("scale, mean", [(0.25, 12.0), (4.0, 0.75)])
def test_nees_tells_overconfident_from_overcautious(scale, mean):
    """A covariance four times too small reads four times the dof; four times
    too large, a quarter."""
    q_est, q_ref, P, _ = _drawn()
    found = metrics.summarize_nees(metrics.nees(q_est, q_ref, scale * P))["mean"]
    assert found == pytest.approx(mean, rel=0.05)


def test_nees_is_sign_invariant_and_broadcasts_one_covariance():
    q_est, q_ref, _, _ = _drawn(n=20)
    P = np.diag([1e-3, 2e-3, 3e-3])
    np.testing.assert_allclose(metrics.nees(-q_est, q_ref, P),
                               metrics.nees(q_est, q_ref, np.tile(P, (20, 1, 1))))


def test_nees_refuses_a_singular_covariance():
    q = attitudes((1.0, 2.0, 3.0))
    with pytest.raises(ValueError, match="singular"):
        metrics.nees(q, q, np.diag([1e-3, 1e-3, 0.0]))


def test_nees_refuses_a_covariance_of_the_wrong_shape():
    q = attitudes((1.0, 2.0, 3.0), (4.0, 5.0, 6.0))
    with pytest.raises(ValueError, match="P must be"):
        metrics.nees(q, q, np.tile(np.eye(3), (3, 1, 1)))


def test_the_nees_bounds_are_the_chi_square_quantiles():
    from scipy.stats import chi2
    low, high = ranges.MetricRanges.NEES_BOUNDS
    assert low == chi2.ppf(0.025, ranges.MetricRanges.NEES_DOF)
    assert high == chi2.ppf(0.975, ranges.MetricRanges.NEES_DOF)


def test_summarize_nees_of_nothing_is_nan():
    summary = metrics.summarize_nees(np.zeros(0))
    assert np.isnan(summary["mean"]) and np.isnan(summary["in_bounds"])
    
# ═══ §11.5 — no framework dependency ═══════════════════════════════════════════

def test_metrics_import_nothing_from_sensors_or_ahrs():
    """
    ═══ THE STATED CONTRIBUTION (§2.3, §11.5) ═══

    A researcher with their own recordings and their own filter must be able to
    adopt these definitions without adopting the framework. A metric that
    required a Reference object would not be one.

    scipy IS permitted — Rotation is a numerical dependency, not the generation
    half. The rule is that metrics loads no emendo.sensors and no pygeomag.
    """
    root = pathlib.Path(inspect.getfile(metrics)).parent
    offenders = []

    for path in root.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            for name in names:
                if "sensors" in name or "ahrs" in name or "pygeomag" in name:
                    offenders.append(f"{path.name}: {name}")

    assert not offenders, f"metrics imports the framework: {offenders}"


def test_metrics_take_plain_arrays():
    """
    Not emendo types. Asserted by calling every function with bare numpy and
    nothing else in scope — if any signature required a Reference or an
    IdealChannels, this would not compile.
    """
    q = quats((10.0, 5.0, 0.0), (11.0, 5.0, 0.0))
    t = np.array([0.0, 1.0])
    error = metrics.attitude_error(q, q)

    metrics.tilt_error(q, q)
    metrics.heading_error(q, q)
    metrics.field_error_split(q, q, np.array([0.0, 20.0, -40.0]))
    metrics.convergence_time(error, t)
    metrics.steady_state_error(error)
    metrics.dynamic_error(error, np.zeros((2, 3)), threshold=1.0)
    metrics.summarize(error)
    metrics.euler_error(q, q)
    metrics.gimbal_mask(q)
    metrics.dipole_mask(np.zeros((2, 3)))
    metrics.hard_iron_mask(np.zeros((2, 3)))
    metrics.dynamic_mask(np.zeros((2, 3)))
    windows = metrics.disturbance_windows(np.array([True, False]), t)
    metrics.recovery_time(error, t, windows)
    metrics.bias_error(np.zeros((2, 3)), np.zeros((2, 3)))
    metrics.summarize_nees(metrics.nees(q, q, np.eye(3)))