"""
Tier 6 tests.

THE THING THIS TIER EXISTS FOR, stated once: a sampled maximum is not a
maximum. Taking the max over a grid misses peaks between samples, and refining
the grid only moves the threshold at which you notice. §5.2.1's structural
interface is what lets the verdict come from the polynomial instead.

[VERIFIED: computed] The fixture below has a true peak speed of 4.0333 m/s that
a 5-point grid reports as 2.4 — a 40% miss. That is not a contrived edge case;
it is what a coarse live-tier check does to an ordinary trajectory.

WHAT MATTERS HERE

1. EXACTNESS. Peaks and spans must match a densely-sampled reference to well
   under any tolerance a grid could achieve.
2. THE DISAGREEMENT. report() and flags() answering differently is CORRECT, and
   is asserted rather than avoided — if a future refactor made them agree by
   sampling the report, these tests would go green for the wrong reason.
3. THE PARALLEL FORK (§7.3). ConstraintChecker must not touch GroundTruth,
   gravity or attitude.
4. KNOT ATTRIBUTION (divergence 42). Spans crossing a breakpoint merge into one
   rather than double-counting.
"""

import numpy as np
import pytest

from emendo.constants import physical
from emendo.errors import ConfigurationError
from emendo.sensors.constraints import (
    ConstraintChecker, ConstraintReport, Limits, Violation, Zone,
)
from emendo.sensors.generators import (
    AuthoredData, Generator, GeneratorConfig, Timeline, EndpointConditions
)


ANCHOR = (41.9, 12.5, 0.0)
DATE = 2026.5


def timeline(t, values):
    return Timeline(t=np.asarray(t, float), values=np.asarray(values, float),
                    value_shape=(3,))


def generator(east, duration=4.0, order=3, kinematic="cubic"):
    """
    A trajectory along east only, from an explicit list of keyframe positions.
    One axis keeps the expected values arithmetic rather than geometric.
    """
    east = np.asarray(east, float)
    t = np.linspace(0.0, duration, east.size)
    pos = np.stack([east, np.zeros_like(east), np.zeros_like(east)], axis=-1)
    data = AuthoredData(anchor=ANCHOR, date=DATE,
                        position=timeline(t, pos),
                        attitude=timeline(t, np.zeros((east.size, 3))))
    config = GeneratorConfig(
        authored=data, kinematic=kinematic, attitude="spline", magnetic="anchor",
        spline_order=order, endpoints=EndpointConditions()
    )
    return Generator(config)


#: The fixture whose peak a coarse grid misses. [VERIFIED: computed] true max
#: speed 4.0333; a 5-point grid reports 2.4.
PEAKY = [0.0, 3.0, 3.2, 3.0, 0.0]


def dense(gen, order=1, n=20001):
    """A densely-sampled reference maximum, for checking the exact answer."""
    t = np.linspace(0.0, gen.duration, n)
    values = (gen.position, gen.velocity, gen.acceleration, gen.jerk)[order](t)
    return float(np.linalg.norm(values, axis=1).max())


def limits(**kw):
    return Limits(**kw)


def report_of(gen, lim, n=401, tier="authoritative"):
    checker = ConstraintChecker(gen, lim)
    t = np.linspace(0.0, gen.duration, n)
    return checker.report(checker.flags(t), tier=tier,
                          grid_rate=(n - 1) / gen.duration, t=t)


# ═══ Exactness ═════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("name,order", [("speed", 1), ("accel", 2), ("jerk", 3)])
def test_peaks_match_a_dense_reference(name, order):
    """
    The exact peak must match a 20,001-point sampling to float precision — not
    to grid tolerance. If it only matched loosely, the root-finding would be
    approximating what it is supposed to compute.
    """
    gen = generator(PEAKY)
    result = report_of(gen, limits())
    assert result.peaks[name] == pytest.approx(dense(gen, order), rel=1e-4)


def test_exact_peak_beats_a_coarse_grid():
    """
    ═══ THE POINT OF THE TIER ═══

    [VERIFIED: computed] True peak speed 4.0333; a 5-point grid sees 2.4. The
    report must find the former regardless of how coarse the flag grid is,
    because it never looks at the grid.
    """
    gen = generator(PEAKY)
    coarse = report_of(gen, limits(), n=5)
    fine = report_of(gen, limits(), n=20001)

    assert coarse.peaks["speed"] == pytest.approx(fine.peaks["speed"], rel=1e-9)
    assert coarse.peaks["speed"] == pytest.approx(4.0333, rel=1e-3)

    t = np.linspace(0.0, gen.duration, 5)
    sampled = float(np.linalg.norm(gen.velocity(t), axis=1).max())
    assert sampled == pytest.approx(2.4, rel=1e-3)
    assert coarse.peaks["speed"] > sampled * 1.5


def test_peaks_are_identical_across_tiers():
    """
    §6.6 — the exact half is what makes the authoritative tier authoritative.
    Two grids differing 100x must produce byte-identical peaks; only the counts
    may differ.
    """
    gen = generator(PEAKY)
    live = report_of(gen, limits(), n=21, tier="live")
    auth = report_of(gen, limits(), n=2001, tier="authoritative")

    for name in Violation.names():
        assert live.peaks[name] == auth.peaks[name]
    assert live.spans == auth.spans


@pytest.mark.parametrize("kinematic,order", [("cubic", 3), ("quintic", 5)])
def test_exactness_holds_at_both_spline_orders(kinematic, order):
    gen = generator([0.0, 3.0, 3.2, 3.0, 1.0, 0.0],
                    kinematic=kinematic, order=order)
    result = report_of(gen, limits())
    assert result.peaks["speed"] == pytest.approx(dense(gen, 1), rel=1e-4)
    assert result.peaks["accel"] == pytest.approx(dense(gen, 2), rel=1e-4)


# ═══ The disagreement ══════════════════════════════════════════════════════════

def test_report_can_violate_where_flags_do_not():
    """
    ═══ CORRECT, NOT CONTRADICTORY ═══

    A limit between the sampled max (2.4) and the true peak (4.03) is exceeded
    in fact and invisible on a 5-point grid. The report must say violated; the
    flag array must be empty.

    Asserted so a future refactor cannot make the two agree by sampling the
    report — that would turn this test green for the wrong reason, so it checks
    BOTH halves rather than just the verdict.
    """
    gen = generator(PEAKY)
    lim = limits(max_velocity=3.0)
    checker = ConstraintChecker(gen, lim)

    t = np.linspace(0.0, gen.duration, 5)
    flags = checker.flags(t)
    result = checker.report(flags, tier="live", grid_rate=1.0, t=t)

    assert result.violated
    assert "speed" in result.names
    assert np.count_nonzero(flags & Violation.SPEED) == 0
    assert result.counts["speed"] == 0


def test_violated_reads_the_exact_verdict_not_the_counts():
    gen = generator(PEAKY)
    result = report_of(gen, limits(max_velocity=3.0), n=5)
    assert result.violated is True
    assert sum(result.counts.values()) == 0


def test_a_fine_grid_agrees_with_the_report():
    """The converse: refine enough and the flags catch up. Convergence, not
    equivalence."""
    gen = generator(PEAKY)
    checker = ConstraintChecker(gen, limits(max_velocity=3.0))
    flags = checker.flags(np.linspace(0.0, gen.duration, 5001))
    assert np.count_nonzero(flags & Violation.SPEED) > 0


# ═══ Spans ═════════════════════════════════════════════════════════════════════

def test_spans_bracket_the_violation():
    """
    Exact crossing times. Sampling densely inside a reported span must show the
    limit exceeded throughout, and sampling just outside must not.
    """
    gen = generator(PEAKY)
    lim = limits(max_velocity=3.0)
    result = report_of(gen, lim)

    assert result.spans["speed"], "expected at least one span"
    for start, end in result.spans["speed"]:
        inside = np.linspace(start + 1e-6, end - 1e-6, 50)
        speeds = np.linalg.norm(gen.velocity(inside), axis=1)
        assert speeds.min() > lim.max_velocity * 0.999

        if start > 1e-3:
            before = float(np.linalg.norm(gen.velocity(np.array([start - 1e-3]))))
            assert before < lim.max_velocity


def test_spans_merge_across_a_knot():
    """
    DIVERGENCE 42. A violation crossing a breakpoint is found as two spans, one
    per segment, meeting exactly at the knot. Reporting them separately would
    double the apparent number of excursions.

    The fixture violates over a long stretch spanning several knots, so an
    unmerged implementation would report one span per segment.
    """
    gen = generator(PEAKY)
    result = report_of(gen, limits(max_velocity=1.0))
    breaks = gen.breakpoints()

    assert len(result.spans["speed"]) < breaks.size - 1
    for start, end in result.spans["speed"]:
        assert end > start


def test_duration_violating_sums_the_spans():
    gen = generator(PEAKY)
    result = report_of(gen, limits(max_velocity=3.0))
    expected = sum(end - start for start, end in result.spans["speed"])
    assert result.duration_violating["speed"] == pytest.approx(expected)


def test_no_violation_gives_no_spans():
    gen = generator(PEAKY)
    result = report_of(gen, limits(max_velocity=1000.0))
    assert result.spans["speed"] == []
    assert result.duration_violating["speed"] == 0.0
    assert not result.violated


# ═══ Lateral acceleration ══════════════════════════════════════════════════════

def test_straight_line_has_no_lateral_acceleration():
    """
    Along one axis, acceleration is parallel to velocity everywhere, so the
    perpendicular component is zero. Catches a sign or projection error in the
    rational-function form, which would otherwise produce a plausible nonzero
    number.

    Tolerance is 1e-4, not float-exact: the rational form computes
    |a|^2|v|^2 - (a.v)^2, a difference of large nearly-equal quantities, so a
    few 1e-6 of cancellation is arithmetic rather than a projection error. A
    real sign or axis error would be O(|a|), which is ~4 here — four orders
    above this bound.
    """
    gen = generator(PEAKY)
    result = report_of(gen, limits())
    assert result.peaks["lateral"] == pytest.approx(0.0, abs=1e-4)


def test_lateral_is_exact_for_a_curved_path():
    """
    A curved trajectory, checked against a dense reference computed the direct
    way — |a|^2 - (a.v_hat)^2 — so the rational form is validated against the
    definition rather than against itself.
    """
    t = np.linspace(0.0, 4.0, 7)
    pos = np.stack([10.0 * t / 4.0, 5.0 * np.sin(np.pi * t / 4.0),
                    np.zeros_like(t)], axis=-1)
    data = AuthoredData(anchor=ANCHOR, date=DATE,
                        position=timeline(t, pos),
                        attitude=timeline(t, np.zeros((7, 3))))
    gen = Generator(GeneratorConfig(
        authored=data, kinematic="cubic", attitude="spline", magnetic="anchor",
        spline_order=3, endpoints=EndpointConditions(),
    ))

    fine = np.linspace(0.0, 4.0, 20001)
    v, a = gen.velocity(fine), gen.acceleration(fine)
    speed = np.linalg.norm(v, axis=1)
    moving = speed > 1e-3
    unit = v[moving] / speed[moving, None]
    along = np.einsum("ij,ij->i", a[moving], unit)
    total = np.linalg.norm(a[moving], axis=1)
    expected = np.sqrt(np.maximum(total ** 2 - along ** 2, 0.0)).max()

    result = report_of(gen, limits())
    assert result.peaks["lateral"] == pytest.approx(expected, rel=1e-3)


def test_lateral_ignores_the_stationary_endpoints():
    """
    a_lat is 0/0 at rest, and `clamped` endpoints mean EVERY trajectory starts
    and ends there. Without the Epsilons.VELOCITY guard every scenario would
    report a spurious lateral peak — so the guard is what makes the constraint
    usable at all, not a refinement.
    """
    gen = generator(PEAKY)
    result = report_of(gen, limits(max_lateral_acceleration=0.1))
    assert result.peaks["lateral"] < 1.0
    assert not (result.exceeded & Violation.LATERAL)


# ═══ Zone ══════════════════════════════════════════════════════════════════════

def test_extent_matches_the_dense_position_range():
    gen = generator(PEAKY)
    result = report_of(gen, limits())
    fine = gen.position(np.linspace(0.0, gen.duration, 20001))
    low, high = result.extent
    np.testing.assert_allclose(low, fine.min(axis=0), atol=1e-3)
    np.testing.assert_allclose(high, fine.max(axis=0), atol=1e-3)


def test_zone_violation_is_per_axis():
    """
    A box, not a radius. The trajectory reaches ~3.2 east and stays at zero on
    the other axes, so a box tight on east and generous elsewhere must still
    flag — a distance-based test would not.
    """
    gen = generator(PEAKY)
    zone = Zone(x=(-1.0, 2.0), y=(-500.0, 500.0), z=(-500.0, 500.0))
    result = report_of(gen, limits(zone=zone))
    assert result.exceeded & Violation.VOLUME
    assert result.peaks["volume"] > 1.0


def test_zone_overshoot_is_measured_in_metres():
    """peaks["volume"] is how far past the wall, which is the figure that tells
    an author how much to widen the box."""
    gen = generator(PEAKY)
    zone = Zone(x=(-1.0, 2.0), y=(-500.0, 500.0), z=(-500.0, 500.0))
    result = report_of(gen, limits(zone=zone))
    _, high = result.extent
    assert result.peaks["volume"] == pytest.approx(high[0] - 2.0, rel=1e-3)


def test_trajectory_inside_the_zone_does_not_violate():
    gen = generator(PEAKY)
    zone = Zone(x=(-10.0, 10.0), y=(-10.0, 10.0), z=(-10.0, 10.0))
    result = report_of(gen, limits(zone=zone))
    assert not (result.exceeded & Violation.VOLUME)
    assert result.spans["volume"] == []


# ═══ Optional limits ═══════════════════════════════════════════════════════════

def test_unset_limits_are_not_checked():
    """
    A scenario constraining only volume declares only zone. Requiring all six
    would force an author to invent numbers, and an invented number produces a
    verdict nobody meant.
    """
    gen = generator(PEAKY)
    result = report_of(gen, limits())
    assert not result.violated
    assert all(spans == [] for spans in result.spans.values())


def test_peaks_are_reported_even_when_unlimited():
    """Peaks are informational, so they are computed whether or not a threshold
    exists — an author sizing a limit needs the number first."""
    gen = generator(PEAKY)
    result = report_of(gen, limits())
    assert result.peaks["speed"] > 0.0
    assert result.peaks["accel"] > 0.0


# ═══ Angular rate (C12): checked on samples ═══════════════════════════════════

def turning(yaw_degrees, duration=4.0):
    """At rest at the origin, yawing through the given keyframe headings."""
    yaw = np.asarray(yaw_degrees, float)
    t = np.linspace(0.0, duration, yaw.size)
    attitude = np.stack([np.zeros_like(yaw), np.zeros_like(yaw), yaw], axis=-1)
    data = AuthoredData(anchor=ANCHOR, date=DATE,
                        position=timeline(t, np.zeros((yaw.size, 3))),
                        attitude=timeline(t, attitude))
    return Generator(GeneratorConfig(
        authored=data, kinematic="cubic", attitude="spline", magnetic="anchor",
        spline_order=3, endpoints=EndpointConditions()))


#: A yaw that sweeps fast through the middle: |omega| peaks inside segments.
SWEEP = [0.0, 10.0, 170.0, 180.0, 180.0]


def sampled_rate(gen, t):
    return np.linalg.norm(gen.angular_rate_world(t), axis=1)


def test_rate_keeps_bit_16_and_is_checked_on_samples():
    assert int(Violation.RATE) == 16
    assert Violation.RATE in Violation.checked()
    assert Violation.sampled() == (Violation.RATE,)
    assert Violation.names() == ("speed", "accel", "lateral", "jerk", "rate",
                                 "volume")


def test_rate_flags_mark_exactly_the_samples_over_the_limit():
    gen = turning(SWEEP)
    t = np.linspace(0.0, gen.duration, 401)
    limit = 0.5 * sampled_rate(gen, t).max()
    flags = ConstraintChecker(gen, limits(max_angular_rate=limit)).flags(t)
    np.testing.assert_array_equal((flags & Violation.RATE) != 0,
                                  sampled_rate(gen, t) > limit)


def test_rate_peak_is_the_largest_sampled_rate():
    gen = turning(SWEEP)
    result = report_of(gen, limits())
    t = np.linspace(0.0, gen.duration, 401)
    assert result.peaks["rate"] == sampled_rate(gen, t).max()


def test_rate_violation_is_reported_with_its_spans_and_count():
    gen = turning(SWEEP)
    t = np.linspace(0.0, gen.duration, 401)
    rate = sampled_rate(gen, t)
    limit = 0.5 * rate.max()
    result = report_of(gen, limits(max_angular_rate=limit))

    assert result.exceeded & Violation.RATE
    assert "rate" in result.names
    assert result.counts["rate"] == int(np.count_nonzero(rate > limit))
    over = t[rate > limit]
    assert result.spans["rate"][0][0] == over[0]
    assert result.spans["rate"][-1][1] == over[-1]
    for start, end in result.spans["rate"]:
        inside = (t >= start) & (t <= end)
        assert np.all(rate[inside] > limit)


def test_rate_under_its_limit_is_not_exceeded():
    gen = turning(SWEEP)
    result = report_of(gen, limits(max_angular_rate=100.0))
    assert not (result.exceeded & Violation.RATE)
    assert result.spans["rate"] == [] and result.counts["rate"] == 0


def test_rate_without_a_limit_reports_a_peak_and_nothing_else():
    gen = turning(SWEEP)
    result = report_of(gen, limits())
    assert result.peaks["rate"] > 0.0
    assert not result.violated and result.spans["rate"] == []


def test_rate_figures_are_grid_bound():
    """Unlike the other five: a coarser grid sees a different peak."""
    gen = turning(SWEEP)
    fine = report_of(gen, limits(), n=4001).peaks["rate"]
    coarse = report_of(gen, limits(), n=6).peaks["rate"]
    assert coarse < fine


def test_an_isolated_flagged_sample_is_a_zero_length_span():
    t = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    flagged = np.array([False, True, False, True, True, False])
    assert ConstraintChecker._sampled_spans(t, flagged) == [(1.0, 1.0), (3.0, 4.0)]


def test_report_refuses_a_grid_that_does_not_match_the_flags():
    gen = turning(SWEEP)
    checker = ConstraintChecker(gen, limits())
    t = np.linspace(0.0, gen.duration, 11)
    with pytest.raises(ValueError, match="samples"):
        checker.report(checker.flags(t), tier="live", grid_rate=2.5, t=t[:-1])


# ═══ Structure and boundaries ══════════════════════════════════════════════════


def test_checker_never_touches_ground_truth():
    """
    §7.3 — the parallel fork. Constraints are properties of the TRAJECTORY, so
    the checker sees no gravity, no attitude and no frame conversion. Peak
    SPECIFIC force is exactly the figure that cannot be reported here.

    Checked on the IMPORT GRAPH rather than the source text: the module
    docstring legitimately names GroundTruth in order to say it does not use it,
    and a grep cannot tell prose from code.
    """
    import ast
    import inspect
    from emendo.sensors.constraints import _check

    tree = ast.parse(inspect.getsource(_check))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.update(alias.name for alias in node.names)
            imported.add(node.module or "")
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)

    for forbidden in ("GroundTruth", "GravityModel", "_ground_truth",
                      "_gravity_model", "IdealChannels", "Reference"):
        assert forbidden not in imported


def test_construction_never_fails_on_feasibility():
    """§6.3 — a trajectory violating every limit constructs fine. Findings are
    data, not exceptions."""
    gen = generator(PEAKY)
    lim = limits(max_velocity=0.001, max_acceleration=0.001, max_jerk=0.001,
                 zone=Zone(x=(-1.0, 1.0), y=(-1.0, 1.0), z=(-1.0, 1.0)))
    result = report_of(gen, lim)
    assert result.violated
    assert len(result.names) >= 3


def test_degenerate_limits_are_reported_not_raised():
    """
    §6.4 — max_acceleration below one g means a body in free fall already
    violates. Legal, since a scenario may deliberately probe past an envelope,
    so it is a finding rather than an error.
    """
    lim = limits(max_acceleration=physical.Gravity.NOMINAL - 1.0)
    assert lim.degenerate
    result = report_of(generator(PEAKY), lim)
    assert result.degenerate


def test_report_serializes():
    """§13.2 and §10.4 both write this to JSON, and a report that fails to
    serialize at the end of a long run is a poor way to find out."""
    import json
    gen = generator(PEAKY)
    result = report_of(gen, limits(max_velocity=3.0))
    text = json.dumps(result.to_dict())
    assert json.loads(text)["violated"] is True


def test_tier_must_be_a_declared_level():
    gen = generator(PEAKY)
    checker = ConstraintChecker(gen, limits())
    t = np.linspace(0.0, 4.0, 11)
    flags = checker.flags(t)
    with pytest.raises(ConfigurationError, match="tier"):
        checker.report(flags, tier="provisional", grid_rate=2.5, t=t)


def test_flags_are_uint8_and_one_per_sample():
    gen = generator(PEAKY)
    checker = ConstraintChecker(gen, limits(max_velocity=1.0))
    t = np.linspace(0.0, 4.0, 137)
    flags = checker.flags(t)
    assert flags.dtype == np.uint8
    assert flags.shape == (137,)


def test_flags_pack_multiple_violations_per_sample():
    """One bit per constraint in one uint8, so the published array stays (N,)
    rather than (N,6) — six times the bytes for the same information."""
    gen = generator(PEAKY)
    checker = ConstraintChecker(gen, limits(max_velocity=0.1,
                                            max_acceleration=0.1))
    flags = checker.flags(np.linspace(0.0, 4.0, 501))
    both = Violation.SPEED | Violation.ACCEL
    assert np.any((flags & both) == both)