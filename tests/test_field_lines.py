"""
tests/test_field_lines.py

Field lines of the dipoles, for drawing (v1.2.0): seeds on each dipole's
central disc, one line per seed through the summed field, running to the next
central disc it crosses — its own once it has left, or another dipole's.

The geometry checked here is the ruling's, not the implementation's: what the
lines must look like whatever integrator draws them. Tolerances are relative to
the dipole's size, because the tracer is a drawing tool (LINE_TOLERANCE).
"""

# Imports
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from emendo.constants import physical
from emendo.sensors.generators import Dipole, FieldLine, trace_field_lines

# Implementation
ROD = dict(diameter=0.02, length=0.05)              # m, a small neodymium rod


def dipole(centre=(0.0, 0.0, 0.0), heading=90.0, dip=0.0, intensity=2.0e5,
           enabled=True, **shape):
    shape = shape or ROD
    return Dipole(centre=np.asarray(centre, float), heading=heading, dip=dip,
                  intensity=intensity, enabled=enabled, **shape)


def trace(*dipoles, reach=1.0, lines=8, sections=2):
    return trace_field_lines(tuple(dipoles), reach=reach, lines=lines,
                             sections=sections)


def on_disc(magnet, point):
    """Whether a point lies on a dipole's central disc."""
    offset = point - magnet.centre
    along = offset @ magnet.axis
    return (abs(along) < 1e-9 * ROD["length"]
            and np.linalg.norm(offset - along * magnet.axis) < magnet.radius)


def surface_distance(magnet, points):
    """Distance from outside to one dipole's surface, 0 inside."""
    offset = points - magnet.centre
    z = np.abs(offset @ magnet.axis)
    rho = np.linalg.norm(offset - np.outer(offset @ magnet.axis, magnet.axis),
                         axis=1)
    return np.hypot(np.maximum(rho - magnet.radius, 0.0),
                    np.maximum(z - magnet.length / 2, 0.0))


# ─── Seeds and counts ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("lines, sections", [(4, 1), (6, 2), (12, 3)])
def test_one_line_per_seed(lines, sections):
    traced = trace(dipole(), lines=lines, sections=sections)
    assert len(traced) == lines * sections
    assert all(isinstance(line, FieldLine) for line in traced)


@pytest.mark.parametrize("sections", [1, 2, 3])
def test_seeds_sit_on_evenly_spaced_circles_of_the_central_section(sections):
    """1 section: R/2. 2: R/3 and 2R/3. An isolated loop starts at its seed."""
    magnet = dipole()
    traced = trace(magnet, lines=4, sections=sections)
    seeds = np.array([line.points[0] for line in traced])
    offset = seeds - magnet.centre
    np.testing.assert_allclose(offset @ magnet.axis, 0.0, atol=1e-15)
    radii = np.linalg.norm(offset, axis=1).reshape(sections, 4)
    expected = magnet.radius * np.arange(1, sections + 1) / (sections + 1)
    np.testing.assert_allclose(radii, np.repeat(expected[:, None], 4, axis=1),
                               rtol=1e-12)


def test_no_enabled_dipoles_no_lines():
    assert trace() == []
    assert trace(dipole(enabled=False)) == []


# ─── One dipole ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("shape", [ROD, dict(diameter=0.04, length=0.004),
                                   dict(diameter=0.004, length=0.1)])
def test_an_isolated_dipole_draws_closed_loops(shape):
    """Back through its own seed: the loop ends exactly on it."""
    magnet = dipole(**shape)
    for line in trace(magnet, reach=1.0, lines=6, sections=3):
        assert line.ends == ("dipole", "dipole")
        np.testing.assert_array_equal(line.points[0], line.points[-1])


def test_a_loop_runs_along_b_out_of_the_north_face():
    """Ordered along B: inside the magnet B points south to north."""
    magnet = dipole(heading=30.0, dip=20.0)
    for line in trace(magnet, lines=4, sections=1):
        assert (line.points[1] - line.points[0]) @ magnet.axis > 0.0


def test_the_copies_around_the_axis_are_rotations_of_each_other():
    magnet = dipole()
    lines = 6
    traced = trace(magnet, lines=lines, sections=1)
    turn = Rotation.from_rotvec(2.0 * np.pi / lines * magnet.axis)
    first = traced[0].points
    second = turn.apply(first - magnet.centre) + magnet.centre
    np.testing.assert_allclose(second, traced[1].points[:len(second)],
                               atol=1e-5 * ROD["length"])


def test_doubling_every_length_doubles_every_point():
    small = trace(dipole(centre=(0.1, 0.2, 0.3)), reach=0.05)
    large = trace(dipole(centre=(0.2, 0.4, 0.6), diameter=0.04, length=0.1),
                  reach=0.1)
    for a, b in zip(small, large):
        assert a.ends == b.ends
        np.testing.assert_allclose(2.0 * a.points, b.points,
                                   atol=1e-5 * ROD["length"])


def test_intensity_does_not_move_a_single_dipoles_lines():
    weak, strong = trace(dipole(intensity=1.0e4)), trace(dipole(intensity=1.0e6))
    for a, b in zip(weak, strong):
        assert a.ends == b.ends
        np.testing.assert_allclose(a.points, b.points, atol=1e-5 * ROD["length"])
        np.testing.assert_allclose(b.strength, 100.0 * a.strength, rtol=1e-4)


def test_reach_cuts_lines_where_they_leave_it():
    """Small reach: the outer loops open, cut just past `reach` from the
    surface at both ends; the tight inner loops still close."""
    magnet = dipole()
    reach = 0.05
    traced = trace(magnet, reach=reach, lines=4, sections=3)
    ends = {line.ends for line in traced}
    assert ends == {("reach", "reach"), ("dipole", "dipole")}
    for line in traced:
        if line.ends != ("reach", "reach"):
            continue
        distance = surface_distance(magnet, line.points)
        assert distance[0] > reach and distance[-1] > reach
        assert np.all(distance[1:-1] <= reach)


# ─── Several dipoles ───────────────────────────────────────────────────────────

def test_lines_merge_into_a_facing_dipole():
    """Two rods on one axis, north facing south: lines leaving the first end
    inside the second, on its central disc, where its own lines take over."""
    first, second = dipole(), dipole(centre=(0.07, 0.0, 0.0))
    traced = trace(first, second, lines=8, sections=2)
    merged = [line for line in traced if line.dipole == 0
              and on_disc(second, line.points[-1])]
    assert merged
    assert all(line.ends == ("dipole", "dipole") for line in merged)


def test_a_merged_line_that_misses_its_seed_still_ends_on_its_own_disc():
    """At an angle, lines come back a little off their seed: they end on
    their own disc, inside the magnet, instead of winding on."""
    first = dipole()
    second = dipole(centre=(0.05, 0.08, 0.0), heading=200.0, dip=-10.0)
    traced = trace(first, second, lines=8, sections=2)
    assert all(line.ends == ("dipole", "dipole") for line in traced)
    assert all(on_disc(first, line.points[-1]) or on_disc(second, line.points[-1])
               for line in traced)
    assert max(len(line.points) for line in traced) < physical.Dipoles.LINE_POINTS


def test_a_disabled_dipole_is_not_there():
    alone = trace(dipole())
    beside = trace(dipole(centre=(0.07, 0.0, 0.0), enabled=False), dipole())
    assert [line.dipole for line in beside] == [1] * len(alone)
    for a, b in zip(alone, beside):
        assert a.ends == b.ends
        np.testing.assert_array_equal(a.points, b.points)


def test_the_same_scene_gives_the_same_lines_bit_for_bit():
    scene = (dipole(), dipole(centre=(0.05, 0.08, 0.0), heading=200.0, dip=-10.0))
    for a, b in zip(trace(*scene), trace(*scene)):
        assert a.ends == b.ends
        np.testing.assert_array_equal(a.points, b.points)
        np.testing.assert_array_equal(a.strength, b.strength)


# ─── Strength ──────────────────────────────────────────────────────────────────

def test_strength_is_the_summed_field_at_each_point():
    scene = (dipole(), dipole(centre=(0.0, 0.1, 0.0), intensity=5.0e4))
    for line in trace(*scene, lines=4, sections=1):
        total = sum(magnet.field(line.points) for magnet in scene)
        np.testing.assert_allclose(line.strength,
                                   np.linalg.norm(total, axis=1), rtol=1e-12)


def test_far_away_strength_falls_as_a_point_dipole():
    """At a loop's farthest point, several lengths out: |B| -> m' sqrt(3 cos^2
    + 1) / r^3, with m' = intensity sqrt(a^2 + b^2) a^2 / 2 (test_generators).
    Near the magnet it is far stronger, up to the cap."""
    magnet = dipole()
    a, b = ROD["diameter"] / 2, ROD["length"] / 2
    moment = 2.0e5 * np.hypot(a, b) * a * a / 2
    line = trace(magnet, lines=4, sections=3)[0]               # the widest loop
    offset = line.points - magnet.centre
    r = np.linalg.norm(offset, axis=1)
    far = r.argmax()
    assert r[far] > 5 * ROD["length"]
    cosine = offset[far] @ magnet.axis / r[far]
    expected = moment * np.sqrt(3 * cosine ** 2 + 1) / r[far] ** 3
    assert line.strength[far] == pytest.approx(expected, rel=0.03)
    assert line.strength.max() == pytest.approx(2.0e5, rel=1e-9)


def test_the_tracing_constants_are_as_ruled():
    """Not a physics check: a change of these is a change of the drawing,
    and should be deliberate."""
    assert 0.0 < physical.Dipoles.LINE_STEP < 1.0
    assert 0.0 < physical.Dipoles.LINE_FLOOR < 1.0
    assert physical.Dipoles.LINE_POINTS >= physical.Dipoles.LINE_STAGE >= 1