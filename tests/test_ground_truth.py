"""
Tier 3 tests, including the §14 step 4 KNOWN-ANSWER GATE.

WHY THIS FILE IS THE GATE. Everything before it was checkable in isolation: a
spline interpolates, a noise has a slope, a triad is orthonormal. This is the
first point where the conventions have to COMPOSE — ENU world, FLU body,
gravity sign, world->body direction, quaternion order — and a mistake in any one
of them produces data of the right magnitude pointing somewhere plausible.

That is the failure mode the whole file is arranged around. No range check
catches it, no component test catches it, and an estimator fed such data
converges confidently to a wrong answer. §14 puts a gate here for that reason:
nothing downstream should be written until these pass.

THE ANCHOR IS NOT AT 9.80665. Gravity at 41.9N is the Somigliana value, roughly
9.8038 — so tests compare against truth.gravity_magnitude, not against
physical.Gravity.NOMINAL. Using NOMINAL would either fail or force a tolerance
loose enough to hide a real error.
"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from emendo.constants import conventions, physical
from emendo.sensors import GravityModel, GroundTruth
from emendo.sensors.generators import (
    AuthoredData, Dipole, Generator, GeneratorConfig, Rest, Timeline,
    EndpointConditions,
)


ANCHOR = (41.9, 12.5, 0.0)
DATE = 2026.5
DURATION = 10.0


def timeline(t, values):
    return Timeline(t=np.asarray(t, float), values=np.asarray(values, float),
                    value_shape=(3,))


def static_truth(roll=0.0, pitch=0.0, yaw=0.0, n=6):
    """
    A body that does not move and does not rotate, at a fixed attitude.

    THE GATE FIXTURE. Every derivative is zero, so specific force is exactly
    -g_world rotated into the body frame and nothing else contributes. Any
    discrepancy is a convention error, not a numerical one — which is what makes
    this the right shape for a known-answer test.
    """
    t = np.linspace(0.0, DURATION, n)
    data = AuthoredData(
        anchor=ANCHOR, date=DATE,
        position=timeline(t, np.zeros((n, 3))),
        attitude=timeline(t, np.tile([roll, pitch, yaw], (n, 1))),
    )
    config = GeneratorConfig(
        authored=data, kinematic="cubic", attitude="spline", magnetic="anchor",
        spline_order=3,
    )
    return GroundTruth(Generator(config))


def moving_truth(attitude="spline", n=8):
    """A gentle curved trajectory with a changing attitude."""
    t = np.linspace(0.0, DURATION, n)
    pos = np.stack([100.0 * t / DURATION,
                    20.0 * np.sin(np.pi * t / DURATION),
                    5.0 * t / DURATION], axis=-1)
    att = np.stack([10.0 * np.sin(t), np.zeros_like(t), 30.0 * t / DURATION],
                   axis=-1)
    data = AuthoredData(anchor=ANCHOR, date=DATE,
                        position=timeline(t, pos), attitude=timeline(t, att))
    config = GeneratorConfig(
        authored=data, kinematic="cubic", attitude=attitude, magnetic="anchor",
        spline_order=3, endpoints=EndpointConditions()
    )
    return GroundTruth(Generator(config))


GRID = np.linspace(0.0, DURATION, 51)


# ═══ GravityModel ══════════════════════════════════════════════════════════════

def test_gravity_matches_somigliana_at_the_poles_and_equator():
    """
    The formula must reproduce the two constants it is built from. Not a
    tautology: it exercises the Somigliana expression as written here, so a
    transposed term or a misplaced sqrt fails even though the constants are
    right.
    """
    equator = GravityModel((0.0, 0.0, 0.0)).magnitude
    pole = GravityModel((90.0, 0.0, 0.0)).magnitude
    assert equator == pytest.approx(physical.Gravity.GAMMA_EQUATOR, rel=1e-9)
    assert pole == pytest.approx(physical.Gravity.GAMMA_POLE, rel=1e-9)


def test_gravity_increases_toward_the_poles():
    """
    A sign error in SOMIGLIANA_K satisfies every algebraic identity in
    test_physical.py while inverting this. Monotonicity is what catches it.
    """
    values = [GravityModel((lat, 0.0, 0.0)).magnitude
              for lat in range(0, 91, 10)]
    assert all(b > a for a, b in zip(values, values[1:]))


def test_gravity_decreases_with_altitude():
    sea = GravityModel((45.0, 0.0, 0.0)).magnitude
    high = GravityModel((45.0, 0.0, 10_000.0)).magnitude
    assert high < sea
    # ~3.1e-5 m/s^2 per metre near the surface; 10 km gives ~0.03.
    assert (sea - high) == pytest.approx(0.0308, rel=0.05)


def test_second_order_term_matters_at_the_ceiling():
    """
    The justification for second-order free-air, asserted rather than claimed.

    [VERIFIED: computed] At AnchorRanges.ALTITUDE's 50 km ceiling, latitude 45:
        linear correction   1.54e-1 m/s^2
        2nd-order term      1.81e-3 m/s^2   <- kept
        3rd-order term      1.89e-5 m/s^2   <- dropped
    Second order is ~96x the third, which is why the expansion stops where it
    does. Against a tactical accelerometer's ~1e-5 m/s^2 noise floor, dropping
    it would put a ~180x systematic offset into every high-altitude scenario —
    a constant bias that looks exactly like instrument bias and is not declared
    anywhere.
    """
    e, g = physical.Ellipsoid, physical.Gravity
    h = 50_000.0
    model = GravityModel((45.0, 0.0, h))

    sin2 = np.sin(np.radians(45.0)) ** 2
    gamma = (g.GAMMA_EQUATOR * (1.0 + g.SOMIGLIANA_K * sin2)
             / np.sqrt(1.0 - e.ECCENTRICITY_SQ * sin2))
    linear = (2.0 / e.SEMI_MAJOR_AXIS) * (
        1.0 + e.FLATTENING + g.GRAVITY_RATIO_M - 2.0 * e.FLATTENING * sin2) * h
    first_order_only = gamma * (1.0 - linear)

    assert model.magnitude - first_order_only == pytest.approx(1.81e-3, rel=0.05)


def test_gravity_vector_points_down():
    """
    ENU z is up, so the ACCELERATION vector has negative z. This is not the
    accelerometer reading — see the specific-force tests below, where the sign
    inverts.
    """
    model = GravityModel(ANCHOR)
    assert model.world_vector[2] < 0.0
    assert model.world_vector[0] == 0.0 and model.world_vector[1] == 0.0
    assert np.linalg.norm(model.world_vector) == pytest.approx(model.magnitude)
    assert tuple(conventions.Frames.GRAVITY_DIRECTION) == (0.0, 0.0, -1.0)


def test_longitude_does_not_affect_gravity():
    """Unused by design: normal gravity on a rotationally symmetric ellipsoid
    depends on latitude and height only. Accepted in the signature so a caller
    never has to remember which two of three to pass."""
    a = GravityModel((45.0, 0.0, 0.0)).magnitude
    b = GravityModel((45.0, 173.0, 0.0)).magnitude
    assert a == b


# ═══ §14 STEP 4 — THE KNOWN-ANSWER GATE ════════════════════════════════════════
#
# A body at rest, at three attitudes. The expected reading is arithmetic, not a
# regression baseline: an accelerometer at rest measures the NORMAL FORCE
# holding it up, so it reads +g along whichever body axis points UP.

def test_gate_level_body_reads_gravity_on_body_z():
    """
    Level and identity: body z is world up, so the accelerometer reads +g on z.

    THE SIGN THAT MATTERS MOST. Reading -g here means specific force was
    computed as a + g instead of a - g — an upside-down world that looks
    entirely plausible in a magnitude plot, and that no range check catches.
    """
    truth = static_truth()
    sample = truth.evaluate(GRID)
    sf = sample.ideal.specific_force

    expected = np.array([0.0, 0.0, truth.gravity_magnitude])
    np.testing.assert_allclose(sf, np.tile(expected, (GRID.size, 1)), atol=1e-9)


def test_gate_rolled_body_reads_gravity_on_body_y():
    """
    Roll +90 about body x. Body z was up and is now along world -y; body y was
    left (world north) and is now UP.

    [VERIFIED: probed] Rotation.from_euler("x", 90).apply((0,0,g), inverse=True)
    gives (0, +g, 0).

    This is the test that distinguishes FLU from FRD. Under FRD the same roll
    would put +g on -y, so a frame mix-up flips this sign while leaving the
    magnitude untouched.
    """
    truth = static_truth(roll=90.0)
    sf = truth.evaluate(GRID).ideal.specific_force

    expected = np.array([0.0, truth.gravity_magnitude, 0.0])
    np.testing.assert_allclose(sf, np.tile(expected, (GRID.size, 1)), atol=1e-6)


def test_gate_pitched_body_reads_gravity_on_body_x():
    """
    Pitch +90 about body y: nose up. Body x now points at world up, so gravity
    projects onto -x.

    [VERIFIED: probed] gives (-g, 0, 0).
    """
    truth = static_truth(pitch=90.0)
    sf = truth.evaluate(GRID).ideal.specific_force

    expected = np.array([-truth.gravity_magnitude, 0.0, 0.0])
    np.testing.assert_allclose(sf, np.tile(expected, (GRID.size, 1)), atol=1e-6)


def test_gate_specific_force_magnitude_is_gravity_at_rest():
    """
    Attitude-independent: whatever the orientation, a body at rest reads exactly
    |g|. Catches a rotation that is not orthonormal, which would change the
    magnitude while leaving each component plausible.
    """
    for kwargs in ({}, {"roll": 37.0}, {"pitch": -21.0}, {"yaw": 143.0},
                   {"roll": 30.0, "pitch": 40.0, "yaw": 50.0}):
        truth = static_truth(**kwargs)
        sf = truth.evaluate(GRID).ideal.specific_force
        np.testing.assert_allclose(
            np.linalg.norm(sf, axis=1), truth.gravity_magnitude, atol=1e-6,
        )


def test_gate_static_body_has_zero_angular_rate():
    truth = static_truth(roll=30.0, yaw=60.0)
    rate = truth.evaluate(GRID).ideal.angular_rate
    assert np.abs(rate).max() < 1e-9


def test_gate_yaw_rotates_the_magnetic_field_not_its_magnitude():
    """
    A body yawed 90 deg sees the same field with its horizontal components
    swapped. The MAGNITUDE is attitude-invariant; the components are not.

    Also confirms the field reached the body frame at all: an unrotated field
    would be identical at both attitudes.
    """
    level = static_truth().evaluate(GRID).ideal.magnetic_field
    yawed = static_truth(yaw=90.0).evaluate(GRID).ideal.magnetic_field

    np.testing.assert_allclose(np.linalg.norm(level, axis=1),
                               np.linalg.norm(yawed, axis=1), atol=1e-9)
    assert np.abs(level[0] - yawed[0]).max() > 1.0, "field was not rotated"


def test_gate_magnetic_field_in_body_frame_dips_downward():
    """
    A level body at 42N: the field points north and DOWN, so body z (up) sees a
    negative component. Sign check on the NED->ENU conversion surviving the
    frame crossing.
    """
    field = static_truth().evaluate(GRID).ideal.magnetic_field
    assert field[0, 1] > 20.0, "body y (left/north when level) is the horizontal"
    assert field[0, 2] < -30.0, "body z (up) sees the downward dip as negative"


# ═══ Reference ═════════════════════════════════════════════════════════════════

def test_quat_ref_is_world_to_body():
    """
    §7.2 — the INVERSE of AttitudeGenerator.rotation, because that is what an
    estimator produces. Getting this backwards makes every metric compare
    against a conjugate, which yields a plausible-looking error curve that is
    simply wrong.
    """
    truth = moving_truth()
    sample = truth.evaluate(GRID)

    body_to_world = truth.generator.rotation(GRID)
    published = Rotation.from_quat(sample.reference.quat_ref, scalar_first=True)

    # Composing them must give identity.
    composed = (published * body_to_world).magnitude()
    assert np.abs(composed).max() < 1e-9


def test_quat_ref_is_scalar_first():
    """
    conventions.Quaternions.ORDER. A static body at identity has w=1 and a zero
    vector part — which is only distinguishable from scalar-LAST because the
    unit component sits in a different column.
    """
    sample = static_truth().evaluate(GRID)
    q = sample.reference.quat_ref
    assert q.shape == (GRID.size, 4)
    np.testing.assert_allclose(np.abs(q[:, 0]), 1.0, atol=1e-9)
    np.testing.assert_allclose(q[:, 1:], 0.0, atol=1e-9)


def test_quat_ref_is_normalized():
    q = moving_truth().evaluate(GRID).reference.quat_ref
    np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-12)


def test_quat_ref_is_sign_continuous():
    """
    conventions.Quaternions.SIGN_RULE = "continuity".

    q and -q are the SAME rotation, so a canonical spelling must be chosen or
    the published array flips arbitrarily. The rule keeps every sample on the
    same hemisphere as its predecessor, which means consecutive dot products
    are non-negative everywhere.

    [VERIFIED: probed] A yaw ramping to 300 deg drives w from +1 to -0.866 and
    the continuity rule does NOT flip it, because consecutive dots stay
    positive. That is exactly where "positive_scalar" would differ: it would
    flip mid-array, putting a discontinuity inside a smooth rotation.
    """
    t = np.linspace(0.0, DURATION, 9)
    att = np.stack([np.zeros_like(t), np.zeros_like(t),
                    300.0 * t / DURATION], axis=-1)      # yaw 0 -> 300 deg
    data = AuthoredData(anchor=ANCHOR, date=DATE,
                        position=timeline(t, np.zeros((t.size, 3))),
                        attitude=timeline(t, att))
    config = GeneratorConfig(
        authored=data, kinematic="cubic", attitude="spline", magnetic="anchor",
        spline_order=3, endpoints=EndpointConditions(),
    )
    q = GroundTruth(Generator(config)).evaluate(
        np.linspace(0.0, DURATION, 201)).reference.quat_ref

    dots = np.einsum("ij,ij->i", q[:-1], q[1:])
    assert dots.min() > -1e-12, "sign flip inside a continuous rotation"
    assert q[0, 0] >= 0.0, "sample 0 must be seeded to w >= 0"
    assert q[:, 0].min() < 0.0, "this trajectory should cross w=0 without flipping"


def test_acc_kinematic_body_excludes_gravity():
    """
    §0.6 / §7.2 — the field missing since pass 1, and the reason it exists.

    A body AT REST has zero kinematic acceleration but reads +g of specific
    force. The two must differ by exactly the rotated gravity vector; if
    acc_kinematic_body were just a copy of specific force, §11.2's dynamic-error
    metric would partition by the wrong quantity and a free-falling body would
    be classified as static.
    """
    truth = static_truth(roll=25.0, pitch=-15.0)
    sample = truth.evaluate(GRID)

    assert np.abs(sample.reference.acc_kinematic_body).max() < 1e-9
    # NORM, not max component: at roll 25 / pitch -15 the largest single
    # component is g*cos(25)*cos(15) = 8.58, while the norm is |g| exactly.
    assert np.linalg.norm(sample.ideal.specific_force, axis=1).min() > 9.0


def test_acc_kinematic_body_is_specific_force_plus_rotated_gravity():
    """The exact relation, on a MOVING trajectory where both are nonzero."""
    truth = moving_truth()
    sample = truth.evaluate(GRID)

    rot = truth.generator.rotation(GRID)
    gravity_body = rot.apply(truth.gravity.world_vector, inverse=True)

    np.testing.assert_allclose(
        sample.reference.acc_kinematic_body,
        sample.ideal.specific_force + gravity_body,
        atol=1e-9,
    )


def test_reference_position_and_velocity_are_world_frame():
    """Reference keeps world-frame position and velocity — they are what
    happened, not what an instrument saw, so no rotation applies."""
    truth = moving_truth()
    sample = truth.evaluate(GRID)
    np.testing.assert_allclose(sample.reference.position,
                               truth.generator.position(GRID), atol=1e-12)
    np.testing.assert_allclose(sample.reference.velocity,
                               truth.generator.velocity(GRID), atol=1e-12)


# ═══ Structure and metadata ════════════════════════════════════════════════════

def test_sample_shapes():
    truth = moving_truth()
    sample = truth.evaluate(GRID)
    n = GRID.size
    assert sample.t.shape == (n,)
    for array in (sample.ideal.specific_force, sample.ideal.angular_rate,
                  sample.ideal.magnetic_field, sample.reference.position,
                  sample.reference.velocity, sample.reference.acc_kinematic_body):
        assert array.shape == (n, 3)
    assert sample.reference.quat_ref.shape == (n, 4)


def test_ideal_carries_no_world_frame_quantities():
    """
    §8.6 — a Device must never see a quaternion or a world-frame vector. The
    structural guarantee is that IdealChannels has exactly four fields and all
    four are body-frame: three channels and the scenario's hard iron. Asserting
    the field set is what keeps a future convenience addition from quietly
    breaking it.
    """
    from dataclasses import fields
    from emendo.sensors import IdealChannels
    names = {f.name for f in fields(IdealChannels)}
    assert names == {"specific_force", "angular_rate", "magnetic_field",
                     "hard_iron"}


def test_ground_truth_takes_only_a_generator():
    """
    §0.6 — GravityModel is constructed internally from the scenario's own
    anchor, not passed in. A caller able to supply a different one could
    silently produce data inconsistent with the scenario it claims to describe.
    """
    truth = moving_truth()
    assert truth.gravity.anchor == ANCHOR
    assert truth.gravity_magnitude == truth.gravity.magnitude


def test_duration_delegates_to_the_generator():
    assert moving_truth().duration == DURATION


def test_blackout_flags_are_exposed():
    """
    (41) — pygeomag flags polar regions where horizontal intensity is too weak
    for magnetic heading to mean anything. Not raised (§6.3), published (§4.8).
    Rome is in neither zone; the flags must exist and be False.
    """
    truth = moving_truth()
    assert truth.in_blackout_zone is False
    assert truth.in_caution_zone is False


def test_evaluation_is_grid_independent():
    """§5.2 propagates: GroundTruth is as rate-free as the generator it wraps."""
    truth = moving_truth()
    coarse = truth.evaluate(np.linspace(0.0, DURATION, 11))
    fine = truth.evaluate(np.linspace(0.0, DURATION, 101))
    np.testing.assert_array_equal(coarse.ideal.specific_force[5],
                                  fine.ideal.specific_force[50])


def test_velocity_aligned_composes_end_to_end():
    """
    The other attitude selector, through the full stack. Detail is covered at
    Tier 2; what matters here is that its output survives the frame crossing
    with the same relation the spline selector satisfies.

    NOT a magnitude bound. This fixture peaks at |a| = 28.7 m/s^2 (~2.9 g) —
    clamped endpoints force the spline to start and stop at rest while covering
    100 m in 10 s through a sinusoidal detour on 8 keyframes. That is correct
    behaviour, not a defect, and a magnitude assertion here would only encode
    the fixture.
    """
    truth = moving_truth(attitude="velocity_aligned")
    sample = truth.evaluate(GRID)

    rot = truth.generator.rotation(GRID)
    gravity_body = rot.apply(truth.gravity.world_vector, inverse=True)

    np.testing.assert_allclose(
        sample.reference.acc_kinematic_body,
        sample.ideal.specific_force + gravity_body,
        atol=1e-9,
    )
    assert np.isfinite(sample.ideal.specific_force).all()



# ═══ Hard iron (ruling): a body-frame scenario timeline ════════════════════════

HARD_T = [0.0, 4.0, DURATION]
HARD_VALUES = [[10.0, 0.0, -5.0], [30.0, -20.0, 5.0], [30.0, -20.0, 5.0]]


def truth_with_hard_iron(yaw=0.0, n=6):
    t = np.linspace(0.0, DURATION, n)
    data = AuthoredData(
        anchor=ANCHOR, date=DATE,
        position=timeline(t, np.zeros((n, 3))),
        attitude=timeline(t, np.tile([0.0, 0.0, yaw], (n, 1))),
        hard_iron=timeline(HARD_T, HARD_VALUES),
    )
    return GroundTruth(Generator(GeneratorConfig(
        authored=data, kinematic="cubic", attitude="spline", magnetic="anchor",
        spline_order=3)))


def test_no_timeline_means_no_hard_iron():
    assert static_truth().evaluate(np.linspace(0.0, DURATION, 11)).ideal.hard_iron is None


def test_hard_iron_is_linear_between_keyframes():
    t = np.linspace(0.0, DURATION, 101)
    sampled = truth_with_hard_iron().evaluate(t).ideal.hard_iron
    values = np.asarray(HARD_VALUES)
    expected = np.stack([np.interp(t, HARD_T, values[:, k]) for k in range(3)], -1)
    np.testing.assert_array_equal(sampled, expected)
    np.testing.assert_array_equal(sampled[0], values[0])
    np.testing.assert_array_equal(sampled[-1], values[-1])
    i = int(np.searchsorted(t, 2.0))
    np.testing.assert_allclose(sampled[i], (values[0] + values[1]) / 2, atol=1e-12)


def test_hard_iron_is_body_frame_and_ignores_attitude():
    t = np.linspace(0.0, DURATION, 21)
    level = truth_with_hard_iron(yaw=0.0).evaluate(t).ideal.hard_iron
    turned = truth_with_hard_iron(yaw=90.0).evaluate(t).ideal.hard_iron
    np.testing.assert_array_equal(level, turned)


def test_hard_iron_stays_out_of_the_external_field():
    """ideal.magnetic_field is the field AT the sensor, before the magnet."""
    t = np.linspace(0.0, DURATION, 21)
    with_magnet = truth_with_hard_iron().evaluate(t).ideal.magnetic_field
    without = static_truth().evaluate(t).ideal.magnetic_field
    np.testing.assert_array_equal(with_magnet, without)


@pytest.mark.parametrize("t, values, message", [
    ([0.0, 5.0], [[0.0] * 3] * 2, "end with the others"),
    ([0.0, DURATION], [[0.0] * 3, [600.0, 0.0, 0.0]], "outside"),
])
def test_hard_iron_timelines_that_are_refused(t, values, message):
    from emendo.errors import ConfigurationError
    n = 6
    grid = np.linspace(0.0, DURATION, n)
    with pytest.raises(ConfigurationError, match=message):
        AuthoredData(anchor=ANCHOR, date=DATE,
                     position=timeline(grid, np.zeros((n, 3))),
                     attitude=timeline(grid, np.zeros((n, 3))),
                     hard_iron=timeline(t, values))


def test_hard_iron_needs_triples():
    from emendo.errors import ConfigurationError
    n = 6
    grid = np.linspace(0.0, DURATION, n)
    scalar = Timeline(t=np.array([0.0, DURATION]), values=np.zeros(2))
    with pytest.raises(ConfigurationError, match="value_shape"):
        AuthoredData(anchor=ANCHOR, date=DATE,
                     position=timeline(grid, np.zeros((n, 3))),
                     attitude=timeline(grid, np.zeros((n, 3))),
                     hard_iron=scalar)



# ═══ Dipoles (ruling): in the ideal channel, published apart as truth ═════════

MAGNET = Dipole(centre=np.array([0.1, 0.0, 0.0]), heading=90.0, dip=0.0,
                diameter=0.02, length=0.1, intensity=2.0e5, enabled=True)


def truth_near_a_magnet(yaw=90.0, n=6):
    t = np.linspace(0.0, DURATION, n)
    data = AuthoredData(anchor=ANCHOR, date=DATE,
                        position=timeline(t, np.zeros((n, 3))),
                        attitude=timeline(t, np.tile([0.0, 0.0, yaw], (n, 1))),
                        dipoles=(MAGNET,))
    return GroundTruth(Generator(GeneratorConfig(
        authored=data, kinematic="cubic", attitude="spline", magnetic="anchor",
        spline_order=3)))


def test_the_ideal_field_is_the_anchor_plus_the_dipoles_in_the_body():
    truth = truth_near_a_magnet()
    sample = truth.evaluate(np.linspace(0.0, DURATION, 11))
    world = truth.magnetic_reference + sample.reference.dipole_magnetic_field
    rotation = Rotation.from_euler("ZYX", [90.0, 0.0, 0.0], degrees=True)
    np.testing.assert_allclose(sample.ideal.magnetic_field,
                               rotation.apply(world, inverse=True), atol=1e-6)


def test_the_dipole_truth_is_world_frame_and_attitude_free():
    t = np.linspace(0.0, DURATION, 11)
    turned = truth_near_a_magnet(yaw=90.0).evaluate(t).reference.dipole_magnetic_field
    level = truth_near_a_magnet(yaw=0.0).evaluate(t).reference.dipole_magnetic_field
    np.testing.assert_array_equal(turned, level)
    np.testing.assert_allclose(turned, np.tile(MAGNET.field(np.zeros((1, 3))), (11, 1)))


def test_the_magnetic_reference_stays_undisturbed():
    assert np.array_equal(truth_near_a_magnet().magnetic_reference,
                          static_truth().magnetic_reference)


def test_no_dipoles_means_no_dipole_truth():
    sample = static_truth().evaluate(np.linspace(0.0, DURATION, 11))
    assert sample.reference.dipole_magnetic_field is None



# ═══ C5: rest phases ══════════════════════════════════════════════════════════

def truth_with_rest(before=2.0, after=1.0, hard_iron=False):
    n = 6
    t = np.linspace(0.0, DURATION, n)
    position = np.stack([np.linspace(0.0, 20.0, n), np.zeros(n), np.zeros(n)], -1)
    data = AuthoredData(
        anchor=ANCHOR, date=DATE,
        position=timeline(t, position),
        attitude=timeline(t, np.stack([np.zeros(n), np.zeros(n),
                                       np.linspace(0, 90, n)], -1)),
        hard_iron=timeline(HARD_T, HARD_VALUES) if hard_iron else None,
        rest=Rest(before=before, after=after),
    )
    return GroundTruth(Generator(GeneratorConfig(
        authored=data, kinematic="quintic", attitude="clamped_spline",
        magnetic="anchor", spline_order=5)))


def test_stillness_is_exact_zero_in_both_rests():
    truth = truth_with_rest()
    sample = truth.evaluate(np.linspace(0.0, truth.duration, 1301))
    assert truth.stillness(sample) == {
        "before": {"seconds": 2.0, "peak_angular_rate": 0.0, "peak_acceleration": 0.0},
        "after": {"seconds": 1.0, "peak_angular_rate": 0.0, "peak_acceleration": 0.0},
    }


def test_stillness_reports_only_declared_windows():
    truth = truth_with_rest(before=2.0, after=0.0)
    sample = truth.evaluate(np.linspace(0.0, truth.duration, 1201))
    assert set(truth.stillness(sample)) == {"before"}


def test_no_rest_no_stillness():
    sample = static_truth().evaluate(np.linspace(0.0, DURATION, 11))
    assert static_truth().stillness(sample) is None


def test_hard_iron_holds_through_the_rests():
    truth = truth_with_rest(hard_iron=True)
    t = np.array([0.0, 1.0, 2.0, truth.duration - 0.5, truth.duration])
    sampled = truth.evaluate(t).ideal.hard_iron
    np.testing.assert_array_equal(sampled[:3], np.tile(HARD_VALUES[0], (3, 1)))
    np.testing.assert_array_equal(sampled[3:], np.tile(HARD_VALUES[-1], (2, 1)))


def test_gravity_alone_is_felt_during_a_rest():
    truth = truth_with_rest()
    sample = truth.evaluate(np.linspace(0.0, 1.9, 20))
    np.testing.assert_allclose(np.linalg.norm(sample.ideal.specific_force, axis=1),
                               truth.gravity_magnitude, rtol=1e-12)