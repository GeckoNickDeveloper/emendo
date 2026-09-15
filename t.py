"""Scratch verification for the generation + ground-truth stages.

Not part of the package. §14 step 4 requires the static-tilted known-answer test
before anything downstream is written; everything else here guards the frame
conventions that test cannot reach on its own.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from emendo.sensors import GroundTruth
from emendo.sensors.generators import (
    EndpointConditions,
    Generator,
    GeneratorConfig,
    AuthoredData,
    Timeline,
)

ANCHOR = (45.0, 9.0, 0.0)
DATE = 2025.5
FAILURES = []


def check(label, condition, detail=""):
    status = "ok  " if condition else "FAIL"
    if not condition:
        FAILURES.append(label)
    print(f"  [{status}] {label}{(' — ' + detail) if detail else ''}")


def build(position_t, position, attitude_deg, *, mode="independent",
          roll_deg=None, order=5, endpoints=("clamped", "clamped"),
          attitude_t=None):
    duration = float(position_t[-1])
    attitude_t = np.array([0.0, duration]) if attitude_t is None else attitude_t
    attitude = np.asarray(attitude_deg, dtype=float)
    if attitude.ndim == 1:
        attitude = np.tile(attitude, (len(attitude_t), 1))
    roll = np.zeros(len(attitude_t)) if roll_deg is None else np.asarray(roll_deg, float)
    data = AuthoredData(
        anchor=ANCHOR,
        date=DATE,
        position=Timeline.vector(position_t, position),
        roll=Timeline.scalar(attitude_t, roll),
        attitude=Timeline.vector(attitude_t, attitude),
        orientation_mode=mode,
    )
    config = GeneratorConfig(
        authored=data,
        spline_order=order,
        endpoint_conditions=EndpointConditions(*endpoints),
    )
    return GroundTruth(Generator(config))


def numeric_rate(generator, t, h=1e-5):
    """World-frame angular velocity by finite difference of the rotation."""
    a = generator.rotation(np.array([t - h]))
    b = generator.rotation(np.array([t + h]))
    return (b * a.inv()).as_rotvec()[0] / (2 * h)


print("\n1. static level (independent) — gravity, field, initialisation")
truth = build([0.0, 10.0], [[0, 0, 0], [0, 0, 0]], [0, 0, 0])
sample = truth.evaluate(np.linspace(0, 10, 11))
g = truth.gravity_magnitude
expected = np.tile([0.0, 0.0, g], (11, 1))
check("specific force is exactly (0, 0, +g)",
      np.allclose(sample.ideal.specific_force_body, expected, atol=1e-12),
      f"g = {g:.6f} m/s^2")
check("angular rate is zero",
      np.allclose(sample.ideal.omega_body, 0.0, atol=1e-12))
check("body field equals ENU field when level",
      np.allclose(sample.ideal.field_body,
                  truth.generator.magnetic.anchor_field, atol=1e-12),
      f"{np.round(truth.generator.magnetic.anchor_field, 3)} uT")
check("gravity magnitude matches Somigliana at 45 deg",
      abs(g - 9.80620) < 1e-3, f"{g:.5f}")

print("\n2. static tilted (§14 step 4) — the gravity-frame vs rotation-direction test")
for angles in ([30, 0, 0], [0, -20, 0], [0, 0, 50], [30, -20, 50], [90, 0, 0]):
    truth = build([0.0, 4.0], [[0, 0, 0], [0, 0, 0]], angles)
    sample = truth.evaluate(np.linspace(0, 4, 9))
    body_to_world = Rotation.from_euler("xyz", angles, degrees=True)
    analytic = body_to_world.apply([0.0, 0.0, truth.gravity_magnitude],
                                   inverse=True)
    check(f"specific force at rpy={angles}",
          np.allclose(sample.ideal.specific_force_body, analytic, atol=1e-12),
          f"{np.round(sample.ideal.specific_force_body[0], 6)}")
    check(f"field at rpy={angles}",
          np.allclose(sample.ideal.field_body,
                      body_to_world.apply(np.array(truth.generator.magnetic.anchor_field),
                                          inverse=True), atol=1e-12))
    quat = Rotation.from_quat(sample.reference.quat_ref[0])
    check(f"quat_ref maps world->body at rpy={angles}",
          np.allclose(quat.apply([0, 0, truth.gravity_magnitude]), analytic,
                      atol=1e-12))
    check(f"quat_ref scalar component non-negative at rpy={angles}",
          np.all(sample.reference.quat_ref[:, 3] >= 0.0))

print("\n3. roll 90 deg — gravity must appear on body -y, not body z")
truth = build([0.0, 4.0], [[0, 0, 0], [0, 0, 0]], [90, 0, 0])
value = truth.evaluate(np.array([2.0])).ideal.specific_force_body[0]
check("specific force is (0, +g, 0): roll +90 puts world up on body +y",
      np.allclose(value, [0.0, truth.gravity_magnitude, 0.0], atol=1e-12),
      f"{np.round(value, 6)}")

print("\n4. angular rate frame — independent mode")
truth = build([0.0, 4.0], [[0, 0, 0], [0, 0, 0]],
              [[0, 0, 0], [90, 0, 0]], attitude_t=np.array([0.0, 4.0]))
gen = truth.generator
t = 2.0
check("world-frame rate matches finite difference of R",
      np.allclose(gen.angular_rate(np.array([t]))[0], numeric_rate(gen, t),
                  atol=1e-6),
      f"{np.round(gen.angular_rate(np.array([t]))[0], 6)}")
body = truth.evaluate(np.array([t])).ideal.omega_body[0]
check("body rate is about body x for a pure roll",
      abs(body[0]) > 0.1 and np.allclose(body[1:], 0.0, atol=1e-9),
      f"{np.round(body, 6)}")

print("\n5. constant-velocity straight line (natural endpoints)")
truth = build([0.0, 5.0, 10.0], [[0, 0, 0], [25, 0, 0], [50, 0, 0]], [0, 0, 0],
              endpoints=("natural", "natural"), order=5,
              attitude_t=np.array([0.0, 10.0]))
sample = truth.evaluate(np.linspace(0, 10, 21))
check("specific force is exactly (0, 0, +g) throughout",
      np.allclose(sample.ideal.specific_force_body,
                  [0.0, 0.0, truth.gravity_magnitude], atol=1e-9))
check("velocity is constant 5 m/s East",
      np.allclose(sample.reference.vel, [5.0, 0.0, 0.0], atol=1e-9))

print("\n6. velocity_aligned — tangent, pitch sign, angular rate")
truth = build([0.0, 5.0, 10.0], [[0, 0, 0], [25, 0, 0], [50, 0, 0]], [0, 0, 0],
              mode="velocity_aligned", endpoints=("natural", "natural"),
              attitude_t=np.array([0.0, 10.0]))
gen = truth.generator
rot = gen.rotation(np.linspace(0, 10, 11))
check("body x follows the tangent (due East)",
      np.allclose(rot.apply(np.tile([1.0, 0, 0], (11, 1))),
                  np.tile([1.0, 0, 0], (11, 1)), atol=1e-9))

truth = build([0.0, 5.0, 10.0], [[0, 0, 0], [25, 0, 25], [50, 0, 50]],
              [0, 0, 0], mode="velocity_aligned",
              endpoints=("natural", "natural"),
              attitude_t=np.array([0.0, 10.0]))
gen = truth.generator
angles = gen.rotation(np.array([5.0])).as_euler("xyz", degrees=True)[0]
check("a 45 deg climb in ENU is pitch = -45 deg",
      abs(angles[1] + 45.0) < 1e-6, f"rpy = {np.round(angles, 6)}")
check("body x follows the climb tangent",
      np.allclose(gen.rotation(np.array([5.0])).apply([1.0, 0, 0])[0],
                  np.array([1, 0, 1]) / np.sqrt(2), atol=1e-9))

truth = build([0.0, 3.0, 6.0, 9.0, 12.0],
              [[0, 0, 0], [30, 20, 5], [10, 60, -5], [-20, 30, 10], [0, 0, 0]],
              [0, 0, 0], mode="velocity_aligned",
              roll_deg=[0, 15, -10, 5, 0],
              attitude_t=np.array([0.0, 3.0, 6.0, 9.0, 12.0]))
gen = truth.generator
worst = max(
    np.max(np.abs(gen.angular_rate(np.array([t]))[0] - numeric_rate(gen, t)))
    for t in (1.0, 3.0, 5.5, 8.0, 11.0)
)
check("analytic world rate matches finite difference on a curved path",
      worst < 1e-5, f"max abs error {worst:.2e} rad/s")

print("\n7. structural interface (§5.2.1)")
kin = gen.kinematic
breaks = kin.breakpoints()
check("breakpoints are the keyframe times",
      np.allclose(breaks, [0, 3, 6, 9, 12]), f"{breaks}")
rng = np.random.default_rng(0)
worst = 0.0
for index in range(kin.segment_count):
    for order in range(0, 4):
        local = rng.uniform(0, breaks[index + 1] - breaks[index])
        coefficients = kin.segment_poly(index, order)
        from_poly = np.array([np.polyval(coefficients[:, axis], local)
                              for axis in range(3)])
        from_spline = kin.evaluate(np.array([breaks[index] + local]), order)[0]
        worst = max(worst, np.max(np.abs(from_poly - from_spline)))
check("segment_poly reproduces the sampled half for orders 0..3",
      worst < 1e-9, f"max abs error {worst:.2e}")

print("\n8. rejections")
def rejects(label, thunk, expected=ValueError):
    try:
        thunk()
    except expected as error:
        check(label, True, str(error).split(";")[0][:70])
    else:
        check(label, False, "no error raised")

rejects("evaluation outside the knot span",
        lambda: truth.evaluate(np.array([12.5])))
rejects("non-increasing timeline",
        lambda: Timeline.scalar([0.0, 1.0, 1.0], [0.0, 1.0, 2.0]))
rejects("roll timeline with three columns",
        lambda: build([0.0, 4.0], [[0, 0, 0], [0, 0, 0]], [0, 0, 0],
                      roll_deg=np.zeros((2, 3))))
rejects("unsupported spline order",
        lambda: GeneratorConfig(data=build.__defaults__ and None, spline_order=4)
        if False else GeneratorConfig(
            authored=AuthoredData(
                anchor=ANCHOR, date=DATE,
                position=Timeline.vector([0.0, 1.0], [[0, 0, 0], [1, 0, 0]]),
                roll=Timeline.scalar([0.0, 1.0], [0.0, 0.0]),
                attitude=Timeline.vector([0.0, 1.0], [[0, 0, 0], [0, 0, 0]]),
                orientation_mode="independent"),
            spline_order=4))
rejects("timelines ending at different times",
        lambda: AuthoredData(
            anchor=ANCHOR, date=DATE,
            position=Timeline.vector([0.0, 5.0], [[0, 0, 0], [1, 0, 0]]),
            roll=Timeline.scalar([0.0, 4.0], [0.0, 0.0]),
            attitude=Timeline.vector([0.0, 4.0], [[0, 0, 0], [0, 0, 0]]),
            orientation_mode="independent"))
rejects("out-of-epoch date",
        lambda: Generator(GeneratorConfig(authored=AuthoredData(
            anchor=ANCHOR, date=1999.0,
            position=Timeline.vector([0.0, 1.0], [[0, 0, 0], [1, 0, 0]]),
            roll=Timeline.scalar([0.0, 1.0], [0.0, 0.0]),
            attitude=Timeline.vector([0.0, 1.0], [[0, 0, 0], [0, 0, 0]]),
            orientation_mode="independent"))))
rejects("all-natural quintic on two keyframes",
        lambda: build([0.0, 4.0], [[0, 0, 0], [1, 0, 0]], [0, 0, 0],
                      order=5, endpoints=("natural", "natural")))
rejects("velocity_aligned on a stationary trajectory",
        lambda: build([0.0, 4.0], [[0, 0, 0], [0, 0, 0]], [0, 0, 0],
                      mode="velocity_aligned").evaluate(np.linspace(0, 4, 5)))

print("\n9. two-knot quintic and immutability")
truth = build([0.0, 4.0], [[0, 0, 0], [10, 0, 0]], [0, 0, 0], order=5)
check("clamped quintic constructs from two keyframes", True)
sample = truth.evaluate(np.array([0.0, 4.0]))
check("clamped endpoints are at rest",
      np.allclose(sample.reference.vel, 0.0, atol=1e-12))
try:
    sample.ideal.specific_force_body[0, 0] = 1.0
    check("output arrays are read-only", False)
except ValueError:
    check("output arrays are read-only", True)

print("\n10. cubic vs quintic differ through identical keyframes")
keys = [[0, 0, 0], [10, 5, 0], [20, -5, 0], [30, 0, 0]]
times = [0.0, 2.0, 4.0, 6.0]
cubic = build(times, keys, [0, 0, 0], order=3,
              attitude_t=np.array([0.0, 6.0]))
quintic = build(times, keys, [0, 0, 0], order=5,
                attitude_t=np.array([0.0, 6.0]))
grid = np.linspace(0, 6, 61)
delta = np.max(np.abs(cubic.generator.position(grid)
                      - quintic.generator.position(grid)))
check("same keypoints, different curve", delta > 1e-3, f"max delta {delta:.4f} m")
check("both interpolate the keyframes exactly",
      np.allclose(cubic.generator.position(np.array(times)), keys, atol=1e-9)
      and np.allclose(quintic.generator.position(np.array(times)), keys,
                      atol=1e-9))

print("\n" + ("ALL CHECKS PASSED" if not FAILURES
              else f"{len(FAILURES)} FAILURES: {FAILURES}"))