# emendo/sensors/_ground_truth.py
"""
The single frame-crossing stage.

WHY THIS FILE IS THE WHOLE OF §7.1. Every world->body conversion in the project
happens in evaluate() below, and nowhere else. Four calls to
Rotation.apply(..., inverse=True), all in one block. A `.apply` anywhere else in
the codebase is a defect by inspection, which makes it the cheapest invariant
here to grep for in CI.

The reason for concentrating it: a frame error produces data of the right
magnitude pointing somewhere plausible. No range check catches it, no unit test
on a component catches it, and an estimator fed such data converges to a wrong
answer confidently. Scattering the conversion across three generators and a
device pipeline would give six places for it to go wrong; this gives one.

IDEAL vs REFERENCE (§7.2). GroundTruthSample splits into two halves that must
never mix:

    .ideal      what a PERFECT instrument would measure. Feeds the devices.
    .reference  what actually happened. Feeds the METRICS. Never a device.

An estimator that sees .reference is being handed the answer. Keeping them in
separate objects rather than separate fields of one flat record is what makes
`imu.measure(sample.ideal, seeds)` structurally unable to leak it.
"""

# Imports
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from ..constants import conventions
from ._gravity_model import GravityModel
from .generators import Generator

# Implementation
@dataclass(frozen = True, kw_only = True, eq = False)
class IdealChannels:
    """
    What a perfect instrument would measure, in the BODY frame.

    THE ONLY THING DEVICES EVER SEE (§8.6). Three channels, body frame, no
    quaternions, no world-frame quantities. A Device is a transfer function over
    one of these; it cannot rotate anything because it is never given anything
    to rotate.

    eq = False: holds ndarrays, so a generated __eq__ would raise rather than
    compare. This is an output, never a cache key and never recorded as a value
    in metadata, so identity equality is the honest semantics (cf. §16.6, which
    is open for the CONFIG side where provenance actually matters).
    """
    specific_force: np.ndarray             # (N,3) body, m/s^2
    angular_rate: np.ndarray               # (N,3) body, rad/s
    magnetic_field: np.ndarray             # (N,3) body, uT

    #: (N,3) body, uT, or None. The scenario's hard-iron timeline, sampled.
    #: Not part of magnetic_field, which is the EXTERNAL field at the sensor;
    #: the magnetometer adds it after soft iron (§8.3, stage 3).
    hard_iron: np.ndarray | None = None


@dataclass(frozen = True, kw_only = True, eq = False)
class Reference:
    """
    What actually happened. FOR METRICS ONLY (§7.2) — never passed to a device.

    quat_ref is WORLD->BODY, the inverse of AttitudeGenerator.rotation, because
    that is what an estimator produces and therefore what it must be compared
    against. conventions.Quaternions declares the order (wxyz, scalar first) and
    the sign rule; both are applied once, below, and published in metadata.

    acc_kinematic_body is d^2x/dt^2 rotated into the body frame — WITHOUT
    gravity. It is not what any instrument reads; it exists because §11.2's
    dynamic-error metric partitions error by how much the body was accelerating,
    and specific force cannot answer that (a body in free fall reads zero while
    accelerating at 1 g). §13.2 publishes it for the same reason.
    """
    position: np.ndarray                   # (N,3) ENU, m
    velocity: np.ndarray                   # (N,3) ENU, m/s
    quat_ref: np.ndarray                   # (N,4) world->body, wxyz
    acc_kinematic_body: np.ndarray         # (N,3) body, m/s^2, gravity-free

    #: (N,3) ENU, uT, or None: what the scenario's enabled dipoles add to the
    #: field at the body (ruling). Truth beside ideal.magnetic_field, which
    #: already contains it; None when the scenario declares no dipoles.
    dipole_magnetic_field: np.ndarray | None = None


@dataclass(frozen = True, kw_only = True, eq = False)
class GroundTruthSample:
    """One evaluation of a scenario on one grid."""
    t: np.ndarray                          # (N,) seconds
    ideal: IdealChannels
    reference: Reference


class GroundTruth:
    """
    Evaluates a Generator into ideal channels and reference state.

    TAKES THE GENERATOR AND NOTHING ELSE (§0.6, §7.1). GravityModel is
    constructed here from generator.config.authored.anchor rather than passed
    in, because gravity is a property of the scenario and a caller able to
    supply a different one could silently produce data inconsistent with the
    scenario's own anchor.

    Consequence, accepted: GravityModel is not reachable for anyone wanting
    gravity without a full generator. It is a public class in sensors/, so that
    caller can construct one directly.
    """

    def __init__(self, generator: Generator):
        self.generator = generator
        self.gravity = GravityModel(generator.config.authored.anchor)

    @property
    def duration(self) -> float:
        """Scenario extent in seconds, derived (§5.1)."""
        return self.generator.duration

    @property
    def gravity_magnitude(self) -> float:
        """
        Gravity magnitude at the anchor, m/s^2. §4.8 publishes this: a consumer
        comparing a static accelerometer reading against 9.80665 would otherwise
        find a discrepancy of up to 0.03 m/s^2 and have no way to explain it.
        """
        return self.gravity.magnitude

    @property
    def magnetic_reference(self) -> np.ndarray:
        """
        The local magnetic field at the anchor: (3,) ENU, microtesla.

        What an estimator is told about the field before it sees a sample
        (ConfiguredEstimator's `magnetic_ref`). Published in output metadata
        (§4.8) so `evaluate` can configure its filters without importing
        sensors/ (§1.3): the field is a property of WHERE the scenario is, the
        run artifact is the only thing the evaluating half receives, and the
        arrays alone cannot carry it.

        Read through the magnetic generator's AMBIENT field at the origin — the
        anchor, in the ENU frame positions are expressed in — so a
        position-varying model answers it the same way, with no second
        evaluation of the field model here.

        UNDISTURBED (ruling). The scenario's dipoles are NOT in it: this is the
        field an estimator is told to expect, and blind-axis scoring (C4)
        measures error about it. A dipole sitting at the origin must not move
        the reference every filter is configured with.
        """
        return self.generator.magnetic_generator.ambient(np.zeros((1, 3)))[0]

    @property
    def in_blackout_zone(self) -> bool:
        """
        Anchor lies where horizontal field intensity is too weak for magnetic
        heading to mean anything — near the magnetic poles.

        A scenario anchored there yields a physically useless magnetometer
        channel, so an estimator's yaw error would reflect the ANCHOR rather
        than the filter. Not raised (§6.3 forbids construction failing on
        feasibility); published in metadata (§4.8) and reported as a non-fatal
        ConstraintChecker finding.
        """
        return self.generator.magnetic_generator.in_blackout_zone

    @property
    def in_caution_zone(self) -> bool:
        """As above, the weaker band."""
        return self.generator.magnetic_generator.in_caution_zone

    def evaluate(self, t) -> GroundTruthSample:
        """
        Evaluate the scenario on the caller's grid.

        t is (N,), the CALLER's (§5.2) — this class is as rate-free as the
        generator it wraps. The grid is normally linspace(0, duration, N) with N
        from the profile's sampling frequency, but nothing here assumes that.
        """
        t = np.asarray(t, dtype = float)

        # ── World frame ───────────────────────────────────────────────────────
        position = self.generator.position(t)
        velocity = self.generator.velocity(t)
        acceleration = self.generator.acceleration(t)          # KINEMATIC
        rotation = self.generator.rotation(t)                  # body -> world
        rate_world = self.generator.angular_rate_world(t)
        field_world = self.generator.magnetic(position)        # ENU uT, + dipoles
        dipole_world = self.generator.dipole_field(position)   # ENU uT, or None

        # SPECIFIC FORCE = kinematic acceleration MINUS gravity.
        #
        # The sign is the one every IMU implementation gets wrong once. An
        # accelerometer measures the NORMAL FORCE holding it up, not the
        # gravitational pull: at rest it reads +9.81 UP, and in free fall it
        # reads zero while accelerating downward at 1 g.
        #
        # g_world is (0, 0, -9.81) — pointing down. Subtracting it ADDS +9.81 to
        # the z component, which is exactly the at-rest reading. Adding it
        # instead would give -9.81 at rest: an upside-down world that looks
        # entirely plausible in a magnitude plot.
        specific_force_world = acceleration - self.gravity.world_vector

        # ── THE FRAME CROSSING (§7.1) ─────────────────────────────────────────
        #
        # Four calls, all here, all inverse=True. rotation is body->world, so
        # the inverse takes world->body. Anything outside this block calling
        # .apply is a defect.
        specific_force_body = rotation.apply(specific_force_world, inverse = True)
        rate_body = rotation.apply(rate_world, inverse = True)
        field_body = rotation.apply(field_world, inverse = True)
        acc_kinematic_body = rotation.apply(acceleration, inverse = True)

        # ── Hard iron: authored in the body frame, so no crossing ─────────────
        hard_iron = self._hard_iron(t)

        return GroundTruthSample(
            t = t,
            ideal = IdealChannels(
                specific_force = specific_force_body,
                angular_rate = rate_body,
                magnetic_field = field_body,
                hard_iron = hard_iron,
            ),
            reference = Reference(
                position = position,
                velocity = velocity,
                quat_ref = self._quaternion(rotation),
                acc_kinematic_body = acc_kinematic_body,
                dipole_magnetic_field = dipole_world,
            ),
        )

    def stillness(self, sample: GroundTruthSample) -> dict | None:
        """
        How still each rest phase actually is, on the sample's grid (C5, C13):
        {"before" | "after": {"seconds", "peak_angular_rate" (rad/s),
        "peak_acceleration" (kinematic, m/s^2)}}, a window only when its rest
        is declared; None without a rest.

        The rest primitive makes both peaks exactly zero; the figures are the
        evidence, published in the run metadata, not an assumption.
        """
        authored = self.generator.config.authored
        rest = authored.rest
        if not rest.declared:
            return None
        t = sample.t
        end = rest.before + authored.motion_duration
        windows = {"before": (rest.before, t < rest.before),
                   "after": (rest.after, t >= end)}
        out = {}
        for name, (seconds, inside) in windows.items():
            if seconds <= 0.0 or not inside.any():
                continue
            rate = np.linalg.norm(sample.ideal.angular_rate[inside], axis = 1)
            accel = np.linalg.norm(sample.reference.acc_kinematic_body[inside],
                                   axis = 1)
            out[name] = {"seconds": float(seconds),
                         "peak_angular_rate": float(rate.max()),
                         "peak_acceleration": float(accel.max())}
        return out

    def _hard_iron(self, t: np.ndarray) -> np.ndarray | None:
        """
        (N,3) hard iron on t, LINEAR between keyframes; None when the scenario
        declares none. The timeline spans the motion exactly, like the other
        two, and holds its first and last values through the rests (C5).
        """
        timeline = self.generator.config.authored.hard_iron
        if timeline is None:
            return None
        motion = self.generator.motion_time(t)
        return np.stack([np.interp(motion, timeline.t, timeline.values[:, axis])
                         for axis in range(3)], axis = -1)

    @staticmethod
    def _quaternion(rotation: Rotation) -> np.ndarray:
        """
        (N,4) world->body quaternions, wxyz, sign-canonicalized.

        THE ONLY PLACE A ROTATION BECOMES NUMBERS. Three conventions are applied
        here and nowhere else, which is why AttitudeGenerator.rotation returns a
        Rotation object rather than an array — an object has no order and no
        sign to get wrong.

        DIRECTION: inverted to world->body. An estimator produces world->body,
        so quat_ref must match or every comparison is off by a conjugation.

        ORDER: scalar first (wxyz), conventions.Quaternions.ORDER. scipy stores
        scalar-last internally; scalar_first=True is available from scipy 1.14
        and pyproject floors 1.17, so no manual reordering is needed.

        SIGN: q and -q are the SAME rotation, so a canonical spelling must be
        chosen or the published array flips arbitrarily. The rule is
        "continuity" — canonicalize sample 0 to w >= 0, then keep each sample on
        the same side as its predecessor.

        The alternative, forcing w >= 0 everywhere, is stateless but flips
        mid-array whenever the trajectory passes through w = 0. Metrics survive
        that (geodesic error is sign-invariant) but plots do not, and an
        estimator initialized from quat_ref[0] would start from the wrong
        hemisphere. Continuity costs one vectorized pass.
        """
        quaternions = rotation.inv().as_quat(scalar_first = True)
        quaternions = np.atleast_2d(quaternions)

        if quaternions.shape[0] == 0:
            return quaternions

        # Seed: sample 0 to non-negative scalar part.
        if quaternions[0, 0] < 0.0:
            quaternions = quaternions.copy()
            quaternions[0] *= -1.0
        else:
            quaternions = quaternions.copy()

        # Then propagate. A cumulative product of sign flips does this in one
        # pass: wherever consecutive samples point to opposite hemispheres, every
        # sample from there on flips.
        dots = np.einsum("ij,ij->i", quaternions[:-1], quaternions[1:])
        flips = np.cumprod(np.where(dots < 0.0, -1.0, 1.0))
        quaternions[1:] *= flips[:, None]

        return quaternions