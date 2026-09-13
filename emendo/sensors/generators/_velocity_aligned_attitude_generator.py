"""Attitude derived from the velocity tangent (§5.6).

Under `velocity_aligned` yaw and pitch come from the direction of travel and
only roll is authored. Attitude ground truth is therefore kinematics-dependent:
a cubic and a quintic through identical keyframes yield different derived
attitudes. Correct physics, but it means a cubic-versus-quintic comparison under
this mode varies position *and* attitude at once. For isolating jerk
sensitivity, use `independent`.

**Pitch sign.** The world frame is ENU and §5.5 fixes the composition as
``R = Rz(yaw) Ry(pitch) Rx(roll)``, so the body forward axis in world
coordinates is ``(cos y cos p, sin y cos p, -sin p)``. Its vertical component is
``-sin(pitch)``: with z pointing *up*, a climb is a **negative** pitch. This
follows necessarily from an ENU world plus the aerospace Euler composition and
is not a sign error. Yaw likewise measures from East toward North — a
mathematical azimuth, not a compass heading.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from ._attitude_generator import AttitudeGenerator
from ._constants import (
    ACCELERATION_EPSILON,
    GIMBAL_LOCK_EPSILON,
    JERK_EPSILON,
    ORIENTATION_MODE_INDEPENDENT,
    TIME_EPSILON,
    VELOCITY_EPSILON,
)
from ._generator_config import GeneratorConfig
from ._kinematic_generator import KinematicGenerator

AXES = 3


class VelocityAlignedAttitudeGenerator(AttitudeGenerator):
    """Yaw and pitch from the tangent, roll from the authored timeline.

    Constructed by the facade rather than resolved from the attitude registry:
    the registry entry supplies the *roll* interpolant family, because under
    this mode the attitude selector changes referent (§5.6).
    """

    def __init__(
        self,
        config: GeneratorConfig,
        kinematic: KinematicGenerator,
        roll_source: type[AttitudeGenerator],
    ) -> None:
        super().__init__(config, kinematic)
        self._roll_source = roll_source
        self._roll = roll_source.roll_interpolant(config.data.roll, config)

    # -- frame derivation -----------------------------------------------------

    def _tangent_source(
        self, t: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """§5.6's fallback chain: velocity, else acceleration, else jerk, else hold.

        The fallback is the actual limiting tangent, not a patch. Clamped-to-rest
        puts ``v = 0`` exactly at both endpoints, which are precisely the two
        samples an AHRS initialises on, and an aircraft beginning a takeoff roll
        takes its heading from the direction it is about to accelerate.

        **The chain needs one rung more than §5.6 lists.** `clamped` at quintic
        order zeroes velocity *and* acceleration, so both of the spec's first two
        rungs fail at the endpoints of every clamped quintic — which is most of
        the §13.1 corpus. The limiting tangent there is the jerk direction, by
        exactly the argument §5.6 uses for acceleration: with ``v(t0) = a(t0) =
        0``, ``v(t) ~ j(t0)(t - t0)^2 / 2``.

        **The limit is one-sided, and §5.6 does not say which side.** Where the
        acceleration rung applies, ``v(t) ~ a(t0)(t - t0)`` is odd in
        ``t - t0``: the forward limit is ``+a`` and the backward limit ``-a``. At
        the final endpoint of a trajectory decelerating to rest, ``a`` points
        backwards, so taking ``+a`` there turns the body through 180 degrees on
        the last sample. The limit is therefore taken from inside the domain:
        backward at the end, forward everywhere else. The jerk rung needs no such
        correction, its leading term being even.

        Returns the direction source, its time derivative, and the validity mask.
        """
        velocity = self._kinematic.velocity(t)
        acceleration = self._kinematic.acceleration(t)
        jerk = self._kinematic.jerk(t)
        snap = self._kinematic.evaluate(t, 4)

        from_velocity = np.linalg.norm(velocity, axis=1) > VELOCITY_EPSILON
        from_acceleration = ~from_velocity & (
            np.linalg.norm(acceleration, axis=1) > ACCELERATION_EPSILON
        )
        from_jerk = (
            ~from_velocity
            & ~from_acceleration
            & (np.linalg.norm(jerk, axis=1) > JERK_EPSILON)
        )
        valid = from_velocity | from_acceleration | from_jerk

        source = np.where(
            from_velocity[:, None],
            velocity,
            np.where(from_acceleration[:, None], acceleration, jerk),
        )
        rate = np.where(
            from_velocity[:, None],
            acceleration,
            np.where(from_acceleration[:, None], jerk, snap),
        )

        # Scaling both by the same factor leaves the yaw and pitch rate
        # formulae unchanged — each is a ratio of matched degree — and flips the
        # direction, which is the whole intent.
        _, end = self._kinematic.domain
        at_end = t >= end - TIME_EPSILON
        sign = np.where(from_acceleration & at_end, -1.0, 1.0)[:, None]
        return source * sign, rate * sign, valid

    @staticmethod
    def _hold(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
        """Hold the last valid entry forward, scanning forward if none exists yet.

        Grid-dependent by construction: "the last valid sample" is a property of
        the evaluation grid, not of the trajectory, so a dense and a coarse grid
        can hold from different times. In practice the hold fires only where the
        trajectory is genuinely at rest in both velocity and acceleration, which
        under an interpolating spline is either a dwell interval or a point set
        of measure zero. Recorded rather than hidden.
        """
        count = valid.size
        indices = np.where(valid, np.arange(count), -1)
        np.maximum.accumulate(indices, out=indices)
        indices[indices < 0] = int(np.argmax(valid))
        return values[indices]

    def _frame(self, t: np.ndarray) -> dict[str, np.ndarray]:
        source, rate, valid = self._tangent_source(t)

        if not valid.any():
            raise ValueError(
                "orientation_mode 'velocity_aligned' has no tangent to follow: "
                "velocity, acceleration and jerk all vanish across the "
                "evaluation grid. A stationary situation carries no direction "
                "of travel; "
                f"author it with orientation_mode {ORIENTATION_MODE_INDEPENDENT!r}."
            )

        magnitude = np.linalg.norm(source, axis=1)
        safe = np.where(magnitude > 0.0, magnitude, 1.0)
        unit = source / safe[:, None]
        vertical = np.clip(unit[:, 2], -1.0, 1.0)

        # Yaw is undefined where the tangent approaches world up (§5.6).
        horizontal = 1.0 - vertical**2
        resolved = valid & (horizontal > GIMBAL_LOCK_EPSILON)

        yaw = np.arctan2(source[:, 1], source[:, 0])
        pitch = -np.arcsin(vertical)

        # Yaw is held through the singular region rather than emitting NaN;
        # pitch stays defined there, at +/- 90 degrees.
        yaw = self._hold(yaw, resolved)
        pitch = self._hold(pitch, valid)

        # Rates. Both formulae are removable singularities at the guard
        # boundaries — the yaw numerator vanishes at the same order as its
        # denominator near rest — so the guard costs accuracy only inside the
        # epsilon and never produces a spike outside it. A held frame does not
        # turn, so its rate is zero.
        plane = source[:, 0] ** 2 + source[:, 1] ** 2
        plane_safe = np.where(resolved, plane, 1.0)
        yaw_rate = np.where(
            resolved,
            (source[:, 0] * rate[:, 1] - source[:, 1] * rate[:, 0]) / plane_safe,
            0.0,
        )

        along = np.einsum("ij,ij->i", unit, rate)
        vertical_rate = (rate[:, 2] - vertical * along) / safe
        horizontal_safe = np.where(resolved, horizontal, 1.0)
        pitch_rate = np.where(
            resolved, -vertical_rate / np.sqrt(horizontal_safe), 0.0
        )

        roll = np.deg2rad(self._roll(t, 0))
        roll_rate = np.deg2rad(self._roll(t, 1))

        return {
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw,
            "roll_rate": roll_rate,
            "pitch_rate": pitch_rate,
            "yaw_rate": yaw_rate,
        }

    # -- sampled --------------------------------------------------------------

    def _rotation(self, t: np.ndarray) -> Rotation:
        frame = self._frame(t)
        angles = np.column_stack(
            (frame["roll"], frame["pitch"], frame["yaw"])
        )
        # Radians here, degrees at the file boundary: the authored timelines are
        # in degrees (§4.2) and the conversion happens once, in `_frame`.
        return Rotation.from_euler("xyz", angles, degrees=False)

    def _angular_rate(self, t: np.ndarray) -> np.ndarray:
        """World-frame angular velocity of the derived frame.

        For ``R = Rz(y) Ry(p) Rx(r)`` the world-frame rate is the sum of each
        Euler rate about its own axis as that axis stands in world coordinates:

            w = y' * z_world  +  p' * (Rz y_world)  +  r' * (Rz Ry x_world)

        The third axis is the body forward direction, i.e. the tangent itself.
        Exact, and continuous wherever the frame is.
        """
        frame = self._frame(t)
        yaw, pitch = frame["yaw"], frame["pitch"]

        sin_yaw, cos_yaw = np.sin(yaw), np.cos(yaw)
        sin_pitch, cos_pitch = np.sin(pitch), np.cos(pitch)

        yaw_axis = np.zeros((t.size, AXES), dtype=np.float64)
        yaw_axis[:, 2] = 1.0

        pitch_axis = np.column_stack(
            (-sin_yaw, cos_yaw, np.zeros_like(sin_yaw))
        )
        roll_axis = np.column_stack(
            (cos_yaw * cos_pitch, sin_yaw * cos_pitch, -sin_pitch)
        )

        return (
            frame["yaw_rate"][:, None] * yaw_axis
            + frame["pitch_rate"][:, None] * pitch_axis
            + frame["roll_rate"][:, None] * roll_axis
        )

    # -- description ----------------------------------------------------------

    def describe(self) -> dict:
        return {
            "attitude": "velocity_aligned",
            "roll_interpolant": self._roll_source.__name__,
            "roll_keyframes": self._data.roll.count,
        }