"""The default attitude generator: `scipy.spatial.transform.RotationSpline`.

RotationSpline minimises angular acceleration and yields C2 attitude, so angular
rate is continuous and differentiable. This is materially better than SLERP
between quaternion keyframes, which produces piecewise-constant angular velocity
— a gyro staircase with a discontinuity at every keyframe, implying infinite
angular acceleration. Since the gyro is the channel under integration in every
AHRS filter, a staircase is a poor test signal specifically (§5.5).
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.linalg import LinAlgError
from scipy.spatial.transform import Rotation, RotationSpline

from ._attitude_generator import AttitudeGenerator, RollInterpolant
from ._constants import ENDPOINT_CLAMPED, EULER_DEGREES, EULER_SEQUENCE
from ._generator_config import GeneratorConfig
from ._generator_data import Timeline
from ._kinematic_generator import KinematicGenerator

#: The roll channel is interpolated at cubic order regardless of
#: `spline_order`. Two reasons: it matches RotationSpline's own cubic-in-
#: rotation-vector character, so the two referents of this selector behave
#: alike; and it keeps `spline_order` a purely translational axis, so §5.6's
#: warning about `velocity_aligned` confounding a cubic-versus-quintic
#: comparison covers position alone and does not grow a third variable.
ROLL_SPLINE_ORDER = 3


class _ScalarSplineInterpolant:
    """A scalar spline exposed as ``(t, order) -> ndarray``."""

    def __init__(self, spline, order: int) -> None:
        self._spline = spline
        self._order = order
        self._derivatives: dict[int, object] = {0: spline}

    def __call__(self, t: np.ndarray, order: int = 0) -> np.ndarray:
        times = np.asarray(t, dtype=np.float64)
        if order > self._order:
            return np.zeros(times.size, dtype=np.float64)
        if order not in self._derivatives:
            self._derivatives[order] = self._spline.derivative(order)
        values = self._derivatives[order](times)
        return np.asarray(values, dtype=np.float64).reshape(times.size)


class RotationSplineAttitudeGenerator(AttitudeGenerator):
    """C2 interpolation of the authored attitude timeline."""

    def __init__(
        self, config: GeneratorConfig, kinematic: KinematicGenerator
    ) -> None:
        super().__init__(config, kinematic)

        timeline = self._data.attitude
        # Columns are (roll, pitch, yaw) in degrees, and lowercase 'xyz' is
        # extrinsic — equivalent to intrinsic Z-Y-X with the angle order
        # reversed. The composition is the standard aerospace one and the
        # rotation maps body -> world (§5.5). A frontend labelling the three
        # inputs yaw-first produces datasets that are silently and plausibly
        # wrong.
        rotations = Rotation.from_euler(
            EULER_SEQUENCE,
            np.asarray(timeline.values, dtype=np.float64),
            degrees=EULER_DEGREES,
        )
        self._spline = RotationSpline(
            np.asarray(timeline.t, dtype=np.float64), rotations
        )

    # -- sampled --------------------------------------------------------------

    def _rotation(self, t: np.ndarray) -> Rotation:
        return self._spline(t)

    def _angular_rate(self, t: np.ndarray) -> np.ndarray:
        """Convert scipy's body-frame rate to this interface's world-frame one.

        `RotationSpline.__call__(t, 1)` returns the angular rate **in the
        rotating (body) frame**. scipy does not document the frame; it was
        established by construction — spinning a body about world z with the
        body tilted 90 degrees about x returns (0, 1, 0), the world z axis
        expressed in body coordinates.

        §7.1 declares `angular_rate` world-frame and performs the single
        body-frame conversion for the whole codebase, so the conversion here is
        a normalisation to the declared contract rather than a second frame
        crossing: GroundTruth's `apply(..., inverse=True)` undoes exactly this
        `apply`. The alternative — returning scipy's value as though it were
        world-frame — is the historical gyro defect in `DEFECTS.md`, with the
        sign error moved one level up.
        """
        body_rate = np.asarray(self._spline(t, 1), dtype=np.float64)
        body_rate = body_rate.reshape(t.size, 3)
        return self._spline(t).apply(body_rate)

    # -- roll referent (§5.6) -------------------------------------------------

    @classmethod
    def roll_interpolant(
        cls, timeline: Timeline, config: GeneratorConfig
    ) -> RollInterpolant:
        endpoints = config.endpoint_conditions

        def side(condition: str) -> list[tuple[int, float]]:
            per_end = (ROLL_SPLINE_ORDER - 1) // 2
            if condition == ENDPOINT_CLAMPED:
                orders = range(1, per_end + 1)
            else:
                orders = range(ROLL_SPLINE_ORDER - per_end, ROLL_SPLINE_ORDER)
            return [(order, 0.0) for order in orders]

        try:
            spline = make_interp_spline(
                np.asarray(timeline.t, dtype=np.float64),
                np.asarray(timeline.values, dtype=np.float64),
                k=ROLL_SPLINE_ORDER,
                bc_type=(side(endpoints.start), side(endpoints.end)),
            )
        except (LinAlgError, ValueError) as error:
            raise ValueError(
                f"could not fit the roll interpolant through "
                f"{timeline.count} keyframes with endpoint conditions "
                f"{endpoints.as_tuple()}: {error}"
            ) from error

        return _ScalarSplineInterpolant(spline, ROLL_SPLINE_ORDER)

    # -- description ----------------------------------------------------------

    def describe(self) -> dict:
        return {
            "attitude": "rotation_spline",
            "euler_sequence": EULER_SEQUENCE,
            "keyframes": self._data.attitude.count,
        }