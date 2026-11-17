"""Interpolated authored attitude. selector = "spline"."""

# Imports
from __future__ import annotations
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation, RotationSpline

from ._attitude_generator import AttitudeGenerator
from ._authored_data import AuthoredData
from ._kinematic_generator import KinematicGenerator

if TYPE_CHECKING:
    # Annotation only. GeneratorConfig imports GeneratorRegistry, which imports
    # this module — a real import here would close that loop. No generator ever
    # CALLS into the config, so the dependency was never real.
    from ._generator_config import GeneratorConfig

# Implementation
class SplineAttitudeGenerator(AttitudeGenerator):
    """
    The authored attitude timeline, interpolated. All three columns used.

    THE DEFAULT. Reads (roll, pitch, yaw) as written and interpolates between
    keyframes with scipy's RotationSpline, which is a cubic spline in rotation
    space rather than three independent Euler splines. That distinction matters:
    interpolating Euler angles componentwise produces a path that is not the
    shortest rotation and that behaves badly near gimbal lock, while
    RotationSpline interpolates the rotations themselves.

    NEEDS NO KINEMATIC GENERATOR. Attitude is authored, not derived, so the
    trajectory is irrelevant here. REQUIRES_KINEMATIC stays False and the
    constructor argument is ignored.

    ORDER IS NOT CONFIGURABLE. RotationSpline is cubic, full stop — it does not
    take a degree. config.spline_order applies to the POSITION interpolant only
    (§5.3), which is why GeneratorConfig validates it against the resolved
    kinematic class and not against this one.
    """

    REQUIRES_KINEMATIC = False
    AUTHORED_COLUMNS = ("roll", "pitch", "yaw")

    #: The interpolant. clamped_spline swaps in one with zero end rates.
    SPLINE = RotationSpline

    def __init__(self, data: AuthoredData, config: GeneratorConfig,
                 kinematic: KinematicGenerator | None = None):
        super().__init__(data, config, kinematic)

        # Euler -> Rotation, ONCE. conventions.Angles declares the sequence:
        # intrinsic ZYX, applied yaw then pitch then roll. The authored array
        # stores (roll, pitch, yaw) — the HUMAN order — so it is reversed here
        # before scipy sees it.
        #
        # scipy spells intrinsic sequences UPPERCASE and extrinsic lowercase,
        # and they are not the same rotation. "ZYX" is deliberate.
        rpy = data.attitude.values                     # (M,3) degrees
        yaw_pitch_roll = rpy[:, ::-1]                  # -> (yaw, pitch, roll)
        rotations = Rotation.from_euler("ZYX", yaw_pitch_roll, degrees = True)

        self._spline = self.SPLINE(data.attitude.t, rotations)
        self._domain: tuple[float, float] = (
            float(data.attitude.t[0]), float(data.attitude.t[-1])
        )

    def _check_domain(self, t) -> np.ndarray:
        """
        Reject evaluation outside the attitude knot span.

        Same reasoning as the kinematic side: AuthoredData's coincident-endpoint
        restriction makes this unreachable through the normal path, and it
        guards the abnormal ones. Note the span is the ATTITUDE timeline's, which
        under that restriction shares an endpoint with position but may have
        entirely different interior knots.
        """
        t = np.asarray(t, dtype = float)
        low, high = self._domain
        if t.size and (t.min() < low or t.max() > high):
            raise ValueError(
                f"t outside the attitude knot span [{low}, {high}]: "
                f"got [{t.min()}, {t.max()}]."
            )
        return t

    def rotation(self, t) -> Rotation:
        """
        BODY -> WORLD rotation at each t.

        Returned as a scipy Rotation, not an array, so a caller cannot misread
        the quaternion order. Order, sign and direction conventions apply only
        when it is serialized — which happens once, in GroundTruth, building
        Reference.quat_ref (world->body, the inverse of this).
        """
        return self._spline(self._check_domain(t))

    def angular_rate_world(self, t) -> np.ndarray:
        """
        (N,3) ENU rad/s. WORLD frame.

        THE CONVERSION THIS METHOD EXISTS FOR.

        [VERIFIED: probed, scipy 1.17.1] RotationSpline(t, 1) returns a
        BODY-frame angular rate. This is undocumented and §5.5 flags it as the
        exact shape of DEFECTS.md D3.

        Probe: a body tilted 90 deg about x has its y axis along world z, so a
        1 rad/s spin about WORLD z reads as (0, 1, 0). A world-frame return
        would have read (0, 0, 1). Applying the body->world rotation recovers
        (0, 0, 1) to 2.7e-14 across the span.

        The conversion is confined here. GroundTruth then rotates this into the
        body frame along with everything else, in the single frame-crossing
        block (§7.1) — so returning a body-frame rate from this method would
        rotate it TWICE, and the error would look like a plausible gyro bias
        rather than like a bug.
        """
        t = self._check_domain(t)
        body_rate = self._spline(t, 1)
        return np.atleast_2d(self.rotation(t).apply(body_rate))