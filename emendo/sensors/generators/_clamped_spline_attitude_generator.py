"""Interpolated authored attitude, at rest at both ends. selector = "clamped_spline"."""

# Imports
import numpy as np
from scipy.interpolate import PPoly
from scipy.spatial.transform import RotationSpline

from ._spline_attitude_generator import SplineAttitudeGenerator

# Implementation
class ClampedRotationSpline(RotationSpline):
    """
    scipy's RotationSpline with ZERO angular rate at the first and last
    keyframe, instead of the chord rate scipy imposes there.

    THE SAME SCHEME. scipy fixes the two end rates and solves for the interior
    ones so the angular acceleration is continuous; this fixes them to zero and
    solves the same system with scipy's own solver. Only the boundary values
    differ, and with two keyframes — where scipy skips the solve — the segment
    is the cubic with zero rate at both ends.
    """

    def __init__(self, times, rotations):
        times = np.asarray(times, dtype = float)
        if rotations.single or len(rotations) < 2 or times.ndim != 1 \
                or len(times) != len(rotations):
            raise ValueError("ClampedRotationSpline needs matching 1-D times "
                             "and at least 2 rotations")
        dt = np.diff(times)
        if np.any(dt <= 0):
            raise ValueError("times must be strictly increasing")

        rotvecs = (rotations[:-1].inv() * rotations[1:]).as_rotvec()
        if len(rotations) == 2:
            rates = np.zeros((1, 3))                      # at keyframe 0
            rotvecs_dot = np.zeros((1, 3))                # at keyframe 1
        else:
            # The solver's array holds the guesses for keyframes 1..n-2 and,
            # last, the fixed rate at keyframe n-1; its first row is also read
            # as the fixed rate at keyframe 0. Zeroing both rows sets the two
            # boundary values (and starts the first guess at zero).
            guess = rotvecs / dt[:, None]
            guess[0] = 0.0
            guess[-1] = 0.0
            rates, rotvecs_dot = self._solve_for_angular_rates(dt, guess, rotvecs)

        dt = dt[:, None]
        coeff = np.empty((4, len(times) - 1, 3))
        coeff[0] = (-2 * rotvecs + dt * rates + dt * rotvecs_dot) / dt ** 3
        coeff[1] = (3 * rotvecs - 2 * dt * rates - dt * rotvecs_dot) / dt ** 2
        coeff[2] = rates
        coeff[3] = 0

        self.times = times
        self.rotations = rotations
        self.interpolator = PPoly(coeff, times)


class ClampedSplineAttitudeGenerator(SplineAttitudeGenerator):
    """
    The authored attitude timeline, interpolated, with ZERO angular rate at its
    two ends (C5). All three columns used.

    What a rest needs: the held pose before and after the motion has no
    rotation, so a junction with `spline` — whose end rates are the chord's —
    would step the gyroscope. This one stops.
    """

    SPLINE = ClampedRotationSpline
    SUPPORTS_REST = True