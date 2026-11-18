"""
Gyroscope/tilt complementary filter (§12.3).

A FAITHFUL PORT of ahrs 0.4.0's Complementary, restructured so that one sample
is one call. The library has no update(): _compute_all runs inside __init__
over whole arrays at a fixed Dt = 1/frequency. Here dt arrives per sample,
which is the only intended difference.

Pinned to the library's SINGLE-SAMPLE path, which is what is transcribed. Its
batch result differs from this by 1.7e-18 rad, because _compute_all uses the
vectorized branch of am_estimation and normalizes along an axis rather than per
sample. The library disagrees with itself by a last bit depending on which
entry point is called; the test records it.

THE STATE IS EULER ANGLES, not a quaternion, and the blend is linear in them.
That is the algorithm, not a shortcut. Two consequences are reproduced
deliberately rather than fixed:

  - NO UNWRAPPING. A heading crossing the discontinuity -- magnetic SOUTH, in
    this filter's world -- blends across a 2*pi jump and the estimate swings
    through the whole circle.
  - THE GYROSCOPE IS INTEGRATED AS IF BODY RATES WERE EULER RATES. No
    1/cos(pitch) term, so error grows with pitch and diverges at 90 degrees.

Repairing either would make this a different filter from the one everyone else
installs, and the point of a benchmark corpus is to measure the published one.
A corrected variant belongs in its own module under its own registry name, so
the pair measures what those two defects cost.

THE WORLD IS MAGNETIC NWU. The heading comes from the field direction alone, so
the correction from ConfiguredEstimator.magnetic_world applies on the way out
and its transpose on the way in.
"""

# Imports
import numpy as np

from .._configured import ConfiguredEstimator
from .._quaternions import conjugate, from_matrix, from_rpy, to_matrix, to_rpy

# Implementation
def _tilt_and_heading(accel: np.ndarray, mag: np.ndarray) -> np.ndarray:
    """
    Algebraic (roll, pitch, yaw) from one accelerometer/magnetometer sample.

    TILT FIRST, THEN HEADING: roll and pitch come from the accelerometer alone,
    and the field is de-rotated by them before the heading is taken. This is
    NOT the TRIAD solution used for the seed -- the two distribute an
    inconsistency between the vectors differently, and agree exactly only on
    noiseless data.

    Yaw is measured from MAGNETIC NORTH, clockwise. Verified against a known
    attitude: a body at yaw +40 degrees (ENU, from East, counter-clockwise) in
    a zero-declination field reads -50 here.
    """
    ax, ay, az = accel/np.linalg.norm(accel)
    roll = np.arctan2(ay, az)
    pitch = np.arctan2(-ax, np.sqrt(ay**2 + az**2))
    mx, my, mz = mag/np.linalg.norm(mag)
    by = my*np.cos(roll) - mz*np.sin(roll)
    bx = mx*np.cos(pitch) + np.sin(pitch)*(my*np.sin(roll) + mz*np.cos(roll))
    return np.array([roll, pitch, np.arctan2(-by, bx)])


class Complementary(ConfiguredEstimator):
    """Euler-domain blend of integrated gyroscope and algebraic tilt."""

    #: None (multi-rate scoring). The source is batch-only and fixes its mode
    #: for the whole run; it has no per-sample update without a channel, and
    #: its magnetometer-free mode never propagates yaw at all.
    SKIPPABLE = frozenset()

    def __init__(self, *, magnetic_ref: np.ndarray, gain: float = 0.9):
        """
        gain weights the GYROSCOPE prediction, so 0.9 means "trust integration,
        correct slowly from accelerometer and magnetometer". The source
        implementation's default, kept: a benchmark that retunes a published
        default reports on emendo's taste rather than on the filter.
        """
        super().__init__(magnetic_ref = magnetic_ref)
        self._gain = float(gain)
        if not 0.0 <= self._gain <= 1.0:
            raise ValueError(f"gain must lie in [0, 1]. Got {self._gain}.")
        self._correction = self.magnetic_world()
        self._rpy: np.ndarray | None = None

    @property
    def version(self) -> str:
        return "emendo complementary 1 (equivalent to ahrs 0.4.0, asserted in tests)"

    def _on_reset(self) -> None:
        self._rpy = None

    def _adopt(self, quaternion: np.ndarray) -> None:
        """
        Seed in the filter's own representation and its own world.

        Through the correction's TRANSPOSE first. Converting the shared ENU
        seed straight to Euler angles would plant the declination as a constant
        yaw offset in the initial state, which then decays away over the first
        second and reads as slow convergence rather than a wrong seed.
        """
        body_to_world = to_matrix(conjugate(quaternion))
        self._rpy = to_rpy(from_matrix(self._correction.T @ body_to_world))

    def _step(self, dt: float, accel: np.ndarray, gyro: np.ndarray,
              mag: np.ndarray) -> np.ndarray:
        tilt = _tilt_and_heading(accel, mag)
        # The source's recursion, verbatim but with dt per sample.
        self._rpy = (self._rpy + gyro*dt)*self._gain + tilt*(1.0 - self._gain)
        body_to_world = self._correction @ to_matrix(from_rpy(self._rpy))
        return conjugate(from_matrix(body_to_world))