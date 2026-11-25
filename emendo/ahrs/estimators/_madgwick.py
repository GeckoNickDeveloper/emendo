"""
Madgwick gradient-descent complementary filter (§12.3).

A FAITHFUL PORT of ahrs 0.4.0's Madgwick, restructured so that one sample is
one call. The source already has a per-sample updateMARG, so unlike the EKF and
Complementary ports nothing here is reshaped: this is a transcription with the
Quaternion wrapper's behaviour spelled out in plain numpy.

THE WORLD IS MAGNETIC NWU. The magnetic reference is derived from the
measurement itself (`bx = norm(h[1:3])`), which is the algorithm's distinctive
feature -- tolerance to an unmodelled field -- and which puts its world x axis
along the horizontal FIELD rather than East. ConfiguredEstimator.magnetic_world
corrects it on the way out and its transpose on the way in. That correction
belongs to the ALGORITHM, not to any wrapper: a re-derivation from the paper
would need the same one.

THE ZERO-GYROSCOPE NO-OP IS REPRODUCED. The source returns the prior attitude
unchanged when the gyroscope reads exactly zero, so a static scenario with an
`ideal` profile never advances this filter at all. That is intrinsic to the
implementation being benchmarked and is kept, not patched. It does mean a
static clean run reports this filter's SEED, so do not read such a run as
convergence.

ONE DELIBERATE DIVERGENCE: a zero magnetometer raises instead of falling back
to the source's accelerometer-only update. A silent fallback would mean a run
reported as `madgwick` was partly a different filter running at a different
gain (0.033 rather than 0.041), which is precisely what version strings exist
to prevent. Three lines to reverse if you would rather transcribe updateIMU.
"""

# Imports
import numpy as np

from .._configured import ConfiguredEstimator
from .._quaternions import conjugate, from_matrix, to_matrix, product as _product

# Implementation
class Madgwick(ConfiguredEstimator):
    """Gyroscope integration corrected by one gradient-descent step."""
    
    #: The source has both reduced updates (multi-rate scoring): without the
    #: magnetometer its accelerometer-only updateIMU, and without the
    #: accelerometer gyroscope propagation alone (updateMARG's a_norm == 0
    #: branch). It has none without the gyroscope: a zero rate returns the
    #: prior attitude and skips the correction too, a guard rather than an
    #: update.
    SKIPPABLE = frozenset({"accel", "mag"})
    
    def __init__(self, *, magnetic_ref: np.ndarray, gain: float = 0.041):
        """
        gain is the source's MARG default. Its IMU default is 0.033, and a
        data-free construction there silently picks the IMU one because the
        gain is chosen from whether `mag` was passed to the CONSTRUCTOR. Naming
        0.041 here makes that choice visible instead of incidental.
        """
        super().__init__(magnetic_ref = magnetic_ref)
        self._gain = float(gain)
        if not self._gain > 0.0:
            raise ValueError(f"gain must be positive. Got {self._gain}.")
        self._correction = self.magnetic_world()
        self._q: np.ndarray | None = None

    @property
    def version(self) -> str:
        return "emendo madgwick 1 (equivalent to ahrs 0.4.0, asserted in tests)"

    def _on_reset(self) -> None:
        self._q = None

    def _adopt(self, quaternion: np.ndarray) -> None:
        """Seed through the correction's transpose, into the filter's world."""
        body_to_world = to_matrix(conjugate(quaternion))
        self._q = from_matrix(self._correction.T @ body_to_world)

    def _step(self, dt: float, accel: np.ndarray, gyro: np.ndarray,
              mag: np.ndarray) -> np.ndarray:
        # Quaternion(q) normalizes on construction; the source wraps its input
        # before doing anything else, so the port does too.
        q = self._q/np.linalg.norm(self._q)
        if mag is not None:
            m_norm = np.linalg.norm(mag)
            if m_norm == 0.0:
                raise ValueError(
                    "magnetometer sample is zero; a missing sample is None, "
                    "which runs the source's accelerometer-only update."
                )
        if np.linalg.norm(gyro) == 0.0:
            self._q = q
            return self._emit(q)

        qDot = 0.5 * _product(q, np.array([0.0, *gyro]))        # (eq. 12)
        a_norm = 0.0 if accel is None else np.linalg.norm(accel)
        if a_norm > 0.0 and mag is None:
            # The source's updateIMU, at this filter's gain: gravity alone.
            a = accel/a_norm
            qw, qx, qy, qz = q/np.linalg.norm(q)
            f = np.array([2.0*(qx*qz - qw*qy)   - a[0],         # (eq. 25)
                          2.0*(qw*qx + qy*qz)   - a[1],
                          2.0*(0.5-qx**2-qy**2) - a[2]])
            if np.linalg.norm(f) > 0:
                J = np.array([[-2.0*qy,  2.0*qz, -2.0*qw, 2.0*qx],   # (eq. 26)
                              [ 2.0*qx,  2.0*qw,  2.0*qz, 2.0*qy],
                              [ 0.0,    -4.0*qx, -4.0*qy, 0.0   ]])
                gradient = J.T@f                                # (eq. 34)
                gradient /= np.linalg.norm(gradient)
                qDot -= self._gain*gradient                     # (eq. 33)
        elif a_norm > 0.0:
            a = accel/a_norm
            m = mag/m_norm
            q_m = np.array([0.0, *m]); q_m = q_m/np.linalg.norm(q_m)
            h = _product(q, _product(q_m, q*np.array([1.0, -1.0, -1.0, -1.0])))
            bx = np.linalg.norm([h[1], h[2]])                   # (eq. 46)
            bz = h[3]
            qw, qx, qy, qz = q/np.linalg.norm(q)
            f = np.array([2.0*(qx*qz - qw*qy)   - a[0],         # (eq. 31)
                          2.0*(qw*qx + qy*qz)   - a[1],
                          2.0*(0.5-qx**2-qy**2) - a[2],
                          2.0*bx*(0.5 - qy**2 - qz**2) + 2.0*bz*(qx*qz - qw*qy)       - m[0],
                          2.0*bx*(qx*qy - qw*qz)       + 2.0*bz*(qw*qx + qy*qz)       - m[1],
                          2.0*bx*(qw*qy + qx*qz)       + 2.0*bz*(0.5 - qx**2 - qy**2) - m[2]])
            if np.linalg.norm(f) > 0:
                J = np.array([[-2.0*qy,               2.0*qz,              -2.0*qw,               2.0*qx             ],
                              [ 2.0*qx,               2.0*qw,               2.0*qz,               2.0*qy             ],
                              [ 0.0,                 -4.0*qx,              -4.0*qy,               0.0                ],
                              [-2.0*bz*qy,            2.0*bz*qz,           -4.0*bx*qy-2.0*bz*qw, -4.0*bx*qz+2.0*bz*qx],
                              [-2.0*bx*qz+2.0*bz*qx,  2.0*bx*qy+2.0*bz*qw,  2.0*bx*qx+2.0*bz*qz, -2.0*bx*qw+2.0*bz*qy],
                              [ 2.0*bx*qy,            2.0*bx*qz-4.0*bz*qx,  2.0*bx*qw-4.0*bz*qy,  2.0*bx*qx          ]])
                gradient = J.T@f                                # (eq. 34)
                gradient /= np.linalg.norm(gradient)
                qDot -= self._gain*gradient                     # (eq. 33)
        q_new = q + qDot*dt                                     # (eq. 13)
        # NORMALIZED TWICE, and that is the source's behaviour, not a slip: its
        # Quaternion.__add__ returns Quaternion(sum), whose constructor divides
        # by the norm, and updateMARG then normalizes again on the next line.
        # Doing it once costs bit-equality, measurably, at the first sample.
        q_new = q_new/np.linalg.norm(q_new)
        q_new /= np.linalg.norm(q_new)
        self._q = q_new
        return self._emit(q_new)

    def _emit(self, q: np.ndarray) -> np.ndarray:
        """Into emendo's world, and into world->body. The only crossing."""
        return conjugate(from_matrix(self._correction @ to_matrix(q)))