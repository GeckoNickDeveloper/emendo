# emendo/ahrs/estimators/_mahony.py
"""
Mahony explicit complementary filter (§12.3).

A FAITHFUL PORT of ahrs 0.4.0's Mahony, restructured so that one sample is one
call. The source already has a per-sample updateMARG, so this is a
transcription with the Quaternion wrapper's behaviour spelled out in numpy.

TWO PIECES OF STATE, not one. Besides the attitude there is a gyroscope BIAS
integrator, which is the point of the filter: the k_I term accumulates the
measured error and subtracts it from the rate. Forgetting to clear it in reset
would leak one scenario's estimated bias into the next and would be invisible
on an unbiased profile, which is exactly the kind of order-dependence §12.1's
reset exists to prevent. The equivalence test pins the bias alongside the
attitude for the same reason.

THE WORLD IS MAGNETIC ENU, not Madgwick's magnetic NWU. The reference is built
as (0, by, bz), putting the horizontal field on world y, where Madgwick puts it
on x. The two filters' worlds are 90 degrees apart and nothing in either source
says so; it was measured. magnetic_world(field_axis = "y") is the consequence.

THE ZERO-GYROSCOPE NO-OP IS REPRODUCED, as in Madgwick: a static scenario with
an `ideal` profile never advances this filter, so such a run reports its SEED
and must not be read as convergence.

ONE DELIBERATE DIVERGENCE, as in Madgwick: a zero magnetometer raises rather
than silently falling back to the source's accelerometer-only update.
"""

# Imports
import numpy as np

from .._configured import ConfiguredEstimator
from .._quaternions import conjugate, from_matrix, product, to_matrix

# Implementation
class Mahony(ConfiguredEstimator):
    """Proportional-integral correction on the gyroscope rate."""

    #: The source has both reduced updates (multi-rate scoring): without the
    #: magnetometer its updateIMU, the correction from gravity alone; without
    #: the accelerometer the raw gyroscope rate, bias estimate frozen
    #: (updateMARG's a_norm == 0 branch). None without the gyroscope.
    SKIPPABLE = frozenset({"accel", "mag"})

    def __init__(self, *, magnetic_ref: np.ndarray, k_P: float = 1.0,
                 k_I: float = 0.3):
        """
        k_P and k_I are the source's defaults, which follow the experimental
        settings of the original article. Kept: a benchmark that retunes a
        published default reports on emendo's taste rather than on the filter.
        """
        super().__init__(magnetic_ref = magnetic_ref)
        for name, value in (("k_P", k_P), ("k_I", k_I)):
            if not float(value) > 0.0:
                raise ValueError(f"{name} must be positive. Got {value}.")
        self._k_p = float(k_P)
        self._k_i = float(k_I)
        self._correction = self.magnetic_world(frame = "enu")
        self._q: np.ndarray | None = None
        self._bias: np.ndarray | None = None

    @property
    def version(self) -> str:
        return "emendo mahony 1 (equivalent to ahrs 0.4.0, asserted in tests)"

    def _on_reset(self) -> None:
        self._q = None
        self._bias = None

    def _adopt(self, quaternion: np.ndarray) -> None:
        """Seed the attitude through the correction, and the bias at zero."""
        body_to_world = to_matrix(conjugate(quaternion))
        self._q = from_matrix(self._correction.T @ body_to_world)
        self._bias = np.zeros(3)

    def _step(self, dt: float, accel: np.ndarray, gyro: np.ndarray,
              mag: np.ndarray) -> np.ndarray:
        q = self._q/np.linalg.norm(self._q)      # Quaternion(q) normalizes
        if np.linalg.norm(gyro) == 0.0:
            self._q = q
            return self._emit(q)

        omega = np.copy(gyro)
        a_norm = 0.0 if accel is None else np.linalg.norm(accel)
        if a_norm > 0.0 and mag is None:
            # The source's updateIMU: gravity alone drives the correction.
            v_a = to_matrix(q).T@np.array([0.0, 0.0, 1.0])  # expected gravity
            omega_mes = np.cross(accel/a_norm, v_a)          # (eqs. 32c, 48a)
            self._bias = self._bias + (-self._k_i*omega_mes)*dt   # (eqs. 32b, 48c)
            omega = omega - self._bias + self._k_p*omega_mes      # (eq. 48b)
        elif a_norm > 0.0:
            m_norm = np.linalg.norm(mag)
            if m_norm == 0.0:
                raise ValueError(
                    "magnetometer sample is zero; a missing sample is None, "
                    "which runs the source's accelerometer-only update."
                )
            a = np.copy(accel)/a_norm
            m = np.copy(mag)/m_norm
            R = to_matrix(q)
            v_a = R.T@np.array([0.0, 0.0, 1.0])            # expected gravity
            h = R@m                                        # field, world frame
            v_m = R.T@np.array([0.0, np.linalg.norm([h[0], h[1]]), h[2]])
            v_m /= np.linalg.norm(v_m)
            omega_mes = np.cross(a, v_a) + np.cross(m, v_m)   # (eqs. 32c, 48a)
            self._bias = self._bias + (-self._k_i*omega_mes)*dt   # (eqs. 32b, 48c)
            omega = omega - self._bias + self._k_p*omega_mes      # (eq. 48b)
        qDot = 0.5*product(q, np.array([0.0, *omega]))     # (eqs. 45, 48b)
        q = q + qDot*dt
        # ONE normalization here, unlike Madgwick's two: the source updates
        # with `q += qDot*dt`, which is ndarray's in-place add and does NOT go
        # through Quaternion.__add__, so no hidden normalization happens first.
        q /= np.linalg.norm(q)
        self._q = q
        return self._emit(q)

    def _emit(self, q: np.ndarray) -> np.ndarray:
        """Into emendo's world, and into world->body. The only crossing."""
        return conjugate(from_matrix(self._correction @ to_matrix(q)))