# emendo/ahrs/estimators/_ekf.py
"""
Quaternion-state extended Kalman filter (§12.3).

A FAITHFUL PORT of ahrs 0.4.0's EKF, restructured so that one sample is one
call -- which the library cannot do, because h() and dhdq() select their
measurement model from the CONSTRUCTOR's data array rather than from update()'s
arguments. Transcribed, not re-derived: the equivalence test pins this file to
the library sample for sample, and `version` says so.

WRITTEN FOR emendo's CHANNELS, which is the reason to port rather than wrap.
The library's ENU mode sets a_ref = (0, 0, -1): it models the accelerometer as
reading the GRAVITY vector, pointing down. emendo's channel is specific force,
pointing up at rest (§7.1). Fed unconverted, the library converges to EXACTLY
180 degrees wrong and stays there -- measured, from both a truth and an
identity start, with a flat error curve and a normally collapsing covariance.
Here A_REF is (0, 0, +1) and the channel is passed through untouched.

THE WORLD FRAME IS ENU, NOT MAGNETIC. Unlike Madgwick and Complementary, this
filter takes its magnetic reference as given rather than deriving it from the
measurement, so its world IS emendo's world and no yaw correction follows. That
is a property of the ALGORITHM, not of this file: a Madgwick written here would
still need one.

TWO EXPRESSIONS ARE SPELLED AWKWARDLY ON PURPOSE, both marked below. They make
the port bit-identical rather than merely close, which is what lets the
equivalence test assert array_equal and so catch a transcription slip that a
tolerance would absorb.
"""

# Imports
import numpy as np

from .._configured import ConfiguredEstimator
from .._quaternions import conjugate as _conjugate, to_matrix as _dcm

# Implementation
def _omega(x: np.ndarray) -> np.ndarray:
    """The 4x4 quaternion-product operator for an angular rate."""
    return np.array([
        [  0.0, -x[0], -x[1], -x[2]],
        [ x[0],   0.0,  x[2], -x[1]],
        [ x[1], -x[2],   0.0,  x[0]],
        [ x[2],  x[1], -x[0],   0.0]])


def _skew(x: np.ndarray) -> np.ndarray:
    return np.array([[ 0.0, -x[2],  x[1]],
                     [ x[2],   0.0, -x[0]],
                     [-x[1],  x[0],   0.0]])



def _measurement_jacobian(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    d/dq of R(q)^T v, the predicted body-frame reading of a world vector.

    ONE FUNCTION FOR BOTH REFERENCES. The library writes this 3x4 block out
    twice, once for gravity and once for the field, differing only in which
    three elements of a concatenated vector are indexed. Two copies of the same
    algebra is two places for a transposed sign, and the second copy is the one
    nobody rereads.

    The library also ships a 'refactored' spelling of this that does NOT agree
    with the numerical Jacobian (0.27 absolute, measured against a central
    difference projected orthogonal to q). It is unreachable by default there;
    it is simply absent here.
    """
    qw, qx, qy, qz = q
    v0, v1, v2 = v
    return 2.0*np.array([
        [ v0*qw + v1*qz - v2*qy,  v0*qx + v1*qy + v2*qz, -v0*qy + v1*qx - v2*qw, -v0*qz + v1*qw + v2*qx],
        [-v0*qz + v1*qw + v2*qx,  v0*qy - v1*qx + v2*qw,  v0*qx + v1*qy + v2*qz, -v0*qw - v1*qz + v2*qy],
        [ v0*qy - v1*qx + v2*qw,  v0*qz - v1*qw - v2*qx,  v0*qw + v1*qz - v2*qy,  v0*qx + v1*qy + v2*qz]])


class ExtendedKalman(ConfiguredEstimator):
    """Additive EKF on the quaternion, with accelerometer and magnetometer."""

    #: The source has one reduced update (multi-rate scoring): without the
    #: magnetometer, the 6-axis measurement model, gravity alone. Without the
    #: accelerometer it returns the prior attitude WITHOUT predicting — a
    #: guard, not a predict-only step — and it has no path without the
    #: gyroscope, which drives its prediction.
    SKIPPABLE = frozenset({"mag"})

    A_REF = np.array([0.0, 0.0, 1.0])   # SPECIFIC FORCE at rest. See module docstring.

    def __init__(self, *, magnetic_ref: np.ndarray, var_gyr: float = 0.3**2,
                 var_acc: float = 0.5**2, var_mag: float = 0.8**2):
        """
        The three variances are the source implementation's defaults, kept.

        A benchmark that retunes a filter's defaults reports on emendo's taste
        rather than on the filter, and these are the numbers anyone reproducing
        the result will have installed.
        """
        super().__init__(magnetic_ref = magnetic_ref)
        self._m_ref = self.magnetic_ref/np.linalg.norm(self.magnetic_ref)
        self._var_gyr = float(var_gyr)
        self._noise = np.diag(np.repeat([float(var_acc), float(var_mag)], 3))
        self._q: np.ndarray | None = None
        self._covariance: np.ndarray | None = None

    @property
    def version(self) -> str:
        return "emendo ekf 1 (equivalent to ahrs 0.4.0, asserted in tests)"

    def _on_reset(self) -> None:
        self._q = None
        self._covariance = None

    def _adopt(self, quaternion: np.ndarray) -> None:
        """
        Conjugate into the filter's body->world state, and open the covariance.

        The identity prior is the source implementation's. It matters more than
        it looks: the process noise is small, so the covariance collapses within
        a few hundred samples and the filter stops listening to its
        measurements. A filter seeded wrongly does not recover quickly, which is
        how the 180-degree reference-sign error above stayed invisible to a
        2000-sample probe.
        """
        self._q = _conjugate(quaternion)
        self._covariance = np.identity(4)

    def _step(self, dt: float, accel: np.ndarray, gyro: np.ndarray,
              mag: np.ndarray) -> np.ndarray:
        q = self._q
        if mag is None:                    # the source's 6-axis model
            measured = accel/np.linalg.norm(accel)
            references = (self.A_REF,)
            noise = self._noise[:3, :3]
        else:
            measured = np.r_[accel/np.linalg.norm(accel), mag/np.linalg.norm(mag)]
            references = (self.A_REF, self._m_ref)
            noise = self._noise

        # ── Prediction ────────────────────────────────────────────────────────
        #
        # TWO SPELLINGS OF ONE MATRIX, deliberately. The source scales the
        # OPERATOR for the state and the ARGUMENT for the Jacobian; they are the
        # same matrix and they round differently. Collapsing them to one costs
        # bit-equality and the test notices.
        predicted = (np.identity(4) + 0.5*dt*_omega(gyro)) @ q
        transition = np.identity(4) + _omega(0.5*dt*gyro)
        rate_jacobian = 0.5*dt*np.r_[[-q[1:]], q[0]*np.identity(3) + _skew(q[1:])]
        # The parenthesisation is the source's: `g_noise * W@W.T` binds left to
        # right, so the scalar multiplies W, not the product.
        covariance = (transition @ self._covariance @ transition.T
                      + (self._var_gyr*rate_jacobian) @ rate_jacobian.T)

        # ── Correction ────────────────────────────────────────────────────────
        #
        # The DCM is evaluated on the NORMALIZED prediction while the Jacobian
        # is evaluated on the raw one. That asymmetry is the source's, kept: its
        # Quaternion wrapper normalizes on construction and dhdq does not.
        world_to_body = _dcm(predicted/np.linalg.norm(predicted)).T
        expected = np.concatenate([world_to_body @ reference
                                   for reference in references])
        observation = np.vstack([_measurement_jacobian(predicted, reference)
                                 for reference in references])
        innovation_covariance = observation @ covariance @ observation.T + noise
        gain = covariance @ observation.T @ np.linalg.inv(innovation_covariance)

        self._covariance = (np.identity(4) - gain @ observation) @ covariance
        corrected = predicted + gain @ (measured - expected)
        self._q = corrected/np.linalg.norm(corrected)
        return _conjugate(self._q)