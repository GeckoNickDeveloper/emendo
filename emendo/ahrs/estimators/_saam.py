# emendo/ahrs/estimators/_saam.py
"""
Super-fast Attitude from Accelerometer and Magnetometer (§12.3).

A FAITHFUL PORT of ahrs 0.4.0's SAAM. Algebraic, closed-form, one sample in and
one attitude out, so unlike the other four this restructuring is trivial: the
source's `estimate` already takes a single sample.

NO GYROSCOPE AND NO STATE. dt and gyro are accepted and ignored, because §12.1
fixes the signature; there is nothing to integrate. reset() has nothing to
clear, so order-independence here is STRUCTURAL rather than maintained, and the
shared seed is discarded — this estimator cannot be warm-started because it
has nowhere to put a prior.

That also makes it the complement of a gyroscope-and-magnetometer method rather
than a competitor to it: the two use disjoint sensor sets, and a corpus
containing both brackets the problem from either side.

THREE CONVENTIONS, ALL DIFFERENT FROM THE OTHER FOUR, all measured:

  (1) IT WANTS THE GRAVITY VECTOR, not specific force. The (az - 1) factor in
      eq. 16 is written for an accelerometer reading -1 at rest. Fed emendo's
      channel unchanged, az = +1 at LEVEL attitude and the whole quaternion
      collapses to zero before normalization -- |q| = 0.000e+00, measured,
      divided by itself, NaN, no exception. The most ordinary attitude there
      is. Negating moves the singularity to inverted flight, where it belongs.

  (2) ITS WORLD IS MAGNETIC NED. Madgwick's is magnetic NWU and Mahony's is
      magnetic ENU. Three frames, four filters, nothing written down anywhere.

  (3) ITS QUATERNION IS ALREADY world->body. Every other filter in that library
      is body->world. This is the one place where conjugating -- the thing the
      other four all need -- would be the bug.

ONE DELIBERATE DIVERGENCE: the inverted-body singularity raises instead of
returning NaN. A NaN attitude does not stop a run; it flows into the metrics
and produces a report.
"""

# Imports
import numpy as np

from .._configured import ConfiguredEstimator
from .._quaternions import from_matrix, to_matrix

# Implementation
class SAAM(ConfiguredEstimator):
    """Closed-form attitude from two vector observations."""

    #: Below this, eq. 16's construction has collapsed and the direction of
    #: what remains is rounding error rather than attitude. Measured: 1.3e-2 at
    #: one degree from inverted, 0.0 at inverted.
    _MINIMUM_NORM = 1e-6

    def __init__(self, *, magnetic_ref: np.ndarray):
        super().__init__(magnetic_ref = magnetic_ref)
        self._correction = self.magnetic_world(frame = "ned")

    @property
    def version(self) -> str:
        return "emendo saam 1 (equivalent to ahrs 0.4.0, asserted in tests)"

    #: Memoryless and algebraic (multi-rate scoring): it never reads the
    #: gyroscope, so a missing gyroscope sample changes nothing. It needs both
    #: vectors at every instant; there is no update without either.
    SKIPPABLE = frozenset({"gyro"})

    def _adopt(self, quaternion: np.ndarray) -> None:
        """Nothing to seed: this estimator holds no state."""

    def _step(self, dt: float, accel: np.ndarray, gyro: np.ndarray,
              mag: np.ndarray) -> np.ndarray:
        ax, ay, az = -accel/np.linalg.norm(accel)       # gravity, not specific force
        mx, my, mz = mag/np.linalg.norm(mag)
        mD = ax*mx + ay*my + az*mz                      # (eq. 12)
        if not abs(mD) < 1.0:
            raise ValueError(
                "accelerometer and magnetometer samples are parallel, so they "
                "fix no attitude."
            )
        mN = np.sqrt(1-mD**2)
        qw = ax*my - ay*(mN+mx)                         # (eq. 16)
        qx = (az-1)*(mN+mx) + ax*(mD-mz)
        qy = (az-1)*my + ay*(mD-mz)
        qz = az*mD - ax*mN-mz
        q = np.array([-qw, qx, qy, qz])                 # (eq. 18)
        norm = np.linalg.norm(q)
        if not norm > self._MINIMUM_NORM:
            raise ValueError(
                f"the algebraic construction is singular at this attitude "
                f"(|q| = {norm:.3e} before normalization). It degenerates with "
                f"the body inverted; nothing here can be recovered from this "
                f"sample."
            )
        return self._emit(q/norm)

    def _emit(self, q: np.ndarray) -> np.ndarray:
        """NO CONJUGATION: this one is already world->body."""
        return from_matrix(to_matrix(q) @ self._correction.T)