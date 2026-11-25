"""
Private filters for the harness tests (v1.3.0). Never exported: emendo ships
no filter, and these are instruments, not algorithms.

    GyroIntegrator   integrates the gyroscope, nothing else. Warm-started from
                     the truth on a noiseless constant-rate run, it reproduces
                     quat_ref to floating-point tolerance, which checks grid
                     alignment end to end.
    Refuser          needs every channel at every sample and has no warm
                     start: refused under "skip" and under Warm.
    Recorder         answers identity and remembers everything it was handed.
    Claimant         answers a fixed attitude and claims a bias and a
                     covariance, so the optional metrics have something to read.
"""

import numpy as np

from emendo.ahrs import BaseEstimator

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _product(p, q):
    pw, px, py, pz = p
    qw, qx, qy, qz = q
    return np.array([pw*qw - px*qx - py*qy - pz*qz,
                     pw*qx + px*qw + py*qz - pz*qy,
                     pw*qy - px*qz + py*qw + pz*qx,
                     pw*qz + px*qy - py*qx + pz*qw])


class GyroIntegrator(BaseEstimator):
    """q_wb ← exp(ω dt)⁻¹ ⊗ q_wb: the body turns by ω dt in its own frame."""
    name = "integrator"
    version = "test"
    USES = frozenset({"gyro"})
    WARM_START = True

    def __init__(self, *, name = None):
        super().__init__(name = name)
        self.q = IDENTITY.copy()

    @property
    def params(self):
        return {}

    def start_cold(self, env, t, accel, gyro, mag):
        self.q = IDENTITY.copy()
        return self.q

    def start_warm(self, env, q0):
        self.q = np.array(q0, dtype = float)

    def update(self, dt, accel, gyro, mag):
        angle = np.linalg.norm(gyro) * dt
        axis = gyro / np.linalg.norm(gyro) if angle > 0 else np.zeros(3)
        step = np.array([np.cos(angle / 2), *(-np.sin(angle / 2) * axis)])
        self.q = _product(step, self.q)
        return self.q


class Refuser(BaseEstimator):
    name = "refuser"
    version = "test"
    USES = frozenset({"accel", "gyro", "mag"})

    @property
    def params(self):
        return {}

    def start_cold(self, env, t, accel, gyro, mag):
        return IDENTITY

    def update(self, dt, accel, gyro, mag):
        return IDENTITY


class Recorder(BaseEstimator):
    """Remembers every call. USES and SKIPPABLE are set per instance's class."""
    name = "recorder"
    version = "test"
    USES = frozenset({"accel", "gyro", "mag"})
    SKIPPABLE = frozenset({"accel", "gyro", "mag"})
    WARM_START = True

    def __init__(self, *, name = None, answer = IDENTITY):
        super().__init__(name = name)
        self.answer = answer
        self.calls = []

    @property
    def params(self):
        return {"answer": list(map(float, np.asarray(self.answer).ravel()))}

    def start_cold(self, env, t, accel, gyro, mag):
        self.calls = [("cold", env, t, accel, gyro, mag)]
        return self.answer

    def start_warm(self, env, q0):
        self.calls = [("warm", env, q0)]

    def update(self, dt, accel, gyro, mag):
        self.calls.append(("update", dt, accel, gyro, mag))
        return self.answer


class Claimant(Recorder):
    """A Recorder that also claims a bias and a covariance."""
    name = "claimant"

    def __init__(self, *, bias = (0.0, 0.0, 0.0), covariance = np.eye(3) * 1e-2,
                 frame = "world", **kwargs):
        super().__init__(**kwargs)
        self._bias = np.asarray(bias, dtype = float)
        self._covariance = np.asarray(covariance, dtype = float)
        self.COVARIANCE_FRAME = frame

    def bias(self):
        return self._bias

    def covariance(self):
        return self._covariance