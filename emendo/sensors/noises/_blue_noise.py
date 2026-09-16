# emendo/sensors/noises/_blue_noise.py
"""f noise. kind = "blue"."""

# Imports
import numpy as np

from ._noise import Noise
from ._noise_config import BlueNoiseConfig

# Implementation
class BlueNoise(Noise[BlueNoiseConfig]):
    """
    Amplitude exponent +0.5, i.e. f in POWER.

    Rising density, so the divergence is at the TOP of the band and f_high is a
    ROLLOFF corner rather than a plateau:

        multiplier(f) = (min(f, f_high) / f_ref) ** +0.5

    The ceiling matters more here than the floor does for pink. Most of a blue
    process's power sits exactly where the §8.3 anti-alias filter removes it, so
    a blue process with f_high above the output Nyquist is legal but largely
    wasted — worth knowing when authoring, not worth forbidding, since the
    oversampled band is where it is injected.

    Rare in real IMUs. Present because §13's benchmark corpus treats noise kind
    as a treatment dimension, and a complete palette makes "this estimator is
    sensitive to high-frequency content" a testable claim rather than an
    untested assumption.
    """

    _EXPONENT: float = +0.5             # amplitude, not power

    def _shape(self, f: np.ndarray) -> np.ndarray:
        c = self.config
        return (np.minimum(f, c.f_high) / c.f_ref) ** self._EXPONENT