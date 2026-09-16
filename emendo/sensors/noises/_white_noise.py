"""Flat spectrum. kind = "white"."""

# Imports
import numpy as np

from ._noise import Noise
from ._noise_config import WhiteNoiseConfig

# Implementation
class WhiteNoise(Noise[WhiteNoiseConfig]):
    """
    Amplitude exponent 0. The reference case.

    No corner and no f_ref: a flat density is the same at every frequency, so
    there is nothing for a reference point to disambiguate. WhiteNoiseConfig
    carries neither field for that reason, and this is the only kind where
    _target_sigma is the exact answer rather than a per-kind baseline —
    _shape is identically 1.0, so the series carries precisely
    density * sqrt(f_os / 2).

    Angle random walk (gyro) and velocity random walk (accelerometer) are this
    kind; the names refer to what the INTEGRATED signal does, not to the noise
    itself, which is a common source of confusion when reading datasheets
    against §8.4.1.
    """

    def _shape(self, f: np.ndarray) -> np.ndarray:
        return np.ones_like(f)