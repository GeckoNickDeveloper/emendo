# emendo/sensors/noises/_brown_noise.py
"""1/f^2 noise. kind = "brown"."""

# Imports
import numpy as np

from ._noise import Noise
from ._noise_config import BrownNoiseConfig

# Implementation
class BrownNoise(Noise[BrownNoiseConfig]):
    """
    Amplitude exponent -1.0, i.e. 1/f^2 in POWER.

    Brownian / random-walk: the integral of white. Named for Brown the botanist
    (Brownian motion), not for the colour — which is why the palette also calls
    this slope "red" in some sources. Same slope, two names.

    Same hard-clamp corner as pink, and MORE acute: the divergence at DC is
    steeper, so the plateau does more work. A brown process without f_low is
    dominated entirely by its lowest bin.

    Rate random walk on a gyro datasheet is this kind.
    """

    _EXPONENT: float = -1.0             # amplitude, not power

    def _shape(self, f: np.ndarray) -> np.ndarray:
        c = self.config
        return (np.maximum(f, c.f_low) / c.f_ref) ** self._EXPONENT