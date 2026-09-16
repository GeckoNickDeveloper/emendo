# emendo/sensors/noises/_violet_noise.py
"""f^2 noise. kind = "violet"."""

# Imports
import numpy as np

from ._noise import Noise
from ._noise_config import VioletNoiseConfig

# Implementation
class VioletNoise(Noise[VioletNoiseConfig]):
    """
    Amplitude exponent +1.0, i.e. f^2 in POWER.

    The differentiated counterpart of white, as brown is the integrated one.
    Steepest rise in the palette, and the same f_high rolloff reasoning as blue
    applies more strongly.

    Physically this is what quantisation and differentiation artefacts look
    like, so it is the kind most likely to appear in a sensor whose driver
    differentiates a position measurement to report rate.
    """

    _EXPONENT: float = +1.0             # amplitude, not power

    def _shape(self, f: np.ndarray) -> np.ndarray:
        c = self.config
        return (np.minimum(f, c.f_high) / c.f_ref) ** self._EXPONENT