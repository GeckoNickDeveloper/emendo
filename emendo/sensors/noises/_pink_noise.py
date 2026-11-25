# emendo/sensors/noises/_pink_noise.py
"""1/f noise. kind = "pink"."""

# Imports
import numpy as np

from ._noise import Noise
from ._noise_config import PinkNoiseConfig

# Implementation
class PinkNoise(Noise[PinkNoiseConfig]):
    """
    Amplitude exponent -0.5, i.e. 1/f in POWER.

    conventions.Spectral.SHAPING declares that exponents apply to the AMPLITUDE
    spectrum. Pink is -1.0 in power and -0.5 in amplitude; confusing the two is
    a factor-of-two error that produces plausible-looking noise with the wrong
    slope — the most common bug in colored-noise code, and invisible without a
    PSD test.

    THE CORNER IS A HARD CLAMP:

        multiplier(f) = (max(f, f_low) / f_ref) ** -0.5

    Piecewise-linear in log-log: flat below f_low, straight slope above. Real
    1/f has a soft knee; this is the textbook idealization, and it is the
    approximation being made. One expression, invisible to the config and to
    profile.json, so sharpening it later moves no schema.

    The clamp is NOT cosmetic. Without it a 1/f process diverges at DC and the
    synthesized variance depends on RECORD LENGTH rather than declared density
    — exactly the non-portability the density parameterization exists to
    prevent. A profile would mean something different at every n.

    This is the kind that matters most for AHRS benchmarking: bias instability
    and slow drift are why estimators diverge, and a corpus with only white
    noise cannot discriminate a good filter from a bad one.
    """

    _EXPONENT: float = -0.5             # amplitude, not power

    def _shape(self, f: np.ndarray) -> np.ndarray:
        c = self.config
        return (np.maximum(f, c.f_low) / c.f_ref) ** self._EXPONENT