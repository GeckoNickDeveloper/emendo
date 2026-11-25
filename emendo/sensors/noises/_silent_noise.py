"""No noise process. kind = "silent"."""

# Imports
import numpy as np

from ._noise import Noise
from ._noise_config import SilentNoiseConfig

# Implementation
class SilentNoise(Noise[SilentNoiseConfig]):
    """
    Exact zeros. The one kind that is not a spectrum.

    OVERRIDES generate ENTIRELY and DOES NOT TOUCH THE RNG. That property is
    load-bearing for §13.6's ideal profile: an ideal run must consume no random
    stream, so its output is independent of the seed. A zero-density white
    process would consume one and would not be.

    It also means SilentNoise never reaches _target_sigma, which is why
    SilentNoiseConfig having no `density` field is safe.
    """

    def _shape(self, f: np.ndarray) -> np.ndarray:
        """
        Never called — generate is overridden and does not transform anything.
        Raising rather than returning zeros keeps the failure loud if a future
        refactor routes this kind through the base transform, where it would
        silently consume rng draws.
        """
        raise NotImplementedError(
            "SilentNoise does not use the spectral transform; generate is "
            "overridden. Reaching _shape means the base path was taken, which "
            "would consume rng draws an ideal profile must not consume."
        )

    def generate(self, n: int, f_os: float, rng) -> np.ndarray:
        return np.zeros(max(n, 0), dtype = float)