"""Gyroscope transfer function."""

# Imports
import numpy as np

from .._gyroscope_config import GyroscopeConfig
from ._device import Device

# Implementation
class Gyroscope(Device[GyroscopeConfig]):
    """
    Angular rate, rad/s, body frame.

    Structurally identical to the accelerometer — same hooks, same bias model.
    They are separate classes because they are separate channels with separate
    units and separate ranges, and because §8.6 lets them decimate differently.
    """

    def _apply_offsets(self, x: np.ndarray) -> np.ndarray:
        """
        Constant per-axis bias.

        The error term that dominates ATTITUDE DRIFT, because it integrates
        directly into heading: a bias of 0.01 rad/s accumulates 34 degrees over
        a minute. Estimating and removing it is most of what an AHRS filter
        does, which makes it the single most important term in the corpus.
        """
        if self.config.bias is None:
            return x
        return x + self.config.bias

    def _apply_nonlinear(self, x: np.ndarray) -> np.ndarray:
        return self._quantise(x)