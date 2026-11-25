"""Accelerometer transfer function."""

# Imports
import numpy as np

from .._accelerometer_config import AccelerometerConfig
from ._device import Device

# Implementation
class Accelerometer(Device[AccelerometerConfig]):
    """
    Specific force, m/s^2, body frame.

    Reads what a real accelerometer reads: the NORMAL FORCE holding it up, not
    the gravitational pull. At rest it sees +g along whichever body axis points
    up. That inversion happened in GroundTruth (§7.1); by the time the ideal
    channel arrives here it is already specific force, and this class does not
    know or care about gravity.
    """

    def _apply_offsets(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        """
        Constant per-axis bias.

        The dominant accelerometer error and the one an estimator spends most of
        its effort on: a static bias is indistinguishable from a small tilt,
        which is why an accelerometer-only attitude solution never converges
        past its own bias.

        Scale-factor error and axis misalignment belong here too when added —
        both linear, both a config field plus a line, no new stage.
        """
        if self.config.bias is None:
            return x
        return x + self.config.bias

    def _apply_nonlinear(self, x: np.ndarray) -> np.ndarray:
        return self._quantise(x)