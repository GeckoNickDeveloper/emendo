"""Magnetometer transfer function."""

# Imports
import numpy as np

from .._magnetometer_config import MagnetometerConfig
from ._device import Device

# Implementation
class Magnetometer(Device[MagnetometerConfig]):
    """
    Magnetic flux density, microtesla, body frame.

    The only device with a MULTIPLICATIVE distortion, which is why its
    _apply_offsets is not a copy of the other two.
    """

    def _apply_offsets(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        """
        Soft iron THEN hard iron. The order follows the physics.

        SOFT IRON is ferrous material that redirects the ambient field before
        the sensor sees it — a 3x3 matrix turning the sphere of readings a
        rotating body would trace into an ellipsoid.

        HARD IRON is a permanently magnetised object mounted alongside, adding
        a constant body-frame vector — offsetting that ellipsoid from the
        origin.

        So the ambient field is distorted first, and the local magnet's
        contribution is added to the result. Reversing them would apply the
        soft-iron matrix to the magnet's own field as well, which is not what
        happens: the magnet is between the distortion and the sensor.

        Together these are exactly what a magnetometer calibration routine
        estimates, which is why a corpus needs both to test one.
        """
        if self.config.soft_iron is not None:
            x = x @ self.config.soft_iron.T
        if self.config.hard_iron is not None:
            x = x + self.config.hard_iron
        return x

    def _apply_nonlinear(self, x: np.ndarray) -> np.ndarray:
        return self._quantise(x)