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
        Soft iron. Hard iron follows, from the scenario.

        SOFT IRON is ferrous material that redirects the ambient field before
        the sensor sees it — a 3x3 matrix turning the sphere of readings a
        rotating body would trace into an ellipsoid.

        HARD IRON is a magnetised object near the sensor, adding a body-frame
        vector that offsets the ellipsoid from the origin. It is authored in
        the scenario as a timeline (ruling) and arrives as Device.measure's
        `offset`, added right after this hook: S·B + h(t). Reversing the order
        would apply the soft-iron matrix to the magnet's own field as well,
        which is not what happens — the magnet is between the distortion and
        the sensor.

        Together these are exactly what a magnetometer calibration routine
        estimates, which is why a corpus needs both to test one.
        """
        if self.config.soft_iron is not None:
            x = x @ self.config.soft_iron.T
        return x

    def _apply_nonlinear(self, x: np.ndarray) -> np.ndarray:
        return self._quantise(x)