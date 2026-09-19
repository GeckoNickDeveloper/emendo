"""Magnetometer declaration."""

# Imports
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..constants import ranges
from ..errors import ConfigurationError
from ._sensor_config import SensorConfig

# Implementation
@dataclass(frozen = True, kw_only = True, eq = False)
class MagnetometerConfig(SensorConfig):
    """
    Measures MAGNETIC FLUX DENSITY in microtesla, body frame.

    TWO DISTORTIONS, both linear, both applied in _apply_offsets:

    HARD IRON is an additive offset — a permanently magnetised object mounted
    with the sensor, adding a constant body-frame vector.

    SOFT IRON is a multiplicative 3x3 — ferrous material that redirects the
    ambient field, turning a sphere of readings into an ellipsoid. Applied
    before hard iron, matching the physics: the field is distorted, then the
    local magnet's contribution is added.

    Together they are what magnetometer calibration routines estimate, which is
    why a corpus needs both to be a meaningful test of one.
    """

    CHANNEL: ClassVar[str] = "magnetometer"

    hard_iron: np.ndarray | None = None    # (3,) uT, additive
    soft_iron: np.ndarray | None = None    # (3,3) dimensionless, multiplicative

    def __post_init__(self):
        super().__post_init__()

        if self.hard_iron is not None:
            if self.hard_iron.shape != (3,):
                raise ConfigurationError(
                    f"hard_iron must be (3,); got {self.hard_iron.shape}"
                )
            low, high = ranges.SensorRanges.HARD_IRON
            if not np.all((low <= self.hard_iron) & (self.hard_iron <= high)):
                raise ConfigurationError(
                    f"hard_iron {self.hard_iron} outside [{low}, {high}] uT"
                )

        if self.soft_iron is not None:
            if self.soft_iron.shape != (3, 3):
                raise ConfigurationError(
                    f"soft_iron must be (3,3); got {self.soft_iron.shape}"
                )
            low, high = ranges.SensorRanges.SOFT_IRON_ELEMENT
            if not np.all((low <= self.soft_iron) & (self.soft_iron <= high)):
                raise ConfigurationError(
                    f"soft_iron entries outside [{low}, {high}]"
                )
            # A singular soft-iron matrix collapses the field onto a plane or a
            # line, which is not a distortion any physical arrangement produces
            # and which no calibration could invert.
            if abs(float(np.linalg.det(self.soft_iron))) < 1e-9:
                raise ConfigurationError(
                    "soft_iron is singular; a physical soft-iron distortion is "
                    "always invertible"
                )