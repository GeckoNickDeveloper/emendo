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

    SOFT IRON is a multiplicative 3x3 — ferrous material that redirects the
    ambient field, turning a sphere of readings into an ellipsoid.

    HARD IRON IS NOT HERE (ruling). It is the scenario's: a body-frame
    timeline (AuthoredData.hard_iron), because a magnet that moves or switches
    is part of what happened, not of what the instrument is. The magnetometer
    still adds it after soft iron, so the reading is S·B + h(t).
    """

    CHANNEL: ClassVar[str] = "magnetometer"

    soft_iron: np.ndarray | None = None    # (3,3) dimensionless, multiplicative

    def __post_init__(self):
        super().__post_init__()

        if self.soft_iron is not None:
            if self.soft_iron.shape != (3, 3):
                raise ConfigurationError(
                    f"soft_iron must be (3,3); got {self.soft_iron.shape}",
                    loc = ("soft_iron",)
                )
            low, high = ranges.SensorRanges.SOFT_IRON_ELEMENT
            if not np.all((low <= self.soft_iron) & (self.soft_iron <= high)):
                raise ConfigurationError(
                    f"soft_iron entries outside [{low}, {high}]",
                    loc = ("soft_iron",)
                )
            # A singular soft-iron matrix collapses the field onto a plane or a
            # line, which is not a distortion any physical arrangement produces
            # and which no calibration could invert.
            if abs(float(np.linalg.det(self.soft_iron))) < 1e-9:
                raise ConfigurationError(
                    "soft_iron is singular; a physical soft-iron distortion is "
                    "always invertible", loc = ("soft_iron",)
                )