"""Gyroscope declaration."""

# Imports
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..constants import ranges
from ..errors import ConfigurationError
from ._sensor_config import SensorConfig

# Implementation
@dataclass(frozen = True, kw_only = True, eq = False)
class GyroscopeConfig(SensorConfig):
    """
    Measures ANGULAR RATE in rad/s, body frame.

    Authored in rad/s, not deg/s, matching conventions.Angles.INTERNAL. A
    datasheet quoting 2000 deg/s is 34.9 rad/s; SensorRanges.SATURATION's
    ceiling of 100 rad/s is set to admit that comfortably.
    """

    CHANNEL: ClassVar[str] = "gyroscope"

    #: Constant per-axis offset, rad/s. The error term that dominates attitude
    #: drift, because it integrates directly into heading.
    bias: np.ndarray | None = None         # (3,)

    def __post_init__(self):
        super().__post_init__()

        if self.bias is not None:
            if self.bias.shape != (3,):
                raise ConfigurationError(
                    f"gyroscope bias must be (3,); got {self.bias.shape}"
                )
            low, high = ranges.SensorRanges.BIAS["gyroscope"]
            if not np.all((low <= self.bias) & (self.bias <= high)):
                raise ConfigurationError(
                    f"gyroscope bias {self.bias} outside [{low}, {high}]"
                )