"""Accelerometer declaration."""

# Imports
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..constants import physical, ranges
from ..errors import ConfigurationError
from ._sensor_config import SensorConfig

# Implementation
@dataclass(frozen = True, kw_only = True, eq = False)
class AccelerometerConfig(SensorConfig):
    """
    Measures SPECIFIC FORCE in m/s^2, body frame.

    Not acceleration. At rest it reads +g along whichever body axis points up,
    because it measures the normal force holding it there. That inversion is
    applied once, in GroundTruth.evaluate (§7.1).
    """

    CHANNEL: ClassVar[str] = "accelerometer"

    #: Constant per-axis offset, m/s^2. The dominant error term for an
    #: accelerometer and the one an estimator spends most of its effort on.
    bias: np.ndarray | None = None         # (3,)

    def __post_init__(self):
        super().__post_init__()

        if self.bias is not None:
            if self.bias.shape != (3,):
                raise ConfigurationError(
                    f"accelerometer bias must be (3,); got {self.bias.shape}",
                    loc = ("bias",)
                )
            low, high = ranges.SensorRanges.BIAS["accelerometer"]
            if not np.all((low <= self.bias) & (self.bias <= high)):
                raise ConfigurationError(
                    f"accelerometer bias {self.bias} outside [{low}, {high}]",
                    loc = ("bias",)
                )

        # A saturation limit below one g means a level, motionless body already
        # clips. Legal — a scenario may deliberately probe an estimator past an
        # instrument's envelope — but almost always a units mistake (16 entered
        # as g rather than as m/s^2 reads 1.63 g).
        #
        # Threshold is Gravity.NOMINAL, not the anchor-dependent value: this is
        # a coarse sanity flag, and the same profile must not be judged
        # differently at different latitudes (§8.5).
        if self.saturation is not None and self.saturation < physical.Gravity.NOMINAL:
            raise ConfigurationError(
                f"accelerometer saturation {self.saturation} m/s^2 is below one "
                f"g ({physical.Gravity.NOMINAL}), so a stationary level body "
                f"already clips. If you meant g, multiply by "
                f"{physical.Gravity.NOMINAL}.", loc = ("saturation",)
            )