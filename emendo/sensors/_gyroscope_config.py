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

    #: C7. Deterministic per-axis drift of the bias, rad/s per second, from
    #: the start of the run: b(t) = bias + bias_drift * t.
    bias_drift: np.ndarray | None = None   # (3,)

    #: C7. Per-axis ceiling on |b(t)|, rad/s: the drift stops growing there.
    #: Only meaningful with bias_drift, and never below the constant bias.
    bias_limit: float | None = None

    def __post_init__(self):
        super().__post_init__()

        if self.bias is not None:
            if self.bias.shape != (3,):
                raise ConfigurationError(
                    f"gyroscope bias must be (3,); got {self.bias.shape}",
                    loc = ("bias",)
                )
            low, high = ranges.SensorRanges.BIAS["gyroscope"]
            if not np.all((low <= self.bias) & (self.bias <= high)):
                raise ConfigurationError(
                    f"gyroscope bias {self.bias} outside [{low}, {high}]",
                    loc = ("bias",)
                )


        if self.bias_drift is not None:
            if self.bias_drift.shape != (3,):
                raise ConfigurationError(
                    f"gyroscope bias_drift must be (3,); got "
                    f"{self.bias_drift.shape}", loc = ("bias_drift",)
                )
            low, high = ranges.SensorRanges.GYRO_BIAS_DRIFT
            if not np.all((low <= self.bias_drift) & (self.bias_drift <= high)):
                raise ConfigurationError(
                    f"gyroscope bias_drift {self.bias_drift} outside "
                    f"[{low}, {high}] rad/s^2", loc = ("bias_drift",)
                )

        if self.bias_limit is not None:
            low, high = ranges.SensorRanges.GYRO_BIAS_LIMIT
            if not (low <= self.bias_limit <= high):
                raise ConfigurationError(
                    f"gyroscope bias_limit {self.bias_limit} outside "
                    f"[{low}, {high}] rad/s", loc = ("bias_limit",)
                )
            if self.bias_drift is None:
                raise ConfigurationError(
                    "gyroscope declares bias_limit without bias_drift; a "
                    "constant bias has nothing to limit", loc = ("bias_limit",)
                )
            if self.bias is not None and np.any(np.abs(self.bias) > self.bias_limit):
                raise ConfigurationError(
                    f"gyroscope bias {self.bias} exceeds bias_limit "
                    f"{self.bias_limit}; the limit would rewrite the bias at t=0",
                    loc = ("bias_limit",)
                )

    def bias_at(self, t: np.ndarray) -> np.ndarray | None:
        """
        (M,3) bias on the grid t, or None when there is none to add.

        bias + bias_drift * t, clamped per axis at +/- bias_limit. Without a
        drift it is the constant bias, broadcast; without either, None, so the
        stage returns its input untouched (§8.4.3).
        """
        if self.bias_drift is None:
            return None if self.bias is None else np.broadcast_to(
                self.bias, (np.size(t), 3))
        base = np.zeros(3) if self.bias is None else self.bias
        value = base + np.multiply.outer(np.asarray(t, dtype = float),
                                         self.bias_drift)
        if self.bias_limit is not None:
            value = np.clip(value, -self.bias_limit, self.bias_limit)
        return value