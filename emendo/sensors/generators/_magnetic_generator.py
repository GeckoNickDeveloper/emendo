"""`MagneticGenerator`: the ambient field in world frame.

Takes positions rather than times, so a future spatial model (§15's
`regular-grid` selector) is a different implementation rather than a different
interface.

**It takes no dependency on limits.** A field model built over the configured
zone would let a constraint determine the physics, so changing a limit would
change the generated field (§5.8). The import graph forbids it (§2.1).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ._constants import FIELD_UNITS
from ._generator_config import GeneratorConfig
from ._generator_data import GeneratorData


class MagneticGenerator(ABC):
    """Ambient magnetic field, ENU, in `units`."""

    def __init__(self, config: GeneratorConfig) -> None:
        self._config = config
        self._data: GeneratorData = config.data

    @property
    def config(self) -> GeneratorConfig:
        return self._config

    @property
    def units(self) -> str:
        """Stated once here and carried into the metadata (§5.7)."""
        return FIELD_UNITS

    def field(self, positions: np.ndarray) -> np.ndarray:
        """ENU field at each position. Shape (N, 3)."""
        points = np.asarray(positions, dtype=np.float64)
        if points.ndim == 1:
            points = points.reshape(1, -1)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(
                f"positions must have shape (N, 3), got {points.shape}"
            )
        if not np.all(np.isfinite(points)):
            raise ValueError("positions contain non-finite values")
        return self._field(points)

    @abstractmethod
    def _field(self, positions: np.ndarray) -> np.ndarray: ...

    @property
    @abstractmethod
    def anchor_field(self) -> np.ndarray:
        """The ENU field vector at the anchor. Recorded in metadata (§13.2)."""

    @abstractmethod
    def describe(self) -> dict:
        """Model provenance for the output metadata."""