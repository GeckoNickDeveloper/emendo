"""`KinematicGenerator`: the sampled and structural halves of §5.2.1.

A generator has no sampling rate. It is an interface for obtaining state at
arbitrary times and the caller owns the grid (§5.2). The only bound it enforces
is the knot span, because evaluating a high-order polynomial outside it
diverges rapidly.

Evaluation alone is an insufficient interface: §6.4 requires exact extrema by
root-finding on the derivative polynomials per segment, which is not a sampled
query. Without the structural half, `constraints/` would have to reach into a
scipy `BSpline` directly — welding it to one implementation — or fall back to
dense sampling, which §6.4 rejects.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from ._constants import TIME_EPSILON
from ._generator_config import GeneratorConfig
from ._generator_data import GeneratorData

#: Derivative orders the sampled half names explicitly.
POSITION, VELOCITY, ACCELERATION, JERK = 0, 1, 2, 3


class KinematicGenerator(ABC):
    """World-frame (ENU) translational state as a pure map from time.

    Subclasses implement `_evaluate`, `breakpoints` and `segment_poly`. The base
    class owns the domain check for the same reason §8.2's `Device` owns its
    pipeline ordering: if each subclass validated its own bounds, one of them
    would eventually not.
    """

    def __init__(self, config: GeneratorConfig) -> None:
        self._config = config
        self._data: GeneratorData = config.data
        self._timeline = config.data.position

    # -- identity -------------------------------------------------------------

    @property
    def config(self) -> GeneratorConfig:
        return self._config

    @property
    def domain(self) -> tuple[float, float]:
        """The knot span. Evaluation outside it is rejected (§5.2)."""
        return (self._timeline.start, self._timeline.end)

    @property
    def duration(self) -> float:
        return self._timeline.end - self._timeline.start

    # -- sampled half ---------------------------------------------------------

    def position(self, t: Any) -> np.ndarray:
        """ENU position, metres. Shape (N, 3)."""
        return self.evaluate(t, POSITION)

    def velocity(self, t: Any) -> np.ndarray:
        """ENU velocity, m/s. Shape (N, 3)."""
        return self.evaluate(t, VELOCITY)

    def acceleration(self, t: Any) -> np.ndarray:
        """ENU kinematic acceleration, m/s^2 — gravity-free (§7.1)."""
        return self.evaluate(t, ACCELERATION)

    def jerk(self, t: Any) -> np.ndarray:
        """ENU jerk, m/s^3. Shape (N, 3)."""
        return self.evaluate(t, JERK)

    def evaluate(self, t: Any, order: int = POSITION) -> np.ndarray:
        """Derivative of the trajectory of the given order at the given times."""
        if order < 0:
            raise ValueError(f"derivative order must be non-negative, got {order}")
        times = self.check_times(t)
        return self._evaluate(times, order)

    # -- structural half (§5.2.1) ---------------------------------------------

    @abstractmethod
    def breakpoints(self) -> np.ndarray:
        """Segment boundaries, ascending, spanning `domain`. Shape (S + 1,)."""

    @abstractmethod
    def segment_poly(self, index: int, order: int = POSITION) -> np.ndarray:
        """Polynomial coefficients of one segment's derivative of `order`.

        Returns shape ``(degree + 1, 3)`` in **descending powers** of the local
        variable ``s = t - breakpoints()[index]``, one column per ENU axis, so a
        caller root-finds with `numpy.polynomial` or `numpy.roots` directly.
        """

    @property
    def segment_count(self) -> int:
        return int(self.breakpoints().size - 1)

    # -- hooks ----------------------------------------------------------------

    @abstractmethod
    def _evaluate(self, t: np.ndarray, order: int) -> np.ndarray:
        """Evaluate on times already validated against `domain`."""

    # -- shared -------------------------------------------------------------

    def check_times(self, t: Any) -> np.ndarray:
        """Coerce to a 1-D float array and reject anything outside the span."""
        times = np.asarray(t, dtype=np.float64)
        if times.ndim == 0:
            times = times.reshape(1)
        if times.ndim != 1:
            raise ValueError(f"t must be 1-D, got shape {times.shape}")
        if times.size == 0:
            raise ValueError("t must contain at least one time")
        if not np.all(np.isfinite(times)):
            raise ValueError("t contains non-finite values")

        start, end = self.domain
        if times.min() < start - TIME_EPSILON or times.max() > end + TIME_EPSILON:
            raise ValueError(
                f"t spans [{times.min()}, {times.max()}], outside the knot span "
                f"[{start}, {end}]; extrapolating a high-order polynomial "
                "diverges rapidly and is rejected (§5.2)"
            )
        return np.clip(times, start, end)