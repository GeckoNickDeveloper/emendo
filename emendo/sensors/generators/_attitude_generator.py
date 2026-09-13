"""`AttitudeGenerator`: orientation and angular rate as a pure map from time.

**Frame contract, load-bearing.** `angular_rate(t)` returns the angular velocity
expressed in the **world frame (ENU)**, the vector ``w`` satisfying
``dR/dt = [w]x R`` for the body->world rotation ``R``. §7.1 then obtains the
body-frame rate with a single ``rot.apply(..., inverse=True)``, and that is the
only rotation applied to this channel anywhere in the codebase.

This matters because `scipy.spatial.transform.RotationSpline` returns its
angular rate in the **body** frame, verified empirically, not documented. An
implementation wrapping it must therefore convert to the declared contract at
its own boundary — see `_rotation_spline_attitude_generator`. Reading scipy's
output as world-frame is exactly the defect class §7.1 exists to eliminate.

**Rotation direction.** `rotation(t)` maps **body -> world** (§5.5). Mapping a
world vector into body frame requires ``apply(v, inverse=True)``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

import numpy as np
from scipy.spatial.transform import Rotation

from ._generator_config import GeneratorConfig
from ._generator_data import GeneratorData, Timeline
from ._kinematic_generator import KinematicGenerator

#: A roll interpolant: ``(t, order) -> ndarray`` of shape (N,), degrees per
#: second^order. Used only under `velocity_aligned` (§5.6).
RollInterpolant = Callable[[np.ndarray, int], np.ndarray]


class AttitudeGenerator(ABC):
    """Body->world orientation over time.

    Receives the kinematic generator because under `velocity_aligned` attitude
    is kinematics-dependent: the tangent comes from the position interpolant
    (§5.6). Implementations serving `independent` ignore it.
    """

    def __init__(
        self, config: GeneratorConfig, kinematic: KinematicGenerator
    ) -> None:
        self._config = config
        self._data: GeneratorData = config.data
        self._kinematic = kinematic

    # -- identity -------------------------------------------------------------

    @property
    def config(self) -> GeneratorConfig:
        return self._config

    @property
    def domain(self) -> tuple[float, float]:
        timeline = self._data.active_attitude_timeline
        return (timeline.start, timeline.end)

    @property
    def duration(self) -> float:
        start, end = self.domain
        return end - start

    # -- sampled --------------------------------------------------------------

    def rotation(self, t: Any) -> Rotation:
        """Body -> world rotation at the given times."""
        return self._rotation(self.check_times(t))

    def angular_rate(self, t: Any) -> np.ndarray:
        """Angular velocity in **world frame** (ENU), rad/s. Shape (N, 3)."""
        return self._angular_rate(self.check_times(t))

    # -- hooks ----------------------------------------------------------------

    @abstractmethod
    def _rotation(self, t: np.ndarray) -> Rotation: ...

    @abstractmethod
    def _angular_rate(self, t: np.ndarray) -> np.ndarray: ...

    # -- roll referent (§5.6) -------------------------------------------------

    @classmethod
    def roll_interpolant(
        cls, timeline: Timeline, config: GeneratorConfig
    ) -> RollInterpolant:
        """Build the scalar roll interpolant of this implementation's family.

        Under `velocity_aligned` the attitude selector changes referent: yaw and
        pitch are derived from the velocity tangent, so the selector no longer
        chooses a rotation interpolant but the *roll* one (§5.6). Otherwise a
        user selects a rotation spline and observes no effect.

        Not abstract, because the velocity-aligned generator is itself an
        `AttitudeGenerator` and is never a roll source.
        """
        raise NotImplementedError(
            f"{cls.__name__} cannot serve as a roll interpolant; it is not "
            "usable as the attitude selector under orientation_mode "
            "'velocity_aligned'"
        )

    # -- shared -------------------------------------------------------------

    def check_times(self, t: Any) -> np.ndarray:
        """Same coercion and bound rule as the kinematic half (§5.2)."""
        return self._kinematic.check_times(t)