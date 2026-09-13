"""`Generator`: the facade over the three implementation registries (§5.3).

Resolves three selector strings and delegates. Widening the framework means
adding a class and a registry entry.

**The registry is the single source of truth for valid selectors.** Validation
is membership in the map that does the resolution, never a duplicated literal
list — a registry and a validator that can disagree will. The same principle
governs the estimator registry (§12.4) and the capability descriptor (§4.10).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from ._anchor_magnetic_generator import AnchorMagneticGenerator
from ._attitude_generator import AttitudeGenerator
from ._generator_config import GeneratorConfig
from ._generator_data import GeneratorData
from ._kinematic_generator import KinematicGenerator
from ._magnetic_generator import MagneticGenerator
from ._rotation_spline_attitude_generator import RotationSplineAttitudeGenerator
from ._spline_kinematic_generator import SplineKinematicGenerator
from ._velocity_aligned_attitude_generator import VelocityAlignedAttitudeGenerator


class Generator:
    """World-frame state as a rate-free pure map from time (§5.2).

    Holds no grid and no mutable evaluation state. studio constructs one and
    evaluates it against the viewport density, the derivative plots, the live
    constraint tier and the authoritative sweep alike.
    """

    _kinematic_map: dict[str, type[KinematicGenerator]] = {
        "default": SplineKinematicGenerator,
        "spline": SplineKinematicGenerator,
    }
    _attitude_map: dict[str, type[AttitudeGenerator]] = {
        "default": RotationSplineAttitudeGenerator,
        "rotation_spline": RotationSplineAttitudeGenerator,
    }
    _magnetic_map: dict[str, type[MagneticGenerator]] = {
        "default": AnchorMagneticGenerator,
        "anchor": AnchorMagneticGenerator,
    }

    def __init__(self, config: GeneratorConfig) -> None:
        if not isinstance(config, GeneratorConfig):
            raise TypeError(
                f"Generator takes a GeneratorConfig, got {type(config)}"
            )
        self._config = config

        kinematic_class = self._resolve(
            self._kinematic_map, config.kinematic, "kinematic"
        )
        attitude_class = self._resolve(
            self._attitude_map, config.attitude, "attitude"
        )
        magnetic_class = self._resolve(
            self._magnetic_map, config.magnetic, "magnetic"
        )

        # The spline solve happens here, once, and cannot fail on feasibility
        # grounds (§6.3, §9 step 2).
        self._kinematic = kinematic_class(config)
        self._attitude = self._build_attitude(attitude_class)
        self._magnetic = magnetic_class(config)

    def _build_attitude(
        self, attitude_class: type[AttitudeGenerator]
    ) -> AttitudeGenerator:
        """Dispatch on `orientation_mode`, which changes the selector's referent.

        Under `velocity_aligned` the registry entry is not instantiated at all:
        yaw and pitch come from the tangent, so the selector supplies the roll
        interpolant instead (§5.6). Resolving the name against the registry
        still happens either way, so an unknown selector fails identically in
        both modes.
        """
        if self._config.data.is_velocity_aligned:
            return VelocityAlignedAttitudeGenerator(
                self._config, self._kinematic, attitude_class
            )
        return attitude_class(self._config, self._kinematic)

    @staticmethod
    def _resolve(registry: dict[str, type], name: str, label: str) -> type:
        if name not in registry:
            available = ", ".join(sorted(registry))
            raise ValueError(
                f"unknown {label} generator {name!r}; available: {available}"
            )
        return registry[name]

    # -- registry reflection (§4.10) -----------------------------------------

    @classmethod
    def kinematic_names(cls) -> tuple[str, ...]:
        return tuple(sorted(cls._kinematic_map))

    @classmethod
    def attitude_names(cls) -> tuple[str, ...]:
        return tuple(sorted(cls._attitude_map))

    @classmethod
    def magnetic_names(cls) -> tuple[str, ...]:
        return tuple(sorted(cls._magnetic_map))

    @classmethod
    def register_kinematic(
        cls, name: str, implementation: type[KinematicGenerator]
    ) -> None:
        cls._register(cls._kinematic_map, name, implementation, KinematicGenerator)

    @classmethod
    def register_attitude(
        cls, name: str, implementation: type[AttitudeGenerator]
    ) -> None:
        cls._register(cls._attitude_map, name, implementation, AttitudeGenerator)

    @classmethod
    def register_magnetic(
        cls, name: str, implementation: type[MagneticGenerator]
    ) -> None:
        cls._register(cls._magnetic_map, name, implementation, MagneticGenerator)

    @staticmethod
    def _register(
        registry: dict[str, type], name: str, implementation: type, base: type
    ) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("selector name must be a non-empty string")
        if not (isinstance(implementation, type) and issubclass(implementation, base)):
            raise TypeError(f"{implementation!r} is not a {base.__name__} subclass")
        registry[name] = implementation

    # -- identity -------------------------------------------------------------

    @property
    def config(self) -> GeneratorConfig:
        return self._config

    @property
    def data(self) -> GeneratorData:
        return self._config.data

    @property
    def anchor(self) -> tuple[float, float, float]:
        return self._config.data.anchor

    @property
    def duration(self) -> float:
        """Derived, never stored (§5.1)."""
        return self._config.data.duration

    @property
    def domain(self) -> tuple[float, float]:
        return self._config.data.domain

    # -- sub-generators, for §5.2.1's structural consumers --------------------

    @property
    def kinematic(self) -> KinematicGenerator:
        return self._kinematic

    @property
    def attitude(self) -> AttitudeGenerator:
        return self._attitude

    @property
    def magnetic(self) -> MagneticGenerator:
        return self._magnetic

    # -- evaluation -----------------------------------------------------------

    def position(self, t: Any) -> np.ndarray:
        """ENU position, metres."""
        return self._kinematic.position(t)

    def velocity(self, t: Any) -> np.ndarray:
        """ENU velocity, m/s."""
        return self._kinematic.velocity(t)

    def acceleration(self, t: Any) -> np.ndarray:
        """ENU kinematic acceleration, m/s^2. Gravity-free."""
        return self._kinematic.acceleration(t)

    def jerk(self, t: Any) -> np.ndarray:
        """ENU jerk, m/s^3."""
        return self._kinematic.jerk(t)

    def rotation(self, t: Any) -> Rotation:
        """Body -> world rotation (§5.5)."""
        return self._attitude.rotation(t)

    def angular_rate(self, t: Any) -> np.ndarray:
        """Angular velocity in world frame, rad/s (§7.1 rotates it into body)."""
        return self._attitude.angular_rate(t)

    def field(self, positions: np.ndarray) -> np.ndarray:
        """ENU magnetic field at the given positions, in `field_units`."""
        return self._magnetic.field(positions)

    @property
    def field_units(self) -> str:
        return self._magnetic.units

    # -- metadata -------------------------------------------------------------

    def describe(self) -> dict:
        """Resolved generation settings, for §13.2's mandatory metadata."""
        settings: dict[str, Any] = {
            "selectors": {
                "kinematic": self._config.kinematic,
                "attitude": self._config.attitude,
                "magnetic": self._config.magnetic,
            },
            "orientation_mode": self._config.data.orientation_mode,
            "duration": self.duration,
        }
        for key, generator in (
            ("kinematic_model", self._kinematic),
            ("attitude_model", self._attitude),
            ("magnetic_model", self._magnetic),
        ):
            describe = getattr(generator, "describe", None)
            if callable(describe):
                settings[key] = describe()
        return settings