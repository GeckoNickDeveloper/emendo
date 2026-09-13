"""`GeneratorConfig`: authored data plus the settings that render it (§4.2).

`Limits` sits beside this in the `Scenario` (§4.5), never inside it: §6.1 makes
generator agnosticism structural, and the import graph enforces it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ._constants import (
    DEFAULT_SPLINE_ORDER,
    ENDPOINT_CONDITIONS,
    SUPPORTED_SPLINE_ORDERS,
)
from ._generator_data import GeneratorData

DEFAULT_SELECTOR = "default"


@dataclass(frozen=True)
class EndpointConditions:
    """Per-endpoint spline boundary condition (§5.4).

    Configurable rather than hardcoded: forcing zero velocity *and* zero
    acceleration at both ends makes §13.1's constant-velocity straight line
    unconstructible, because the spline is then obliged to ease in and out and
    specific force is never exactly -g in the middle.
    """

    start: str = ENDPOINT_CONDITIONS[0]
    end: str = ENDPOINT_CONDITIONS[0]

    def __post_init__(self) -> None:
        for label, value in (("start", self.start), ("end", self.end)):
            if value not in ENDPOINT_CONDITIONS:
                raise ValueError(
                    f"unknown endpoint condition {value!r} for {label}; "
                    f"expected one of {ENDPOINT_CONDITIONS}"
                )

    def as_tuple(self) -> tuple[str, str]:
        return (self.start, self.end)


@dataclass(frozen=True)
class GeneratorConfig:
    """What `Generator` consumes. Carries no identity and no limits (§3.5)."""

    data: GeneratorData
    kinematic: str = DEFAULT_SELECTOR
    attitude: str = DEFAULT_SELECTOR
    magnetic: str = DEFAULT_SELECTOR
    spline_order: int = DEFAULT_SPLINE_ORDER
    endpoint_conditions: EndpointConditions = field(
        default_factory=EndpointConditions
    )

    def __post_init__(self) -> None:
        if not isinstance(self.data, GeneratorData):
            raise TypeError(
                f"config.data must be a GeneratorData, got {type(self.data)}"
            )

        for label in ("kinematic", "attitude", "magnetic"):
            value = getattr(self, label)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{label} selector must be a non-empty string")

        # Selector *names* are resolved against the registries by `Generator`
        # and are deliberately not checked here: §5.3 forbids validating a name
        # against any list that is not the thing doing the resolution, and a
        # config that duplicated the registry would be exactly that list.

        if self.spline_order not in SUPPORTED_SPLINE_ORDERS:
            raise ValueError(
                f"spline_order {self.spline_order} not supported; "
                f"expected one of {SUPPORTED_SPLINE_ORDERS}"
            )

        if not isinstance(self.endpoint_conditions, EndpointConditions):
            raise TypeError(
                "endpoint_conditions must be an EndpointConditions, got "
                f"{type(self.endpoint_conditions)}"
            )

    @property
    def duration(self) -> float:
        return self.data.duration

    @property
    def domain(self) -> tuple[float, float]:
        return self.data.domain