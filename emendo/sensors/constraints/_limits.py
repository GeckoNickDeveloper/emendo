"""
Declared constraint thresholds (§4.2, §6.2).

BESIDE GeneratorConfig, NOT INSIDE IT (§6.1). A Scenario holds both, and they
are siblings: the generator produces a trajectory, and these say what would make
that trajectory unacceptable. Putting limits inside the generator config would
let a generator consult its own constraints, which is the coupling §7.3's
parallel-consumer arrangement exists to prevent.

EVERY THRESHOLD IS OPTIONAL. A scenario constraining only volume declares only
zone; the rest are None and are not checked. Requiring all six would force an
author to invent numbers they do not care about, and an invented number is worse
than an absent one — it produces a verdict nobody meant.
"""

# Imports
from dataclasses import dataclass

from ...constants import enumerations, physical, ranges
from ...errors import ConfigurationError
from ._zone import Zone

# Implementation
@dataclass(frozen = True, kw_only = True, eq = False)
class Limits:
    max_velocity: float | None = None              # m/s
    max_acceleration: float | None = None          # m/s^2, kinematic
    max_lateral_acceleration: float | None = None  # m/s^2, perpendicular to v
    max_jerk: float | None = None                  # m/s^3
    max_angular_rate: float | None = None          # rad/s — see note
    zone: Zone | None = None
    enforce: str = "warn"                          # enumerations.Enforcement

    #: max_angular_rate is DECLARED but NOT CHECKED in v1 (see
    #: Violation.RATE). Angular rate comes from the attitude generator, which
    #: has no §5.2.1 structural interface, so it cannot be evaluated exactly
    #: the way the other five are. The field stays because scenario.json
    #: declares it and removing it would be a schema change.

    def __post_init__(self):
        for value, bounds, name in (
            (self.max_velocity, ranges.LimitRanges.VELOCITY, "max_velocity"),
            (self.max_acceleration, ranges.LimitRanges.ACCELERATION,
             "max_acceleration"),
            (self.max_lateral_acceleration, ranges.LimitRanges.LATERAL,
             "max_lateral_acceleration"),
            (self.max_jerk, ranges.LimitRanges.JERK, "max_jerk"),
            (self.max_angular_rate, ranges.LimitRanges.ANGULAR_RATE,
             "max_angular_rate"),
        ):
            if value is None:
                continue
            low, high = bounds
            if not (low <= value <= high):
                raise ConfigurationError(
                    f"{name} {value} outside [{low}, {high}]"
                )

        if self.enforce not in enumerations.Enforcement.ACTIONS:
            raise ConfigurationError(
                f"enforce {self.enforce!r} not in "
                f"{enumerations.Enforcement.ACTIONS}"
            )

    @property
    def degenerate(self) -> tuple[str, ...]:
        """
        Thresholds that are legal but almost certainly not what the author
        meant (§6.4).

        REPORTED, NOT RAISED. A max_acceleration below one g means a body in
        free fall already violates — which a scenario probing an estimator past
        its envelope may genuinely want. §6.3 also forbids construction failing
        on feasibility grounds, and this is a feasibility judgement.

        Threshold is Gravity.NOMINAL rather than the anchor value: this is a
        coarse sanity flag, and the same scenario must not be judged differently
        at different latitudes.
        """
        findings = []
        if (self.max_acceleration is not None
                and self.max_acceleration < physical.Gravity.NOMINAL):
            findings.append(
                f"max_acceleration {self.max_acceleration} is below one g "
                f"({physical.Gravity.NOMINAL}); a body in free fall already "
                f"violates it"
            )
        return tuple(findings)