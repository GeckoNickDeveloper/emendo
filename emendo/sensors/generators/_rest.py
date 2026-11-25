"""
Rest phases (C5): the body held still before and after the authored motion.

OUTSIDE THE TIMELINES. The position and attitude timelines describe motion and
nothing else; a rest is a stretch of seconds in which the first (before) or the
last (after) authored pose is HELD. Both interpolants are global, so a rest
faked with repeated keyframes rings: 0.5 s spacing still accelerates at about
0.09 g inside the "rest". Held segments are exactly still by construction.

THE JUNCTION IS SMOOTH because only generators that stop at their ends may be
combined with a rest (SUPPORTS_REST): quintic position, whose clamped ends zero
velocity and acceleration, and clamped_spline attitude, whose ends zero the
angular rate. Jerk still steps at the junction; that is reported, not refused.

The instruments are unaffected: a device adds its noise over the whole grid,
rests included.
"""

# Imports
import math
from dataclasses import dataclass

from ...constants import ranges
from ...errors import ConfigurationError

# Implementation
@dataclass(frozen = True, kw_only = True, eq = False)
class Rest:
    """Seconds held at the first pose (before) and at the last (after)."""
    before: float = 0.0
    after: float = 0.0

    def __post_init__(self):
        low, high = ranges.TimelineRanges.REST
        for name, value in (("before", self.before), ("after", self.after)):
            if not (math.isfinite(value) and low <= value <= high):
                raise ConfigurationError(
                    f"rest.{name} {value} outside [{low}, {high}] s"
                )

    @property
    def declared(self) -> bool:
        """Whether there is any rest at all. Both zero is the same as none."""
        return self.before > 0.0 or self.after > 0.0