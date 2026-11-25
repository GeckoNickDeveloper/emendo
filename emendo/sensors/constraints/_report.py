"""
The constraint verdict (§6.5).

THREE KINDS OF NUMBER, and the distinction is the whole point:

    peaks, spans, extent, violated   EXACT. From segment_poly root-finding.
                                     Grid-free — identical at every tier.
    counts                           GRID-BOUND. From the flag array.
    grid_rate, tier                  what produced the counts.


ONE EXCEPTION: RATE (C12). Its verdict, peak and spans come from the sampled
angular rate (Violation.sampled()), so they are GRID-BOUND too: a rate spike
between two samples is invisible to them, and they differ between tiers. A
span is [first, last] flagged sample of each run, so an isolated sample is a
span of zero length.
    
`violated` can name a constraint whose count is ZERO: the peak fell between
samples. Not an inconsistency to reconcile — the exact half says WHETHER and
HOW LONG, the sampled half says which samples, and a peak nobody sampled is
still a peak.

WHY tier AND grid_rate ARE RECORDED (§6.6). A violation count is meaningless
without the grid that produced it. A coarse live check and a fine authoritative
check legitimately report different counts for the same trajectory; the tier and
rate make that interpretable rather than contradictory. The exact half is
identical in both, which is what makes the authoritative tier authoritative.
"""

# Imports
from dataclasses import dataclass

import numpy as np

from ...constants import enumerations
from ...errors import ConfigurationError
from ._flags import Violation

# Implementation
@dataclass(frozen = True, kw_only = True, eq = False)
class ConstraintReport:
    """eq = False: holds ndarrays in `extent`. An output, never a cache key."""

    tier: str                                    # enumerations.Tiers.LEVELS
    grid_rate: float                             # Hz the counts came from

    exceeded: Violation                          # EXACT verdict
    peaks: dict[str, float]                      # EXACT maxima, limits' units
                                                 #   (rate: rad/s; volume: m)
    spans: dict[str, list[tuple[float, float]]]  # EXACT violation intervals, s
    extent: tuple[np.ndarray, np.ndarray]        # EXACT per-axis position range

    counts: dict[str, int]                       # GRID-BOUND sample counts
    total_samples: int

    degenerate: tuple[str, ...] = ()             # §6.4 non-fatal findings

    def __post_init__(self):
        if self.tier not in enumerations.Tiers.LEVELS:
            raise ConfigurationError(
                f"tier {self.tier!r} not in {enumerations.Tiers.LEVELS}"
            )

    @property
    def violated(self) -> bool:
        """
        True when any limit was exceeded, EXACTLY.

        Reads the exact verdict, never the counts — a trajectory whose peak fell
        between samples is still a violating trajectory.

        NOT a decision about what to DO. Limits.enforce decides that (§6.9):
        "warn" records and proceeds, "reject" invalidates the run.
        """
        return self.exceeded != Violation.NONE

    @property
    def names(self) -> tuple[str, ...]:
        """Names of the exceeded constraints, in bit order."""
        return tuple(v.name.lower() for v in Violation.checked()
                     if self.exceeded & v)

    @property
    def duration_violating(self) -> dict[str, float]:
        """
        Seconds spent violating each constraint, from the exact spans.

        More useful than a count for judging severity: a trajectory clipping a
        limit for 3 ms is a different thing from one exceeding it for 4 s, and
        the sample count conflates them at any given grid density.
        """
        return {name: sum(end - start for start, end in intervals)
                for name, intervals in self.spans.items()}

    def to_dict(self) -> dict:
        """
        JSON-serializable form, for §13.2's metadata and §10.4's report.

        Arrays become lists, numpy scalars become Python numbers, the IntFlag
        becomes an int. json encodes none of those, and a report that fails to
        serialize at the end of a long run is a poor way to find out.
        """
        low, high = self.extent
        return {
            "tier": self.tier,
            "grid_rate": float(self.grid_rate),
            "violated": self.violated,
            "names": list(self.names),
            "exceeded_mask": int(self.exceeded),
            "peaks": {k: float(v) for k, v in self.peaks.items()},
            "spans": {k: [[float(a), float(b)] for a, b in v]
                      for k, v in self.spans.items()},
            "duration_violating": {k: float(v)
                                   for k, v in self.duration_violating.items()},
            "extent": {"low": [float(v) for v in low],
                       "high": [float(v) for v in high]},
            "counts": {k: int(v) for k, v in self.counts.items()},
            "total_samples": int(self.total_samples),
            "degenerate": list(self.degenerate),
        }