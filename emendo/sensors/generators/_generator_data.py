"""Authored keyframe data: `Timeline` and `GeneratorData` (§4.4).

Position and attitude carry their own timestamp arrays and need not share knots.
One generic `Timeline` rather than three specific classes: the expected value
shape is a construction argument, so shape validation happens in one
`__post_init__` instead of three near-identical ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ._constants import (
    ANCHOR_LATITUDE_RANGE,
    ANCHOR_LONGITUDE_RANGE,
    ORIENTATION_MODES,
)


def _frozen_array(values: Any, name: str) -> np.ndarray:
    """Return a read-only float64 copy.

    §2.8 freezes configs for provenance. A frozen dataclass holding a writable
    ndarray is frozen in name only: the field cannot be rebound but its contents
    can be edited in place after the object has been hashed into output
    metadata, which is precisely the drift §2.8 exists to prevent.
    """
    array = np.array(values, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    array.setflags(write=False)
    return array


@dataclass(frozen=True, eq=False)
class Timeline:
    """Sparse authored samples of one channel.

    `values` has shape ``(K,) + value_shape``; `t` is strictly increasing.

    `eq=False` because the dataclass-generated `__eq__` would return an array
    and the generated `__hash__` would raise on an ndarray field. Both are
    implemented explicitly below so §2.8's value semantics survive.
    """

    t: np.ndarray
    values: np.ndarray
    value_shape: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "value_shape", tuple(self.value_shape))
        object.__setattr__(self, "t", _frozen_array(self.t, "Timeline.t"))
        object.__setattr__(
            self, "values", _frozen_array(self.values, "Timeline.values")
        )

        if self.t.ndim != 1:
            raise ValueError(f"Timeline.t must be 1-D, got shape {self.t.shape}")
        if self.t.size < 2:
            raise ValueError(
                f"Timeline needs at least 2 keyframes, got {self.t.size}"
            )
        if not np.all(np.diff(self.t) > 0.0):
            raise ValueError("Timeline.t must be strictly increasing")

        expected = (self.t.size,) + self.value_shape
        if self.values.shape != expected:
            raise ValueError(
                f"Timeline.values must have shape {expected} for "
                f"{self.t.size} keyframes, got {self.values.shape}"
            )

    # -- construction helpers -------------------------------------------------

    @classmethod
    def scalar(cls, t: Any, values: Any) -> "Timeline":
        """A one-column timeline, e.g. roll (§4.2)."""
        return cls(t=t, values=values, value_shape=())

    @classmethod
    def vector(cls, t: Any, values: Any, size: int = 3) -> "Timeline":
        """A `size`-column timeline, e.g. position or attitude."""
        return cls(t=t, values=values, value_shape=(size,))

    # -- derived --------------------------------------------------------------

    @property
    def start(self) -> float:
        return float(self.t[0])

    @property
    def end(self) -> float:
        return float(self.t[-1])

    @property
    def count(self) -> int:
        return int(self.t.size)

    # -- value semantics ------------------------------------------------------

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Timeline):
            return NotImplemented
        return (
            self.value_shape == other.value_shape
            and np.array_equal(self.t, other.t)
            and np.array_equal(self.values, other.values)
        )

    def __hash__(self) -> int:
        return hash(
            (
                self.value_shape,
                self.t.shape,
                self.t.tobytes(),
                self.values.shape,
                self.values.tobytes(),
            )
        )

    def __repr__(self) -> str:
        return (
            f"Timeline(count={self.count}, value_shape={self.value_shape}, "
            f"span=[{self.start}, {self.end}])"
        )


#: The value shape each role must declare. Checked in `GeneratorData`, so a
#: serializer that builds a roll timeline with three columns fails at
#: construction rather than producing a silently transposed attitude.
ROLE_VALUE_SHAPES: dict[str, tuple[int, ...]] = {
    "position": (3,),
    "roll": (),
    "attitude": (3,),
}


@dataclass(frozen=True)
class GeneratorData:
    """Everything authored about the situation (§4.4).

    Both attitude timelines live here permanently regardless of
    `orientation_mode`: the mode selects which is read, so toggling never
    destroys authored data (§5.6).
    """

    anchor: tuple[float, float, float]
    date: float
    position: Timeline
    roll: Timeline
    attitude: Timeline
    orientation_mode: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "anchor", tuple(float(v) for v in self.anchor))
        object.__setattr__(self, "date", float(self.date))

        if len(self.anchor) != 3:
            raise ValueError(
                f"anchor must be (lat, lon, alt), got {len(self.anchor)} values"
            )
        latitude, longitude, altitude = self.anchor
        lat_low, lat_high = ANCHOR_LATITUDE_RANGE
        lon_low, lon_high = ANCHOR_LONGITUDE_RANGE
        if not lat_low <= latitude <= lat_high:
            raise ValueError(
                f"anchor latitude {latitude} outside [{lat_low}, {lat_high}]"
            )
        if not lon_low <= longitude <= lon_high:
            raise ValueError(
                f"anchor longitude {longitude} outside [{lon_low}, {lon_high}]"
            )
        if not np.isfinite(altitude):
            raise ValueError("anchor altitude must be finite")
        if not np.isfinite(self.date):
            raise ValueError("date must be finite")

        if self.orientation_mode not in ORIENTATION_MODES:
            raise ValueError(
                f"unknown orientation_mode {self.orientation_mode!r}; "
                f"expected one of {ORIENTATION_MODES}"
            )

        for role, expected in ROLE_VALUE_SHAPES.items():
            timeline = getattr(self, role)
            if not isinstance(timeline, Timeline):
                raise TypeError(f"{role} must be a Timeline, got {type(timeline)}")
            if timeline.value_shape != expected:
                raise ValueError(
                    f"{role} timeline must declare value_shape {expected}, "
                    f"got {timeline.value_shape}"
                )

        self._validate_spans()

    def _validate_spans(self) -> None:
        """All three timelines must cover the same closed interval, opening at 0.

        §4.4 frees the timelines from sharing *knots*; it does not free them from
        sharing a *span*. §5.1 derives `duration` as the max of the end times
        while §5.2 rejects evaluation outside a generator's own knot span, so
        timelines ending at different times make the last samples of the run
        unanswerable for one channel. Requiring a common span keeps both rules
        true at once and costs an author nothing, since the endpoints are two
        numbers per file.

        Opening at zero follows from §5.1's grid, `linspace(0, T, N)`: a timeline
        starting later is outside the knot span at t = 0 by construction.
        """
        timelines = {role: getattr(self, role) for role in ROLE_VALUE_SHAPES}

        for role, timeline in timelines.items():
            if timeline.start != 0.0:
                raise ValueError(
                    f"{role} timeline must start at t = 0, got {timeline.start}"
                )

        ends = {role: timeline.end for role, timeline in timelines.items()}
        if len(set(ends.values())) != 1:
            detail = ", ".join(f"{role}={end}" for role, end in ends.items())
            raise ValueError(
                "all timelines must end at the same time; got " + detail
            )

    @property
    def duration(self) -> float:
        """Derived, never stored (§5.1)."""
        return max(self.position.end, self.attitude.end)

    @property
    def domain(self) -> tuple[float, float]:
        return (0.0, self.duration)

    @property
    def is_velocity_aligned(self) -> bool:
        from ._constants import ORIENTATION_MODE_VELOCITY_ALIGNED

        return self.orientation_mode == ORIENTATION_MODE_VELOCITY_ALIGNED

    @property
    def active_attitude_timeline(self) -> Timeline:
        """The timeline the mode actually reads (§5.6)."""
        return self.roll if self.is_velocity_aligned else self.attitude