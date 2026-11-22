"""
Authored trajectory data — what a human wrote, before any generation.

THE DISTINCTION THAT NAMES THIS FILE (§0.4): AuthoredData is INPUT. It is
keyframes and an anchor, not a trajectory. The trajectory is what a Generator
produces from it, and the rename from GeneratorData exists because the old name
suggested this was the generator's output.

NO DURATION FIELD (§5.1). Duration is DERIVED from the keyframe times. Storing
it would be a second source of truth that a serializer would have to reconcile
against the data it describes.

THE SERIALIZER OWNS TYPE CONVERSION. These are frozen dataclasses, so
__post_init__ cannot coerce a list into an ndarray without object.__setattr__,
and a validator that quietly rewrites its input is worse than one that rejects
it. ScenarioSerializer.from_dict builds real ndarrays; __post_init__ only
checks.

§16.6 IS OPEN HERE. Both classes are frozen with eq defaulting to True and both
hold ndarrays, so `==` raises ValueError rather than comparing. §2.8's stated
rationale for frozen is PROVENANCE, and this is the object whose provenance
matters most — keyframes_hash (§4.7) is computed from it, and studio caches on
it. Resolving §16.6 changes the decorator on both classes. Left as-is rather
than pre-empting the ruling.
"""

# Imports
from dataclasses import dataclass
import hashlib

import numpy as np

from ...constants import physical, ranges
from ...errors import ConfigurationError
from ._dipole import Dipole
from ._rest import Rest

# Implementation
@dataclass(frozen = True, kw_only = True, eq = False)
class Timeline:
    """
    A time series of authored values.

    STRUCTURE ONLY. This class validates that it is a well-formed timeline. It
    cannot validate that it has ENOUGH keyframes, because "enough" depends on
    the spline order and the resolved generator, neither of which is visible
    here — that check lives in GeneratorConfig.__post_init__ (§5.4).

    value_shape is a construction argument rather than an inference, so a
    (K,3) array of positions and a (K,3) array of Euler angles are distinguished
    by declaration and a transposed array is caught rather than accepted.
    """
    t: np.ndarray                      # (K,), strictly increasing, t[0] == 0.0
    values: np.ndarray                 # (K, *value_shape)
    value_shape: tuple[int, ...] = ()  # expected trailing shape

    def __post_init__(self):
        if self.t.ndim != 1:
            raise ConfigurationError(
                f"Timeline.t must be 1-D; got shape {self.t.shape}"
            )

        n = self.t.size
        low, high = ranges.TimelineRanges.KEYFRAME_COUNT
        if not (low <= n <= high):
            raise ConfigurationError(
                f"Timeline has {n} keyframes; permitted range is [{low}, {high}]"
            )

        if self.values.shape[0] != n:
            raise ConfigurationError(
                f"Timeline has {n} times but {self.values.shape[0]} values"
            )

        if self.values.shape[1:] != self.value_shape:
            raise ConfigurationError(
                f"Timeline values have trailing shape {self.values.shape[1:]}; "
                f"expected {self.value_shape}. A transposed array is the usual "
                f"cause."
            )

        # t[0] == 0.0 exactly.
        #
        # GroundTruth evaluates on linspace(0, duration, N), so a timeline
        # starting at 5.0 would make the first five seconds EXTRAPOLATION —
        # silently, and with whatever the spline does past its domain.
        # Requiring a zero start makes the authored domain and the evaluation
        # domain agree by construction.
        #
        # [v1 RESTRICTION] Deliberately stricter than necessary. A future
        # version may allow an offset start by shifting the evaluation grid to
        # match; that is a GroundTruth change, not a Timeline one.
        if self.t[0] != 0.0:
            raise ConfigurationError(
                f"Timeline must start at t=0.0; got {self.t[0]}"
            )

        # Strictly increasing, with a floor on spacing.
        #
        # Two failures in one check. Non-monotonic times are meaningless. Times
        # that merely ROUND to equal produce a zero-width spline segment, which
        # is a division by zero somewhere inside scipy rather than a legible
        # error here.
        gaps = np.diff(self.t)
        if gaps.size and gaps.min() < ranges.TimelineRanges.MIN_KEYFRAME_SPACING:
            bad = int(np.argmin(gaps))
            raise ConfigurationError(
                f"Timeline times must be strictly increasing with spacing >= "
                f"{ranges.TimelineRanges.MIN_KEYFRAME_SPACING}; "
                f"t[{bad}]={self.t[bad]} and t[{bad + 1}]={self.t[bad + 1]}"
            )

        if not np.all(np.isfinite(self.t)):
            raise ConfigurationError("Timeline.t contains NaN or inf")
        if not np.all(np.isfinite(self.values)):
            raise ConfigurationError("Timeline.values contains NaN or inf")


@dataclass(frozen = True, kw_only = True, eq = False)
class AuthoredData:
    """
    The complete authored input to generation.

    PURELY WHAT THE AUTHOR WROTE. No field here says how the data should be
    READ — every interpretation decision lives in GeneratorConfig, which is what
    resolves the generators that do the reading. That split is the reason for
    §0.4's rename: this is input, not the generator's view of it.

    TWO INDEPENDENT GRIDS, ONE SHARED ENDPOINT. position.t and attitude.t need
    not agree in count or spacing — translation and rotation are authored at
    whatever density each needs — but [v1] they must end at the same time. That
    removes extrapolation entirely: every evaluation point falls inside both
    splines' domains. The restriction is relaxable later without breaking any
    file that satisfies it.

    ONE ATTITUDE TIMELINE, READ BY WHICHEVER GENERATOR RESOLVES (§5.6). attitude
    carries (roll, pitch, yaw) in degrees. How much of it is used depends on
    GeneratorConfig.attitude:
        "spline"            all three columns, as authored
        "velocity_aligned"  ONLY column 0 (roll); pitch and yaw are ignored,
                            because heading and pitch come from the velocity
                            direction
    Unused columns are not an error. An author may leave them at zero or leave
    earlier values in place; the generator simply does not read them.

    [DEFERRED] Nothing currently DECLARES which columns a selector reads, so
    studio cannot grey out the unused ones — it would have to hardcode the rule,
    which is the second source of truth §4.1 exists to prevent. Resolution is an
    AUTHORED_COLUMNS class attribute on AttitudeGenerator, reflected through
    Capabilities alongside SUPPORTED_ORDERS. One attribute plus one Capabilities
    field; deferred until studio is built.

    There is no separate `roll` timeline and no `orientation_mode` field. One
    array with a selector-dependent reading is fewer fields, fewer grids to keep
    aligned, and one less way for two sources of the same quantity to disagree —
    the removed orientation_mode could contradict GeneratorConfig.attitude, and
    the contradictory combination was representable.

    [SPEC DIVERGENCE] §4.4 lists both `roll: Timeline` and
    `orientation_mode: str`. Both removed here. §5.6's "mode" language should
    become a description of generator behaviour rather than of a separate field.
    Record in v1.2.
    """
    anchor: tuple[float, float, float]     # lat deg, lon deg, alt m
    date: float                            # decimal year
    position: Timeline                     # values (K,3) ENU metres
    attitude: Timeline                     # values (M,3) rpy degrees


    #: Body-frame hard iron, uT, read LINEARLY between keyframes; optional.
    #:
    #: IN THE SCENARIO, NOT THE PROFILE (ruling). A magnet that moves, switches
    #: or is added mid-flight is part of what HAPPENED, not of what the
    #: instrument is. Same rules as the other two timelines: starts at 0,
    #: ends at the duration, at least two keyframes. No generator reads it;
    #: GroundTruth samples it and the magnetometer adds it after soft iron.
    hard_iron: Timeline | None = None      # values (H,3) uT, body

    #: World magnetic disturbances: the anchor field plus every ENABLED dipole
    #: is the field at a position (ruling). Empty means none, and a scenario
    #: without dipoles is what it was before they existed.
    dipoles: tuple[Dipole, ...] = ()

    #: Seconds held still before and after the motion (C5). Outside the
    #: timelines: they still describe the motion alone, from 0 to its end.
    rest: Rest = Rest()
    
    def __post_init__(self):
        # ── Anchor ────────────────────────────────────────────────────────────
        #
        # Bounds from AnchorRanges, never literals (§2.7). The anchor fixes BOTH
        # gravity (§5.7) and the magnetic field (§5.8) for the whole scenario,
        # so an out-of-range value is not a cosmetic problem — it is the input
        # to two physical models that have their own validity domains.
        lat, lon, alt = self.anchor
        for value, bounds, name in (
            (lat, ranges.AnchorRanges.LATITUDE,  "latitude"),
            (lon, ranges.AnchorRanges.LONGITUDE, "longitude"),
            (alt, ranges.AnchorRanges.ALTITUDE,  "altitude"),
        ):
            low, high = bounds
            if not (low <= value <= high):
                raise ConfigurationError(
                    f"anchor {name} {value} outside [{low}, {high}]"
                )

        # ── Date ──────────────────────────────────────────────────────────────
        #
        # Window comes from physical.Magnetic, NOT from AnchorRanges, because it
        # tracks the installed WMM rather than a bound we choose. A date passing
        # here and then rejected inside pygeomag surfaces deep in the generator,
        # which is why physical.py treats a pygeomag version bump as requiring
        # re-verification.
        start, end = physical.Magnetic.EPOCH_WINDOW
        if not (start <= self.date < end):
            raise ConfigurationError(
                f"date {self.date} outside the {physical.Magnetic.MODEL} epoch "
                f"[{start}, {end}). The magnetic field cannot be evaluated "
                f"outside the installed model's window."
            )

        # ── Timeline shapes ───────────────────────────────────────────────────
        #
        # Timeline.__post_init__ has already checked each against its OWN
        # declared value_shape. This checks that the declarations are the ones
        # this class requires — a position Timeline built with value_shape=()
        # is internally consistent and useless here.
        if self.position.value_shape != (3,):
            raise ConfigurationError(
                f"position Timeline must declare value_shape=(3,); "
                f"got {self.position.value_shape}"
            )
        if self.attitude.value_shape != (3,):
            raise ConfigurationError(
                f"attitude Timeline must declare value_shape=(3,) for "
                f"(roll, pitch, yaw); got {self.attitude.value_shape}"
            )

        # ── Coincident end times ──────────────────────────────────────────────
        #
        # [v1 RESTRICTION] The two grids stay INDEPENDENT in density but must
        # END together.
        #
        # Without this, duration = max means the shorter timeline is
        # EXTRAPOLATED over the remainder. That is well defined but it is not
        # something the author wrote: the values come from the interpolant's
        # choice past its last knot, which differs between a cubic and a
        # quintic. A scenario relying on it would give two different answers
        # under §13.1's cubic-vs-quintic comparison for reasons unrelated to the
        # comparison.
        #
        # EXACT equality, unlike the spacing check above. Both values are
        # authored rather than computed, so a mismatch is a typo, not float
        # drift; a tolerance would admit 10.0 vs 10.0000001 and reintroduce a
        # sliver of extrapolation for no benefit.
        #
        # Relaxing this later is backward-compatible — every file that passes
        # today still passes.
        if self.position.t[-1] != self.attitude.t[-1]:
            raise ConfigurationError(
                f"position and attitude timelines must end at the same time; "
                f"position ends at {self.position.t[-1]}, attitude at "
                f"{self.attitude.t[-1]}. Keyframe DENSITY may differ freely — "
                f"only the end time is constrained."
            )

        # ── Hard iron ─────────────────────────────────────────────────────────
        #
        # Optional. When present it obeys the same end-time rule as the other
        # two — exactly, for the same reason — so it covers the whole run and
        # is never extrapolated.
        if self.hard_iron is not None:
            if self.hard_iron.value_shape != (3,):
                raise ConfigurationError(
                    f"hard_iron Timeline must declare value_shape=(3,); "
                    f"got {self.hard_iron.value_shape}"
                )
            if self.hard_iron.t[-1] != self.position.t[-1]:
                raise ConfigurationError(
                    f"hard_iron timeline must end with the others; it ends at "
                    f"{self.hard_iron.t[-1]}, position at {self.position.t[-1]}"
                )
            low, high = ranges.TimelineRanges.HARD_IRON
            values = self.hard_iron.values
            if not np.all((low <= values) & (values <= high)):
                raise ConfigurationError(
                    f"hard_iron values outside [{low}, {high}] uT"
                )
            
        # ── Dipoles ───────────────────────────────────────────────────────────
        if not isinstance(self.dipoles, tuple) or not all(
                isinstance(dipole, Dipole) for dipole in self.dipoles):
            raise ConfigurationError("dipoles must be a tuple of Dipole",
                                     loc = ("dipoles",))
        if len(self.dipoles) > ranges.DipoleRanges.MAX_COUNT:
            raise ConfigurationError(
                f"{len(self.dipoles)} dipoles; at most "
                f"{ranges.DipoleRanges.MAX_COUNT}", loc = ("dipoles",)
            )
        if not isinstance(self.rest, Rest):
            raise ConfigurationError(
                f"rest must be a Rest; got {type(self.rest).__name__}"
            )
       
        # ── Duration ──────────────────────────────────────────────────────────
        #
        # The TOTAL, rests included: it is what the run lasts.
        low, high = ranges.TimelineRanges.DURATION
        if not (low <= self.duration <= high):
            raise ConfigurationError(
                f"duration {self.duration} outside [{low}, {high}]"
            )

    @property
    def duration(self) -> float:
        """
        The run's extent: rest before, motion, rest after (C5). Without a rest
        it is the motion's, as it always was.
        """
        if not self.rest.declared:
            return self.motion_duration
        return float(self.rest.before + self.motion_duration + self.rest.after)

    @property
    def motion_duration(self) -> float:
        """
        The motion's extent, derived from the timelines (§5.1); the whole
        scenario's when there is no rest.

        max(), not min(), even though the coincident-endpoint check above makes
        the two equal today. Keeping max() means nothing downstream changes if
        that restriction is ever relaxed: the evaluation grid would still cover
        both timelines, with the shorter one extrapolating. min() would instead
        TRUNCATE authored data, discarding keyframes the author wrote — a silent
        loss, where extrapolation is at least a documented behaviour of the
        interpolant.
        """
        return float(max(self.position.t[-1], self.attitude.t[-1]))
    
    @property
    def authored_hash(self) -> str:
        """
        Content hash of everything that determines the ground truth (§4.7).

        [SPEC DIVERGENCE] §4.7 calls this keyframes_hash and puts it on
        ScenarioSerializer. Renamed because it covers MORE than keyframes, and
        moved because it is a property of this object rather than of
        serialization — studio caches on it without going through a serializer.

        WHAT IS IN IT, and why each: the position and attitude arrays are the
        trajectory; the ANCHOR fixes gravity (§5.7) and the magnetic field
        (§5.8); the DATE fixes the field's epoch. The same keyframes at a
        different anchor produce a different ground truth, so two runs sharing
        this hash are interchangeable and two that differ are not. That is the
        property a cache key needs, and "keyframes only" would not have it.

        WHAT IS NOT IN IT: the generation selectors, the spline order and the
        endpoint conditions. Those live on GeneratorConfig and change the
        trajectory too — but they are cheap to vary and are the axis §13.1's
        controlled comparisons sweep, so a cache keyed on this hash plus those
        fields is the useful shape. This answers "is it the same authored
        input?", not "is it the same run?".

        ORDER AND DTYPE ARE FROZEN. The digest depends on the order values are
        fed in and on the exact bytes of each array — tobytes() is dtype- and
        endianness-sensitive, so a (3,) float32 anchor and a float64 one hash
        differently. Changing either silently invalidates every hash already
        published. Arrays are cast to float64 explicitly rather than trusted to
        already be, and the anchor and date go through the same cast.

        HARD IRON, REST AND DIPOLES ARE APPENDED ONLY WHEN PRESENT, after
        everything else, so a scenario without them keeps the hash it had
        before they existed. Each dipole contributes its centre, then its
        heading, dip, diameter, length, intensity and enabled flag, in
        declaration order.
        """
        digest = hashlib.sha256()
        arrays = [
            self.position.t, self.position.values,
            self.attitude.t, self.attitude.values,
            np.asarray(self.anchor, dtype = float),
            np.asarray([self.date], dtype = float),
        ]
        if self.hard_iron is not None:
            arrays += [self.hard_iron.t, self.hard_iron.values]
        if self.rest.declared:
            arrays += [np.asarray([self.rest.before, self.rest.after])]
        for dipole in self.dipoles:
            arrays += [dipole.centre,
                       np.asarray([dipole.heading, dipole.dip, dipole.diameter,
                                   dipole.length, dipole.intensity,
                                   float(dipole.enabled)])]
        for array in arrays:
            digest.update(np.ascontiguousarray(array, dtype = np.float64).tobytes())
        return digest.hexdigest()