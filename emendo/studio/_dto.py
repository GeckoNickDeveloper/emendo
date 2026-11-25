"""
Request bodies (ruling: DTOs carry STRUCTURE ONLY).

Pydantic checks that a body has the right keys and types; emendo checks what
they mean. A rule about meaning written here would be a second copy of one in
emendo, and the two would drift. A structural failure is a 400
(malformed_request); emendo's rejection is a 422 (invalid_document).

extra = "forbid": an unknown key is a malformed request, not something to
ignore — a misspelt `overwite` would otherwise silently do nothing.

THE NAMES ARE PURE (ruling): a model is named for what it is — Timelines,
Limits, Profile — and every call site reaches it through the module, as
`dto.Limits`. A name emendo also uses (Profile) therefore cannot be mistaken
for emendo's.
"""

# Imports
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from ..constants import ranges

from ._files import NAME_PATTERN
from ._solve import MAX_FREQUENCY, MAX_SAMPLES, MIN_FREQUENCY

# Implementation
Triple = tuple[float, float, float]


class _Body(BaseModel):
    model_config = ConfigDict(extra = "forbid")


# ── The lifecycle flags ───────────────────────────────────────────────────────

class Discard(_Body):
    """`load` and `new`: the flag that lets them drop unsaved work. One model,
    not two identical ones — the body is the flag (api v2 §6.1)."""
    discard: bool = False


class Overwrite(_Body):
    """`save`: the flag that lets it write over another document's file."""
    overwrite: bool = False


# ── Scenario edits (api v2 §6.1) ──────────────────────────────────────────────

class Timeline(_Body):
    """
    One timeline in COLUMNS, the same shape documents carry (api v2 §7): one `t`
    array and one `values` array of triples. Attitude values are
    [roll, pitch, yaw] in degrees, emendo's authored order
    (conventions.Angles.AUTHORED_ORDER).

    Columns can express a time without a value; equal lengths are therefore
    checked here, as structure. Everything about the times themselves —
    increasing, starting at zero, enough of them — is emendo's (422).
    """
    t: list[float]
    values: list[Triple]

    @model_validator(mode = "after")
    def _paired(self):
        if len(self.t) != len(self.values):
            raise ValueError(f"t has {len(self.t)} entries but values has "
                             f"{len(self.values)}")
        return self


class Timelines(_Body):
    """Every timeline at once: they must end together, so changing the duration
    is one atomic edit rather than an invalid intermediate state.

    `hard_iron` is required like the others and null when the scenario has
    none; its values are body-frame uT triples."""
    position: Timeline
    attitude: Timeline
    hard_iron: Timeline | None


class Endpoints(_Body):
    start: str
    end: str


class Generators(_Body):
    """
    How the authored keyframes become a trajectory.

    `attitude` here is the attitude GENERATOR, not the attitude timeline: the
    document carries both under that word, in different places (api v2 §7.1).
    """
    kinematic: str
    attitude: str
    magnetic: str
    spline_order: int
    endpoint_conditions: Endpoints


class Zone(_Body):
    x: tuple[float, float]
    y: tuple[float, float]
    z: tuple[float, float]


class Limits(_Body):
    """
    COMPLETE (api v2 §6.1): every threshold is sent, and null means "no limit".
    An omitted key would be ambiguous between "unchanged" and "cleared"; a
    required, nullable one is not. The `limits` section of a returned document
    can be sent back unchanged.
    """
    enforce: str
    max_velocity: float | None
    max_acceleration: float | None
    max_lateral_acceleration: float | None
    max_jerk: float | None
    max_angular_rate: float | None
    zone: Zone | None


class Location(_Body):
    """Where and when: what gravity and the magnetic field are computed from."""
    anchor: Triple                          # lat deg, lon deg, alt m
    date: float                             # decimal year

class Rest(_Body):
    """Seconds held still before and after the motion; 0 for none. Both keys
    required; the ranges and the generators a rest needs are emendo's (422)."""
    before: float
    after: float

class Dipole(_Body):
    """One dipole, a cylinder: centre as an ENU point (m), the south-to-north
    axis as heading and dip (deg), diameter and length (m), the field at its
    centre (uT), on or off for the whole run. Everything else is emendo's
    (422)."""
    centre: Triple
    heading: float
    dip: float
    diameter: float
    length: float
    intensity: float
    enabled: bool


class Dipoles(_Body):
    """Every dipole at once; the list REPLACES the stored one, [] removes them."""
    dipoles: list[Dipole]

class Metadata(_Body):
    """`name` is the file name the document will be saved under, so the
    file-name rule decides it here, as structure (api v2 §6.1)."""
    name: str = Field(pattern = NAME_PATTERN)
    description: str
    version: str
    derived_from: str


class Render(_Body):
    """
    ?render=fast | ?render=custom&freq=X | ?render=authored (api v2 §8.1).

    `freq` belongs to `custom` alone: with any other mode it is a malformed
    request, not something to ignore.
    """
    render: Literal["fast", "custom", "authored"] = "fast"
    freq: float | None = Field(default = None, ge = MIN_FREQUENCY,
                               le = MAX_FREQUENCY)

    @model_validator(mode = "after")
    def _consistent(self):
        if self.render == "custom" and self.freq is None:
            raise ValueError("render=custom needs freq")
        if self.render != "custom" and self.freq is not None:
            raise ValueError("freq is only accepted with render=custom")
        return self

class Drawing(Render):
    """
    A render that is drawn (C13): any mode, optionally windowed to
    [t_from, t_to] seconds of the run and capped at max_samples points. Only
    requests that return a trajectory take these; the report refuses them, so
    its exact figures are never computed on a window or a cap.
    """
    t_from: float | None = Field(default = None, ge = 0.0)
    t_to: float | None = Field(default = None, gt = 0.0)
    max_samples: int | None = Field(default = None, ge = 2, le = MAX_SAMPLES)

    @model_validator(mode = "after")
    def _ordered(self):
        if self.t_from is not None and self.t_to is not None \
                and not self.t_from < self.t_to:
            raise ValueError("t_from must be before t_to")
        return self

class FieldLines(_Body):
    """
    ?reach=&lines=&sections= (v1.2.0): all three required. Their bounds are
    emendo's (FieldLineRanges), checked here as the query's structure, so an
    out-of-range value is a 400 like any malformed query.
    """
    reach: float = Field(ge = ranges.FieldLineRanges.REACH[0],
                         le = ranges.FieldLineRanges.REACH[1])
    lines: int
    sections: int

    @field_validator("lines")
    @classmethod
    def _lines(cls, value: int) -> int:
        if value not in ranges.FieldLineRanges.LINES:
            raise ValueError(f"must be one of {list(ranges.FieldLineRanges.LINES)}")
        return value

    @field_validator("sections")
    @classmethod
    def _sections(cls, value: int) -> int:
        if value not in ranges.FieldLineRanges.SECTIONS:
            raise ValueError(
                f"must be one of {list(ranges.FieldLineRanges.SECTIONS)}")
        return value



# ── Profiles (api v2 §7.2) ────────────────────────────────────────────────────
#
# The profile DTO accepts exactly what GET /api/profile/active returns, so a
# document fetched and sent back unchanged always round-trips. emendo's files
# OMIT unset optionals; here an optional may be absent or null, and both mean
# "unset".

class Noise(_Body):
    """
    `kind` plus EVERY noise field any kind takes, each optional (ruling). The
    editor keeps them all while the author switches kinds; the server keeps only
    the chosen kind's own before emendo sees the block
    (_api_profile.file_form).

    These four names are a second copy of names emendo owns. A test asserts
    they equal the union of NoiseRegistry's fields, so a new field name fails
    loudly instead of being silently refused.
    """
    kind: str
    density: float | None = None
    f_ref: float | None = None
    f_low: float | None = None
    f_high: float | None = None


class Sampling(_Body):
    frequency: float
    oversampling: int
    aliasing: bool
    filter_order: int


class _Sensor(_Body):
    """Exactly one of noise and noises is set; emendo refuses otherwise (422)."""
    noise: Noise | None = None
    noises: list[Noise] | None = None
    decimation: int
    saturation: float | None = None
    quantisation_bits: int | None = None
    quantisation_full_scale: float | None = None


class InertialSensor(_Sensor):
    """Accelerometer and gyroscope."""
    bias: Triple | None = None

class Gyroscope(InertialSensor):
    bias_drift: Triple | None = None
    bias_limit: float | None = None

class Magnetometer(_Sensor):
    soft_iron: tuple[Triple, Triple, Triple] | None = None


class ProfileConfig(_Body):
    sampling: Sampling
    accelerometer: InertialSensor
    gyroscope: Gyroscope
    magnetometer: Magnetometer


class Profile(_Body):
    """A whole profile document (api v2 §5: whole-document PUT, typed)."""
    schema_version: int
    name: str = Field(pattern = NAME_PATTERN)
    description: str
    version: str
    config: ProfileConfig