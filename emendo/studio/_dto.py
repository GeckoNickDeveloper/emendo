"""
Request bodies (ruling: DTOs carry STRUCTURE ONLY).

Pydantic checks that a body has the right keys and types; emendo checks what
they mean. A rule about meaning written here would be a second copy of one in
emendo, and the two would drift. A structural failure is a 400
(malformed_request); emendo's rejection is a 422 (invalid_document).

extra = "forbid": an unknown key is a malformed request, not something to
ignore — a misspelt `overwite` would otherwise silently do nothing.
"""

# Imports
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ._files import NAME_PATTERN
from ._solve import MAX_FREQUENCY, MIN_FREQUENCY

# Implementation
class _Body(BaseModel):
    model_config = ConfigDict(extra = "forbid")


class NewIn(_Body):
    discard: bool = False


class LoadIn(_Body):
    name: str = Field(pattern = NAME_PATTERN)
    discard: bool = False


class SaveIn(_Body):
    overwrite: bool = False
    

# ── Editing (step 2) ──────────────────────────────────────────────────────────

Triple = tuple[float, float, float]


class TimelineIn(_Body):
    """
    One timeline in COLUMNS, the same shape documents carry (ruling): one `t`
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


class KeyframesIn(_Body):
    """Both timelines at once: they must end together, so changing the duration
    is one atomic edit rather than an invalid intermediate state."""
    position: TimelineIn
    attitude: TimelineIn


class EndpointsIn(_Body):
    start: str
    end: str


class ZoneIn(_Body):
    x: tuple[float, float]
    y: tuple[float, float]
    z: tuple[float, float]


class LimitsIn(_Body):
    """
    COMPLETE, like the rest of the settings (ruling): every threshold is sent,
    and null means "no limit". An omitted key would be ambiguous between
    "unchanged" and "cleared"; a required, nullable one is not.
    """
    enforce: str
    max_velocity: float | None
    max_acceleration: float | None
    max_lateral_acceleration: float | None
    max_jerk: float | None
    max_angular_rate: float | None
    zone: ZoneIn | None


class SettingsIn(_Body):
    """Everything in a scenario that is not a keyframe. All required (ruling)."""
    name: str = Field(pattern = NAME_PATTERN)
    description: str
    version: str
    derived_from: str
    anchor: Triple                          # lat deg, lon deg, alt m
    date: float                             # decimal year
    kinematic: str
    attitude: str
    magnetic: str
    spline_order: int
    endpoint_conditions: EndpointsIn
    limits: LimitsIn


class RenderQuery(_Body):
    """
    ?render=fast | ?render=custom&freq=X | ?render=authored (ruling).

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
    

# ── Profiles (step 4) ─────────────────────────────────────────────────────────
#
# The profile DTO accepts exactly what GET /api/profile returns, so a document
# fetched and sent back unchanged always round-trips. emendo's files OMIT unset
# optionals; here an optional may be absent or null, and both mean "unset".

class NoiseIn(_Body):
    """
    `kind` plus EVERY noise field any kind takes, each optional (ruling). The
    editor keeps them all while the author switches kinds; the server keeps only
    the chosen kind's own before emendo sees the block (_app._profile_data).

    These four names are a second copy of names emendo owns. A test asserts
    they equal the union of NoiseRegistry's fields, so a new field name fails
    loudly instead of being silently refused.
    """
    kind: str
    density: float | None = None
    f_ref: float | None = None
    f_low: float | None = None
    f_high: float | None = None


class SamplingIn(_Body):
    frequency: float
    oversampling: int
    aliasing: bool
    filter_order: int


class _SensorIn(_Body):
    noise: NoiseIn
    decimation: int
    saturation: float | None = None
    quantisation_bits: int | None = None
    quantisation_full_scale: float | None = None


class InertialSensorIn(_SensorIn):
    """Accelerometer and gyroscope."""
    bias: Triple | None = None


class MagnetometerIn(_SensorIn):
    hard_iron: Triple | None = None
    soft_iron: tuple[Triple, Triple, Triple] | None = None


class ProfileConfigIn(_Body):
    sampling: SamplingIn
    accelerometer: InertialSensorIn
    gyroscope: InertialSensorIn
    magnetometer: MagnetometerIn


class ProfileIn(_Body):
    """A whole profile document (ruling: whole-document PUT, typed)."""
    schema_version: int
    name: str = Field(pattern = NAME_PATTERN)
    description: str
    version: str
    config: ProfileConfigIn