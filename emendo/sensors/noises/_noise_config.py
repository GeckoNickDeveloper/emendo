"""
Noise process declarations.

ONE PROCESS PER CHANNEL (§0.1, §8.4.1). A SensorConfig declares exactly one
NoiseConfig — not a list of components. A channel that needs white plus pink
is not two declarations; it is a kind that does not exist yet, and adding it
means writing a Noise class, not composing configs at the file level. That
constraint is what makes `noise` a single object in profile.json and what makes
required-field reflection (§4.10) well defined.

DISCRIMINATOR — the `kind` string in profile.json is resolved by NoiseRegistry,
which maps it to the subclass below AND to the Noise implementation that
consumes it. There is no `kind` FIELD here: §5.3 forbids a name validated
against anything other than the registry that resolves it, and a field would be
a second source of truth for what the registry already knows.

DENSITY is amplitude spectral density in units/sqrt(Hz), in the CHANNEL's unit
(§8.4.1) — never a per-realization standard deviation. A standard deviation
depends on sample rate and record length; a density does not, which is what
makes a profile portable across sampling configs.

WHY A PLAIN BASE, NOT ABC (§2.2) — NoiseConfig is field-only, so there is no
abstract method to declare and ABC would add a metaclass for nothing. The
__post_init__ guard is what actually prevents base construction, and it is the
reason the base can stay plain.

FLAT SUBCLASSES, DELIBERATELY — pink/brown share three fields, blue/violet
share three others, and neither pair gets an intermediate base. Two
non-instantiable middle classes would buy three lines of deduplication at the
cost of a hierarchy that dataclasses.fields reflection sees through anyway and
that studio would have to reason about. The set of noise kinds is closed in
practice; duplication here is cheaper than structure.
"""

# Imports
from dataclasses import dataclass

from ...constants import ranges
from ...errors import ConfigurationError

# Implementation
@dataclass(frozen = True, kw_only = True)
class NoiseConfig:
    """
    Base declaration. Carries no fields.

    Every subclass below is what a profile actually names. Constructing this
    directly is a bug — the guard rejects it — because a channel with an
    unspecified process is not the same as a channel with no process, and the
    latter has a name: SilentNoiseConfig.
    
    THE FREQUENCIES ARE CHECKED HERE, ONCE, for every kind that has them:
    f_ref, f_low and f_high within NoiseRanges, then the two orderings a range
    cannot express (ORDERING NOTE). Reflected rather than per kind, as the
    density check is, so a future kind with a corner gains them for free.
    """

    def __post_init__(self):
        if type(self) is NoiseConfig:
            raise TypeError(
                "NoiseConfig is a base declaration and cannot be constructed. "
                "Use a concrete kind; for a noiseless channel use "
                "SilentNoiseConfig."
            )
            

        name = type(self).__name__
        for field, (low, high) in (("f_ref", ranges.NoiseRanges.F_REF),
                                   ("f_low", ranges.NoiseRanges.F_LOW),
                                   ("f_high", ranges.NoiseRanges.F_HIGH)):
            value = getattr(self, field, None)
            if value is not None and not (low <= value <= high):
                raise ConfigurationError(
                    f"{name} {field} {value} outside [{low}, {high}] Hz",
                    loc = (field,)
                )

        f_ref = getattr(self, "f_ref", None)
        f_low = getattr(self, "f_low", None)
        f_high = getattr(self, "f_high", None)
        if f_low is not None and not f_low < f_ref:
            raise ConfigurationError(
                f"{name} f_low {f_low} must be below f_ref {f_ref}: the "
                f"plateau corner sits under the reference", loc = ("f_low",)
            )
        if f_high is not None and not f_ref < f_high:
            raise ConfigurationError(
                f"{name} f_high {f_high} must be above f_ref {f_ref}: the "
                f"rolloff corner sits over the reference", loc = ("f_high",)
            )

@dataclass(frozen = True, kw_only = True)
class SilentNoiseConfig(NoiseConfig):
    """
    No noise process. kind = "silent".

    NOT a color. The five kinds below name PSD SHAPES; this one names the
    ABSENCE of a process, which is a different claim, and §8.4.1 requires it be
    declared explicitly rather than encoded as a degenerate parameterization of
    a real kind. Hence no `density` field: a density constrained to zero would
    be a second spelling of this class.

    "black" was considered and rejected. In standard usage black noise denotes
    a beta > 2 spectrum — steeper than brown, power concentrated at DC, very
    slow drift. That is a real process and plausibly worth implementing later;
    naming silence after it would burn the name and invite a reader to expect
    a sixth slope where there is none.

    SilentNoise.generate returns exact zeros and DOES NOT DRAW from the rng.
    That property is load-bearing for §13.6's ideal profile: an ideal run
    consumes no random stream, so its output is independent of the seed. A
    zero-density white process would consume one and would not be.
    """


@dataclass(frozen = True, kw_only = True)
class WhiteNoiseConfig(NoiseConfig):
    """
    Flat spectrum. kind = "white".

    The only kind with no corner and no reference ambiguity: a flat density is
    the same at every frequency, so f_ref would be meaningless here. §8.4.1's
    density parameterization degenerates to the familiar
    sigma = density * sqrt(f_os / 2) at the oversampled rate.
    """
    density: float                      # units/sqrt(Hz), channel units

    def __post_init__(self):
        super().__post_init__()
        # Density: SensorConfig._check_noise, by channel — see CHANNEL NOTE.


@dataclass(frozen = True, kw_only = True)
class PinkNoiseConfig(NoiseConfig):
    """
    1/f amplitude, 1/f^2... no: 1/f POWER. kind = "pink".

    Amplitude exponent -0.5, power exponent -1.0. conventions.Spectral.SHAPING
    declares that exponents in this library apply to the AMPLITUDE spectrum,
    which is the single most common place to be off by a factor of two.

    f_low is a PLATEAU corner: below it the density stops rising and holds
    flat. Without it a 1/f process diverges at DC and the synthesized variance
    depends on record length rather than on the declared density — the exact
    non-portability the density parameterization exists to avoid.
    """
    density: float                      # units/sqrt(Hz) AT f_ref
    f_ref: float                        # Hz, where density is quoted
    f_low: float                        # Hz, plateau corner

    def __post_init__(self):
        super().__post_init__()
        # Ranges and f_low < f_ref: NoiseConfig.__post_init__.


@dataclass(frozen = True, kw_only = True)
class BrownNoiseConfig(NoiseConfig):
    """
    1/f^2 power. kind = "brown".

    Amplitude exponent -1.0. Brownian / random-walk; the integral of white.
    Same f_low plateau reasoning as pink, and more acute — the divergence at DC
    is steeper, so the corner matters more.

    Named for Brown (botanist, Brownian motion), not for the colour. The
    palette coincidence is why "brown" and not "red", which is the other name
    in circulation for the same slope.
    """
    density: float                      # units/sqrt(Hz) AT f_ref
    f_ref: float                        # Hz
    f_low: float                        # Hz, plateau corner

    def __post_init__(self):
        super().__post_init__()
        # Ranges and f_low < f_ref: NoiseConfig.__post_init__.


@dataclass(frozen = True, kw_only = True)
class BlueNoiseConfig(NoiseConfig):
    """
    f power. kind = "blue".

    Amplitude exponent +0.5. Rising density, so the divergence is at the TOP of
    the band and f_high is a ROLLOFF corner rather than a plateau.

    The ceiling matters more here than the floor does for pink: the oversampled
    Nyquist is the hard limit, and a rising spectrum puts most of its power
    right where the §8.3 anti-alias filter will remove it. A blue process with
    f_high above the output Nyquist is legal but largely wasted — worth knowing
    when authoring, not worth forbidding.
    """
    density: float                      # units/sqrt(Hz) AT f_ref
    f_ref: float                        # Hz
    f_high: float                       # Hz, rolloff corner

    def __post_init__(self):
        super().__post_init__()
        # Ranges and f_ref < f_high: NoiseConfig.__post_init__.


@dataclass(frozen = True, kw_only = True)
class VioletNoiseConfig(NoiseConfig):
    """
    f^2 power. kind = "violet".

    Amplitude exponent +1.0. The differentiated counterpart of white, as brown
    is the integrated one. Same f_high rolloff reasoning as blue, steeper.
    """
    density: float                      # units/sqrt(Hz) AT f_ref
    f_ref: float                        # Hz
    f_high: float                       # Hz, rolloff corner

    def __post_init__(self):
        super().__post_init__()
        # Ranges and f_ref < f_high: NoiseConfig.__post_init__.


# ── CHANNEL NOTE ──────────────────────────────────────────────────────────────
# NoiseRanges.DENSITY is keyed by channel, because density carries channel
# units. A NoiseConfig does not know its channel: it is a field of a
# SensorConfig, and the subclass of SensorConfig is what determines the unit.
#
# So the range check above CANNOT be completed inside this file. Two options,
# to settle before the __post_init__ bodies are written:
#   (a) SensorConfig.__post_init__ validates its own noise against its own
#       channel's range — the config that knows the channel does the check.
#   (b) NoiseConfig grows a channel argument, which duplicates information
#       already present in the containing SensorConfig subclass.
# (a) is the shape §2.2 implies. The `...` bodies above then check only
# structure (positivity, ordering), not channel-dependent magnitude.
#
# ── ORDERING NOTE ─────────────────────────────────────────────────────────────
# Three relations these fields must satisfy that a RANGE cannot express:
#     f_low < f_ref                    pink, brown      -> checked above
#     f_ref < f_high                   blue, violet     -> checked above
#     f_ref <= frequency * oversampling / 2             -> CANNOT be checked here
#
# The third needs SamplingConfig, which a NoiseConfig has no reference to. It is
# enforced at Device construction (§8.2), where both are in scope.
#
# CONSEQUENCE: __post_init__ here is NOT the complete statement of noise
# validity. A NoiseConfig can be fully valid in isolation and invalid in the
# profile that contains it. This is the first validation in the project that
# crosses a config boundary, and the two-stage shape is deliberate rather than
# an oversight.