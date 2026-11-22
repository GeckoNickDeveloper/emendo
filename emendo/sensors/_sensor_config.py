"""
Per-sensor instrument declaration.

WHAT A SENSOR DECLARES (§4.3, §8.2): one noise process (`noise`) or a sum of
several (`noises`, C7), an optional saturation limit, an optional quantiser,
and its own decimation factor. Everything here is
a property of the INSTRUMENT, not of the scenario — which is what makes a
profile reusable across scenarios (§0.1).

THE CHANNEL IS A CLASS ATTRIBUTE, not a field. A subclass IS its channel, so
declaring it as data would let an AccelerometerConfig claim to be a gyroscope.
It is also what lets __post_init__ validate against the channel-keyed ranges in
NoiseRanges and SensorRanges — a NoiseConfig cannot do that itself, because it
does not know which sensor contains it.

[SPEC DIVERGENCE] §8.2 makes `channel` an abstract property on Device. It is
read off the config here instead, so the string is declared once rather than
twice. Device.channel still exists and still keeps IMU thin; it just delegates.
"""

# Imports
from dataclasses import dataclass, fields
from typing import ClassVar

from ..constants import conventions, ranges
from ..errors import ConfigurationError
from .noises import NoiseConfig

# Implementation
@dataclass(frozen = True, kw_only = True, eq = False)
class SensorConfig:
    """
    Base declaration. Not constructible — see the guard.

    NOISE IS NEVER ABSENT (§8.4.1). Exactly one of `noise` and `noises` is
    set. A noiseless channel declares SilentNoiseConfig as `noise`, which is a
    different claim from "unspecified" and is what makes §13.6's ideal profile
    explicit rather than a set of absences.

    TWO FIELDS, NOT ONE POLYMORPHIC ONE (C7). `noise` is one process, with the
    seed path every existing profile already has. `noises` is a COMPOUND: at
    least two processes whose realizations add (pink + white, say), each drawn
    from its own child stream. Keeping them apart means a profile never
    changes its arrays by being rewritten in the other form, and a list of one
    — which would — cannot be written at all.
    """

    #: Which channel this sensor measures. Keys conventions.Channels.ALL,
    #: NoiseRanges.DENSITY and SensorRanges.*, and is what Device.channel
    #: returns.
    #:
    #: ClassVar, NOT a field. An annotated assignment here would make CHANNEL a
    #: constructor parameter defaulting to "", and the generated __init__ would
    #: then overwrite every subclass's override on every instance — so
    #: AccelerometerConfig().CHANNEL would be "". ClassVar is what tells
    #: @dataclass to leave it alone.
    #:
    #: It also means the channel cannot be passed in, which is the point: a
    #: subclass IS its channel, and declaring it as data would let an
    #: AccelerometerConfig claim to be a gyroscope.
    CHANNEL: ClassVar[str] = ""

    noise: NoiseConfig | None = None
    noises: tuple[NoiseConfig, ...] | None = None

    saturation: float | None = None        # symmetric, channel units
    decimation: int = 1                    # §8.6 per-device rate divisor

    # Quantisation (§16.4, v1). None -> the stage is a no-op.
    #
    # Parameterised the way a datasheet reads: "16-bit, +/-16 g". full_scale
    # defaults to saturation because a real ADC's range IS the clipping limit —
    # declaring both is only necessary when an analog front end clips before the
    # converter does.
    quantisation_bits: int | None = None
    quantisation_full_scale: float | None = None

    def __post_init__(self):
        if type(self) is SensorConfig:
            raise ConfigurationError(
                "SensorConfig is a base declaration and cannot be constructed. "
                "Use AccelerometerConfig, GyroscopeConfig or MagnetometerConfig."
            )
        if self.CHANNEL not in conventions.Channels.ALL:
            raise ConfigurationError(
                f"{type(self).__name__} declares CHANNEL={self.CHANNEL!r}, "
                f"not one of {conventions.Channels.ALL}"
            )

        self._check_decimation()
        self._check_saturation()
        self._check_quantisation()
        self._check_noise()

    # ── Checks ────────────────────────────────────────────────────────────────

    def _check_decimation(self):
        low, high = ranges.SamplingRanges.RATE_DIVISOR
        if not (low <= self.decimation <= high):
            raise ConfigurationError(
                f"{self.CHANNEL} decimation {self.decimation} outside "
                f"[{low}, {high}]", loc = ("decimation",)
            )

    def _check_saturation(self):
        if self.saturation is None:
            return
        low, high = ranges.SensorRanges.SATURATION[self.CHANNEL]
        if not (low <= self.saturation <= high):
            raise ConfigurationError(
                f"{self.CHANNEL} saturation {self.saturation} outside "
                f"[{low}, {high}]", loc = ("saturation",)
            )

    def _check_quantisation(self):
        """
        Quantisation needs a RANGE to quantise over. Without saturation and
        without an explicit full_scale there is none, and the combination is not
        merely degenerate — it has no defined meaning at all.
        """
        if self.quantisation_bits is None:
            if self.quantisation_full_scale is not None:
                raise ConfigurationError(
                    f"{self.CHANNEL} declares quantisation_full_scale without "
                    f"quantisation_bits; the range quantises nothing",
                    loc = ("quantisation_full_scale",)
                )
            return

        if self.quantisation_bits < 1:
            raise ConfigurationError(
                f"{self.CHANNEL} quantisation_bits must be >= 1; "
                f"got {self.quantisation_bits}", loc = ("quantisation_bits",)
            )

        if self.full_scale is None:
            raise ConfigurationError(
                f"{self.CHANNEL} declares quantisation_bits but neither "
                f"saturation nor quantisation_full_scale, so there is no range "
                f"to quantise over. A converter without a range is not a thing.",
                loc = ("quantisation_bits",)
            )

        # An explicit full_scale may EXCEED saturation — an analog front end
        # clipping before the converter is a real arrangement. It may not be
        # SMALLER, which would quantise the top of the signal into nothing while
        # saturation claimed to permit it.
        if self.saturation is not None and self.full_scale < self.saturation:
            raise ConfigurationError(
                f"{self.CHANNEL} quantisation_full_scale {self.full_scale} is "
                f"below saturation {self.saturation}; the converter would clip "
                f"before the declared saturation limit",
                loc = ("quantisation_full_scale",)
            )

    def _check_noise(self):
        """
        Exactly one of `noise` and `noises`; then each component's density.

        Density is channel-keyed, and a NoiseConfig does not know its channel —
        it is a field of this class, and THIS class is what determines the unit.
        So the density range check cannot live in NoiseConfig.__post_init__ and
        lives here instead.

        Reflected rather than branched on type: a kind without a `density` field
        (silent) simply has nothing to check, and a future kind gains the check
        for free.
        """
        if (self.noise is None) == (self.noises is None):
            raise ConfigurationError(
                f"{self.CHANNEL} declares "
                f"{'both' if self.noise is not None else 'neither'} 'noise' "
                f"and 'noises'; exactly one is required (a noiseless channel "
                f"declares the 'silent' kind)", loc = ()
            )

        if self.noises is not None:
            minimum = ranges.NoiseRanges.MIN_COMPONENTS
            if not isinstance(self.noises, tuple) or len(self.noises) < minimum:
                raise ConfigurationError(
                    f"{self.CHANNEL} 'noises' must be a tuple of at least "
                    f"{minimum} processes; a single process is 'noise'",
                    loc = ("noises",)
                )
            for index, component in enumerate(self.noises):
                if not isinstance(component, NoiseConfig):
                    raise ConfigurationError(
                        f"{self.CHANNEL} 'noises' holds "
                        f"{type(component).__name__}, not a NoiseConfig",
                        loc = ("noises", index)
                    )
                if not any(f.name == "density" for f in fields(component)):
                    raise ConfigurationError(
                        f"{self.CHANNEL} 'noises' holds a "
                        f"{type(component).__name__}: a compound sums processes, "
                        f"and one without a density adds nothing",
                        loc = ("noises", index)
                    )

        low, high = ranges.NoiseRanges.DENSITY[self.CHANNEL]
        # Where each component sits in the document, for `loc`.
        where = ((("noise",),) if self.noise is not None
                 else tuple(("noises", index) for index in range(len(self.noises))))
        for component, at in zip(self.components, where):
            if not any(f.name == "density" for f in fields(component)):
                continue
            if not (low <= component.density <= high):
                raise ConfigurationError(
                    f"{self.CHANNEL} noise density {component.density} outside "
                    f"[{low}, {high}] "
                    f"{conventions.Units.NOISE_DENSITY[self.CHANNEL]}",
                    loc = (*at, "density")
                )

    # ── Derived ───────────────────────────────────────────────────────────────

    @property
    def components(self) -> tuple[NoiseConfig, ...]:
        """Every declared process: (noise,) or noises. Never empty."""
        return (self.noise,) if self.noise is not None else tuple(self.noises)

    @property
    def full_scale(self) -> float | None:
        """
        The quantiser's range. Explicit if declared, else saturation.

        Derived rather than stored so the common case is one field
        (quantisation_bits) and the two values cannot drift apart.
        """
        if self.quantisation_full_scale is not None:
            return self.quantisation_full_scale
        return self.saturation

    @property
    def quantisation_step(self) -> float | None:
        """
        LSB size in channel units, or None if the sensor does not quantise.

        A symmetric +/-full_scale range across 2**bits levels gives a step of
        2*full_scale / 2**bits. Note this uses the full 2**bits codes rather
        than 2**bits - 1: a real converter's codes span the range inclusive of
        both ends, and the half-LSB this differs by is well below any noise
        floor a profile can declare.
        """
        if self.quantisation_bits is None or self.full_scale is None:
            return None
        return 2.0 * self.full_scale / (2 ** self.quantisation_bits)