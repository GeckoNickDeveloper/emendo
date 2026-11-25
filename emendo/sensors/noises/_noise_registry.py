"""
Kind resolution.

THE SINGLE SOURCE OF TRUTH for what noise kinds exist (§5.3). A kind string in
profile.json is valid if and only if it appears in the map below — there is no
parallel enumeration, and constants/enumerations.py deliberately does not carry
one. The test §5.3 states: if adding a value requires writing a class, it is a
registry; if it requires only editing a constants file, it is an enumeration.
Noise kinds are the former.

ONE MAP, PAIRED VALUES. A kind resolves to BOTH the config subclass (which the
profile serializer instantiates) and the Noise subclass (which create()
instantiates). Two separate dicts would be two places a kind can be
half-registered — a config with no implementation, or an implementation the
serializer cannot reach — which is §5.3's failure mode one level up. A pair
makes that state unrepresentable.

A LITERAL DICT, NOT A DECORATOR. Self-registration via @register would make the
map's contents depend on which modules have been imported, and
Capabilities.noise_kinds() would then report a different answer depending on
import order. §4.10 has studio generating its forms from that reflection, so an
order-dependent answer is an order-dependent UI. The explicit imports below are
the cost of making the map complete at class-definition time.

§5.3 — the map is a class attribute WITH A VALUE. A bare annotation does not
exist at runtime, so neither the validator nor §4.10's reflection would find
anything to read.
"""

# Imports
from dataclasses import MISSING, fields

from ._noise import Noise
from ._noise_config import (
    NoiseConfig,
    SilentNoiseConfig,
    WhiteNoiseConfig,
    PinkNoiseConfig,
    BrownNoiseConfig,
    BlueNoiseConfig,
    VioletNoiseConfig,
)
from ._silent_noise import SilentNoise
from ._white_noise import WhiteNoise
from ._pink_noise import PinkNoise
from ._brown_noise import BrownNoise
from ._blue_noise import BlueNoise
from ._violet_noise import VioletNoise

# Implementation
class NoiseRegistry:
    """
    Kind string -> (config class, implementation class).

    All methods are static: the registry has no instance state, and a module
    -level function would put the map and its accessors in different places.
    """

    _map: dict[str, tuple[type[NoiseConfig], type[Noise]]] = {
        "silent":  (SilentNoiseConfig,  SilentNoise),
        "white":   (WhiteNoiseConfig,   WhiteNoise),
        "pink":    (PinkNoiseConfig,    PinkNoise),
        "brown":   (BrownNoiseConfig,   BrownNoise),
        "blue":    (BlueNoiseConfig,    BlueNoise),
        "violet":  (VioletNoiseConfig,  VioletNoise),
    }

    # ── Instantiation ─────────────────────────────────────────────────────────

    @staticmethod
    def create(config: NoiseConfig) -> Noise:
        """
        Build the implementation for a declaration.

        Takes the CONFIG, not a kind string (§0.2). The config already IS the
        kind — its type determines the implementation — so accepting a string
        alongside it would allow the two to disagree. Resolution is therefore
        reverse lookup by type, not dict access by name.

        Exact type match, not isinstance: a subclass of PinkNoiseConfig is not
        registered and must not silently resolve to PinkNoise, since it may
        carry fields PinkNoise does not read.
        """
        for config_cls, noise_cls in NoiseRegistry._map.values():
            if type(config) is config_cls:
                return noise_cls(config)
        raise KeyError(
            f"{type(config).__name__} is not a registered noise config. "
            f"Registered kinds: {NoiseRegistry.kinds()}"
        )

    @staticmethod
    def config_class(kind: str) -> type[NoiseConfig]:
        """
        The config subclass a kind string names.

        Used by ProfileSerializer.from_dict, which reads `kind` from the file
        and needs the dataclass to construct. The serializer must NOT carry its
        own kind->class map: that is the second source of truth §5.3 forbids.
        """
        try:
            return NoiseRegistry._map[kind][0]
        except KeyError:
            raise KeyError(
                f"unknown noise kind {kind!r}. "
                f"Registered kinds: {NoiseRegistry.kinds()}"
            ) from None

    # ── Reflection (§4.10) ────────────────────────────────────────────────────

    @staticmethod
    def kinds() -> tuple[str, ...]:
        """
        Every registered kind, in declaration order.

        ORDER IS INSERTION ORDER, not sorted. The map is written
        silent -> white -> increasingly colored, which is the order studio
        should present them in; sorting would put "blue" first, which is
        meaningless to an author choosing a process.
        """
        return tuple(NoiseRegistry._map.keys())

    @staticmethod
    def required_fields(kind: str) -> tuple[str, ...]:
        """
        Field names a kind's config requires, reflected off the dataclass.

        §4.10 — reflected, never hand-maintained. A hand-written table would be
        a second source of truth for the field set, and it would go stale the
        first time a config gains a field.

        Returns fields WITHOUT defaults. A field with a default is optional in
        the file, so it is not "required"; Capabilities exposes the full field
        list separately if studio needs to render optional inputs too.

        "silent" correctly returns an empty tuple: it declares no fields, which
        is what distinguishes it from a zero-density process (§8.4.1).
        """
        config_cls = NoiseRegistry.config_class(kind)
        return tuple(
            f.name for f in fields(config_cls)
            if f.default is MISSING and f.default_factory is MISSING
        )