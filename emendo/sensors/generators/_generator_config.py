"""
Generation configuration — the authored data plus how to interpret it.

WHAT THIS IS, versus AuthoredData: AuthoredData is what a human wrote.
GeneratorConfig is that data plus the three selectors and the interpolation
parameters that decide what trajectory it becomes. Same keyframes with
spline_order 3 and 5 are two different trajectories, which is why §13.1 treats
the pair as a controlled comparison.

THE THREE-WAY CHECK (§5.4). This is the only place where the keyframe count, the
spline order and the resolved generator class are all visible at once, so it is
the only place the "enough knots" question can be answered. §5.4 requires that
question have a DEFINED policy rather than surfacing as a scipy exception three
layers down, and the policy is: reject, at deserialization, with both remedies
named.

WHY REJECT rather than pad or degrade. Padding with collinear keyframes invents
trajectory the author did not write; degrading the order silently produces a
different trajectory than the one requested, and under §13.1's cubic-vs-quintic
comparison a silently-degraded quintic would be indistinguishable from a cubic
in the results. Both failure modes are quiet. Rejection is loud and both fixes
are one edit.

CONSEQUENCE for the corpus: a two-keyframe scenario CANNOT use spline_order 5.
Whichever §13.1 scenarios carry the cubic-vs-quintic comparison must have at
least 6 position keyframes by construction.
"""

# Imports
from dataclasses import dataclass

from ...constants import enumerations, ranges
from ...errors import ConfigurationError, InsufficientKeyframesError
from ._authored_data import AuthoredData
from ._generator_registry import GeneratorRegistry

# Implementation
@dataclass(frozen = True, kw_only = True)
class GeneratorConfig:
    """
    §16.6 applies here too: frozen with eq defaulting to True, holding an
    AuthoredData that holds ndarrays. `==` raises rather than comparing.
    """
    authored: AuthoredData
    kinematic: str
    attitude: str
    magnetic: str
    spline_order: int
    endpoint_start: str                    # enumerations.Endpoints.CONDITIONS
    endpoint_end: str

    def __post_init__(self):
        # ── Selectors ─────────────────────────────────────────────────────────
        #
        # Validated by RESOLUTION, not against a list (§5.3). The registry raises
        # KeyError naming what is registered, so there is no second vocabulary
        # to keep in sync — the map's keys ARE the vocabulary.
        #
        # Resolution also yields the classes the checks below need, so this is
        # not merely a validation step.
        kinematic_cls = GeneratorRegistry.kinematic_class(self.kinematic)
        GeneratorRegistry.attitude_class(self.attitude)
        GeneratorRegistry.magnetic_class(self.magnetic)

        # ── Endpoint conditions ───────────────────────────────────────────────
        #
        # A closed vocabulary with no registry behind it — adding a condition
        # means changing how every kinematic generator solves, not writing a
        # class — so it validates against enumerations (§5.3's test).
        #
        # Two fields rather than one because a trajectory may legitimately start
        # from rest and end in motion.
        for value, name in ((self.endpoint_start, "endpoint_start"),
                            (self.endpoint_end, "endpoint_end")):
            if value not in enumerations.Endpoints.CONDITIONS:
                raise ConfigurationError(
                    f"{name} {value!r} not in "
                    f"{enumerations.Endpoints.CONDITIONS}"
                )

        # ── Spline order ──────────────────────────────────────────────────────
        #
        # Validated against the RESOLVED KINEMATIC CLASS, not a global list.
        # There is no SPLINE_ORDERS constant: supported orders are a property of
        # each implementation, so a generator that only does cubic must not be
        # offered 5 (§5.3). studio's order dropdown reflects this and changes
        # when the kinematic selector changes.
        #
        # KINEMATIC ONLY. spline_order is a TEMPORAL b-spline degree over the
        # position keyframes. The attitude generators interpolate rotations with
        # their own fixed scheme; a magnetic generator interpolating in SPACE
        # would have its own parameter. Neither reads this field.
        if self.spline_order not in kinematic_cls.SUPPORTED_ORDERS:
            raise ConfigurationError(
                f"kinematic generator {self.kinematic!r} does not support "
                f"spline_order {self.spline_order}; it supports "
                f"{kinematic_cls.SUPPORTED_ORDERS}"
            )
            
        # ── Endpoint support, against the resolved class ──────────────────────
        #
        # enumerations.Endpoints.CONDITIONS above says what is SPELLABLE; this
        # says what the resolved generator can actually do. Two checks because
        # they answer different questions — an unknown string is a typo, an
        # unsupported one is a capability gap, and the messages differ.
        #
        # [v1 RESTRICTION] Both concretes declare ("clamped",). "natural" is
        # well defined at k=3 but ambiguous at k=5, and supporting it at one
        # order and not the other would make endpoint behaviour depend on
        # spline_order in a way no field expresses.
        for value, name in ((self.endpoint_start, "endpoint_start"),
                            (self.endpoint_end, "endpoint_end")):
            if value not in kinematic_cls.SUPPORTED_ENDPOINTS:
                raise ConfigurationError(
                    f"kinematic generator {self.kinematic!r} does not support "
                    f"{name}={value!r}; it supports "
                    f"{kinematic_cls.SUPPORTED_ENDPOINTS}"
                )

        # ── Keyframe sufficiency (§5.4) ───────────────────────────────────────
        #
        # THE THREE-WAY CHECK. Needs the keyframe count (from authored), the
        # order (from this config) and the minimum (from the resolved class) —
        # three facts that meet nowhere else.
        #
        # POSITION ONLY. The attitude timeline is interpolated by the attitude
        # generator's own scheme, which does not take spline_order, so a
        # two-keyframe attitude timeline is always sufficient.
        #
        # Raised at DESERIALIZATION rather than at Generator construction,
        # because §6.3 requires Generator.__init__ not to fail on feasibility
        # grounds — and because studio validates on edit, so the author sees it
        # while typing rather than on export.
        have = int(self.authored.position.t.size)
        need = kinematic_cls.minimum_keyframes(self.spline_order)
        if have < need:
            raise InsufficientKeyframesError(
                have = have,
                need = need,
                order = self.spline_order,
                selector = self.kinematic,
            )

        # ── Duration, against the resolved configuration ──────────────────────
        #
        # AuthoredData already bounds its own duration. This is not a repeat:
        # TimelineRanges.DURATION is a schema bound on what may be authored,
        # checked there. Nothing further is needed here — the note exists so a
        # future reader does not add a duplicate check.
        _ = ranges.TimelineRanges.DURATION