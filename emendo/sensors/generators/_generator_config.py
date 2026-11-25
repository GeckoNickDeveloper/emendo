# emendo/sensors/generators/_generator_config.py
"""
Generation configuration — the authored data plus how to interpret it.

WHAT THIS IS, versus AuthoredData: AuthoredData is what a human wrote.
GeneratorConfig is that data plus the three selectors and the interpolation
parameters that decide what trajectory it becomes. The same keyframes at
spline_order 3 and 5 are two different trajectories, which is why §13.1 treats
the pair as a controlled comparison.

THE FOUR-WAY CHECK (§5.4). This is the only place where the selector, the spline
order, the endpoint conditions and the keyframe count are all visible at once,
so it is the only place three of those four questions can be answered. §5.4
requires the "enough knots" question have a DEFINED policy rather than surfacing
as a scipy exception three layers down, and the policy is: reject, at
deserialization, with both remedies named.

WHY REJECT rather than pad or degrade. Padding with collinear keyframes invents
trajectory the author did not write; degrading the order silently produces a
different trajectory than the one requested, and under §13.1's cubic-vs-quintic
comparison a silently-degraded quintic would be indistinguishable from a cubic
in the results. Both failure modes are quiet. Rejection is loud and both fixes
are one edit.

CONSEQUENCE for the corpus: a two-keyframe scenario CANNOT use spline_order 5.
Whichever §13.1 scenarios carry the cubic-vs-quintic comparison must have at
least 6 position keyframes by construction.

IMPORT DIRECTION. This module imports GeneratorRegistry at runtime, and the
registry imports the concrete generators to build its maps as values (§5.3).
Those concretes name GeneratorConfig only in ANNOTATIONS, so they import it
under TYPE_CHECKING with `from __future__ import annotations` — which is what
keeps this from being a cycle. The dependency in that direction was never real.
"""

# Imports
from dataclasses import dataclass

from ...errors import ConfigurationError, InsufficientKeyframesError
from ._authored_data import AuthoredData
from ._endpoint_conditions import EndpointConditions
from ._generator_registry import GeneratorRegistry

# Implementation
@dataclass(frozen = True, kw_only = True, eq = False)
class GeneratorConfig:
    """
    eq = False (§16.6): holds an AuthoredData that holds ndarrays, so a
    generated __eq__ would raise rather than compare. Nothing needs field-by-
    field comparison — §4.7's keyframes_hash answers "same trajectory?" and
    §12.3's cache keys use it rather than the object. frozen therefore buys
    immutability, not hashability, which is what §2.8 actually wanted.
    """
    authored: AuthoredData
    kinematic: str
    attitude: str
    magnetic: str
    spline_order: int
    endpoints: EndpointConditions = EndpointConditions()

    def __post_init__(self):
        # ── 1. Selectors ──────────────────────────────────────────────────────
        #
        # Validated by RESOLUTION, not against a list (§5.3). The registry raises
        # KeyError naming what is registered, so there is no second vocabulary
        # to keep in sync — the map's keys ARE the vocabulary.
        #
        # Resolution also yields the class the checks below need, so this is not
        # merely a validation step. The attitude and magnetic calls ARE pure
        # validation: their return values are discarded, and they are written
        # out rather than folded into a helper so that what is being checked
        # stays visible.
        kinematic_cls = GeneratorRegistry.kinematic_class(self.kinematic)
        GeneratorRegistry.attitude_class(self.attitude)
        GeneratorRegistry.magnetic_class(self.magnetic)

        # ── 2. Endpoint conditions — spellable? ───────────────────────────────
        #
        # Already done: EndpointConditions.__post_init__ checked both values
        # against enumerations.Endpoints.CONDITIONS when it was constructed.
        # Nesting them moved that check to where the pair lives, which is why
        # this step is a comment rather than code.

        # ── 3. Spline order, against the resolved class ───────────────────────
        #
        # There is no SPLINE_ORDERS constant: supported orders are a property of
        # each implementation, so a generator that only does cubic must not be
        # offered 5 (§5.3). studio's order dropdown reflects this and changes
        # when the kinematic selector changes.
        #
        # KINEMATIC ONLY. spline_order is a TEMPORAL b-spline degree over the
        # position keyframes. The attitude generators interpolate rotations with
        # their own fixed scheme; a magnetic generator interpolating in SPACE
        # would carry its own parameter. Neither reads this field.
        if self.spline_order not in kinematic_cls.SUPPORTED_ORDERS:
            raise ConfigurationError(
                f"kinematic generator {self.kinematic!r} does not support "
                f"spline_order {self.spline_order}; it supports "
                f"{kinematic_cls.SUPPORTED_ORDERS}"
            )

        # ── 4. Endpoint conditions — supported? ───────────────────────────────
        #
        # EndpointConditions asked what is SPELLABLE; this asks what the
        # resolved generator can actually DO. Two checks because they answer
        # different questions — an unknown string is a typo, an unsupported one
        # is a capability gap — and a reader hitting either message should know
        # which.
        #
        # [v1 RESTRICTION] Both concretes declare ("clamped",). "natural" is
        # well defined at k=3 but ambiguous at k=5, and supporting it at one
        # order and not the other would make endpoint behaviour depend on
        # spline_order in a way no field expresses.
        for value, name in ((self.endpoints.start, "start"),
                            (self.endpoints.end, "end")):
            if value not in kinematic_cls.SUPPORTED_ENDPOINTS:
                raise ConfigurationError(
                    f"kinematic generator {self.kinematic!r} does not support "
                    f"endpoint_conditions.{name}={value!r}; it supports "
                    f"{kinematic_cls.SUPPORTED_ENDPOINTS}"
                )

        # ── 5. Keyframe sufficiency (§5.4) ────────────────────────────────────
        #
        # Needs the keyframe count (from authored), the order (from this config)
        # and the minimum (from the resolved class) — three facts that meet
        # nowhere else in the project.
        #
        # POSITION ONLY. The attitude timeline is interpolated by the attitude
        # generator's own scheme, which does not take spline_order, so a
        # two-keyframe attitude timeline is always sufficient.
        #
        # Raised at DESERIALIZATION rather than at Generator construction,
        # because §6.3 requires Generator.__init__ not to fail on feasibility
        # grounds — and because studio validates on edit, so the author sees it
        # while typing rather than on export.
        #
        # NOTE: AuthoredData already bounds its own duration and keyframe count
        # against TimelineRanges. Those are SCHEMA bounds on what may be
        # authored and are checked there; nothing about them needs repeating.
        have = int(self.authored.position.t.size)
        need = kinematic_cls.minimum_keyframes(self.spline_order)
        if have < need:
            raise InsufficientKeyframesError(
                have = have,
                need = need,
                order = self.spline_order,
                selector = self.kinematic,
            )


        # ── 6. Rest phases (C5) ───────────────────────────────────────────────
        #
        # A held pose joins the motion without a step only if both generators
        # stop at their ends. Each class declares whether it does
        # (SUPPORTS_REST), so no selector name is written here (§5.3).
        if self.authored.rest.declared:
            attitude_cls = GeneratorRegistry.attitude_class(self.attitude)
            for kind, article, selector, cls in (
                    ("kinematic", "a", self.kinematic, kinematic_cls),
                    ("attitude", "an", self.attitude, attitude_cls)):
                if not cls.SUPPORTS_REST:
                    supporting = [name for name in getattr(
                                      GeneratorRegistry, f"{kind}_selectors")()
                                  if getattr(GeneratorRegistry,
                                             f"{kind}_class")(name).SUPPORTS_REST]
                    raise ConfigurationError(
                        f"a scenario with a rest needs {article} {kind} "
                        f"generator that stops at its ends; {selector!r} does "
                        f"not. Use one of {supporting}."
                    )