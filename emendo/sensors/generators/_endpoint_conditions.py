"""
Spline boundary conditions at the two ends of a trajectory.

A PAIR, NOT TWO FIELDS (§4.2, §4.5). The file writes

    "endpoint_conditions": { "start": "clamped", "end": "clamped" }

and this matches it exactly, so the serializer performs NO name translation.
§4.5's rule is that a field name differing from its file key leaves the
serializer as the only place the two are reconciled — one more thing that can
drift, and one more thing a studio author has to hold in their head when reading
the spec against the code.

Grouping them is also honest about the semantics: neither value means anything
without the other, and they are always authored together.

TWO INDEPENDENT ENDS. A trajectory may legitimately start from rest and end in
motion, which is why this is a pair rather than a single condition applied to
both. Whether a given generator SUPPORTS a condition is a separate question,
answered by KinematicGenerator.SUPPORTED_ENDPOINTS and checked in
GeneratorConfig.__post_init__ — this class only says what was asked for.
"""

# Imports
from dataclasses import dataclass

from ...constants import enumerations
from ...errors import ConfigurationError

# Implementation
@dataclass(frozen = True, kw_only = True, eq = False)
class EndpointConditions:
    """
    What the spline does at t=0 and t=duration.

    "clamped" zeroes the first derivative — and at k=5 the second as well, since
    a quintic takes two conditions per end. What each condition MEANS at a given
    degree is the concrete generator's business (_BOUNDARY_ORDERS); this class
    carries the author's choice, not its implementation.

    [v1 RESTRICTION] "natural" is spellable here and supported by neither
    concrete generator. It is unambiguous at k=3 (zero second derivative) but
    needs two orders at k=5, where the literature disagrees on which — so rather
    than invent a convention, both declare SUPPORTED_ENDPOINTS = ("clamped",).
    Two checks therefore run: this one asks whether the string is SPELLABLE,
    GeneratorConfig asks whether the resolved generator can DO it, and the
    messages differ because a typo and a capability gap are different problems.
    """
    start: str = "clamped"
    end: str = "clamped"

    def __post_init__(self):
        for value, name in ((self.start, "start"), (self.end, "end")):
            if value not in enumerations.Endpoints.CONDITIONS:
                raise ConfigurationError(
                    f"endpoint_conditions.{name} {value!r} not in "
                    f"{enumerations.Endpoints.CONDITIONS}"
                )