"""
Exception hierarchy.

§15 deferred this until a second caller needed to distinguish failures. That
point is reached: GeneratorConfig.__post_init__ must reject a keyframe count too
small for the requested spline order, and studio has to tell that apart from
every other validation failure — a knot shortage is fixable by adding keyframes
or lowering the order, and the UI should say which.

ONE BASE, SHALLOW TREE. Everything derives from EmendoError so a caller can
catch the library wholesale. Subclasses exist only where a caller would act
DIFFERENTLY on them; a subclass nobody catches specifically is a docstring
pretending to be a type.
"""

# Imports
from contextlib import contextmanager

# Implementation
class EmendoError(Exception):
    """Base for every error the library raises deliberately."""


class ConfigurationError(EmendoError):
    """
    A declaration is invalid. Raised from __post_init__, so it surfaces at
    deserialization rather than at use.

    Distinct from a ValueError raised by numpy or scipy downstream: this one
    means the AUTHOR made a mistake, and the message is addressed to them.

    `loc` SAYS WHERE, when known (v1.2.0): the path from the document's root
    to the offending field, as keys and list indices. A class names only its
    own field — ("heading",) — and whoever builds it adds the outer path
    through `located`. None means not located (yet): never a guessed or half
    path, so a client cannot pin a refusal to the wrong field.
    """

    def __init__(self, message: str = "", *, loc = None):
        super().__init__(message)
        self.loc = None if loc is None else tuple(loc)


@contextmanager
def located(*parts):
    """
    Prefix the `loc` of a ConfigurationError raised inside by `parts`, if it
    has one; an unlocated error passes through unlocated. Nested blocks build
    the path outward, innermost first.
    """
    try:
        yield
    except ConfigurationError as error:
        if error.loc is not None:
            error.loc = (*parts, *error.loc)
        raise

class ConstraintViolationError(EmendoError):
    """
    A scenario declared `enforce: "reject"` and its trajectory left its own
    limits (§6.9), so nothing may be generated or scored from it (v1.3.0).

    NOT a ConfigurationError: the scenario is well formed, and studio can still
    open and edit it. What it describes is something its author ruled out.

    Carries the constraint report (ConstraintReport.to_dict()), whose exact
    peaks and spans say by how much each limit was exceeded.
    """

    def __init__(self, message: str, *, report: dict):
        super().__init__(message)
        self.report = report

class InsufficientKeyframesError(ConfigurationError):
    """
    Too few keyframes for the requested spline order (§5.4).

    A b-spline of order k needs at least k+1 knots. §5.4 requires this be a
    DEFINED policy rather than a scipy exception surfacing from three layers
    down, and raising is that policy: padding with collinear keyframes would
    silently invent trajectory the author did not write, and degrading the order
    would silently produce a different trajectory than the one requested.

    Carries the numbers because both remedies are actionable and the caller
    should be able to name them: add keyframes, or lower spline_order.
    """

    def __init__(self, *, have: int, need: int, order: int, selector: str):
        self.have = have
        self.need = need
        self.order = order
        self.selector = selector
        super().__init__(
            f"{selector!r} at spline_order={order} needs at least {need} "
            f"keyframes; got {have}. Either add {need - have} more keyframe(s) "
            f"or lower spline_order."
        )