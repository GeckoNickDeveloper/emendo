"""Quintic interpolating spline. selector = "quintic"."""

# Imports
from ._bspline_kinematic_generator import BSplineKinematicGenerator

# Implementation
class QuinticKinematicGenerator(BSplineKinematicGenerator):
    """
    Degree-5 b-spline over the authored position keyframes.

    THE OTHER HALF of §13.1's controlled comparison. C4 continuous, so jerk is
    piecewise quadratic and CONTINUOUS — where a cubic's jerk is a staircase
    with a jump at every knot. That difference is the substance of the
    comparison: an estimator sensitive to jerk discontinuity behaves differently
    on the same keyframes at the two orders, and the corpus is what makes that
    claim testable rather than assumed.

    COSTS MORE THAN SMOOTHNESS. A quintic overshoots harder between widely
    spaced keyframes than a cubic does — the extra degrees of freedom go
    somewhere, and with sparse keyframes they go into excursions the author did
    not draw. On a §6.2 zone check that shows up as a VOLUME violation on a
    trajectory whose keyframes all sit well inside the box. That is correct
    behaviour, not a defect, and it is worth knowing before blaming the checker.

    NEEDS 6 KEYFRAMES (k+1). Enforced in GeneratorConfig.__post_init__ (§5.4)
    with InsufficientKeyframesError naming both remedies. This is the constraint
    that rules out two-keyframe scenarios entirely at this order, so whichever
    §13.1 scenarios carry the cubic-vs-quintic comparison must be authored with
    at least six position keyframes by construction.
    """

    SUPPORTED_ORDERS    = (5,)
    SUPPORTED_ENDPOINTS = ("clamped",)
    SUPPORTS_REST       = True              # clamped: v = a = 0 at both ends

    #: A degree-5 spline takes TWO boundary conditions per end — (k-1)//2 — so
    #: "clamped" zeroes the first AND second derivatives: at rest and not
    #: accelerating. That is what a stationary start physically is, and it is
    #: the reason clamped needs no chosen convention here while "natural" would.
    #:
    #: [v1 RESTRICTION] "natural" is unsupported at this degree. It is
    #: unambiguous at k=3 (zero second derivative) but needs two orders here,
    #: and the literature disagrees on which — some sources zero (2,3), some
    #: (3,4). Rather than invent a convention, both concretes declare clamped
    #: only. Adding it later means one entry here, one tuple element above, and
    #: an [UNSOURCED] marker in conventions.py recording the choice.
    _BOUNDARY_ORDERS = {"clamped": (1, 2)}