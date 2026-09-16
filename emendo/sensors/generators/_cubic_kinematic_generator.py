"""Cubic interpolating spline. selector = "cubic"."""

# Imports
from ._bspline_kinematic_generator import BSplineKinematicGenerator

# Implementation
class CubicKinematicGenerator(BSplineKinematicGenerator):
    """
    Degree-3 b-spline over the authored position keyframes.

    THE DEFAULT, and the baseline half of §13.1's controlled comparison. C2
    continuous: position, velocity and acceleration are smooth, jerk is
    piecewise constant. For an IMU benchmark that matters — the accelerometer
    reads specific force, which is continuous here, while the jerk constraint
    (§6.2) sees a staircase.

    Needs 4 position keyframes at minimum (k+1), so it is usable with the
    two-keyframe scenarios §13.1 contemplates only if those are widened. The
    check is in GeneratorConfig.__post_init__ (§5.4) and raises
    InsufficientKeyframesError naming both remedies.
    """

    SUPPORTED_ORDERS    = (3,)
    SUPPORTED_ENDPOINTS = ("clamped",)

    #: A degree-3 spline takes one boundary condition per end; "clamped" zeroes
    #: the first derivative, i.e. starts and ends at rest.
    #:
    #: [v1 RESTRICTION] "natural" (zero second derivative) is well defined at
    #: this degree and is NOT offered, because it is ambiguous at k=5 and
    #: supporting it at one order but not the other would make endpoint
    #: behaviour depend on spline_order in a way no field expresses. Adding it
    #: here is one entry plus one tuple element, once a k=5 convention is set.
    _BOUNDARY_ORDERS = {"clamped": (1,)}