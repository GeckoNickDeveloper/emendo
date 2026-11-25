"""
Shared b-spline machinery for the interpolating kinematic generators.

WHY A BASE. Cubic and quintic differ in exactly three things — the degree, the
supported orders, and how many derivatives "clamped" zeroes at each end.
Everything else is identical, including the part that matters: making
segment_poly agree with the sampled methods to float precision. That agreement
is a CONTRACT (§5.2.1), and two code paths computing the same number is the
arrangement that goes quietly wrong. Written once, tested once.

ONE SOLVE, LAZY DERIVATIVES (§5.2). make_interp_spline runs exactly once, in
__init__. Everything after is coefficient manipulation on the solved spline:
.derivative(n) does not re-solve, and the PPoly conversion reuses the solved
knots and coefficients. Memoized on first access, so every public method is a
lookup.

DERIVED STATE, NOT ACCUMULATED STATE. §5.2 calls a generator a rate-free pure
map, and this object holds cached splines. They are all functions of the
constructor arguments and none changes after construction, so calling
position(t) twice with the same t gives the same answer and call order never
matters. That is the property §5.2 protects; immutable derived state does not
threaten it.

BOTH HALVES FROM ONE SOLVE (§5.2.1). The sampled half reads BSpline
derivatives; the structural half reads PPolys converted from the same BSpline's
knots and coefficients. An independent polynomial fit would agree to FITTING
TOLERANCE, which is not the same thing as agreeing.

[VERIFIED: probed, scipy 1.17.1] Four behaviours this file depends on, each
confirmed empirically and none guaranteed by scipy's public contract:
  (a) make_interp_spline takes explicit [(order, value)] boundary conditions,
      but the VALUE must match the data width — np.zeros(3), not 0.0.
  (b) Those conditions hold: d1 zero at both ends at k=3; d1 and d2 at k=5.
  (c) PPoly.from_spline CANNOT take a vector-valued BSpline (legacy fitpack
      path, 1-D coefficients only). Conversion is per axis.
  (d) Padding is k repeated knots per end, so np.unique plus a domain filter
      recovers the authored knots exactly.
The agreement contract closes at machine epsilon: max|diff| between
segment_poly and acceleration() is 1.11e-16 at k=3, 1.33e-15 at k=5.
pyproject floors scipy rather than pinning it, so (a), (c) and (d) are asserted
by a standing test.
"""

# Imports
from __future__ import annotations
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import BSpline, PPoly, make_interp_spline

from ...errors import ConfigurationError
from ._authored_data import AuthoredData
from ._kinematic_generator import KinematicGenerator

if TYPE_CHECKING:
    # Annotation only. GeneratorConfig imports GeneratorRegistry, which imports
    # this module — a real import here would close that loop. No generator ever
    # CALLS into the config, so the dependency was never real.
    from ._generator_config import GeneratorConfig

# Implementation
class BSplineKinematicGenerator(KinematicGenerator):
    """
    Interpolating b-spline over the authored position keyframes.

    Abstract in practice though not by ABC: SUPPORTED_ORDERS is empty here, so
    GeneratorConfig.__post_init__ rejects any order for this class and it can
    never be resolved. Subclasses supply the three differing values.
    """

    #: Derivative orders zeroed at each end, per endpoint condition.
    #:
    #: NOT a convention and NOT in constants/ — this is what the condition MEANS
    #: at a given degree. A degree-k interpolating spline needs (k-1)//2
    #: conditions per end; "clamped" zeroes them starting from the first
    #: derivative. Subclasses state their own because a future generator that is
    #: not b-spline based would not use derivative-order boundary conditions at
    #: all.
    _BOUNDARY_ORDERS: dict[str, tuple[int, ...]] = {}

    def __init__(self, data: AuthoredData, config: GeneratorConfig):
        super().__init__(data, config)

        t = data.position.t
        values = data.position.values          # (K,3) ENU metres
        k = config.spline_order
        width = values.shape[1]                # 3 for ENU position

        # THE SOLVE. Once, here, per §5.2.
        #
        # make_interp_spline rather than CubicSpline: it takes an arbitrary
        # degree, so one call serves k=3 and k=5. CubicSpline would need a
        # second code path for the quintic, which is the duplication this base
        # exists to avoid.
        #
        # bc_type is a (left, right) pair of [(order, value), ...] lists. The
        # ends are independent — a trajectory may start from rest and end in
        # motion — which is why the config carries two fields.
        #
        # Keyframe sufficiency was already checked in
        # GeneratorConfig.__post_init__ (§5.4), so scipy cannot raise for too
        # few knots here. That check lives there precisely so the failure
        # surfaces at deserialization naming both remedies, rather than as a
        # scipy exception three layers down.
        self._spline = make_interp_spline(
            t, values, k = k,
            bc_type = (
                self._boundary(config.endpoints.start, width),
                self._boundary(config.endpoints.end, width),
            ),
        )

        self._domain: tuple[float, float] = (float(t[0]), float(t[-1]))

        # Lazy caches. Derivative index -> BSpline; one PPoly per axis.
        self._derivatives: dict[int, object] = {0: self._spline}
        self._ppolys: list[PPoly] | None = None

    @classmethod
    def _boundary(cls, condition: str, width: int) -> list[tuple[int, np.ndarray]]:
        """
        scipy bc_type spec for one end.

        [VERIFIED: probed] The derivative VALUE must match the shape of the
        interpolated data, not be a scalar: positions are (K,3), so a boundary
        condition is a 3-vector. A scalar 0.0 raises "cannot reshape array of
        size 1 into shape (3)", which is scipy saying the same thing less
        directly.

        Raises rather than defaulting on an unknown condition. Both
        GeneratorConfig.__post_init__ checks — spellable (enumerations) and
        supported (SUPPORTED_ENDPOINTS) — have already run, so reaching here
        with something unknown means a registry entry and a class attribute
        disagree. Failing loudly is the point.
        """
        try:
            orders = cls._BOUNDARY_ORDERS[condition]
        except KeyError:
            raise ConfigurationError(
                f"{cls.__name__} declares no boundary orders for "
                f"{condition!r}; supported: {tuple(cls._BOUNDARY_ORDERS)}"
            ) from None
        return [(order, np.zeros(width)) for order in orders]

    # ── Domain ────────────────────────────────────────────────────────────────

    def _check_domain(self, t) -> np.ndarray:
        """
        Reject evaluation outside the knot span (§5.2).

        A b-spline extrapolates past its end knots without complaint, and the
        result is the interpolant's choice rather than anything the author
        wrote — it differs between a cubic and a quintic, so a scenario relying
        on it would give two different answers under §13.1's cubic-vs-quintic
        comparison for reasons unrelated to the comparison.

        AuthoredData's coincident-endpoint restriction already makes
        out-of-domain evaluation impossible through the normal path, since the
        grid is linspace(0, duration, N) and duration is exactly t[-1]. This
        guards the abnormal paths: a caller building its own t, and the future
        version in which that restriction is relaxed.

        Exact comparison, no tolerance. linspace's endpoint is exact, so a t
        exceeding t[-1] by float noise means the caller built the grid some
        other way — worth knowing about rather than absorbing.
        """
        t = np.asarray(t, dtype = float)
        low, high = self._domain
        if t.size and (t.min() < low or t.max() > high):
            raise ValueError(
                f"t outside the knot span [{low}, {high}]: "
                f"got [{t.min()}, {t.max()}]. The generator does not "
                f"extrapolate — see §5.2."
            )
        return t

    def _derivative(self, order: int):
        """Memoized BSpline of the given derivative order."""
        if order not in self._derivatives:
            self._derivatives[order] = self._spline.derivative(order)
        return self._derivatives[order]

    # ── Sampled half ──────────────────────────────────────────────────────────

    def position(self, t) -> np.ndarray:
        return np.atleast_2d(self._derivative(0)(self._check_domain(t)))

    def velocity(self, t) -> np.ndarray:
        return np.atleast_2d(self._derivative(1)(self._check_domain(t)))

    def acceleration(self, t) -> np.ndarray:
        """
        (N,3) ENU m/s^2 — KINEMATIC acceleration, gravity-free.

        d^2x/dt^2 and nothing else. Gravity is added exactly once, in
        GroundTruth.evaluate (§7.1), which is also the only place a world->body
        rotation happens.
        """
        return np.atleast_2d(self._derivative(2)(self._check_domain(t)))

    def jerk(self, t) -> np.ndarray:
        """
        (N,3) ENU m/s^3.

        AT k=3 THIS IS PIECEWISE CONSTANT — a degree-0 spline, a staircase with
        a jump at every knot. Correct, not a bug: the third derivative of a
        cubic is constant on each segment. It will look wrong in a plot, and it
        makes max_jerk (§6.2) a per-segment constant rather than a curve, which
        ConstraintChecker handles naturally via segment_poly.

        A quintic's jerk is piecewise quadratic and continuous. This is the most
        visible difference between the two orders and part of what §13.1's
        comparison is actually comparing.
        """
        return np.atleast_2d(self._derivative(3)(self._check_domain(t)))

    # ── Structural half (§5.2.1) ──────────────────────────────────────────────

    def _as_ppolys(self) -> list[PPoly]:
        """
        Memoized piecewise-polynomial form, ONE PER AXIS.

        [VERIFIED: probed, scipy 1.17.1] PPoly.from_spline cannot take a
        vector-valued BSpline — it routes through legacy fitpack, which wants
        1-D coefficients, and raises "c array is too small" on an (n,3)
        coefficient array. Hence per-axis conversion.

        CRITICALLY, THIS IS STILL ONE SOLVE. BSpline(s.t, s.c[:, j], s.k) reuses
        the solved knots and a SLICE of the solved coefficients — a view onto
        the same answer, not a refit. That is what keeps segment_poly agreeing
        with the sampled methods to machine epsilon rather than to fitting
        tolerance.
        """
        if self._ppolys is None:
            s = self._spline
            self._ppolys = [
                PPoly.from_spline(BSpline(s.t, s.c[:, j], s.k))
                for j in range(s.c.shape[1])
            ]
        return self._ppolys

    def breakpoints(self) -> np.ndarray:
        """
        (S+1,) knot times bounding S segments, strictly increasing.

        Filtered to the data interval. make_interp_spline pads with k repeated
        knots at each end to fix the boundary conditions; those are real knots
        of the b-spline but lie outside [t[0], t[-1]] and bound no segment the
        trajectory occupies. Handing them to ConstraintChecker would make it
        root-find over intervals containing no trajectory.

        np.unique because the padding is REPEATED knots — without it the first
        and last breakpoints appear k times each, and every duplicate is a
        zero-width segment.

        [VERIFIED: probed] unique-plus-domain-filter recovers exactly the
        authored knot times at k=3 (4 repeats per end) and k=5 (6 per end). All
        three axes share one knot vector, so axis 0 suffices.
        """
        low, high = self._domain
        knots = np.unique(self._as_ppolys()[0].x)
        return knots[(knots >= low) & (knots <= high)]

    def segment_poly(self, i: int, order: int) -> np.ndarray:
        """
        (K,3) coefficients of derivative `order` on segment `i`, highest degree
        first, in np.polyval order.

        LOCAL TIME: the polynomial is in tau = t - breakpoints()[i], valid for
        tau in [0, breakpoints()[i+1] - breakpoints()[i]]. Local rather than
        global because global-time coefficients lose precision badly on long
        trajectories, and ConstraintChecker root-finds on these. PPoly is
        already local-in-tau by construction, which is the other reason the
        structural half is derived from a PPoly rather than assembled by hand.

        Returns zeros rather than raising when `order` exceeds the spline's
        degree — a cubic differentiated four times gives a (1,3) zero array.
        ConstraintChecker relies on that: it asks for jerk unconditionally, and
        a cubic's jerk is simply constant.
        """
        breaks = self.breakpoints()
        if not (0 <= i < breaks.size - 1):
            raise IndexError(
                f"segment {i} out of range; there are {breaks.size - 1} segments"
            )

        ppolys = self._as_ppolys()
        if order:
            ppolys = [p.derivative(order) for p in ppolys]

        # Locate this segment in the PPoly's own (unfiltered, padded) breakpoint
        # array, since breakpoints() above dropped the padding.
        #
        # [VERIFIED: probed] p.c is (degree+1, n_intervals) PER AXIS — 2-D, not
        # 3-D, because each PPoly is scalar-valued. Hence p.c[:, j] and a stack,
        # not p.c[:, j, :].
        j = int(np.searchsorted(ppolys[0].x, breaks[i], side = "right") - 1)
        return np.stack([p.c[:, j] for p in ppolys], axis = -1)