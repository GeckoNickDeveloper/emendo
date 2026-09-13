"""The default kinematic generator: an interpolating B-spline (§5.4).

Velocity, acceleration and jerk are `.derivative(n)` of the same spline object,
so they are exact rather than finite-differenced.

Two interpolants, not one. A cubic alongside a quintic through identical
keypoints is what makes §3.1's comparison real: the cubic keeps jerk
piecewise-constant and exactly boundable per segment with mild overshoot, the
quintic removes corners from the accelerometer channel and accepts more
overshoot. Neither corrects the other.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import PPoly, make_interp_spline
from scipy.linalg import LinAlgError

from ._constants import (
    ENDPOINT_CLAMPED,
    SUPPORTED_SPLINE_ORDERS,
    minimum_knots,
)
from ._generator_config import GeneratorConfig
from ._kinematic_generator import POSITION, KinematicGenerator

AXES = 3


class SplineKinematicGenerator(KinematicGenerator):
    """Interpolating B-spline of configurable odd order with per-end conditions."""

    def __init__(self, config: GeneratorConfig) -> None:
        super().__init__(config)

        self._order = int(config.spline_order)
        if self._order not in SUPPORTED_SPLINE_ORDERS:
            raise ValueError(
                f"spline_order {self._order} not supported; "
                f"expected one of {SUPPORTED_SPLINE_ORDERS}"
            )

        self._endpoints = config.endpoint_conditions
        self._check_knot_count()

        self._spline = self._build()
        self._derivatives: dict[int, object] = {POSITION: self._spline}
        self._piecewise: list[PPoly] | None = None

    # -- construction ---------------------------------------------------------

    def _check_knot_count(self) -> None:
        """§5.4's insufficient-knot policy, defined rather than discovered.

        Note that the widely quoted "k = 5 needs six knots" applies to scipy's
        default knot placement. emendo always supplies explicit endpoint
        conditions, which makes the system square from two keyframes upward, so
        the two-point corpus scenarios — static level, pure rotation,
        constant-velocity line — need no padding at either order. The one
        singular configuration is the all-natural quintic at two keyframes.
        """
        required = minimum_knots(
            self._order, self._endpoints.start, self._endpoints.end
        )
        available = self._timeline.count
        if available < required:
            raise ValueError(
                f"spline_order {self._order} with endpoint conditions "
                f"{self._endpoints.as_tuple()} needs at least {required} "
                f"position keyframes, got {available}. Pad with collinear "
                "keyframes at distinct times, or relax an endpoint condition "
                "to 'clamped'."
            )

    def _boundary_conditions(self, condition: str) -> list[tuple[int, np.ndarray]]:
        """Derivative specifications for one end.

        With ``m = (k - 1) // 2`` conditions per end:

        - ``clamped`` zeroes derivative orders ``1 .. m`` — velocity at cubic
          order, velocity and acceleration at quintic order. Clamped-to-rest is
          therefore literally at rest, which is what §5.6's zero-velocity
          fallback and §6.4's 1 g specific-force peak both assume.
        - ``natural`` zeroes orders ``k - m .. k - 1``, the variational boundary
          condition for the interpolant minimising the squared ``m+1``-th
          derivative. At ``k = 3`` this reduces to zero acceleration and
          reproduces scipy's own `natural` alias exactly; verified by
          comparison against `bc_type='natural'`.
        """
        per_end = (self._order - 1) // 2
        if condition == ENDPOINT_CLAMPED:
            orders = range(1, per_end + 1)
        else:
            orders = range(self._order - per_end, self._order)
        zero = np.zeros(AXES, dtype=np.float64)
        return [(order, zero) for order in orders]

    def _build(self):
        times = np.asarray(self._timeline.t, dtype=np.float64)
        values = np.asarray(self._timeline.values, dtype=np.float64)
        bc_type = (
            self._boundary_conditions(self._endpoints.start),
            self._boundary_conditions(self._endpoints.end),
        )
        try:
            return make_interp_spline(times, values, k=self._order, bc_type=bc_type)
        except (LinAlgError, ValueError) as error:
            raise ValueError(
                f"could not fit a degree-{self._order} spline through "
                f"{self._timeline.count} position keyframes with endpoint "
                f"conditions {self._endpoints.as_tuple()}: {error}"
            ) from error

    # -- description ----------------------------------------------------------

    @property
    def order(self) -> int:
        return self._order

    @property
    def knots(self) -> np.ndarray:
        """The full knot vector, boundary multiplicities included."""
        return np.asarray(self._spline.t, dtype=np.float64)

    def describe(self) -> dict:
        """Resolved generation settings for the output metadata (§13.2)."""
        return {
            "kinematic": "spline",
            "spline_order": self._order,
            "endpoint_conditions": {
                "start": self._endpoints.start,
                "end": self._endpoints.end,
            },
            "keyframes": self._timeline.count,
        }

    # -- sampled half ---------------------------------------------------------

    def _derivative_spline(self, order: int):
        if order not in self._derivatives:
            self._derivatives[order] = self._spline.derivative(order)
        return self._derivatives[order]

    def _evaluate(self, t: np.ndarray, order: int) -> np.ndarray:
        if order > self._order:
            # Above the spline's own degree every derivative is identically
            # zero. scipy raises here instead, which would make `jerk` an error
            # for a hypothetical order-2 spline rather than the zero it is.
            return np.zeros((t.size, AXES), dtype=np.float64)
        values = self._derivative_spline(order)(t)
        return np.asarray(values, dtype=np.float64).reshape(t.size, AXES)

    # -- structural half (§5.2.1) ---------------------------------------------

    def _piecewise_polynomials(self) -> list[PPoly]:
        """One `PPoly` per axis, built lazily.

        `PPoly.from_spline` does not accept vector-valued coefficients, so the
        conversion is per axis. Only `constraints/` needs this, and only on
        demand, so it is not paid for during generation.
        """
        if self._piecewise is None:
            knots = self._spline.t
            coefficients = self._spline.c
            self._piecewise = [
                PPoly.from_spline((knots, coefficients[:, axis], self._order))
                for axis in range(AXES)
            ]
        return self._piecewise

    def breakpoints(self) -> np.ndarray:
        """Unique segment boundaries.

        `PPoly.from_spline` carries the boundary knot multiplicities as
        zero-length intervals; the live ones are the middle slice.
        """
        full = np.asarray(self._piecewise_polynomials()[0].x, dtype=np.float64)
        return full[self._order : full.size - self._order]

    def segment_poly(self, index: int, order: int = POSITION) -> np.ndarray:
        count = self.segment_count
        if not -count <= index < count:
            raise IndexError(
                f"segment {index} out of range for {count} segments"
            )
        index = index % count

        if order > self._order:
            return np.zeros((1, AXES), dtype=np.float64)

        column = self._order + index
        pieces = self._piecewise_polynomials()
        coefficients = [
            (piece.derivative(order) if order else piece).c[:, column]
            for piece in pieces
        ]
        return np.stack(coefficients, axis=-1).astype(np.float64, copy=True)