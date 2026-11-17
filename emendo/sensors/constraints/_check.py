"""
Constraint evaluation.

TWO ANSWERS TO TWO DIFFERENT QUESTIONS, and understanding why there are two is
most of understanding this file.

    report()  — WAS a limit exceeded, by how much, and for how long?
                EXACT and GRID-FREE.
    flags()   — WHICH SAMPLES violated?
                Per-sample, grid-bound.

WHY THE VERDICT CANNOT COME FROM SAMPLES. Taking the max over a sampled
trajectory is grid-dependent: a peak between two samples is invisible, so a
coarse check and a fine check legitimately disagree and NEITHER is
authoritative. Refining the grid does not fix that, it only moves the threshold
at which you notice. §5.2.1's structural interface exists precisely so the
verdict can come from the polynomial instead — on each segment the extremum of a
polynomial lies at an endpoint or where its derivative vanishes, and np.roots
finds those exactly.

The same machinery gives exact SPANS: the instants where |f| crosses a limit are
the real roots of |f|^2 - L^2, and the intervals between consecutive crossings
are classified by evaluating one interior point. So "violated for 0.34 s
starting at t=2.71" is computed, not estimated.

WHY FLAGS EXIST ANYWAY. Exact spans say when; a flag array says which samples,
which is what a plot needs and what studio highlights. It is also what §13.2
publishes alongside the arrays, index-aligned with them.

CONSEQUENCE, correct rather than defective: THE TWO CAN DISAGREE. A report
naming a velocity violation while the flag array has no SPEED bit set means the
excursion fell entirely between samples. Both are right. Reading the flag array
as the verdict is the mistake this docstring exists to prevent.

THE GRID IS THE CALLER'S (§5.2, §6.1). This class takes a generator and limits,
and never sees a profile — it has no idea what oversampling is. §6.6's two tiers
are this same object called twice with different t arrays. The CLI passes the
OVERSAMPLED grid for the authoritative pass, so flags stay index-aligned with
Reference and both decimate to any output grid by the same factor; that is a CLI
convention, not a property of this class.

A PARALLEL CONSUMER OF THE GENERATOR (§7.3). It never touches GroundTruth, never
sees gravity or attitude, and performs no frame conversion. Constraints are
properties of the TRAJECTORY — where the body went and how fast — not of what an
instrument would have recorded. That is also why peak SPECIFIC force cannot be
reported here: it needs gravity, which lives on the other side of the fork.

KNOT ATTRIBUTION (divergence 42). Each knot belongs to EXACTLY ONE segment. A
cubic's jerk is piecewise constant and therefore discontinuous at knots —
segment i's polynomial and segment i+1's give different values at the shared
breakpoint, and both are correct. Segments are half-open [start, end) with the
final one closed, so every instant is owned once and spans merge across
boundaries rather than double-counting them.
"""

# Imports
import numpy as np

from ...constants import ranges
from ..generators import Generator
from ._flags import Violation
from ._limits import Limits
from ._report import ConstraintReport

# Implementation
class ConstraintChecker:
    """
    Tests a trajectory against its scenario's declared limits.

    §6.3 — construction cannot fail. A trajectory violating every limit
    constructs fine and is reported. Findings are data, not exceptions.
    """

    #: Roots of a real polynomial come back complex; this is how near-real
    #: counts as real. Loose because a root real to 1e-9 is real, and a
    #: too-tight tolerance silently drops crossings.
    _IMAGINARY_TOLERANCE = 1.0e-9

    def __init__(self, generator: Generator, limits: Limits):
        self.generator = generator
        self.limits = limits

    # ── Polynomial machinery ──────────────────────────────────────────────────

    @classmethod
    def _real_roots(cls, polynomial: np.ndarray, width: float) -> np.ndarray:
        """
        Real roots of `polynomial` strictly inside (0, width), sorted.

        Returns empty for a constant or all-zero polynomial rather than letting
        np.roots raise — a segment with constant jerk is the common case at
        spline_order 3, not an error.
        """
        if polynomial.size < 2 or not np.any(polynomial):
            return np.array([], dtype = float)

        roots = np.roots(polynomial)
        real = roots[np.abs(roots.imag) < cls._IMAGINARY_TOLERANCE].real
        inside = real[(real > 0.0) & (real < width)]
        return np.sort(inside)

    @classmethod
    def _extremum(cls, squared: np.ndarray, width: float) -> float:
        """
        Max of a squared-magnitude polynomial over [0, width].

        Candidates are the two endpoints plus every interior stationary point.
        That is the complete set: a polynomial on a closed interval attains its
        extrema at a critical point or at a boundary.

        Works on |f|^2 rather than |f| because the magnitude of a vector
        polynomial is not itself a polynomial — it has a square root — while its
        square is, and sqrt is monotonic so they share extrema.
        """
        candidates = np.concatenate(
            [[0.0, width], cls._real_roots(np.polyder(squared), width)],
        )
        return float(np.max(np.polyval(squared, candidates)))

    @classmethod
    def _spans(cls, squared: np.ndarray, limit: float, width: float,
               offset: float) -> list[tuple[float, float]]:
        """
        Intervals within this segment where sqrt(squared) exceeds `limit`,
        returned in GLOBAL time.

        The crossings are the real roots of |f|^2 - L^2. Between consecutive
        crossings the sign cannot change, so each sub-interval is classified by
        evaluating ONE interior point — no sampling, no tolerance on the
        interval itself.

        [VERIFIED: computed] On t^3 - 4t against L=2 over [0,3], the crossings
        come out at 0.5392, 1.6751 and 2.2143, and the four resulting
        sub-intervals classify as (below, above, below, above) from their
        midpoints — matching the curve.

        Returned in global time (offset added) so spans from adjacent segments
        can be merged directly.
        """
        shifted = np.polysub(squared, np.array([limit ** 2]))
        crossings = cls._real_roots(shifted, width)

        edges = np.concatenate([[0.0], crossings, [width]])
        midpoints = (edges[:-1] + edges[1:]) / 2.0
        above = np.polyval(squared, midpoints) > limit ** 2

        return [(float(edges[i] + offset), float(edges[i + 1] + offset))
                for i in range(above.size) if above[i]]

    @staticmethod
    def _merge(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """
        Join spans that touch or overlap.

        Needed because a violation crossing a knot is found as two spans, one
        per segment, meeting exactly at the breakpoint. Reporting them
        separately would double the apparent number of excursions and make
        duration_violating right but the count wrong.

        Exact equality suffices for the join test: both spans carry the same
        breakpoint value, produced by the same subtraction.
        """
        if not spans:
            return []

        ordered = sorted(spans)
        merged = [ordered[0]]
        for start, end in ordered[1:]:
            if start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        return merged

    # ── Per-constraint squared magnitudes ─────────────────────────────────────

    def _squared_magnitude(self, i: int, order: int) -> np.ndarray:
        """|f|^2 as one polynomial, for the derivative of the given order."""
        coefficients = self.generator.segment_poly(i, order)      # (K,3) local tau
        squared = np.zeros(1)
        for axis in range(coefficients.shape[1]):
            column = coefficients[:, axis]
            squared = np.polyadd(squared, np.polymul(column, column))
        return squared

    def _lateral_parts(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Lateral acceleration as a RATIONAL function, (numerator, denominator).

            a_lat^2 = |a|^2 - (a . v_hat)^2
                    = (|a|^2 |v|^2 - (a . v)^2) / |v|^2
                    = P(tau) / Q(tau)

        Both P and Q are polynomials, so the extrema and the crossings are still
        exact root-finds — the extrema satisfy P'Q - PQ' = 0 (one degree higher
        than the polynomial case), and a crossing of level L satisfies
        P - L^2 Q = 0. No sampling is required anywhere, which is why lateral
        acceleration is checked as exactly as the other four despite not being a
        polynomial.
        """
        velocity = self.generator.segment_poly(i, 1)
        acceleration = self.generator.segment_poly(i, 2)

        q = np.zeros(1)          # |v|^2
        r = np.zeros(1)          # a . v
        s = np.zeros(1)          # |a|^2
        for axis in range(3):
            v, a = velocity[:, axis], acceleration[:, axis]
            q = np.polyadd(q, np.polymul(v, v))
            r = np.polyadd(r, np.polymul(a, v))
            s = np.polyadd(s, np.polymul(a, a))

        p = np.polysub(np.polymul(s, q), np.polymul(r, r))
        return p, q

    # ── Exact analysis ────────────────────────────────────────────────────────

    def _analyse(self) -> tuple[dict[str, float],
                                dict[str, list[tuple[float, float]]],
                                tuple[np.ndarray, np.ndarray]]:
        """
        One pass over the segments, producing exact peaks, exact spans and the
        exact per-axis position extent.

        Done together rather than in three passes because every one of them
        needs the same segment polynomials, and segment_poly is the expensive
        call.
        """
        breaks = self.generator.breakpoints()
        peaks = {name: 0.0 for name in Violation.names()}
        spans: dict[str, list[tuple[float, float]]] = {
            name: [] for name in Violation.names()
        }
        low = np.full(3, np.inf)
        high = np.full(3, -np.inf)

        simple = (("speed", 1, self.limits.max_velocity),
                  ("accel", 2, self.limits.max_acceleration),
                  ("jerk", 3, self.limits.max_jerk))

        for i in range(breaks.size - 1):
            offset = float(breaks[i])
            width = float(breaks[i + 1] - breaks[i])

            for name, order, limit in simple:
                squared = self._squared_magnitude(i, order)
                peaks[name] = max(peaks[name],
                                  float(np.sqrt(self._extremum(squared, width))))
                if limit is not None:
                    spans[name] += self._spans(squared, limit, width, offset)

            self._analyse_lateral(i, width, offset, peaks, spans)
            self._analyse_volume(i, width, offset, spans, low, high)

        # Zone overshoot, derived from the EXACT extent rather than re-found.
        #
        # The crossing machinery in _analyse_volume locates WHERE the trajectory
        # leaves the box, but the deepest excursion is at the position extremum,
        # not at a crossing — evaluating at sub-interval midpoints gives a
        # plausible number that is simply too small (1.400 against a true
        # 1.416). The extent is already exact per axis, so the overshoot is a
        # subtraction rather than a second root-find.
        #
        # Per axis and unsigned: the figure is how far past the nearest wall,
        # which is what tells an author how much to widen the box.
        if self.limits.zone is not None:
            over_high = high - self.limits.zone.high
            over_low = self.limits.zone.low - low
            peaks["volume"] = float(max(0.0, over_high.max(), over_low.max()))

        for name in spans:
            spans[name] = self._merge(spans[name])

        return peaks, spans, (low, high)

    def _analyse_lateral(self, i: int, width: float, offset: float,
                         peaks: dict, spans: dict):
        """
        Lateral acceleration, via the rational form.

        DEGENERACY: a_lat is undefined at rest, where Q -> 0 and the ratio is
        0/0. Candidates below Epsilons.VELOCITY are discarded rather than
        evaluated — a stationary body has no lateral acceleration, and reporting
        one would flag every scenario that starts from rest, which with
        `clamped` endpoints is all of them.
        """
        limit = self.limits.max_lateral_acceleration
        p, q = self._lateral_parts(i)

        # Stationary points of P/Q.
        condition = np.polysub(np.polymul(np.polyder(p), q),
                               np.polymul(p, np.polyder(q)))
        candidates = np.concatenate(
            [[0.0, width], self._real_roots(condition, width)],
        )

        speed_squared = np.polyval(q, candidates)
        usable = speed_squared > ranges.Epsilons.VELOCITY ** 2
        if usable.any():
            values = np.polyval(p, candidates[usable]) / speed_squared[usable]
            peaks["lateral"] = max(peaks["lateral"],
                                   float(np.sqrt(max(values.max(), 0.0))))

        if limit is None:
            return

        # Crossings of level L: P - L^2 Q = 0.
        crossings = self._real_roots(np.polysub(p, limit ** 2 * q), width)
        edges = np.concatenate([[0.0], crossings, [width]])
        midpoints = (edges[:-1] + edges[1:]) / 2.0

        denominators = np.polyval(q, midpoints)
        moving = denominators > ranges.Epsilons.VELOCITY ** 2
        above = np.zeros(midpoints.size, dtype = bool)
        above[moving] = (np.polyval(p, midpoints[moving]) / denominators[moving]
                         > limit ** 2)

        spans["lateral"] += [(float(edges[k] + offset), float(edges[k + 1] + offset))
                             for k in range(above.size) if above[k]]

    def _analyse_volume(self, i: int, width: float, offset: float,
                        spans: dict, low: np.ndarray, high: np.ndarray):
        """
        Position extent and zone excursion SPANS.

        Does NOT compute peaks["volume"] — _analyse derives that from the extent
        once every segment has been seen, because the deepest excursion is at a
        position extremum rather than at a box crossing.

        PER AXIS, not by magnitude: a Zone is a box, so each axis is an
        independent interval and a body can sit well inside by distance while
        leaving on one axis.
        """
        coefficients = self.generator.segment_poly(i, 0)
        zone = self.limits.zone

        for axis in range(3):
            column = coefficients[:, axis]
            candidates = np.concatenate(
                [[0.0, width], self._real_roots(np.polyder(column), width)],
            )
            values = np.polyval(column, candidates)
            low[axis] = min(low[axis], float(values.min()))
            high[axis] = max(high[axis], float(values.max()))

        if zone is None:
            return

        for axis in range(3):
            column = coefficients[:, axis]
            for bound, sign in ((zone.low[axis], -1.0), (zone.high[axis], 1.0)):
                # Signed distance past the bound, so both walls use the same
                # crossing machinery: positive means outside.
                excursion = np.polysub(column * sign, np.array([bound * sign]))
                crossings = self._real_roots(excursion, width)
                edges = np.concatenate([[0.0], crossings, [width]])
                midpoints = (edges[:-1] + edges[1:]) / 2.0
                outside = np.polyval(excursion, midpoints) > 0.0

                spans["volume"] += [
                    (float(edges[k] + offset), float(edges[k + 1] + offset))
                    for k in range(outside.size) if outside[k]
                ]

    # ── Per-sample flags (§6.4) ───────────────────────────────────────────────

    def flags(self, t) -> np.ndarray:
        """
        (N,) uint8 bitmask, one per sample. Tells you WHICH SAMPLES, not
        WHETHER.

        GRID-DEPENDENT BY CONSTRUCTION. A violation entirely between two samples
        leaves every bit clear while report() still records it. Not a
        disagreement to be reconciled — see the module docstring.

        Violation.RATE is set from |omega| on these samples (C12): angular
        rate comes from the attitude generator, which has no structural
        interface, so samples are all there is.
        """
        t = np.asarray(t, dtype = float)
        out = np.zeros(t.size, dtype = np.uint8)
        limits = self.limits

        velocity = self.generator.velocity(t)
        speed = np.linalg.norm(velocity, axis = 1)

        if limits.max_velocity is not None:
            out[speed > limits.max_velocity] |= np.uint8(Violation.SPEED)

        acceleration = self.generator.acceleration(t)
        if limits.max_acceleration is not None:
            magnitude = np.linalg.norm(acceleration, axis = 1)
            out[magnitude > limits.max_acceleration] |= np.uint8(Violation.ACCEL)

        if limits.max_jerk is not None:
            magnitude = np.linalg.norm(self.generator.jerk(t), axis = 1)
            out[magnitude > limits.max_jerk] |= np.uint8(Violation.JERK)

        if limits.max_lateral_acceleration is not None:
            moving = speed > ranges.Epsilons.VELOCITY
            lateral = np.zeros(t.size)
            if moving.any():
                unit = velocity[moving] / speed[moving, None]
                along = np.einsum("ij,ij->i", acceleration[moving], unit)
                total = np.linalg.norm(acceleration[moving], axis = 1)
                lateral[moving] = np.sqrt(
                    np.maximum(total ** 2 - along ** 2, 0.0),
                )
            out[lateral > limits.max_lateral_acceleration] |= np.uint8(Violation.LATERAL)

        if limits.zone is not None:
            position = self.generator.position(t)
            outside = ((position < limits.zone.low)
                       | (position > limits.zone.high)).any(axis = 1)
            out[outside] |= np.uint8(Violation.VOLUME)

        if limits.max_angular_rate is not None:
            rate = self._angular_rate(t)
            out[rate > limits.max_angular_rate] |= np.uint8(Violation.RATE)

        return out

    def _angular_rate(self, t: np.ndarray) -> np.ndarray:
        """(N,) |omega| in rad/s. The magnitude is frame-free."""
        return np.linalg.norm(self.generator.angular_rate_world(t), axis = 1)

    @staticmethod
    def _sampled_spans(t: np.ndarray,
                       flagged: np.ndarray) -> list[tuple[float, float]]:
        """
        [first, last] time of each run of consecutive flagged samples.

        np.where on the flags, nothing more (C12): the spans are as fine as
        the grid and no finer.
        """
        index = np.flatnonzero(flagged)
        if index.size == 0:
            return []
        breaks = np.flatnonzero(np.diff(index) > 1)
        starts = np.concatenate(([index[0]], index[breaks + 1]))
        ends = np.concatenate((index[breaks], [index[-1]]))
        return [(float(t[a]), float(t[b])) for a, b in zip(starts, ends)]

    # ── The verdict (§6.5) ────────────────────────────────────────────────────

    def report(self, flags: np.ndarray, tier: str, grid_rate: float,
               t: np.ndarray) -> ConstraintReport:
        """
        The authoritative verdict, plus sample counts from `flags`.

        THE PEAKS AND SPANS ARE EXACT and come from segment_poly, not from
        `flags`. The flag array is passed in only so the report can say how many
        samples were affected and at what density — which is why `tier` and
        `grid_rate` travel with it (§6.6): a count is meaningless without the
        grid that produced it.

        So a report can name a violation that no sample in `flags` reached. That
        is the intended behaviour, and ConstraintReport.violated reads the exact
        verdict for exactly that reason.

        EXCEPT RATE (C12), which has no polynomial: its peak is the largest
        sampled |omega| on `t`, its spans are the runs of RATE bits in `flags`,
        and it is exceeded when any sample is. `t` is the grid `flags` was
        computed on.
        """
        t = np.asarray(t, dtype = float)
        if t.size != flags.size:
            raise ValueError(
                f"report: t has {t.size} samples and flags {flags.size}"
            )
        peaks, spans, extent = self._analyse()
        limits = self.limits

        rate = self._angular_rate(t)
        peaks["rate"] = float(rate.max()) if rate.size else 0.0
        rate_flagged = (flags & np.uint8(Violation.RATE)) != 0
        spans["rate"] = self._sampled_spans(t, rate_flagged)

        exceeded = Violation.NONE
        thresholds = (("speed", Violation.SPEED, limits.max_velocity),
                      ("accel", Violation.ACCEL, limits.max_acceleration),
                      ("lateral", Violation.LATERAL,
                       limits.max_lateral_acceleration),
                      ("jerk", Violation.JERK, limits.max_jerk))

        for name, bit, limit in thresholds:
            if limit is not None and peaks[name] > limit:
                exceeded |= bit

        if limits.zone is not None and peaks["volume"] > 0.0:
            exceeded |= Violation.VOLUME

        if limits.max_angular_rate is not None and rate_flagged.any():
            exceeded |= Violation.RATE

        return ConstraintReport(
            tier = tier,
            grid_rate = float(grid_rate),
            exceeded = exceeded,
            peaks = peaks,
            spans = spans,
            extent = extent,
            counts = {name: int(np.count_nonzero(flags & bit))
                      for name, bit in zip(Violation.names(),
                                           Violation.checked())},
            total_samples = int(flags.size),
            degenerate = limits.degenerate,
        )