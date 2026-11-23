"""
Field lines of the scenario's dipoles, for drawing (v1.2.0).

FOR DRAWING ONLY. The magnetometer reads the summed field (§5.10); nothing here
feeds a sample. The anchor field is left out by ruling: tens of uT everywhere,
it would bend every line into its own direction within centimetres.

SEEDS AT THE CENTRE (ruling). Each enabled dipole's central disc, through its
centre and perpendicular to its axis, holds `sections` circles at evenly spaced
radii, k R / (sections + 1), each with `lines` seeds evenly spaced in angle.
The angle origin is fixed — the direction perpendicular to the axis nearest Up,
or East when the axis is vertical — so a document always gives the same lines.
Evenly spaced radii do NOT make line density proportional to flux: this is a
drawing, not a measurement.

A LINE RUNS FROM ITS SEED TO THE NEXT CENTRAL DISC IT CROSSES (ruling).
Traced along B, it leaves through the north face, and stops where it next
crosses a dipole's central disc:
  - its own, once it has left its magnet: the loop is done. Through its seed
    (within one point's spacing), it ends exactly on the seed; a few
    millimetres off, as lines of a merged field generally are, the gap lies
    inside the magnet;
  - another dipole's: it stops inside that magnet, whose own lines draw on
    from there, so no flux is drawn twice. This is how merging shows.
Either way the end is `dipole`: inside a magnet, at its central disc. A line
that reaches no disc is also traced against B from its seed, and the two
halves joined; each half ends at a disc (`dipole`), farther than `reach` m from
every enabled dipole's surface (`reach`), or at LINE_POINTS or a null point
(`steps`).

THE PARAMETER IS NOT ARC LENGTH. The integrator advances a pseudo-time tau with
dx/dtau = s(x) B / |B|, s(x) the distance to the nearest dipole's surface,
floored at LINE_FLOOR of that dipole's size. Points are taken every LINE_STEP
of tau, so they are spaced LINE_STEP of the distance to the nearest surface:
fine near magnets, coarse far away. The path does not depend on s; only where
its points fall does.

EVERY LINE AT ONCE, IN STAGES. One solve_ivp system holds every line still
running, so each evaluation of the field is vectorised over all of them. A line
past `reach` or at a null point stops moving (its velocity is zero from there),
so it neither runs off nor costs the others accuracy. After each LINE_STAGE
points the ends are read off the samples, and lines that have ended leave the
system.
"""

# Imports
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from ...constants import physical
from ._dipole import Dipole

# Implementation
@dataclass(frozen = True, eq = False)
class FieldLine:
    """One traced line, its points ordered along B."""
    dipole: int                          # index in the scenario's dipole list
    ends: tuple[str, str]                # (start, end): dipole | reach | steps
    points: np.ndarray                   # (N,3) ENU m
    strength: np.ndarray                 # (N,) |B| of the enabled dipoles, uT


def trace_field_lines(dipoles: tuple[Dipole, ...], *, reach: float, lines: int,
                      sections: int) -> list[FieldLine]:
    """
    Every enabled dipole's lines, `sections` circles of `lines` seeds each, in
    the summed field of the enabled dipoles. Deterministic: the same dipoles
    and parameters give the same lines, bit for bit. Bounds on the parameters
    are the caller's to check (FieldLineRanges).
    """
    enabled = [(index, dipole) for index, dipole in enumerate(dipoles)
               if dipole.enabled]
    if not enabled:
        return []
    scene = _Scene([dipole for _, dipole in enabled], reach)
    seeds = np.vstack([_seeds(dipole, lines, sections) for _, dipole in enabled])
    owners = np.repeat(np.arange(len(enabled)), lines * sections)

    forward = scene.trace(seeds, owners, +1.0)
    open_ = [i for i, (_, end) in enumerate(forward) if end != "dipole"]
    backward = dict(zip(open_, scene.trace(seeds[open_], owners[open_], -1.0)
                        if open_ else ()))

    out = []
    for i, (points, end) in enumerate(forward):
        if end == "dipole":
            ends = ("dipole", "dipole")
        else:
            behind, start = backward[i]
            points = np.vstack([behind[:0:-1], points])
            ends = (start, end)
        out.append(FieldLine(dipole = enabled[owners[i]][0], ends = ends,
                             points = points, strength = scene.strength(points)))
    return out


def _seeds(dipole: Dipole, lines: int, sections: int) -> np.ndarray:
    """(sections * lines, 3) ENU m on the central disc, circle by circle from
    the inside out."""
    axis = dipole.axis
    up, east = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
    reference = up if abs(axis @ up) < 1.0 - 1.0e-12 else east
    first = reference - (reference @ axis) * axis
    first /= np.linalg.norm(first)
    second = np.cross(axis, first)
    radii = dipole.radius * np.arange(1, sections + 1) / (sections + 1)
    angles = 2.0 * np.pi * np.arange(lines) / lines
    return np.array([dipole.centre + r * (np.cos(phi) * first + np.sin(phi) * second)
                     for r in radii for phi in angles])


class _Scene:
    """The enabled dipoles, vectorised over points."""

    def __init__(self, dipoles: list[Dipole], reach: float):
        self.dipoles = dipoles
        self.reach = reach
        self.sizes = np.array([max(d.length, d.diameter) for d in dipoles])
        self.centres = np.array([d.centre for d in dipoles])
        self.axes = np.array([d.axis for d in dipoles])
        self.radii = np.array([d.radius for d in dipoles])
        self.halves = np.array([0.5 * d.length for d in dipoles])

    # ── Per point ─────────────────────────────────────────────────────────────

    def fields(self, x: np.ndarray) -> np.ndarray:
        """(D,N,3) each enabled dipole's field at (N,3) points, uT."""
        return np.array([dipole.field(x) for dipole in self.dipoles])

    def strength(self, x: np.ndarray) -> np.ndarray:
        """(N,) |B| of the summed field, uT."""
        return np.linalg.norm(self.fields(x).sum(axis = 0), axis = 1)

    def frames(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(D,N) twice: each point's signed position along each dipole's axis
        from its centre, and its distance from that axis, m."""
        offset = x[None] - self.centres[:, None]
        z = np.einsum("dnk,dk->dn", offset, self.axes)
        rho = np.linalg.norm(offset - z[..., None] * self.axes[:, None], axis = 2)
        return z, rho

    def surfaces(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(D,N) twice, m: each point's distance to each dipole from outside
        (0 inside it: what `reach` measures), and its distance to that
        dipole's nearest face or wall either way (what the step follows)."""
        z, rho = self.frames(x)
        z = np.abs(z)
        a, b = self.radii[:, None], self.halves[:, None]
        outside = np.hypot(np.maximum(rho - a, 0.0), np.maximum(z - b, 0.0))
        inside = (rho <= a) & (z <= b)
        return outside, np.where(inside, np.minimum(a - rho, b - z), outside)

    # ── Tracing ───────────────────────────────────────────────────────────────

    def trace(self, seeds: np.ndarray, owners: np.ndarray, sign: float) -> list:
        """(points, end) per seed: traced along (sign +1) or against (-1) B,
        LINE_STAGE points at a time, until it ends or LINE_POINTS."""
        total = physical.Dipoles.LINE_POINTS
        stage = physical.Dipoles.LINE_STAGE
        samples = [seed[None] for seed in seeds]
        results = [None] * len(seeds)
        running = np.arange(len(seeds))
        taken = 1
        while running.size and taken < total:
            count = min(stage, total - taken)
            states = np.array([samples[i][-1] for i in running])
            advanced = self._advance(states, sign, count)
            taken += count
            still = []
            for j, i in enumerate(running):
                samples[i] = np.vstack([samples[i], advanced[j]])
                results[i] = self._ended(samples[i], seeds[i], owners[i])
                if results[i] is None:
                    still.append(i)
            running = np.array(still, dtype = int)
        for i in running:
            results[i] = (samples[i], "steps")
        return results

    def _advance(self, states: np.ndarray, sign: float, count: int) -> np.ndarray:
        """(n, count, 3): `count` more points of each line from its state."""
        step = physical.Dipoles.LINE_STEP
        tolerance = physical.Dipoles.LINE_TOLERANCE
        t_eval = step * np.arange(count + 1)
        solution = solve_ivp(self._velocity(sign), (0.0, t_eval[-1]),
                             states.ravel(), method = "DOP853", t_eval = t_eval,
                             rtol = tolerance,
                             atol = tolerance * self.sizes.min())
        return solution.y.reshape(len(states), 3, count + 1).transpose(0, 2, 1)[:, 1:]

    def _velocity(self, sign: float):
        floor = physical.Dipoles.LINE_FLOOR
        null = physical.Dipoles.LINE_NULL

        def velocity(_, y):
            x = y.reshape(-1, 3)
            each = self.fields(x)
            total = each.sum(axis = 0)
            norm = np.linalg.norm(total, axis = 1)
            outside, surfaces = self.surfaces(x)
            nearest = surfaces.argmin(axis = 0)
            columns = np.arange(len(x))
            speed = np.maximum(surfaces[nearest, columns],
                               floor * self.sizes[nearest])
            moving = ((outside.min(axis = 0) <= self.reach)
                      & (norm > null * np.linalg.norm(each, axis = 2).sum(axis = 0)))
            unit = total / np.where(norm > 0.0, norm, 1.0)[:, None]
            return np.where(moving[:, None], sign * speed[:, None] * unit,
                            0.0).ravel()
        return velocity

    # ── Ends ──────────────────────────────────────────────────────────────────

    def _ended(self, samples: np.ndarray, seed: np.ndarray, own: int):
        """(points, end) if the line has ended within its samples, else None.
        The earliest end wins."""
        outside, _ = self.surfaces(samples)
        found = {}

        beyond = np.flatnonzero(outside.min(axis = 0) > self.reach)
        if beyond.size:
            k = int(beyond[0])
            found[k] = (samples[:k + 1], "reach")
        still = np.flatnonzero(np.all(samples[1:] == samples[:-1], axis = 1))
        if still.size:                                       # a null point
            k = int(still[0])
            found.setdefault(k, (samples[:k + 1], "steps"))

        crossing = self._disc(samples, seed, own, outside[own])
        if crossing is not None:
            k, point = crossing
            found.setdefault(k, (np.vstack([samples[:k], point]), "dipole"))

        return found[min(found)] if found else None

    def _disc(self, samples: np.ndarray, seed: np.ndarray, own: int,
              outside_own: np.ndarray):
        """(k, point): the first crossing of a dipole's central disc, between
        samples k-1 and k, and where it crosses; None without one. The own
        disc counts once the line has left its magnet, and a crossing through
        the seed (within one point's spacing) lands exactly on it."""
        z, _ = self.frames(samples)
        left = np.flatnonzero(outside_own > 0.0)
        best = None
        for d in range(len(self.dipoles)):
            below = z[d] < 0.0
            ks = np.flatnonzero(below[1:] != below[:-1]) + 1
            if d == own:
                ks = ks[ks > left[0]] if left.size else ks[:0]
            for k in ks:
                if best is not None and k >= best[0]:
                    break
                fraction = z[d, k - 1] / (z[d, k - 1] - z[d, k])
                point = samples[k - 1] + fraction * (samples[k] - samples[k - 1])
                rho = np.linalg.norm((point - self.centres[d])
                                     - ((point - self.centres[d]) @ self.axes[d])
                                     * self.axes[d])
                if rho < self.radii[d]:
                    best = (int(k), point, d)
                    break
        if best is None:
            return None
        k, point, d = best
        spacing = np.linalg.norm(samples[1] - samples[0])
        if d == own and np.linalg.norm(point - seed) < spacing:
            point = seed.copy()
        return k, point