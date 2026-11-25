"""
Kinematic generation interface.

TWO HALVES, BOTH REQUIRED (§5.2.1).

SAMPLED — position/velocity/acceleration/jerk. "What is the state at these
times." This is what GroundTruth consumes.

STRUCTURAL — breakpoints/segment_poly. "What is the spline, as polynomials."
This is what ConstraintChecker consumes, and it is the reason the interface is
not just the sampled half.

WHY THE STRUCTURAL HALF EXISTS. Sampling a trajectory and taking a max is
GRID-DEPENDENT: a peak between two samples is invisible, so a coarse check and a
fine check legitimately disagree and neither is authoritative. With the segment
polynomial in hand, ConstraintChecker root-finds the derivative per segment and
gets the EXACT extremum, independent of any grid. That is what makes §6.6's
authoritative tier a different KIND of answer rather than a finer version of the
live one.

§14 warns this is expensive to retrofit, and the reason is directional:
ConstraintChecker is built on these two methods, so adding them later means
revisiting every implementation AND the checker. Write them now even though
nothing calls them until Tier 6.

RATE-FREE (§5.2). A generator is a pure map from time to state. It holds no
grid, no sample rate and no output length — the CALLER owns t. Two calls with
the same t give the same answer; the object accumulates nothing.
"""

# Imports
from __future__ import annotations
from typing import TYPE_CHECKING
from abc import ABC, abstractmethod

import numpy as np

from ._authored_data import AuthoredData

if TYPE_CHECKING:
    # Annotation only. GeneratorConfig imports GeneratorRegistry, which imports
    # this module — a real import here would close that loop. No generator ever
    # CALLS into the config, so the dependency was never real.
    from ._generator_config import GeneratorConfig

# Implementation
class KinematicGenerator(ABC):
    """
    Position and its three derivatives, in the ENU world frame.

    ALL FOUR DERIVATIVES ARE REQUIRED, including jerk. §6.2 makes max_jerk a
    constraint, so a generator that cannot report jerk cannot be checked. An
    implementation whose underlying form is only twice differentiable must say
    so by raising, not by returning zeros.
    """

    #: Spline orders this implementation supports. §5.3 — the class that
    #: resolves a selector is the thing that knows its own capabilities, so
    #: there is no global SPLINE_ORDERS list. GeneratorConfig.__post_init__
    #: validates against this, and Capabilities reflects it so studio's order
    #: dropdown changes when the generator selector changes.
    SUPPORTED_ORDERS: tuple[int, ...] = ()

    #: Endpoint conditions this implementation supports (§4.2). Declared per
    #: class for the same reason as SUPPORTED_ORDERS (§5.3): "natural" is
    #: unambiguous at k=3 but needs TWO derivative orders at k=5, where the
    #: literature disagrees on which. Rather than invent a convention, v1
    #: supports clamped only and the restriction lifts per class when a k=5
    #: convention is chosen.
    #:
    #: Validated against by GeneratorConfig.__post_init__, and reflected by
    #: Capabilities so studio greys out what a selector cannot do.
    SUPPORTED_ENDPOINTS: tuple[str, ...] = ()

    #: Whether a rest phase may be glued to this generator's ends (C5): only
    #: one whose clamped ends stop velocity AND acceleration joins a held pose
    #: without a step. Checked by GeneratorConfig, reflected by Capabilities.
    SUPPORTS_REST: bool = False

    def __init__(self, data: AuthoredData, config: GeneratorConfig):
        self.data: AuthoredData = data
        self.config: GeneratorConfig = config

    @classmethod
    def minimum_keyframes(cls, order: int) -> int:
        """
        Fewest position keyframes this implementation needs at `order`.

        A b-spline of degree k needs k+1 control points, so the default is
        order + 1. Overridable: a closed-form or piecewise-analytic generator
        may need fewer, and an implementation with extra boundary conditions may
        need more.

        Called by GeneratorConfig.__post_init__ (§5.4), so the shortage is
        rejected at DESERIALIZATION rather than surfacing as a scipy exception
        inside Generator.__init__.
        """
        return order + 1

    # ── Sampled half ──────────────────────────────────────────────────────────

    @abstractmethod
    def position(self, t) -> np.ndarray:
        """(N,3) ENU metres."""

    @abstractmethod
    def velocity(self, t) -> np.ndarray:
        """(N,3) ENU m/s."""

    @abstractmethod
    def acceleration(self, t) -> np.ndarray:
        """
        (N,3) ENU m/s^2 — KINEMATIC acceleration, gravity-free.

        This is d^2x/dt^2 and nothing else. Gravity is added exactly once, in
        GroundTruth.evaluate (§7.1), which is also the only place a world->body
        rotation happens. A generator that returned specific force would put a
        second gravity term in the pipeline and no test would obviously catch
        it.
        """

    @abstractmethod
    def jerk(self, t) -> np.ndarray:
        """(N,3) ENU m/s^3."""

    # ── Structural half (§5.2.1) ──────────────────────────────────────────────

    @abstractmethod
    def breakpoints(self) -> np.ndarray:
        """
        (S+1,) knot times bounding S segments, strictly increasing.

        breakpoints()[0] is 0.0 and breakpoints()[-1] is the duration. These are
        the times at which the polynomial form CHANGES, which is not necessarily
        the authored keyframe times — a generator may insert knots.
        """

    @abstractmethod
    def segment_poly(self, i: int, order: int) -> np.ndarray:
        """
        Polynomial coefficients of derivative `order` on segment `i`.

        Returns (K,3): K coefficients per ENU axis, HIGHEST DEGREE FIRST, in
        np.polyval order. `order` is the derivative — 0 position, 1 velocity,
        2 acceleration, 3 jerk.

        The polynomial is in LOCAL time: tau = t - breakpoints()[i], with
        tau in [0, breakpoints()[i+1] - breakpoints()[i]]. Local rather than
        global because global-time coefficients lose precision badly on long
        trajectories, and the checker root-finds on these.

        CONSISTENCY IS A CONTRACT: evaluating this polynomial must agree with
        the sampled method of the same order, to float precision, everywhere on
        the segment. Two paths to the same number is exactly the arrangement
        that goes quietly wrong, so tests assert agreement per generator rather
        than trusting it.
        """