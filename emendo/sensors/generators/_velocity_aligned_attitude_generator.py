# emendo/sensors/generators/_velocity_aligned_attitude_generator.py
"""Attitude derived from the trajectory. selector = "velocity_aligned"."""

# Imports
from __future__ import annotations
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation, RotationSpline

from ...constants import conventions, ranges
from ._attitude_generator import AttitudeGenerator
from ._authored_data import AuthoredData
from ._kinematic_generator import KinematicGenerator

if TYPE_CHECKING:
    # Annotation only. GeneratorConfig imports GeneratorRegistry, which imports
    # this module — a real import here would close that loop. No generator ever
    # CALLS into the config, so the dependency was never real.
    from ._generator_config import GeneratorConfig

# Implementation
class VelocityAlignedAttitudeGenerator(AttitudeGenerator):
    """
    Body x-axis along the velocity vector; roll authored on top.

    THE AIRCRAFT CASE. Heading and pitch come from where the body is GOING, not
    from what an author wrote — which is what makes a coordinated turn or a
    climb correct without hand-authoring the attitude to match. Only roll is
    authored: it is the one degree of freedom the trajectory does not fix.

    READS COLUMN 0 ONLY of the attitude timeline. Columns 1 and 2 (pitch, yaw)
    are ignored, because the trajectory supplies them. Leaving them at zero is
    conventional; leaving stale values there is harmless.

    REQUIRES THE KINEMATIC GENERATOR. The only generator in the project with a
    cross-dependency, which is why AttitudeGenerator takes an optional
    `kinematic` argument and why Generator.__init__ must build kinematic first.

    ────────────────────────────────────────────────────────────────────────────
    NOT USABLE FOR A STATIONARY BODY. With zero velocity, acceleration and jerk
    the fallback chain below reaches identity at every sample, so attitude
    becomes authored roll about a fixed frame. That is well-defined and useless:
    a body that rotates in place must use the "spline" selector, which is what
    the two selectors exist to divide between them.

    REST PHASES INCLUDED. The same collapse happens wherever a moving scenario
    pauses: while the body is at rest the attitude is the fallback's, not the
    one the author meant. Scenarios with rest phases need an interpolated
    attitude: "clamped_spline", the only one a declared rest accepts (C5).

    Deliberately NOT raised here. "Stationary" is not binary — a trajectory
    moving 1 mm over 10 s is technically moving and practically not — so any
    threshold would be arbitrary, and a scenario just above it would derive
    attitude from numerical noise, which is worse than an obviously-wrong
    identity. §6.3 also forbids Generator.__init__ failing on feasibility
    grounds, and whether a solved trajectory is stationary is not knowable at
    config time. ConstraintChecker (Tier 6) is the natural home for a
    non-fatal "velocity_aligned with negligible motion" finding.
    ────────────────────────────────────────────────────────────────────────────
    """

    REQUIRES_KINEMATIC = True
    #: Roll only. Heading and pitch come from the velocity direction (§5.6), so
    #: columns 1 and 2 of the attitude timeline are read by nothing.
    AUTHORED_COLUMNS = ("roll",)

    #: Fraction of |v| along world up beyond which the reference axis switches.
    #:
    #: [UNSOURCED] ~84 degrees from horizontal. Chosen so ordinary climbs and
    #: dives never reach it and only near-vertical flight does.
    _VERTICAL_THRESHOLD = 0.995

    def __init__(self, data: AuthoredData, config: GeneratorConfig,
                 kinematic: KinematicGenerator | None = None):
        super().__init__(data, config, kinematic)

        if kinematic is None:                       # belt and braces; the
            raise ValueError(                       # registry checks this too
                "VelocityAlignedAttitudeGenerator requires a KinematicGenerator"
            )

        # Roll is interpolated in ANGLE space, unlike the spline generator's
        # attitude. Safe here because roll is a single scalar with no gimbal
        # structure — the pathologies of componentwise Euler interpolation come
        # from three coupled angles, not one.
        self._roll_t = data.attitude.t
        self._roll = data.attitude.values[:, 0]     # degrees, column 0 only

        self._domain: tuple[float, float] = (
            float(data.attitude.t[0]), float(data.attitude.t[-1])
        )

        # Cache for the derived rate spline; see angular_rate_world.
        self._rate_spline: RotationSpline | None = None

    def _check_domain(self, t) -> np.ndarray:
        t = np.asarray(t, dtype = float)
        low, high = self._domain
        if t.size and (t.min() < low or t.max() > high):
            raise ValueError(
                f"t outside the attitude knot span [{low}, {high}]: "
                f"got [{t.min()}, {t.max()}]."
            )
        return t

    # ── Direction ─────────────────────────────────────────────────────────────

    def _forward(self, t: np.ndarray) -> np.ndarray:
        """
        (N,3) unit vectors the body x-axis points along.

        THE FALLBACK CHAIN (§5.6). Velocity is undefined as a direction when the
        body is at rest, so it falls down the derivative chain per sample:

            |v| > FALLBACK_VELOCITY      -> velocity direction
            |a| > FALLBACK_ACCELERATION  -> acceleration direction
            |j| > FALLBACK_JERK          -> jerk direction
            otherwise                    -> world x (arbitrary but defined)

        POINTWISE, not per-trajectory. A trajectory starting from rest uses the
        acceleration direction for its first samples and the velocity direction
        thereafter, with the two agreeing in the limit — acceleration is where
        velocity is about to point. The transition is therefore continuous in
        practice even though the branch is not.

        The epsilons live in constants (§2.7) and are deliberately well above
        float noise and well below anything physically meaningful.
        """
        eps = ranges.Epsilons
        forward = np.zeros((t.size, 3), dtype = float)
        remaining = np.ones(t.size, dtype = bool)

        for values, floor in (
            (self.kinematic.velocity(t),     eps.FALLBACK_VELOCITY),
            (self.kinematic.acceleration(t), eps.FALLBACK_ACCELERATION),
            (self.kinematic.jerk(t),         eps.FALLBACK_JERK),
        ):
            if not remaining.any():
                break
            norms = np.linalg.norm(values, axis = 1)
            usable = remaining & (norms > floor)
            forward[usable] = values[usable] / norms[usable, None]
            remaining &= ~usable

        # Nothing moved, at any derivative order. World x — arbitrary, but
        # defined and deterministic. See the class docstring: this is the
        # stationary case, and the selector is the wrong one for it.
        forward[remaining] = np.array([1.0, 0.0, 0.0])
        return forward

    def _reference(self, forward: np.ndarray) -> np.ndarray:
        """
        (N,3) the axis the frame is built against, per sample.

        World UP normally: at zero roll the body y-axis is then horizontal,
        which is what "wings level" means.

        THE DEGENERACY. Up is useless when the body is flying straight up or
        straight down — it is then parallel to forward, their cross product
        vanishes, and the frame is undefined. Physically, heading IS undefined
        there: every choice is equally arbitrary.

        v1 SWITCHES to world north past _VERTICAL_THRESHOLD. Deterministic and
        POINTWISE, which is what matters — §5.2 makes the generator a pure map
        from t, and studio evaluates the same generator at four grid densities.
        A rule depending on neighbouring samples, or on hysteresis carried
        across calls, would give different attitudes at different densities and
        the authoritative constraint check would disagree with the live one for
        reasons unrelated to resolution.

        COST: the frame jumps at the threshold, which a gyro reads as an
        impulse. Accepted for v1. A scenario spending real time near vertical
        should use the "spline" selector, and the discontinuity is a reasonable
        way to discover that.

        [UPGRADE, not implemented] Slerp between the two constructions across a
        transition band. Continuous, still pointwise, still pure — strictly
        better, just more code. The stateful version of the same idea
        (hysteresis, "momentum") is NOT available: it would break purity.

        [REJECTED] A rotation-minimizing frame transported from t=0 has no
        degeneracy at all and is the genuinely correct answer, but it is
        path-dependent — an integral along the trajectory — which is far more
        machinery than v1 warrants and would itself break the pure-map property
        unless carefully cached.
        """
        up = np.array([0.0, 0.0, 1.0])          # ENU
        north = np.array([0.0, 1.0, 0.0])

        vertical = np.abs(forward @ up) > self._VERTICAL_THRESHOLD
        reference = np.tile(up, (forward.shape[0], 1))
        reference[vertical] = north
        return reference

    # ── Interface ─────────────────────────────────────────────────────────────

    def rotation(self, t) -> Rotation:
        """
        BODY -> WORLD rotation at each t.

        Frame construction, in order:
            x = forward                      (velocity, or the fallback)
            y = normalize(reference x x)     LEFT, horizontal at zero roll
            z = x x y                        UP, completing the triad

        FLU, matching conventions.Frames.BODY — not the aerospace FRD. The
        cross-product ORDER is what decides this: up x forward gives left,
        forward x up would give right. Swapping it mirrors the body frame and
        inverts every gyro sign, which is plausible-looking data no magnitude
        check would catch.

        [VERIFIED: probed] Flying east level, the triad comes out
        x=(1,0,0), y=(0,1,0)=north=left, z=(0,0,1)=up.
        """
        t = self._check_domain(t)

        forward = self._forward(t)
        reference = self._reference(forward)

        left = np.cross(reference, forward)
        left /= np.linalg.norm(left, axis = 1, keepdims = True)
        upward = np.cross(forward, left)

        # Columns are the body axes expressed in world coordinates, which is
        # exactly the body->world matrix.
        #
        # [VERIFIED: probed] Rotation.from_matrix leaves this triad untouched
        # (2.2e-16), so no silent re-orthonormalization is occurring.
        matrices = np.stack([forward, left, upward], axis = -1)
        base = Rotation.from_matrix(matrices)

        # Authored roll, about the BODY x-axis.
        #
        # roll[:, None] because from_euler reads the LAST dimension as the
        # sequence axes: a 1-D (N,) array is taken as one rotation with N axes,
        # not N rotations about one axis. (N,1) is the correct spelling for a
        # single-character sequence.
        roll = np.interp(t, self._roll_t, self._roll)
        return base * Rotation.from_euler("x", roll[:, None], degrees = True)

    def angular_rate_world(self, t) -> np.ndarray:
        """
        (N,3) ENU rad/s. WORLD frame.

        NO ANALYTIC DERIVATIVE EXISTS HERE. The attitude is derived pointwise
        from the trajectory through a normalization, a cross product and a
        branch, so there is no closed form to differentiate — unlike the spline
        generator, where the rate comes from the same interpolant as the
        rotation.

        So the rotations are sampled at the CALLER's t, a RotationSpline is
        fitted through them, and its derivative is taken. Two consequences worth
        being explicit about:

        1. THE RATE IS AN APPROXIMATION, not the exact derivative of rotation().
           It converges as the grid refines, and it is smooth rather than the
           noisy result finite differencing would give. Approximate-and-smooth
           beats exact-and-noisy for a gyro channel, which is what this feeds.

        2. IT IS GRID-DEPENDENT. rotation() is a pure map from t; this is not
           quite — a coarse grid gives a slightly different rate than a fine one
           at the same instant. That is a real departure from §5.2's purity, it
           is confined to this one method on this one selector, and it is the
           price of a derived attitude. The spline selector has no such caveat.

        [VERIFIED: probed, scipy 1.17.1] RotationSpline(t, 1) returns a
        BODY-frame rate. Undocumented; §5.5 flags it as DEFECTS.md D3's shape.
        A body tilted 90 deg about x has its y-axis along world z, so a 1 rad/s
        spin about WORLD z reads as (0,1,0) rather than (0,0,1). Applying the
        body->world rotation recovers it to 2.7e-14.
        """
        t = self._check_domain(t)
        if t.size < 2:
            return np.zeros((t.size, 3), dtype = float)

        rotations = self.rotation(t)
        spline = RotationSpline(t, rotations)
        body_rate = spline(t, 1)
        return np.atleast_2d(rotations.apply(body_rate))