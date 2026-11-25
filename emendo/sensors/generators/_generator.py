"""
The generation facade.

WHAT IT IS: one object holding the three resolved generators, exposing their
union as a flat interface. GroundTruth and ConstraintChecker both take a
Generator and neither needs to know which selectors produced it.

WHAT IT IS NOT: it owns no maps (§5.3 — those are GeneratorRegistry's, extracted
to break the config<->facade cycle), no physics, no grid, and no validation.
Everything it could reject was already rejected by GeneratorConfig.__post_init__
at deserialization.

§6.3 — CONSTRUCTION MUST NOT FAIL ON FEASIBILITY. A trajectory that violates its
own limits, a velocity_aligned attitude on a stationary body, an anchor in a
magnetic blackout zone: all construct fine and are reported downstream by
ConstraintChecker. The only failures here are structural — a selector that does
not resolve, a spline that cannot be solved — and those are config errors, not
feasibility judgements.

RATE-FREE (§5.2). No sample rate, no grid, no output length. The CALLER owns t.
The one exception is documented on angular_rate_world below.
"""

# Imports
import numpy as np
from scipy.spatial.transform import Rotation

from ._attitude_generator import AttitudeGenerator
from ._generator_config import GeneratorConfig
from ._generator_registry import GeneratorRegistry
from ._kinematic_generator import KinematicGenerator
from ._magnetic_generator import MagneticGenerator

# Implementation
class Generator:
    """
    Kinematics, attitude and magnetic field for one scenario.

    THE SOLVE HAPPENS ONCE, HERE. Constructing this is the expensive step;
    everything after is evaluation. studio relies on that — it builds one
    Generator and evaluates it at four grid densities (viewport, derivative
    plot, live tier, authoritative tier) without re-solving.
    """

    def __init__(self, config: GeneratorConfig):
        self.config: GeneratorConfig = config
        data = config.authored

        # ORDER IS LOAD-BEARING (§5.6). velocity_aligned derives heading from
        # the velocity direction, so the attitude generator may need the
        # kinematic one already built. Kinematic first, always.
        #
        # GeneratorRegistry.create_attitude enforces the dependency via
        # REQUIRES_KINEMATIC rather than trusting this ordering to be
        # maintained — an AttributeError deep inside a rotation call is a much
        # worse way to discover the order was swapped.
        self.kinematic_generator: KinematicGenerator = GeneratorRegistry.create_kinematic(
            config.kinematic, data, config,
        )
        self.attitude_generator: AttitudeGenerator = GeneratorRegistry.create_attitude(
            config.attitude, data, config, self.kinematic_generator,
        )
        self.magnetic_generator: MagneticGenerator = GeneratorRegistry.create_magnetic(
            config.magnetic, data, config,
        )

    # ── Rest phases (C5) ──────────────────────────────────────────────────────
    #
    # Every evaluation below takes RUN time t. The generators behind the
    # facade know only MOTION time, 0 .. motion_duration, so a rest is a clip:
    # before the motion the first pose, after it the last. Derivatives are
    # masked to zero in the rests, which the SUPPORTS_REST generators already
    # give at their ends but for jerk. Without a rest nothing is mapped at all,
    # so every array is what it was before rests existed.

    def motion_time(self, t) -> np.ndarray:
        """Run time -> motion time: shifted by the rest before, held at the
        ends. The identity without a rest."""
        t = np.asarray(t, dtype = float)
        rest = self.config.authored.rest
        if not rest.declared:
            return t
        if t.size and (t.min() < 0.0 or t.max() > self.duration):
            raise ValueError(
                f"t outside the run [0, {self.duration}]: "
                f"got [{t.min()}, {t.max()}]."
            )
        return np.clip(t - rest.before, 0.0, self.config.authored.motion_duration)

    def moving(self, t) -> np.ndarray:
        """
        (N,) bool: whether each t is in the motion rather than a rest. Each
        junction instant belongs to the segment that starts there (§6.4).
        """
        t = np.asarray(t, dtype = float)
        rest = self.config.authored.rest
        if not rest.declared:
            return np.ones(t.shape, dtype = bool)
        start = rest.before
        end = rest.before + self.config.authored.motion_duration
        return (t >= start) & ((t < end) if rest.after > 0.0 else (t <= end))

    def stillness(self, t) -> dict | None:
        """
        How still each declared rest is on the grid t (C5, C13), or None
        without a rest: {"before" | "after": {"seconds", "peak_angular_rate"
        (rad/s), "peak_acceleration" (kinematic, m/s^2)}}.

        Here, on the generator, so the run metadata (through GroundTruth) and
        studio's preview report the same figures from the same code. Both
        magnitudes are frame-free.
        """
        rest = self.config.authored.rest
        if not rest.declared:
            return None
        t = np.asarray(t, dtype = float)
        end = rest.before + self.config.authored.motion_duration
        windows = {"before": (rest.before, t < rest.before),
                   "after": (rest.after, t >= end)}
        out = {}
        for name, (seconds, inside) in windows.items():
            if seconds <= 0.0 or not inside.any():
                continue
            rate = np.linalg.norm(self.angular_rate_world(t[inside]), axis = 1)
            accel = np.linalg.norm(self.acceleration(t[inside]), axis = 1)
            out[name] = {"seconds": float(seconds),
                         "peak_angular_rate": float(rate.max()),
                         "peak_acceleration": float(accel.max())}
        return out

    def _still(self, t, values: np.ndarray) -> np.ndarray:
        """A derivative, zeroed in the rests."""
        if not self.config.authored.rest.declared:
            return values
        return np.where(self.moving(t)[:, None], values, 0.0)

    @property
    def duration(self) -> float:
        """
        Scenario extent in seconds, derived (§5.1), rests included.

        Delegated to AuthoredData rather than stored. The generator has no
        duration of its own — it is a map over whatever domain the keyframes
        define, and storing a copy would be a second source of truth a
        serializer would have to reconcile.
        """
        return self.config.authored.duration

    # ── Kinematics (§5.2) ─────────────────────────────────────────────────────

    def position(self, t) -> np.ndarray:
        """(N,3) ENU metres."""
        return self.kinematic_generator.position(self.motion_time(t))

    def velocity(self, t) -> np.ndarray:
        """(N,3) ENU m/s."""
        return self._still(t, self.kinematic_generator.velocity(self.motion_time(t)))

    def acceleration(self, t) -> np.ndarray:
        """
        (N,3) ENU m/s^2 — KINEMATIC acceleration, gravity-free.

        d^2x/dt^2 and nothing else. Gravity is added exactly once, in
        GroundTruth.evaluate (§7.1). A facade that quietly added it here would
        put two gravity terms in the pipeline and no test would obviously catch
        it.
        """
        return self._still(
            t, self.kinematic_generator.acceleration(self.motion_time(t)))

    def jerk(self, t) -> np.ndarray:
        """(N,3) ENU m/s^3. Piecewise constant at spline_order 3."""
        return self._still(t, self.kinematic_generator.jerk(self.motion_time(t)))

    # ── Structural interface (§5.2.1) ─────────────────────────────────────────
    #
    # Exposed because ConstraintChecker takes a Generator, not a
    # KinematicGenerator, and needs the polynomial form to find exact segment
    # extrema rather than grid-dependent sampled maxima. Attitude and magnetic
    # have no structural half — no constraint in §6.2 is defined over them.

    def breakpoints(self) -> np.ndarray:
        """
        (S+1,) knot times bounding S segments, in run time. A rest is one more
        segment at either end, so the exact checks cover the whole run.
        """
        knots = self.kinematic_generator.breakpoints()
        rest = self.config.authored.rest
        if not rest.declared:
            return knots
        parts = [knots + rest.before]
        if rest.before > 0.0:
            parts.insert(0, [0.0])
        if rest.after > 0.0:
            parts.append([self.duration])
        return np.concatenate(parts)

    def segment_poly(self, i: int, order: int) -> np.ndarray:
        """
        (K,3) coefficients of derivative `order` on segment `i`, highest degree
        first, in LOCAL time tau = t - breakpoints()[i]. A rest segment is
        the held position at order 0 and zero above it.
        """
        rest = self.config.authored.rest
        if not rest.declared:
            return self.kinematic_generator.segment_poly(i, order)
        motion = self.kinematic_generator.breakpoints().size - 1
        first = 1 if rest.before > 0.0 else 0
        if first <= i < first + motion:
            return self.kinematic_generator.segment_poly(i - first, order)
        if order > 0:
            return np.zeros((1, 3))
        held = 0.0 if i < first else self.config.authored.motion_duration
        return self.kinematic_generator.position(np.array([held]))

    # ── Attitude (§5.5) ───────────────────────────────────────────────────────

    def rotation(self, t) -> Rotation:
        """
        BODY -> WORLD rotation at each t.

        Note the direction, and that it is the INVERSE of what gets published:
        Reference.quat_ref is world->body, because that is what an estimator
        produces and therefore what it must be compared against. The inversion,
        and the quaternion order and sign conventions, are applied once in
        GroundTruth — a Rotation object has no sign to canonicalize until it
        becomes an array.
        """
        return self.attitude_generator.rotation(self.motion_time(t))

    def angular_rate_world(self, t) -> np.ndarray:
        """
        (N,3) ENU rad/s. WORLD frame.

        THE FRAME IS IN THE NAME (§5.5). A bare `angular_rate` is DEFECTS.md
        D3's exact shape: scipy's RotationSpline returns a BODY-frame rate
        (verified by probe), so an implementation that forgot to convert would
        hand GroundTruth a body-frame vector, which would then be rotated a
        SECOND time. The result looks like a plausible gyro bias.

        [CAVEAT] Under the velocity_aligned selector this one method is
        GRID-DEPENDENT — it fits a RotationSpline through rotations sampled at
        the caller's t, because a derived attitude has no analytic derivative.
        rotation() stays pure; the spline selector has no such caveat. This is
        the single documented departure from §5.2 in the project.
        """
        return self._still(
            t, self.attitude_generator.angular_rate_world(self.motion_time(t)))

    # ── Magnetic (§5.8) ───────────────────────────────────────────────────────

    def magnetic(self, position) -> np.ndarray:
        """
        (N,3) ENU microtesla, given (N,3) ENU position in metres.

        TAKES POSITION, NOT TIME. The field is a property of WHERE the body is;
        time enters only through the trajectory. That keeps the default
        anchor-lookup implementation from pretending to vary with t, and it
        makes a position-varying generator a new class rather than a new
        interface.

                Callers pass position(t), not t. GroundTruth does exactly that.

        The ambient field PLUS the scenario's enabled dipoles (ruling); the
        two halves are magnetic_generator.ambient and .disturbance.
        """
        return self.magnetic_generator.magnetic(position)

    def dipole_field(self, position) -> np.ndarray | None:
        """
        (N,3) ENU microtesla from the enabled dipoles alone, or None when the
        scenario declares none. Published as truth beside the total.
        """
        return self.magnetic_generator.disturbance(position)