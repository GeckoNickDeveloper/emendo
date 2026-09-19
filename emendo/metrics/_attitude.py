"""
Attitude error metrics (§11.1-11.3).

PLAIN ARRAYS ONLY (§2.3, §11.5). Nothing here imports sensors/, and nothing here
accepts an emendo type. A researcher who adopts these definitions must not be
made to adopt the framework — §11.5 calls the metric definitions the stated
contribution, and a metric that requires a Reference object is one nobody else
can use on their own recordings.

QUATERNIONS IN, (N,4), scalar first, world->body — matching
conventions.Quaternions and therefore matching what a published .npz carries and
what an estimator produces. Rotation objects are rebuilt internally, which costs
a little and buys the property above.

WHY THE DEFINITIONS MATTER MORE THAN THE CODE. Every function below is a few
lines; the substance is in what "converged" and "heading error" are taken to
mean, because the literature this library exists to make comparable does not
agree on either. Each choice is stated where it is made.
"""

# Imports
import numpy as np
from scipy.spatial.transform import Rotation

from ..constants import conventions, ranges

# Implementation
def _error_rotation(q_est: np.ndarray, q_ref: np.ndarray) -> Rotation:
    """
    The rotation taking the estimate to the reference.

    q_err = q_est^-1 * q_ref, so it is the correction an estimator would need to
    apply. Both inputs are world->body, so their composition is body->body — a
    pure error with no frame left in it.
    """
    estimated = Rotation.from_quat(np.atleast_2d(q_est), scalar_first = True)
    reference = Rotation.from_quat(np.atleast_2d(q_ref), scalar_first = True)
    return estimated.inv() * reference


def attitude_error(q_est: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
    """
    (N,) total attitude error in radians — the GEODESIC angle.

    The angle of the single rotation separating estimate from reference, which
    is the shortest path between two orientations. Not a sum of Euler
    differences: those are three coordinates of one rotation, they do not add,
    and near gimbal lock two of them explode while the actual error is small.

    SIGN-INVARIANT BY CONSTRUCTION. q and -q are the same rotation, so this is
    unaffected by the canonicalization conventions.Quaternions.SIGN_RULE
    applies — which is why a sign convention that flips mid-array still yields
    correct metrics while ruining plots.

    Always in [0, pi]: Rotation.magnitude returns the shorter of the two ways
    round.
    """
    return _error_rotation(q_est, q_ref).magnitude()


def tilt_error(q_est: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
    """
    (N,) the part of the error that a level is sensitive to, in radians.

    GEOMETRIC, NOT EULER. Apply the error rotation to the body's UP axis and
    measure how far it moves. That angle is the tilt error — the component an
    accelerometer can observe, because gravity gives an absolute reference for
    it.

    An Euler-based split (compare roll, compare pitch) is the common
    alternative and is worse in two ways: the components do not compose into the
    total, and both blow up near gimbal lock while the rotation itself is
    perfectly well behaved. The geometric version is defined everywhere.

    [VERIFIED: computed] A pure 10 deg yaw error gives tilt 0.000000; a pure
    10 deg roll error gives tilt 10.0000 — the two limiting cases the split
    exists to separate.

    DEPENDS ON THE BODY FRAME. conventions.Frames.BODY is FLU, so the up axis is
    body z. Under FRD it would be the down axis: the same angle by symmetry, so
    tilt survives a frame change, but heading_error below does not. The axis is
    read from the convention rather than hardcoded for that reason.
    """
    up_index = conventions.Frames.BODY_AXES.index("up")
    up = np.zeros(3)
    up[up_index] = 1.0

    error = _error_rotation(q_est, q_ref)
    moved = error.apply(np.tile(up, (len(error), 1)))

    # clip because a dot product of unit vectors can exceed 1 by float noise,
    # and arccos of 1+1e-16 is nan rather than 0.
    return np.arccos(np.clip(moved @ up, -1.0, 1.0))


def heading_error(q_est: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
    """
    (N,) the part of the error a level cannot see, in radians.

    THE HARD ONE, and the reason an AHRS needs a magnetometer. Rotation about
    the vertical leaves gravity unchanged, so an accelerometer gives no
    information about it at all — heading error is where an inertial-only
    solution drifts without bound.

    Computed as the residual: remove the tilt component from the error rotation
    and measure what remains about the up axis. Equivalently, the yaw of the
    error expressed in a tilt-free frame.

    NOT total minus tilt. Rotation angles do not subtract — composing two
    rotations of 10 degrees gives something between 0 and 20 depending on their
    axes. The residual is computed as a rotation, then measured.
    """
    up_index = conventions.Frames.BODY_AXES.index("up")
    up = np.zeros(3)
    up[up_index] = 1.0

    error = _error_rotation(q_est, q_ref)
    moved = error.apply(np.tile(up, (len(error), 1)))

    # The rotation that undoes the tilt: shortest arc from `moved` back to `up`.
    axis = np.cross(moved, up)
    norms = np.linalg.norm(axis, axis = 1)
    angles = np.arccos(np.clip(moved @ up, -1.0, 1.0))

    # Where the tilt is already zero the axis is undefined; the correction is
    # identity there, which is what a zero rotation vector gives.
    safe = norms > 1e-12
    rotvec = np.zeros((len(error), 3))
    rotvec[safe] = axis[safe] / norms[safe, None] * angles[safe, None]

    residual = Rotation.from_rotvec(rotvec) * error
    return residual.magnitude()


def convergence_time(error: np.ndarray, t: np.ndarray) -> float:
    """
    Seconds until the error settles, or nan if it never does.

    THE DEFINITION IS THE CONTRIBUTION (§11.2), and it is stricter than the one
    usually reported: convergence is the first instant from which the error
    stays below the threshold for a FULL WINDOW — not the first instant it dips
    below.

    A filter that touches 0.9 degrees and then diverges has not converged.
    Reporting the dip is the common error in the literature this library exists
    to make comparable, and it systematically flatters filters that oscillate.

    Returns nan rather than the duration when the error never settles. A
    sentinel large number would silently average into a mean; nan propagates and
    forces the caller to decide what a non-converging run means for their
    summary.

    [UNSOURCED] threshold and window come from MetricRanges — 1 degree and 1
    second. Conventional in the loose sense that comparable figures appear
    widely, but there is no standard to point at, and the private-dataset
    problem is exactly why no consensus exists.
    """
    error = np.asarray(error, dtype = float)
    t = np.asarray(t, dtype = float)

    threshold = ranges.MetricRanges.CONVERGENCE_THRESHOLD
    window = ranges.MetricRanges.CONVERGENCE_WINDOW

    below = error < threshold
    if not below.any():
        return float("nan")

    for i in range(error.size):
        if not below[i]:
            continue
        # Everything from here to the end of the window must stay below. A run
        # that ends inside the window has not demonstrated it, so the tail is
        # not counted as convergence.
        end = t[i] + window
        if t[-1] < end:
            return float("nan")
        span = (t >= t[i]) & (t <= end)
        if below[span].all():
            return float(t[i])

    return float("nan")


def steady_state_error(error: np.ndarray) -> float:
    """
    Mean error over the final fraction of the run, in radians.

    What the filter settles to once transients are gone — the figure that says
    how good a converged estimator actually is, as opposed to how fast it got
    there.

    A FRACTION, NOT A FIXED DURATION. Scenarios differ in length by orders of
    magnitude, and a fixed 5-second tail would be the whole run in one case and
    a rounding error in another. MetricRanges.STEADY_STATE_FRACTION is 0.2.

    [UNSOURCED], same standing as the convergence figures.
    """
    error = np.asarray(error, dtype = float)
    if error.size == 0:
        return float("nan")

    fraction = ranges.MetricRanges.STEADY_STATE_FRACTION
    start = max(0, int(error.size * (1.0 - fraction)))
    return float(np.mean(error[start:]))


def dynamic_error(error: np.ndarray, acc_kinematic_body: np.ndarray,
                  threshold: float) -> tuple[float, float]:
    """
    (static, dynamic) mean error, partitioned by how hard the body was
    accelerating.

    WHY THIS NEEDS acc_kinematic_body AND NOT SPECIFIC FORCE (§7.2, §11.2). An
    accelerometer reads specific force, which is ~1 g on a stationary body and
    ~0 in free fall — exactly backwards as a measure of how dynamic the motion
    is. Kinematic acceleration is gravity-free, so it says what the body is
    actually doing. That is why Reference carries a field no instrument
    produces.

    The partition matters because an AHRS behaves very differently in the two
    regimes: under acceleration the accelerometer no longer points at gravity,
    so tilt estimation degrades precisely when the filter has least help from
    elsewhere. A single averaged figure hides that entirely.

    `threshold` is in m/s^2 and is the CALLER's, not a constant. What counts as
    dynamic depends on the study — a walking pedestrian and an aerobatic
    aircraft do not share a boundary — and fixing one here would embed an
    assumption the corpus should be varying.

    Either half returns nan when no sample falls in it, rather than 0.0: a
    scenario with no dynamic phase has no dynamic error, and reporting zero
    would read as perfect performance.
    """
    error = np.asarray(error, dtype = float)
    magnitude = np.linalg.norm(np.asarray(acc_kinematic_body, dtype = float),
                               axis = 1)

    dynamic = magnitude > threshold
    static = ~dynamic

    return (
        float(np.mean(error[static])) if static.any() else float("nan"),
        float(np.mean(error[dynamic])) if dynamic.any() else float("nan"),
    )