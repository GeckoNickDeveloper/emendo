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
    apply. Both inputs are world->body: q_ref takes a world vector into the
    body, q_est^-1 takes it back out, so the composition is WORLD->WORLD. Its
    axis is a world direction, which is what lets tilt be measured about world
    up and the blind axis about the world field.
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

    GEOMETRIC, NOT EULER. Apply the error rotation to the WORLD's up axis and
    measure how far it moves. That angle is the tilt error — the component an
    accelerometer can observe, because gravity gives an absolute reference for
    it. The error rotation is world->world (_error_rotation), so the axis is a
    world one.

    An Euler-based split (compare roll, compare pitch) is the common
    alternative and is worse in two ways: the components do not compose into the
    total, and both blow up near gimbal lock while the rotation itself is
    perfectly well behaved. The geometric version is defined everywhere.

    [VERIFIED: computed] A pure 10 deg yaw error gives tilt 0.000000; a pure
    10 deg roll error gives tilt 10.0000 — the two limiting cases the split
    exists to separate.

    THE INDEX COMES FROM BODY_AXES, THE AXIS IS WORLD UP. FLU and ENU put up on
    the same index (z), so the body convention names the world axis too. Under
    FRD the index would point down: the same angle by symmetry, so tilt
    survives a frame change, but heading_error below does not. The index is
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


def field_error_split(q_est: np.ndarray, q_ref: np.ndarray,
                      field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    (blind, corrected), each (N,) in radians: the error split about the field.

    THE MAGNETOMETER'S OWN BLIND SPOT. A magnetometer sees the field direction
    and nothing about rotation around it, so an error about the field is the
    one it cannot correct, wherever the field points. heading_error asks the
    same question about the vertical, which is the right axis only at the
    magnetic equator; this asks it about the field itself.

    TWIST AND SWING. The error rotation (world->world, _error_rotation) is
    split into a twist about the unit field direction and the swing that
    remains:

    - blind: the twist angle, SIGNED, in (-pi, pi]. Positive is
      counter-clockwise about the field. The sign is kept because a constant
      offset is a finding (a filter biased about the field), which a magnitude
      would hide; reports summarize |blind| and add its mean.
    - corrected: the swing angle, in [0, pi]. It equals how far the error
      rotation moves the field direction, because the twist leaves it fixed.

    SIGN-INVARIANT like attitude_error: q and -q give the same twist, because
    the doubled half-angle is wrapped back into (-pi, pi].

    `field` is ENU, (3,) or (N,3), any non-zero magnitude: only its direction
    is used. evaluate passes the undisturbed anchor field (magnetic_reference).
    When the error is a half-turn about an axis perpendicular to the field the
    twist is undefined; it is reported as 0 and the swing as pi.
    """
    field = np.asarray(field, dtype = float)
    norms = np.linalg.norm(field, axis = -1, keepdims = True)
    if np.any(norms == 0.0):
        raise ValueError("field_error_split needs a non-zero field")
    direction = field / norms

    error = _error_rotation(q_est, q_ref)
    q = error.as_quat(scalar_first = True)
    along = np.sum(q[:, 1:] * direction, axis = -1)

    blind = 2.0 * np.arctan2(along, q[:, 0])
    blind = np.angle(np.exp(1j * blind))              # wrap into (-pi, pi]

    moved = error.apply(np.broadcast_to(direction, (len(error), 3)))
    dot = np.sum(moved * direction, axis = -1)
    corrected = np.arccos(np.clip(dot, -1.0, 1.0))

    return blind, corrected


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

    # Each instant holds if the error stays below up to a full window later. A
    # run that ends inside the window has not demonstrated it, so the tail is
    # not counted as convergence. Counting the samples above the threshold
    # (cumulative sum) checks every instant at once: O(n), not O(n^2).
    above = np.concatenate(([0], np.cumsum(~below)))
    end = np.searchsorted(t, t + window, side = "right")    # first sample past each window
    held = below & (t + window <= t[-1]) & (above[end] == above[:-1])
    first = np.flatnonzero(held)
    return float(t[first[0]]) if first.size else float("nan")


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