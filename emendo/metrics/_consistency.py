"""
Optional metrics: gyroscope bias and consistency (§11.8, v1.3.0).

OPTIONAL BECAUSE THEY NEED A CLAIM. A filter that reports a bias estimate or a
covariance makes a claim the truth can check; one that does not is not
penalised, it is simply not measured here.

NEES CHECKS A COVARIANCE AGAINST THE ERROR IT CLAIMS TO BOUND:

    NEES_k = e_k^T · P_k^-1 · e_k

    e_k   rotation vector of q_est^-1 · q_ref: the error rotation of §11.1,
          world -> world, so its axis is a world direction (rad)
    P_k   the filter's covariance at sample k, in the WORLD frame (rad²)

A consistent filter averages NEES_DOF (3). Well below: it claims more error
than it makes (overcautious). Well above: it claims less (overconfident), which
is the dangerous one — a filter that trusts itself too much rejects the
measurements that would correct it.

THE FRAME IS THE CALLER'S BUSINESS. A filter declaring a body-frame covariance
has it rotated to the world frame before it reaches this function (§12).
"""

# Imports
import numpy as np

from ..constants import ranges
from ._attitude import _error_rotation

# Implementation
def bias_error(b_est: np.ndarray, b_ref: np.ndarray) -> np.ndarray:
    """
    (N,3) estimated minus true gyroscope bias, rad/s, body frame.

    SIGNED, per axis: a filter whose bias lags the true drift shows a constant
    sign, which a norm would hide. Reports add the norm beside the axes.
    """
    b_est = np.asarray(b_est, dtype = float)
    b_ref = np.asarray(b_ref, dtype = float)
    if b_est.shape != b_ref.shape or b_est.ndim != 2 or b_est.shape[1] != 3:
        raise ValueError(
            f"bias_error needs two (N,3) arrays; got {b_est.shape} and "
            f"{b_ref.shape}"
        )
    return b_est - b_ref


def nees(q_est: np.ndarray, q_ref: np.ndarray, P: np.ndarray) -> np.ndarray:
    """
    (N,) normalised estimation error squared, dimensionless.

    `P` is (N,3,3) or one (3,3) for every sample, world frame, rad². A singular
    P claims an exact axis; it is refused rather than inverted to infinity.

    SIGN-INVARIANT: e and -e give the same NEES, and q, -q the same e.
    """
    e = _error_rotation(q_est, q_ref).as_rotvec()
    P = np.asarray(P, dtype = float)
    if P.shape == (3, 3):
        P = np.broadcast_to(P, (e.shape[0], 3, 3))
    if P.shape != (e.shape[0], 3, 3):
        raise ValueError(
            f"P must be (3,3) or ({e.shape[0]},3,3); got {P.shape}"
        )
    try:
        solved = np.linalg.solve(P, e[:, :, None])[:, :, 0]
    except np.linalg.LinAlgError:
        raise ValueError("P is singular at some sample: NEES is undefined "
                         "for a covariance that claims an exact axis") from None
    return np.einsum("ni,ni->n", e, solved)


def summarize_nees(values: np.ndarray) -> dict[str, float]:
    """
    {"mean", "in_bounds"}: the mean NEES, and the fraction of samples inside
    the two-sided 95 % chi-square bounds for NEES_DOF (MetricRanges.NEES_BOUNDS).

    A consistent filter gives a mean near 3 and in_bounds near 0.95. nan for
    both when there are no samples, rather than a perfect-looking 0.
    """
    values = np.asarray(values, dtype = float)
    if values.size == 0:
        return {"mean": float("nan"), "in_bounds": float("nan")}
    low, high = ranges.MetricRanges.NEES_BOUNDS
    inside = (values >= low) & (values <= high)
    return {"mean": float(np.mean(values)), "in_bounds": float(np.mean(inside))}