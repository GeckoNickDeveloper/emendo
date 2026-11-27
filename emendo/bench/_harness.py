"""
The loop one filter is scored through (§12, v1.3.0).

THE HARNESS OWNS THE LOOP. A filter receives its start, then one sample at a
time, in order: no filter sees the future, except the cold start's rest, which
is never scored.

    cold    start_cold(env, t[0..k], blocks)       -> the estimate at k
    warm    start_warm(env, q0), q0 from the truth  -> q0 is the estimate at k
    then    update(t[i] - t[i-1], rows)            for i = k+1 … N-1

k is the start index: the rest's last sample, or 0 without a rest.

WHAT A FILTER IS HANDED. Channels outside USES are None throughout. A row that
is NaN (a slower channel's untaken sample, under "skip") arrives as None. Rows
are read-only views: one run is shared by every filter in an evaluation, and a
filter writing into its input would corrupt it for the next.

WHAT IS REFUSED, WITH NO SCORES (§10.6 pattern). A warm start for a filter
without WARM_START; a gap, after the start, in a channel the filter uses but
cannot skip; and an answer that is not one — an estimate that is not a finite
non-zero (4,), a bias that is not a finite (3,), a covariance that is not a
finite (3, 3). A non-unit quaternion is normalised, not refused.

AN EXCEPTION FROM THE FILTER PROPAGATES. It is a bug in the user's code, and
the traceback is what they need.

PROGRESS, IF ASKED. `progress(done, total)` is called about REPORTS times per
filter — every total // REPORTS samples, and at the last — never per sample,
so a display costs the loop nothing measurable.
"""

# Imports
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from ..ahrs import BaseEstimator, Environment
from ..constants import conventions

# Implementation
CHANNELS = conventions.Channels.ESTIMATOR

#: How many times per filter `progress` is called, at most (plus the last).
REPORTS = 100


@dataclass(frozen = True, eq = False)
class Inputs:
    """One run on one grid, shared by every filter in an evaluation."""
    t: np.ndarray                       # (N,) s
    channels: dict                      # "accel" | "gyro" | "mag" -> (N, 3)
    quat_ref: np.ndarray                # (N, 4), for the warm start only
    env: Environment
    start_index: int                    # k


@dataclass(frozen = True, eq = False)
class Trace:
    """What one filter answered, from the start index on (M = N - k)."""
    q_est: np.ndarray                   # (M, 4), unit, world -> body
    bias: np.ndarray | None             # (M, 3) rad/s, or None if not provided
    covariance: np.ndarray | None       # (M, 3, 3) rad², WORLD frame, or None


def refusal(estimator: BaseEstimator, inputs: Inputs, start) -> str | None:
    """Why `estimator` cannot be scored here with `start`, or None."""
    if start.kind == "warm" and not estimator.WARM_START:
        return "warm start unsupported"
    after = inputs.start_index + 1
    gaps = [channel for channel in CHANNELS
            if channel in estimator.USES and channel not in estimator.SKIPPABLE
            and np.isnan(inputs.channels[channel][after:]).any()]
    if gaps:
        return f"skip unsupported: {', '.join(gaps)}"
    return None


def run(estimator: BaseEstimator, inputs: Inputs, start,
        progress = None) -> Trace | str:
    """
    Drive one filter through the run. A Trace, or the reason it was refused.

    progress   None, or progress(done, total): updates made, of how many.
    """
    reason = refusal(estimator, inputs, start)
    if reason is not None:
        return reason

    t, k = inputs.t, inputs.start_index
    used = {channel: inputs.channels[channel] if channel in estimator.USES
            else None for channel in CHANNELS}
    q_est = np.empty((t.size - k, 4))
    claims = _Claims(t.size - k)
    total = t.size - 1 - k
    stride = max(1, total // REPORTS)

    if start.kind == "cold":
        block = [None if values is None else values[:k + 1]
                 for values in used.values()]
        estimate = estimator.start_cold(inputs.env, t[:k + 1], *block)
    else:
        q0 = start.initial(inputs.quat_ref[0])
        estimator.start_warm(inputs.env, q0.copy())
        estimate = q0

    for j, i in enumerate(range(k, t.size)):
        if i > k:
            rows = [_row(values, i) for values in used.values()]
            estimate = estimator.update(float(t[i] - t[i - 1]), *rows)
        when = f"t={t[i] - t[k]:.6g} s"
        quaternion = _quaternion(estimate)
        if quaternion is None:
            return f"invalid estimate at {when}"
        q_est[j] = quaternion
        reason = claims.read(estimator, j, when)
        if reason is not None:
            return reason
        if progress is not None and (j % stride == 0 or j == total):
            progress(j, total)

    covariance = claims.covariance
    if covariance is not None and estimator.COVARIANCE_FRAME == "body":
        # P_world = R · P_body · Rᵀ, R the ESTIMATE's body -> world rotation:
        # the frame the filter claimed it in is the one it believes it is in.
        rotation = Rotation.from_quat(q_est, scalar_first = True).inv().as_matrix()
        covariance = rotation @ covariance @ rotation.transpose(0, 2, 1)
    return Trace(q_est = q_est, bias = claims.bias, covariance = covariance)


def _row(values: np.ndarray | None, i: int) -> np.ndarray | None:
    """One channel's sample i, or None (not used, or not taken)."""
    if values is None:
        return None
    row = values[i]
    return None if np.isnan(row).any() else row


def _quaternion(estimate) -> np.ndarray | None:
    """A finite, non-zero (4,), normalised; None if it is not one."""
    try:
        q = np.asarray(estimate, dtype = float)
    except (TypeError, ValueError):
        return None
    if q.shape != (4,) or not np.isfinite(q).all():
        return None
    norm = np.linalg.norm(q)
    return q / norm if norm > 0.0 else None


class _Claims:
    """
    bias() and covariance(), read after the start and after every update.

    A claim is provided only if it is answered at EVERY instant: one None and
    the metric is skipped for this filter, which is not refused for it. A
    malformed answer is refused, because it is not a claim the truth can check.
    """

    def __init__(self, size: int):
        self.bias = np.empty((size, 3))
        self.covariance = np.empty((size, 3, 3))

    def read(self, estimator: BaseEstimator, j: int, when: str) -> str | None:
        for name, shape in (("bias", (3,)), ("covariance", (3, 3))):
            if getattr(self, name) is None:
                continue
            value = getattr(estimator, name)()
            if value is None:
                setattr(self, name, None)
                continue
            try:
                value = np.asarray(value, dtype = float)
            except (TypeError, ValueError):
                return f"invalid {name} at {when}"
            if value.shape != shape or not np.isfinite(value).all():
                return f"invalid {name} at {when}"
            getattr(self, name)[j] = value
        return None