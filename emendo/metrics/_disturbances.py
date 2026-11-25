"""
Disturbance windows and recovery (§11.7, v1.3.0).

THREE KINDS OF DISTURBANCE, all read from the TRUTH, never from the estimate:

    dipole      |dipole_magnetic_field| > threshold        (default 1 µT)
    hard_iron   the hard-iron offset differs from its value at sample 0
    dynamic     |acc_kinematic_body| > threshold           (default 1 m/s², §11.2)

Each kind is a per-sample mask; disturbance_windows turns a mask into
intervals, and recovery_time measures how long the error takes to settle after
each one ends.

THE CALLER SELECTS, THE REDUCTIONS DO NOT MASK (§11.4). "The error during the
dipole windows" is summarize(error[mask]) — a slice the caller makes, not a
parameter the reductions take.
"""

# Imports
import numpy as np

from ..constants import ranges
from ._attitude import convergence_time

# Implementation
def dipole_mask(dipole_magnetic_field: np.ndarray,
                threshold: float = ranges.MetricRanges.DIPOLE_THRESHOLD
                ) -> np.ndarray:
    """
    (N,) True where the dipoles' share of the field exceeds `threshold` µT.

    The field is (N,3), any frame — only its magnitude is read. A run without
    dipoles has no such array and no dipole windows.
    """
    field = np.asarray(dipole_magnetic_field, dtype = float)
    return np.linalg.norm(field, axis = 1) > threshold


def hard_iron_mask(hard_iron: np.ndarray) -> np.ndarray:
    """
    (N,) True where the hard-iron offset differs from its value at sample 0.

    EXACT INEQUALITY. The timeline is piecewise linear and holds its values
    exactly through the rests (§5.9), so an unchanged offset is bit-identical
    to its first sample, and any change, however small, is one the author
    declared.
    """
    offset = np.asarray(hard_iron, dtype = float)
    if offset.shape[0] == 0:
        return np.zeros(0, dtype = bool)
    return (offset != offset[0]).any(axis = 1)


def dynamic_mask(acc_kinematic_body: np.ndarray,
                 threshold: float = ranges.MetricRanges.DYNAMIC_THRESHOLD
                 ) -> np.ndarray:
    """
    (N,) True where |acc_kinematic_body| exceeds `threshold` m/s².

    The same partition dynamic_error makes (§11.2): kinematic acceleration,
    gravity-free, because specific force reads 1 g on a body at rest.
    """
    acceleration = np.asarray(acc_kinematic_body, dtype = float)
    return np.linalg.norm(acceleration, axis = 1) > threshold


def disturbance_windows(mask: np.ndarray, t: np.ndarray) -> np.ndarray:
    """
    (K,2) the [start, end) times of each run of True in `mask`.

    EACH SAMPLE OWNS THE INTERVAL TO THE NEXT ONE. A window starts at its first
    disturbed sample and ends at the first undisturbed sample after it, so a
    single disturbed sample is one sample interval long, and the durations of
    the windows sum to the time spent disturbed. A window still open at the end
    of the record ends at t[-1].

    Empty (0,2) when nothing is disturbed: a count of 0 and a duration of 0,
    which is the honest answer, not a missing one.
    """
    mask = np.asarray(mask, dtype = bool)
    t = np.asarray(t, dtype = float)
    if mask.shape != t.shape:
        raise ValueError(f"mask {mask.shape} and t {t.shape} differ in shape")

    edges = np.diff(np.concatenate(([False], mask, [False])).astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)                 # first index after
    ends = np.where(stops < t.size, t[np.minimum(stops, t.size - 1)], t[-1:])
    return np.column_stack((t[starts], ends)) if starts.size else np.zeros((0, 2))


def recovery_time(error: np.ndarray, t: np.ndarray,
                  windows: np.ndarray) -> np.ndarray:
    """
    (K,) seconds from the end of each window until the error settles; nan for
    a window it never settles after.

    THE §11.2 RULE, restarted at each window's end: the first instant from which
    the error stays below CONVERGENCE_THRESHOLD for a full CONVERGENCE_WINDOW,
    minus the window's end. An error already settled at the end recovers in 0.

    A window that closes the record, or ends less than a full hold window
    before it, has no room to show a recovery: nan, as convergence_time
    answers for a run that ends inside its window.

    Later windows are not excluded: if the next disturbance arrives before the
    error has settled, the recovery is measured across it, because that is how
    long the filter was in fact unsettled.
    """
    error = np.asarray(error, dtype = float)
    t = np.asarray(t, dtype = float)
    windows = np.asarray(windows, dtype = float).reshape(-1, 2)

    out = np.full(windows.shape[0], np.nan)
    for k, (_, end) in enumerate(windows):
        first = int(np.searchsorted(t, end - ranges.Epsilons.GRID_ALIGNMENT))
        if first >= t.size:
            continue
        settled = convergence_time(error[first:], t[first:])
        out[k] = settled - end                          # nan stays nan
    return out