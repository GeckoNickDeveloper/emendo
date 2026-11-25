# emendo/ahrs/_estimator.py
"""
The estimator interface (§12.1).

WHAT AN ESTIMATOR IS HERE: something that consumes measurements and produces
attitude. Nothing more. It does not know what a scenario is, where its
measurements came from, or that emendo exists — §1.3 makes ahrs/ and sensors/
mutually unaware, so someone with their own recordings uses this half without
the generation half, and someone with their own filter consumes published arrays
without either.

PLAIN ARRAYS IN, PLAIN ARRAYS OUT. No emendo types cross this boundary. An
adapter wrapping a third-party filter subclasses this and translates; an adapter
that needed a DeviceMeasurement would only work on data emendo produced, which
defeats the point of a benchmark corpus.

update IS THE PRIMITIVE, run IS A LOOP. A real filter is recursive — it carries
state from sample to sample — so the sample-at-a-time method is the honest
interface and the batch one is a convenience over it. Implementing run directly
and leaving update unimplemented would make the estimator unusable in the
streaming case a real deployment has.

ONE GRID. run takes three channels already on the SAME timebase. §8.6 lets
the three devices decimate differently, so a published run may carry three
grids; reconciling them is the caller's job, because only the caller knows
whether to interpolate, subsample or drop. An estimator silently resampling its
own inputs would make two filters incomparable for reasons unrelated to
filtering.

A MISSING SAMPLE IS None (multi-rate scoring). On the fastest sensor's grid a
slower channel has no sample at most instants; evaluate may hand the estimator
None there. An estimator accepts None only for the channels its SOURCE can do
without — declared in SKIPPABLE, never invented here — and refuses the rest.
"""

# Imports
from abc import ABC, abstractmethod

import numpy as np

# Implementation
class Estimator(ABC):
    """
    An attitude estimator.

    STATEFUL BY NATURE, unlike almost everything else in the project. A
    generator is a pure map and a device is a transfer function, but a filter
    IS its state — that is what filtering means. reset() exists so one instance
    can be reused across runs without the previous run leaking into the next.
    """

    #: The channels ("accel", "gyro", "mag") update() may receive as None:
    #: those the ORIGINAL algorithm has an update without. Empty by default —
    #: an estimator that has not said otherwise needs every channel every time,
    #: and evaluate refuses to score it on a run where one is missing.
    SKIPPABLE: frozenset[str] = frozenset()

    @property
    @abstractmethod
    def version(self) -> str:
        """
        This implementation's version string, recorded in every report (§10.4).

        REQUIRED, not optional, and a property rather than a class attribute
        because an implementation may derive it — an adapter wrapping a
        third-party library should report THAT library's version, which it can
        only know at runtime.

        §13.4 makes reproducibility the point of the corpus, and "madgwick
        scored 2.1 degrees" is not reproducible without knowing which madgwick.
        A filter whose gain defaults changed between releases is a different
        filter with the same name.
        """

    @abstractmethod
    def reset(self) -> None:
        """
        Return to the initial state, as if freshly constructed.

        Called by run() before the loop, so a single instance can be reused
        across scenarios without the previous run's state leaking in. An
        implementation that forgets to clear something here produces results
        that depend on evaluation ORDER — which passes every single-run test
        and corrupts a whole benchmark sweep.
        """

    @abstractmethod
    def update(self, dt: float, accel: np.ndarray, gyro: np.ndarray,
               mag: np.ndarray) -> np.ndarray:
        """
        One sample. Returns the current attitude as (4,), scalar-first,
        world->body.

        THE PRIMITIVE. All three inputs are (3,) body-frame vectors in the
        channel units conventions.Units declares — m/s^2, rad/s, uT.

        dt IS THE INTERVAL SINCE THE PREVIOUS SAMPLE, not absolute time. A
        filter integrates rate, so the step is what it needs; passing absolute
        time would make every implementation compute the difference itself and
        disagree about what to do at the first sample.

        A CHANNEL MAY BE None — no new sample at this instant — only if it is
        in SKIPPABLE; the implementation must refuse any other.

        RETURNS world->body, matching conventions.Quaternions.DIRECTION and
        therefore matching Reference.quat_ref. An estimator returning body->world
        would produce a plausible error curve that is simply the conjugate — the
        most expensive sign error available here, because nothing about it looks
        wrong.
        """

    def run(self, t: np.ndarray, accel: np.ndarray, gyro: np.ndarray,
            mag: np.ndarray) -> np.ndarray:
        """
        A whole run. Returns (N,4) attitudes, one per input sample.

        Concrete, and overridable: a vectorized or compiled implementation may
        beat this loop substantially, and an adapter wrapping a library with its
        own batch entry point should use it. The default exists so a new filter
        needs only update().

        dt COMES FROM t, and the first sample gets the interval to the SECOND
        one rather than zero. A zero first step would make the first update
        integrate nothing, which is harmless for most filters and a division by
        zero for some; using the next interval is the least surprising of the
        available fictions, and it is stated here so an implementation that
        cares can override.

        ONE GRID. All three channels must already share `t` — see the module
        docstring for why this is the caller's problem and not the estimator's.
        
        A row of NaN marks a missing sample and reaches update() as None.
        """
        t = np.asarray(t, dtype = float)
        accel = np.atleast_2d(np.asarray(accel, dtype = float))
        gyro = np.atleast_2d(np.asarray(gyro, dtype = float))
        mag = np.atleast_2d(np.asarray(mag, dtype = float))

        n = t.size
        for name, array in (("accel", accel), ("gyro", gyro), ("mag", mag)):
            if array.shape[0] != n:
                raise ValueError(
                    f"{name} has {array.shape[0]} samples but t has {n}. All "
                    f"three channels must share one timebase; per-device "
                    f"decimation (§8.6) means a published run may not, and "
                    f"reconciling them is the caller's choice."
                )

        if n == 0:
            return np.zeros((0, 4), dtype = float)

        self.reset()

        steps = np.diff(t)
        if steps.size:
            steps = np.concatenate([[steps[0]], steps])
        else:
            steps = np.array([0.0])

        out = np.empty((n, 4), dtype = float)
        for i in range(n):
            out[i] = self.update(float(steps[i]), _sample(accel[i]),
                                 _sample(gyro[i]), _sample(mag[i]))
        return out


def _sample(row: np.ndarray) -> np.ndarray | None:
    """One channel's row, or None where the caller marked it missing (NaN)."""
    return None if np.isnan(row).any() else row