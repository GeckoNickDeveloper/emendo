"""
Shared estimator configuration and seeding (§12.1, divergence (68)).

WHY A BASE AT ALL. §12.1's Estimator takes no configuration, but every filter
that uses a magnetometer needs the local field: without it, heading is measured
from MAGNETIC north and every result is wrong by the declination -- 10 degrees
of constant yaw error that looks like a mediocre filter rather than a missing
parameter. Divergence (68) records the departure.

NO STATE EXISTS BEFORE THE SEED. _adopt creates it, update refuses to run until
then, and reset deletes it. An implementation that forgets to clear something in
reset is the failure mode the ABC docstring warns about; here there is nothing
to forget, because the state is not constructed until the first sample arrives.

PORTS USE THIS TOO. Nothing below imports a third-party library. An in-tree
port of the same algorithm subclasses this directly and gets the same
configuration and the same cold start, which is what makes `madgwick` and
`madgwick-ahrs` comparable at all.
"""

# Imports
from abc import abstractmethod

import numpy as np

from ._estimator import Estimator
from ._seed import seed_attitude

# Implementation
class ConfiguredEstimator(Estimator):
    """An Estimator that knows the local magnetic field."""

    def __init__(self, *, magnetic_ref: np.ndarray):
        """
        magnetic_ref is the local field in the WORLD frame: (3,) ENU, uT.

        A vector rather than a declination angle, because the two filter
        families want different things -- Madgwick and Complementary need only
        the horizontal direction, an EKF needs the full vector including dip --
        and one argument that serves both cannot be supplied in the wrong units
        or with the wrong sign convention.

        Its magnitude is not normalized away here: a filter that wants a unit
        reference normalizes it itself, and one that compares intensities needs
        the magnitude intact.
        """
        self.magnetic_ref = np.asarray(magnetic_ref, dtype = float).reshape(3)
        if not np.linalg.norm(self.magnetic_ref[:2]) > 0.0:
            raise ValueError(
                "magnetic_ref has no horizontal component, so it defines no "
                "heading reference. A scenario anchored where this is true is "
                "in the §6 blackout zone and magnetic heading is meaningless "
                "there; GroundTruth.in_blackout_zone reports it."
            )
        self._seeded = False

    def reset(self) -> None:
        """Forget the seed and everything derived from it."""
        self._seeded = False
        self._on_reset()

    def update(self, dt: float, accel: np.ndarray, gyro: np.ndarray,
               mag: np.ndarray) -> np.ndarray:
        """
        One sample. Seeds on the first call, then steps.

        THE SEED DOES NOT CONSUME THE SAMPLE. It is sample -1, identical to
        sample 0, so the first measurement is also filtered normally. Skipping
        the step after seeding would give every estimator a free exact answer at
        t[0] and make the convergence metric start one sample late.

        A None CHANNEL is refused unless it is in SKIPPABLE, and the seed needs
        both vectors: a first sample without accel or mag cannot start a filter.
        """
        given = {"accel": accel, "gyro": gyro, "mag": mag}
        missing = sorted(name for name, value in given.items() if value is None)
        unsupported = [name for name in missing if name not in self.SKIPPABLE]
        if unsupported:
            raise ValueError(
                f"{type(self).__name__} cannot update without "
                f"{', '.join(unsupported)}: its source has no such update"
            )
        accel, gyro, mag = (None if value is None
                            else np.asarray(value, dtype = float).reshape(3)
                            for value in given.values())

        if not self._seeded:
            if accel is None or mag is None:
                raise ValueError(
                    "the first sample must carry accel and mag: the seed is "
                    "computed from both"
                )
            self._adopt(seed_attitude(accel, mag, self.magnetic_ref))
            self._seeded = True

        return self._step(float(dt), accel, gyro, mag)

    def magnetic_world(self, frame: str = "nwu") -> np.ndarray:
        """
        Magnetic-aligned world axes expressed in ENU, as columns.

        THREE DIFFERENT FRAMES ACROSS FOUR FILTERS, and not one of the sources
        says which it uses. All of them derive the magnetic reference from the
        measurement, so their horizontal axis is the FIELD rather than East or
        North — but they then disagree about everything else:

            nwu   Madgwick, Complementary   field on x, up
            enu   Mahony                    field on y, up
            ned   SAAM                      field on x, DOWN

        Each was established by probing a known attitude, not by reading. Using
        the wrong one costs a clean yaw offset and nothing else, which looks
        like a filter that cannot find north.

        BUILT FROM VECTORS, NOT ANGLES. The field column is the normalized
        horizontal reference, so there is no trigonometric expression and no
        sign to invert.
        """
        north = np.array([self.magnetic_ref[0], self.magnetic_ref[1], 0.0])
        north /= np.linalg.norm(north)
        up = np.array([0.0, 0.0, 1.0])
        if frame == "nwu":
            return np.c_[north, np.cross(up, north), up]
        if frame == "enu":
            return np.c_[np.cross(north, up), north, up]
        if frame == "ned":
            down = np.array([0.0, 0.0, -1.0])
            return np.c_[north, np.cross(down, north), down]
        raise ValueError(f"frame must be 'nwu', 'enu' or 'ned'. Got {frame!r}.")

    def _on_reset(self) -> None:
        """Drop subclass state. Default: nothing to drop."""

    @abstractmethod
    def _adopt(self, quaternion: np.ndarray) -> None:
        """
        Take (4,) scalar-first world->body as the current attitude.

        Subclasses store it in whatever representation they filter in -- a
        quaternion for most, Euler angles for Complementary -- which is why this
        is a hook and not an assignment in update().
        """

    @abstractmethod
    def _step(self, dt: float, accel: np.ndarray, gyro: np.ndarray,
              mag: np.ndarray) -> np.ndarray:
        """One filter step. Returns (4,) scalar-first, world->body."""