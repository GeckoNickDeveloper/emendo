"""
The estimator interface (§12): one abstract class, and no implementations.

WHAT AN ESTIMATOR IS HERE: something that consumes measurements and produces
attitude. It does not know what a scenario is or where its measurements came
from — §1.3 makes ahrs/ and sensors/ mutually unaware. emendo ships no filter:
every algorithm lives in the user's code and is scored on the same footing.

THE HARNESS OWNS THE LOOP. There is no run() to override: samples arrive one at
a time, in order, so no filter sees the future. The one exception is the cold
start, which receives the scenario's whole initial rest at once — and the rest
is never scored.

DECLARATIONS ARE CHECKED WHEN THE CLASS IS DEFINED, not when it is first
scored. A SKIPPABLE outside USES, or a WARM_START without start_warm, is a bug in
the filter, not a property of a run: it fails at import, with the class named.

UNITS AND FRAMES. Every channel is a (3,) FLU body vector in m/s², rad/s and µT;
every quaternion is scalar-first (wxyz), world (ENU) -> body (FLU), matching
Reference.quat_ref. A filter returning body -> world produces a plausible error
curve that is simply the conjugate — nothing about it looks wrong.
"""

# Imports
from abc import ABC, abstractmethod

import numpy as np

from ..constants import conventions, enumerations
from ._environment import Environment

# Implementation
#: What every concrete filter must declare itself. The rest have defaults.
_REQUIRED = ("name", "version", "USES")


class BaseEstimator(ABC):
    """
    An attitude estimator.

    Declared by the class:

        name              str: the algorithm, recorded in every report entry.
                          An instance may override it (`name=`), which is how
                          two tunings of one filter get distinct labels.
        version           str: this implementation's version. A property is
                          allowed, for an adapter that learns it at runtime.
        USES              frozenset of "accel", "gyro", "mag": the channels it
                          reads. Any other channel always arrives as None.
        SKIPPABLE         subset of USES that may be None at an instant
                          (§10.6). Default: none.
        WARM_START        whether start_warm is implemented. Default: False.
        COVARIANCE_FRAME  "world" (default) or "body": the frame covariance()
                          answers in.

    STATEFUL BY NATURE. A start re-initialises ALL state, so one instance can
    be scored on many runs; there is no separate reset().

    TUNING IS A REQUIRED CONSTRUCTOR ARGUMENT, never a hidden default: a Mahony
    takes both gains, a Kalman filter its covariances. emendo cannot check
    this; it is a rule of the interface, and `params` is how it shows.
    """

    SKIPPABLE: frozenset[str] = frozenset()
    WARM_START: bool = False
    COVARIANCE_FRAME: str = enumerations.CovarianceFrames.FRAMES[0]

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _check_declarations(cls)

    def __new__(cls, *args, **kwargs):
        instance = super().__new__(cls)         # refuses an abstract class
        missing = [field for field in _REQUIRED if not hasattr(cls, field)]
        if missing:
            raise TypeError(
                f"{cls.__qualname__} cannot be instantiated: it does not "
                f"declare {', '.join(missing)}"
            )
        return instance

    def __init__(self, *, name: str | None = None):
        """
        `name` overrides the class's for this instance only. A subclass that
        never calls this keeps the class name, which is harmless: two such
        instances in one evaluation collide and are refused, never merged.
        """
        if name is not None:
            _check_name(name, type(self).__qualname__)
            self.name = name

    @property
    @abstractmethod
    def params(self) -> dict:
        """
        This instance's tuning, as JSON-serialisable data: scalars, strings,
        and matrices as nested lists, e.g. {"k_p": 1.0, "k_i": 0.3}. A filter
        with nothing to tune returns {}. Stored verbatim in every report entry.
        """

    @abstractmethod
    def start_cold(self, env: Environment, t: np.ndarray,
                   accel: np.ndarray | None, gyro: np.ndarray | None,
                   mag: np.ndarray | None) -> np.ndarray:
        """
        Initialise from the scenario's initial rest. Returns (4,): the
        attitude at the rest's last sample, where scoring begins.

        t is (K,) seconds; each channel is (K, 3), or None when it is outside
        USES. Under `missing="skip"` a slower channel's untaken samples are NaN
        rows. The body is still and its pose is the first one throughout, so
        the whole block may be used — averaged, fitted, or ignored.

        Re-initialises all state, bias and covariance included.
        """

    def start_warm(self, env: Environment, q0: np.ndarray) -> None:
        """
        Initialise from a given attitude q0, (4,) world -> body: the truth at
        t[0], with any offset the evaluation asked for already applied. The
        estimate at the start IS q0; the rest is skipped.

        Implement it and set WARM_START = True, or leave both alone. Other
        state (bias, covariance) is initialised the filter's own way.
        """
        raise NotImplementedError(
            f"{type(self).__qualname__} declares no warm start"
        )

    @abstractmethod
    def update(self, dt: float, accel: np.ndarray | None,
               gyro: np.ndarray | None, mag: np.ndarray | None) -> np.ndarray:
        """
        One sample. Returns (4,), world -> body.

        dt is the interval since the previous sample, in seconds. A channel is
        None when it is outside USES, or — only for one in SKIPPABLE — when it
        has no new sample at this instant.
        """

    def bias(self) -> np.ndarray | None:
        """
        Optional: the current gyroscope bias estimate, (3,) rad/s, body.

        Read after every start and update. None means not provided: the bias
        metric is skipped, the filter is not refused.
        """
        return None

    def covariance(self) -> np.ndarray | None:
        """
        Optional: the current attitude-error covariance, (3, 3) rad², in
        COVARIANCE_FRAME.

        Read after every start and update. None means not provided: NEES is
        skipped, the filter is not refused.
        """
        return None


def _check_name(name, owner: str) -> None:
    if not isinstance(name, str) or not name.strip():
        raise TypeError(f"{owner}.name must be a non-empty string; got {name!r}")


def _check_channels(cls, field: str) -> frozenset | None:
    """The declared channel set, checked; None if the class declares none."""
    if not hasattr(cls, field):
        return None
    value = getattr(cls, field)
    known = conventions.Channels.ESTIMATOR
    if not isinstance(value, frozenset) or not value <= set(known):
        raise TypeError(
            f"{cls.__qualname__}.{field} must be a frozenset of {known}; "
            f"got {value!r}"
        )
    return value


def _check_declarations(cls) -> None:
    """
    What a class declares, checked as it is defined. Absent declarations are
    left alone — an abstract intermediate need not declare USES — and are
    required at instantiation instead (__new__).
    """
    owner = cls.__qualname__

    if "name" in cls.__dict__:
        _check_name(cls.__dict__["name"], owner)

    version = cls.__dict__.get("version")
    if version is not None and not isinstance(version, property):
        if not isinstance(version, str) or not version.strip():
            raise TypeError(
                f"{owner}.version must be a non-empty string; got {version!r}"
            )

    uses = _check_channels(cls, "USES")
    if uses is not None and not uses:
        raise TypeError(f"{owner}.USES is empty: a filter must read something")
    skippable = _check_channels(cls, "SKIPPABLE")
    if uses is not None and not skippable <= uses:
        raise TypeError(
            f"{owner}.SKIPPABLE {sorted(skippable)} is not inside USES "
            f"{sorted(uses)}: a channel the filter never reads cannot be skipped"
        )

    if not isinstance(cls.WARM_START, bool):
        raise TypeError(f"{owner}.WARM_START must be a bool; "
                        f"got {cls.WARM_START!r}")
    if cls.WARM_START and cls.start_warm is BaseEstimator.start_warm:
        raise TypeError(
            f"{owner} sets WARM_START but does not implement start_warm"
        )

    frames = enumerations.CovarianceFrames.FRAMES
    if cls.COVARIANCE_FRAME not in frames:
        raise TypeError(
            f"{owner}.COVARIANCE_FRAME must be one of {frames}; "
            f"got {cls.COVARIANCE_FRAME!r}"
        )