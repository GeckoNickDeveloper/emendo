"""
Solving the open scenario for the editor: the trajectory and attitude the
author's keyframes produce, sampled on an even grid.

RENDER MODES (ruling):

    fast      30 Hz, the default — cheap enough to redraw on every edit
    custom    a requested rate, 30-200 Hz
    authored  the open profile's output rate, clipped into 30-200 Hz with a
              warning, plus every detail (ruling)

THE GRID includes both ends and has ceil(duration x frequency) + 1 evenly
spaced points, so no step is longer than the requested rate allows.

WHAT IS RETURNED is the GENERATOR's output, not ground truth: what the author
shaped, in the world frame, before any sensor exists.

    t           s
    position    ENU, m
    quaternion_body_to_world
                wxyz — what three.js poses a mesh with. The DIRECTION IS IN THE
                NAME on purpose: emendo's own convention, which capabilities
                reports, is world -> body, and this channel is its inverse
                (ruling). A bare `quaternion` read with that convention would be
                a silently inverted attitude.
    attitude    [roll, pitch, yaw] in degrees, the order the request uses
    warnings    always present, usually empty (ruling)

and with render=authored, also:

    velocity, acceleration, jerk    ENU
    angular_rate                    WORLD frame, deg/s (ruling: matches attitude)
    magnetic_field                  ENU, uT
    flags        one integer per sample, a bitmask of violated constraints
    flag_bits    the legend: constraint name -> bit, from emendo
    units        every channel's unit, so none is implicit

FLAGS ARE GRID-BOUND: a violation lying entirely between two samples sets no
flag. GET /api/scenario/report gives emendo's exact intervals and peaks.

QUATERNION SIGNS follow emendo's rule (conventions.Quaternions.SIGN_RULE,
"continuity": each keeps the sign of its predecessor, the first has a positive
scalar), so plotted components do not jump between q and -q. emendo applies that
rule inside GroundTruth, privately and for world->body; this is the same rule
applied to body->world, which emendo exposes no helper for.
"""

# Imports
import math
import warnings

import numpy as np

from ..constants import conventions, enumerations
from ..sensors.constraints import ConstraintChecker, Violation
from ..sensors.generators import Generator

# Implementation
FAST_FREQUENCY = 30.0                      # Hz
MIN_FREQUENCY = 10.0                       # Hz, custom
MAX_FREQUENCY = 1000.0                     # Hz, custom (and authored's clamp)
MAX_SAMPLES = 100_000                      # [UNSOURCED] ceiling of one drawing

# emendo's two report tiers, in emendo's declared order: a coarse interactive
# check and the check on the output grid (enumerations.Tiers).
LIVE, AUTHORITATIVE = enumerations.Tiers.LEVELS

ANGLE_UNIT = "deg"                         # the server's display units: the
RATE_UNIT = "deg/s"                        #   client never converts (ruling)

UNITS = {
    "t": conventions.Units.TIME,
    "position": conventions.Units.POSITION,
    "attitude": ANGLE_UNIT,
    "velocity": conventions.Units.VELOCITY,
    "acceleration": conventions.Units.ACCELERATION,
    "jerk": conventions.Units.JERK,
    "angular_rate": RATE_UNIT,
    "magnetic_field": conventions.Units.MAGNETIC_FIELD,
}

FLAG_BITS = {violation.name.lower(): int(violation)
             for violation in Violation.checked()}

# Column i of the authored triple is column EULER_INDEX[i] of scipy's output,
# which follows the rotation sequence (yaw, pitch, roll).
EULER_INDEX = [conventions.Angles.SEQUENCE_ORDER.index(axis)
               for axis in conventions.Angles.AUTHORED_ORDER]


def grid(duration: float, frequency: float) -> np.ndarray:
    count = math.ceil(duration * frequency) + 1
    return np.linspace(0.0, duration, count)

def drawing_grid(duration: float, frequency: float, *, t_from = None,
                 t_to = None, max_samples = None
                 ) -> tuple[np.ndarray, float, list[str]]:
    """
    (t, rate, warnings): the points a drawing is evaluated at (C13), the rate
    they are spaced at, and the warnings they earn.

    A WINDOW keeps the render grid's own points inside [t_from, t_to], clipped
    to the run, so the segments a client fetches line up with each other and
    with the whole. A CAP replaces more than max_samples points by exactly
    max_samples, evenly spaced, both ends kept: a coarser picture of the same
    span, never more points. The report never goes through here: its grid
    stays whole and its exact figures exact.
    """
    count = math.ceil(duration * frequency) + 1
    step = duration / (count - 1)
    warnings_ = []
    low = 0 if t_from is None else max(0, math.ceil(t_from / step - 1e-9))
    high = count - 1 if t_to is None else min(count - 1,
                                               math.floor(t_to / step + 1e-9))
    if high < low:
        return np.empty(0), frequency, [
            f"window [{t_from}, {t_to}] s holds no sample of the "
            f"{duration:g} s run"]
    t = np.linspace(0.0, duration, count)[low:high + 1]
    if max_samples is not None and t.size > max_samples:
        warnings_.append(f"reduced from {t.size} to {max_samples} samples")
        t = np.linspace(t[0], t[-1], max_samples)
        frequency = (t.size - 1) / (t[-1] - t[0])
    return t, frequency, warnings_

def authored_frequency(profile_rate: float) -> tuple[float, list[str]]:
    """The profile's output rate, clipped into [MIN, MAX] with a warning."""
    clipped = min(max(profile_rate, MIN_FREQUENCY), MAX_FREQUENCY)
    if clipped == profile_rate:
        return profile_rate, []
    return clipped, [f"profile output rate {profile_rate:g} Hz is outside "
                     f"{MIN_FREQUENCY:g}-{MAX_FREQUENCY:g} Hz; rendered at "
                     f"{clipped:g} Hz"]


def tier(render: str) -> str:
    return AUTHORITATIVE if render == "authored" else LIVE


def solve(generator: Generator, render: str, frequency: float,
          warnings_: list[str] | None = None, limits = None, *,
          t_from = None, t_to = None, max_samples = None) -> dict:
    """
    `limits` is the scenario's Limits; it is needed only for render=authored,
    whose response carries the per-sample flags. `t_from`, `t_to` and
    `max_samples` window and cap the drawing (drawing_grid); `frequency` in
    the response is then the rate actually drawn.
    """
    t, frequency, drawn = drawing_grid(generator.duration, frequency,
                                       t_from = t_from, t_to = t_to,
                                       max_samples = max_samples)
    warnings_ = list(warnings_ or []) + drawn
    if t.size == 0:
        return _empty(generator, render, frequency, warnings_)
    rotation = generator.rotation(t)

    with warnings.catch_warnings():
        # At pitch = +-90 deg roll and yaw are not separable; scipy warns and
        # picks one. The quaternion beside it is exact, so the warning is noise.
        warnings.filterwarnings("ignore", message = ".*[Gg]imbal lock.*")
        euler = rotation.as_euler(conventions.Angles.EULER_SEQUENCE,
                                  degrees = True)[:, EULER_INDEX]

    position = generator.position(t)
    out = {
        "render": render,
        "frequency": frequency,
        "warnings": warnings_,
        "t": t.tolist(),
        "position": position.tolist(),
        "quaternion_body_to_world":
            _continuous(rotation.as_quat(scalar_first = True)).tolist(),
        "attitude": euler.tolist(),
    }
    if render != "authored":
        return out

    out.update({
        "velocity": generator.velocity(t).tolist(),
        "acceleration": generator.acceleration(t).tolist(),
        "jerk": generator.jerk(t).tolist(),
        "angular_rate": np.degrees(generator.angular_rate_world(t)).tolist(),
        "magnetic_field": generator.magnetic(position).tolist(),
        "flags": ConstraintChecker(generator, limits).flags(t).tolist(),
        "flag_bits": FLAG_BITS,
        "units": UNITS,
        "rest_stillness": _stillness(generator, t),
    })
    return out

def _empty(generator: Generator, render: str, frequency: float,
           warnings_: list[str]) -> dict:
    """A window with no sample in it: every series present, every one empty."""
    out = {"render": render, "frequency": frequency, "warnings": warnings_,
           "t": [], "position": [], "quaternion_body_to_world": [],
           "attitude": []}
    if render == "authored":
        out.update({name: [] for name in ("velocity", "acceleration", "jerk",
                                          "angular_rate", "magnetic_field",
                                          "flags")})
        out.update({"flag_bits": FLAG_BITS, "units": UNITS,
                    "rest_stillness": generator.stillness(np.empty(0))})
    return out

def field(generator: Generator) -> dict:
    """emendo's anchor-field elements (C13), angles in degrees like every
    angle studio shows."""
    elements = generator.magnetic_generator.elements()
    for name in ("declination", "dip"):
        elements[name] = float(np.degrees(elements[name]))
    return elements

def _stillness(generator: Generator, t: np.ndarray) -> dict | None:
    """emendo's rest stillness on this render's grid (C13), angular rate in
    deg/s like every rate studio draws; null without a rest."""
    stillness = generator.stillness(t)
    if stillness is None:
        return None
    return {name: dict(window, peak_angular_rate =
                       float(np.degrees(window["peak_angular_rate"])))
            for name, window in stillness.items()}

def report(generator: Generator, limits, render: str, frequency: float) -> dict:
    """emendo's own constraint report, unchanged, on this render's grid."""
    checker = ConstraintChecker(generator, limits)
    t = grid(generator.duration, frequency)
    return checker.report(checker.flags(t), tier(render), frequency, t).to_dict()


def _continuous(q: np.ndarray) -> np.ndarray:
    """emendo's sign rule: positive scalar at sample 0, then no sign jumps."""
    q = q.copy()
    if q[0, 0] < 0:
        q[0] = -q[0]
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return q