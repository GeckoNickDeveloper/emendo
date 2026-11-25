"""
Roll, pitch and yaw errors (§11.6, v1.3.0).

THE SECONDARY SPLIT. tilt and heading (§11.1) are geometric, defined at every
attitude, and stay the primary split. Euler errors are what a reader asks for
anyway — "how wrong is the roll?" — so they are reported beside them, with the
one region where they mean nothing cut out and counted.

THE DIFFERENCE OF ANGLES, NOT THE ANGLES OF THE DIFFERENCE. Each attitude is
turned into its own ZYX angles and the two triples are subtracted. That is what
"roll error" means to someone reading a roll plot. The Euler angles of the
error rotation would be a different, frame-dependent quantity.

THE CONVENTION IS THE AUTHORED ONE (conventions.Angles): intrinsic ZYX, yaw
about Up from East, then pitch, then roll, of the BODY -> WORLD rotation. The
quaternions are world -> body, so each is inverted first; a scenario that
authors a roll of 10 degrees reads back a roll of 10 degrees here.

GIMBAL LOCK. Near pitch ±90 degrees roll and yaw stop being separate angles,
and their difference can swing by 180 degrees while the attitude barely moves.
gimbal_mask marks those samples so the caller can leave them out of the Euler
summaries — and only those.
"""

# Imports
import warnings

import numpy as np
from scipy.spatial.transform import Rotation

from ..constants import conventions, ranges

# Implementation
#: Column order of euler_error: the human order, as authored.
COLUMNS = conventions.Angles.AUTHORED_ORDER          # ("roll", "pitch", "yaw")


def _angles(q: np.ndarray) -> np.ndarray:
    """
    (N,3) (roll, pitch, yaw) of world -> body quaternions, radians.

    scipy warns at gimbal lock and still returns a valid triple (yaw takes the
    whole ambiguous rotation). The warning is silenced: gimbal_mask is how this
    module handles the region, and a warning per sample would bury the caller.
    """
    rotation = Rotation.from_quat(np.atleast_2d(q), scalar_first = True).inv()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        sequence = rotation.as_euler(conventions.Angles.EULER_SEQUENCE)
    # scipy returns them in SEQUENCE_ORDER (yaw, pitch, roll); reverse.
    return sequence[:, ::-1]


def euler_error(q_est: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
    """
    (N,3) roll, pitch and yaw errors in radians: estimate minus reference,
    each wrapped to (-pi, pi].

    SIGNED. A constant roll offset is a finding a magnitude would hide; a
    report summarizes the magnitudes and the caller may keep the means.

    SIGN-INVARIANT in the quaternions: q and -q give the same angles.
    """
    difference = _angles(q_est) - _angles(q_ref)
    # Wrap into (-pi, pi]: np.angle returns (-pi, pi], with +pi for -pi.
    return np.angle(np.exp(1j * difference))


def gimbal_mask(q_ref: np.ndarray,
                limit: float = ranges.MetricRanges.GIMBAL_LIMIT) -> np.ndarray:
    """
    (N,) True where |pitch| of the REFERENCE exceeds `limit` (radians).

    The reference, not the estimate: whether roll and yaw are defined is a
    property of where the body actually was, and must not depend on the filter
    being scored — two filters compared on one run leave out the same samples.

    STRICT: a pitch exactly at the limit is kept.
    """
    if not 0.0 < limit < np.pi / 2:
        raise ValueError(f"limit must be in (0, pi/2) rad; got {limit!r}")
    return np.abs(_angles(q_ref)[:, 1]) > limit