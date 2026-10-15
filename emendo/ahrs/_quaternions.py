"""
Quaternion helpers for the estimator half (§5.5, §12).

NUMPY ONLY, DELIBERATELY. scipy's Rotation would make from_matrix one line, but
§1.3 makes ahrs/ independently usable and tests/test_imports_at_runtime.py
asserts that importing emendo.ahrs pulls in neither scipy nor pygeomag. Someone
consuming published arrays with their own filter should not be installing a
dependency they never call.
"""

# Imports
import numpy as np

# Implementation
def conjugate(q: np.ndarray) -> np.ndarray:
    """
    Invert a UNIT scalar-first quaternion.

    THE ONLY FRAME CROSSING IN THE ESTIMATOR HALF. Filters derive their
    measurement models in body->world; Reference.quat_ref is world->body. The
    conjugate of a correct answer is a plausible error curve with nothing
    visibly wrong about it, which is why the crossing is one named function
    rather than a sign flip spelled out at each return point.
    """
    return np.array([q[0], -q[1], -q[2], -q[3]])


def from_matrix(matrix: np.ndarray) -> np.ndarray:
    """
    Scalar-first quaternion from a body->world rotation matrix.

    Branch-selected on the trace and the largest diagonal element: the naive
    single-branch formula divides by a quantity that vanishes at 180 degrees,
    and a seed at 180 degrees is exactly the case a nose-south scenario hits.

    Canonicalized to w >= 0, matching conventions.Quaternions.SIGN_SEED, so the
    same measurements always produce the same array rather than one of two
    equally valid ones.
    """
    m = np.asarray(matrix, dtype = float)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = 2.0*np.sqrt(1.0 + trace)
        q = np.array([0.25*s,
                      (m[2, 1] - m[1, 2])/s,
                      (m[0, 2] - m[2, 0])/s,
                      (m[1, 0] - m[0, 1])/s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0*np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = np.array([(m[2, 1] - m[1, 2])/s, 0.25*s,
                      (m[0, 1] + m[1, 0])/s, (m[0, 2] + m[2, 0])/s])
    elif m[1, 1] > m[2, 2]:
        s = 2.0*np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = np.array([(m[0, 2] - m[2, 0])/s, (m[0, 1] + m[1, 0])/s,
                      0.25*s, (m[1, 2] + m[2, 1])/s])
    else:
        s = 2.0*np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = np.array([(m[1, 0] - m[0, 1])/s, (m[0, 2] + m[2, 0])/s,
                      (m[1, 2] + m[2, 1])/s, 0.25*s])
    q /= np.linalg.norm(q)
    return q if q[0] >= 0.0 else -q

def to_matrix(q: np.ndarray) -> np.ndarray:
    """
    Body->world rotation matrix from a UNIT scalar-first quaternion.

    Moved here from _ekf.py, where it was private: the Euler-domain filters
    need the same conversion, and two spellings of a rotation matrix is two
    places for a transposed index.
    """
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - w*z),     2*(x*z + w*y)],
        [    2*(x*y + w*z), 1 - 2*(x*x + z*z),     2*(y*z - w*x)],
        [    2*(x*z - w*y),     2*(y*z + w*x), 1 - 2*(x*x + y*y)]])


def from_rpy(angles: np.ndarray) -> np.ndarray:
    """
    Scalar-first quaternion from intrinsic ZYX (roll, pitch, yaw), radians.

    Matches conventions.Angles.EULER_SEQUENCE, and is a transcription of the
    source implementation's rpy2q -- bit-identical over 200 random draws, which
    is what lets the Complementary port be pinned exactly.
    """
    roll, pitch, yaw = angles
    cr, sr = np.cos(0.5*roll), np.sin(0.5*roll)
    cp, sp = np.cos(0.5*pitch), np.sin(0.5*pitch)
    cy, sy = np.cos(0.5*yaw), np.sin(0.5*yaw)
    q = np.array([
        cy*cp*cr + sy*sp*sr,
        cy*cp*sr - sy*sp*cr,
        sy*cp*sr + cy*sp*cr,
        sy*cp*cr - cy*sp*sr])
    return q/np.linalg.norm(q)


def to_rpy(q: np.ndarray) -> np.ndarray:
    """
    Intrinsic ZYX (roll, pitch, yaw) in radians, from a unit quaternion.

    SIGN-INVARIANT: q and -q give the same angles, so the canonicalization
    from_matrix applies does not leak into the seeded Euler state.

    Loses information at pitch = +/-90 degrees, where roll and yaw are not
    separable. That is a property of the representation, and it is why only the
    Euler-domain filters touch this function.
    """
    return np.array([
        np.arctan2(2.0*(q[0]*q[1] + q[2]*q[3]), 1.0 - 2.0*(q[1]**2 + q[2]**2)),
        np.arcsin(2.0*(q[0]*q[2] - q[3]*q[1])),
        np.arctan2(2.0*(q[0]*q[3] + q[1]*q[2]), 1.0 - 2.0*(q[2]**2 + q[3]**2))])

def product(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Hamilton product, scalar-first, in the source implementations' term order."""
    pw, px, py, pz = p
    qw, qx, qy, qz = q
    return np.array([
        pw*qw - px*qx - py*qy - pz*qz,
        pw*qx + px*qw + py*qz - pz*qy,
        pw*qy - px*qz + py*qw + pz*qx,
        pw*qz + px*qy - py*qx + pz*qw])