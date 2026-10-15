# emendo/ahrs/estimators/_seed.py
"""
The shared initial attitude (divergence (68)).

WHY ONE SEED FOR EVERY ESTIMATOR. Each published implementation initializes
differently: Madgwick runs ecompass under a NED assumption, Complementary takes
its first tilt solution, an EKF takes whatever q0 it was handed. Letting each
keep its own makes the first second of every error curve a comparison of
initializers rather than of filters, and the convergence metric (§11) is
computed over exactly that window.

THE SEED IS SAMPLE -1, IDENTICAL TO SAMPLE 0. The estimator is handed an
algebraic attitude derived from the first accelerometer and magnetometer
reading, then processes that same sample normally. No sample is consumed and no
integration happens before t[0].

TRIAD, NOT A TILT-THEN-HEADING SOLUTION. Heading from the measurement alone is
referenced to MAGNETIC north and is wrong by the declination; TRIAD uses the
known reference vector, so it is exact at any declination -- measured at
1e-16 over four attitudes times three declinations.
"""

# Imports
import numpy as np

from ._quaternions import conjugate, from_matrix

# Implementation
def seed_attitude(accel: np.ndarray, mag: np.ndarray,
                  magnetic_ref: np.ndarray) -> np.ndarray:
    """
    Algebraic attitude from one accelerometer/magnetometer sample.

    Returns (4,) scalar-first, world->body, matching Reference.quat_ref.

    accel is SPECIFIC FORCE, so at rest it points UP and the world reference is
    +z, not -z. Using the gravity direction here instead produces an upside-down
    seed that the filter then converges away from, which reads as a slow filter
    rather than a sign error. Gravity is the primary vector because it is the
    better-conditioned of the two.
    """
    accel = np.asarray(accel, dtype = float).reshape(3)
    mag = np.asarray(mag, dtype = float).reshape(3)
    magnetic_ref = np.asarray(magnetic_ref, dtype = float).reshape(3)

    accel_norm = np.linalg.norm(accel)
    if not accel_norm > 0.0:
        raise ValueError(
            "accelerometer sample is zero, so there is no vertical reference "
            "to seed from. A body in free fall reads zero specific force; the "
            "seed has no answer there and must not invent one."
        )
    if not np.linalg.norm(mag) > 0.0:
        raise ValueError(
            "magnetometer sample is zero, so there is no heading reference."
        )

    b1 = accel / accel_norm
    b2 = np.cross(b1, mag)
    b2_norm = np.linalg.norm(b2)
    if not b2_norm > 0.0:
        raise ValueError(
            "accelerometer and magnetometer samples are parallel, so they "
            "span no plane and fix no attitude. Physically this is a magnetic "
            "pole, where §6's blackout zone applies."
        )
    b2 /= b2_norm
    b3 = np.cross(b1, b2)

    r1 = np.array([0.0, 0.0, 1.0])
    r2 = np.cross(r1, magnetic_ref)
    r2 /= np.linalg.norm(r2)
    r3 = np.cross(r1, r2)

    body_to_world = np.c_[r1, r2, r3] @ np.c_[b1, b2, b3].T
    return conjugate(from_matrix(body_to_world))