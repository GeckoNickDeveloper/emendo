"""
Quaternion helpers, PRIVATE (v1.3.0). Not exported: emendo ships no filter, and
the harness (bench) needs only the product and the conjugate, to apply a warm
start's offset. The matrix and Euler conversions left with the ports.

NUMPY ONLY, DELIBERATELY. scipy's Rotation would do both in one line each, but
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

    The conjugate of a correct answer is a plausible error curve with nothing
    visibly wrong about it, which is why inversion is one named function rather
    than a sign flip spelled out at each call site.
    """
    return np.array([q[0], -q[1], -q[2], -q[3]])


def product(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Hamilton product, scalar-first."""
    pw, px, py, pz = p
    qw, qx, qy, qz = q
    return np.array([
        pw*qw - px*qx - py*qy - pz*qz,
        pw*qx + px*qw + py*qz - pz*qy,
        pw*qy - px*qz + py*qw + pz*qx,
        pw*qz + px*qy - py*qx + pz*qw])