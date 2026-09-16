# throwaway_velocity_aligned.py — probe, not a test. Delete after.
#
# Three questions, in increasing order of how much they would cost to get wrong:
#   1. does Rotation.from_matrix silently alter a near-orthonormal triad?
#   2. is `base * roll` body-frame roll, or world-frame?
#   3. which way do body y and z actually point, given x=forward and
#      y = reference x forward with reference = ENU up?
#
# Q3 is the one that decides the sign of every gyro channel, so it needs a
# heading that is NOT along a world axis — an eastward flight makes body and
# world coincide and hides the answer.

import numpy as np
from scipy.spatial.transform import Rotation

up = np.array([0.0, 0.0, 1.0])          # ENU

def frame(forward):
    """The construction from rotation(), for one sample."""
    forward = np.asarray(forward, float)
    forward = forward / np.linalg.norm(forward)
    right = np.cross(up, forward)
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    return forward, right, down


# ── Q1 — does from_matrix preserve the triad? ─────────────────────────────────
f, r, d = frame([1.0, 1.0, 0.3])                    # arbitrary, non-axis heading
m = np.stack([f, r, d], axis=-1)

print("Q1  orthonormal in:  det=%.15f  max|M M^T - I|=%.2e"
      % (np.linalg.det(m), np.abs(m @ m.T - np.eye(3)).max()))

rot = Rotation.from_matrix(m)
back = rot.as_matrix()
print("Q1  from_matrix altered it by: %.2e" % np.abs(back - m).max())


# ── Q2 — which frame does the roll act in? ────────────────────────────────────
# Fly NORTH and level: forward = (0,1,0). Then body x = world y.
# A 90 deg roll about the BODY x should rotate about world y.
# A 90 deg roll about the WORLD x would rotate about world x. Distinguishable.
f, r, d = frame([0.0, 1.0, 0.0])
base = Rotation.from_matrix(np.stack([f, r, d], axis=-1))
roll = Rotation.from_euler("x", 90.0, degrees=True)

print()
print("Q2  base axes:  x(fwd)=%s  y=%s  z=%s" % (np.round(f,3), np.round(r,3), np.round(d,3)))
for label, composed in (("base * roll", base * roll), ("roll * base", roll * base)):
    # Where does the BODY x axis end up? Roll about body x must leave it fixed.
    body_x_in_world = composed.apply([1.0, 0.0, 0.0])
    print("    %-12s body x -> %s   (unchanged means roll was about body x)"
          % (label, np.round(body_x_in_world, 6)))


# ── Q3 — does body y point right or left? ─────────────────────────────────────
# Fly EAST, level: forward = (1,0,0). "Right" from the pilot's seat is SOUTH,
# i.e. world -y = (0,-1,0). "Up" through the canopy is world +z.
f, r, d = frame([1.0, 0.0, 0.0])
print()
print("Q3  flying EAST, level:")
print("    x (forward) = %s   expect ( 1, 0, 0)" % np.round(f, 6))
print("    y           = %s   right is (0,-1,0), left is (0, 1,0)" % np.round(r, 6))
print("    z           = %s   up is    (0, 0,1), down is (0, 0,-1)" % np.round(d, 6))
print()
print("    -> conventions.Frames.BODY must say which of these it is.")
print("       x-fwd/y-right/z-down is FRD; x-fwd/y-left/z-up is FLU.")


# ── Bonus — does the vertical switch actually fire, and how hard? ─────────────
print()
print("Q4  reference switch, climbing from 80 to 90 deg:")
for pitch_deg in (80.0, 84.0, 84.3, 85.0, 89.0):
    p = np.radians(pitch_deg)
    fwd = np.array([np.cos(p), 0.0, np.sin(p)])
    print("    pitch %4.1f deg  |forward . up| = %.4f  switches: %s"
          % (pitch_deg, abs(fwd @ up), abs(fwd @ up) > 0.995))