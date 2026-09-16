# throwaway_rotation.py — probe, not a test. Delete after.
#
# §5.5 claims RotationSpline(t, 1) returns a BODY-frame angular rate, which is
# undocumented. If true, the generator must convert to world before returning.
#
# Test case: constant rotation about the WORLD z axis. Under a world-frame
# reading the rate is (0,0,w) at every instant. Under a body-frame reading it is
# also (0,0,w) here — so that case cannot distinguish them.
#
# Use a rotation about world z while the body is TILTED 90 deg about x. Then:
#   world-frame rate = (0, 0, w)
#   body-frame rate  = (0, -w, 0)   (or +w; the sign is part of what we learn)

import numpy as np
from scipy.spatial.transform import Rotation, RotationSpline

w = 1.0                                   # rad/s about world z
t = np.linspace(0.0, 4.0, 401)

tilt = Rotation.from_euler("x", 90.0, degrees=True)      # body->world, fixed
spin = Rotation.from_rotvec(np.outer(w * t, [0.0, 0.0, 1.0]))
rots = spin * tilt                        # world-z spin applied to a tilted body

spline = RotationSpline(t, rots)
rate = spline(t, 1)

print("rate at t=2.0 :", np.round(rate[200], 6))
print("expected world:", [0.0, 0.0, w])
print("expected body :", [0.0, -w, 0.0], "or", [0.0, w, 0.0])