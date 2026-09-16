# throwaway.py — probe, not a test. Delete after.
#
# Answers three questions the base class assumes:
#   1. does make_interp_spline take explicit vector-valued bc_type at k=3, k=5?
#   2. do the boundary conditions actually hold at the ends?
#   3. does unique-plus-domain-filter on PPoly.x recover the authored knots?

import numpy as np
from scipy.interpolate import BSpline, PPoly, make_interp_spline

t = np.linspace(0.0, 10.0, 7)
v = np.random.default_rng(0).standard_normal((7, 3))
z = np.zeros(3)                       # NOT 0.0 — value must match data width

for k, bc in ((3, [(1, z)]), (5, [(1, z), (2, z)])):
    s = make_interp_spline(t, v, k=k, bc_type=(bc, bc))
    print(f"k={k}  knots={s.t.size}  coef={s.c.shape}")

    for order in range(1, (k - 1) // 2 + 1):
        d = s.derivative(order)
        print(f"  d{order} ends:", np.round(d(t[0]), 12), np.round(d(t[-1]), 12))

    # PPoly.from_spline cannot take a vector-valued BSpline — legacy fitpack
    # path, 1-D coefficients only. Per axis, reusing the SAME solved knots and
    # a slice of the SAME solved coefficients: a view, not a refit.
    ppolys = [PPoly.from_spline(BSpline(s.t, s.c[:, j], s.k))
              for j in range(s.c.shape[1])]

    print(f"  ppoly.x  = {np.round(ppolys[0].x, 3)}")
    print(f"  ppoly.c  = {ppolys[0].c.shape}   (degree+1, n_intervals)")

    uniq = np.unique(ppolys[0].x)
    inside = uniq[(uniq >= t[0]) & (uniq <= t[-1])]
    print(f"  recovered knots match authored: {np.allclose(inside, t)}")

    # THE AGREEMENT CONTRACT (§5.2.1): segment_poly must reproduce the sampled
    # method. Evaluate segment 0's acceleration polynomial in LOCAL time and
    # compare against the BSpline's second derivative at the same instants.
    breaks = inside
    coef = np.stack([p.derivative(2).c[:, np.searchsorted(p.x, breaks[0], side="right") - 1]
                     for p in ppolys], axis=-1)          # (K,3)
    tau = np.linspace(0.0, breaks[1] - breaks[0], 5)
    from_poly = np.stack([np.polyval(coef[:, j], tau) for j in range(3)], axis=-1)
    from_spline = s.derivative(2)(breaks[0] + tau)
    print(f"  segment_poly agrees with acceleration(): "
          f"{np.allclose(from_poly, from_spline)}  "
          f"max|diff|={np.abs(from_poly - from_spline).max():.2e}")
    print()