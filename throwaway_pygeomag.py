# throwaway_pygeomag.py — probe, not a test. Delete after.
#
# Questions:
#   1. what is the call signature, and what does it return?
#   2. units and frame — physical.Magnetic assumes nT in NED
#   3. what epoch does the installed package bundle?  (closes the one [VERIFY]
#      in physical.py that no identity can close)
#   4. is it scalar-only, or vectorized?  (decides whether divergence (28)'s
#      box-vertex generator would need a rewrite)

import pygeomag

print("pygeomag attrs:", [a for a in dir(pygeomag) if not a.startswith("_")])

model = pygeomag.GeoMag()
print("model attrs:", [a for a in dir(model) if not a.startswith("_")])

# Rome-ish, sea level, mid-2026
result = model.calculate(glat=41.9, glon=12.5, alt=0.0, time=2026.5)
print("result type:", type(result))
print("result attrs:", [a for a in dir(result) if not a.startswith("_")])

for name in ("x", "y", "z", "f", "h", "d", "i"):
    print(f"  {name} = {getattr(result, name, 'MISSING')}")
    
print("###############################")

print("model     :", model.model)
print("life_span :", model.life_span)
print("released  :", model.release_date)

print("###############################")

import numpy as np
try:
    model.calculate(glat=np.array([41.9, 42.0]), glon=12.5, alt=0.0, time=2026.5)
    print("vectorized: yes")
except Exception as e:
    print("vectorized: no —", type(e).__name__, e)