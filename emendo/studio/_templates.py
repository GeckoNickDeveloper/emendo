"""
What `new` opens: the smallest document emendo accepts.

A NEW SCENARIO is a body at rest at the origin. Everything that is a FACT about
the library is read from it — the order, endpoint condition and minimum
keyframe count of the chosen interpolant, the geomagnetic model's validity
window — so the template stays valid when those change. What remains below is
a CHOICE, and the settings endpoint exists to change it.

The attitude selector is `spline`, not whichever the registry lists first:
`velocity_aligned` derives heading from motion, and a body at rest has none.

A NEW PROFILE is white noise on all three sensors at 100 Hz, with no bias,
saturation, quantisation or iron terms (ruling). The densities are typical
consumer-MEMS orders of magnitude [UNSOURCED], inside emendo's own bounds.
"""

# Imports
from ..constants import conventions, physical, schema
from ..sensors.generators import GeneratorRegistry

# Implementation
SCENARIO_NAME = "untitled"
SCENARIO_DURATION = 10.0                   # s
SCENARIO_ANCHOR = (0.0, 0.0, 0.0)          # lat deg, lon deg, alt m
SCENARIO_ATTITUDE = "spline"

PROFILE_NAME = "untitled"
PROFILE_FREQUENCY = 100.0                  # Hz
PROFILE_NOISE = "white"
PROFILE_DENSITY = {                        # per sqrt(Hz), in each channel's unit
    "accelerometer": 1.0e-3,               # m/s^2
    "gyroscope": 1.0e-4,                   # rad/s
    "magnetometer": 1.0e-1,                # uT
}


def scenario() -> dict:
    """A new scenario, in file form."""
    kinematic = GeneratorRegistry.kinematic_selectors()[0]
    order = GeneratorRegistry.supported_orders(kinematic)[0]
    endpoint = GeneratorRegistry.supported_endpoints(kinematic)[0]
    count = GeneratorRegistry.kinematic_class(kinematic).minimum_keyframes(order)

    t = [SCENARIO_DURATION * i / (count - 1) for i in range(count)]
    rest = [[0.0, 0.0, 0.0] for _ in t]
    first, last = physical.Magnetic.EPOCH_WINDOW

    return {
        "schema_version": schema.Schema.SCENARIO_CURRENT,
        "name": SCENARIO_NAME,
        "description": "",
        "version": "",
        "derived_from": "",
        "config": {
            "authored": {
                "anchor": list(SCENARIO_ANCHOR),
                "date": (first + last) / 2,
                "position": {"t": t, "values": rest},
                "attitude": {"t": t, "values": rest},
            },
            "kinematic": kinematic,
            "attitude": SCENARIO_ATTITUDE,
            "magnetic": GeneratorRegistry.magnetic_selectors()[0],
            "spline_order": order,
            "endpoint_conditions": {"start": endpoint, "end": endpoint},
        },
        "limits": {"enforce": "warn"},
    }
    

def profile() -> dict:
    """A new profile, in file form."""
    return {
        "schema_version": schema.Schema.PROFILE_CURRENT,
        "name": PROFILE_NAME,
        "description": "",
        "version": "",
        "config": {
            "sampling": {"frequency": PROFILE_FREQUENCY, "oversampling": 1,
                         "aliasing": False, "filter_order": 4},
            **{channel: {"noise": {"kind": PROFILE_NOISE,
                                   "density": PROFILE_DENSITY[channel]},
                         "decimation": 1}
               for channel in conventions.Channels.ALL},
        },
    }