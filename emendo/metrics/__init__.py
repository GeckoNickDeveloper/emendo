"""
Attitude error metrics.

§1.3 / §2.3 — IMPORTS NOTHING FROM sensors/ OR ahrs/. This package takes plain
arrays and returns plain numbers, so a researcher with their own recordings and
their own filter can adopt the definitions without adopting the framework.
§11.5 calls those definitions the stated contribution; a metric that required a
Reference object would not be one.

`import emendo.metrics` must therefore work with the generation half
uninstalled, which tests/test_imports_at_runtime.py asserts by checking that it
loads neither scipy's sensors path nor pygeomag.
"""

# API
## Error
from ._attitude import (
    attitude_error,
    tilt_error,
    heading_error,
    field_error_split,
    convergence_time,
    steady_state_error,
    dynamic_error
)
## Euler (§11.6)
from ._euler import euler_error, gimbal_mask
## Disturbances (§11.7)
from ._disturbances import (
    dipole_mask,
    hard_iron_mask,
    dynamic_mask,
    disturbance_windows,
    recovery_time
)
## Optional: bias and consistency (§11.8)
from ._consistency import bias_error, nees, summarize_nees
## Reductions
from ._reductions import (
    ORDER,
    rms,
    median,
    p95,
    maximum,
    summarize
)

# Export
__all__ = [
    # Functions
    ## Error
    'attitude_error',
    'tilt_error',
    'heading_error',
    'field_error_split',
    'convergence_time',
    'steady_state_error',
    'dynamic_error',
    ## Euler
    'euler_error',
    'gimbal_mask',

    ## Disturbances
    'dipole_mask',
    'hard_iron_mask',
    'dynamic_mask',
    'disturbance_windows',
    'recovery_time',

    ## Optional
    'bias_error',
    'nees',
    'summarize_nees',

    ## Reductions
    'rms',
    'median',
    'p95',
    'maximum',
    'summarize',

    # Constants
    'ORDER',
]