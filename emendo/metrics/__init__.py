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

    ## Reductions
    'rms',
    'median',
    'p95',
    'maximum',
    'summarize',

    # Constants
    'ORDER',
]