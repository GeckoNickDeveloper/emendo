"""
What a filter is told about the place it runs in (§12).

READ FROM THE RUN, NEVER HARD-CODED BY THE FILTER. v1.2.0 passed the magnetic
field to each estimator's constructor (ConfiguredEstimator), which tied an
instance to one place. Now the constructor holds tuning only, and the harness
hands this record to the start: the same instance scores a run anchored in
Rome and one anchored in Oslo, each against its own field.

PLAIN VALUES. The harness builds it from the run's metadata (§13.4), so this
package still never imports sensors/ (§1.3).
"""

# Imports
import math
from dataclasses import dataclass

import numpy as np

from ..errors import ConfigurationError

# Implementation
@dataclass(frozen = True, kw_only = True, eq = False)
class Environment:
    """
    magnetic_reference   (3,) ENU, µT: the undisturbed field at the anchor
    gravity_magnitude    m/s²
    """
    magnetic_reference: np.ndarray
    gravity_magnitude: float

    def __post_init__(self):
        field = np.array(self.magnetic_reference, dtype = float)
        if field.shape != (3,) or not np.isfinite(field).all():
            raise ConfigurationError(
                f"magnetic_reference must be a finite (3,) ENU vector in µT; "
                f"got shape {field.shape}",
                loc = ("magnetic_reference",),
            )
        # Read-only: a filter that writes into the field it was given would
        # change it for every filter started after it in the same comparison.
        field.setflags(write = False)
        object.__setattr__(self, "magnetic_reference", field)

        gravity = self.gravity_magnitude
        if (isinstance(gravity, bool) or not isinstance(gravity, (int, float))
                or not math.isfinite(gravity) or gravity <= 0.0):
            raise ConfigurationError(
                f"gravity_magnitude must be a finite positive number in m/s²; "
                f"got {gravity!r}",
                loc = ("gravity_magnitude",),
            )
        object.__setattr__(self, "gravity_magnitude", float(gravity))