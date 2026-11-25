"""
How the filters in an evaluation start (§12, v1.3.0).

THE SAME FOR EVERY FILTER IN A COMPARISON, chosen by the evaluation and
recorded in the report. Both take effect at the end of the scenario's initial
rest; scoring starts there.

    Cold()                    the filter initialises itself from the whole
                              initial rest. The scenario must declare one.
    Warm(offset=None)         the filter is handed the truth at t[0] and skips
                              the rest; without a rest it starts at sample 0.
    Warm(offset=(axis, deg))  the same, wrong by a known world-frame rotation,
                              so convergence from a known distance can be
                              measured.

THE OFFSET IS THE ERROR AT THE START. q0 = q_ref[0] ⊗ q_off⁻¹, so the error
rotation of §11.1, q0⁻¹ ⊗ q_ref, is exactly q_off: `deg` about the WORLD `axis`.
An offset about [0, 0, 1] is a pure heading error; about [1, 0, 0], a pure tilt.
"""

# Imports
import math
from dataclasses import dataclass, field

import numpy as np

from ..ahrs._quaternions import conjugate, product
from ..errors import ConfigurationError

# Implementation
@dataclass(frozen = True)
class Cold:
    """Every filter initialises itself from the scenario's initial rest."""

    kind = "cold"

    def describe(self) -> dict:
        """The report's `start` block."""
        return {"kind": self.kind, "offset": None}


@dataclass(frozen = True)
class Warm:
    """
    Every filter is handed q_ref[0], with `offset` applied if given.

    offset   None, or (axis, deg): a world-frame (ENU) axis of any non-zero
             length and an angle in degrees.
    """

    offset: tuple | None = None
    _axis: tuple = field(init = False, repr = False, compare = False)

    kind = "warm"

    def __post_init__(self):
        axis = (0.0, 0.0, 1.0)
        if self.offset is not None:
            try:
                direction, degrees = self.offset
                direction = np.asarray(direction, dtype = float)
                degrees = float(degrees)
            except (TypeError, ValueError):
                raise ConfigurationError(
                    f"offset must be (axis, deg); got {self.offset!r}",
                    loc = ("offset",)) from None
            norm = np.linalg.norm(direction) if direction.shape == (3,) else 0.0
            if not (math.isfinite(norm) and norm > 0.0 and math.isfinite(degrees)):
                raise ConfigurationError(
                    f"offset axis must be a finite, non-zero (3,) vector and "
                    f"the angle finite; got {self.offset!r}", loc = ("offset",))
            axis = tuple(float(v) for v in direction / norm)
            object.__setattr__(self, "offset",
                               (tuple(float(v) for v in direction), degrees))
        object.__setattr__(self, "_axis", axis)

    def describe(self) -> dict:
        """The report's `start` block. The axis as given, the angle in degrees."""
        return {"kind": self.kind,
                "offset": None if self.offset is None
                else [list(self.offset[0]), self.offset[1]]}

    def initial(self, q_ref0: np.ndarray) -> np.ndarray:
        """q0 = q_ref[0] ⊗ q_off⁻¹: (4,), world -> body."""
        q_ref0 = np.asarray(q_ref0, dtype = float).reshape(4)
        if self.offset is None:
            return q_ref0.copy()
        half = math.radians(self.offset[1]) / 2.0
        q_off = np.array([math.cos(half), *(math.sin(half) * np.array(self._axis))])
        return product(q_ref0, conjugate(q_off))