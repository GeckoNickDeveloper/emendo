"""The default magnetic generator: a single anchor lookup (§5.8).

Constant across the volume. A constant field at this scale is physically
adequate — real gradients are far below any magnetometer noise floor — and far
easier to verify. Spatial modelling is deferred behind a `regular-grid`
selector (§15).

**NED -> ENU conversion happens once, here.** Raw model output never escapes the
module. This is a classic silent sign-error source.
"""

from __future__ import annotations

import numpy as np

from ._constants import FIELD_UNITS, NANOTESLA_PER_MICROTESLA
from ._generator_config import GeneratorConfig
from ._magnetic_generator import MagneticGenerator

#: pygeomag takes altitude in kilometres above the ellipsoid; the anchor carries
#: metres, like every other length in the library.
METRES_PER_KILOMETRE = 1e3


class AnchorMagneticGenerator(MagneticGenerator):
    """WMM evaluated once at the anchor, held constant over the volume."""

    def __init__(self, config: GeneratorConfig) -> None:
        super().__init__(config)
        self._field_enu, self._model = self._lookup()
        self._field_enu.setflags(write=False)

    def _lookup(self) -> tuple[np.ndarray, dict]:
        try:
            from pygeomag import GeoMag
        except ImportError as error:  # pragma: no cover - environment dependent
            raise ImportError(
                "the 'default' magnetic generator requires pygeomag; it is "
                "pinned in the reproducibility lockfile because every corpus "
                "artifact depends on it (§13.4)"
            ) from error

        latitude, longitude, altitude = self._data.anchor
        model = GeoMag()
        low, high = model.life_span

        # WMM has a bounded validity window and secular drift. Rejecting an
        # out-of-epoch date is the only option that keeps a corpus artifact
        # meaning what its metadata says it means (§5.8).
        if not low <= self._data.date <= high:
            raise ValueError(
                f"date {self._data.date} is outside the validity window of the "
                f"{model.model} field model, [{low}, {high}]. An out-of-epoch "
                "date extrapolates secular variation and silently corrupts the "
                "magnetometer channel."
            )

        result = model.calculate(
            glat=latitude,
            glon=longitude,
            alt=altitude / METRES_PER_KILOMETRE,
            time=self._data.date,
        )

        # pygeomag returns NED nanotesla: x north, y east, z down.
        north, east, down = float(result.x), float(result.y), float(result.z)
        enu_nanotesla = np.array([east, north, -down], dtype=np.float64)

        described = {
            "magnetic": "anchor",
            "model": str(model.model),
            "model_life_span": [float(low), float(high)],
            "units": FIELD_UNITS,
            "declination_deg": float(result.d),
            "inclination_deg": float(result.i),
            "total_intensity_nT": float(result.f),
        }
        return enu_nanotesla / NANOTESLA_PER_MICROTESLA, described

    # -- evaluation -----------------------------------------------------------

    def _field(self, positions: np.ndarray) -> np.ndarray:
        return np.broadcast_to(
            self._field_enu, (positions.shape[0], 3)
        ).copy()

    @property
    def anchor_field(self) -> np.ndarray:
        """A writable copy of the ENU anchor field.

        The stored vector is read-only, but this returns a copy because
        `Rotation.apply` rejects read-only buffers at its Cython boundary, and
        rotating the anchor field is the first thing a caller does with it.
        """
        return np.array(self._field_enu, copy=True)

    def describe(self) -> dict:
        return dict(self._model)