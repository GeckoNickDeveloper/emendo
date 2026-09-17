"""Anchor-fixed magnetic field. selector = "anchor"."""

# Imports
from __future__ import annotations
from typing import TYPE_CHECKING

import numpy as np
from pygeomag import GeoMag

from ...constants import conventions, physical
from ._authored_data import AuthoredData
from ._magnetic_generator import MagneticGenerator

if TYPE_CHECKING:
    # Annotation only. GeneratorConfig imports GeneratorRegistry, which imports
    # this module — a real import here would close that loop. No generator ever
    # CALLS into the config, so the dependency was never real.
    from ._generator_config import GeneratorConfig

# Implementation
class AnchorMagneticGenerator(MagneticGenerator):
    """
    The WMM field at the anchor, held constant over the trajectory.

    ONE EVALUATION PER SCENARIO (§5.8), on the same local-tangent-plane grounds
    as §5.7's anchor-fixed gravity: a scenario spanning enough ground for the
    field to vary meaningfully is already outside the ENU world frame's
    assumption. ZoneRanges caps the box at 1 km per axis, over which the field
    varies by well under a nanotesla.

    That also makes pygeomag's scalar-only interface a non-issue here.
    [VERIFIED: probed] calculate() takes four scalars and rejects arrays
    ("only 0-dimensional arrays can be converted to Python scalars"), so a
    position-VARYING generator would cost one Python call per sample. It is
    the reason divergence (28)'s box-vertex design evaluates eight corners and
    interpolates rather than calling per sample.

    BOTH CONVERSIONS LIVE HERE AND NOWHERE ELSE (§5.8). WMM emits nT in NED;
    the interface returns uT in ENU. §5.8 exists because a leaked NED vector is
    a sign flip and an axis swap that yields a field of the RIGHT MAGNITUDE
    pointing somewhere plausible — the class of bug a magnitude check cannot
    catch, and the reason the conversion is confined to one place.
    """

    def __init__(self, data: AuthoredData, config: GeneratorConfig):
        super().__init__(data, config)

        lat, lon, alt = data.anchor

        # pygeomag takes altitude in KILOMETRES; AnchorRanges.ALTITUDE is in
        # metres, matching every other length in the project. The division is
        # the whole of the unit reconciliation and it happens once.
        #
        # AuthoredData.__post_init__ has already checked data.date against
        # physical.Magnetic.EPOCH_WINDOW, so calculate() cannot be handed a
        # date outside the installed model's span.
        result = GeoMag().calculate(
            glat = lat, glon = lon, alt = alt / 1000.0, time = data.date,
        )

        # NED -> ENU, and nT -> uT.
        #
        # [VERIFIED: probed] At 41.9N 12.5E, WMM-2025 returns x=24580 (north),
        # y=1740 (east), z=39941 (down, POSITIVE — the field dips steeply
        # downward in the northern hemisphere, matching the reported
        # inclination of 58.3 deg). f=46930 nT confirms the unit: Earth's field
        # is ~47 uT, not ~47 nT.
        #
        #   ENU east  = NED y
        #   ENU north = NED x
        #   ENU up    = -NED z        <- the sign that makes this worth isolating
        scale = conventions.Units.NANOTESLA_TO_MICROTESLA
        self._field = np.array(
            [result.y * scale, result.x * scale, -result.z * scale],
            dtype = float,
        )

        # Sanity, not validation. physical.Magnetic.MAGNITUDE_RANGE brackets
        # Earth's 22-67 uT surface span; a value outside it means a unit or
        # frame error in the block above, not an exotic anchor — an unconverted
        # nT figure reads ~47000 and trips this immediately.
        magnitude = float(np.linalg.norm(self._field))
        low, high = physical.Magnetic.MAGNITUDE_RANGE
        if not (low <= magnitude <= high):
            raise ValueError(
                f"computed field magnitude {magnitude:.3f} uT outside "
                f"[{low}, {high}] — check the nT/uT and NED/ENU conversions"
            )

        # Polar weakness, recorded rather than raised.
        #
        # pygeomag flags blackout and caution zones: regions near the magnetic
        # poles where horizontal intensity is too low for magnetic heading to
        # mean anything. A scenario anchored there produces a magnetometer
        # channel that is physically useless, which is a real benchmark concern
        # — an estimator's yaw error would reflect the anchor, not the filter.
        #
        # NOT raised: it is a property of the scenario's intent, not an error,
        # and §6.3 forbids construction failing on feasibility grounds. Exposed
        # so GroundTruth can put it in output metadata (§4.8) and so
        # ConstraintChecker can report it at Tier 6.
        self.in_blackout_zone: bool = bool(result.in_blackout_zone)
        self.in_caution_zone: bool = bool(result.in_caution_zone)

    def magnetic(self, position) -> np.ndarray:
        """
        (N,3) ENU microtesla, broadcast from the single anchor evaluation.

        `position` is accepted and IGNORED. The signature takes it so that a
        position-varying implementation is a new class rather than a new
        interface (§5.8) — and so the facade calls every magnetic generator the
        same way.
        """
        position = np.atleast_2d(np.asarray(position, dtype = float))
        return np.broadcast_to(self._field, (position.shape[0], 3)).copy()