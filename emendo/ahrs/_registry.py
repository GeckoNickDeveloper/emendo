# emendo/ahrs/_registry.py
"""
Estimator resolution (§12.4).

THE SINGLE SOURCE OF TRUTH for which estimators exist. A name passed to
`emendo evaluate -E madgwick` is valid if and only if it appears in the map
below — there is no parallel enumeration, and constants/enumerations.py
deliberately carries none (§5.3).

EMPTY IN v1. Concrete filters are not yet written, so the map has no entries and
Capabilities.estimators() correctly reports none. That is the honest answer:
offering a name the registry cannot resolve would be worse than offering
nothing.

A LITERAL DICT, NOT A DECORATOR, matching NoiseRegistry and GeneratorRegistry.
Self-registration would make the map's contents depend on which modules have
been imported, so Capabilities would report a different answer depending on
import order — and §4.10 has a frontend generating its dropdown from that.
"""

# Imports
from ._estimator import Estimator

from emendo.ahrs.estimators import Complementary, Madgwick, ExtendedKalman, Mahony, SAAM


# Implementation
class EstimatorRegistry:
    """Name -> implementation class. All static: no state, only a map."""

    _map: dict[str, type[Estimator]] = {
        # Each entry pairs a CLI-visible name with the class that implements
        # it; the name is what appears in a report (§10.4) alongside the
        # instance's version. Written simplest-first.
        "complementary": Complementary,
        "madgwick": Madgwick,
        "ekf": ExtendedKalman,
        "mahony": Mahony,
        "saam": SAAM
    }

    @staticmethod
    def resolve(name: str) -> type[Estimator]:
        """
        The class a name refers to.

        Raises naming the registered set, because the map's keys ARE the
        vocabulary and there is nowhere else to look them up.
        """
        try:
            return EstimatorRegistry._map[name]
        except KeyError:
            raise KeyError(
                f"unknown estimator {name!r}. "
                f"Registered: {EstimatorRegistry.names()}"
            ) from None

    @staticmethod
    def names() -> tuple[str, ...]:
        """
        Every registered name, in declaration order.

        Insertion order rather than sorted: the map is written simplest-first,
        which is the order a report should list them in and the order a reader
        comparing filters would expect.
        """
        return tuple(EstimatorRegistry._map.keys())