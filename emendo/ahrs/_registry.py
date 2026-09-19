# Imports
from ._estimator import Estimator

# Implementation
class EstimatorRegistry:
    _map: dict[str, type] = {}          # populated at Tier 9

    @staticmethod
    def names() -> tuple[str, ...]:
        return tuple(EstimatorRegistry._map.keys())