# Imports
from ._estimator import Estimator

# Implementation
class EstimatorRegistry:
    @staticmethod
    def resolve(name: str) -> type[Estimator]:
        pass
    @staticmethod
    def names() -> tuple[str, ...]:
        pass