# Imports
from . import Scenario
from ..sensors.generators import GeneratorData

# Implementation
class ScenarioSerializer:
    @staticmethod
    def to_dict(scenario: Scenario) -> dict:
        pass
    @staticmethod
    def from_dict(d: dict) -> Scenario:
        pass
    @staticmethod
    def keyframes_hash(data: GeneratorData) -> str:
        pass