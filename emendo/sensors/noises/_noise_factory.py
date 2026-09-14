# Imports
from . import (
    NoiseConfig,
    Noise
)

# Implementation
class NoiseFactory:
    @staticmethod
    def create(config: NoiseConfig) -> Noise:  # the config, not a component
        pass
    @staticmethod
    def kinds() -> dict[str, tuple[str, ...]]: # kind -> required fields, §4.10
        pass