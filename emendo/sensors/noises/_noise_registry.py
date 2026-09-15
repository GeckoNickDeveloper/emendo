# Imports
from ._noise_config import NoiseConfig
from ._noise import Noise

# Implementation
class NoiseRegistry:
    @staticmethod
    def create(config: NoiseConfig) -> Noise:  # the config, not a component
        pass
    @staticmethod
    def kinds() -> dict[str, tuple[str, ...]]: # kind -> required fields, §4.10
        pass