# Imports
from dataclasses import dataclass
from ..sensors.generators import GeneratorConfig
from ..sensors.constraints import LimitsConfig

# Implementation
@dataclass(frozen=True)
class Scenario:
    schema: int
    name: str
    version: str
    description: str
    derived_from: str | None
    keyframes_hash: str
    config: GeneratorConfig      # data + generation selectors
    limits: LimitsConfig         # §6.1 — beside the config, not inside it