# Imports
from dataclasses import dataclass
from ..sensors.generators import GeneratorConfig
from ..sensors.constraints import Limits

# Implementation
@dataclass(frozen = True, kw_only = True)
class Scenario:
    schema_version: int
    name: str
    version: str
    description: str
    derived_from: str | None
    keyframes_hash: str
    config: GeneratorConfig      # data + generation selectors
    limits: Limits               # §6.1 — beside the config, not inside it