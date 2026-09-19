"""
A complete physical situation (§4.2).

THE FACTORIZATION (§0.1): a Scenario is WHAT HAPPENED — the trajectory, how to
interpret it, and what would make it unacceptable. A Profile is WHAT MEASURED
IT. The two are orthogonal, which is why the same scenario runs against every
profile in the corpus and the same profile runs against every scenario.

LIMITS SIT BESIDE GeneratorConfig, NOT INSIDE IT (§6.1). They are siblings: the
config produces a trajectory, the limits say what would make it unacceptable.
Nesting limits inside the generator config would let a generator consult its own
constraints, which is the coupling §7.3's parallel-consumer arrangement exists
to prevent.
"""

# Imports
from dataclasses import dataclass

from ..constants import schema
from ..errors import ConfigurationError
from ..sensors.constraints import Limits
from ..sensors.generators import GeneratorConfig

# Implementation
@dataclass(frozen = True, kw_only = True, eq = False)
class Scenario:
    """
    eq = False (§16.6): holds a GeneratorConfig holding ndarrays. Use
    config.authored.authored_hash to ask whether two scenarios describe the same
    authored input.
    """
    schema_version: int
    name: str
    description: str = ""
    version: str = ""
    derived_from: str = ""

    config: GeneratorConfig
    limits: Limits

    def __post_init__(self):
        # EQUALITY, not a range (§4.5). Major-only versioning means every layout
        # change is breaking, so there is no "older but readable" case. A file
        # from a newer emendo is refused for the same reason as one from an
        # older: this reader does not know its layout.
        if self.schema_version != schema.Schema.SCENARIO_CURRENT:
            raise ConfigurationError(
                f"scenario schema_version {self.schema_version} != "
                f"{schema.Schema.SCENARIO_CURRENT}. This emendo reads only the "
                f"current layout."
            )

        if not self.name:
            raise ConfigurationError("scenario name must not be empty")

    @property
    def authored_hash(self) -> str:
        """Content hash of the authored input. Delegated, not stored."""
        return self.config.authored.authored_hash