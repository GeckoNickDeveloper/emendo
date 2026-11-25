"""
A reusable instrument declaration (§4.3).

THE OTHER HALF OF §0.1's FACTORIZATION. A Scenario is what happened; a Profile
is what measured it. The two are orthogonal, which is what lets the same profile
run against every scenario in the corpus and the same scenario against every
profile — and what makes "this estimator does better on tactical-grade hardware"
a statement the corpus can actually support.

NO PHYSICS HERE. A profile declares sampling, noise, bias and saturation. It
does not know what a trajectory is, and §10.2's `emendo truth` reads exactly one
field from it — sampling.frequency — and nothing else. That boundary is stated
in the spec so it is not eroded by convenience.
"""

# Imports
from dataclasses import dataclass

from ..constants import schema
from ..errors import ConfigurationError
from ..sensors import IMUConfig

# Implementation
@dataclass(frozen = True, kw_only = True, eq = False)
class Profile:
    """
    eq = False (§16.6): the sensor configs below may hold ndarrays (bias, hard
    iron, soft iron), so a generated __eq__ would raise rather than compare.

    See §4.3 for the file layout. Deliberately NOT restated here — a copy of the
    format inside the class that deserializes it is the §5.3 mistake in prose,
    and the copy goes stale first.
    """
    schema_version: int
    name: str
    description: str = ""
    version: str = ""

    config: IMUConfig

    def __post_init__(self):
        # EQUALITY, not a range (§4.5). Major-only versioning means every layout
        # change is breaking, so there is no "older but readable" case.
        if self.schema_version != schema.Schema.PROFILE_CURRENT:
            raise ConfigurationError(
                f"profile schema_version {self.schema_version} != "
                f"{schema.Schema.PROFILE_CURRENT}. This emendo reads only the "
                f"current layout."
            )

        if not self.name:
            raise ConfigurationError("profile name must not be empty")