# emendo/scenarios/__init__.py
"""
Scenarios — the authored half of §0.1's factorization.

A Scenario is WHAT HAPPENED: the trajectory, how to interpret it, and what would
make it unacceptable. Orthogonal to a Profile, which is what measured it. That
split is what lets the same scenario run against every profile in the corpus.

§2.1 — this package may import sensors/ (it holds a GeneratorConfig and a
Limits) and nothing imports it back.
"""

# API
## Declaration
from ._scenario import Scenario
## Serialization
from ._scenario_serializer import ScenarioSerializer

# Export
__all__ = [
    # Classes
    ## Declaration
    'Scenario',

    ## Serialization
    'ScenarioSerializer',
]