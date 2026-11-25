"""
Trajectory constraints.

A PARALLEL CONSUMER OF THE GENERATOR (§7.3), not a stage in the pipeline.
ConstraintChecker reads the same Generator that GroundTruth does and the two
never touch each other. Constraints are properties of the TRAJECTORY — where the
body went and how fast — so this package sees no gravity, no attitude and no
frame conversion.

§6.1 — this package imports generators/ for the §5.2.1 structural interface, and
generators/ imports nothing from here. The direction is what keeps a generator
from consulting its own limits.
"""

# API
## Declaration
from ._zone import Zone
from ._limits import Limits
## Evaluation
from ._flags import Violation
from ._check import ConstraintChecker
from ._report import ConstraintReport

# Export
__all__ = [
    # Classes
    ## Declaration
    'Zone',
    'Limits',

    ## Evaluation
    'Violation',
    'ConstraintChecker',
    'ConstraintReport',
]