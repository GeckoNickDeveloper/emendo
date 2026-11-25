# emendo/ahrs/__init__.py
"""
Attitude estimation.

§1.3 — THIS PACKAGE AND sensors/ NEVER IMPORT EACH OTHER. Someone with their own
recordings uses this half and metrics/ without ever loading the generators;
someone with their own filter consumes published arrays without loading either.
That separation is why emendo/__init__.py imports nothing eagerly, and
`emendo evaluate` taking neither -S nor -I is the same promise at the command
line (§10.2).

The boundary is plain arrays. No emendo type crosses it in either direction.
"""

# API
## Modules
from . import estimators
## Abstract
from ._estimator import Estimator
from ._configured import ConfiguredEstimator
## Registry
from ._registry import EstimatorRegistry
## Shared
from ._quaternions import conjugate, from_matrix, to_matrix, to_rpy, from_rpy, product
from ._seed import seed_attitude

# Export
__all__ = [
    # Modules
    'estimators',

    # Classes
    ## Abstract
    'Estimator',
    'ConfiguredEstimator',

    ## Registry
    'EstimatorRegistry',

    ## Shared
    'conjugate',
    'from_matrix',
    'to_matrix',
    'to_rpy',
    'from_rpy',
    'product',
    
    'seed_attitude',
]