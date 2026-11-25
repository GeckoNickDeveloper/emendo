# emendo/ahrs/__init__.py
"""
The estimator interface (§12). No estimators: emendo ships none.

§1.3 — THIS PACKAGE AND sensors/ NEVER IMPORT EACH OTHER. A filter written
against BaseEstimator loads neither the generators nor scipy; it is scored by
the harness (emendo.bench) on published runs.

The name leaves room for the INS peer (§1.2) as emendo.ins.
"""

# API
from ._estimator import BaseEstimator
from ._environment import Environment

# Export
__all__ = [
    # Classes
    'BaseEstimator',
    'Environment',
]