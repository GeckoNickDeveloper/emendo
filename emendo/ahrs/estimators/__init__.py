"""
Concrete attitude estimators (§12.3).

ONE MODULE PER ALGORITHM, and nothing else. The shared machinery sits one level
up in ahrs/: _base.py (configuration and the cold start), _seed.py (the TRIAD
attitude every filter is given, so the first second of an error curve compares
filters rather than initializers) and _quaternions.py (the single frame
crossing). A reader opening this directory should see the filter list.

NAMES ARE THE REGISTRY'S, NOT THIS FILE'S. Importing a class here does not
register it; _registry.py's literal map does, and it is the only vocabulary
(§5.3, §12.4).
"""

# API
from ._complementary import Complementary
from ._madgwick import Madgwick
from ._ekf import ExtendedKalman
from ._mahony import Mahony
from ._saam import SAAM

# Export
__all__ = [
    'Complementary',
    'Madgwick',
    'ExtendedKalman',
    'Mahony',
    'SAAM',
]