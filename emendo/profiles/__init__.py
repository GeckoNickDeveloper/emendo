# emendo/profiles/__init__.py
"""
Profiles — the instrument half of §0.1's factorization.

A Profile is WHAT MEASURED IT: sampling, noise, bias, saturation. It knows
nothing about trajectories, and §10.2's `emendo truth` reads exactly one field
from it — sampling.frequency.

§2.1 — this package may import sensors/ (it holds an IMUConfig) and nothing
imports it back.
"""

# API
## Declaration
from ._profile import Profile
## Serialization
from ._profile_serializer import ProfileSerializer

# Export
__all__ = [
    # Classes
    ## Declaration
    'Profile',

    ## Serialization
    'ProfileSerializer',
]