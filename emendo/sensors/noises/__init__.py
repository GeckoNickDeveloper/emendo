"""
Noise processes.

EXPORT SURFACE — the six config classes are exported because ProfileSerializer
and SensorConfig both name them. The six Noise implementations are NOT: nothing
outside this package constructs them, because NoiseRegistry.create is the only
sanctioned path (§0.2, §5.3). Exporting them would make a second path available
and give a caller a way to pair an implementation with a config the registry
never approved.

Noise itself IS exported — Device declares a field of that type — but as a type,
not as something to instantiate.
"""

# API
## Config
from ._noise_config import (
    NoiseConfig,
    SilentNoiseConfig,
    WhiteNoiseConfig,
    PinkNoiseConfig,
    BrownNoiseConfig,
    BlueNoiseConfig,
    VioletNoiseConfig,
)
## Abstract
from ._noise import Noise
## Registry
from ._noise_registry import NoiseRegistry

# Export
__all__ = [
    # Classes
    ## Config
    'NoiseConfig',
    'SilentNoiseConfig',
    'WhiteNoiseConfig',
    'PinkNoiseConfig',
    'BrownNoiseConfig',
    'BlueNoiseConfig',
    'VioletNoiseConfig',

    ## Abstract
    'Noise',

    ## Registry
    'NoiseRegistry',
]