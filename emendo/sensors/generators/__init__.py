# emendo/sensors/generators/__init__.py
"""
Trajectory, attitude and field generation.

EXPORT SURFACE — the three ABCs are exported because subclassing them is how a
new generator is written, and because _generator_registry's type annotations
name them. The five CONCRETES are NOT: nothing outside this package constructs
one directly, since GeneratorRegistry is the only sanctioned path (§5.3), and
exporting them would offer a second route that bypasses the selector validation
GeneratorConfig performs.

BSplineKinematicGenerator is likewise unexported — it is shared machinery, not
an interface. A third interpolating generator would subclass it from inside this
package.

IMPORT ORDER matters here but is not a cycle: the registry imports the
concretes, which import the ABCs, which import the config and authored data.
Listing data and config first makes that order explicit rather than incidental.
"""

# API
## Authored input
from ._authored_data import AuthoredData, Timeline
from ._generator_config import GeneratorConfig

## Abstract
from ._attitude_generator import AttitudeGenerator
from ._kinematic_generator import KinematicGenerator
from ._magnetic_generator import MagneticGenerator

## Registry
from ._generator_registry import GeneratorRegistry

## Facade
from ._generator import Generator

# Export
__all__ = [
    # Classes
    ## Authored input
    'Timeline',
    'AuthoredData',
    'GeneratorConfig',

    ## Abstract
    'KinematicGenerator',
    'AttitudeGenerator',
    'MagneticGenerator',

    ## Registry
    'GeneratorRegistry',

    ## Facade
    'Generator',
]