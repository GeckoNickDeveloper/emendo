# emendo/sensors/generators/__init__.py
"""
Trajectory, attitude and field generation.

EXPORT SURFACE — the three ABCs are exported because subclassing them is how a
new generator is written, and because GeneratorRegistry's annotations name them.
The five CONCRETES are NOT: nothing outside this package constructs one
directly, since GeneratorRegistry is the only sanctioned path (§5.3), and
exporting them would offer a second route bypassing the selector validation
GeneratorConfig performs.

BSplineKinematicGenerator is likewise unexported — shared machinery, not an
interface. A third interpolating generator would subclass it from inside here.

IMPORT ORDER is deliberate but is not a cycle. The registry imports the
concretes, which import the ABCs, which import AuthoredData. GeneratorConfig
imports the registry at runtime; the concretes name GeneratorConfig only in
ANNOTATIONS and import it under TYPE_CHECKING, which is what keeps the runtime
graph acyclic.
"""

# API
## Authored input
from ._authored_data import Timeline, AuthoredData
from ._dipole import Dipole
from ._rest import Rest
from ._endpoint_conditions import EndpointConditions
from ._generator_config import GeneratorConfig
## Abstract
from ._kinematic_generator import KinematicGenerator
from ._attitude_generator import AttitudeGenerator
from ._magnetic_generator import MagneticGenerator
## Registry
from ._generator_registry import GeneratorRegistry
## Facade
from ._generator import Generator
## Drawing
from ._field_lines import FieldLine, trace_field_lines

# Export
__all__ = [
    # Classes
    ## Authored input
    'Timeline',
    'AuthoredData',
    'Dipole',
    'Rest',

    'EndpointConditions',
    'GeneratorConfig',

    ## Abstract
    'KinematicGenerator',
    'AttitudeGenerator',
    'MagneticGenerator',

    ## Registry
    'GeneratorRegistry',

    ## Facade
    'Generator',
    
    ## Drawing
    'FieldLine',
    'trace_field_lines',
]