## API
### Modules
#from . import ahrs
#from . import metrics
#from . import profiles
#from . import scenarios
#from . import sensors
#from . import utils
#
## Export
#__all__ = [
#    # Modules
#    'ahrs',
#    'metrics',
#    'profiles',
#    'scenarios',
#    'sensors',
#    'utils',
#]


"""
emendo — AHRS/INS simulation & benchmarking framework.

Subpackages are NOT imported here. §1.3: `import emendo.metrics` must work with
the generation half uninstallable, so eagerly importing `sensors` — and with it
scipy and pygeomag — would defeat §2.3, §11.5 and §12.1 at once.

Import what you need:
    from emendo.scenarios import ScenarioSerializer
    from emendo.sensors   import GroundTruth
    from emendo.metrics   import attitude_error
"""

__version__ = "0.0.1"

__all__ = ["__version__"]