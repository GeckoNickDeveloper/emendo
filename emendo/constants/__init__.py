"""
Constants — inert, imported by everything, importing nothing.

PUBLIC MODULE EXCEPTION. This is the only package in emendo whose modules are
public (no leading underscore) and exported as modules rather than flattened
into names. Everywhere else, §2 requires private modules reached through the
package __init__.

The exception is justified by three properties this package has and no other
does: it contains no ABCs, no registries and no behaviour, so there is no
implementation to encapsulate; its subject split IS the interface, and
qualifying a constant with its subject is what makes it readable
(`conventions.Quaternions.ORDER` over a bare `ORDER`); and it sits at the
bottom of the dependency graph, so nothing here can become a back door into
anything else.

That third property is what makes this safe and is also the test for whether
the exception may be extended. It may not be applied to `utils/`, which imports
constants and errors and is therefore a path between packages (§2.5).

USAGE
    from ..constants import ranges, conventions, physical, enumerations

    ranges.LimitRanges.VELOCITY
    ranges.Epsilons.VELOCITY
    conventions.Quaternions.ORDER
    conventions.Channels.ALL
    physical.Gravity.NOMINAL
    enumerations.Orientation.MODES

The *Ranges suffix is deliberate. Qualified access alone would make
`ranges.Limits` unambiguous against `constraints.Limits`, but qualified access
is a convention and a flat import is one line away — the suffix costs eight
characters and removes the collision permanently.

NOT EXPORTED FLATLY. No `from .ranges import LimitRanges` here: the whole point
is that a call site names the subject. Flattening would reintroduce the
collision this package was split to avoid.
"""

# API
## Modules
from . import conventions
from . import enumerations
from . import physical
from . import ranges
from . import schema

# Export
__all__ = [
    # Modules
    'conventions',
    'enumerations',
    'physical',
    'ranges',
    'schema',
]