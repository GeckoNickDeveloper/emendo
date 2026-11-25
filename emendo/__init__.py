"""
emendo — AHRS/INS simulation & benchmarking framework.

EVERYTHING IS REACHABLE FROM HERE, NOTHING HEAVY IS LOADED HERE (§1.3).

    import emendo as E

    E.errors.EmendoError                 # inert members: imported eagerly
    E.metrics.attitude_error(...)        # subpackages: loaded on first use
    E.simulate("s.json", "p.json")       # emendo.bench's API, by name

`constants` and `errors` import nothing heavy, so they are imported eagerly.
Every other subpackage is loaded on first attribute access through a module
__getattr__ (PEP 562): `import emendo` loads neither the generation half nor
scipy nor pygeomag, so someone who only wants `metrics` never pays for
`sensors`. Measured: ~20 ms for `import emendo`, against ~700 ms and a
mandatory pygeomag were every subpackage imported here.

importlib rather than import statements, so the static import graph keeps
"nothing imports bench" true; the TYPE_CHECKING block below is what linters
and type checkers read, and it never runs (tests/test_import_graph.py skips
it for the same reason).
"""

# Imports
import importlib
from typing import TYPE_CHECKING

from . import constants, errors

if TYPE_CHECKING:
    from . import (ahrs, bench, capabilities, metrics, profiles, scenarios,
                   sensors, utils)
    from .bench import (Cold, Result, Run, Warm, evaluate, load_run, simulate,
                        truth)

# Implementation
__version__ = "1.3.0"

#: Subpackages loaded on first use, as emendo.<name>.
_SUBPACKAGES = ("utils", "metrics", "sensors", "ahrs", "scenarios", "profiles",
                "capabilities", "bench")

#: emendo.bench's API, reachable as emendo.<name>.
_BENCH = ("Run", "Result", "Cold", "Warm", "truth", "simulate", "load_run",
          "evaluate")


def __getattr__(name: str):
    if name in _SUBPACKAGES:
        return importlib.import_module(f"emendo.{name}")
    if name in _BENCH:
        return getattr(importlib.import_module("emendo.bench"), name)
    raise AttributeError(f"module 'emendo' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *_SUBPACKAGES, *_BENCH})


# A literal list, not built from the tuples above: linters read it to see the
# TYPE_CHECKING imports as re-exports. tests/test_imports_at_runtime.py keeps
# the three in step.
__all__ = [
    "__version__", "constants", "errors",
    # Subpackages
    "utils", "metrics", "sensors", "ahrs", "scenarios", "profiles",
    "capabilities", "bench",
    # emendo.bench's API
    "Run", "Result", "Cold", "Warm", "truth", "simulate", "load_run",
    "evaluate",
]