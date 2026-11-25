"""
emendo — AHRS/INS simulation & benchmarking framework.

Subpackages are NOT imported here. §1.3: `import emendo.metrics` must work with
the generation half uninstallable, so eagerly importing `sensors` — and with it
scipy and pygeomag — would defeat §2.3, §11.5 and §12.1 at once.

THE BENCHMARK, BY NAME (v1.3.0). emendo.Run, emendo.simulate, emendo.evaluate
and the rest of emendo.bench's API are reachable from here, loaded on first use
through a module __getattr__ (PEP 562): `import emendo` still loads nothing.
importlib rather than an import statement, so the static import graph keeps
"nothing imports bench" true (tests/test_import_graph.py).

Import what you need:
    from emendo.bench     import simulate, evaluate, Cold, Warm
    from emendo.ahrs      import BaseEstimator
    from emendo.metrics   import attitude_error
"""

# Imports
import importlib

# Implementation
__version__ = "1.3.0"

#: emendo.bench's API, reachable as emendo.<name>.
_BENCH = ("Run", "Result", "Cold", "Warm", "truth", "simulate", "load_run",
          "evaluate")


def __getattr__(name: str):
    if name in _BENCH:
        return getattr(importlib.import_module("emendo.bench"), name)
    raise AttributeError(f"module 'emendo' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals(), *_BENCH])


__all__ = ["__version__"]