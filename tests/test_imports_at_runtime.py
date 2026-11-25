# tests/test_imports_at_runtime.py
"""
Companion to test_import_graph.py, which is pure AST and therefore blind to
anything that fails at class-body execution — a mistyped annotation, a bad
default, a broken metaclass. This file actually imports.

§1.3 is asserted here rather than statically because "does importing metrics
pull in scipy" is a runtime property of the loaded module graph.
"""

import importlib
import subprocess
import sys

import pytest

SUBPACKAGES = [
    "emendo",
    "emendo.constants",
    "emendo.errors",
    "emendo.utils",
    "emendo.metrics",
    "emendo.sensors",
    "emendo.sensors.generators",
    "emendo.sensors.devices",
    "emendo.sensors.noises",
    "emendo.sensors.constraints",
    "emendo.ahrs",
    "emendo.scenarios",
    "emendo.profiles",
    "emendo.capabilities",
    "emendo.bench",
    "emendo.cli",
    "emendo.studio",
]


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_imports(name: str):
    importlib.import_module(name)


# §1.3 — each of these must load without dragging in the other half.
# Run in a subprocess: once a module is in sys.modules, the question
# "did importing X load Y" is unanswerable in-process.
ISOLATION = [
    # v1.3.0 — the root reaches bench by name, on first use only.
    ("emendo",         ["emendo.bench", "emendo.sensors", "numpy"]),
    ("emendo.metrics", ["pygeomag", "emendo.sensors", "emendo.ahrs"]),
    ("emendo.ahrs",    ["scipy", "pygeomag", "emendo.sensors"]),
    ("emendo.constants", ["numpy", "scipy", "pygeomag"]),
    # studio §3.4 — the server is an optional extra; importing the package must
    # not need it, or every emendo command would.
    ("emendo.studio",  ["flask", "werkzeug"]),
]


@pytest.mark.parametrize("module,forbidden", ISOLATION, ids=lambda v: str(v)[:24])
def test_import_isolation(module: str, forbidden: list[str]):
    code = (
        f"import sys, {module}; "
        f"print(','.join(m for m in {forbidden!r} if m in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert not out, (
        f"§1.3 — importing {module} loaded: {out}\n"
        "The two halves must stay independently usable."
    )


# ─── The root: everything reachable, nothing heavy loaded (v1.3.0) ────────────

ROOT_SUBPACKAGES = ["utils", "metrics", "sensors", "ahrs", "scenarios",
                    "profiles", "capabilities", "bench"]


def test_the_inert_members_are_there_at_once():
    import emendo
    assert emendo.__dict__["errors"] is importlib.import_module("emendo.errors")
    assert emendo.__dict__["constants"] is importlib.import_module("emendo.constants")
    with pytest.raises(emendo.errors.EmendoError):
        raise emendo.errors.EmendoError()


@pytest.mark.parametrize("name", ROOT_SUBPACKAGES)
def test_every_subpackage_is_reachable_from_the_root(name: str):
    import emendo
    assert getattr(emendo, name) is importlib.import_module(f"emendo.{name}")
    assert name in dir(emendo) and name in emendo.__all__


def test_all_is_everything_the_root_offers():
    import emendo
    assert sorted(emendo.__all__) == sorted(
        ["__version__", "constants", "errors",
         *emendo._SUBPACKAGES, *emendo._BENCH])
    assert list(emendo._SUBPACKAGES) == ROOT_SUBPACKAGES


def test_the_version_is_the_installed_one():
    import importlib.metadata
    import emendo
    assert emendo.__version__ == importlib.metadata.version("emendo")


def test_touching_one_subpackage_loads_only_it():
    """emendo.metrics through the root costs what `import emendo.metrics`
    costs: the generation half stays unloaded."""
    code = ("import sys, emendo; emendo.metrics.attitude_error; "
            "print(','.join(m for m in ('emendo.sensors', 'emendo.bench', "
            "'pygeomag') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output = True,
                         text = True, check = True).stdout.strip()
    assert not out, f"emendo.metrics loaded: {out}"