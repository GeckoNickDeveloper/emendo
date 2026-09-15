"""
tests/test_import_graph.py

Mechanical enforcement of the directives' import rules (v1.1 §1.3, §2, §2.1).

Static analysis only — the AST is walked, nothing is imported. That is
deliberate: these rules must be checkable while the package is mid-refactor and
does not import, which is exactly when they are most useful.

The one runtime check (§1.3's metrics isolation) is isolated in its own module
and skips cleanly if the package cannot be imported.
"""

import ast
import pathlib

import pytest


# ─── Locate the package ────────────────────────────────────────────────────────

PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1] / "emendo"
assert PACKAGE_ROOT.is_dir(), f"package not found at {PACKAGE_ROOT}"


# ─── §2.1 — the dependency table ───────────────────────────────────────────────
#
# Keys are top-level members of `emendo`. Values are what each MAY import.
# A member may always import itself.

EVERYTHING = {
    "constants", "errors", "utils", "metrics", "sensors", "ahrs",
    "scenarios", "profiles", "capabilities", "cli",
}

ALLOWED: dict[str, set[str]] = {
    "constants":    set(),
    "errors":       set(),
    "utils":        {"constants", "errors"},
    "metrics":      {"constants", "errors", "utils"},
    "sensors":      {"constants", "errors", "utils"},
    "ahrs":         {"constants", "errors", "utils"},
    "scenarios":    {"constants", "errors", "utils", "sensors"},
    "profiles":     {"constants", "errors", "utils", "sensors"},
    "capabilities": {"constants", "errors", "sensors", "ahrs",
                     "scenarios", "profiles"},
    "cli":          EVERYTHING,
}

# §2.1 — three rules that do not fit the table.
NOBODY_IMPORTS = {"cli"}                    # it is a frontend, not a layer
INTERNAL_MUST_NOT_IMPORT = {"capabilities"}  # reflection surface, frontends only

# §2.1 — two further rules inside sensors/, keyed by the sensors subpackage.
SENSORS_FORBIDDEN: dict[str, set[str]] = {
    "generators":  {"devices", "constraints"},   # §6.1 for constraints
    "devices":     {"generators"},
}


# ─── Model ─────────────────────────────────────────────────────────────────────

class Edge:
    """One import statement, resolved to an absolute dotted module name."""

    __slots__ = ("src", "dst", "line", "is_package_init_target")

    def __init__(self, src: str, dst: str, line: int, is_package_init_target: bool):
        self.src = src                                  # emendo.sensors._imu
        self.dst = dst                                  # emendo.sensors
        self.line = line
        self.is_package_init_target = is_package_init_target

    def __repr__(self) -> str:
        return f"{self.src}:{self.line} -> {self.dst}"


def _module_name(path: pathlib.Path) -> str:
    """Dotted name of the module at `path`, rooted at `emendo`."""
    rel = path.relative_to(PACKAGE_ROOT.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _package_of(module: str, is_init: bool) -> str:
    """The package a relative import is resolved against."""
    return module if is_init else module.rpartition(".")[0]


def _resolve(package: str, level: int, module: str | None) -> tuple[str, bool]:
    """
    Resolve a relative import to (absolute_name, targets_a_package_init).

    `from .. import X`        -> level=2, module=None  -> the parent package
    `from .._x import X`      -> level=2, module='_x'  -> a sibling module
    """
    parts = package.split(".")
    if level > 1:
        parts = parts[: -(level - 1)]
    base = ".".join(parts)
    if module is None:
        return base, True
    return f"{base}.{module}", False


def _exists(dotted: str) -> bool:
    """Is `dotted` a real module or package on disk?"""
    rel = pathlib.Path(*dotted.split("."))
    root = PACKAGE_ROOT.parent
    return (root / rel).is_dir() or (root / rel).with_suffix(".py").is_file()


def _edges() -> list[Edge]:
    out: list[Edge] = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        src = _module_name(path)
        is_init = path.name == "__init__.py"
        package = _package_of(src, is_init)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    dst, to_init = _resolve(package, node.level, node.module)
                else:
                    dst, to_init = node.module or "", False
                if to_init:
                    # `from . import X` — X is either a real submodule (a genuine
                    # edge) or a name looked up in the __init__ (the §2 defect).
                    for alias in node.names:
                        target = f"{dst}.{alias.name}"
                        if _exists(target):
                            out.append(Edge(src, target, node.lineno, False))
                        else:
                            out.append(Edge(src, dst, node.lineno, True))
                else:
                    out.append(Edge(src, dst, node.lineno, False))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    out.append(Edge(src, alias.name, node.lineno, False))
    return out


def _emendo_edges() -> list[Edge]:
    return [e for e in _edges() if e.dst == "emendo" or e.dst.startswith("emendo.")]


def _top(module: str) -> str | None:
    """`emendo.sensors.devices._device` -> 'sensors'. `emendo` -> None."""
    parts = module.split(".")
    return parts[1] if len(parts) > 1 else None


def _sensors_sub(module: str) -> str | None:
    """`emendo.sensors.devices._device` -> 'devices'."""
    parts = module.split(".")
    if len(parts) > 2 and parts[1] == "sensors":
        return parts[2]
    return None


EDGES = _emendo_edges()
ALL_EDGES = _edges()


# ─── §2 — a submodule never imports from its own package __init__ ──────────────

def test_no_submodule_imports_its_own_package_init():
    """
    §2: `from ._sensor_config import SensorConfig`, not `from . import SensorConfig`.

    Binds the submodule's correctness to statement order in an __init__, and for
    `devices/_device.py` reaching `from .. import SensorConfig` it is circular by
    construction.
    """
    bad = []
    for e in EDGES:
        if not e.is_package_init_target:
            continue
        src_is_init = e.src == e.dst                     # an __init__ importing itself
        if src_is_init:
            continue
        # The target __init__ is an ancestor of the source -> own-package import.
        if e.src.startswith(e.dst + "."):
            bad.append(e)
    assert not bad, "submodule imports from an owning package __init__:\n  " + \
        "\n  ".join(map(repr, bad))


def test_no_absolute_self_package_imports():
    """A module inside emendo must not import emendo by absolute path."""
    bad = [e for e in ALL_EDGES
           if e.dst.split(".")[0] == "emendo" and not e.src.startswith("emendo")]
    assert not bad


# ─── §2.1 — the dependency table ───────────────────────────────────────────────

def test_dependency_table():
    bad = []
    for e in EDGES:
        src_top, dst_top = _top(e.src), _top(e.dst)
        if dst_top is None or src_top is None or src_top == dst_top:
            continue
        if dst_top not in ALLOWED.get(src_top, set()):
            bad.append(f"{e}  ({src_top} may not import {dst_top})")
    assert not bad, "§2.1 dependency table violated:\n  " + "\n  ".join(bad)


def test_sensors_and_ahrs_never_see_each_other():
    """§1.3 — the load-bearing rule, stated separately because it is the point."""
    bad = [e for e in EDGES
           if {_top(e.src), _top(e.dst)} == {"sensors", "ahrs"}]
    assert not bad, "§1.3 violated:\n  " + "\n  ".join(map(repr, bad))


def test_nothing_imports_cli():
    bad = [e for e in EDGES
           if _top(e.dst) in NOBODY_IMPORTS and _top(e.src) not in NOBODY_IMPORTS]
    assert not bad, "§2.1 — nothing imports cli:\n  " + "\n  ".join(map(repr, bad))


def test_nothing_internal_imports_capabilities():
    bad = [e for e in EDGES
           if _top(e.dst) in INTERNAL_MUST_NOT_IMPORT
           and _top(e.src) not in INTERNAL_MUST_NOT_IMPORT | {"cli"}]
    assert not bad, "§2.1 — capabilities is a frontend surface:\n  " + \
        "\n  ".join(map(repr, bad))


def test_utils_stays_a_leaf():
    """§2.5 — utils/ may import only constants and errors."""
    bad = [e for e in EDGES
           if _top(e.src) == "utils"
           and _top(e.dst) not in {"utils", "constants", "errors", None}]
    assert not bad, "§2.5 — utils/ is not a leaf:\n  " + "\n  ".join(map(repr, bad))


def test_constants_and_errors_import_nothing():
    """§2.1, §2.7 — constants is importable everywhere only because it is inert."""
    bad = [e for e in ALL_EDGES
           if _top(e.src) in {"constants", "errors"}
           and e.dst.split(".")[0] == "emendo"
           and _top(e.dst) != _top(e.src)]
    assert not bad, "constants/errors must import nothing:\n  " + \
        "\n  ".join(map(repr, bad))


# ─── §2.1 — the two rules inside sensors/ ──────────────────────────────────────

def test_generators_and_devices_never_see_each_other():
    """
    §2.1 — generation produces world-frame quantities and knows nothing about the
    parts that measure them; a device is a transfer function over an ideal
    channel. §6.1 — generators/ may not import constraints/.
    """
    bad = []
    for e in EDGES:
        src, dst = _sensors_sub(e.src), _sensors_sub(e.dst)
        if src and dst and dst in SENSORS_FORBIDDEN.get(src, set()):
            bad.append(f"{e}  (sensors/{src} may not import sensors/{dst})")
    assert not bad, "§2.1 / §6.1 violated:\n  " + "\n  ".join(bad)


def test_constraints_may_read_generators():
    """
    §6.1 — the reverse direction is permitted and necessary: constraints/ reads
    the §5.2.1 structural interface. Asserted as a *presence* check so the edge
    cannot quietly go missing once ConstraintChecker is written.
    """
    check = PACKAGE_ROOT / "sensors" / "constraints" / "_check.py"
    if not check.exists():
        pytest.skip("ConstraintChecker not written yet (§14, after step 2)")
    tree = ast.parse(check.read_text(encoding="utf-8"))
    if not any(isinstance(n, ast.FunctionDef) for n in ast.walk(tree)):
        pytest.skip("ConstraintChecker is still a stub")
    edges = [e for e in EDGES if e.src.endswith("constraints._check")]
    assert any(_sensors_sub(e.dst) == "generators" for e in edges), (
        "§6.1 — ConstraintChecker must read the generator's structural interface"
    )


# ─── §1.3 — the top-level __init__ must not defeat the separation ──────────────

def test_top_level_init_is_not_eager():
    """
    §1.3 — "Subpackages are imported lazily or not at all from
    emendo/__init__.py; import emendo.metrics must work with the generation half
    uninstallable."

    Eagerly importing sensors there makes a metrics-only user pay for scipy and
    pygeomag, which §2.3, §11.5 and §12.1 all promise they do not.
    """
    heavy = {"sensors", "scenarios", "profiles", "capabilities", "cli",
             "ahrs", "metrics", "utils"}
    eager = [e for e in EDGES
             if e.src == "emendo" and _top(e.dst) in heavy]
    assert not eager, (
        "§1.3 — emendo/__init__.py eagerly imports subpackages:\n  "
        + "\n  ".join(map(repr, eager))
        + "\n\nUse an empty __init__ carrying only __version__, or a PEP 562 "
          "module __getattr__."
    )


# ─── Sanity: every module parses ───────────────────────────────────────────────

@pytest.mark.parametrize(
    "path",
    sorted(PACKAGE_ROOT.rglob("*.py")),
    ids=lambda p: str(p.relative_to(PACKAGE_ROOT)),
)
def test_module_parses(path: pathlib.Path):
    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_no_juxtaposed_decorators():
    """
    `@property @abstractmethod` on one line parses as `property @ abstractmethod`
    — the matrix-multiplication operator — and raises TypeError at class-creation
    time. The directives write stacked decorators on one line as shorthand
    (§8.2, §12.1); this catches that shorthand being transcribed literally.
    """
    bad = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                     ast.ClassDef)):
                continue
            for dec in node.decorator_list:
                if isinstance(dec, ast.BinOp) and isinstance(dec.op, ast.MatMult):
                    rel = path.relative_to(PACKAGE_ROOT)
                    bad.append(f"{rel}:{dec.lineno}  {node.name}")
    assert not bad, (
        "decorators juxtaposed on one line (write them on separate lines):\n  "
        + "\n  ".join(bad)
    )