"""
Tier 10 tests.

CAPABILITIES HAS NO LOGIC, so there is nothing to test in the usual sense — every
method reads a registry and reshapes it. What these tests check is the property
that makes the file worth having: that it REFLECTS rather than LISTS.

A hardcoded name here would work perfectly and fail silently the day a seventh
noise kind is added, because studio would keep offering six. That is the §5.3
mistake at its most expensive — the two halves ship independently, so nobody
notices until an author picks a kind the library no longer has.

So the tests are mostly of the form "this answer must equal what the registry
says", plus a grep for literal names, plus the §2.1 one-way-mirror rule.
"""

import inspect

import pytest

from emendo.capabilities import Capabilities
from emendo.constants import conventions, enumerations, ranges, schema
from emendo.sensors.constraints import Violation
from emendo.sensors.generators import GeneratorRegistry
from emendo.sensors.noises import NoiseRegistry


# ═══ Reflection, not listing ═══════════════════════════════════════════════════

def test_noise_kinds_match_the_registry():
    """
    THE ZERO-EDIT PROPERTY. Compared against the registry rather than a literal
    list, so this test covers a seventh kind the moment it is registered — with
    no edit here either.
    """
    reported = Capabilities.noise_kinds()
    assert set(reported) == set(NoiseRegistry.kinds())

    for kind in NoiseRegistry.kinds():
        assert (reported[kind]["required_fields"]
                == list(NoiseRegistry.required_fields(kind)))


def test_silent_reports_no_fields():
    """
    §8.4.1 — the absence of a process is its own kind, not a zero-density one, so
    its form has no inputs. An empty list here is the correct answer, not a gap.
    """
    assert Capabilities.noise_kinds()["silent"]["required_fields"] == []


def test_selectors_match_the_registry():
    reported = Capabilities.selectors()
    assert set(reported["kinematic"]) == set(GeneratorRegistry.kinematic_selectors())
    assert set(reported["attitude"]) == set(GeneratorRegistry.attitude_selectors())
    assert set(reported["magnetic"]) == set(GeneratorRegistry.magnetic_selectors())


def test_spline_orders_are_per_kinematic_selector():
    """
    §5.3 — supported orders are a property of each implementation, not a global
    list. studio's order dropdown must CHANGE when the selector changes, or it
    offers 5 for a generator that only does cubic.
    """
    reported = Capabilities.selectors()["kinematic"]
    for name in GeneratorRegistry.kinematic_selectors():
        assert (reported[name]["spline_orders"]
                == list(GeneratorRegistry.supported_orders(name)))

    assert reported["cubic"]["spline_orders"] != reported["quintic"]["spline_orders"]


def test_endpoint_conditions_are_per_kinematic_selector():
    """
    Two vocabularies, deliberately different sizes: enumerations says what is
    SPELLABLE, the class says what it can DO. v1 supports clamped only, so the
    reported set is narrower than the enumeration — and a frontend offering
    "natural" would let an author write a file the library then refuses.
    """
    reported = Capabilities.selectors()["kinematic"]
    for name in GeneratorRegistry.kinematic_selectors():
        supported = list(GeneratorRegistry.supported_endpoints(name))
        assert reported[name]["endpoint_conditions"] == supported
        assert set(supported) <= set(enumerations.Endpoints.CONDITIONS)


def test_constraints_exclude_the_reserved_rate_bit():
    """
    §6.2 — RATE is reserved but never evaluated in v1, because angular rate comes
    from the attitude generator, which has no structural interface. A frontend
    offering a slider the checker silently ignores is worse than one that does
    not offer it.
    """
    reported = Capabilities.constraints()
    assert reported == list(Violation.names())
    assert "rate" not in reported
    assert "speed" in reported and "volume" in reported


def test_sensor_fields_are_reflected_per_channel():
    """
    What lets studio render a bias input for the inertial pair and hard/soft
    iron for the magnetometer without knowing which is which.
    """
    reported = Capabilities.sensor_fields()
    assert set(reported) == set(conventions.Channels.ALL)

    assert "bias" in reported["accelerometer"]["optional"]
    assert "bias" in reported["gyroscope"]["optional"]
    assert "bias" not in reported["magnetometer"]["optional"]
    assert "hard_iron" in reported["magnetometer"]["optional"]
    assert "soft_iron" in reported["magnetometer"]["optional"]


def test_sensor_fields_exclude_channel():
    """
    CHANNEL is a ClassVar, not a field — precisely so it cannot be passed in. A
    subclass IS its channel (§8.2), and offering it as a form input would let an
    author declare an accelerometer that claims to be a gyroscope.
    """
    for channel, block in Capabilities.sensor_fields().items():
        assert "CHANNEL" not in block["required"]
        assert "CHANNEL" not in block["optional"]


def test_noise_is_required_on_every_sensor():
    """§8.4.1 — noise is never None. A noiseless channel declares silent, which
    is a different claim from 'unspecified'."""
    for channel, block in Capabilities.sensor_fields().items():
        assert "noise" in block["required"]


def test_capabilities_names_no_registered_values():
    """
    ═══ THE PROPERTY AT STAKE ═══

    A literal kind, selector or estimator name anywhere in this file would work
    today and go stale silently. Crude as a grep, but it is exactly the thing:
    the file must contain no value that a registry owns.

    DOCSTRINGS ARE STRIPPED FIRST. Prose legitimately names kinds in order to
    explain them — "silent reports an empty list" is documentation, not a
    hardcoded vocabulary — and a grep over raw source cannot tell the two apart.

    Channel names are exempt: sensor_fields must map channel to class, and
    conventions.Channels.ALL is the authority for those, not a registry.
    """
    import ast

    tree = ast.parse(inspect.getsource(inspect.getmodule(Capabilities)))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)):
            body = node.body
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                body[0].value.value = ""

    literals = {
        node.value for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }

    for kind in NoiseRegistry.kinds():
        assert kind not in literals, f"capabilities names noise kind {kind!r}"

    for selector in (GeneratorRegistry.kinematic_selectors()
                     + GeneratorRegistry.attitude_selectors()
                     + GeneratorRegistry.magnetic_selectors()):
        if selector in conventions.Channels.ALL:
            continue
        assert selector not in literals, f"capabilities names {selector!r}"


# ═══ Vocabularies ══════════════════════════════════════════════════════════════

def test_enumerations_are_authored_only():
    """
    Tiers and Channels are absent deliberately. Neither is authored — a tier is
    chosen by the caller at check time, a channel is structural — and exposing
    them would invite a frontend to offer a choice that does not exist.
    """
    reported = Capabilities.enumerations()
    assert set(reported) == {"endpoint_conditions", "enforce"}
    assert reported["endpoint_conditions"] == list(enumerations.Endpoints.CONDITIONS)
    assert reported["enforce"] == list(enumerations.Enforcement.ACTIONS)


def test_conventions_carry_what_a_plot_needs():
    """
    studio plots quaternions and vectors and cannot do so correctly without the
    order, the sign rule and the body frame. These are the same values §4.8
    echoes into output metadata — a frontend and a downstream consumer need
    exactly the same facts.
    """
    reported = Capabilities.conventions()
    assert reported["frames"]["world"] == conventions.Frames.WORLD
    assert reported["frames"]["body"] == conventions.Frames.BODY
    assert reported["quaternions"]["order"] == conventions.Quaternions.ORDER
    assert reported["quaternions"]["direction"] == conventions.Quaternions.DIRECTION
    assert reported["channels"] == list(conventions.Channels.ALL)


# ═══ Ranges ════════════════════════════════════════════════════════════════════

def test_field_ranges_match_constants():
    reported = Capabilities.field_ranges()
    assert reported["limits"]["max_velocity"] == list(ranges.LimitRanges.VELOCITY)
    assert reported["zone"]["extent"] == list(ranges.ZoneRanges.EXTENT)
    assert reported["anchor_position"]["latitude"] == list(ranges.AnchorRanges.LATITUDE)
    assert reported["sampling"]["filter_order"] == list(
        ranges.SamplingRanges.FILTER_ORDER,
    )


def test_channel_keyed_ranges_stay_nested():
    """
    A saturation of 16 is reasonable in g and absurd in rad/s, so the bound is
    per channel. Flattening would lose that and give studio one slider for three
    different units.
    """
    reported = Capabilities.field_ranges()
    for block in (reported["sensor"]["saturation"], reported["noise"]["density"]):
        assert set(block) == set(conventions.Channels.ALL)
        assert block["accelerometer"] != block["gyroscope"]


def test_ranges_are_json_safe():
    """
    Tuples become lists because json has no tuple. studio fetches this over the
    wire, and a serializer failure at that boundary is a poor way to discover a
    shape problem.
    """
    import json
    text = json.dumps(Capabilities.field_ranges())
    assert json.loads(text)["limits"]["max_velocity"][1] > 0


# ═══ Versions ══════════════════════════════════════════════════════════════════

def test_schema_versions_are_keyed_by_schema_keys():
    """
    The key strings are part of the studio/library contract: renaming one breaks
    a frontend even though no file format moved.
    """
    reported = Capabilities.schema_versions()
    assert reported[schema.SchemaKeys.SCENARIO] == schema.Schema.SCENARIO_CURRENT
    assert reported[schema.SchemaKeys.PROFILE] == schema.Schema.PROFILE_CURRENT
    assert reported[schema.SchemaKeys.OUTPUT] == schema.Schema.OUTPUT_CURRENT


def test_library_versions_degrade_rather_than_raise():
    """
    importlib.metadata raises for a package with no dist-info — the normal state
    when running from a source tree that was never pip-installed. A frontend
    calling this to fill a version bar must not crash over that.
    """
    reported = Capabilities.library_versions()
    assert set(reported) == {"emendo", "numpy", "scipy", "pygeomag"}
    assert all(isinstance(v, str) and v for v in reported.values())


# ═══ Estimators (Tier 9 pending) ═══════════════════════════════════════════════

def test_estimators_reflect_the_registry():
    """
    The ONE method that touches ahrs/ (§1.3), which is why it imports locally —
    a caller asking only about generation must not load the evaluation half.

    Empty until Tier 9 registers a concrete filter. The assertion is equality
    with the registry, so it passes now and keeps passing then.
    """
    from emendo.ahrs import EstimatorRegistry
    assert Capabilities.estimators() == list(EstimatorRegistry.names())


# ═══ §2.1 — the one-way mirror ═════════════════════════════════════════════════

def test_nothing_internal_imports_capabilities():
    """
    ═══ THE ARCHITECTURAL RULE ═══

    capabilities reads sensors/, ahrs/, scenarios/ and profiles/. Nothing reads
    it back except a frontend or the CLI. An internal module importing it would
    make the reflection surface part of the dependency graph it exists to
    describe — and would create a cycle the moment it reflected that module.

    Checked on the import graph, not the source text, because a docstring
    legitimately names the module.
    """
    import ast
    import pathlib

    root = pathlib.Path(inspect.getfile(Capabilities)).parent
    offenders = []

    for path in root.rglob("*.py"):
        # The frontends: cli/ and the studio server (studio §3.4, §4.3).
        if path.name == "capabilities.py" or {"cli", "studio"} & set(path.parts):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [a.name for a in node.names]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            if any("capabilities" in name for name in names):
                offenders.append(str(path.relative_to(root)))

    assert not offenders, f"internal modules importing capabilities: {offenders}"


def test_imports_are_deferred():
    """
    §1.3 — a module-level `from .sensors import ...` here would pull the
    generation half into any process that touched capabilities, including one
    that only wanted estimators(). Every import is inside a method for that
    reason.
    """
    import ast
    tree = ast.parse(inspect.getsource(inspect.getmodule(Capabilities)))

    module_level = [
        node for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    for node in module_level:
        module = getattr(node, "module", "") or ""
        assert not module.startswith("."), (
            f"capabilities imports {module} at module level; defer it into the "
            f"method that needs it (§1.3)"
        )


# ═══ describe() ════════════════════════════════════════════════════════════════

def test_describe_covers_every_method():
    """
    What studio fetches on startup. Asserted against the method list so a new
    capability cannot be added without appearing here — a frontend fetching
    describe() would otherwise never see it.
    """
    reported = Capabilities.describe()
    expected = {
        name for name, value in vars(Capabilities).items()
        if isinstance(value, staticmethod) and name != "describe"
    }
    assert set(reported) == expected


def test_describe_is_json_safe():
    import json
    text = json.dumps(Capabilities.describe())
    assert "selectors" in json.loads(text)