"""
Tier 10 tests.

CAPABILITIES HAS NO LOGIC — every method reads a registry or a dataclass and
reshapes it. What these tests check is the property that makes the module worth
having: that emendo-studio can build its editors WITHOUT a single hardcoded
noise kind, selector name, field name, unit or bound.

WHY THAT MATTERS HERE SPECIFICALLY. studio is developed in a separate repository
and vendored into the wheel as a built bundle, so a hardcoded vocabulary is
correct on the day it is written and silently wrong the day a seventh noise kind
lands. Nothing catches that on its own: emendo's tests do not know studio
exists, studio's tests run against its own copy, and the documents studio
produces stay valid — the seventh kind is simply never offered. These tests are
the emendo half of making that reconciliation automatic.

THE SPLIT THIS MODULE RESTS ON. studio owns STRUCTURE — it knows what a scenario
editor looks like. emendo owns VOCABULARY and BOUNDS — what kinds exist, what a
field is limited to, which columns a selector reads. Several tests below assert
the boundary holds in both directions.
"""

import ast
import inspect
import json
import pathlib
from dataclasses import fields as dataclass_fields

import pytest

from emendo.capabilities import TYPES, Capabilities
from emendo.constants import conventions, enumerations, physical, ranges, schema
from emendo.sensors.generators import GeneratorRegistry
from emendo.sensors.noises import NoiseRegistry


CHANNELS = conventions.Channels.ALL
DESCRIBED = Capabilities.described()


def by_name(descriptor: dict) -> dict:
    """Index a describe() result's fields, the way studio would."""
    return {field["name"]: field for field in descriptor["fields"]}


# ═══ The descriptor contract ═══════════════════════════════════════════════════

def every_field():
    """
    Every descriptor the module produces, flattened.

    Walks `described()` rather than a literal list, so a class added to the
    registry is covered by the shape tests automatically.
    """
    out = []
    for name in DESCRIBED:
        for field in Capabilities.describe(name)["fields"]:
            out.append((name, field))
    return out


@pytest.mark.parametrize("owner,field", every_field(),
                         ids=lambda v: v if isinstance(v, str) else v["name"])
def test_descriptor_has_every_key(owner, field):
    """
    ═══ THE RENDERING CONTRACT ═══

    studio switches on these keys exhaustively. A descriptor missing one is a
    widget that cannot be drawn, and the failure would surface in the frontend
    rather than here.
    """
    assert set(field) == {
        "name", "label", "description", "type", "required",
        "unit", "range", "shape", "options", "target", "channel_dependent",
    }, f"{owner}.{field['name']}"


@pytest.mark.parametrize("owner,field", every_field(),
                         ids=lambda v: v if isinstance(v, str) else v["name"])
def test_type_is_in_the_closed_vocabulary(owner, field):
    """
    A CLOSED set, so studio's widget switch is exhaustive. Reflection alone
    gives `np.ndarray | None`, which says nothing about whether a 3-slider
    triple or a 3x3 grid is wanted — which is why _FIELDS declares it.
    """
    assert field["type"] in TYPES, f"{owner}.{field['name']}"


@pytest.mark.parametrize("owner,field", every_field(),
                         ids=lambda v: v if isinstance(v, str) else v["name"])
def test_every_field_has_prose(owner, field):
    """
    English, populated, never a placeholder. studio renders it as help text, and
    an empty string would leave an author guessing what a field means — which
    for something like `aliasing`, whose polarity is the opposite of what the
    name suggests, is a real hazard.
    """
    description = field["description"]
    assert description, f"{owner}.{field['name']} has no description"
    assert description[0].isupper(), f"{owner}.{field['name']}: not a sentence"
    assert description.endswith("."), f"{owner}.{field['name']}: no full stop"


@pytest.mark.parametrize("owner,field", every_field(),
                         ids=lambda v: v if isinstance(v, str) else v["name"])
def test_array_types_declare_a_shape(owner, field):
    """A vector or matrix without a shape cannot be laid out."""
    if field["type"] in ("vector", "matrix"):
        assert field["shape"], f"{owner}.{field['name']} has no shape"


@pytest.mark.parametrize("owner,field", every_field(),
                         ids=lambda v: v if isinstance(v, str) else v["name"])
def test_enums_declare_options(owner, field):
    """An enum with no options is a dropdown with nothing in it."""
    if field["type"] == "enum":
        assert field["options"], f"{owner}.{field['name']} has no options"


@pytest.mark.parametrize("owner,field", every_field(),
                         ids=lambda v: v if isinstance(v, str) else v["name"])
def test_only_refs_carry_a_target(owner, field):
    """`target` is meaningful for a ref or a ref_list and must be null otherwise."""
    if field["type"] not in ("ref", "ref_list"):
        assert field["target"] is None, f"{owner}.{field['name']}"


# ═══ Refs and the type graph ═══════════════════════════════════════════════════

def test_refs_are_not_expanded():
    """
    ═══ WHY describe() IS PER CLASS ═══

    Scenario reports that `config` holds a GeneratorConfig and STOPS. Expanding
    would send AuthoredData inside GeneratorConfig inside Scenario, and would
    send NoiseConfig three times — once inside each sensor config — leaving
    studio three copies to keep consistent.
    """
    scenario = by_name(Capabilities.describe("Scenario"))
    assert scenario["config"]["type"] == "ref"
    assert scenario["config"]["target"] == "GeneratorConfig"
    assert "authored" not in scenario


def test_every_ref_target_is_describable():
    """
    A ref studio cannot follow is a dangling edge. Every target must appear in
    described(), or the graph has a hole.
    """
    dangling = []
    for owner in DESCRIBED:
        for field in Capabilities.describe(owner)["fields"]:
            if (field["type"] in ("ref", "ref_list")
                    and field["target"] not in DESCRIBED):
                dangling.append(f"{owner}.{field['name']} -> {field['target']}")
    assert not dangling, f"refs to undescribed types: {dangling}"


def test_the_graph_reaches_every_described_type():
    """
    Walking from Scenario and Profile must reach everything. An unreachable
    descriptor is one studio would never fetch — either a dead entry in the
    registry, or a missing ref somewhere.
    """
    seen = set()
    frontier = ["Scenario", "Profile"]
    while frontier:
        name = frontier.pop()
        if name in seen:
            continue
        seen.add(name)
        for field in Capabilities.describe(name)["fields"]:
            if field["type"] in ("ref", "ref_list") and field["target"]:
                frontier.append(field["target"])

    # The noise SUBCLASSES are reached through the kind selector rather than
    # through a ref — a SensorConfig's `noise` field points at the base — so
    # they are legitimately outside the walk.
    unreachable = set(DESCRIBED) - seen
    assert unreachable <= {
        name for name in DESCRIBED if name.endswith("NoiseConfig")
    }, f"unreachable descriptors: {sorted(unreachable - seen)}"


def test_optional_refs_resolve():
    """
    `zone: Zone | None` must report its target, not be defeated by the Optional
    wrapper. Checked because the annotation arrives as a union and the resolver
    has to strip it.
    """
    limits = by_name(Capabilities.describe("Limits"))
    assert limits["zone"]["type"] == "ref"
    assert limits["zone"]["target"] == "Zone"
    assert limits["zone"]["required"] is False


def test_unknown_type_names_what_is_described():
    with pytest.raises(KeyError, match="Described"):
        Capabilities.describe("Trajectory")


# ═══ Reflection is authoritative ═══════════════════════════════════════════════

@pytest.mark.parametrize("name", DESCRIBED)
def test_fields_match_the_dataclass(name):
    """
    ═══ THE DRIFT GUARD ═══

    The field LIST comes from dataclasses.fields and is authoritative; _FIELDS
    supplies only presentation. A field added to a config without a _FIELDS
    entry must FAIL, not be silently skipped — a skipped field is a form studio
    draws wrong without noticing.
    """
    target = Capabilities._registry()[name]
    expected = {field.name for field in dataclass_fields(target)}
    assert set(by_name(Capabilities.describe(name))) == expected


def test_missing_presentation_entry_raises():
    """
    Asserted directly, because the failure it prevents is silence. A config
    gaining a field studio cannot render should stop the build, not produce a
    quietly incomplete form.
    """
    from dataclasses import dataclass

    @dataclass(frozen=True, kw_only=True, eq=False)
    class Invented:
        thoroughly_unknown_field: float = 1.0

    with pytest.raises(KeyError, match="_FIELDS"):
        Capabilities._describe(Invented, None, {})


def test_classvars_never_appear():
    """
    CHANNEL is a ClassVar, not a field — precisely so it cannot be passed in. A
    subclass IS its channel, and offering it as an input would let an author
    declare an accelerometer that claims to be a gyroscope.

    dataclasses.fields excludes ClassVars automatically, which is the mechanism.
    """
    for name in ("AccelerometerConfig", "GyroscopeConfig", "MagnetometerConfig"):
        assert "CHANNEL" not in by_name(Capabilities.describe(name))


def test_required_follows_the_dataclass_default():
    """
    A field with a default is optional in the file. Reflected, not declared, so
    changing a default changes the form without an edit here.
    """
    sampling = by_name(Capabilities.describe("SamplingConfig"))
    assert sampling["frequency"]["required"] is True
    assert sampling["oversampling"]["required"] is False


# ═══ Vocabularies ══════════════════════════════════════════════════════════════

def test_noises_match_the_registry():
    """
    THE ZERO-EDIT PROPERTY. Compared against the registry rather than a literal
    list, so a seventh kind is covered the moment it is registered — with no
    edit here either.
    """
    assert list(Capabilities.noises()) == list(NoiseRegistry.kinds())


def test_noises_match_the_registry():
    """
    THE ZERO-EDIT PROPERTY. Compared against the registry rather than a literal
    list, so a seventh kind is covered the moment it is registered — with no
    edit here either.
    """
    assert list(Capabilities.noises()) == list(NoiseRegistry.kinds())


def test_noises_map_kinds_to_describable_types():
    """
    A kind string is what profile.json carries; a class name is what describe()
    takes. Without this map studio would encode the convention that "pink"
    becomes "PinkNoiseConfig" — a naming rule living in another repository.

    The map carries POINTERS, not fields: a selector needs the kinds, and the
    inputs underneath a chosen one come from describe(<class>, <channel>).
    """
    for kind, name in Capabilities.noises().items():
        assert isinstance(name, str)
        assert name in DESCRIBED, f"{kind!r} points at undescribed {name!r}"


@pytest.mark.parametrize("kind", NoiseRegistry.kinds())
def test_every_kind_has_a_descriptor(kind):
    """
    A kind the selector offers and describe() cannot explain is a dropdown entry
    that renders nothing. The class name comes from the map, which is the whole
    point of having it.
    """
    name = Capabilities.noises()[kind]
    expected = set(NoiseRegistry.required_fields(kind))
    assert set(by_name(Capabilities.describe(name))) == expected


@pytest.mark.parametrize("kind", NoiseRegistry.kinds())
def test_every_kind_has_a_descriptor(kind):
    """
    A kind the selector offers and describe() cannot explain is a dropdown entry
    that renders nothing.
    """
    name = NoiseRegistry.config_class(kind).__name__
    assert name in DESCRIBED
    expected = set(NoiseRegistry.required_fields(kind))
    assert set(by_name(Capabilities.describe(name))) == expected


def test_silent_has_no_fields():
    """
    The absence of a process is its own kind, not a zero-density one, so its
    form has no inputs. An empty list is the correct answer, not a gap.
    """
    assert Capabilities.describe("SilentNoiseConfig")["fields"] == []


def test_generator_selectors_match_the_registry():
    reported = Capabilities.generators()
    assert set(reported["kinematic"]) == set(GeneratorRegistry.kinematic_selectors())
    assert set(reported["attitude"]) == set(GeneratorRegistry.attitude_selectors())
    assert reported["magnetic"] == list(GeneratorRegistry.magnetic_selectors())


def test_spline_orders_are_per_selector():
    """
    §5.3 — supported orders are a property of each implementation, not a global
    list. studio's order dropdown must CHANGE when the selector changes, or it
    offers 5 for a generator that only does cubic.
    """
    reported = Capabilities.generators()["kinematic"]
    for name in GeneratorRegistry.kinematic_selectors():
        assert (reported[name]["spline_orders"]
                == list(GeneratorRegistry.supported_orders(name)))
    assert reported["cubic"]["spline_orders"] != reported["quintic"]["spline_orders"]


def test_minimum_keyframes_is_reported_per_order():
    """
    §5.4's rule, so studio can reject a too-short timeline on EDIT rather than
    letting an author discover on export that two keyframes cannot support a
    quintic.
    """
    reported = Capabilities.generators()["kinematic"]
    assert reported["cubic"]["minimum_keyframes"][3] == 4
    assert reported["quintic"]["minimum_keyframes"][5] == 6


def test_endpoint_conditions_are_narrower_than_the_vocabulary():
    """
    Two vocabularies, deliberately different sizes: the enumeration says what is
    SPELLABLE, the class says what it can DO. v1 supports clamped only, so a
    frontend offering "natural" would let an author write a file the library
    then refuses.
    """
    reported = Capabilities.generators()["kinematic"]
    for name in GeneratorRegistry.kinematic_selectors():
        supported = reported[name]["endpoint_conditions"]
        assert supported == list(GeneratorRegistry.supported_endpoints(name))
        assert set(supported) < set(enumerations.Endpoints.CONDITIONS)


def test_authored_columns_are_reported():
    """
    ═══ WHAT STUDIO CANNOT INFER ═══

    A generator that ignores pitch and yaw looks identical from outside to one
    that reads them — the unused columns simply have no effect. Without this
    declaration studio would hardcode which selector ignores what, which is
    exactly the duplication this module exists to prevent.
    """
    reported = Capabilities.generators()["attitude"]
    assert reported["spline"]["authored_columns"] == ["roll", "pitch", "yaw"]
    assert reported["velocity_aligned"]["authored_columns"] == ["roll"]


def test_requires_kinematic_is_reported():
    reported = Capabilities.generators()["attitude"]
    assert reported["velocity_aligned"]["requires_kinematic"] is True
    assert reported["spline"]["requires_kinematic"] is False


def test_enum_options_come_from_the_resolver():
    """
    §5.3 — a name is validated against the thing that resolves it, never a
    parallel list. The selector dropdowns must equal the registries.
    """
    config = by_name(Capabilities.describe("GeneratorConfig"))
    assert config["kinematic"]["options"] == list(
        GeneratorRegistry.kinematic_selectors())
    assert config["magnetic"]["options"] == list(
        GeneratorRegistry.magnetic_selectors())

    limits = by_name(Capabilities.describe("Limits"))
    assert limits["enforce"]["options"] == list(
        enumerations.Enforcement.ACTIONS)


def test_capabilities_names_no_registered_values():
    """
    ═══ THE PROPERTY AT STAKE ═══

    A literal kind or selector name anywhere in this module would work today and
    go stale silently.

    DOCSTRINGS AND PROSE ARE STRIPPED FIRST: the descriptions legitimately name
    kinds in order to explain them — "velocity_aligned derives heading from the
    trajectory" is documentation — and a grep over raw source cannot tell that
    from a hardcoded vocabulary. So only non-prose string constants are checked.

    Channel names are exempt: the unit resolver must map channel to unit, and
    conventions.Channels.ALL is the authority for those, not a registry.
    """
    source = inspect.getsource(inspect.getmodule(Capabilities))
    tree = ast.parse(source)

    # Blank every docstring and every `description=` value.
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)):
            body = node.body
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                body[0].value.value = ""
        if isinstance(node, ast.keyword) and node.arg == "description":
            if isinstance(node.value, ast.Constant):
                node.value.value = ""

    literals = {node.value for node in ast.walk(tree)
                if isinstance(node, ast.Constant) and isinstance(node.value, str)}

    for kind in NoiseRegistry.kinds():
        assert kind not in literals, f"capabilities names noise kind {kind!r}"

    # Field names are exempt alongside channel names. `anchor` is both a
    # magnetic selector and a literal field of AuthoredData, so a _FIELDS key
    # spelled that way is a field name rather than a reference to the selector
    # that happens to share its spelling.
    field_names = set(Capabilities._FIELDS)

    selectors = (GeneratorRegistry.kinematic_selectors()
                 + GeneratorRegistry.attitude_selectors()
                 + GeneratorRegistry.magnetic_selectors())
    for selector in selectors:
        if selector in CHANNELS or selector in field_names:
            continue
        assert selector not in literals, f"capabilities names {selector!r}"


# ═══ Bounds and channel resolution ═════════════════════════════════════════════

def test_bounds_come_from_constants():
    """
    §2.7 — the client must not duplicate a number. Two copies of a bound in two
    repositories is two things that must agree with nothing enforcing it.
    """
    limits = by_name(Capabilities.describe("Limits"))
    assert limits["max_velocity"]["range"] == list(ranges.LimitRanges.VELOCITY)
    assert limits["max_jerk"]["range"] == list(ranges.LimitRanges.JERK)

    sampling = by_name(Capabilities.describe("SamplingConfig"))
    assert sampling["filter_order"]["range"] == list(
        ranges.SamplingRanges.FILTER_ORDER)


def test_sensor_configs_resolve_their_own_channel():
    """
    A sensor knows its channel from its ClassVar, so no argument is needed —
    describe("GyroscopeConfig") already reports rad/s and the gyroscope bias
    bound.
    """
    gyroscope = by_name(Capabilities.describe("GyroscopeConfig"))
    assert gyroscope["bias"]["unit"] == conventions.Units.ANGULAR_RATE
    assert gyroscope["bias"]["range"] == list(
        ranges.SensorRanges.BIAS["gyroscope"])
    assert gyroscope["saturation"]["range"] == list(
        ranges.SensorRanges.SATURATION["gyroscope"])


def test_saturation_differs_across_the_three_sensors():
    """
    A saturation of 16 is reasonable in g and absurd in rad/s. One flattened
    bound would give studio a single slider for three different units.
    """
    units = {
        name: by_name(Capabilities.describe(name))["saturation"]["unit"]
        for name in ("AccelerometerConfig", "GyroscopeConfig",
                     "MagnetometerConfig")
    }
    assert len(set(units.values())) == 3


def test_unresolved_noise_marks_channel_dependence():
    """
    Without a channel, density's unit and bound are UNKNOWABLE — 1e-3 is
    unremarkable for an accelerometer and absurd for a gyroscope. A null range
    with the flag set says so; an arbitrary one would be a lie studio could not
    detect.
    """
    density = by_name(Capabilities.describe("WhiteNoiseConfig"))["density"]
    assert density["channel_dependent"] is True
    assert density["range"] is None
    assert density["unit"] is None


@pytest.mark.parametrize("channel", CHANNELS)
def test_resolved_noise_fills_the_bound(channel):
    """The form for a kind already placed on a sensor."""
    density = by_name(
        Capabilities.describe("WhiteNoiseConfig", channel))["density"]
    assert density["range"] == list(ranges.NoiseRanges.DENSITY[channel])
    assert density["unit"] == conventions.Units.NOISE_DENSITY[channel]


def test_channel_independent_noise_fields_resolve_either_way():
    """f_ref is Hz regardless of sensor, so it must not be flagged dependent."""
    for channel in (None, "gyroscope"):
        f_ref = by_name(Capabilities.describe("PinkNoiseConfig", channel))["f_ref"]
        assert f_ref["channel_dependent"] is False
        assert f_ref["unit"] == "Hz"
        assert f_ref["range"] == list(ranges.NoiseRanges.F_REF)


def test_date_is_bounded_by_the_installed_model():
    """
    NOT by a range emendo chose, which is why it is not in AnchorRanges. A date
    passing studio and being rejected inside pygeomag would surface deep in the
    generator rather than at edit time.
    """
    date = by_name(Capabilities.describe("AuthoredData"))["date"]
    assert date["range"] == list(physical.Magnetic.EPOCH_WINDOW)


def test_limits_are_all_optional():
    """
    A scenario constraining only volume declares only zone. Requiring all six
    would force an author to invent numbers, and an invented number produces a
    verdict nobody meant.
    """
    limits = by_name(Capabilities.describe("Limits"))
    for name, field in limits.items():
        if name == "enforce":
            continue
        assert field["required"] is False, name


def test_the_sampled_limit_says_so_in_its_prose():
    """
    max_angular_rate is checked on samples since v1.1.0 (C12), not exactly:
    angular rate comes from the attitude generator, which exposes no
    polynomial form. An author reading a grid-bound verdict deserves to know
    why, and the description is where studio reads that from.
    """
    description = by_name(
        Capabilities.describe("Limits"))["max_angular_rate"]["description"]
    assert "NOT CHECKED" not in description
    assert "on samples" in description


# ═══ Reading the output ════════════════════════════════════════════════════════

def test_conventions_carry_what_a_plot_needs():
    """
    studio plots quaternions and vectors and cannot do so correctly without the
    order, the sign rule and the body frame — and an aerospace reader assuming
    FRD reads every gyro sign backwards while the magnitudes stay plausible.
    """
    reported = Capabilities.conventions()
    assert reported["frames"]["body"] == conventions.Frames.BODY
    assert reported["frames"]["body_axes"] == list(conventions.Frames.BODY_AXES)
    assert reported["quaternions"]["order"] == conventions.Quaternions.ORDER
    assert reported["quaternions"]["direction"] == conventions.Quaternions.DIRECTION
    assert reported["quaternions"]["sign_rule"] == conventions.Quaternions.SIGN_RULE


def test_schema_versions_are_keyed_by_schema_keys():
    """
    The key strings are part of the studio contract: renaming one breaks a
    frontend even though no file format moved.
    """
    reported = Capabilities.schema_versions()
    assert reported[schema.SchemaKeys.SCENARIO] == schema.Schema.SCENARIO_CURRENT
    assert reported[schema.SchemaKeys.PROFILE] == schema.Schema.PROFILE_CURRENT
    assert reported[schema.SchemaKeys.OUTPUT] == schema.Schema.OUTPUT_CURRENT


# ═══ What is deliberately absent ═══════════════════════════════════════════════

def test_no_estimator_list():
    """
    §3.4 — the estimator is in NEITHER file. It is chosen at evaluate time, so
    studio, which authors scenario.json and profile.json, has no use for it.
    Dropping it also means this module never loads the evaluation half, which
    keeps §1.3's separation intact at the reflection surface too.

    Checked on the import graph rather than the source text: the docstring
    legitimately names the package in order to say it is not used, and a grep
    cannot tell prose from code.
    """
    assert not hasattr(Capabilities, "estimators")

    tree = ast.parse(inspect.getsource(inspect.getmodule(Capabilities)))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)

    assert not any("ahrs" in name for name in imported)


def test_no_document_structure():
    """
    studio owns STRUCTURE. There is no document tree here, no form layout and no
    field ordering — studio knows what a scenario editor looks like. What it
    cannot know is which kinds exist and what a field is bounded by, and that is
    the whole of what this module reports.
    """
    assert not hasattr(Capabilities, "document")
    assert not hasattr(Capabilities, "field_ranges")


# ═══ §2.1 — the one-way mirror ═════════════════════════════════════════════════

def _runtime_nodes(tree):
    """ast.walk, minus `if TYPE_CHECKING:` bodies: imports that never run
    (the root's block names capabilities for linters, v1.3.0)."""
    stack = [tree]
    while stack:
        node = stack.pop()
        yield node
        if (isinstance(node, ast.If) and isinstance(node.test, ast.Name)
                and node.test.id == "TYPE_CHECKING"):
            stack.extend(node.orelse)
            continue
        stack.extend(ast.iter_child_nodes(node))

def test_nothing_internal_imports_capabilities():
    """
    ═══ THE ARCHITECTURAL RULE ═══

    An internal module importing this would make the reflection surface part of
    the dependency graph it exists to describe — and would create a cycle the
    moment it reflected that module.

    cli/ and studio/ are exempt: both are FRONTENDS whose job is serving the
    surface outward, and the studio server's whole purpose is exposing it over
    HTTP. A frontend sits outside the graph. bench/ is exempt too (v1.3.0): it
    sits on top of the graph and nothing imports it, and the run metadata it
    writes records the conventions and library versions (§4.8, §13.5).

    Checked on the import graph, not the source text, because a docstring
    legitimately names the module.
    """
    root = pathlib.Path(inspect.getfile(Capabilities)).parent
    offenders = []

    for path in root.rglob("*.py"):
        if path.name == "capabilities.py":
            continue
        if {"cli", "studio", "bench"} & set(path.parts):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in _runtime_nodes(tree):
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
    §1.3 — a module-level `from .sensors import ...` would pull the generation
    half into any process that touched capabilities.
    """
    tree = ast.parse(inspect.getsource(inspect.getmodule(Capabilities)))
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            module = getattr(node, "module", "") or ""
            assert not module.startswith("."), (
                f"capabilities imports {module} at module level; defer it into "
                f"the method that needs it (§1.3)"
            )


# ═══ The whole surface ═════════════════════════════════════════════════════════

def test_describe_all_covers_the_public_surface():
    """
    The composite call, for a frontend that would rather pay once at startup
    than make a dozen round trips. Asserted against the method list so a new
    capability cannot be added without appearing in it.
    """
    reported = Capabilities.describe_all()
    assert set(reported) == {
        "noises", "generators", "types", "conventions", "schema_versions",
        "bounds", "field_lines",
    }
    assert set(reported["types"]) == set(DESCRIBED)


def test_bounds_are_read_from_the_constants():
    """The values studio used to hold as literals, now published flat."""
    assert Capabilities.bounds() == {
        "count_min_noises": ranges.NoiseRanges.MIN_COMPONENTS,
        "count_max_noises": None,
        "count_min_dipoles": 0,
        "count_max_dipoles": ranges.DipoleRanges.MAX_COUNT,
        "range_min_hard_iron": ranges.TimelineRanges.HARD_IRON[0],
        "range_max_hard_iron": ranges.TimelineRanges.HARD_IRON[1],
    }

def test_field_lines_are_read_from_the_constants():
    lines = ranges.FieldLineRanges
    assert Capabilities.field_lines() == {
        "reach": {"range": list(lines.REACH), "default": lines.DEFAULT_REACH},
        "lines": {"values": list(lines.LINES), "default": lines.DEFAULT_LINES},
        "sections": {"values": list(lines.SECTIONS),
                     "default": lines.DEFAULT_SECTIONS},
    }

def test_each_field_lines_default_is_allowed():
    lines = ranges.FieldLineRanges
    assert lines.REACH[0] <= lines.DEFAULT_REACH <= lines.REACH[1]
    assert lines.DEFAULT_LINES in lines.LINES
    assert lines.DEFAULT_SECTIONS in lines.SECTIONS

def test_bounds_follow_a_changed_constant(monkeypatch):
    monkeypatch.setattr(ranges.DipoleRanges, "MAX_COUNT", 7)
    monkeypatch.setattr(ranges.TimelineRanges, "HARD_IRON", (-1.0, 2.0))
    bounds = Capabilities.bounds()
    assert bounds["count_max_dipoles"] == 7
    assert (bounds["range_min_hard_iron"], bounds["range_max_hard_iron"]) == (-1.0, 2.0)


def test_the_whole_surface_is_json_safe():
    """
    studio fetches this over the wire. A tuple, a numpy scalar or a dataclass
    leaking through fails at that boundary, which is a poor way to discover a
    shape problem.
    """
    text = json.dumps(Capabilities.describe_all())
    assert "generators" in json.loads(text)


def test_an_editor_can_be_built_without_knowing_any_names():
    """
    ═══ THE WHOLE POINT, END TO END ═══

    A mock frontend walks the type graph from Scenario and Profile, follows
    every ref, and produces a widget per field — switching only on `type`, never
    on a field name, a kind name or a channel name. If this passes, studio needs
    no hardcoded vocabulary.
    """
    widgets = []
    seen = set()
    frontier = ["Scenario", "Profile"]

    while frontier:
        name = frontier.pop()
        if name in seen:
            continue
        seen.add(name)

        for field in Capabilities.describe(name)["fields"]:
            if field["type"] == "ref":
                frontier.append(field["target"])
                continue
            widgets.append((field["type"], field["unit"], field["range"]))

    # The noise kinds hang off the selector rather than a ref.
    for kind in Capabilities.noises():
        config = NoiseRegistry.config_class(kind).__name__
        for channel in CHANNELS:
            for field in Capabilities.describe(config, channel)["fields"]:
                assert field["range"] is not None or field["type"] != "float"
                widgets.append((field["type"], field["unit"], field["range"]))

    assert widgets
    assert {widget[0] for widget in widgets} <= set(TYPES)



# ═══ C7: compound noise and gyroscope drift ════════════════════════════════════

@pytest.mark.parametrize("owner", ["AccelerometerConfig", "GyroscopeConfig",
                                   "MagnetometerConfig"])
def test_every_sensor_offers_noise_and_noises(owner):
    described = by_name(Capabilities.describe(owner))
    assert described["noise"]["type"] == "ref"
    assert described["noises"]["type"] == "ref_list"
    assert described["noise"]["target"] == described["noises"]["target"]
    assert described["noises"]["target"] in DESCRIBED
    assert not described["noise"]["required"]
    assert not described["noises"]["required"]


def test_only_the_gyroscope_drifts():
    gyroscope = by_name(Capabilities.describe("GyroscopeConfig"))
    assert gyroscope["bias_drift"]["range"] == list(
        ranges.SensorRanges.GYRO_BIAS_DRIFT)
    assert gyroscope["bias_drift"]["shape"] == [3]
    assert gyroscope["bias_limit"]["range"] == list(
        ranges.SensorRanges.GYRO_BIAS_LIMIT)
    for owner in ("AccelerometerConfig", "MagnetometerConfig"):
        described = by_name(Capabilities.describe(owner))
        assert "bias_drift" not in described and "bias_limit" not in described

def test_hard_iron_is_a_scenario_timeline():
    authored = by_name(Capabilities.describe("AuthoredData"))
    assert authored["hard_iron"]["type"] == "ref"
    assert authored["hard_iron"]["target"] == authored["position"]["target"]
    assert not authored["hard_iron"]["required"]
    assert "hard_iron" not in by_name(Capabilities.describe("MagnetometerConfig"))



def test_dipoles_are_described():
    authored = by_name(Capabilities.describe("AuthoredData"))
    assert authored["dipoles"]["type"] == "ref_list"
    assert authored["dipoles"]["target"] == "Dipole"
    dipole = by_name(Capabilities.describe("Dipole"))
    assert "poles" not in dipole
    assert dipole["centre"]["shape"] == [3]
    assert dipole["centre"]["range"] == list(ranges.ZoneRanges.COORDINATE)
    for name, bounds, unit in (("heading", ranges.DipoleRanges.HEADING, "deg"),
                               ("dip", ranges.DipoleRanges.DIP, "deg"),
                               ("diameter", ranges.DipoleRanges.DIAMETER, "m"),
                               ("length", ranges.DipoleRanges.LENGTH, "m"),
                               ("intensity", ranges.DipoleRanges.INTENSITY, "uT")):
        assert dipole[name]["range"] == list(bounds)
        assert dipole[name]["unit"] == unit
    assert dipole["enabled"]["type"] == "bool"



def test_rest_support_is_reflected_per_generator():
    generators = Capabilities.generators()
    assert generators["kinematic"]["quintic"]["supports_rest"] is True
    assert generators["kinematic"]["cubic"]["supports_rest"] is False
    assert generators["attitude"]["clamped_spline"]["supports_rest"] is True
    assert generators["attitude"]["spline"]["supports_rest"] is False
    rest = by_name(Capabilities.describe("Rest"))
    assert rest["before"]["range"] == list(ranges.TimelineRanges.REST)
    assert by_name(Capabilities.describe("AuthoredData"))["rest"]["target"] == "Rest"