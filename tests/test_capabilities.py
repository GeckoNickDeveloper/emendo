# tests/test_capabilities.py
"""
Tier 10 tests.

CAPABILITIES HAS NO LOGIC — every method reads a registry or a dataclass and
reshapes it. What these tests check is the property that makes the file worth
having: that studio can render the entire editor from it WITHOUT knowing a
single field name, kind name or selector name.

A hardcoded name here would work perfectly and fail silently the day a seventh
noise kind is added, because studio would keep offering six. That is the §5.3
mistake at its most expensive — the two halves ship independently, so nobody
notices until an author picks a kind the library no longer has.

THE DESCRIPTOR IS THE UNIT. An earlier shape reported field NAMES in one call
and ranges in a separate tree, which forced studio to join them by string —
reintroducing exactly the coupling this file removes. Several tests below assert
the join is unnecessary, by rendering a form from descriptors alone.

TWO SOURCES, ONE AUTHORITY. Which fields exist is reflected from the dataclasses
and cannot drift; how to render one lives in _RENDERING. The drift between them
is caught here, mechanically.
"""

import ast
import inspect

import pytest

from emendo.capabilities import CONSTRAINT_KINDS, TYPES, Capabilities
from emendo.constants import conventions, enumerations, physical, ranges, schema
from emendo.sensors.constraints import Violation
from emendo.sensors.generators import GeneratorRegistry
from emendo.sensors.noises import NoiseRegistry


CHANNELS = conventions.Channels.ALL


def descriptors_of(block) -> dict:
    """Index a descriptor list by name, the way studio would."""
    return {d["name"]: d for d in block}


# ═══ The descriptor contract ═══════════════════════════════════════════════════

def every_descriptor():
    """
    Every descriptor the API produces anywhere, flattened.

    Used by the shape tests below so a new descriptor-producing method is
    covered automatically rather than needing its own test.
    """
    out = []
    for channel in CHANNELS:
        block = Capabilities.sensor_fields()[channel]
        out += block["fields"]
        for kind in block["noise_kinds"].values():
            out += kind["fields"]
    out += Capabilities.sampling_fields()
    for group in Capabilities.document().values():
        if isinstance(group, dict) and "fields" in group:
            out += group["fields"]
    return out


@pytest.mark.parametrize("descriptor", every_descriptor(),
                         ids=lambda d: d["name"])
def test_descriptor_has_every_key(descriptor):
    """
    ═══ THE RENDERING CONTRACT ═══

    studio switches on these keys exhaustively. A descriptor missing one is a
    widget that cannot be drawn, and the failure would appear in the frontend
    rather than here.
    """
    assert set(descriptor) == {
        "name", "label", "description", "type", "required", "default",
        "unit", "range", "shape", "options", "channel_dependent",
    }


@pytest.mark.parametrize("descriptor", every_descriptor(),
                         ids=lambda d: d["name"])
def test_descriptor_type_is_in_the_closed_vocabulary(descriptor):
    """
    A CLOSED set, so studio's widget switch is exhaustive. Reflection alone
    gives `np.ndarray | None`, which says nothing about whether a (3,) slider
    triple or a 3x3 grid is wanted — which is why _RENDERING declares it.
    """
    assert descriptor["type"] in TYPES


@pytest.mark.parametrize("descriptor", every_descriptor(),
                         ids=lambda d: d["name"])
def test_description_is_always_empty(descriptor):
    """
    ═══ NO PROSE IN THE LIBRARY ═══

    Help text belongs in studio's locale file, keyed on `name`. Putting English
    in a dataclass would commit the library to one language and would drift
    against the docstrings that explain the same field to a different audience.

    `label` is the mechanical fallback so studio renders something before a
    locale is loaded.
    """
    assert descriptor["description"] == ""
    assert descriptor["label"]


@pytest.mark.parametrize("descriptor", every_descriptor(),
                         ids=lambda d: d["name"])
def test_array_types_declare_a_shape(descriptor):
    """A vector or matrix without a shape cannot be laid out."""
    if descriptor["type"] in ("vector", "matrix"):
        assert descriptor["shape"], f"{descriptor['name']} has no shape"


@pytest.mark.parametrize("descriptor", every_descriptor(),
                         ids=lambda d: d["name"])
def test_enum_types_declare_options(descriptor):
    """An enum without options is a dropdown with nothing in it."""
    if descriptor["type"] == "enum":
        assert descriptor["options"], f"{descriptor['name']} has no options"


def test_names_are_stable_index_keys():
    """
    `name` is the dataclass field name AND the JSON key, which is what makes it
    usable as a locale key. A label-derived key would change the moment someone
    improved the wording.
    """
    fields = descriptors_of(Capabilities.sensor_fields()["magnetometer"]["fields"])
    assert "hard_iron" in fields
    assert fields["hard_iron"]["label"] == "Hard Iron"


# ═══ Reflection is authoritative ═══════════════════════════════════════════════

@pytest.mark.parametrize("channel", CHANNELS)
def test_sensor_descriptors_match_the_dataclass(channel):
    """
    ═══ THE DRIFT GUARD ═══

    The field LIST comes from dataclasses.fields and is authoritative;
    _RENDERING supplies only type, unit, shape and bound. A field added to a
    config without a _RENDERING entry must FAIL, not be silently skipped — a
    skipped field is a form studio draws wrong without noticing.

    _describe raises for that case; this asserts the two agree.
    """
    from dataclasses import fields as dataclass_fields
    from emendo.sensors import (
        AccelerometerConfig, GyroscopeConfig, MagnetometerConfig,
    )

    classes = {"accelerometer": AccelerometerConfig,
               "gyroscope": GyroscopeConfig,
               "magnetometer": MagnetometerConfig}

    expected = {f.name for f in dataclass_fields(classes[channel])}
    reported = set(descriptors_of(
        Capabilities.sensor_fields()[channel]["fields"],
    ))
    assert reported == expected


def test_missing_rendering_entry_raises():
    """
    Asserted directly, because the failure mode it prevents is silence. A config
    gaining a field that studio cannot render should stop the build, not produce
    a quietly incomplete form.
    """
    from dataclasses import dataclass, field

    @dataclass(frozen=True, kw_only=True, eq=False)
    class Invented:
        thoroughly_unknown_field: float = 1.0

    with pytest.raises(KeyError, match="_RENDERING"):
        Capabilities._describe(Invented, None)


def test_channel_is_never_a_descriptor():
    """
    CHANNEL is a ClassVar, not a field — precisely so it cannot be passed in. A
    subclass IS its channel (§8.2), and offering it as an input would let an
    author declare an accelerometer that claims to be a gyroscope.

    dataclasses.fields excludes ClassVars automatically, which is the mechanism.
    """
    for channel in CHANNELS:
        names = descriptors_of(Capabilities.sensor_fields()[channel]["fields"])
        assert "CHANNEL" not in names


def test_noise_kinds_match_the_registry():
    """
    THE ZERO-EDIT PROPERTY. Compared against the registry rather than a literal
    list, so a seventh kind is covered the moment it is registered — with no
    edit here either.
    """
    reported = Capabilities.noise_kinds()
    assert set(reported) == set(NoiseRegistry.kinds())

    for kind in NoiseRegistry.kinds():
        names = set(descriptors_of(reported[kind]["fields"]))
        assert names == set(NoiseRegistry.required_fields(kind))


def test_silent_has_no_fields():
    """
    §8.4.1 — the absence of a process is its own kind, not a zero-density one,
    so its form has no inputs. An empty list is the correct answer, not a gap.
    """
    assert Capabilities.noise_kinds()["silent"]["fields"] == []


def test_capabilities_names_no_registered_values():
    """
    ═══ THE PROPERTY AT STAKE ═══

    A literal kind or selector name anywhere in this file would work today and
    go stale silently.

    DOCSTRINGS ARE STRIPPED FIRST: prose legitimately names kinds in order to
    explain them, and a grep over raw source cannot tell that from a hardcoded
    vocabulary.

    Channel names are exempt — sensor_fields must map channel to class, and
    conventions.Channels.ALL is the authority for those, not a registry.
    """
    tree = ast.parse(inspect.getsource(inspect.getmodule(Capabilities)))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)):
            body = node.body
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                body[0].value.value = ""

    literals = {node.value for node in ast.walk(tree)
                if isinstance(node, ast.Constant) and isinstance(node.value, str)}

    for kind in NoiseRegistry.kinds():
        assert kind not in literals, f"capabilities names noise kind {kind!r}"

    selectors = (GeneratorRegistry.kinematic_selectors()
                 + GeneratorRegistry.attitude_selectors()
                 + GeneratorRegistry.magnetic_selectors())
    for selector in selectors:
        if selector in CHANNELS:
            continue
        assert selector not in literals, f"capabilities names {selector!r}"


# ═══ Channel resolution ════════════════════════════════════════════════════════

def test_unresolved_noise_marks_channel_dependence():
    """
    Without a channel, density's unit and bound are UNKNOWABLE — 1e-3 is
    unremarkable for an accelerometer and absurd for a gyroscope. Reporting a
    null range with the flag set says which; reporting an arbitrary one would be
    a lie studio could not detect.
    """
    density = descriptors_of(Capabilities.noise_kinds()["white"]["fields"])["density"]
    assert density["channel_dependent"] is True
    assert density["range"] is None
    assert density["unit"] is None


@pytest.mark.parametrize("channel", CHANNELS)
def test_resolved_noise_fills_the_range(channel):
    """
    The resolved form, for rendering inputs underneath a chosen sensor. This is
    what stops studio joining two calls by field name.
    """
    density = descriptors_of(
        Capabilities.noise_kinds(channel)["white"]["fields"],
    )["density"]
    assert density["range"] == list(ranges.NoiseRanges.DENSITY[channel])
    assert density["unit"] == conventions.Units.NOISE_DENSITY[channel]


def test_channel_independent_fields_resolve_either_way():
    """f_ref is Hz regardless of sensor, so it must not be marked dependent."""
    for block in (Capabilities.noise_kinds(),
                  Capabilities.noise_kinds("gyroscope")):
        f_ref = descriptors_of(block["pink"]["fields"])["f_ref"]
        assert f_ref["channel_dependent"] is False
        assert f_ref["unit"] == "Hz"
        assert f_ref["range"] == list(ranges.NoiseRanges.F_REF)


def test_sensor_fields_arrive_channel_resolved():
    """
    A sensor panel renders from ONE call. The noise block is nested rather than
    cross-referenced for the same reason descriptors exist at all.
    """
    block = Capabilities.sensor_fields()["gyroscope"]
    density = descriptors_of(block["noise_kinds"]["pink"]["fields"])["density"]
    assert density["range"] == list(ranges.NoiseRanges.DENSITY["gyroscope"])


def test_saturation_units_differ_per_channel():
    """
    A saturation of 16 is reasonable in g and absurd in rad/s. Flattening the
    bound would give studio one slider for three different units.
    """
    units = {
        channel: descriptors_of(
            Capabilities.sensor_fields()[channel]["fields"],
        )["saturation"]["unit"]
        for channel in CHANNELS
    }
    assert len({*units.values()}) == 3


# ═══ Cross-field constraints ═══════════════════════════════════════════════════

def every_constraint():
    out = []
    for channel in CHANNELS:
        block = Capabilities.sensor_fields()[channel]
        out += block["constraints"]
        for kind in block["noise_kinds"].values():
            out += kind["constraints"]
    for group in Capabilities.document().values():
        if isinstance(group, dict) and "constraints" in group:
            out += group["constraints"]
    return out


@pytest.mark.parametrize("constraint", every_constraint(),
                         ids=lambda c: f"{c['kind']}:{'-'.join(c['fields'])}")
def test_constraint_shape(constraint):
    """
    Relations a per-field range cannot express. Without them studio either
    duplicates the rule or waits for the library to reject on export, which is a
    poor way to learn that f_low must sit below f_ref.
    """
    assert constraint["kind"] in CONSTRAINT_KINDS
    assert constraint["fields"]


def test_noise_ordering_constraints_are_derived_not_listed():
    """
    Derived from which fields a kind HAS, so a new kind with an f_low gains the
    rule without an edit. pink and brown get the low corner; blue and violet get
    the high one.
    """
    kinds = Capabilities.noise_kinds()

    for kind in ("pink", "brown"):
        relations = {(c["kind"], tuple(c["fields"]))
                     for c in kinds[kind]["constraints"]}
        assert ("less_than", ("f_low", "f_ref")) in relations

    for kind in ("blue", "violet"):
        relations = {(c["kind"], tuple(c["fields"]))
                     for c in kinds[kind]["constraints"]}
        assert ("less_than", ("f_ref", "f_high")) in relations

    assert kinds["white"]["constraints"] == []
    assert kinds["silent"]["constraints"] == []


def test_nyquist_constraint_is_marked_external():
    """
    ═══ THE ONE RELATION THAT CROSSES A CONFIG BOUNDARY ═══

    f_ref <= oversampled Nyquist needs the SAMPLING block, which is not in the
    noise group — and a NoiseConfig has no reference to it, which is why the
    library enforces it at Device construction rather than in __post_init__.

    Marked `external` rather than omitted, because silence would read as "no
    further rules" and studio would let an author write a profile the library
    then refuses.
    """
    constraints = Capabilities.noise_kinds()["pink"]["constraints"]
    nyquist = [c for c in constraints if c.get("external")]
    assert len(nyquist) == 1
    assert nyquist[0]["fields"] == ["f_ref"]
    assert "nyquist" in nyquist[0]["external"].lower()


def test_quantisation_constraint_is_reported():
    """
    full_scale below saturation would quantise the top of the signal into
    nothing while saturation claimed to permit it.
    """
    relations = {(c["kind"], tuple(c["fields"]))
                 for c in Capabilities.sensor_fields()["accelerometer"]["constraints"]}
    assert ("at_least",
            ("quantisation_full_scale", "saturation")) in relations


def test_zone_extent_is_a_constraint_not_a_field():
    """
    ═══ WHY THE TWO CONCEPTS ARE SEPARATE ═══

    extent bounds (max - min), a DERIVED quantity with no field of its own. A
    descriptor named "extent" would invite studio to render an input for
    something the author never types — the author types x, y and z.
    """
    zone = Capabilities.document()["zone"]
    assert "extent" not in descriptors_of(zone["fields"])
    assert any("extent" in c.get("external", "") for c in zone["constraints"])


def test_keyframe_sufficiency_is_expressed():
    """
    §5.4's rule, which studio can evaluate from selectors() plus the timeline
    length — and which is what stops an author discovering on export that a
    two-keyframe scenario cannot use spline_order 5.
    """
    constraints = Capabilities.document()["generation"]["constraints"]
    assert any("minimum_keyframes" in c.get("external", "") for c in constraints)


# ═══ Selectors ═════════════════════════════════════════════════════════════════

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


def test_endpoint_conditions_are_narrower_than_the_vocabulary():
    """
    Two vocabularies, deliberately different sizes: enumerations says what is
    SPELLABLE, the class says what it can DO. v1 supports clamped only, so a
    frontend offering "natural" would let an author write a file the library
    then refuses.
    """
    reported = Capabilities.selectors()["kinematic"]
    for name in GeneratorRegistry.kinematic_selectors():
        supported = list(GeneratorRegistry.supported_endpoints(name))
        assert reported[name]["endpoint_conditions"] == supported
        assert set(supported) < set(enumerations.Endpoints.CONDITIONS)


def test_authored_columns_are_reported_per_attitude_selector():
    """
    ═══ WHAT CLOSES THE §4.1 GAP ═══

    A generator that ignores pitch and yaw looks identical from outside to one
    that reads them — the unused columns simply have no effect. Without this
    declaration studio would hardcode which selector ignores what, which is the
    second source of truth §4.1 exists to prevent.
    """
    reported = Capabilities.selectors()["attitude"]
    assert reported["spline"]["authored_columns"] == ["roll", "pitch", "yaw"]
    assert reported["velocity_aligned"]["authored_columns"] == ["roll"]


def test_requires_kinematic_is_reported():
    """
    §5.6 — velocity_aligned derives heading from the trajectory. Surfaced so
    studio can explain why the attitude panel changes when the selector does.
    """
    reported = Capabilities.selectors()["attitude"]
    assert reported["velocity_aligned"]["requires_kinematic"] is True
    assert reported["spline"]["requires_kinematic"] is False


# ═══ Document shape ════════════════════════════════════════════════════════════

def test_timeline_columns_are_declared():
    """
    studio greys out unused attitude columns by comparing these against
    selectors()["attitude"][name]["authored_columns"]. Both halves of that
    comparison must exist.
    """
    timelines = Capabilities.document()["timelines"]
    assert timelines["attitude"]["columns"] == ["roll", "pitch", "yaw"]
    assert timelines["position"]["value_shape"] == [3]


def test_anchor_and_limits_are_descriptors_like_any_other():
    """
    They live in nested structures rather than flat dataclass fields, but that
    is an implementation accident — an author types a latitude the same way they
    type a saturation, and two rendering paths for one kind of input would be
    the API shaping itself around the library's internals.
    """
    document = Capabilities.document()

    latitude = descriptors_of(document["anchor_position"]["fields"])["latitude"]
    assert latitude["type"] == "float"
    assert latitude["unit"] == "deg"
    assert latitude["range"] == list(ranges.AnchorRanges.LATITUDE)

    velocity = descriptors_of(document["limits"]["fields"])["max_velocity"]
    assert velocity["required"] is False
    assert velocity["range"] == list(ranges.LimitRanges.VELOCITY)


def test_limits_are_optional():
    """
    A scenario constraining only volume declares only zone. Requiring all six
    would force an author to invent numbers, and an invented number produces a
    verdict nobody meant.
    """
    for descriptor in Capabilities.document()["limits"]["fields"]:
        if descriptor["name"] == "enforce":
            continue
        assert descriptor["required"] is False


def test_unchecked_limits_are_flagged():
    """
    §6.2 — max_angular_rate is declared but never evaluated in v1, because
    angular rate comes from the attitude generator, which has no structural
    interface. Surfaced so studio can mark the input rather than implying a
    verdict that never arrives.
    """
    assert Capabilities.document()["limits"]["unchecked"] == ["max_angular_rate"]


def test_date_is_bounded_by_the_installed_model():
    """
    NOT by a range we chose — which is why it is not in AnchorRanges. A date
    passing here and being rejected inside pygeomag would surface deep in the
    generator rather than at load.
    """
    date = descriptors_of(Capabilities.document()["date"]["fields"])["date"]
    assert date["range"] == list(physical.Magnetic.EPOCH_WINDOW)


def test_document_describes_shape_not_a_schema():
    """
    Deliberately NOT the whole scenario.json tree. That is a schema language,
    JSON Schema already exists, and §4.2 plus schema_version already specify the
    format. This describes the inputs an author types, and stops there.
    """
    document = Capabilities.document()
    assert set(document) == {
        "anchor_position", "date", "timelines", "zone", "limits", "generation",
    }


# ═══ Constraints, vocabularies, versions ═══════════════════════════════════════

def test_constraint_names_exclude_the_reserved_rate_bit():
    """
    A frontend offering a slider the checker silently ignores is worse than one
    that does not offer it — hence `unchecked` above rather than a name here.
    """
    reported = Capabilities.constraints()
    assert reported == list(Violation.names())
    assert "rate" not in reported


def test_enumerations_are_authored_only():
    """
    Tiers and Channels are absent deliberately. Neither is authored — a tier is
    chosen by the caller at check time, a channel is structural — and exposing
    them would invite a frontend to offer a choice that does not exist.
    """
    assert set(Capabilities.enumerations()) == {"endpoint_conditions", "enforce"}


def test_conventions_carry_what_a_plot_needs():
    """
    studio plots quaternions and vectors and cannot do so correctly without the
    order, the sign rule and the body frame. These are the same values §4.8
    echoes into output metadata — a frontend and a downstream consumer need
    identical facts.
    """
    reported = Capabilities.conventions()
    assert reported["frames"]["body"] == conventions.Frames.BODY
    assert reported["frames"]["body_axes"] == list(conventions.Frames.BODY_AXES)
    assert reported["quaternions"]["order"] == conventions.Quaternions.ORDER
    assert reported["quaternions"]["direction"] == conventions.Quaternions.DIRECTION
    assert reported["units"]["angular_rate"] == conventions.Units.ANGULAR_RATE


def test_schema_versions_are_keyed_by_schema_keys():
    """
    The key strings are part of the studio/library contract: renaming one breaks
    a frontend even though no file format moved.
    """
    reported = Capabilities.schema_versions()
    assert reported[schema.SchemaKeys.SCENARIO] == schema.Schema.SCENARIO_CURRENT
    assert reported[schema.SchemaKeys.OUTPUT] == schema.Schema.OUTPUT_CURRENT


def test_library_versions_degrade_rather_than_raise():
    """
    importlib.metadata raises for a package with no dist-info — the normal state
    when running from a source tree that was never pip-installed. A frontend
    filling a version bar must not crash over that.
    """
    reported = Capabilities.library_versions()
    assert set(reported) == {"emendo", "numpy", "scipy", "pygeomag"}
    assert all(isinstance(v, str) and v for v in reported.values())


def test_estimators_reflect_the_registry():
    """
    The ONE method that touches ahrs/ (§1.3), imported locally so a caller asking
    only about generation never loads it. Empty until concrete filters land.
    """
    from emendo.ahrs import EstimatorRegistry
    assert set(Capabilities.estimators()) == set(EstimatorRegistry.names())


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
    import pathlib

    root = pathlib.Path(inspect.getfile(Capabilities)).parent
    offenders = []

    for path in root.rglob("*.py"):
        # cli/ and studio/ are FRONTENDS, not layers. Both exist to serve the
        # reflection surface outward — the studio server's whole job is exposing
        # it over HTTP — so both are exempt from the rule that nothing internal
        # reads it. The rule protects the dependency graph capabilities
        # describes; a frontend sits outside that graph.
        if path.name == "capabilities.py":
            continue
        if {"cli", "studio"} & set(path.parts):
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
    §1.3 — a module-level `from .sensors import ...` would pull the generation
    half into any process that touched capabilities, including one that only
    wanted estimators().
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

def test_describe_covers_every_method():
    """
    What studio fetches on startup. Asserted against the method list so a new
    capability cannot be added without appearing here — a frontend fetching
    describe() would otherwise never see it.
    """
    reported = Capabilities.describe()
    expected = {
        name for name, value in vars(Capabilities).items()
        if isinstance(value, staticmethod)
        and not name.startswith("_")
        and name != "describe"
    }
    assert set(reported) == expected


def test_describe_is_json_safe():
    """
    studio fetches this over the wire. A tuple, a numpy scalar or a dataclass
    leaking through fails at that boundary, which is a poor way to discover a
    shape problem.
    """
    import json
    text = json.dumps(Capabilities.describe())
    assert "document" in json.loads(text)


def test_a_form_can_be_rendered_without_knowing_any_names():
    """
    ═══ THE WHOLE POINT, ASSERTED END TO END ═══

    A mock frontend walks the descriptors and produces a widget per field,
    switching only on `type` — never on a field name, a kind name or a channel
    name. If this passes, studio needs no hardcoded vocabulary.
    """
    widgets = []

    for channel, block in Capabilities.sensor_fields().items():
        for descriptor in block["fields"]:
            widgets.append((descriptor["type"], descriptor["name"],
                            descriptor["unit"], descriptor["range"]))
        for kind, noise in block["noise_kinds"].items():
            for descriptor in noise["fields"]:
                assert descriptor["channel_dependent"] is False or descriptor["range"]
                widgets.append((descriptor["type"], descriptor["name"],
                                descriptor["unit"], descriptor["range"]))

    assert widgets
    assert {widget[0] for widget in widgets} <= set(TYPES)