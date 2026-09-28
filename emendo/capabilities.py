# emendo/capabilities.py
"""
The reflection surface (§4.10).

WHAT THIS IS FOR. studio generates its editor from here rather than hardcoding
it (§4.1): every dropdown, every numeric input, every widget type, every bound,
every cross-field rule. A frontend that hardcoded any of those would be a second
source of truth living in a different codebase on a different release cycle —
the §5.3 mistake at its most expensive, because the two halves ship
independently and nobody notices until an author picks a kind the library no
longer has.

THE UNIT OF THIS API IS A FIELD DESCRIPTOR, NOT A NAME. An earlier shape
reported field NAMES in one call and ranges in a separate tree, which forced
studio to join them by string — reintroducing exactly the coupling this file
exists to remove. A descriptor carries everything needed to render one input:

    {"name": "density", "label": "Density", "description": "",
     "type": "float", "required": true, "default": null,
     "unit": "(rad/s)/sqrt(Hz)", "range": [1e-9, 1e-2],
     "shape": null, "options": null, "channel_dependent": true}

`name` is the index key and is stable — it is the dataclass field name and the
JSON key. `label` is a mechanical title-case fallback. `description` is ALWAYS
EMPTY: prose belongs in studio's locale file, keyed by name, so the library
commits to no language and no UI copy drifts against a docstring.

TWO SOURCES, ONE AUTHORITY. Which fields exist is DOMAIN truth and is reflected
from the dataclasses — that cannot drift. How to RENDER one (its widget type,
unit, shape and bound) is PRESENTATION and lives in _RENDERING below, because a
unit string in _magnetometer_config.py would put a frontend's concern in a
domain class. The drift between them is real and is caught mechanically:
tests/test_capabilities.py asserts every reflected field has an entry.

A ONE-WAY MIRROR (§2.1). NOTHING INTERNAL IMPORTS THIS. It reads sensors/,
ahrs/, scenarios/ and profiles/, and only a frontend or the CLI reads it back.

IMPORTS ARE DEFERRED into the methods. §1.3 promises the two halves are
independently usable, and a module-level `from .sensors import ...` would pull
the generation half into any process that touched capabilities — including one
that only wanted estimators().
"""

# Imports
from dataclasses import MISSING, fields

# Implementation
#: The closed widget vocabulary. Studio's switch over `type` is exhaustive
#: against this list, so a field whose type is not one of these cannot be
#: rendered — which is why _RENDERING declares it explicitly rather than letting
#: an annotation leak through. `np.ndarray | None` says nothing about whether a
#: (3,) slider triple or a 3x3 grid is wanted.
TYPES = ("float", "int", "bool", "string", "vector", "matrix", "enum")

#: Relations a per-field range cannot express, for a group of descriptors.
#: Studio validates these on edit; without them it either duplicates the rule or
#: waits for the library to reject on export, which is a poor way to learn that
#: f_low must sit below f_ref.
#:
#: `external` marks a relation whose other side is NOT in this group —
#: f_ref against the oversampled Nyquist needs the sampling block, so studio
#: must reach for it. Flagged rather than omitted, because silence would read as
#: "no further rules".
CONSTRAINT_KINDS = ("less_than", "at_most", "at_least")


def _descriptor(name, *, type, required=True, default=None, unit=None,
                range=None, shape=None, options=None,
                channel_dependent=False) -> dict:
    """
    One renderable input.

    `label` is derived, never authored: "f_ref" -> "F Ref", "hard_iron" ->
    "Hard Iron". Crude, and deliberately so — a hand-written label here would be
    English text in a library that should not have any. studio overrides it from
    a locale file keyed on `name`.
    """
    return {
        "name": name,
        "label": name.replace("_", " ").title(),
        "description": "",
        "type": type,
        "required": required,
        "default": default,
        "unit": unit,
        "range": list(range) if range is not None else None,
        "shape": list(shape) if shape is not None else None,
        "options": list(options) if options is not None else None,
        "channel_dependent": channel_dependent,
    }


class Capabilities:
    """All static. A namespace over registries, holding no state."""

    # ── Rendering table ───────────────────────────────────────────────────────
    #
    # PRESENTATION ONLY. The field LIST always comes from dataclasses.fields;
    # this supplies the four things reflection cannot: widget type, unit,
    # array shape, and which range constant bounds it.
    #
    # An entry is (type, unit_key, range_key, shape). unit_key and range_key are
    # resolved lazily against constants, so this table names no values — only
    # where to find them. `"@channel"` marks a lookup that needs a channel.

    _RENDERING = {
        # Noise config fields
        "density":                 ("float", "@density", "@density", None),
        "f_ref":                   ("float", "Hz", "F_REF", None),
        "f_low":                   ("float", "Hz", "F_LOW", None),
        "f_high":                  ("float", "Hz", "F_HIGH", None),

        # Sensor config fields
        "noise":                   ("enum", None, None, None),
        "saturation":              ("float", "@channel", "@saturation", None),
        "decimation":              ("int", None, "RATE_DIVISOR", None),
        "quantisation_bits":       ("int", "bits", None, None),
        "quantisation_full_scale": ("float", "@channel", "@saturation", None),
        "bias":                    ("vector", "@channel", "@bias", (3,)),
        "hard_iron":               ("vector", "uT", "HARD_IRON", (3,)),
        "soft_iron":               ("matrix", None, "SOFT_IRON_ELEMENT", (3, 3)),

        # Sampling
        "frequency":               ("float", "Hz", "FREQUENCY", None),
        "oversampling":            ("int", None, "OVERSAMPLING", None),
        "aliasing":                ("bool", None, None, None),
        "filter_order":            ("int", None, "FILTER_ORDER", None),
    }

    # ── Generation ────────────────────────────────────────────────────────────

    @staticmethod
    def selectors() -> dict:
        """
        The three generator roles, each with its registered selectors.

        Kinematic entries carry their supported SPLINE ORDERS and ENDPOINT
        CONDITIONS, because both are per-class (§5.3) and studio's dropdowns
        must change when the selector changes — a global order list would offer
        5 for a generator that only does cubic, and a global endpoint list would
        offer "natural", which no v1 generator supports.

        Attitude entries carry `authored_columns`: which of (roll, pitch, yaw)
        the selector actually reads. Under velocity_aligned only roll is used —
        heading and pitch come from the trajectory — and without this studio
        would have to hardcode that rule, which is §4.1's whole objection.
        """
        from .sensors.generators import GeneratorRegistry

        return {
            "kinematic": {
                name: {
                    "spline_orders": list(
                        GeneratorRegistry.supported_orders(name),
                    ),
                    "endpoint_conditions": list(
                        GeneratorRegistry.supported_endpoints(name),
                    ),
                }
                for name in GeneratorRegistry.kinematic_selectors()
            },
            "attitude": {
                name: {
                    "authored_columns": list(
                        GeneratorRegistry.attitude_class(name).AUTHORED_COLUMNS,
                    ),
                    "requires_kinematic":
                        GeneratorRegistry.attitude_class(name).REQUIRES_KINEMATIC,
                }
                for name in GeneratorRegistry.attitude_selectors()
            },
            "magnetic": list(GeneratorRegistry.magnetic_selectors()),
        }

    # ── Instrumentation ───────────────────────────────────────────────────────

    @staticmethod
    def noise_kinds(channel: str | None = None) -> dict:
        """
        Kind -> the descriptors a profile must supply for it.

        CHANNEL IS OPTIONAL, and this is the one place the API asks the caller to
        choose. Density's unit and bound depend on the channel — a density of
        1e-3 is unremarkable for an accelerometer and absurd for a gyroscope —
        so:

            noise_kinds()                    ranges null, channel_dependent true
            noise_kinds("gyroscope")         ranges and units filled

        The unresolved form is for a kind picker that has not yet been placed on
        a sensor; the resolved form is for rendering the inputs underneath one.
        Returning only the unresolved form would push the join back onto studio,
        which is the coupling this file exists to remove.

        "silent" correctly reports no fields: the absence of a process is its own
        kind, not a zero-density one (§8.4.1), and a form for it has no inputs.
        """
        from .sensors.noises import NoiseRegistry

        out = {}
        for kind in NoiseRegistry.kinds():
            config_class = NoiseRegistry.config_class(kind)
            out[kind] = {
                "fields": Capabilities._describe(config_class, channel),
                "constraints": Capabilities._noise_constraints(kind),
            }
        return out

    @staticmethod
    def _noise_constraints(kind: str) -> list:
        """
        Ordering rules a per-field range cannot express (§8.4.1).

        Derived from which fields the kind HAS rather than from a per-kind list,
        so a new kind with an f_low gains the rule without an edit here.

        The Nyquist relation is marked `external`: its other side lives in the
        sampling block, not in this group, so studio must reach for it. It is
        also the project's only validation that crosses a config boundary, and
        is enforced at Device construction rather than in NoiseConfig.
        """
        from .sensors.noises import NoiseRegistry

        present = set(NoiseRegistry.required_fields(kind))
        out = []

        if {"f_low", "f_ref"} <= present:
            out.append({"kind": "less_than", "fields": ["f_low", "f_ref"]})
        if {"f_ref", "f_high"} <= present:
            out.append({"kind": "less_than", "fields": ["f_ref", "f_high"]})
        if "f_ref" in present:
            out.append({
                "kind": "at_most", "fields": ["f_ref"],
                "external": "sampling.oversampled_nyquist",
            })

        return out

    @staticmethod
    def sensor_fields() -> dict:
        """
        Channel -> the descriptors that channel's config accepts, with its noise
        kinds already channel-resolved.

        This is what studio renders a sensor panel from, in one call. The noise
        block is nested rather than cross-referenced for the same reason
        descriptors exist at all: a frontend joining two calls by field name is
        the coupling being removed.

        CHANNEL is excluded — it is a ClassVar, not a field, precisely so it
        cannot be passed in. A subclass IS its channel (§8.2), and offering it as
        an input would let an author declare an accelerometer that claims to be a
        gyroscope.
        """
        from .constants import conventions
        from .sensors import (
            AccelerometerConfig, GyroscopeConfig, MagnetometerConfig,
        )

        classes = {
            "accelerometer": AccelerometerConfig,
            "gyroscope": GyroscopeConfig,
            "magnetometer": MagnetometerConfig,
        }

        return {
            channel: {
                "fields": Capabilities._describe(classes[channel], channel),
                "noise_kinds": Capabilities.noise_kinds(channel),
                "constraints": [
                    # A converter cannot span less than the clipping limit, or
                    # it would quantise the top of the signal into nothing while
                    # saturation claimed to permit it.
                    {"kind": "at_least",
                     "fields": ["quantisation_full_scale", "saturation"]},
                ],
            }
            for channel in conventions.Channels.ALL
        }

    @staticmethod
    def sampling_fields() -> list:
        """Descriptors for profile.json's sampling block."""
        from .sensors import SamplingConfig
        return Capabilities._describe(SamplingConfig, None)

    # ── The document (§4.2, §4.4) ─────────────────────────────────────────────

    @staticmethod
    def document() -> dict:
        """
        Authored structures that are not flat dataclass fields.

        SHAPE HINTS, NOT A SCHEMA LANGUAGE. This describes the anchor, the
        timelines and the zone — inputs an author types, with a type, a unit and
        a bound, exactly like a sensor field. That they live in nested
        structures is an implementation accident, and letting it shape the API
        would give studio two rendering paths for the same kind of input.

        It deliberately does NOT describe the whole scenario.json tree. That is a
        schema language, JSON Schema already exists, and §4.2 plus schema_version
        already specify the format.

        THE TIMELINE COLUMN NAMES are here rather than inferred: studio greys out
        pitch and yaw when the attitude selector reads only roll, and
        selectors()["attitude"][name]["authored_columns"] is what it compares
        against.
        """
        from .constants import conventions, ranges

        return {
            "anchor_position": {
                "fields": [
                    _descriptor("latitude", type="float", unit="deg",
                                range=ranges.AnchorRanges.LATITUDE),
                    _descriptor("longitude", type="float", unit="deg",
                                range=ranges.AnchorRanges.LONGITUDE),
                    _descriptor("altitude", type="float", unit="m",
                                range=ranges.AnchorRanges.ALTITUDE),
                ],
                "constraints": [],
            },
            "date": {
                "fields": [
                    # Bounded by the INSTALLED magnetic model, not by a range we
                    # chose — which is why it is not in AnchorRanges. A date
                    # passing here and being rejected inside pygeomag would
                    # surface deep in the generator.
                    _descriptor("date", type="float", unit="decimal year",
                                range=Capabilities._epoch_window()),
                ],
                "constraints": [],
            },
            "timelines": {
                "position": {
                    "value_shape": [3],
                    "columns": list(conventions.Frames.WORLD),
                    "unit": conventions.Units.POSITION,
                    "keyframe_count": list(ranges.TimelineRanges.KEYFRAME_COUNT),
                },
                "attitude": {
                    "value_shape": [3],
                    "columns": ["roll", "pitch", "yaw"],
                    "unit": conventions.Angles.AUTHORED,
                    "keyframe_count": list(ranges.TimelineRanges.KEYFRAME_COUNT),
                },
                "constraints": [
                    # [v1 RESTRICTION] Both timelines start at zero and end
                    # together, which removes extrapolation entirely. Density may
                    # differ freely; only the endpoints are constrained.
                    {"kind": "at_least", "fields": ["t"], "external": "0.0"},
                    {"kind": "at_most", "fields": ["position.t", "attitude.t"],
                     "external": "coincident_end"},
                ],
                "duration": list(ranges.TimelineRanges.DURATION),
            },
            "zone": {
                "fields": [
                    _descriptor(axis, type="vector", shape=(2,), unit="m",
                                range=ranges.ZoneRanges.COORDINATE,
                                required=False)
                    for axis in ("x", "y", "z")
                ],
                "constraints": [
                    # extent bounds (max - min), a DERIVED quantity with no field
                    # of its own — so it is a constraint rather than a
                    # descriptor. A descriptor named "extent" would invite studio
                    # to render an input for something nobody types.
                    {"kind": "at_most", "fields": ["x", "y", "z"],
                     "external": f"extent <= {ranges.ZoneRanges.EXTENT[1]}"},
                    {"kind": "at_least", "fields": ["x", "y", "z"],
                     "external": f"extent >= {ranges.ZoneRanges.EXTENT[0]}"},
                ],
            },
            "limits": {
                "fields": [
                    _descriptor("max_velocity", type="float", required=False,
                                unit=conventions.Units.VELOCITY,
                                range=ranges.LimitRanges.VELOCITY),
                    _descriptor("max_acceleration", type="float", required=False,
                                unit=conventions.Units.ACCELERATION,
                                range=ranges.LimitRanges.ACCELERATION),
                    _descriptor("max_lateral_acceleration", type="float",
                                required=False,
                                unit=conventions.Units.ACCELERATION,
                                range=ranges.LimitRanges.LATERAL),
                    _descriptor("max_jerk", type="float", required=False,
                                unit=conventions.Units.JERK,
                                range=ranges.LimitRanges.JERK),
                    _descriptor("max_angular_rate", type="float", required=False,
                                unit=conventions.Units.ANGULAR_RATE,
                                range=ranges.LimitRanges.ANGULAR_RATE),
                    _descriptor("enforce", type="enum", default="warn",
                                options=Capabilities._enforcement()),
                ],
                "constraints": [],
                # Declared but NOT CHECKED in v1 (§6.2): angular rate comes from
                # the attitude generator, which has no structural interface, so
                # it cannot be evaluated exactly. Surfaced so studio can mark the
                # input rather than implying a verdict that never arrives.
                "unchecked": ["max_angular_rate"],
            },
            "generation": {
                "fields": [
                    # NOT an enum here: the permitted orders depend on the
                    # resolved kinematic selector (§5.3), so the vocabulary
                    # lives in selectors()["kinematic"][name]["spline_orders"]
                    # and changes when the selector does. A fixed options list
                    # would offer 5 for a generator that only does cubic.
                    _descriptor("spline_order", type="int"),
                ],
                "constraints": [
                    # The §5.4 four-way rule: keyframe count must reach the
                    # resolved generator's minimum for the chosen order. Studio
                    # can evaluate it from selectors() plus the timeline length,
                    # which is what stops an author discovering it on export.
                    {"kind": "at_least", "fields": ["position.keyframes"],
                     "external": "kinematic.minimum_keyframes(spline_order)"},
                ],
            },
        }

    # ── Evaluation ────────────────────────────────────────────────────────────

    @staticmethod
    def estimators() -> dict:
        """
        Registered estimator names, with their versions.

        §1.3 — the ONE method that touches ahrs/, imported locally so a caller
        asking only about generation never loads it.

        The version is instantiated to read, because §12.1 makes it a property
        rather than a class attribute: an adapter reports the WRAPPED library's
        version, which it can only know at runtime.
        """
        from .ahrs import EstimatorRegistry

        out = {}
        for name in EstimatorRegistry.names():
            try:
                out[name] = {"version": EstimatorRegistry.resolve(name)().version}
            except Exception:
                # An estimator that cannot be constructed without arguments
                # still exists and should still be listed.
                out[name] = {"version": "unknown"}
        return out

    @staticmethod
    def constraints() -> list:
        """
        Constraint names, in bit order, for labelling the flag array.

        From Violation.checked(), so RATE — reserved but not evaluated in v1 —
        does not appear. A frontend offering a slider the checker silently
        ignores is worse than one that does not offer it.
        """
        from .sensors.constraints import Violation
        return list(Violation.names())

    # ── Vocabularies ──────────────────────────────────────────────────────────

    @staticmethod
    def enumerations() -> dict:
        """
        The AUTHORED closed vocabularies — those that appear in a file and render
        as a dropdown.

        Tiers and Channels are absent deliberately. Neither is authored: a tier
        is chosen by the caller at check time, a channel is structural (§8.2).
        Exposing them would invite a frontend to offer a choice that does not
        exist.
        """
        from .constants import enumerations
        return {
            "endpoint_conditions": list(enumerations.Endpoints.CONDITIONS),
            "enforce": list(enumerations.Enforcement.ACTIONS),
        }

    @staticmethod
    def conventions() -> dict:
        """
        Frame, unit and representation conventions.

        studio plots quaternions and vectors and cannot do so correctly without
        the order, the sign rule and the body frame. These are the same values
        §4.8 echoes into output metadata — a frontend and a downstream consumer
        need identical facts.
        """
        from .constants import conventions
        return {
            "frames": {
                "world": conventions.Frames.WORLD,
                "body": conventions.Frames.BODY,
                "body_axes": list(conventions.Frames.BODY_AXES),
                "handedness": conventions.Frames.HANDEDNESS,
                "heading_reference": conventions.Frames.HEADING_REFERENCE,
            },
            "quaternions": {
                "order": conventions.Quaternions.ORDER,
                "direction": conventions.Quaternions.DIRECTION,
                "sign_rule": conventions.Quaternions.SIGN_RULE,
            },
            "angles": {
                "authored": conventions.Angles.AUTHORED,
                "internal": conventions.Angles.INTERNAL,
                "euler_sequence": conventions.Angles.EULER_SEQUENCE,
            },
            "units": {
                "position": conventions.Units.POSITION,
                "velocity": conventions.Units.VELOCITY,
                "acceleration": conventions.Units.ACCELERATION,
                "jerk": conventions.Units.JERK,
                "specific_force": conventions.Units.SPECIFIC_FORCE,
                "angular_rate": conventions.Units.ANGULAR_RATE,
                "magnetic_field": conventions.Units.MAGNETIC_FIELD,
            },
            "channels": list(conventions.Channels.ALL),
        }

    # ── Versions ──────────────────────────────────────────────────────────────

    @staticmethod
    def schema_versions() -> dict:
        """
        Current file-format versions, so studio can refuse a file it cannot parse
        BEFORE attempting to (§4.5).

        Keyed by SchemaKeys, whose strings are part of the studio/library
        contract — renaming one breaks a frontend even though no format moved.
        """
        from .constants import schema
        return {
            schema.SchemaKeys.SCENARIO: schema.Schema.SCENARIO_CURRENT,
            schema.SchemaKeys.PROFILE: schema.Schema.PROFILE_CURRENT,
            schema.SchemaKeys.OUTPUT: schema.Schema.OUTPUT_CURRENT,
        }

    @staticmethod
    def library_versions() -> dict:
        """
        Installed versions, for §13.4's reproducibility record.

        DEGRADES, DOES NOT RAISE. importlib.metadata raises for a package with no
        dist-info — the normal state when running from a source tree that was
        never pip-installed — and a frontend filling a version bar must not crash
        over that.
        """
        from importlib.metadata import PackageNotFoundError, version

        out = {}
        for package in ("emendo", "numpy", "scipy", "pygeomag"):
            try:
                out[package] = version(package)
            except PackageNotFoundError:
                out[package] = "unknown"
        return out

    # ── Reflection helpers ────────────────────────────────────────────────────

    @staticmethod
    def _describe(config_class, channel: str | None) -> list:
        """
        Descriptors for every field of a config dataclass.

        THE FIELD LIST IS REFLECTED AND AUTHORITATIVE. _RENDERING supplies only
        type, unit, shape and bound — a field missing from it raises rather than
        being skipped, because a silently unrenderable field is a form studio
        would draw wrong without noticing. tests/test_capabilities.py asserts
        the two agree for every config class.

        ClassVars are excluded automatically: dataclasses.fields does not report
        them, which is why CHANNEL cannot leak into a form.
        """
        out = []
        for field in fields(config_class):
            if field.name not in Capabilities._RENDERING:
                raise KeyError(
                    f"{config_class.__name__}.{field.name} has no entry in "
                    f"Capabilities._RENDERING; studio cannot render it. Add "
                    f"(type, unit_key, range_key, shape)."
                )

            kind, unit_key, range_key, shape = Capabilities._RENDERING[field.name]
            has_default = (field.default is not MISSING
                           or field.default_factory is not MISSING)

            out.append(_descriptor(
                field.name,
                type = kind,
                required = not has_default,
                default = None if field.default is MISSING else field.default,
                unit = Capabilities._unit(unit_key, channel),
                range = Capabilities._range(range_key, channel),
                shape = shape,
                options = Capabilities._options(field.name),
                channel_dependent = (unit_key or "").startswith("@")
                                    or (range_key or "").startswith("@"),
            ))
        return out

    @staticmethod
    def _unit(key: str | None, channel: str | None) -> str | None:
        """Resolve a unit key, which may need a channel."""
        from .constants import conventions

        if key is None:
            return None
        if key == "@density":
            return (conventions.Units.NOISE_DENSITY[channel]
                    if channel else None)
        if key == "@channel":
            return {
                "accelerometer": conventions.Units.SPECIFIC_FORCE,
                "gyroscope": conventions.Units.ANGULAR_RATE,
                "magnetometer": conventions.Units.MAGNETIC_FIELD,
            }.get(channel)
        return key

    @staticmethod
    def _range(key: str | None, channel: str | None):
        """
        Resolve a range key against constants, which may need a channel.

        Returns None for a channel-dependent bound with no channel supplied —
        that is the unresolved form noise_kinds() produces, and
        `channel_dependent` on the descriptor tells studio why.
        """
        from .constants import ranges

        if key is None:
            return None
        if key.startswith("@"):
            if channel is None:
                return None
            table = {"@density": ranges.NoiseRanges.DENSITY,
                     "@saturation": ranges.SensorRanges.SATURATION,
                     "@bias": ranges.SensorRanges.BIAS}[key]
            return table.get(channel)

        for namespace in (ranges.NoiseRanges, ranges.SensorRanges,
                          ranges.SamplingRanges, ranges.LimitRanges):
            if hasattr(namespace, key):
                return getattr(namespace, key)
        return None

    @staticmethod
    def _options(name: str):
        """Vocabulary for an enum field, from the registry that resolves it."""
        if name == "noise":
            from .sensors.noises import NoiseRegistry
            return list(NoiseRegistry.kinds())
        if name == "enforce":
            from .constants import enumerations
            return list(enumerations.Enforcement.ACTIONS)
        return None

    @staticmethod
    def _enforcement() -> list:
        from .constants import enumerations
        return list(enumerations.Enforcement.ACTIONS)

    @staticmethod
    def _epoch_window() -> list:
        from .constants import physical
        return list(physical.Magnetic.EPOCH_WINDOW)

    # ── Everything ────────────────────────────────────────────────────────────

    @staticmethod
    def describe() -> dict:
        """
        Every capability in one call — what studio fetches on startup.

        Note this DOES load both halves, since estimators() touches ahrs/. The
        per-method imports keep granular calls cheap; a caller wanting everything
        has already opted in.
        """
        return {
            "selectors": Capabilities.selectors(),
            "noise_kinds": Capabilities.noise_kinds(),
            "sensor_fields": Capabilities.sensor_fields(),
            "sampling_fields": Capabilities.sampling_fields(),
            "document": Capabilities.document(),
            "estimators": Capabilities.estimators(),
            "constraints": Capabilities.constraints(),
            "enumerations": Capabilities.enumerations(),
            "conventions": Capabilities.conventions(),
            "schema_versions": Capabilities.schema_versions(),
            "library_versions": Capabilities.library_versions(),
        }