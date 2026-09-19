"""
The reflection surface (§4.10).

WHAT THIS IS FOR. studio generates its forms from here rather than hardcoding
them (§4.1): the noise-kind dropdown, the field inputs under it, the generator
selectors, the spline-order options, the numeric ranges on every slider. A
frontend that hardcoded any of those would be a second source of truth living in
a different codebase and a different release cycle — which is the §5.3 mistake
at its most expensive, because the two halves ship independently and nobody
notices until an author picks a kind the library no longer has.

EVERYTHING HERE IS REFLECTED, NEVER LISTED. Every method below reads a registry,
a dataclass's fields, or a constants namespace. No method contains a literal
name of a noise kind, a generator selector or an estimator. That is the property
that makes adding a seventh noise kind a zero-edit change in this file — and it
is worth checking by grep whenever this file is touched.

A ONE-WAY MIRROR (§2.1). NOTHING INTERNAL IMPORTS THIS. It reads sensors/,
ahrs/, scenarios/ and profiles/, and nothing reads it except a frontend or the
CLI. If an internal module ever needs something from here, it needs the registry
directly — importing this would make the reflection surface part of the
dependency graph it is supposed to describe.

IMPORTS ARE DEFERRED, inside the methods. §1.3 promises the two halves are
independently usable, and a module-level `from .sensors import ...` here would
pull the generation half into any process that touched capabilities — including
one that only wanted estimators(). Each method imports what it needs.
"""

# Imports
from dataclasses import MISSING, fields

# Implementation
class Capabilities:
    """
    All static. No state, no instance — this is a namespace over registries.
    """

    # ── Generation ────────────────────────────────────────────────────────────

    @staticmethod
    def selectors() -> dict:
        """
        The three generator roles, each with its registered selectors.

        Kinematic entries carry their supported SPLINE ORDERS and ENDPOINT
        CONDITIONS as well, because those are per-class (§5.3) and studio's
        dropdowns must change when the selector changes — a global order list
        would offer 5 for a generator that only does cubic.

        Attitude and magnetic carry only names: neither reads spline_order, and
        neither has a per-class capability to report yet. AUTHORED_COLUMNS,
        which would tell studio to grey out the pitch and yaw columns under
        velocity_aligned, is deferred until studio exists to consume it.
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
            "attitude": list(GeneratorRegistry.attitude_selectors()),
            "magnetic": list(GeneratorRegistry.magnetic_selectors()),
        }

    # ── Instrumentation ───────────────────────────────────────────────────────

    @staticmethod
    def noise_kinds() -> dict:
        """
        Kind -> the fields a profile must supply for it.

        Reflected off each config dataclass, so a kind that gains a field gains
        it here with no edit. "silent" correctly reports an empty list: the
        absence of a process is its own kind, not a zero-density one (§8.4.1),
        and a form for it has no inputs.

        REQUIRED ONLY. A field with a default is optional in the file and is not
        reported. All six kinds currently have no defaults, so the distinction
        is invisible today — but it exists in the reflection, and inventing a
        richer shape before studio asks for one would be guessing at the
        consumer.
        """
        from .sensors.noises import NoiseRegistry

        return {
            kind: {"required_fields": list(NoiseRegistry.required_fields(kind))}
            for kind in NoiseRegistry.kinds()
        }

    @staticmethod
    def sensor_fields() -> dict:
        """
        Channel -> the fields that channel's config accepts, split by whether
        they are required.

        Reflected off the three SensorConfig subclasses. This is what lets
        studio render a bias input for the inertial pair and hard/soft iron for
        the magnetometer without knowing which is which.

        CHANNEL is excluded: it is a ClassVar, not a field, precisely so it
        cannot be passed in — a subclass IS its channel (§8.2).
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

        out = {}
        for channel in conventions.Channels.ALL:
            declared = fields(classes[channel])
            out[channel] = {
                "required": [
                    f.name for f in declared
                    if f.default is MISSING and f.default_factory is MISSING
                ],
                "optional": [
                    f.name for f in declared
                    if f.default is not MISSING or f.default_factory is not MISSING
                ],
            }
        return out

    # ── Evaluation ────────────────────────────────────────────────────────────

    @staticmethod
    def estimators() -> list:
        """
        Registered estimator names.

        §1.3 — this is the ONE method that touches ahrs/, and it imports it
        locally so a caller asking only about generation never loads it.
        """
        from .ahrs import EstimatorRegistry

        return list(EstimatorRegistry.names())

    @staticmethod
    def constraints() -> list:
        """
        The constraint names, in bit order, for labelling the flag array.

        Reflected off Violation.checked() rather than .names() of every member,
        so RATE — reserved but not evaluated in v1 (§6.2) — does NOT appear. A
        frontend offering a max_angular_rate slider that the checker silently
        ignores would be worse than not offering it.
        """
        from .sensors.constraints import Violation

        return list(Violation.names())

    # ── Vocabularies and bounds ───────────────────────────────────────────────

    @staticmethod
    def enumerations() -> dict:
        """
        The AUTHORED closed vocabularies — the ones that appear in a file and
        render as a dropdown.

        Tiers and Channels are deliberately absent. Neither is authored: a tier
        is chosen by the caller at check time, and a channel is structural
        (§8.2). Exposing them would invite a frontend to offer a choice that
        does not exist.
        """
        from .constants import enumerations

        return {
            "endpoint_conditions": list(enumerations.Endpoints.CONDITIONS),
            "enforce": list(enumerations.Enforcement.ACTIONS),
        }

    @staticmethod
    def field_ranges() -> dict:
        """
        Numeric bounds, for slider limits and inline validation.

        SCHEMA BOUNDS, NOT RUNTIME CHECKS. These answer "may an author declare
        this?" — they are what a __post_init__ tests at deserialization, and
        they are never consulted by ConstraintChecker or by any device. A
        frontend using them to validate on edit gives the author the same
        verdict the library will give on load, which is the point.

        The channel-keyed entries stay nested: a saturation of 16 is reasonable
        in g and absurd in rad/s, so the bound is per channel and flattening it
        would lose that.
        """
        from .constants import ranges

        return {
            "limits": {
                "max_velocity": list(ranges.LimitRanges.VELOCITY),
                "max_acceleration": list(ranges.LimitRanges.ACCELERATION),
                "max_lateral_acceleration": list(ranges.LimitRanges.LATERAL),
                "max_jerk": list(ranges.LimitRanges.JERK),
                "max_angular_rate": list(ranges.LimitRanges.ANGULAR_RATE),
            },
            "zone": {
                "extent": list(ranges.ZoneRanges.EXTENT),
                "coordinate": list(ranges.ZoneRanges.COORDINATE),
            },
            "anchor_position": {
                "latitude": list(ranges.AnchorRanges.LATITUDE),
                "longitude": list(ranges.AnchorRanges.LONGITUDE),
                "altitude": list(ranges.AnchorRanges.ALTITUDE),
            },
            "timeline": {
                "duration": list(ranges.TimelineRanges.DURATION),
                "keyframe_count": list(ranges.TimelineRanges.KEYFRAME_COUNT),
            },
            "sampling": {
                "frequency": list(ranges.SamplingRanges.FREQUENCY),
                "oversampling": list(ranges.SamplingRanges.OVERSAMPLING),
                "decimation": list(ranges.SamplingRanges.RATE_DIVISOR),
                "filter_order": list(ranges.SamplingRanges.FILTER_ORDER),
            },
            "sensor": {
                "saturation": {k: list(v) for k, v
                               in ranges.SensorRanges.SATURATION.items()},
                "bias": {k: list(v) for k, v
                         in ranges.SensorRanges.BIAS.items()},
                "hard_iron": list(ranges.SensorRanges.HARD_IRON),
                "soft_iron_element": list(ranges.SensorRanges.SOFT_IRON_ELEMENT),
            },
            "noise": {
                "density": {k: list(v) for k, v
                            in ranges.NoiseRanges.DENSITY.items()},
                "f_ref": list(ranges.NoiseRanges.F_REF),
                "f_low": list(ranges.NoiseRanges.F_LOW),
                "f_high": list(ranges.NoiseRanges.F_HIGH),
            },
        }

    @staticmethod
    def conventions() -> dict:
        """
        Frame, unit and representation conventions.

        Not in §4.10's list, but studio plots quaternions and vectors and cannot
        do so correctly without knowing the order, the sign rule and the body
        frame. These are the same values §4.8 echoes into output metadata — a
        frontend and a downstream consumer need exactly the same facts.
        """
        from .constants import conventions

        return {
            "frames": {
                "world": conventions.Frames.WORLD,
                "body": conventions.Frames.BODY,
                "body_axes": list(conventions.Frames.BODY_AXES),
                "handedness": conventions.Frames.HANDEDNESS,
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
            "channels": list(conventions.Channels.ALL),
        }

    # ── Versions ──────────────────────────────────────────────────────────────

    @staticmethod
    def schema_versions() -> dict:
        """
        Current file-format versions, so studio can refuse a file it cannot
        parse BEFORE attempting to (§4.5).

        Keyed by SchemaKeys, whose strings are part of the studio/library
        contract — renaming one breaks a frontend even though no file format
        moved.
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
        Installed versions of emendo and its numerical dependencies, for §13.4's
        reproducibility record.

        DEGRADES, DOES NOT RAISE. importlib.metadata raises for a package with
        no dist-info — which is the normal state when running from a source tree
        that was never pip-installed. A frontend calling this to display a
        version bar should not crash over that, so an unresolvable package
        reports "unknown" and the rest still answer.

        Read at RUNTIME, not stored in constants/. pyproject.toml declares the
        dependencies and this asks what is actually loaded; a hardcoded copy
        would be a second source of truth that goes stale on the first upgrade.
        """
        from importlib.metadata import PackageNotFoundError, version

        out = {}
        for package in ("emendo", "numpy", "scipy", "pygeomag"):
            try:
                out[package] = version(package)
            except PackageNotFoundError:
                out[package] = "unknown"
        return out

    # ── Everything ────────────────────────────────────────────────────────────

    @staticmethod
    def describe() -> dict:
        """
        Every capability in one call.

        What studio fetches on startup. Note this DOES load both halves, since
        estimators() touches ahrs/ — the per-method imports keep the granular
        calls cheap, and a caller wanting everything has already opted in.
        """
        return {
            "selectors": Capabilities.selectors(),
            "noise_kinds": Capabilities.noise_kinds(),
            "sensor_fields": Capabilities.sensor_fields(),
            "estimators": Capabilities.estimators(),
            "constraints": Capabilities.constraints(),
            "enumerations": Capabilities.enumerations(),
            "field_ranges": Capabilities.field_ranges(),
            "conventions": Capabilities.conventions(),
            "schema_versions": Capabilities.schema_versions(),
            "library_versions": Capabilities.library_versions(),
        }