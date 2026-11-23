"""
The reflection surface (§4.10) — what emendo-studio reads to build its editors.

WHAT STUDIO NEEDS AND WHY IT CANNOT HARDCODE IT. studio is developed in a
separate repository and vendored into the wheel as a built bundle, so a
hardcoded vocabulary is correct on the day it is written and silently wrong the
day a seventh noise kind lands. Nothing catches that: emendo's tests do not know
studio exists, studio's tests run against its own copy, and the documents studio
produces stay valid — the seventh kind is simply never offered. Reflection is
what makes the reconciliation automatic rather than manual.

FIVE CALLS, THREE JOBS:

    noises()                the kind vocabulary
    generators()            the three selector vocabularies
    described() / describe(name)
                            one descriptor per dataclass, mirroring the type
                            graph that scenario.json and profile.json encode
    conventions()           how to read the arrays studio plots
    schema_versions()       what studio can parse

ONE DESCRIPTOR PER CLASS, NOT ONE TREE PER DOCUMENT. `describe("Scenario")`
reports that `config` holds a GeneratorConfig and stops there — a REF, not an
expansion. studio fetches each class separately and assembles the graph itself.
That is one round trip per class at startup, against sending NoiseConfig three
times inside three sensor configs and leaving studio three copies to keep
consistent.

STUDIO OWNS STRUCTURE; THIS OWNS VOCABULARY AND BOUNDS. There is no document
tree here, no widget layout and no form ordering. studio knows what a scenario
editor looks like. What it cannot know is which kinds exist, what a field is
bounded by, and which columns a selector reads.

TWO SOURCES, ONE AUTHORITY. Which fields exist is DOMAIN truth, reflected from
the dataclasses, and cannot drift. How to render one — widget type, unit, bound,
prose — is PRESENTATION and lives in _FIELDS below, because a unit string in
_magnetometer_config.py would put a frontend's concern in a domain class. The
gap between them is caught mechanically: _describe raises for a field with no
entry, so an unrenderable field stops the build rather than vanishing from a
form.

A ONE-WAY MIRROR (§2.1). Nothing internal imports this. `cli/` and `studio/` are
exempt — both are frontends whose job is serving the surface outward, and a
frontend sits outside the dependency graph this file describes.

IMPORTS ARE DEFERRED into the methods, so §1.3's two halves stay independently
loadable.

NOT HERE, DELIBERATELY: the estimator list. §3.4 puts the estimator in neither
file — it is chosen at evaluate time — so studio, which authors those two files,
has no use for it. Dropping it also means this module never loads ahrs/.
"""

# Imports
import re
import typing
from dataclasses import MISSING, fields
from importlib import metadata

# Implementation
#: The closed widget vocabulary. studio's switch over `type` is exhaustive
#: against this, so a field whose type is not one of these cannot be rendered —
#: which is why _FIELDS declares it rather than letting an annotation leak
#: through. `np.ndarray | None` says nothing about whether a 3-slider triple or
#: a 3x3 grid is wanted.
TYPES = ("float", "int", "bool", "string", "enum", "vector", "matrix",
         "timeline", "ref", "ref_list")



# A requirement gated on an extra: `flask>=3.1; extra == "studio"`.
_EXTRA_MARKER = re.compile(r";.*\bextra\s*==")

# The distribution name at the head of a PEP 508 requirement string.
_REQUIREMENT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def _requirement_name(requirement: str) -> str:
    return _REQUIREMENT_NAME.match(requirement).group(0)


class Capabilities:
    """All static. A namespace over registries and dataclasses, holding no state."""

    # ── Which classes are described ───────────────────────────────────────────
    #
    # The ref registry. A field whose annotation names one of these is reported
    # as {"type": "ref", "target": <name>} rather than being classified as a
    # scalar — which is what lets studio walk the graph instead of receiving one
    # enormous nested tree.
    #
    # The three sensor configs are listed SEPARATELY despite accelerometer and
    # gyroscope differing only in channel. Repetitive, and deliberately so: the
    # day one of them gains a field the other lacks, nothing has to be
    # restructured.

    @staticmethod
    def _registry() -> dict:
        from .sensors import (
            AccelerometerConfig, GyroscopeConfig, IMUConfig,
            MagnetometerConfig, SamplingConfig,
        )
        from .sensors.constraints import Limits, Zone
        from .sensors.generators import (
            AuthoredData, Dipole, EndpointConditions, GeneratorConfig, Rest,
            Timeline,
        )
        from .sensors.noises import (
            BlueNoiseConfig, BrownNoiseConfig, NoiseConfig, PinkNoiseConfig,
            SilentNoiseConfig, VioletNoiseConfig, WhiteNoiseConfig,
        )
        from .profiles import Profile
        from .scenarios import Scenario

        return {
            # Scenario side
            "Scenario": Scenario,
            "GeneratorConfig": GeneratorConfig,
            "AuthoredData": AuthoredData,
            "Timeline": Timeline,
            "Dipole": Dipole,
            "Rest": Rest,
            "EndpointConditions": EndpointConditions,
            "Limits": Limits,
            "Zone": Zone,

            # Profile side
            "Profile": Profile,
            "IMUConfig": IMUConfig,
            "SamplingConfig": SamplingConfig,
            "AccelerometerConfig": AccelerometerConfig,
            "GyroscopeConfig": GyroscopeConfig,
            "MagnetometerConfig": MagnetometerConfig,

            # Noise — the base plus every kind, so a selector can fetch the
            # fields of whichever the author picks.
            "NoiseConfig": NoiseConfig,
            "SilentNoiseConfig": SilentNoiseConfig,
            "WhiteNoiseConfig": WhiteNoiseConfig,
            "PinkNoiseConfig": PinkNoiseConfig,
            "BrownNoiseConfig": BrownNoiseConfig,
            "BlueNoiseConfig": BlueNoiseConfig,
            "VioletNoiseConfig": VioletNoiseConfig,
        }

    # ── Presentation table ────────────────────────────────────────────────────
    #
    # PRESENTATION ONLY. The field LIST always comes from dataclasses.fields;
    # this supplies the four things reflection cannot — widget type, unit, bound
    # and array shape — plus the prose.
    #
    # `unit` and `range` may be sentinels resolved against a channel: "@channel"
    # takes the sensor's own unit, "@density"/"@saturation"/"@bias" index the
    # channel-keyed range tables. A saturation of 16 is reasonable in g and
    # absurd in rad/s, which is why those bounds are per channel and cannot be
    # flattened.

    _FIELDS = {
        # ── Provenance, shared by Scenario and Profile (§3.5) ─────────────────
        "schema_version": dict(
            type="int",
            description="File format version. The library reads only the "
                        "current layout and refuses anything else, newer or "
                        "older."),
        "name": dict(
            type="string",
            description="Short identifier, used in reports and output "
                        "metadata."),
        "description": dict(
            type="string",
            description="Free text. Not interpreted by the library."),
        "version": dict(
            type="string",
            description="Author's own version string. Independent of the "
                        "schema version."),
        "derived_from": dict(
            type="string",
            description="Name of the scenario this was adapted from, if any. "
                        "Provenance only."),

        # ── Scenario ──────────────────────────────────────────────────────────
        "config": dict(
            type="ref",
            description="How the authored data becomes a trajectory."),
        "limits": dict(
            type="ref",
            description="What would make this trajectory unacceptable. "
                        "Checked, never enforced during generation."),
        "authored": dict(
            type="ref",
            description="What the author wrote: keyframes, anchor and date."),
        "endpoints": dict(
            type="ref",
            description="Spline boundary conditions at the two ends."),
        "zone": dict(
            type="ref",
            description="Permitted volume, as an axis-aligned box."),

        "kinematic": dict(
            type="enum", options="kinematic",
            description="Which interpolant turns position keyframes into a "
                        "trajectory. Determines the permitted spline orders "
                        "and endpoint conditions."),
        "attitude": dict(
            type="enum", options="attitude",
            description="Which generator produces orientation. Determines "
                        "which attitude columns are read: velocity_aligned "
                        "derives heading and pitch from the trajectory and "
                        "uses roll only."),
        "magnetic": dict(
            type="enum", options="magnetic",
            description="Which model produces the magnetic field."),
        "spline_order": dict(
            type="int",
            description="Degree of the position spline. Permitted values "
                        "depend on the chosen kinematic generator, and a "
                        "degree-k spline needs at least k+1 keyframes."),

        "anchor": dict(
            type="vector", shape=(3,), unit="deg, deg, m",
            description="Latitude, longitude and altitude. Fixes gravity and "
                        "the magnetic field for the whole scenario — both are "
                        "evaluated once, here, not along the trajectory."),
        "date": dict(
            type="float", unit="decimal year", range="@epoch",
            description="When the scenario takes place. Bounded by the "
                        "installed World Magnetic Model's epoch, not by a "
                        "range emendo chooses."),
        "position": dict(
            type="ref",
            description="Position keyframes, ENU metres."),

        "t": dict(
            type="timeline", unit="s",
            description="Keyframe times, strictly increasing and starting at "
                        "zero. Position and attitude may differ in density but "
                        "must end at the same time."),
        "values": dict(
            type="timeline",
            description="Keyframe values, one row per time."),
        "value_shape": dict(
            type="vector", shape=(1,),
            description="Expected trailing shape of each value. Supplied by "
                        "the serializer, not authored."),

        "start": dict(
            type="enum", options="endpoint_conditions",
            description="Boundary condition at t=0. 'clamped' starts the body "
                        "at rest."),
        "end": dict(
            type="enum", options="endpoint_conditions",
            description="Boundary condition at the final keyframe."),

        # ── Limits ────────────────────────────────────────────────────────────
        "max_velocity": dict(
            type="float", unit="m/s", range="VELOCITY",
            description="Speed above which the trajectory is flagged. Omit to "
                        "leave speed unconstrained."),
        "max_acceleration": dict(
            type="float", unit="m/s^2", range="ACCELERATION",
            description="Kinematic acceleration magnitude. A value below one g "
                        "is reported as degenerate, since a body in free fall "
                        "already exceeds it."),
        "max_lateral_acceleration": dict(
            type="float", unit="m/s^2", range="LATERAL",
            description="Acceleration perpendicular to velocity. Reported as "
                        "zero while the body is effectively at rest, where the "
                        "quantity is undefined."),
        "max_jerk": dict(
            type="float", unit="m/s^3", range="JERK",
            description="Rate of change of acceleration. Piecewise constant "
                        "under a cubic spline, continuous under a quintic."),
        "max_angular_rate": dict(
            type="float", unit="rad/s", range="ANGULAR_RATE",
            description="Checked on samples, not exactly: angular rate comes "
                        "from the attitude generator, which exposes no "
                        "polynomial form. A spike between two samples goes "
                        "unseen, and its count, peak and spans depend on the "
                        "grid."),
        "enforce": dict(
            type="enum", options="enforce",
            description="What a violation means. 'warn' records it and "
                        "proceeds; 'reject' marks the run unusable. Neither "
                        "stops generation."),

        "x": dict(
            type="vector", shape=(2,), unit="m", range="COORDINATE",
            description="East bounds, as (minimum, maximum) relative to the "
                        "anchor."),
        "y": dict(
            type="vector", shape=(2,), unit="m", range="COORDINATE",
            description="North bounds."),
        "z": dict(
            type="vector", shape=(2,), unit="m", range="COORDINATE",
            description="Up bounds."),

        # ── Profile ───────────────────────────────────────────────────────────
        "sampling": dict(
            type="ref",
            description="Output rate and the fidelity of the device pipeline."),
        "accelerometer": dict(
            type="ref",
            description="Specific force sensor. Reads +1 g at rest, not zero."),
        "gyroscope": dict(
            type="ref",
            description="Angular rate sensor. Its bias dominates attitude "
                        "drift, because it integrates directly into heading."),
        "magnetometer": dict(
            type="ref",
            description="Magnetic field sensor."),

        "frequency": dict(
            type="float", unit="Hz", range="FREQUENCY",
            description="Output sample rate."),
        "oversampling": dict(
            type="int", range="OVERSAMPLING",
            description="Internal rate multiplier. The pipeline runs at "
                        "frequency x oversampling and decimates at the end, so "
                        "raising this genuinely reduces quantisation noise, as "
                        "it does in hardware."),
        "aliasing": dict(
            type="bool",
            description="True SKIPS the anti-alias filter, letting aliasing "
                        "happen. Note the polarity: this is something to opt "
                        "into, normally to study an instrument with a poor "
                        "decimation filter."),
        "filter_order": dict(
            type="int", range="FILTER_ORDER",
            description="Butterworth order for the anti-alias filter. A "
                        "second-order filter leaves roughly a quarter of the "
                        "out-of-band noise power folding back; order 4 leaves "
                        "about a tenth."),

        "noise": dict(
            type="ref",
            description="The channel's noise process. Exactly one of noise "
                        "and noises is set — a noiseless channel declares the "
                        "'silent' kind, which is a different claim from "
                        "leaving it unspecified."),
        "noises": dict(
            type="ref_list",
            description="A compound noise: at least two processes whose "
                        "realizations add (pink plus white, say). Exactly one "
                        "of noise and noises is set; 'silent' cannot be a "
                        "component."),
        "saturation": dict(
            type="float", unit="@channel", range="@saturation",
            description="Symmetric clipping limit. Samples beyond it are "
                        "clipped and counted per axis."),
        "decimation": dict(
            type="int", range="RATE_DIVISOR",
            description="This sensor's own rate divider, on top of "
                        "oversampling. Sensors may differ, so the three "
                        "channels can land on three different grids."),
        "quantisation_bits": dict(
            type="int", unit="bits",
            description="Converter resolution. Omit for an unquantised "
                        "channel; a value here requires a range to quantise "
                        "over, which defaults to the saturation limit."),
        "quantisation_full_scale": dict(
            type="float", unit="@channel", range="@saturation",
            description="Converter range, if it differs from the saturation "
                        "limit — as when an analog front end clips before the "
                        "converter does. May exceed saturation, never fall "
                        "below it."),
        "bias": dict(
            type="vector", shape=(3,), unit="@channel", range="@bias",
            description="Constant per-axis offset."),
        "bias_drift": dict(
            type="vector", shape=(3,), unit="rad/s^2", range="GYRO_BIAS_DRIFT",
            description="Deterministic per-axis drift of the bias from the "
                        "start of the run: bias + bias_drift * t."),
        "bias_limit": dict(
            type="float", unit="rad/s", range="GYRO_BIAS_LIMIT",
            description="Per-axis ceiling on the drifting bias's magnitude. "
                        "Requires bias_drift, and may not be below the "
                        "constant bias."),
        "rest": dict(
            type="ref",
            description="Seconds held still at the first pose (before) and at "
                        "the last (after), outside the timelines. Needs "
                        "generators that support a rest."),
        "before": dict(
            type="float", unit="s", range="REST",
            description="Rest before the motion; 0 for none."),
        "after": dict(
            type="float", unit="s", range="REST",
            description="Rest after the motion; 0 for none."),
        "dipoles": dict(
            type="ref_list",
            description="World magnetic disturbances: at most "
                        "DipoleRanges.MAX_COUNT dipoles whose enabled members "
                        "add to the anchor field at every position."),
        "centre": dict(
            type="vector", shape=(3,), unit="m", range="COORDINATE",
            description="The cylinder's centre as an ENU point. Both faces' "
                        "centres must lie within the same bounds."),
        "heading": dict(
            type="float", unit="deg", range="HEADING",
            description="Direction of the axis from the south face to the "
                        "north face, clockwise from north, as a compass "
                        "needle. 360 is 0."),
        "dip": dict(
            type="float", unit="deg", range="DIP",
            description="The axis's angle below the horizontal, as magnetic "
                        "dip: positive points the north face down."),
        "diameter": dict(
            type="float", unit="m", range="DIAMETER",
            description="The cylinder's diameter."),
        "length": dict(
            type="float", unit="m", range="LENGTH",
            description="The cylinder's length, face to face, along its axis."),
        "intensity": dict(
            type="float", unit="uT", range="INTENSITY",
            description="The field at the cylinder's centre, above 0. Also "
                        "the most the dipole adds anywhere: its field is "
                        "capped there. Small neodymium magnets read 1e5 to "
                        "1e6 uT."),
        "enabled": dict(
            type="bool",
            description="Whether the dipole adds to the field, for the whole "
                        "run."),
        "hard_iron": dict(
            type="ref",
            description="Optional hard-iron keyframes: a body-frame offset in "
                        "uT from a magnetised object near the sensor, linear "
                        "between keyframes. Same time rules as position and "
                        "attitude; values bounded by TimelineRanges.HARD_IRON."),
        "soft_iron": dict(
            type="matrix", shape=(3, 3), range="SOFT_IRON_ELEMENT",
            description="Multiplicative distortion from ferrous material "
                        "redirecting the ambient field. Applied before hard "
                        "iron, matching the physics."),

        # ── Noise kinds ───────────────────────────────────────────────────────
        "density": dict(
            type="float", unit="@density", range="@density",
            description="Amplitude spectral density at the reference "
                        "frequency, per root hertz. Not a per-realization "
                        "standard deviation: a density is independent of "
                        "sample rate and record length, which is what makes a "
                        "profile portable."),
        "f_ref": dict(
            type="float", unit="Hz", range="F_REF",
            description="Frequency at which the density is quoted. Must sit "
                        "below the oversampled Nyquist."),
        "f_low": dict(
            type="float", unit="Hz", range="F_LOW",
            description="Plateau corner. Below it the density stops rising and "
                        "holds flat, which is what stops a falling spectrum "
                        "diverging at DC. Must sit below the reference "
                        "frequency."),
        "f_high": dict(
            type="float", unit="Hz", range="F_HIGH",
            description="Rolloff corner. Above it a rising density stops "
                        "rising. Must sit above the reference frequency."),
    }

    # ── Vocabularies ──────────────────────────────────────────────────────────

    @staticmethod
    def noises() -> dict:
        """
        Every registered noise kind, mapped to the type that describes it.

        A kind string is what profile.json carries; a class name is what
        describe() takes. Without this map studio would have to encode the
        convention that "pink" becomes "PinkNoiseConfig" — a naming rule living
        in a different repository, which is the kind of implicit coupling this
        module exists to remove.

        THE FIELDS ARE NOT HERE. A selector needs the kinds; the inputs
        underneath a chosen one come from describe(<class>, <channel>). Keeping
        them apart avoids a second route to the same descriptors — one that
        would need its own channel argument to resolve density's bound.

        Insertion order, not sorted: silent, then white, then increasingly
        coloured. That is the order an author choosing a process would expect;
        alphabetical would lead with blue.
        """
        from .sensors.noises import NoiseRegistry

        return {
            kind: NoiseRegistry.config_class(kind).__name__
            for kind in NoiseRegistry.kinds()
        }

    @staticmethod
    def generators() -> dict:
        """
        The three selector vocabularies, each with what the selection implies.

        Per-selector rather than flat, because four things in a scenario depend
        on which generator is chosen (§5.3) and studio must repopulate them when
        the selection changes:

          - permitted spline orders
          - permitted endpoint conditions
          - the minimum keyframe count, which follows from both
          - which attitude columns are actually read

        A global list would offer order 5 for a generator that only does cubic,
        and would leave studio guessing that velocity_aligned ignores pitch and
        yaw.
        """
        from .sensors.generators import GeneratorRegistry

        return {
            "kinematic": {
                name: {
                    "spline_orders": list(
                        GeneratorRegistry.supported_orders(name)),
                    "endpoint_conditions": list(
                        GeneratorRegistry.supported_endpoints(name)),
                    "minimum_keyframes": {
                        order: GeneratorRegistry.kinematic_class(
                            name).minimum_keyframes(order)
                        for order in GeneratorRegistry.supported_orders(name)
                    },
                    "supports_rest": GeneratorRegistry.kinematic_class(
                        name).SUPPORTS_REST,
                }
                for name in GeneratorRegistry.kinematic_selectors()
            },
            "attitude": {
                name: {
                    "authored_columns": list(
                        GeneratorRegistry.attitude_class(
                            name).AUTHORED_COLUMNS),
                    "requires_kinematic": GeneratorRegistry.attitude_class(
                        name).REQUIRES_KINEMATIC,
                    "supports_rest": GeneratorRegistry.attitude_class(
                        name).SUPPORTS_REST,
                }
                for name in GeneratorRegistry.attitude_selectors()
            },
            "magnetic": list(GeneratorRegistry.magnetic_selectors()),
        }

    # ── Type descriptors ──────────────────────────────────────────────────────

    @staticmethod
    def described() -> list:
        """Every class describe() accepts. studio fetches each once at startup."""
        return sorted(Capabilities._registry())

    @staticmethod
    def describe(name: str, channel: str | None = None) -> dict:
        """
        One class, as a list of field descriptors.

        REFS ARE NOT EXPANDED. A field holding another described class reports
        {"type": "ref", "target": "..."} and stops. studio fetches that class
        separately and assembles the graph — which is why NoiseConfig is sent
        once rather than three times inside three sensor configs.

        CHANNEL resolves the bounds that depend on it. A sensor config knows its
        own channel, so describe("AccelerometerConfig") needs no argument. A
        NOISE config does not — a density of 1e-3 is unremarkable for an
        accelerometer and absurd for a gyroscope — so:

            describe("WhiteNoiseConfig")              range null, flag set
            describe("WhiteNoiseConfig", "gyroscope") range filled

        The unresolved form is for a kind picker not yet placed on a sensor.
        Reporting an arbitrary range instead would be a lie studio could not
        detect.
        """
        registry = Capabilities._registry()
        try:
            target = registry[name]
        except KeyError:
            raise KeyError(
                f"unknown type {name!r}. Described: {Capabilities.described()}"
            ) from None

        channel = channel or getattr(target, "CHANNEL", None) or None
        return {
            "name": name,
            "fields": Capabilities._describe(target, channel, registry),
        }

    @staticmethod
    def _describe(target, channel: str | None, registry: dict) -> list:
        """
        Reflect one dataclass.

        THE FIELD LIST IS AUTHORITATIVE and comes from dataclasses.fields;
        _FIELDS supplies only presentation. A field with no entry RAISES rather
        than being skipped — a silently unrenderable field is a form studio
        draws wrong without noticing.

        ClassVars are excluded automatically, which is why CHANNEL cannot leak
        into a form: a subclass IS its channel, and offering it as an input
        would let an author declare an accelerometer claiming to be a gyroscope.
        """
        hints = typing.get_type_hints(target)
        out = []

        for field in fields(target):
            if field.name not in Capabilities._FIELDS:
                raise KeyError(
                    f"{target.__name__}.{field.name} has no entry in "
                    f"Capabilities._FIELDS; studio cannot render it."
                )

            spec = Capabilities._FIELDS[field.name]
            optional = (field.default is not MISSING
                        or field.default_factory is not MISSING)

            descriptor = {
                "name": field.name,
                "label": field.name.replace("_", " ").capitalize(),
                "description": spec["description"],
                "type": spec["type"],
                "required": not optional,
                "unit": Capabilities._unit(spec.get("unit"), channel),
                "range": Capabilities._range(spec.get("range"), channel),
                "shape": list(spec["shape"]) if spec.get("shape") else None,
                "options": Capabilities._options(spec.get("options")),
                "target": None,
                "channel_dependent": str(
                    spec.get("unit", "") or "").startswith("@")
                    or str(spec.get("range", "") or "").startswith("@"),
            }

            if spec["type"] in ("ref", "ref_list"):
                descriptor["target"] = Capabilities._target(
                    hints.get(field.name), registry)

            out.append(descriptor)

        return out

    @staticmethod
    def _target(annotation, registry: dict) -> str | None:
        """
        Which described class a ref points at.

        Strips Optional and one container level (tuple[X, ...] for a
        ref_list), then matches against the registry by identity. An
        annotation naming an undescribed class returns None rather than
        guessing — studio then knows the field exists and that it has nothing
        to fetch.
        """
        candidates = []
        for candidate in typing.get_args(annotation) or (annotation,):
            candidates += [candidate, *typing.get_args(candidate)]
        for candidate in candidates:
            for name, described in registry.items():
                if candidate is described:
                    return name
        return None

    # ── Resolution helpers ────────────────────────────────────────────────────

    @staticmethod
    def _unit(key, channel):
        from .constants import conventions

        if not key:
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
    def _range(key, channel):
        """
        Resolve a bound. Returns None for a channel-dependent bound with no
        channel — the unresolved form, flagged on the descriptor so studio knows
        why rather than treating it as unbounded.
        """
        from .constants import physical, ranges

        if not key:
            return None
        if key == "@epoch":
            return list(physical.Magnetic.EPOCH_WINDOW)
        if key.startswith("@"):
            if channel is None:
                return None
            table = {"@density": ranges.NoiseRanges.DENSITY,
                     "@saturation": ranges.SensorRanges.SATURATION,
                     "@bias": ranges.SensorRanges.BIAS}[key]
            bound = table.get(channel)
            return list(bound) if bound else None

        for namespace in (ranges.LimitRanges, ranges.ZoneRanges,
                          ranges.DipoleRanges,
                          ranges.AnchorRanges, ranges.TimelineRanges,
                          ranges.SamplingRanges, ranges.SensorRanges,
                          ranges.NoiseRanges):
            if hasattr(namespace, key):
                return list(getattr(namespace, key))
        return None

    @staticmethod
    def _options(key):
        """Vocabulary for an enum, from whatever resolves it (§5.3)."""
        if not key:
            return None

        from .constants import enumerations
        from .sensors.generators import GeneratorRegistry

        if key == "kinematic":
            return list(GeneratorRegistry.kinematic_selectors())
        if key == "attitude":
            return list(GeneratorRegistry.attitude_selectors())
        if key == "magnetic":
            return list(GeneratorRegistry.magnetic_selectors())
        if key == "endpoint_conditions":
            return list(enumerations.Endpoints.CONDITIONS)
        if key == "enforce":
            return list(enumerations.Enforcement.ACTIONS)
        return None

    # ── Reading the output ────────────────────────────────────────────────────

    @staticmethod
    def conventions() -> dict:
        """
        Frame, unit and representation conventions.

        studio plots quaternions and vectors and cannot do so correctly without
        the order, the sign rule and the body frame — and an aerospace reader
        assuming FRD instead of FLU reads every gyro sign backwards while the
        magnitudes stay plausible. These are the same values output metadata
        carries, because a frontend and a downstream consumer need identical
        facts.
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
            "channels": list(conventions.Channels.ALL),
        }

    @staticmethod
    def schema_versions() -> dict:
        """
        Current file-format versions, so studio refuses a file it cannot parse
        before attempting to.

        Keyed by SchemaKeys, whose strings are part of the studio contract —
        renaming one breaks a frontend even though no format moved.
        """
        from .constants import schema

        return {
            schema.SchemaKeys.SCENARIO: schema.Schema.SCENARIO_CURRENT,
            schema.SchemaKeys.PROFILE: schema.Schema.PROFILE_CURRENT,
            schema.SchemaKeys.OUTPUT: schema.Schema.OUTPUT_CURRENT,
        }

    @staticmethod
    def bounds() -> dict:
        """
        The bounds no field descriptor carries, flat (ruling, v1.2.0): how
        many items a list may hold, and the hard-iron timeline's values.
        studio held them as literals; it reads them here instead.

        READ, NEVER COPIED, from the constants that enforce them. A bound that
        does not exist is None, so every list reports both ends.
        """
        from .constants import ranges

        low, high = ranges.TimelineRanges.HARD_IRON
        return {
            "count_min_noises": ranges.NoiseRanges.MIN_COMPONENTS,
            "count_max_noises": None,
            "count_min_dipoles": 0,
            "count_max_dipoles": ranges.DipoleRanges.MAX_COUNT,
            "range_min_hard_iron": float(low),
            "range_max_hard_iron": float(high),
        }

    @staticmethod
    def field_lines() -> dict:
        """
        The field-lines query (v1.2.0): reach's range in m, the choices for
        lines and sections, and a default for each. Read from FieldLineRanges.
        """
        from .constants import ranges

        lines = ranges.FieldLineRanges
        return {
            "reach": {"range": list(lines.REACH), "default": lines.DEFAULT_REACH},
            "lines": {"values": list(lines.LINES), "default": lines.DEFAULT_LINES},
            "sections": {"values": list(lines.SECTIONS),
                         "default": lines.DEFAULT_SECTIONS},
        }
        
    
    @staticmethod
    def library_versions() -> dict:
        """
        The installed versions of every core dependency, then emendo's own
        (§4.10, §13.5). Every output records them: numpy may change Generator
        bit-streams between feature releases and scipy its spline internals, so
        "same seed" means "same noise" only alongside these.

        DERIVED, NOT LISTED (§4.10's binding rule). The names are read from the
        installed distribution's own requirements — what pyproject.toml
        declares — so a dependency added there appears here without a second
        edit. Requirements gated on an extra (studio, dev, docs) are left out:
        none of them can change a run's numbers. A core requirement with some
        other marker (a Python version) stays in.

        NOT in describe_all(). /api/capabilities changes shape only by ruling
        (v1.2.0 added `bounds`), and studio has no use for this yet.
        """
        requirements = metadata.requires("emendo") or ()
        names = [_requirement_name(requirement) for requirement in requirements
                 if not _EXTRA_MARKER.search(requirement)]
        return {name: metadata.version(name) for name in (*names, "emendo")}

    # ── Everything ────────────────────────────────────────────────────────────

    @staticmethod
    def describe_all() -> dict:
        """
        The whole surface in one call, for a frontend that would rather pay once
        at startup than make a dozen round trips.

        The per-class calls remain the primary interface — this is a
        convenience over them, not a different answer.
        """
        return {
            "noises": Capabilities.noises(),
            "generators": Capabilities.generators(),
            "types": {name: Capabilities.describe(name)
                      for name in Capabilities.described()},
            "conventions": Capabilities.conventions(),
            "bounds": Capabilities.bounds(),
            "schema_versions": Capabilities.schema_versions(),
            "field_lines": Capabilities.field_lines(),
        }