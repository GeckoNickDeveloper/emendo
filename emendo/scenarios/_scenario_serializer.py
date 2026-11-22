"""
scenario.json <-> Scenario.

THE SERIALIZER TRANSLATES SHAPE, NOT MEANING. Every range, vocabulary and
cross-field rule is already enforced by a __post_init__ somewhere below, and
re-checking here would be a second source of truth (§2.7). What this file owns:
the schema version, the JSON layout, and building float64 arrays.

CONSEQUENCE: a malformed file surfaces as a ConfigurationError raised from deep
inside a dataclass, naming a field but not a file. from_dict therefore wraps and
re-raises with the source, so the author learns WHICH file and WHICH key rather
than only what was wrong with the value.

NO NAME TRANSLATION. Every dataclass field matches its file key exactly,
including the nested endpoint_conditions pair (§4.5). That is deliberate: a
field named differently from its key leaves this file as the only place the two
are reconciled, and nobody reads a serializer to learn a format.
"""

# Imports
import numpy as np

from ..constants import schema
from ..errors import ConfigurationError, EmendoError, located
from ..sensors.constraints import Limits, Zone
from ..sensors.generators import (
    AuthoredData, Dipole, EndpointConditions, GeneratorConfig, Rest, Timeline,
)
from ._scenario import Scenario

# Implementation
class ScenarioSerializer:
    """All static: the serializer has no state, only a format."""

    # ── Reading ───────────────────────────────────────────────────────────────

    @staticmethod
    def from_dict(data: dict, source: str = "<dict>") -> Scenario:
        """
        Build a Scenario from parsed JSON.

        `source` is carried only for error messages. It is not stored on the
        Scenario: a scenario loaded from a file and the same scenario built in
        studio are the same scenario, and recording a path would make them
        differ.
        """
        try:
            return ScenarioSerializer._build(data)
        except EmendoError as error:
            raise ConfigurationError(f"{source}: {error}",
                                     loc = getattr(error, "loc", None)) from error
        except (KeyError, TypeError, ValueError) as error:
            raise ConfigurationError(
                f"{source}: malformed scenario — {error}"
            ) from error

    @staticmethod
    def _build(data: dict) -> Scenario:
        config = data["config"]
        authored = config["authored"]

        return Scenario(
            schema_version = data["schema_version"],
            name = data["name"],
            description = data.get("description", ""),
            version = data.get("version", ""),
            derived_from = data.get("derived_from", ""),
            config = GeneratorConfig(
                authored = ScenarioSerializer._authored(authored),
                kinematic = config["kinematic"],
                attitude = config["attitude"],
                magnetic = config["magnetic"],
                spline_order = int(config["spline_order"]),
                endpoints = ScenarioSerializer._endpoints(config),
            ),
            limits = ScenarioSerializer._limits(data.get("limits", {})),
        )

    @staticmethod
    def _authored(authored: dict) -> AuthoredData:
        """config.authored, built inside its own place in the document, for
        `loc`."""
        with located("config", "authored"):
            return AuthoredData(
                anchor = tuple(float(v) for v in authored["anchor"]),
                date = float(authored["date"]),
                # value_shape is supplied HERE, not read from the file (§4.4).
                # The format already fixes it — a position timeline is (3,) —
                # so asking an author to declare it would be asking them to
                # write down something they cannot vary.
                position = ScenarioSerializer._timeline(authored["position"]),
                attitude = ScenarioSerializer._timeline(authored["attitude"]),
                hard_iron = (
                    None if authored.get("hard_iron") is None
                    else ScenarioSerializer._timeline(authored["hard_iron"])
                ),
                dipoles = ScenarioSerializer._dipoles(authored.get("dipoles")),
                rest = ScenarioSerializer._rest(authored.get("rest")),
            )

    @staticmethod
    def _rest(block) -> Rest:
        """Absent or null is no rest; each of before and after defaults to 0.
        Any other key is a typo."""
        if block is None:
            return Rest()
        unknown = set(block) - {"before", "after"}
        if unknown:
            raise ConfigurationError(
                f"rest takes 'before' and 'after'; got {sorted(unknown)}"
            )
        return Rest(before = float(block.get("before", 0.0)),
                    after = float(block.get("after", 0.0)))

    @staticmethod
    def _dipoles(blocks) -> tuple[Dipole, ...]:
        """
        Absent, null and [] all mean no dipoles. Each block is exactly
        {centre, heading, dip, diameter, length, intensity, enabled}; an extra
        key is a typo, not a comment. Angles stay in degrees, as authored.
        """
        if blocks is None:
            return ()
        if not isinstance(blocks, list):
            raise ConfigurationError("dipoles must be a list of dipole blocks",
                                     loc = ("dipoles",))
        expected = {"centre", "heading", "dip", "diameter", "length",
                    "intensity", "enabled"}
        dipoles = []
        for index, block in enumerate(blocks):
            if set(block) != expected:
                raise ConfigurationError(
                    f"dipole {index} takes {sorted(expected)}; got {sorted(block)}",
                    loc = ("dipoles", index)
                )
            with located("dipoles", index):
                dipoles.append(Dipole(
                    centre = np.asarray(block["centre"], dtype = np.float64),
                    heading = float(block["heading"]),
                    dip = float(block["dip"]),
                    diameter = float(block["diameter"]),
                    length = float(block["length"]),
                    intensity = float(block["intensity"]),
                    enabled = block["enabled"],
                ))
        return tuple(dipoles)

    @staticmethod
    def _timeline(block: dict) -> Timeline:
        """
        EXPLICIT float64, not whatever json produced. json gives Python floats
        and ints indiscriminately — a keyframe written as `0` arrives as an int
        — and authored_hash digests raw bytes, so an int64 column would hash
        differently from a float64 one holding the same values.
        """
        return Timeline(
            t = np.asarray(block["t"], dtype = np.float64),
            values = np.asarray(block["values"], dtype = np.float64),
            value_shape = (3,),
        )

    @staticmethod
    def _endpoints(config: dict) -> EndpointConditions:
        """
        Nested, matching the file exactly (§4.2). Absent means the default pair,
        which is clamped at both ends — the common case, and the only one v1
        supports.
        """
        block = config.get("endpoint_conditions", {})
        return EndpointConditions(
            start = block.get("start", "clamped"),
            end = block.get("end", "clamped"),
        )

    @staticmethod
    def _limits(block: dict) -> Limits:
        """
        EVERY THRESHOLD IS OPTIONAL. A scenario constraining only volume
        declares only zone. Requiring all six would force an author to invent
        numbers they do not care about, and an invented number produces a
        verdict nobody meant.
        """
        zone = block.get("zone")
        return Limits(
            max_velocity = block.get("max_velocity"),
            max_acceleration = block.get("max_acceleration"),
            max_lateral_acceleration = block.get("max_lateral_acceleration"),
            max_jerk = block.get("max_jerk"),
            max_angular_rate = block.get("max_angular_rate"),
            zone = None if zone is None else Zone(
                x = tuple(float(v) for v in zone["x"]),
                y = tuple(float(v) for v in zone["y"]),
                z = tuple(float(v) for v in zone["z"]),
            ),
            enforce = block.get("enforce", "warn"),
        )

    # ── Writing ───────────────────────────────────────────────────────────────

    @staticmethod
    def to_dict(scenario: Scenario) -> dict:
        """
        Scenario -> a dict json.dump can write.

        THE HASH IS WRITTEN, NOT READ. authored_hash appears in the output for
        provenance (§4.7) and is IGNORED on the way back in — it is derived from
        the arrays, so a file whose hash disagrees with its own keyframes has a
        corrupted hash, not corrupted keyframes. Verifying it here would make
        the serializer the arbiter of which of the two to believe.

        UNSET LIMITS ARE OMITTED, not written as null. A written null looks like
        a deliberate "no limit" while an absent key is simply undeclared; they
        mean the same thing to the reader, but the file reads better without
        five nulls in it.
        """
        authored = scenario.config.authored
        limits = scenario.limits

        block = {
            "schema_version": scenario.schema_version,
            "name": scenario.name,
            "description": scenario.description,
            "version": scenario.version,
            "derived_from": scenario.derived_from,
            "authored_hash": authored.authored_hash,
            "config": {
                "authored": {
                    "anchor": list(authored.anchor),
                    "date": authored.date,
                    "position": ScenarioSerializer._timeline_dict(authored.position),
                    "attitude": ScenarioSerializer._timeline_dict(authored.attitude),
                },
                "kinematic": scenario.config.kinematic,
                "attitude": scenario.config.attitude,
                "magnetic": scenario.config.magnetic,
                "spline_order": scenario.config.spline_order,
                "endpoint_conditions": {
                    "start": scenario.config.endpoints.start,
                    "end": scenario.config.endpoints.end,
                },
            },
            "limits": {"enforce": limits.enforce},
        }

        for key in ("max_velocity", "max_acceleration",
                    "max_lateral_acceleration", "max_jerk", "max_angular_rate"):
            value = getattr(limits, key)
            if value is not None:
                block["limits"][key] = float(value)

        if limits.zone is not None:
            block["limits"]["zone"] = {
                "x": list(limits.zone.x),
                "y": list(limits.zone.y),
                "z": list(limits.zone.z),
            }

        if authored.hard_iron is not None:
            block["config"]["authored"]["hard_iron"] = \
                ScenarioSerializer._timeline_dict(authored.hard_iron)
        
        if authored.rest.declared:
            block["config"]["authored"]["rest"] = {
                "before": float(authored.rest.before),
                "after": float(authored.rest.after),
            }

        if authored.dipoles:
            block["config"]["authored"]["dipoles"] = [
                {"centre": dipole.centre.tolist(),
                 "heading": float(dipole.heading),
                 "dip": float(dipole.dip),
                 "diameter": float(dipole.diameter),
                 "length": float(dipole.length),
                 "intensity": float(dipole.intensity),
                 "enabled": bool(dipole.enabled)}
                for dipole in authored.dipoles
            ]

        return block

    @staticmethod
    def _timeline_dict(timeline: Timeline) -> dict:
        """
        value_shape is NOT written (§4.4) — the format fixes it, so writing it
        would invite an author to edit it into disagreement with the values.
        """
        return {
            "t": timeline.t.tolist(),
            "values": timeline.values.tolist(),
        }