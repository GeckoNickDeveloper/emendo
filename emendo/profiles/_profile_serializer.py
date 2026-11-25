"""
profile.json <-> Profile.

THE SERIALIZER KNOWS NO NOISE KINDS. It resolves `kind` through NoiseRegistry
and builds the config from reflected field names, so adding a seventh kind
requires no edit here at all. A per-kind branch would be the §5.3 mistake in a
new location: two places that must agree about which kinds exist, with nothing
enforcing it.

BOTH DIRECTIONS ARE CHECKED. Required fields must be present, and nothing extra
may be. The second matters more than it looks — with reflection alone, a typo
like "densty" reads as a MISSING density plus an unnoticed extra key, and the
resulting profile quietly does not do what the author wrote.

ONE NOISE OBJECT, OR A COMPOUND (C7). `noise` is one process; `noises` is a
list of at least two whose realizations add (white plus pink, say). Exactly one
of the two keys is present; SensorConfig enforces it, this only reads what is
there.
"""

# Imports
import numpy as np

from ..constants import conventions
from ..errors import ConfigurationError, EmendoError, located
from ..sensors import (
    AccelerometerConfig, GyroscopeConfig, IMUConfig, MagnetometerConfig,
    SamplingConfig,
)
from ..sensors.noises import NoiseConfig, NoiseRegistry
from ._profile import Profile

# Implementation
class ProfileSerializer:
    """All static: no state, only a format."""

    # ── Reading ───────────────────────────────────────────────────────────────

    @staticmethod
    def from_dict(data: dict, source: str = "<dict>") -> Profile:
        """
        Build a Profile from parsed JSON.

        `source` is carried only for error messages. A malformed file otherwise
        surfaces as a ConfigurationError from deep inside a dataclass, naming a
        field but not a file. The error's `loc` crosses over unchanged.
        """
        try:
            return ProfileSerializer._build(data)
        except EmendoError as error:
            raise ConfigurationError(f"{source}: {error}",
                                     loc = getattr(error, "loc", None)) from error
        except (KeyError, TypeError, ValueError) as error:
            raise ConfigurationError(
                f"{source}: malformed profile — {error}"
            ) from error

    @staticmethod
    def _build(data: dict) -> Profile:
        config = data["config"]
        sampling = config["sampling"]

        return Profile(
            schema_version = data["schema_version"],
            name = data["name"],
            description = data.get("description", ""),
            version = data.get("version", ""),
            config = IMUConfig(
                sampling = SamplingConfig(
                    frequency = float(sampling["frequency"]),
                    oversampling = int(sampling.get("oversampling", 1)),
                    aliasing = bool(sampling.get("aliasing", False)),
                    filter_order = int(sampling.get("filter_order", 4)),
                ),
                # Order matches IMUConfig's field order, which is §8.7's seed
                # spawn order. Reading them in a different order here would be
                # harmless, but writing them in a different order in to_dict
                # would not, so both stay aligned with the declaration.
                accelerometer = ProfileSerializer._accelerometer(
                    config["accelerometer"],
                ),
                gyroscope = ProfileSerializer._gyroscope(config["gyroscope"]),
                magnetometer = ProfileSerializer._magnetometer(
                    config["magnetometer"],
                ),
            ),
        )

    # ── Noise, without knowing any kinds ──────────────────────────────────────

    @staticmethod
    def _noise(block: dict, channel: str) -> NoiseConfig:
        """
        Resolve and build, entirely by reflection.

        NoiseRegistry.config_class maps the kind string to a class;
        required_fields reflects that class's fields off the dataclass. Neither
        this method nor anything else in this file names a single noise kind,
        which is what makes a new kind a zero-edit change here (§4.10, §5.3).

        THE EXTRA-KEY CHECK is not pedantry. With reflection alone a misspelled
        field is invisible — "densty" reads as a missing `density` plus an
        ignored key — and the profile silently measures something the author did
        not declare. Rejecting unknown keys turns that into a message naming the
        typo.
        """
        try:
            kind = block["kind"]
        except KeyError:
            raise ConfigurationError(
                f"{channel} noise block has no 'kind'; registered kinds are "
                f"{NoiseRegistry.kinds()}", loc = ("kind",)
            ) from None
        if kind not in NoiseRegistry.kinds():
            raise ConfigurationError(
                f"{channel} noise kind {kind!r} is not registered; registered "
                f"kinds are {NoiseRegistry.kinds()}", loc = ("kind",)
            )

        config_class = NoiseRegistry.config_class(kind)
        required = set(NoiseRegistry.required_fields(kind))
        supplied = set(block) - {"kind"}

        missing = required - supplied
        unknown = supplied - required

        # BOTH HALVES IN ONE MESSAGE. Reporting them separately would defeat the
        # point: a typo like "densty" produces a missing `density` AND an
        # unknown `densty`, and naming only the first tells an author a field is
        # absent while they are looking straight at it. Together they read as
        # the diagnosis they are.
        if missing or unknown:
            parts = []
            if missing:
                parts.append(f"missing {sorted(missing)}")
            if unknown:
                parts.append(f"unknown {sorted(unknown)}")
            raise ConfigurationError(
                f"{channel} noise kind {kind!r} takes {sorted(required)}; "
                + ", ".join(parts), loc = ()
            )

        return config_class(**{name: float(block[name]) for name in required})

    # ── Sensors ───────────────────────────────────────────────────────────────
    #
    # Three near-identical methods rather than one parameterized by channel.
    # They differ in which optional fields exist — bias for the inertial pair,
    # hard and soft iron for the magnetometer — and a single method would need a
    # branch on channel to express that, which is the per-kind mistake the noise
    # half above deliberately avoids. Here the classes genuinely differ.

    @staticmethod
    def _common(block: dict, channel: str) -> dict:
        """Fields every SensorConfig subclass shares. Each noise block is built
        inside its own place in the document, for `loc`."""
        noises = block.get("noises")
        if noises is not None and not isinstance(noises, list):
            raise ConfigurationError(
                f"{channel} 'noises' must be a list of noise blocks",
                loc = ("noises",)
            )
        noise = None
        if block.get("noise") is not None:
            with located("noise"):
                noise = ProfileSerializer._noise(block["noise"], channel)
        components = None
        if noises is not None:
            components = []
            for index, component in enumerate(noises):
                with located("noises", index):
                    components.append(ProfileSerializer._noise(component, channel))
            components = tuple(components)
        return {
            "noise": noise,
            "noises": components,
            "saturation": block.get("saturation"),
            "decimation": int(block.get("decimation", 1)),
            "quantisation_bits": block.get("quantisation_bits"),
            "quantisation_full_scale": block.get("quantisation_full_scale"),
        }

    @staticmethod
    def _accelerometer(block: dict) -> AccelerometerConfig:
        with located("config", "accelerometer"):
            return AccelerometerConfig(
                **ProfileSerializer._common(block, "accelerometer"),
                bias = ProfileSerializer._vector(block.get("bias")),
            )

    @staticmethod
    def _gyroscope(block: dict) -> GyroscopeConfig:
        limit = block.get("bias_limit")
        with located("config", "gyroscope"):
            return GyroscopeConfig(
                **ProfileSerializer._common(block, "gyroscope"),
                bias = ProfileSerializer._vector(block.get("bias")),
                bias_drift = ProfileSerializer._vector(block.get("bias_drift")),
                bias_limit = None if limit is None else float(limit),
            )

    @staticmethod
    def _magnetometer(block: dict) -> MagnetometerConfig:
        with located("config", "magnetometer"):
            if "hard_iron" in block:
                raise ConfigurationError(
                    "magnetometer 'hard_iron' is no longer a profile field. "
                    "Author it in the scenario as the timeline "
                    "config.authored.hard_iron (body frame, uT), which may also "
                    "vary over the run.", loc = ("hard_iron",)
                )
            return MagnetometerConfig(
                **ProfileSerializer._common(block, "magnetometer"),
                soft_iron = ProfileSerializer._matrix(block.get("soft_iron")),
            )

    @staticmethod
    def _vector(values) -> np.ndarray | None:
        """
        EXPLICIT float64. json returns ints for integral literals, and a bias
        written as `[0, 0, 0]` would otherwise arrive as int64 — which
        broadcasts fine and then silently truncates when added to a float
        channel.
        """
        return None if values is None else np.asarray(values, dtype = np.float64)

    @staticmethod
    def _matrix(values) -> np.ndarray | None:
        return None if values is None else np.asarray(values, dtype = np.float64)

    # ── Writing ───────────────────────────────────────────────────────────────

    @staticmethod
    def to_dict(profile: Profile) -> dict:
        """
        Profile -> a dict json.dump can write.

        SENSOR ORDER MATCHES IMUConfig's FIELD ORDER, which is §8.7's seed spawn
        order. json preserves insertion order, so writing them out of order
        would produce a file that reads as though the spawn order were
        different — harmless mechanically, misleading to a human.
        """
        config = profile.config
        return {
            "schema_version": profile.schema_version,
            "name": profile.name,
            "description": profile.description,
            "version": profile.version,
            "config": {
                "sampling": {
                    "frequency": config.sampling.frequency,
                    "oversampling": config.sampling.oversampling,
                    "aliasing": config.sampling.aliasing,
                    "filter_order": config.sampling.filter_order,
                },
                "accelerometer": ProfileSerializer._sensor_dict(
                    config.accelerometer, bias = config.accelerometer.bias,
                ),
                "gyroscope": ProfileSerializer._sensor_dict(
                    config.gyroscope, bias = config.gyroscope.bias,
                    bias_drift = config.gyroscope.bias_drift,
                    bias_limit = config.gyroscope.bias_limit,
                ),
                "magnetometer": ProfileSerializer._sensor_dict(
                    config.magnetometer,
                    soft_iron = config.magnetometer.soft_iron,
                ),
            },
        }

    @staticmethod
    def _sensor_dict(sensor, **extras) -> dict:
        """
        UNSET OPTIONALS ARE OMITTED, not written as null. Absent and null mean
        the same thing to the reader, and a file without five nulls in each
        sensor block is one a human can scan.
        """
        if sensor.noise is not None:
            block = {"noise": ProfileSerializer._noise_dict(sensor.noise)}
        else:
            block = {"noises": [ProfileSerializer._noise_dict(component)
                                for component in sensor.noises]}
        block["decimation"] = sensor.decimation

        if sensor.saturation is not None:
            block["saturation"] = float(sensor.saturation)
        if sensor.quantisation_bits is not None:
            block["quantisation_bits"] = int(sensor.quantisation_bits)
        if sensor.quantisation_full_scale is not None:
            block["quantisation_full_scale"] = float(sensor.quantisation_full_scale)

        for name, value in extras.items():
            if value is None:
                continue
            block[name] = (value.tolist() if hasattr(value, "tolist")
                           else float(value))

        return block

    @staticmethod
    def _noise_dict(noise: NoiseConfig) -> dict:
        """
        Reflected on the way out too, so the two directions cannot disagree
        about which fields a kind has.

        The kind string is recovered by REVERSE LOOKUP through the registry
        rather than stored on the config — NoiseConfig deliberately carries no
        `kind` field (§8.4.2), because the config's TYPE is the kind and a field
        would be a second source of truth for it.
        """
        for kind in NoiseRegistry.kinds():
            if type(noise) is NoiseRegistry.config_class(kind):
                return {
                    "kind": kind,
                    **{name: float(getattr(noise, name))
                       for name in NoiseRegistry.required_fields(kind)},
                }
        raise ConfigurationError(
            f"{type(noise).__name__} is not a registered noise config"
        )