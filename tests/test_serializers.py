"""
Tier 8 tests.

WHAT MATTERS HERE

1. ROUND-TRIP FIDELITY. from_dict(to_dict(x)) must give back the same scenario.
   With eq = False (§16.6) that cannot be one assertion, so it is checked
   field-by-field plus authored_hash — which is the honest shape anyway, since
   the hash is what "same authored input" actually means here.

2. NO SECOND SOURCE OF TRUTH. The profile serializer must know no noise kinds:
   it resolves through NoiseRegistry and reflects fields off the dataclass, so a
   seventh kind is a zero-edit change (§5.3). Asserted by grepping the source
   for kind names — crude, but it is exactly the property at stake.

3. ERRORS NAME THE FILE. Validation lives in the dataclasses, so a malformed
   file surfaces from deep inside a __post_init__ naming a field but not a
   source. The serializer wraps and re-raises.

4. DTYPE DISCIPLINE. authored_hash digests raw bytes, so a keyframe written as
   `0` must not arrive as int64. Silent, and it would make two files with
   identical numbers hash differently.
"""

import json

import numpy as np
import pytest

from emendo.constants import schema
from emendo.errors import ConfigurationError, located
from emendo.profiles import Profile, ProfileSerializer
from emendo.scenarios import Scenario, ScenarioSerializer
from emendo.sensors.noises import (
    NoiseRegistry, PinkNoiseConfig, SilentNoiseConfig, WhiteNoiseConfig,
)


# ═══ Fixtures ══════════════════════════════════════════════════════════════════

def scenario_dict(**overrides) -> dict:
    t = [0.0, 1.0, 2.0, 3.0, 4.0]
    data = {
        "schema_version": schema.Schema.SCENARIO_CURRENT,
        "name": "figure-eight",
        "description": "a gentle curve",
        "version": "1.0",
        "derived_from": "",
        "config": {
            "authored": {
                "anchor": [41.9, 12.5, 0.0],
                "date": 2026.5,
                "position": {
                    "t": t,
                    "values": [[0.0, 0.0, 0.0], [3.0, 1.0, 0.0],
                               [3.2, 0.0, 0.0], [3.0, -1.0, 0.0],
                               [0.0, 0.0, 0.0]],
                },
                "attitude": {
                    "t": t,
                    "values": [[0.0, 0.0, 0.0]] * 5,
                },
            },
            "kinematic": "cubic",
            "attitude": "spline",
            "magnetic": "anchor",
            "spline_order": 3,
            "endpoint_conditions": {"start": "clamped", "end": "clamped"},
        },
        "limits": {
            "max_velocity": 40.0,
            "max_jerk": 500.0,
            "zone": {"x": [-50.0, 50.0], "y": [-50.0, 50.0], "z": [-50.0, 50.0]},
            "enforce": "warn",
        },
    }
    data.update(overrides)
    return data


def profile_dict(**overrides) -> dict:
    data = {
        "schema_version": schema.Schema.PROFILE_CURRENT,
        "name": "consumer-mems",
        "description": "a typical phone-grade part",
        "version": "1.0",
        "config": {
            "sampling": {"frequency": 100.0, "oversampling": 4,
                         "aliasing": False, "filter_order": 4},
            "accelerometer": {
                "noise": {"kind": "white", "density": 1e-3},
                "bias": [0.05, -0.02, 0.01],
                "saturation": 160.0,
                "decimation": 1,
                "quantisation_bits": 16,
            },
            "gyroscope": {
                "noise": {"kind": "pink", "density": 1e-4,
                          "f_ref": 1.0, "f_low": 0.01},
                "bias": [0.001, 0.0, -0.002],
                "decimation": 1,
            },
            "magnetometer": {
                "noise": {"kind": "white", "density": 0.5},
                "soft_iron": [[1.05, 0.02, 0.0],
                              [0.02, 0.98, 0.01],
                              [0.0, 0.01, 1.01]],
                "decimation": 2,
            },
        },
    }
    data.update(overrides)
    return data


# ═══ Scenario round trip ═══════════════════════════════════════════════════════

def test_scenario_round_trip_preserves_the_authored_hash():
    """
    ═══ THE ROUND-TRIP CONTRACT ═══

    authored_hash digests the raw bytes of every array plus the anchor and date,
    so an exact match means the trajectory survived the round trip to the last
    bit — stronger than comparing arrays with a tolerance, and it is the
    identity §12.3's cache keys and studio both use.
    """
    original = ScenarioSerializer.from_dict(scenario_dict())
    again = ScenarioSerializer.from_dict(ScenarioSerializer.to_dict(original))
    assert again.authored_hash == original.authored_hash


def test_scenario_round_trip_preserves_every_field():
    """
    eq = False (§16.6), so this cannot be one assertion. Field-by-field is the
    honest shape: it also documents what a Scenario actually consists of.
    """
    original = ScenarioSerializer.from_dict(scenario_dict())
    again = ScenarioSerializer.from_dict(ScenarioSerializer.to_dict(original))

    for field in ("schema_version", "name", "description", "version",
                  "derived_from"):
        assert getattr(again, field) == getattr(original, field)

    for field in ("kinematic", "attitude", "magnetic", "spline_order"):
        assert getattr(again.config, field) == getattr(original.config, field)

    assert again.config.endpoints.start == original.config.endpoints.start
    assert again.config.endpoints.end == original.config.endpoints.end

    assert again.limits.max_velocity == original.limits.max_velocity
    assert again.limits.max_jerk == original.limits.max_jerk
    assert again.limits.enforce == original.limits.enforce
    assert again.limits.zone.x == original.limits.zone.x


def test_scenario_survives_real_json():
    """
    Through an actual dumps/loads, not just the dicts. json cannot encode numpy
    scalars or arrays, and a serializer that leaks one fails only at the end of
    a long run.
    """
    original = ScenarioSerializer.from_dict(scenario_dict())
    text = json.dumps(ScenarioSerializer.to_dict(original))
    again = ScenarioSerializer.from_dict(json.loads(text))
    assert again.authored_hash == original.authored_hash


def test_endpoint_conditions_are_nested_in_the_file():
    """
    §4.2 / §4.5 — the dataclass matches the file layout exactly, so the
    serializer does NO name translation. A flattened pair would leave this file
    as the only place the two spellings are reconciled.
    """
    block = ScenarioSerializer.to_dict(
        ScenarioSerializer.from_dict(scenario_dict()),
    )
    assert block["config"]["endpoint_conditions"] == {
        "start": "clamped", "end": "clamped",
    }
    assert "endpoint_start" not in block["config"]


def test_value_shape_is_not_in_the_file():
    """
    §4.4 — the format already fixes it, so the serializer supplies it from
    context. Writing it would invite an author to edit it into disagreement with
    the values it describes.
    """
    block = ScenarioSerializer.to_dict(
        ScenarioSerializer.from_dict(scenario_dict()),
    )
    assert "value_shape" not in block["config"]["authored"]["position"]


# ═══ authored_hash ═════════════════════════════════════════════════════════════

def test_hash_changes_with_the_keyframes():
    base = ScenarioSerializer.from_dict(scenario_dict())

    moved = scenario_dict()
    moved["config"]["authored"]["position"]["values"][1][0] = 3.5
    assert ScenarioSerializer.from_dict(moved).authored_hash != base.authored_hash


def test_hash_changes_with_the_anchor():
    """
    ═══ WHY IT IS NOT CALLED keyframes_hash ═══

    The same keyframes at a different anchor give a different gravity (§5.7) and
    a different magnetic field (§5.8), so the ground truth genuinely differs.
    Two runs sharing this hash must be interchangeable, and "keyframes only"
    would not have that property.
    """
    base = ScenarioSerializer.from_dict(scenario_dict())

    moved = scenario_dict()
    moved["config"]["authored"]["anchor"] = [-33.9, 151.2, 0.0]
    assert ScenarioSerializer.from_dict(moved).authored_hash != base.authored_hash


def test_hash_changes_with_the_date():
    base = ScenarioSerializer.from_dict(scenario_dict())
    moved = scenario_dict()
    moved["config"]["authored"]["date"] = 2027.5
    assert ScenarioSerializer.from_dict(moved).authored_hash != base.authored_hash


def test_hash_ignores_metadata():
    """
    Provenance fields are not part of the authored input. Renaming a scenario
    does not change what it describes, so a cache keyed on this must not miss.
    """
    base = ScenarioSerializer.from_dict(scenario_dict())
    renamed = ScenarioSerializer.from_dict(
        scenario_dict(name="other", description="different", version="9.9"),
    )
    assert renamed.authored_hash == base.authored_hash


def test_hash_ignores_the_generation_selectors():
    """
    Deliberate scope (§4.7): this answers "same authored input?", not "same
    run?". The selectors and spline order change the trajectory too, but they
    are the axis §13.1's controlled comparisons sweep — so a cache keys on this
    hash PLUS those fields.
    """
    base = ScenarioSerializer.from_dict(scenario_dict())
    other = scenario_dict()
    other["config"]["attitude"] = "velocity_aligned"
    assert ScenarioSerializer.from_dict(other).authored_hash == base.authored_hash


def test_integer_literals_hash_the_same_as_floats():
    """
    ═══ DTYPE DISCIPLINE ═══

    json returns ints for integral literals, so a keyframe written `0` arrives
    as int64 while `0.0` arrives as float64. tobytes() is dtype-sensitive, so
    without an explicit cast two files with identical NUMBERS would hash
    differently — silently, and only visible as a cache that never hits.
    """
    floats = scenario_dict()
    ints = scenario_dict()
    ints["config"]["authored"]["position"]["values"] = [
        [int(v) if float(v).is_integer() else v for v in row]
        for row in ints["config"]["authored"]["position"]["values"]
    ]

    assert (ScenarioSerializer.from_dict(ints).authored_hash
            == ScenarioSerializer.from_dict(floats).authored_hash)


def test_written_hash_is_ignored_on_read():
    """
    The hash is written for provenance and derived on read. A file whose stored
    hash disagrees with its own keyframes has a corrupted HASH, not corrupted
    keyframes — verifying it here would make the serializer the arbiter of which
    to believe.
    """
    block = ScenarioSerializer.to_dict(
        ScenarioSerializer.from_dict(scenario_dict()),
    )
    assert "authored_hash" in block

    block["authored_hash"] = "0" * 64
    loaded = ScenarioSerializer.from_dict(block)
    assert loaded.authored_hash != "0" * 64


# ═══ Profile round trip ════════════════════════════════════════════════════════

def test_profile_round_trip_preserves_every_field():
    original = ProfileSerializer.from_dict(profile_dict())
    again = ProfileSerializer.from_dict(ProfileSerializer.to_dict(original))

    for field in ("schema_version", "name", "description", "version"):
        assert getattr(again, field) == getattr(original, field)

    a, b = original.config.sampling, again.config.sampling
    assert (a.frequency, a.oversampling, a.aliasing, a.filter_order) == \
           (b.frequency, b.oversampling, b.aliasing, b.filter_order)

    for first, second in zip(original.config.sensors, again.config.sensors):
        assert first.CHANNEL == second.CHANNEL
        assert first.saturation == second.saturation
        assert first.decimation == second.decimation
        assert first.quantisation_bits == second.quantisation_bits
        assert type(first.noise) is type(second.noise)


def test_profile_round_trip_preserves_arrays():
    original = ProfileSerializer.from_dict(profile_dict())
    again = ProfileSerializer.from_dict(ProfileSerializer.to_dict(original))

    np.testing.assert_array_equal(again.config.accelerometer.bias,
                                  original.config.accelerometer.bias)
    np.testing.assert_array_equal(again.config.magnetometer.soft_iron,
                                  original.config.magnetometer.soft_iron)


def test_profile_survives_real_json():
    original = ProfileSerializer.from_dict(profile_dict())
    text = json.dumps(ProfileSerializer.to_dict(original))
    again = ProfileSerializer.from_dict(json.loads(text))
    assert again.name == original.name


def test_sensor_order_in_the_file_matches_spawn_order():
    """
    §8.7 — IMUConfig's field order is the seed spawn order. json preserves
    insertion order, so writing sensors out of order would produce a file that
    reads as though the spawn order were different.
    """
    block = ProfileSerializer.to_dict(
        ProfileSerializer.from_dict(profile_dict()),
    )
    keys = list(block["config"])
    assert keys == ["sampling", "accelerometer", "gyroscope", "magnetometer"]


# ═══ Noise, by reflection only ═════════════════════════════════════════════════

@pytest.mark.parametrize("kind", NoiseRegistry.kinds())
def test_every_registered_kind_round_trips(kind):
    """
    ═══ THE ZERO-EDIT PROPERTY ═══

    Parameterized over the REGISTRY, not a hardcoded list — so a seventh kind is
    covered by this test the moment it is registered, with no edit here either.

    Field values come from the reflected names, so the test knows no kinds
    either.
    """
    fields = NoiseRegistry.required_fields(kind)
    values = {"density": 1e-3, "f_ref": 1.0, "f_low": 0.01, "f_high": 100.0}
    block = {"kind": kind, **{name: values[name] for name in fields}}

    data = profile_dict()
    data["config"]["accelerometer"]["noise"] = block

    profile = ProfileSerializer.from_dict(data)
    again = ProfileSerializer.from_dict(ProfileSerializer.to_dict(profile))

    assert type(again.config.accelerometer.noise) is NoiseRegistry.config_class(kind)
    for name in fields:
        assert getattr(again.config.accelerometer.noise, name) == block[name]


def test_silent_kind_has_no_fields():
    """§8.4.1 — absence of a process is its own kind, not a zero-density one."""
    data = profile_dict()
    data["config"]["accelerometer"]["noise"] = {"kind": "silent"}
    profile = ProfileSerializer.from_dict(data)
    assert isinstance(profile.config.accelerometer.noise, SilentNoiseConfig)


def test_serializer_names_no_noise_kinds():
    """
    The property that makes a new kind a zero-edit change (§5.3). Crude — it
    greps the source — but it is exactly the thing at stake: a per-kind branch
    anywhere in this file would be a second place that must agree about which
    kinds exist.
    """
    import inspect
    from emendo.profiles import _profile_serializer

    source = inspect.getsource(_profile_serializer)
    for kind in NoiseRegistry.kinds():
        assert f'"{kind}"' not in source, f"serializer names the kind {kind!r}"


def test_unknown_kind_names_the_registered_set():
    data = profile_dict()
    data["config"]["accelerometer"]["noise"] = {"kind": "beige", "density": 1.0}
    with pytest.raises(ConfigurationError, match="beige"):
        ProfileSerializer.from_dict(data)


def test_missing_noise_field_is_named():
    data = profile_dict()
    data["config"]["gyroscope"]["noise"] = {"kind": "pink", "density": 1e-4}
    with pytest.raises(ConfigurationError, match="missing"):
        ProfileSerializer.from_dict(data)


def test_misspelled_noise_field_is_rejected():
    """
    ═══ WHY BOTH DIRECTIONS ARE CHECKED ═══

    With reflection alone a typo is INVISIBLE: "densty" reads as a missing
    `density` plus an ignored extra key, and the resulting profile quietly
    measures something the author did not declare. The extra-key check turns
    that into a message naming the typo.
    """
    data = profile_dict()
    data["config"]["accelerometer"]["noise"] = {"kind": "white", "densty": 1e-3}
    with pytest.raises(ConfigurationError, match="densty"):
        ProfileSerializer.from_dict(data)


def test_noise_block_without_a_kind_is_rejected():
    data = profile_dict()
    data["config"]["magnetometer"]["noise"] = {"density": 0.5}
    with pytest.raises(ConfigurationError, match="kind"):
        ProfileSerializer.from_dict(data)


# ═══ Schema versions ═══════════════════════════════════════════════════════════

def test_wrong_scenario_version_rejected():
    """
    §4.5 — EQUALITY, not a range. Major-only versioning means every layout
    change is breaking, so there is no "older but readable" case and a newer
    file is refused for the same reason as an older one.
    """
    with pytest.raises(ConfigurationError, match="schema_version"):
        ScenarioSerializer.from_dict(
            scenario_dict(schema_version=schema.Schema.SCENARIO_CURRENT + 1),
        )


def test_wrong_profile_version_rejected():
    with pytest.raises(ConfigurationError, match="schema_version"):
        ProfileSerializer.from_dict(
            profile_dict(schema_version=schema.Schema.PROFILE_CURRENT + 1),
        )


def test_scenario_and_profile_versions_are_independent():
    """
    §4.5 — three independent numbers, so a scenario layout change does not force
    every profile to be rewritten.
    """
    assert "SCENARIO_CURRENT" in vars(schema.Schema)
    assert "PROFILE_CURRENT" in vars(schema.Schema)
    assert "OUTPUT_CURRENT" in vars(schema.Schema)


# ═══ Errors name the source ════════════════════════════════════════════════════

def test_errors_carry_the_source():
    """
    Validation lives in the dataclasses, so a malformed file otherwise surfaces
    as a ConfigurationError naming a FIELD but not a FILE. The wrap is what
    tells an author which of forty corpus files to open.
    """
    bad = scenario_dict()
    bad["config"]["authored"]["anchor"] = [95.0, 12.5, 0.0]

    with pytest.raises(ConfigurationError, match="scenarios/bad.json"):
        ScenarioSerializer.from_dict(bad, source="scenarios/bad.json")


def test_missing_key_is_reported_as_malformed():
    bad = scenario_dict()
    del bad["config"]["kinematic"]
    with pytest.raises(ConfigurationError, match="malformed"):
        ScenarioSerializer.from_dict(bad, source="x.json")


def test_dataclass_validation_still_fires():
    """
    The serializer translates shape, not meaning — every range and vocabulary
    check is a __post_init__ somewhere below, and re-checking here would be a
    second source of truth (§2.7).
    """
    bad = scenario_dict()
    bad["config"]["spline_order"] = 4          # cubic supports only 3
    with pytest.raises(ConfigurationError, match="spline_order"):
        ScenarioSerializer.from_dict(bad)


# ═══ Optional fields ═══════════════════════════════════════════════════════════

def test_limits_may_be_entirely_absent():
    """A scenario need not constrain anything. Requiring thresholds would force
    an author to invent numbers, and an invented number produces a verdict
    nobody meant."""
    data = scenario_dict()
    del data["limits"]
    scenario = ScenarioSerializer.from_dict(data)
    assert scenario.limits.max_velocity is None
    assert scenario.limits.zone is None


def test_unset_limits_are_omitted_not_nulled():
    data = scenario_dict()
    data["limits"] = {"enforce": "reject"}
    block = ScenarioSerializer.to_dict(ScenarioSerializer.from_dict(data))
    assert block["limits"] == {"enforce": "reject"}


def test_optional_sensor_fields_are_omitted():
    data = profile_dict()
    del data["config"]["gyroscope"]["bias"]
    block = ProfileSerializer.to_dict(ProfileSerializer.from_dict(data))
    assert "bias" not in block["config"]["gyroscope"]
    assert "saturation" not in block["config"]["gyroscope"]


def test_sampling_defaults_apply():
    data = profile_dict()
    data["config"]["sampling"] = {"frequency": 200.0}
    profile = ProfileSerializer.from_dict(data)
    assert profile.config.sampling.oversampling == 1
    assert profile.config.sampling.aliasing is False
    assert profile.config.sampling.filter_order == 4



# ═══ C7: compound noise and gyroscope drift ════════════════════════════════════

def _compound() -> dict:
    data = profile_dict()
    accelerometer = data["config"]["accelerometer"]
    accelerometer["noises"] = [accelerometer.pop("noise"),
                               {"kind": "pink", "density": 2e-3,
                                "f_ref": 1.0, "f_low": 0.05}]
    data["config"]["gyroscope"]["bias_drift"] = [1e-4, 0.0, -1e-4]
    data["config"]["gyroscope"]["bias_limit"] = 0.05
    return data


def test_a_compound_and_a_drift_round_trip():
    original = ProfileSerializer.from_dict(_compound())
    written = ProfileSerializer.to_dict(original)
    assert written["config"]["accelerometer"]["noises"] == \
        _compound()["config"]["accelerometer"]["noises"]
    assert "noise" not in written["config"]["accelerometer"]
    assert written["config"]["gyroscope"]["bias_drift"] == [1e-4, 0.0, -1e-4]
    assert written["config"]["gyroscope"]["bias_limit"] == 0.05
    again = ProfileSerializer.from_dict(json.loads(json.dumps(written)))
    assert ProfileSerializer.to_dict(again) == written


def test_a_single_noise_is_written_as_noise():
    written = ProfileSerializer.to_dict(ProfileSerializer.from_dict(profile_dict()))
    assert "noise" in written["config"]["accelerometer"]
    assert "noises" not in written["config"]["accelerometer"]


def test_unset_drift_is_omitted():
    written = ProfileSerializer.to_dict(ProfileSerializer.from_dict(profile_dict()))
    assert "bias_drift" not in written["config"]["gyroscope"]
    assert "bias_limit" not in written["config"]["gyroscope"]


@pytest.mark.parametrize("break_it, message", [
    (lambda c: c["accelerometer"].update(noise={"kind": "white", "density": 1e-3}),
     "both"),
    (lambda c: c["accelerometer"].update(noises={"kind": "white"}), "list"),
    (lambda c: c["accelerometer"]["noises"][1].update(densty=1.0), "densty"),
])
def test_compound_files_that_are_refused(break_it, message):
    data = _compound()
    break_it(data["config"])
    with pytest.raises(ConfigurationError, match=message):
        ProfileSerializer.from_dict(data)



# ═══ Hard iron: a scenario timeline, no longer a profile field ════════════════

HARD_IRON = {"t": [0.0, 2.0, 4.0],
             "values": [[10.0, 0.0, 0.0], [10.0, 5.0, 0.0], [0.0, 0.0, 0.0]]}


def _with_hard_iron() -> dict:
    data = scenario_dict()
    data["config"]["authored"]["hard_iron"] = HARD_IRON
    return data


def test_hard_iron_round_trips_in_the_scenario():
    scenario = ScenarioSerializer.from_dict(_with_hard_iron())
    written = ScenarioSerializer.to_dict(scenario)
    assert written["config"]["authored"]["hard_iron"] == HARD_IRON
    again = ScenarioSerializer.from_dict(json.loads(json.dumps(written)))
    assert again.config.authored.authored_hash == scenario.config.authored.authored_hash


def test_absent_hard_iron_is_omitted():
    written = ScenarioSerializer.to_dict(ScenarioSerializer.from_dict(scenario_dict()))
    assert "hard_iron" not in written["config"]["authored"]


def test_a_null_hard_iron_reads_as_absent():
    data = scenario_dict()
    data["config"]["authored"]["hard_iron"] = None
    assert ScenarioSerializer.from_dict(data).config.authored.hard_iron is None


def test_without_hard_iron_the_hash_is_unchanged():
    """The six arrays, in their order, exactly as before the timeline existed."""
    import hashlib
    authored = ScenarioSerializer.from_dict(scenario_dict()).config.authored
    digest = hashlib.sha256()
    for array in (authored.position.t, authored.position.values,
                  authored.attitude.t, authored.attitude.values,
                  np.asarray(authored.anchor, dtype=float),
                  np.asarray([authored.date], dtype=float)):
        digest.update(np.ascontiguousarray(array, dtype=np.float64).tobytes())
    assert authored.authored_hash == digest.hexdigest()


def test_hard_iron_is_in_the_hash():
    plain = ScenarioSerializer.from_dict(scenario_dict()).config.authored
    magnet = ScenarioSerializer.from_dict(_with_hard_iron()).config.authored
    data = _with_hard_iron()
    data["config"]["authored"]["hard_iron"]["values"][1] = [10.0, 6.0, 0.0]
    moved = ScenarioSerializer.from_dict(data).config.authored
    assert len({plain.authored_hash, magnet.authored_hash, moved.authored_hash}) == 3


def test_a_profile_with_hard_iron_is_refused_with_a_pointer():
    data = profile_dict()
    data["config"]["magnetometer"]["hard_iron"] = [10.0, -5.0, 2.0]
    with pytest.raises(ConfigurationError, match="config.authored.hard_iron"):
        ProfileSerializer.from_dict(data)



# ═══ Dipoles: config.authored.dipoles ═════════════════════════════════════════

DIPOLES = [{"centre": [1.05, 0.0, 0.0], "heading": 90.0, "dip": 0.0,
            "diameter": 0.02, "length": 0.1, "intensity": 2.0e5,
            "enabled": True},
           {"centre": [0.0, 2.0, 0.025], "heading": 0.0, "dip": -90.0,
            "diameter": 0.01, "length": 0.05, "intensity": 1.0e5,
            "enabled": False}]


def _with_dipoles() -> dict:
    data = scenario_dict()
    data["config"]["authored"]["dipoles"] = DIPOLES
    return data


def test_dipoles_round_trip():
    scenario = ScenarioSerializer.from_dict(_with_dipoles())
    written = ScenarioSerializer.to_dict(scenario)
    assert written["config"]["authored"]["dipoles"] == DIPOLES
    again = ScenarioSerializer.from_dict(json.loads(json.dumps(written)))
    assert again.config.authored.authored_hash == scenario.config.authored.authored_hash


@pytest.mark.parametrize("value", [None, []])
def test_no_dipoles_is_omitted(value):
    data = scenario_dict()
    data["config"]["authored"]["dipoles"] = value
    written = ScenarioSerializer.to_dict(ScenarioSerializer.from_dict(data))
    assert "dipoles" not in written["config"]["authored"]


@pytest.mark.parametrize("break_it, message", [
    (lambda d: d[0].update(colour="red"), "takes"),
    (lambda d: d[0].pop("enabled"), "takes"),
    (lambda d: d[0].update(poles=[[0, 0, 0]] * 2), "takes"),   # v1.1.0 key
    (lambda d: d[0].update(intensity=0.0), "intensity"),
    (lambda d: d[0].update(heading=360.0), "heading"),
    (lambda d: d[0].update(length=10.5), "length"),
])
def test_dipole_blocks_that_are_refused(break_it, message):
    data = _with_dipoles()
    data["config"]["authored"]["dipoles"] = [dict(d) for d in DIPOLES]
    break_it(data["config"]["authored"]["dipoles"])
    with pytest.raises(ConfigurationError, match=message):
        ScenarioSerializer.from_dict(data)


def test_dipoles_must_be_a_list():
    data = scenario_dict()
    data["config"]["authored"]["dipoles"] = DIPOLES[0]
    with pytest.raises(ConfigurationError, match="list"):
        ScenarioSerializer.from_dict(data)



# ═══ C5: config.authored.rest ═════════════════════════════════════════════════

def _resting() -> dict:
    data = scenario_dict()
    t = [0.0, 0.8, 1.6, 2.4, 3.2, 4.0]
    data["config"]["authored"]["position"] = {
        "t": t, "values": [[float(i), 0.0, 0.0] for i in range(6)]}
    data["config"]["authored"]["attitude"] = {"t": t, "values": [[0.0] * 3] * 6}
    data["config"].update(kinematic="quintic", spline_order=5,
                          attitude="clamped_spline")
    data["config"]["authored"]["rest"] = {"before": 5.0, "after": 2.0}
    return data


def test_a_rest_round_trips():
    scenario = ScenarioSerializer.from_dict(_resting())
    written = ScenarioSerializer.to_dict(scenario)
    assert written["config"]["authored"]["rest"] == {"before": 5.0, "after": 2.0}
    assert scenario.config.authored.duration == 11.0


def test_either_rest_defaults_to_zero():
    data = _resting()
    data["config"]["authored"]["rest"] = {"before": 5.0}
    assert ScenarioSerializer.from_dict(data).config.authored.rest.after == 0.0


@pytest.mark.parametrize("rest", [None, {"before": 0.0, "after": 0.0}])
def test_no_rest_is_omitted(rest):
    data = scenario_dict()
    data["config"]["authored"]["rest"] = rest
    written = ScenarioSerializer.to_dict(ScenarioSerializer.from_dict(data))
    assert "rest" not in written["config"]["authored"]


def test_a_rest_with_an_unknown_key_is_refused():
    data = _resting()
    data["config"]["authored"]["rest"] = {"before": 5.0, "durng": 1.0}
    with pytest.raises(ConfigurationError, match="durng"):
        ScenarioSerializer.from_dict(data)



# ═══ Where a refusal sits: ConfigurationError.loc (v1.2.0) ═════════════════════

def test_located_builds_the_path_outward():
    with pytest.raises(ConfigurationError) as caught:
        with located("config", "gyroscope"):
            with located("noises", 1):
                raise ConfigurationError("bad", loc=("density",))
    assert caught.value.loc == ("config", "gyroscope", "noises", 1, "density")


def test_located_leaves_an_unlocated_error_unlocated():
    with pytest.raises(ConfigurationError) as caught:
        with located("config", "gyroscope"):
            raise ConfigurationError("somewhere")
    assert caught.value.loc is None


def _profile_loc(break_it):
    data = profile_dict()
    break_it(data["config"])
    with pytest.raises(ConfigurationError) as caught:
        ProfileSerializer.from_dict(data, source="p.json")
    assert str(caught.value).startswith("p.json: ")      # the message is unchanged
    return caught.value.loc


@pytest.mark.parametrize("break_it, loc", [
    (lambda c: c["accelerometer"]["noise"].update(density=1e9),
     ("config", "accelerometer", "noise", "density")),
    (lambda c: c["gyroscope"].update(noise=None, noises=[
        {"kind": "white", "density": 1e-4}, {"kind": "white", "density": 1e9}]),
     ("config", "gyroscope", "noises", 1, "density")),
    (lambda c: c["gyroscope"].update(noise=None, noises=[
        {"kind": "white", "density": 1e-4}, {"kind": "plaid"}]),
     ("config", "gyroscope", "noises", 1, "kind")),
    (lambda c: c["gyroscope"].update(noise=None, noises=[
        {"kind": "white", "density": 1e-4}]),
     ("config", "gyroscope", "noises")),
    (lambda c: c["gyroscope"]["noise"].pop("f_low"),
     ("config", "gyroscope", "noise")),
    (lambda c: c["gyroscope"].update(bias_limit=0.1),
     ("config", "gyroscope", "bias_limit")),
    (lambda c: c["gyroscope"].update(bias_drift=[1e-5, 0, 0], bias_limit=1e-4),
     ("config", "gyroscope", "bias_limit")),             # below the bias
    (lambda c: c["accelerometer"].update(saturation=5.0),
     ("config", "accelerometer", "saturation")),
    (lambda c: c["accelerometer"].update(decimation=0),
     ("config", "accelerometer", "decimation")),
    (lambda c: c["magnetometer"].update(soft_iron=[[0.0] * 3] * 3),
     ("config", "magnetometer", "soft_iron")),
    (lambda c: c["magnetometer"].update(noise=None),
     ("config", "magnetometer")),                         # neither noise nor noises
])
def test_profile_refusals_name_their_field(break_it, loc):
    assert _profile_loc(break_it) == loc


def test_a_profile_refusal_outside_the_scope_is_unlocated():
    assert _profile_loc(lambda c: c["sampling"].update(frequency=-5.0)) is None


def _scenario_loc(break_it):
    data = _with_dipoles()
    data["config"]["authored"]["dipoles"] = [dict(d) for d in DIPOLES]
    break_it(data["config"]["authored"]["dipoles"])
    with pytest.raises(ConfigurationError) as caught:
        ScenarioSerializer.from_dict(data)
    return caught.value.loc


@pytest.mark.parametrize("break_it, loc", [
    (lambda d: d[1].update(heading=360.0),
     ("config", "authored", "dipoles", 1, "heading")),
    (lambda d: d[0].update(diameter=11.0),
     ("config", "authored", "dipoles", 0, "diameter")),
    (lambda d: d[0].update(centre=[999.99, 0.0, 0.0]),
     ("config", "authored", "dipoles", 0)),               # a face is out
    (lambda d: d[0].update(colour="red"),
     ("config", "authored", "dipoles", 0)),
    (lambda d: d.extend([d[0]] * 32),
     ("config", "authored", "dipoles")),
])
def test_dipole_refusals_name_their_field(break_it, loc):
    assert _scenario_loc(break_it) == loc


def test_a_scenario_refusal_outside_the_scope_is_unlocated():
    data = scenario_dict()
    data["config"]["spline_order"] = 5
    data["config"]["kinematic"] = "quintic"
    with pytest.raises(ConfigurationError) as caught:
        ScenarioSerializer.from_dict(data)
    assert caught.value.loc is None