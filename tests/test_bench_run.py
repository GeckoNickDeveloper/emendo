"""
Runs (v1.3.0): truth, simulate, save and load, the artifact they carry (§13.2),
and grid alignment (§10.5) on real grids.

MIGRATED FROM tests/test_cli.py with the commands it tested: `emendo truth`
and `emendo generate` became bench.truth and bench.simulate, and the
artifact's tests went with them. What they assert did not change.

THE DOCUMENTS ARE studio's TEMPLATES: the smallest scenario and profile emendo
accepts, maintained in one place. Loading them needs no Flask.

NOT `integration`: core dependencies only.
"""

import json
import zipfile

import numpy as np
import pytest

import emendo
import emendo.bench as bench
from emendo.bench import Run, load_run, simulate, truth
from emendo.bench import _align, _artifact
from emendo.capabilities import Capabilities
from emendo.errors import ConfigurationError, ConstraintViolationError
from emendo.profiles import ProfileSerializer
from emendo.scenarios import ScenarioSerializer
from emendo.sensors import GroundTruth
from emendo.sensors.generators import Generator
from emendo.studio import _templates

CORE = ("numpy", "scipy", "pygeomag", "emendo")          # §13.5's four


@pytest.fixture
def files(tmp_path):
    scenario, profile = tmp_path / "scenario.json", tmp_path / "profile.json"
    scenario.write_text(json.dumps(_templates.scenario()), encoding = "utf-8")
    profile.write_text(json.dumps(_templates.profile()), encoding = "utf-8")
    return {"S": str(scenario), "I": str(profile), "dir": tmp_path}


def _document(files, name, document):
    path = files["dir"] / f"{name}.json"
    path.write_text(json.dumps(document), encoding = "utf-8")
    return str(path)


def _generate(files, seed = 7):
    return simulate(files["S"], files["I"], seed = seed)


# ─── truth ─────────────────────────────────────────────────────────────────────

def test_truth_has_both_halves_and_no_devices(files):
    run = truth(files["S"], files["I"])
    assert run.truth_only
    assert {"quat_ref", "ideal_specific_force", "ideal_magnetic_field"} <= set(run.arrays)
    assert not {"accelerometer", "gyroscope", "magnetometer"} & set(run.arrays)


def test_the_saved_suffix_is_always_zip(files):
    written = truth(files["S"], files["I"]).save(files["dir"] / "named.npz")
    assert written == files["dir"] / "named.zip" and written.is_file()


# ─── simulate ──────────────────────────────────────────────────────────────────

def test_simulate_adds_every_channel_on_its_own_grid(files):
    run = _generate(files)
    assert not run.truth_only
    for channel in ("accelerometer", "gyroscope", "magnetometer"):
        assert run.arrays[channel].shape == (run.arrays[f"t_{channel}"].size, 3)
    assert run.metadata["seed"] == 7


def test_the_same_seed_is_the_same_run(files):
    first, again, other = (_generate(files, seed) for seed in (3, 3, 4))
    assert all(np.array_equal(first.arrays[name], again.arrays[name])
               for name in first.arrays)
    assert not np.array_equal(first.arrays["gyroscope"], other.arrays["gyroscope"])


def test_the_default_seed_is_zero(files):
    assert simulate(files["S"], files["I"]).metadata["seed"] == 0


@pytest.mark.parametrize("seed", [-1, 1.5, True, "3", None])
def test_a_seed_must_be_a_non_negative_integer(files, seed):
    with pytest.raises(ConfigurationError, match = "seed") as caught:
        simulate(files["S"], files["I"], seed = seed)
    assert caught.value.loc == ("seed",)


def test_files_and_loaded_objects_give_the_same_run(files):
    scenario = ScenarioSerializer.from_dict(json.loads(open(files["S"]).read()))
    profile = ProfileSerializer.from_dict(json.loads(open(files["I"]).read()))
    by_path, by_object = _generate(files), simulate(scenario, profile, seed = 7)
    assert all(np.array_equal(by_path.arrays[name], by_object.arrays[name])
               for name in by_path.arrays)


def test_anything_else_is_not_a_scenario(files):
    with pytest.raises(TypeError, match = "scenario"):
        simulate(42, files["I"])
    with pytest.raises(TypeError, match = "profile"):
        simulate(files["S"], {"config": {}})


def test_the_functions_are_the_classmethods(files):
    assert all(np.array_equal(truth(files["S"], files["I"]).arrays[name],
                              Run.truth(files["S"], files["I"]).arrays[name])
               for name in ("quat_ref", "position"))
    assert np.array_equal(simulate(files["S"], files["I"], 2).arrays["gyroscope"],
                          Run.simulate(files["S"], files["I"], 2).arrays["gyroscope"])


# ─── save and load ─────────────────────────────────────────────────────────────

def test_a_saved_run_loads_back_identical(files):
    run = _generate(files)
    written = run.save(files["dir"] / "run")
    assert run.path == written
    loaded = load_run(written)
    assert loaded.path == written and Run.load(written).metadata == run.metadata
    assert set(loaded.arrays) == set(run.arrays)
    for name in run.arrays:
        np.testing.assert_array_equal(loaded.arrays[name], run.arrays[name])


def test_a_run_is_read_only(files):
    run = _generate(files)
    with pytest.raises(ValueError):
        run.arrays["gyroscope"][0, 0] = 1.0
    with pytest.raises(TypeError):
        run.arrays["gyroscope"] = np.zeros(3)
    run.metadata["seed"] = 99                     # a copy: the run is untouched
    assert run.metadata["seed"] == 7


def test_a_file_without_metadata_is_not_a_run(files):
    path = files["dir"] / "plain.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("x.npy", b"")
    with pytest.raises(ConfigurationError, match = "not an emendo run"):
        load_run(path)


def test_another_output_schema_is_refused(files):
    run = _generate(files)
    metadata = run.metadata
    metadata["schema_version"] = 2
    path = _artifact.write(files["dir"] / "future", dict(run.arrays), metadata)
    with pytest.raises(ConfigurationError, match = "schema_version"):
        load_run(path)


# ─── Output metadata (§4.8, §13.4, §13.5) ──────────────────────────────────────

@pytest.mark.parametrize("build", [truth, simulate])
def test_metadata_carries_what_a_consumer_cannot_recover(files, build):
    metadata = build(files["S"], files["I"]).metadata
    assert {"schema_version", "scenario", "profile", "seed", "library_versions",
            "conventions", "gravity_magnitude", "anchor", "date",
            "magnetic_reference", "constraints", "enforce"} <= set(metadata)


def test_library_versions_are_the_four_core_libraries():
    """§13.5's four, derived from emendo's own requirements: no extra (Flask,
    pytest) — none of them can change a run's numbers."""
    versions = Capabilities.library_versions()
    assert tuple(versions) == CORE
    assert all(isinstance(value, str) and value for value in versions.values())


def test_library_versions_stay_out_of_the_frozen_api():
    assert "library_versions" not in Capabilities.describe_all()


def test_the_metadata_records_the_installed_versions(files):
    assert _generate(files).metadata["library_versions"] == \
        Capabilities.library_versions()


def test_the_magnetic_reference_is_the_field_at_the_anchor(files):
    scenario = ScenarioSerializer.from_dict(json.loads(open(files["S"]).read()))
    ground = GroundTruth(Generator(scenario.config))
    reference = ground.magnetic_reference
    assert reference.shape == (3,)
    assert np.array_equal(reference,
                          ground.generator.magnetic(np.zeros((1, 3)))[0])
    assert _generate(files).metadata["magnetic_reference"] == \
        [float(v) for v in reference]


def test_the_saved_metadata_is_plain_json(files):
    with zipfile.ZipFile(_generate(files).save(files["dir"] / "run")) as archive:
        json.loads(archive.read(_artifact.METADATA_MEMBER))


# ─── Errors ────────────────────────────────────────────────────────────────────

def test_a_missing_scenario_file_names_it(files):
    with pytest.raises(FileNotFoundError, match = "nope.json"):
        truth(files["dir"] / "nope.json", files["I"])


def test_a_scenario_emendo_rejects_names_the_file(files):
    document = _templates.scenario()
    document["config"]["kinematic"] = "no-such-interpolant"
    with pytest.raises(ConfigurationError, match = "broken.json"):
        truth(_document(files, "broken", document), files["I"])


# ─── Constraints: reject raises, warn says so (§6.9) ──────────────────────────

def _turning(files, enforce):
    """A constant 9 deg/s yaw, against a 0.1 rad/s rate limit."""
    document = _templates.scenario()
    document["config"]["authored"]["attitude"]["values"] = \
        [[0.0, 0.0, 30.0 * i] for i in range(4)]
    document["limits"] = {"max_angular_rate": 0.1, "enforce": enforce}
    return _document(files, f"turning_{enforce}", document)


@pytest.mark.parametrize("build", [truth, simulate])
def test_a_rejected_scenario_builds_nothing(files, build):
    with pytest.raises(ConstraintViolationError, match = "limits: rate") as caught:
        build(_turning(files, "reject"), files["I"])
    assert caught.value.report["violated"] is True


def test_a_warned_scenario_builds_a_violated_run(files):
    run = simulate(_turning(files, "warn"), files["I"])
    assert run.violated and run.metadata["constraints"]["names"]
    assert not _generate(files).violated


# ─── The package and the root ──────────────────────────────────────────────────

@pytest.mark.parametrize("name", ["Run", "Result", "Cold", "Warm", "truth",
                                  "simulate", "load_run", "evaluate"])
def test_the_benchmark_is_reachable_from_the_root(name):
    assert getattr(emendo, name) is getattr(bench, name)
    assert name in dir(emendo)


def test_the_root_has_nothing_else():
    with pytest.raises(AttributeError, match = "no_such_thing"):
        emendo.no_such_thing


# ─── alignment: multi-rate grid (B1 / C1, then multi-rate scoring) ───────────

_SENSORS = ("accelerometer", "gyroscope", "magnetometer")


def _stamped_run(files, oversampling, decimations, name = "aligned"):
    """
    A simulated run whose every value array is replaced by its own time column.

    Real grids, from the real device pipeline; fake values. After alignment
    every value says WHICH sample was picked, which is the whole claim.
    """
    profile = _templates.profile()
    profile["config"]["sampling"]["oversampling"] = oversampling
    for sensor, decimation in zip(_SENSORS, decimations):
        profile["config"][sensor]["decimation"] = decimation
    arrays = dict(simulate(files["S"], _document(files, name, profile)).arrays)
    for sensor in _SENSORS:
        arrays[sensor] = np.repeat(arrays[f"t_{sensor}"][:, None], 3, axis = 1)
    t_reference = arrays["t_reference"][:, None]
    arrays["quat_ref"] = np.repeat(t_reference, 4, axis = 1)
    arrays["acc_kinematic_body"] = np.repeat(t_reference, 3, axis = 1)
    return arrays


GRIDS = [(1, (1, 1, 1)), (10, (1, 1, 1)), (4, (2, 2, 2)), (1, (1, 2, 1)),
         (1, (1, 1, 2)), (1, (2, 4, 1)), (4, (2, 4, 1)), (1, (2, 3, 1)),
         (1, (3, 3, 3))]       # 3 does not divide the record: the tail is dropped


@pytest.mark.parametrize("oversampling, decimations", GRIDS)
def test_repeat_hands_on_each_channels_latest_sample(files, oversampling,
                                                     decimations):
    arrays = _stamped_run(files, oversampling, decimations)
    t, *channels, quat_ref, acceleration = _align.align(arrays, "repeat")
    fastest = min(_SENSORS, key = lambda s: arrays[f"t_{s}"][1])
    np.testing.assert_array_equal(t, arrays[f"t_{fastest}"])
    for sensor, values in zip(_SENSORS, channels):
        own = arrays[f"t_{sensor}"]
        latest = own[np.searchsorted(own, t + 1e-9, side = "right") - 1]
        np.testing.assert_allclose(values, np.repeat(latest[:, None], 3, axis = 1),
                                   rtol = 0, atol = 1e-9)
    for array in (quat_ref, acceleration):
        np.testing.assert_allclose(array, np.repeat(t[:, None], array.shape[1],
                                                    axis = 1), rtol = 0, atol = 1e-9)


@pytest.mark.parametrize("oversampling, decimations", GRIDS)
def test_skip_marks_every_sample_not_taken(files, oversampling, decimations):
    arrays = _stamped_run(files, oversampling, decimations)
    t, *channels, _, _ = _align.align(arrays, "skip")
    for sensor, values in zip(_SENSORS, channels):
        taken = ~np.isnan(values).any(axis = 1)
        assert taken.sum() == arrays[f"t_{sensor}"].size
        np.testing.assert_allclose(values[taken][:, 0], t[taken], rtol = 0,
                                   atol = 1e-9)
        np.testing.assert_allclose(t[taken], arrays[f"t_{sensor}"], rtol = 0,
                                   atol = 1e-9)


def test_the_fastest_channel_sets_the_grid(files):
    arrays = _stamped_run(files, 1, (2, 1, 2))
    t, *_ = _align.align(arrays)
    np.testing.assert_array_equal(t, arrays["t_gyroscope"])


@pytest.mark.parametrize("decimations", [(2, 3, 2), (3, 2, 2), (2, 2, 3)])
def test_grids_that_do_not_nest_are_refused(files, decimations):
    with pytest.raises(ConfigurationError, match = "decimation") as caught:
        _align.align(_stamped_run(files, 1, decimations))
    assert "rate_divisor" not in str(caught.value)


def test_a_reference_that_does_not_nest_is_refused(files):
    arrays = _stamped_run(files, 1, (1, 1, 1))
    arrays["t_reference"] = arrays["t_reference"] + 1e-6
    with pytest.raises(ConfigurationError, match = "reference"):
        _align.align(arrays)


def test_an_unknown_missing_mode_is_refused(files):
    with pytest.raises(ConfigurationError, match = "missing"):
        _align.align(_stamped_run(files, 1, (1, 1, 1)), "interpolate")


def test_an_optional_truth_array_follows_the_reference(files):
    arrays = _stamped_run(files, 4, (2, 4, 1))
    arrays["hard_iron"] = np.repeat(arrays["t_reference"][:, None], 3, axis = 1)
    t, *_ = _align.align(arrays)
    np.testing.assert_allclose(_align.reference_on(arrays, "hard_iron", t)[:, 0],
                               t, rtol = 0, atol = 1e-9)
    assert _align.reference_on(arrays, "gyro_bias_ref", t) is None


# ─── C7: single-noise profiles reproduce their arrays bit for bit ────────────

#: Digests of a run generated BEFORE compounds and drift existed, keyed by the
#: (numpy, scipy) versions they were recorded with: bit-identical output is
#: promised only for identical library versions (§13.5). To add a row, run
#: `python tests/test_bench_run.py` on the code to be protected and paste its
#: output.
_GOLDEN = {
    ("2.5.4", "1.18.1"): {
        "accelerometer": "ee913d133af2a1ebe2d42249af1d8ef3dcee1fde215d2e671a3afee274b5d981",
        "gyroscope": "0bb6b79d409277bdc3335044b9354b09d436e5fbc3b2925dff38203a4d6ad45b",
        "magnetometer": "e47c5f12e7c88568bc8a6d948d84bf4842759631cb984fa5f4f3b1ab90a19b9e",
    },
    ("2.5.3", "1.18.1"): {
        "accelerometer": "c1033b93641c459d7c4ca75b793ebfa4b2a5a63e24af2517c7cdcb4291d18c58",
        "gyroscope": "0bb6b79d409277bdc3335044b9354b09d436e5fbc3b2925dff38203a4d6ad45b",
        "magnetometer": "e47c5f12e7c88568bc8a6d948d84bf4842759631cb984fa5f4f3b1ab90a19b9e",
    },
}


def _versions() -> tuple[str, str]:
    import scipy
    return (np.__version__, scipy.__version__)


def _golden_profile():
    profile = _templates.profile()
    config = profile["config"]
    config["sampling"]["oversampling"] = 4
    config["accelerometer"].update(
        noise = {"kind": "pink", "density": 2e-3, "f_ref": 1.0, "f_low": 0.01},
        bias = [0.01, -0.02, 0.03], decimation = 2)
    config["gyroscope"].update(
        noise = {"kind": "white", "density": 1e-4},
        bias = [1e-3, 0.0, -1e-3], decimation = 2)
    config["magnetometer"].update(
        noise = {"kind": "brown", "density": 0.1, "f_ref": 1.0, "f_low": 0.05},
        soft_iron = [[1.02, 0.01, 0.0], [0.01, 0.98, 0.0], [0.0, 0.0, 1.0]],
        decimation = 2)
    return profile


def _golden_digests() -> dict:
    """Simulate the golden run and digest each device's array."""
    import hashlib
    run = simulate(ScenarioSerializer.from_dict(_templates.scenario()),
                   ProfileSerializer.from_dict(_golden_profile()), seed = 7)
    return {sensor: hashlib.sha256(
                np.ascontiguousarray(run.arrays[sensor]).tobytes()).hexdigest()
            for sensor in ("accelerometer", "gyroscope", "magnetometer")}


def test_a_single_noise_profile_reproduces_its_arrays_bit_for_bit():
    versions = _versions()
    if versions not in _GOLDEN:
        pytest.skip(f"no golden digests recorded for numpy {versions[0]} / "
                    f"scipy {versions[1]}; run `python tests/test_bench_run.py`")
    assert _golden_digests() == _GOLDEN[versions]


if __name__ == "__main__":
    print(f"    {_versions()!r}: {{")
    for sensor, digest in _golden_digests().items():
        print(f'        "{sensor}": "{digest}",')
    print("    },")


# ─── Hard iron: a scenario timeline, published as truth ──────────────────────

def _hard_iron_run(files, name = "magnet"):
    scenario = _templates.scenario()
    duration = scenario["config"]["authored"]["position"]["t"][-1]
    scenario["config"]["authored"]["hard_iron"] = {
        "t": [0.0, duration / 2, duration],
        "values": [[0.0, 0.0, 0.0], [40.0, -10.0, 5.0], [40.0, -10.0, 5.0]],
    }
    profile = _templates.profile()
    profile["config"]["sampling"]["aliasing"] = True
    profile["config"]["magnetometer"]["noise"] = {"kind": "silent"}
    run = simulate(_document(files, f"{name}_s", scenario),
                   _document(files, f"{name}_p", profile))
    return scenario, run.arrays


def test_hard_iron_is_published_on_the_reference_grid(files):
    scenario, arrays = _hard_iron_run(files)
    timeline = scenario["config"]["authored"]["hard_iron"]
    values = np.asarray(timeline["values"])
    expected = np.stack([np.interp(arrays["t_reference"], timeline["t"], values[:, k])
                         for k in range(3)], axis = -1)
    np.testing.assert_array_equal(arrays["hard_iron"], expected)


def test_the_magnetometer_reads_the_field_plus_hard_iron(files):
    """A silent, unfiltered magnetometer on the reference grid: S = I, so the
    reading is exactly B + h(t)."""
    _, arrays = _hard_iron_run(files)
    np.testing.assert_allclose(arrays["magnetometer"],
                               arrays["ideal_magnetic_field"] + arrays["hard_iron"],
                               rtol = 0, atol = 1e-12)


def test_without_hard_iron_the_artifact_has_no_hard_iron_array(files):
    assert "hard_iron" not in _generate(files).arrays


# ─── Gyroscope bias: the profile's drift, published as truth (§11.8) ─────────

BIAS = [0.01, -0.01, 0.005]                 # rad/s
DRIFT = [1.0e-3, -1.0e-3, -5.0e-4]           # rad/s per s; x and y reach
LIMIT = 0.012                               # rad/s, per axis: ±LIMIT at t = 2 s


def _biased_profile(files, name, **gyroscope):
    profile = _templates.profile()
    profile["config"]["sampling"]["aliasing"] = True
    profile["config"]["gyroscope"]["noise"] = {"kind": "silent"}
    profile["config"]["gyroscope"].update(gyroscope)
    return _document(files, f"{name}_p", profile)


def _biased_run(files, name = "biased", **gyroscope):
    return simulate(files["S"], _biased_profile(files, name, **gyroscope)).arrays


def test_a_drifting_bias_is_published_on_the_reference_grid(files):
    """bias + drift * t, clamped per axis at the limit: computed here from the
    profile's numbers, not from GyroscopeConfig."""
    arrays = _biased_run(files, bias = BIAS, bias_drift = DRIFT, bias_limit = LIMIT)
    t = arrays["t_reference"]
    expected = np.clip(np.asarray(BIAS) + np.outer(t, DRIFT), -LIMIT, LIMIT)
    assert arrays["gyro_bias_ref"].shape == (t.size, 3)
    np.testing.assert_allclose(arrays["gyro_bias_ref"], expected, rtol = 0,
                               atol = 1e-15)


def test_a_constant_bias_is_published_on_every_sample(files):
    arrays = _biased_run(files, bias = BIAS)
    np.testing.assert_array_equal(
        arrays["gyro_bias_ref"],
        np.tile(BIAS, (arrays["t_reference"].size, 1)))


def test_the_gyroscope_reads_the_rate_plus_the_published_bias(files):
    """A silent, unfiltered gyroscope on the reference grid reads exactly
    ω + b(t): the published bias is the one the device added."""
    arrays = _biased_run(files, bias = BIAS, bias_drift = DRIFT, bias_limit = LIMIT)
    np.testing.assert_allclose(arrays["gyroscope"],
                               arrays["ideal_angular_rate"] + arrays["gyro_bias_ref"],
                               rtol = 0, atol = 1e-15)


def test_without_a_bias_the_artifact_has_no_bias_array(files):
    assert "gyro_bias_ref" not in _generate(files).arrays


def test_truth_never_publishes_the_bias(files):
    """A device property: truth reads the profile for its sampling only."""
    profile = _biased_profile(files, "truth_bias", bias = BIAS)
    assert "gyro_bias_ref" not in truth(files["S"], profile).arrays


# ─── Dipoles: the disturbed field, and its share published as truth ──────────

def _dipole_run(files, enabled = True, name = "dipoles"):
    scenario = _templates.scenario()
    scenario["config"]["authored"]["dipoles"] = [
        {"centre": [0.1, 0.0, 0.0], "heading": 90.0, "dip": 0.0,
         "diameter": 0.02, "length": 0.1, "intensity": 2.0e5,
         "enabled": enabled}]
    return simulate(_document(files, name, scenario), files["I"])


def test_dipoles_are_published_and_in_the_ideal_field(files):
    run, plain = _dipole_run(files), _generate(files)
    arrays = run.arrays
    assert arrays["dipole_magnetic_field"].shape == arrays["position"].shape
    assert np.abs(arrays["dipole_magnetic_field"]).max() > 1.0
    assert not np.allclose(arrays["ideal_magnetic_field"],
                           plain.arrays["ideal_magnetic_field"])
    assert run.metadata["magnetic_reference"] == plain.metadata["magnetic_reference"]


def test_disabled_dipoles_publish_zeros_and_leave_the_field_alone(files):
    arrays, plain = _dipole_run(files, enabled = False).arrays, _generate(files).arrays
    np.testing.assert_array_equal(arrays["dipole_magnetic_field"], 0.0)
    np.testing.assert_array_equal(arrays["ideal_magnetic_field"],
                                  plain["ideal_magnetic_field"])


def test_without_dipoles_there_is_no_dipole_array(files):
    assert "dipole_magnetic_field" not in _generate(files).arrays


# ─── C5: rests are still in truth, noisy in the measurements ─────────────────

def _rest_run(files, name = "rest"):
    scenario = _templates.scenario()
    authored = scenario["config"]["authored"]
    t = [10.0 * i / 5 for i in range(6)]
    authored["position"] = {"t": t, "values": [[2.0 * i, 0.0, 0.0] for i in range(6)]}
    authored["attitude"] = {"t": t, "values": [[0.0, 0.0, 15.0 * i] for i in range(6)]}
    authored["rest"] = {"before": 3.0, "after": 2.0}
    scenario["config"].update(kinematic = "quintic", spline_order = 5,
                              attitude = "clamped_spline")
    return simulate(_document(files, name, scenario), files["I"])


def test_the_run_metadata_reports_how_still_the_rests_are(files):
    zero = {"peak_angular_rate": 0.0, "peak_acceleration": 0.0}
    assert _rest_run(files).metadata["rest_stillness"] == {
        "before": {"seconds": 3.0, **zero}, "after": {"seconds": 2.0, **zero}}


def test_the_rests_still_have_noise(files):
    arrays = _rest_run(files).arrays
    reference = arrays["t_reference"] < 3.0
    np.testing.assert_array_equal(arrays["ideal_angular_rate"][reference], 0.0)
    rest = arrays["t_gyroscope"] < 3.0
    assert np.all(arrays["gyroscope"][rest].std(axis = 0) > 0.0)


def test_without_a_rest_there_is_no_stillness(files):
    assert "rest_stillness" not in _generate(files).metadata