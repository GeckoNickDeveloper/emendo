"""
The compositions end to end (§10.2): truth and generate, each driven through
main() exactly as the shell drives it, into tmp_path, and read back from the
archive it wrote. Grid alignment (§10.5) is tested here on real grids until it
moves to emendo.bench with the harness (v1.3.0).

WHY THIS FILE EXISTS. Every stage these commands compose had its own tests, and
none of them noticed when the composition stopped working: Capabilities lost
library_versions() and the estimators gained a required magnetic_ref, and
nothing called the commands. These tests call the commands.

THE DOCUMENTS ARE studio's TEMPLATES: the smallest scenario and profile emendo
accepts, maintained in one place. Loading them needs no Flask.

NOT `integration`: core dependencies only.
"""

import json
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from emendo.capabilities import Capabilities
from emendo.cli import _evaluate, _output, main
from emendo.cli._main import load_scenario
from emendo.errors import ConfigurationError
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


def _truth(files, name = "t"):
    assert main(["truth", "-S", files["S"], "-I", files["I"],
                 "--out", str(files["dir"] / name)]) == 0
    return files["dir"] / f"{name}.zip"


def _generate(files, name = "g", seed = 7):
    assert main(["generate", "-S", files["S"], "-I", files["I"],
                 "--seed", str(seed), "--out", str(files["dir"] / name)]) == 0
    return files["dir"] / f"{name}.zip"

# ─── truth ─────────────────────────────────────────────────────────────────────

def test_truth_writes_a_zip_and_prints_its_path(files, capsys):
    written = _truth(files)
    assert written.is_file()
    assert capsys.readouterr().out.strip() == str(written)


def test_truth_has_both_halves_and_no_devices(files):
    arrays, _ = _output.read(_truth(files))
    assert {"quat_ref", "ideal_specific_force", "ideal_magnetic_field"} <= set(arrays)
    assert not {"accelerometer", "gyroscope", "magnetometer"} & set(arrays)


def test_the_out_suffix_is_always_zip(files):
    main(["truth", "-S", files["S"], "-I", files["I"],
          "--out", str(files["dir"] / "named.npz")])
    assert (files["dir"] / "named.zip").is_file()


# ─── generate ──────────────────────────────────────────────────────────────────

def test_generate_adds_every_channel_on_its_own_grid(files):
    arrays, metadata = _output.read(_generate(files))
    for channel in ("accelerometer", "gyroscope", "magnetometer"):
        assert arrays[channel].shape == (arrays[f"t_{channel}"].size, 3)
    assert metadata["seed"] == 7


def test_the_same_seed_is_the_same_run(files):
    first, _ = _output.read(_generate(files, "a", seed = 3))
    again, _ = _output.read(_generate(files, "b", seed = 3))
    other, _ = _output.read(_generate(files, "c", seed = 4))
    assert all(np.array_equal(first[name], again[name]) for name in first)
    assert not np.array_equal(first["gyroscope"], other["gyroscope"])


# ─── Output metadata (§4.8, §13.4, §13.5) ──────────────────────────────────────

@pytest.mark.parametrize("command", ["truth", "generate"])
def test_metadata_carries_what_a_consumer_cannot_recover(files, command):
    _, metadata = _output.read(_truth(files) if command == "truth"
                               else _generate(files))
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
    _, metadata = _output.read(_generate(files))
    assert metadata["library_versions"] == Capabilities.library_versions()


def test_the_magnetic_reference_is_the_field_at_the_anchor(files):
    truth = GroundTruth(Generator(load_scenario(files["S"]).config))
    reference = truth.magnetic_reference
    assert reference.shape == (3,)
    assert np.array_equal(reference,
                          truth.generator.magnetic(np.zeros((1, 3)))[0])
    _, metadata = _output.read(_generate(files))
    assert metadata["magnetic_reference"] == [float(v) for v in reference]


def test_the_metadata_is_plain_json(files):
    with zipfile.ZipFile(_generate(files)) as archive:
        json.loads(archive.read(_output.METADATA_MEMBER))

# ─── Errors ────────────────────────────────────────────────────────────────────

def test_a_missing_scenario_file_is_exit_2(files, capsys):
    assert main(["truth", "-S", str(files["dir"] / "nope.json"), "-I", files["I"],
                 "--out", str(files["dir"] / "t")]) == 2
    assert "nope.json" in capsys.readouterr().err


def test_a_scenario_emendo_rejects_is_exit_2_naming_the_file(files, capsys):
    document = _templates.scenario()
    document["config"]["kinematic"] = "no-such-interpolant"
    broken = files["dir"] / "broken.json"
    broken.write_text(json.dumps(document), encoding = "utf-8")
    assert main(["truth", "-S", str(broken), "-I", files["I"],
                 "--out", str(files["dir"] / "t")]) == 2
    assert "broken.json" in capsys.readouterr().err

# ─── alignment: multi-rate grid (B1 / C1, then multi-rate scoring) ───────────

_SENSORS = ("accelerometer", "gyroscope", "magnetometer")


def _stamped_run(files, oversampling, decimations, name = "aligned"):
    """
    A generated run whose every value array is replaced by its own time column.

    Real grids, from the real device pipeline; fake values. After alignment
    every value says WHICH sample was picked, which is the whole claim.
    """
    profile = _templates.profile()
    profile["config"]["sampling"]["oversampling"] = oversampling
    for sensor, decimation in zip(_SENSORS, decimations):
        profile["config"][sensor]["decimation"] = decimation
    path = files["dir"] / f"{name}_profile.json"
    path.write_text(json.dumps(profile), encoding = "utf-8")
    assert main(["generate", "-S", files["S"], "-I", str(path),
                 "--out", str(files["dir"] / name)]) == 0
    arrays, _ = _output.read(files["dir"] / f"{name}.zip")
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
    t, *channels, quat_ref, acceleration = _evaluate.align(arrays, "repeat")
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
    t, *channels, _, _ = _evaluate.align(arrays, "skip")
    for sensor, values in zip(_SENSORS, channels):
        taken = ~np.isnan(values).any(axis = 1)
        assert taken.sum() == arrays[f"t_{sensor}"].size
        np.testing.assert_allclose(values[taken][:, 0], t[taken], rtol = 0,
                                   atol = 1e-9)
        np.testing.assert_allclose(t[taken], arrays[f"t_{sensor}"], rtol = 0,
                                   atol = 1e-9)


def test_the_fastest_channel_sets_the_grid(files):
    arrays = _stamped_run(files, 1, (2, 1, 2))
    t, *_ = _evaluate.align(arrays)
    np.testing.assert_array_equal(t, arrays["t_gyroscope"])


@pytest.mark.parametrize("decimations", [(2, 3, 2), (3, 2, 2), (2, 2, 3)])
def test_grids_that_do_not_nest_are_refused(files, decimations):
    with pytest.raises(ConfigurationError, match = "decimation") as caught:
        _evaluate.align(_stamped_run(files, 1, decimations))
    assert "rate_divisor" not in str(caught.value)


def test_a_reference_that_does_not_nest_is_refused(files):
    arrays = _stamped_run(files, 1, (1, 1, 1))
    arrays["t_reference"] = arrays["t_reference"] + 1e-6
    with pytest.raises(ConfigurationError, match = "reference"):
        _evaluate.align(arrays)


def test_an_unknown_missing_mode_is_refused(files):
    with pytest.raises(ConfigurationError, match = "missing"):
        _evaluate.align(_stamped_run(files, 1, (1, 1, 1)), "interpolate")
 
# ─── python -m emendo.cli (C11) ───────────────────────────────────────────────

def _module(*arguments):
    return subprocess.run([sys.executable, "-m", "emendo.cli", *arguments],
                          capture_output = True, text = True, check = False)


def test_python_m_prints_the_same_usage_as_the_entry_point(capsys, monkeypatch):
    # argparse wraps to the terminal's width: in process that is the real
    # terminal, in the subprocess a pipe (80). COLUMNS wins over both, and the
    # subprocess inherits it.
    monkeypatch.setenv("COLUMNS", "80")
    with pytest.raises(SystemExit):
        main(["--help"])
    expected = capsys.readouterr().out
    completed = _module("--help")
    assert completed.returncode == 0
    assert completed.stdout == expected


def test_python_m_runs_without_the_double_import_warning():
    assert "RuntimeWarning" not in _module("--help").stderr


def test_python_m_writes_the_same_truth_as_the_entry_point(files):
    reference = _truth(files, name = "entry")
    completed = _module("truth", "-S", files["S"], "-I", files["I"],
                        "--out", str(files["dir"] / "module"))
    assert completed.returncode == 0, completed.stderr
    expected, _ = _output.read(reference)
    actual, _ = _output.read(files["dir"] / "module.zip")
    assert set(actual) == set(expected)
    for name in expected:
        np.testing.assert_array_equal(actual[name], expected[name])


def test_python_m_returns_the_entry_points_exit_status(files):
    completed = _module("truth", "-S", str(files["dir"] / "nope.json"),
                        "-I", files["I"], "--out", str(files["dir"] / "t"))
    assert completed.returncode == 2
    assert "nope.json" in completed.stderr

# ─── C7: single-noise profiles reproduce their arrays bit for bit ────────────

#: Digests of a run generated BEFORE compounds and drift existed, keyed by the
#: (numpy, scipy) versions they were recorded with: bit-identical output is
#: promised only for identical library versions (§13.5). To add a row, run
#: `python tests/test_cli.py` on the code to be protected and paste its output.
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


def _golden_digests(directory) -> dict:
    """Generate the golden run in `directory` and digest each device's array."""
    import hashlib
    from pathlib import Path
    directory = Path(directory)
    scenario, profile = directory / "scenario.json", directory / "golden.json"
    scenario.write_text(json.dumps(_templates.scenario()), encoding = "utf-8")
    profile.write_text(json.dumps(_golden_profile()), encoding = "utf-8")
    assert main(["generate", "-S", str(scenario), "-I", str(profile),
                 "--seed", "7", "--out", str(directory / "golden")]) == 0
    arrays, _ = _output.read(directory / "golden.zip")
    return {sensor: hashlib.sha256(
                np.ascontiguousarray(arrays[sensor]).tobytes()).hexdigest()
            for sensor in ("accelerometer", "gyroscope", "magnetometer")}


def test_a_single_noise_profile_reproduces_its_arrays_bit_for_bit(tmp_path):
    versions = _versions()
    if versions not in _GOLDEN:
        pytest.skip(f"no golden digests recorded for numpy {versions[0]} / "
                    f"scipy {versions[1]}; run `python tests/test_cli.py`")
    assert _golden_digests(tmp_path) == _GOLDEN[versions]


if __name__ == "__main__":
    import contextlib, io, tempfile
    with tempfile.TemporaryDirectory() as scratch, \
            contextlib.redirect_stdout(io.StringIO()):
        digests = _golden_digests(scratch)
    print(f"    {_versions()!r}: {{")
    for sensor, digest in digests.items():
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
    paths = files["dir"] / f"{name}_s.json", files["dir"] / f"{name}_p.json"
    paths[0].write_text(json.dumps(scenario), encoding = "utf-8")
    paths[1].write_text(json.dumps(profile), encoding = "utf-8")
    assert main(["generate", "-S", str(paths[0]), "-I", str(paths[1]),
                 "--out", str(files["dir"] / name)]) == 0
    arrays, _ = _output.read(files["dir"] / f"{name}.zip")
    return scenario, arrays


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
    arrays, _ = _output.read(_generate(files))
    assert "hard_iron" not in arrays

# ─── Gyroscope bias: the profile's drift, published as truth (§11.8) ─────────

BIAS = [0.01, -0.01, 0.005]                 # rad/s
DRIFT = [1.0e-3, -1.0e-3, -5.0e-4]           # rad/s per s; x and y reach
LIMIT = 0.012                               # rad/s, per axis: ±LIMIT at t = 2 s


def _biased_profile(files, name, **gyroscope):
    profile = _templates.profile()
    profile["config"]["sampling"]["aliasing"] = True
    profile["config"]["gyroscope"]["noise"] = {"kind": "silent"}
    profile["config"]["gyroscope"].update(gyroscope)
    path = files["dir"] / f"{name}_p.json"
    path.write_text(json.dumps(profile), encoding = "utf-8")
    return str(path)


def _biased_run(files, name = "biased", **gyroscope):
    profile = _biased_profile(files, name, **gyroscope)
    assert main(["generate", "-S", files["S"], "-I", profile,
                 "--out", str(files["dir"] / name)]) == 0
    arrays, _ = _output.read(files["dir"] / f"{name}.zip")
    return arrays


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
    arrays, _ = _output.read(_generate(files))
    assert "gyro_bias_ref" not in arrays


def test_truth_never_publishes_the_bias(files):
    """A device property: truth reads the profile for its sampling only."""
    profile = _biased_profile(files, "truth_bias", bias = BIAS)
    assert main(["truth", "-S", files["S"], "-I", profile,
                 "--out", str(files["dir"] / "truth_bias")]) == 0
    arrays, _ = _output.read(files["dir"] / "truth_bias.zip")
    assert "gyro_bias_ref" not in arrays

# ─── Dipoles: the disturbed field, and its share published as truth ──────────

def _dipole_run(files, enabled = True, name = "dipoles"):
    scenario = _templates.scenario()
    scenario["config"]["authored"]["dipoles"] = [
        {"centre": [0.1, 0.0, 0.0], "heading": 90.0, "dip": 0.0,
         "diameter": 0.02, "length": 0.1, "intensity": 2.0e5,
         "enabled": enabled}]
    path = files["dir"] / f"{name}.json"
    path.write_text(json.dumps(scenario), encoding = "utf-8")
    assert main(["generate", "-S", str(path), "-I", files["I"],
                 "--out", str(files["dir"] / name)]) == 0
    return _output.read(files["dir"] / f"{name}.zip")


def test_dipoles_are_published_and_in_the_ideal_field(files):
    arrays, metadata = _dipole_run(files)
    plain, plain_metadata = _output.read(_generate(files))
    assert arrays["dipole_magnetic_field"].shape == arrays["position"].shape
    assert np.abs(arrays["dipole_magnetic_field"]).max() > 1.0
    assert not np.allclose(arrays["ideal_magnetic_field"],
                           plain["ideal_magnetic_field"])
    assert metadata["magnetic_reference"] == plain_metadata["magnetic_reference"]


def test_disabled_dipoles_publish_zeros_and_leave_the_field_alone(files):
    arrays, _ = _dipole_run(files, enabled = False)
    plain, _ = _output.read(_generate(files))
    np.testing.assert_array_equal(arrays["dipole_magnetic_field"], 0.0)
    np.testing.assert_array_equal(arrays["ideal_magnetic_field"],
                                  plain["ideal_magnetic_field"])


def test_without_dipoles_there_is_no_dipole_array(files):
    arrays, _ = _output.read(_generate(files))
    assert "dipole_magnetic_field" not in arrays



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
    path = files["dir"] / f"{name}.json"
    path.write_text(json.dumps(scenario), encoding = "utf-8")
    assert main(["generate", "-S", str(path), "-I", files["I"],
                 "--out", str(files["dir"] / name)]) == 0
    return _output.read(files["dir"] / f"{name}.zip")


def test_the_run_metadata_reports_how_still_the_rests_are(files):
    _, metadata = _rest_run(files)
    zero = {"peak_angular_rate": 0.0, "peak_acceleration": 0.0}
    assert metadata["rest_stillness"] == {"before": {"seconds": 3.0, **zero},
                                          "after": {"seconds": 2.0, **zero}}


def test_the_rests_still_have_noise(files):
    arrays, _ = _rest_run(files)
    reference = arrays["t_reference"] < 3.0
    np.testing.assert_array_equal(arrays["ideal_angular_rate"][reference], 0.0)
    rest = arrays["t_gyroscope"] < 3.0
    assert np.all(arrays["gyroscope"][rest].std(axis = 0) > 0.0)


def test_without_a_rest_there_is_no_stillness(files):
    _, metadata = _output.read(_generate(files))
    assert "rest_stillness" not in metadata