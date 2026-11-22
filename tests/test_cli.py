"""
The four compositions end to end (§10.2): truth, generate, evaluate, run —
each driven through main() exactly as the shell drives it, into tmp_path, and
read back from the archive it wrote.

WHY THIS FILE EXISTS. Every stage these commands compose had its own tests, and
none of them noticed when the composition stopped working: Capabilities lost
library_versions() and the estimators gained a required magnetic_ref, and
nothing called the commands. These tests call the commands.

ONE REAL ESTIMATOR (ruling). Driving filters is evaluate's job, so a fake would
test a different program; one is enough because the estimators' own suite
covers each filter. It is the registry's first name, not a literal here, so a
rename cannot leave this file testing nothing. Scores are never asserted —
that is the estimators' suite's business — only the report's shape.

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

from emendo import metrics
from emendo.ahrs import EstimatorRegistry
from emendo.capabilities import Capabilities
from emendo.cli import _evaluate, _output, main
from emendo.cli._main import load_scenario
from emendo.errors import ConfigurationError
from emendo.sensors import GroundTruth
from emendo.sensors.generators import Generator
from emendo.studio import _templates

ESTIMATOR = EstimatorRegistry.names()[0]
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


def _rewrite_metadata(path, change):
    """Copy an archive with its metadata changed: a run another tool wrote."""
    arrays, metadata = _output.read(path)
    change(metadata)
    return _output.write(path.with_name(f"edited_{path.name}"), arrays, metadata)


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


# ─── evaluate ──────────────────────────────────────────────────────────────────

def test_evaluate_scores_an_estimator(files, capsys):
    run = _generate(files)
    capsys.readouterr()
    out = files["dir"] / "report"
    assert main(["evaluate", str(run), "-E", ESTIMATOR, "--out", str(out)]) == 0
    report = json.loads((files["dir"] / "report.json").read_text())
    assert report["samples"] > 0 and report["seed"] == 7
    result = report["estimators"][ESTIMATOR]
    assert result["version"]
    assert {"total", "tilt", "heading", "convergence_time", "steady_state",
            "static_error", "dynamic_error"} <= set(result)
    assert ESTIMATOR in capsys.readouterr().out



def test_evaluate_reports_the_blind_axis_split(files):
    """C4: magnitudes summarized like every other error, the signed mean apart,
    all in degrees in the file."""
    run = _generate(files)
    out = files["dir"] / "report"
    assert main(["evaluate", str(run), "-E", ESTIMATOR, "--out", str(out)]) == 0
    result = json.loads((files["dir"] / "report.json").read_text())[
        "estimators"][ESTIMATOR]
    for key in ("blind_axis", "corrected_axes"):
        assert list(result[key]) == list(metrics.ORDER)
        assert all(value >= 0.0 for value in result[key].values())
    assert isinstance(result["blind_axis_bias"], float)
    assert abs(result["blind_axis_bias"]) <= result["blind_axis"]["max"] + 1e-9
    assert result["blind_axis"]["max"] <= result["total"]["max"] + 1e-9

def test_evaluate_configures_each_estimator_with_the_runs_field(files,
                                                               monkeypatch):
    """The value handed over is the one `generate` published — nothing
    recomputed on the evaluating side (§1.3)."""
    run = _generate(files)
    seen = []
    real = EstimatorRegistry.resolve

    def spying(name):
        cls = real(name)
        def build(**kwargs):
            seen.append(kwargs["magnetic_ref"])
            return cls(**kwargs)
        return build

    monkeypatch.setattr(EstimatorRegistry, "resolve", staticmethod(spying))
    _evaluate.command(run, [ESTIMATOR], dynamic_threshold = 1.0)
    _, metadata = _output.read(run)
    assert np.array_equal(seen[0], metadata["magnetic_reference"])


def test_evaluate_refuses_a_truth_only_run(files, capsys):
    assert main(["evaluate", str(_truth(files)), "-E", ESTIMATOR]) == 2
    assert "truth-only" in capsys.readouterr().err


def test_evaluate_refuses_a_run_without_a_magnetic_reference(files, capsys):
    run = _rewrite_metadata(_generate(files),
                            lambda metadata: metadata.pop("magnetic_reference"))
    assert main(["evaluate", str(run), "-E", ESTIMATOR]) == 2
    err = capsys.readouterr().err
    assert "magnetic_reference" in err and "Traceback" not in err


def test_the_missing_reference_is_a_configuration_error(files):
    with pytest.raises(ConfigurationError):
        _evaluate.magnetic_reference(files["dir"] / "x.zip", {})


@pytest.mark.parametrize("command", ["evaluate", "run"])
def test_an_unknown_estimator_is_an_argument_error(files, capsys, command):
    """A CLI error (ruling): argparse's exit 2, naming what is registered,
    before anything is read or generated."""
    argv = (["evaluate", str(files["dir"] / "never.zip")] if command == "evaluate"
            else ["run", "-S", files["S"], "-I", files["I"],
                  "--out", str(files["dir"] / "never")])
    with pytest.raises(SystemExit) as raised:
        main([*argv, "-E", "no-such-filter"])
    assert raised.value.code == 2
    err = capsys.readouterr().err
    assert "no-such-filter" in err
    assert all(name in err for name in EstimatorRegistry.names())
    assert not (files["dir"] / "never.zip").exists()


# ─── run ───────────────────────────────────────────────────────────────────────

def _run(files, *extra, name = "whole"):
    return main(["run", "-S", files["S"], "-I", files["I"], "-E", ESTIMATOR,
                 "--out", str(files["dir"] / name), *extra])


def test_run_writes_the_report_and_drops_the_run(files):
    assert _run(files) == 0
    assert (files["dir"] / "whole.json").is_file()
    assert not (files["dir"] / "whole.zip").exists()


def test_keep_run_keeps_the_run(files):
    assert _run(files, "--keep-run") == 0
    assert (files["dir"] / "whole.zip").is_file()


def test_run_is_generate_then_evaluate(files):
    """A composition, not a fifth path (§10.2): the same numbers either way."""
    _run(files, "--seed", "5", name = "composed")
    run = _generate(files, "apart", seed = 5)
    main(["evaluate", str(run), "-E", ESTIMATOR,
          "--out", str(files["dir"] / "apart")])
    composed = json.loads((files["dir"] / "composed.json").read_text())
    apart = json.loads((files["dir"] / "apart.json").read_text())
    assert composed["estimators"] == apart["estimators"]


def _failing_evaluate(monkeypatch):
    def fail(*args, **kwargs):
        raise ConfigurationError("evaluation failed on purpose")
    monkeypatch.setattr(_evaluate, "command", fail)


def test_a_failed_run_leaves_nothing_behind(files, monkeypatch):
    _failing_evaluate(monkeypatch)
    assert _run(files) == 2
    assert not (files["dir"] / "whole.zip").exists()
    assert not (files["dir"] / "whole.json").exists()


def test_a_failed_run_with_keep_run_keeps_the_half_that_succeeded(files,
                                                                 monkeypatch):
    _failing_evaluate(monkeypatch)
    assert _run(files, "--keep-run") == 2
    assert (files["dir"] / "whole.zip").is_file()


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


# ─── evaluate: multi-rate grid (B1 / C1, then multi-rate scoring) ───────────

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


# ─── evaluate: skip refuses what a source cannot do without ───────────────────

ALL = ["complementary", "madgwick", "ekf", "mahony", "saam"]


def _multirate(files, decimations, name):
    profile = _templates.profile()
    for sensor, decimation in zip(_SENSORS, decimations):
        profile["config"][sensor]["decimation"] = decimation
    path = files["dir"] / f"{name}.json"
    path.write_text(json.dumps(profile), encoding = "utf-8")
    assert main(["generate", "-S", files["S"], "-I", str(path),
                 "--out", str(files["dir"] / name)]) == 0
    return files["dir"] / f"{name}.zip"


@pytest.mark.parametrize("decimations, refused", [
    ((1, 1, 2), {"complementary": "mag", "saam": "mag"}),
    ((2, 1, 1), {"complementary": "accel", "saam": "accel", "ekf": "accel"}),
    ((1, 2, 1), {"complementary": "gyro", "madgwick": "gyro", "ekf": "gyro",
                 "mahony": "gyro"}),
])
def test_skip_refuses_exactly_what_each_source_lacks(files, decimations, refused):
    report = _evaluate.command(_multirate(files, decimations, "skip"), ALL,
                               missing = "skip")
    for name, result in report["estimators"].items():
        if name in refused:
            assert result == {"version": result["version"],
                              "refused": f"skip unsupported: {refused[name]}"}
        else:
            assert "refused" not in result and "total" in result


def test_repeat_scores_everyone(files):
    report = _evaluate.command(_multirate(files, (1, 2, 2), "repeat"), ALL)
    assert all("total" in result for result in report["estimators"].values())


def test_on_one_grid_skip_and_repeat_are_the_same(files):
    run = _generate(files)
    skip = _evaluate.command(run, ALL, missing = "skip")["estimators"]
    repeat = _evaluate.command(run, ALL, missing = "repeat")["estimators"]
    # Through JSON: a convergence_time that never happened is NaN, and
    # NaN != NaN in a plain dict comparison.
    assert json.dumps(skip, sort_keys = True) == json.dumps(repeat, sort_keys = True)


def test_the_report_records_the_mode_and_every_delay(files):
    run = _multirate(files, (1, 1, 2), "delays")
    report = _evaluate.command(run, ["madgwick"], missing = "skip")
    _, metadata = _output.read(run)
    assert report["missing"] == "skip"
    assert report["group_delay"] == {
        sensor: metadata["devices"][sensor]["group_delay_seconds"]
        for sensor in _SENSORS}


def test_the_cli_passes_missing_through_and_shows_refusals(files, capsys):
    run = _multirate(files, (1, 1, 2), "cli")
    out = files["dir"] / "cli_report"
    assert main(["evaluate", str(run), "-E", "saam", "-E", "madgwick",
                 "--missing", "skip", "--out", str(out)]) == 0
    assert "refused (skip unsupported: mag)" in capsys.readouterr().out
    written = json.loads((files["dir"] / "cli_report.json").read_text())
    assert written["missing"] == "skip"
    assert written["estimators"]["saam"]["refused"] == "skip unsupported: mag"


def test_an_unknown_missing_mode_is_an_argparse_error(files):
    with pytest.raises(SystemExit):
        main(["evaluate", str(_generate(files)), "-E", "saam",
              "--missing", "interpolate"])
        
        
        
# ─── python -m emendo.cli (C11) ───────────────────────────────────────────────

def _module(*arguments):
    return subprocess.run([sys.executable, "-m", "emendo.cli", *arguments],
                          capture_output = True, text = True, check = False)


def test_python_m_prints_the_same_usage_as_the_entry_point(capsys):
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