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
import zipfile

import numpy as np
import pytest

from emendo.ahrs import EstimatorRegistry
from emendo.capabilities import Capabilities
from emendo.cli import _evaluate, _output, main
from emendo.cli.__main__ import load_scenario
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