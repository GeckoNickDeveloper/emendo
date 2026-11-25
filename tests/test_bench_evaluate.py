"""
evaluate (v1.3.0): the harness, its refusals, and the report and series it
produces. The filters are private instruments (tests/_filters.py): emendo
ships none.

THE INTEGRATOR TEST IS THE POINT. A gyro integrator warm-started from the truth,
on a noiseless constant-rate run with three different grids, reproduces
quat_ref to floating-point tolerance. An off-by-one anywhere in alignment, the
start index or dt would show as a whole sample's worth of rotation.

NOT `integration`: core dependencies only.
"""

import json
import zipfile

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from _filters import Claimant, GyroIntegrator, IDENTITY, Recorder, Refuser
from emendo import metrics
from emendo.bench import Cold, Warm, evaluate, simulate
from emendo.bench import _align, _artifact
from emendo.constants import enumerations, ranges
from emendo.errors import ConfigurationError, ConstraintViolationError
from emendo.studio import _templates

SPEC_ORDER = ["name", "version", "params", "total", "tilt", "heading", "blind_axis",
              "corrected_axes", "roll", "pitch", "yaw", "gimbal_excluded",
              "blind_axis_bias", "convergence_time", "steady_state",
              "static_error", "dynamic_error", "disturbances"]


def _profile(decimations = (2, 1, 4), **gyroscope):
    """Silent, unfiltered, oversampled by 4: the gyroscope fastest by default."""
    profile = _templates.profile()
    config = profile["config"]
    config["sampling"].update(aliasing = True, oversampling = 4)
    for device, decimation in zip(("accelerometer", "gyroscope", "magnetometer"),
                                  decimations):
        config[device].update(noise = {"kind": "silent"}, decimation = decimation)
    config["gyroscope"].update(gyroscope)
    return profile


def _turning(**authored):
    """A constant 9 deg/s yaw, no rest."""
    scenario = _templates.scenario()
    scenario["config"]["authored"]["attitude"]["values"] = \
        [[0.0, 0.0, 30.0 * i] for i in range(4)]
    scenario["config"]["authored"].update(authored)
    return scenario


def _resting():
    """3 s of rest, then motion: position, yaw and a quintic stop at both ends."""
    scenario = _templates.scenario()
    authored = scenario["config"]["authored"]
    t = [10.0 * i / 5 for i in range(6)]
    authored["position"] = {"t": t, "values": [[2.0 * i, 0.0, 0.0] for i in range(6)]}
    authored["attitude"] = {"t": t, "values": [[0.0, 0.0, 15.0 * i] for i in range(6)]}
    authored["rest"] = {"before": 3.0}
    scenario["config"].update(kinematic = "quintic", spline_order = 5,
                              attitude = "clamped_spline")
    return scenario


@pytest.fixture
def make(tmp_path):
    """make(scenario, profile, seed) -> a Run, through real files."""
    def build(scenario = None, profile = None, seed = 0):
        paths = tmp_path / "s.json", tmp_path / "p.json"
        paths[0].write_text(json.dumps(scenario or _templates.scenario()))
        paths[1].write_text(json.dumps(profile or _profile()))
        return simulate(*paths, seed = seed)
    return build


@pytest.fixture
def turning(make):
    return make(_turning())


@pytest.fixture
def resting(make):
    return make(_resting())


def _aligned(run, missing = "repeat"):
    return _align.align(dict(run.arrays), missing)


def _class(base = Recorder, **declared):
    return type("Probe", (base,), declared)


# ─── The integrator: grid alignment, end to end ───────────────────────────────

@pytest.mark.parametrize("missing", enumerations.Missing.MODES)
@pytest.mark.parametrize("decimations", [(1, 1, 1), (2, 1, 4), (4, 2, 2)])
def test_a_warm_integrator_reproduces_the_truth(make, missing, decimations):
    run = make(_turning(), _profile(decimations))
    result = evaluate(GyroIntegrator(), run, start = Warm(), missing = missing)
    entry = result.report["estimators"]["integrator"]
    assert "refused" not in entry, entry
    assert entry["total"]["max"] < 1e-9                  # degrees
    t, *_ = _aligned(run)
    assert result.t.size == t.size


def test_a_warm_offset_is_the_error_at_the_start_and_after(turning):
    """The integrator carries a world-frame offset unchanged: q_est⁻¹·q_ref
    stays q_off while the body turns."""
    result = evaluate(GyroIntegrator(), turning,
                      start = Warm(offset = ([0.0, 0.0, 1.0], 5.0)))
    series = result.series["integrator"]
    np.testing.assert_allclose(np.degrees(series["total"]), 5.0, atol = 1e-9)
    np.testing.assert_allclose(np.degrees(series["heading"]), 5.0, atol = 1e-9)
    np.testing.assert_allclose(np.degrees(series["tilt"]), 0.0, atol = 1e-5)
    assert result.report["start"] == {"kind": "warm",
                                      "offset": [[0.0, 0.0, 1.0], 5.0], "at": 0.0}


# ─── Starts ────────────────────────────────────────────────────────────────────

def test_a_cold_start_needs_a_rest(turning):
    with pytest.raises(ConfigurationError, match = "rest"):
        evaluate(Recorder(), turning)


def test_a_cold_filter_sees_the_rest_once_then_every_sample_once(resting):
    """The rest as one block, ending at the start index; then each later sample
    exactly once, in order, with dt the step between them."""
    recorder = Recorder()
    result = evaluate(recorder, resting)
    t, accel, gyro, mag, _, _ = _aligned(resting)
    k = int(np.searchsorted(t, 3.0 + 1e-9)) - 1

    kind, env, block_t, *block = recorder.calls[0]
    assert kind == "cold"
    np.testing.assert_array_equal(block_t, t[:k + 1])
    for given, values in zip(block, (accel, gyro, mag)):
        np.testing.assert_array_equal(given, values[:k + 1])
    np.testing.assert_array_equal(env.magnetic_reference,
                                  resting.metadata["magnetic_reference"])
    assert env.gravity_magnitude == resting.metadata["gravity_magnitude"]

    updates = recorder.calls[1:]
    assert len(updates) == t.size - 1 - k
    np.testing.assert_allclose([call[1] for call in updates], np.diff(t[k:]))
    np.testing.assert_array_equal(np.array([call[3] for call in updates]),
                                  gyro[k + 1:])
    assert result.report["start"]["at"] == pytest.approx(3.0)
    assert result.t[0] == 0.0 and result.t.size == t.size - k


def test_a_warm_filter_skips_the_rest_and_starts_from_the_truth(resting):
    recorder = Recorder()
    evaluate(recorder, resting, start = Warm())
    t, *_, quat_ref, _ = _aligned(resting)
    k = int(np.searchsorted(t, 3.0 + 1e-9)) - 1
    kind, _, q0 = recorder.calls[0]
    assert kind == "warm"
    np.testing.assert_array_equal(q0, quat_ref[0])
    assert len(recorder.calls) - 1 == t.size - 1 - k


def test_a_start_must_be_cold_or_warm(resting):
    with pytest.raises(TypeError, match = "start"):
        evaluate(Recorder(), resting, start = "cold")


def test_a_start_re_initialises_the_filter(resting):
    """The same instance scored twice gives the same answer: no reset() needed."""
    integrator = GyroIntegrator()
    first = evaluate(integrator, resting, start = Warm()).report
    again = evaluate(integrator, resting, start = Warm()).report
    assert json.dumps(first["estimators"]) == json.dumps(again["estimators"])


# ─── What a filter is handed ───────────────────────────────────────────────────

@pytest.mark.parametrize("missing", enumerations.Missing.MODES)
def test_a_channel_outside_uses_is_always_none(resting, missing):
    recorder = _class(USES = frozenset({"gyro"}), SKIPPABLE = frozenset({"gyro"}))()
    evaluate(recorder, resting, missing = missing)
    _, _, _, accel, gyro, mag = recorder.calls[0]
    assert accel is None and mag is None and gyro is not None
    assert all(call[2] is None and call[4] is None for call in recorder.calls[1:])


def test_under_skip_an_untaken_sample_arrives_as_none(make):
    run = make(_resting(), _profile((2, 1, 4)))
    recorder = Recorder()
    evaluate(recorder, run, missing = "skip")
    t, accel, *_ = _aligned(run, "skip")
    k = int(np.searchsorted(t, 3.0 + 1e-9)) - 1
    taken = [call[2] is not None for call in recorder.calls[1:]]
    assert taken == (~np.isnan(accel[k + 1:]).any(axis = 1)).tolist()
    assert not all(taken) and any(taken)


def test_the_inputs_are_read_only(resting):
    class Writer(Recorder):
        def update(self, dt, accel, gyro, mag):
            gyro[0] = 0.0
    with pytest.raises(ValueError, match = "read-only"):
        evaluate(Writer(), resting)


def test_an_exception_from_the_filter_propagates(resting):
    class Broken(Recorder):
        def update(self, dt, accel, gyro, mag):
            raise RuntimeError("the filter's own bug")
    with pytest.raises(RuntimeError, match = "own bug"):
        evaluate(Broken(), resting)


# ─── Refusals ──────────────────────────────────────────────────────────────────

def test_a_warm_start_without_warm_start_is_refused(resting):
    entry = evaluate(Refuser(), resting, start = Warm()).report["estimators"]["refuser"]
    assert entry == {"name": "refuser", "version": "test", "params": {},
                     "start": {"kind": "warm", "offset": None},
                     "refused": "warm start unsupported"}


def test_skip_refuses_a_gap_the_filter_cannot_skip(make):
    run = make(_resting(), _profile((2, 1, 4)))
    entry = evaluate(Refuser(), run, missing = "skip").report["estimators"]["refuser"]
    assert entry["refused"] == "skip unsupported: accel, mag"
    scored = evaluate(Refuser(), run, missing = "repeat").report["estimators"]
    assert "total" in scored["refuser"]


def test_on_one_grid_skip_and_repeat_are_the_same(make):
    run = make(_resting(), _profile((1, 1, 1)))
    reports = [evaluate([Refuser(), GyroIntegrator()], run,
                        missing = missing).report["estimators"]
               for missing in enumerations.Missing.MODES]
    assert json.dumps(reports[0]) == json.dumps(reports[1])


@pytest.mark.parametrize("answer, at", [
    ([0.0, 0.0, 0.0, 0.0], "0 s"), ([np.nan, 0, 0, 1], "0 s"), ([1.0, 0, 0], "0 s")])
def test_an_answer_that_is_not_an_attitude_is_refused(resting, answer, at):
    quiet = _class(params = property(lambda self: {}))     # params stay valid JSON
    entry = evaluate(quiet(answer = answer), resting).report["estimators"]
    assert entry["recorder"]["refused"] == f"invalid estimate at t={at}"


def test_a_non_unit_quaternion_is_normalised(make):
    static = make()                       # the template: identity throughout
    result = evaluate(Recorder(answer = 2.0 * IDENTITY), static, start = Warm())
    assert result.report["estimators"]["recorder"]["total"]["max"] == 0.0


@pytest.mark.parametrize("claim, reason", [
    ({"bias": [0.0, np.nan, 0.0]}, "invalid bias at t=0 s"),
    ({"covariance": np.eye(2)}, "invalid covariance at t=0 s"),
    ({"covariance": np.diag([1e-3, 1e-3, 0.0])}, "invalid covariance: P is singular"),
])
def test_a_malformed_claim_is_refused(resting, claim, reason):
    entry = evaluate(Claimant(**claim), resting).report["estimators"]["claimant"]
    assert entry["refused"].startswith(reason)


# ─── Labels, versions, params ──────────────────────────────────────────────────

def test_labels_come_from_the_dict_else_the_name(resting):
    report = evaluate({"a": Recorder(), "b": Recorder()}, resting).report
    assert list(report["estimators"]) == ["a", "b"]
    report = evaluate([Recorder(), Recorder(name = "other")], resting).report
    assert list(report["estimators"]) == ["recorder", "other"]
    assert report["estimators"]["other"]["name"] == "other"


def test_a_repeated_label_is_refused(resting):
    with pytest.raises(ValueError, match = "'recorder' is used twice"):
        evaluate([Recorder(), Recorder()], resting)


@pytest.mark.parametrize("label", ["", "a/b", "a b", "a__b", "ü", 3])
def test_a_label_must_name_a_file(resting, label):
    with pytest.raises(ValueError, match = "label"):
        evaluate({label: Recorder()}, resting)


@pytest.mark.parametrize("estimators, error", [
    ([], ValueError), ({}, ValueError), ("recorder", TypeError),
    ([Recorder(), object()], TypeError), (Recorder, TypeError)])
def test_estimators_must_be_estimators(resting, estimators, error):
    with pytest.raises(error):
        evaluate(estimators, resting)


def test_params_round_trip_into_the_report(resting):
    answer = [0.5, 0.5, 0.5, 0.5]
    entry = evaluate(Recorder(answer = answer), resting).report["estimators"]["recorder"]
    assert entry["params"] == {"answer": answer}
    assert list(entry)[:3] == ["name", "version", "params"]


@pytest.mark.parametrize("params", [{"m": np.eye(3)}, {"x": float("nan")}, [1, 2]])
def test_params_must_be_a_json_dict(resting, params):
    probe = _class(params = property(lambda self: params))
    with pytest.raises(TypeError, match = "params"):
        evaluate(probe(), resting)


def test_a_version_must_be_a_string_even_at_runtime(resting):
    probe = _class(version = property(lambda self: 3))
    with pytest.raises(TypeError, match = "version"):
        evaluate(probe(), resting)


def test_nothing_runs_before_everything_is_checked(resting):
    recorder = Recorder()
    with pytest.raises(ValueError):
        evaluate([recorder, Recorder(name = "a__b")], resting)
    assert recorder.calls == []


# ─── The run and the arguments ─────────────────────────────────────────────────

def test_a_saved_run_is_accepted_by_path(resting, tmp_path):
    path = resting.save(tmp_path / "run")
    assert evaluate(Recorder(), path).report["run"] == str(path)


def test_a_truth_only_run_is_refused(tmp_path):
    from emendo.bench import truth
    paths = tmp_path / "s.json", tmp_path / "p.json"
    paths[0].write_text(json.dumps(_resting()))
    paths[1].write_text(json.dumps(_profile()))
    with pytest.raises(ConfigurationError, match = "truth-only"):
        evaluate(Recorder(), truth(*paths))


def _edited(run, tmp_path, change):
    metadata = run.metadata
    change(metadata)
    return _artifact.write(tmp_path / "edited", dict(run.arrays), metadata)


def test_a_run_without_a_magnetic_reference_is_refused(resting, tmp_path):
    path = _edited(resting, tmp_path, lambda m: m.pop("magnetic_reference"))
    with pytest.raises(ConfigurationError, match = "magnetic_reference"):
        evaluate(Recorder(), path)


def test_a_rejected_violation_is_never_scored(resting, tmp_path):
    def reject(metadata):
        metadata["enforce"] = "reject"
        metadata["constraints"].update(violated = True, names = ["rate"])
    with pytest.raises(ConstraintViolationError, match = "rate"):
        evaluate(Recorder(), _edited(resting, tmp_path, reject))


def test_a_warned_violation_is_scored_and_said(resting, tmp_path):
    def warn(metadata):
        metadata["constraints"].update(violated = True, names = ["rate"])
    result = evaluate(Recorder(), _edited(resting, tmp_path, warn))
    assert result.violated and "CONSTRAINTS VIOLATED: rate" in result.summary()
    assert not evaluate(Recorder(), resting).violated


@pytest.mark.parametrize("keyword, value", [
    ("dynamic_threshold", 0.0), ("dynamic_threshold", np.nan),
    ("dynamic_threshold", True), ("dipole_threshold", -1.0),
    ("gimbal_limit", 0.0), ("gimbal_limit", np.pi / 2)])
def test_thresholds_are_checked(resting, keyword, value):
    with pytest.raises(ConfigurationError, match = keyword):
        evaluate(Recorder(), resting, **{keyword: value})


def test_an_unknown_missing_mode_is_refused(resting):
    with pytest.raises(ConfigurationError, match = "missing"):
        evaluate(Recorder(), resting, missing = "interpolate")


# ─── The report ────────────────────────────────────────────────────────────────

def test_the_report_has_its_shape(make):
    run = make(_resting(), _profile((2, 1, 4)))
    report = evaluate(Recorder(), run, missing = "skip").report
    assert report["schema_version"] == 2 and report["angle_units"] == "deg"
    assert report["missing"] == "skip" and report["seed"] == 0
    assert report["start"] == {"kind": "cold", "offset": None,
                               "at": pytest.approx(3.0)}
    assert report["thresholds"] == {"dynamic": 1.0, "dipole": 1.0,
                                    "gimbal": pytest.approx(85.0)}
    assert report["group_delay"] == {
        device: run.metadata["devices"][device]["group_delay_seconds"]
        for device in ("accelerometer", "gyroscope", "magnetometer")}
    entry = report["estimators"]["recorder"]
    assert list(entry) == SPEC_ORDER
    assert list(entry["disturbances"]) == list(enumerations.Disturbances.KINDS)
    for key in ("total", "tilt", "heading", "blind_axis", "corrected_axes",
                "roll", "pitch", "yaw"):
        assert list(entry[key]) == list(metrics.ORDER)


def test_the_report_is_the_series_reduced(resting):
    """Every summary is the series, reduced in degrees: nothing is computed
    twice."""
    result = evaluate(Recorder(answer = [0.9, 0.1, 0.2, 0.3]), resting)
    entry, series = result.report["estimators"]["recorder"], result.series["recorder"]
    np.testing.assert_allclose(entry["total"]["rms"],
                               np.degrees(metrics.rms(series["total"])))
    np.testing.assert_allclose(entry["blind_axis_bias"],
                               np.degrees(np.mean(series["blind"])))
    np.testing.assert_allclose(entry["yaw"]["max"],
                               np.degrees(np.abs(series["euler"][:, 2]).max()))
    assert entry["convergence_time"] != entry["convergence_time"]      # never: nan


def test_samples_beyond_the_gimbal_limit_are_counted_and_left_out(make):
    scenario = _templates.scenario()
    scenario["config"]["authored"]["attitude"]["values"] = [[0.0, 88.0, 0.0]] * 4
    result = evaluate(Recorder(), make(scenario), start = Warm())
    entry = result.report["estimators"]["recorder"]
    assert entry["gimbal_excluded"] == result.t.size == int(result.gimbal.sum())
    assert np.isnan(entry["roll"]["rms"]) and not np.isnan(entry["total"]["rms"])
    lenient = evaluate(Recorder(), make(scenario), start = Warm(),
                       gimbal_limit = np.deg2rad(89.0))
    assert lenient.report["estimators"]["recorder"]["gimbal_excluded"] == 0


# ─── Disturbances ──────────────────────────────────────────────────────────────

def test_a_moving_run_has_dynamic_windows(resting):
    entry = evaluate(GyroIntegrator(), resting, dynamic_threshold = 0.05,
                     start = Warm()).report["estimators"]["integrator"]
    dynamic = entry["disturbances"]["dynamic"]
    assert dynamic["windows"] >= 1 and dynamic["duration"] > 0.0
    assert entry["disturbances"]["dipole"]["windows"] == 0


def test_a_dipole_run_has_dipole_windows(make):
    scenario = _turning(dipoles = [
        {"centre": [0.1, 0.0, 0.0], "heading": 90.0, "dip": 0.0,
         "diameter": 0.02, "length": 0.1, "intensity": 2.0e5, "enabled": True}])
    run = make(scenario)
    dipole = evaluate(Recorder(), run, start = Warm()).report[
        "estimators"]["recorder"]["disturbances"]["dipole"]
    assert dipole["windows"] == 1
    strict = evaluate(Recorder(), run, start = Warm(), dipole_threshold = 1e9)
    assert strict.report["estimators"]["recorder"]["disturbances"]["dipole"][
        "windows"] == 0


def test_a_hard_iron_excursion_opens_a_window_and_the_integrator_recovers(make):
    """Away from its first value and back: one window, from 4 s to 8 s. A
    gyroscope-only filter never sees it, so it recovers at once."""
    scenario = _turning(hard_iron = {"t": [0.0, 4.0, 6.0, 8.0, 10.0],
                                     "values": [[0, 0, 0], [0, 0, 0], [30, 0, 0],
                                                [0, 0, 0], [0, 0, 0]]})
    result = evaluate(GyroIntegrator(), make(scenario), start = Warm())
    hard_iron = result.report["estimators"]["integrator"]["disturbances"]["hard_iron"]
    assert hard_iron["windows"] == 1
    np.testing.assert_allclose(result.windows["hard_iron"][0], [4.0, 8.0], atol = 0.02)
    assert hard_iron["recovery"] == {"median": 0.0, "max": 0.0}


def test_a_lasting_hard_iron_change_is_one_window_to_the_end(make):
    """The definition (§11.7): the offset differs from its value at sample 0.
    A change that stays is a window that never closes, so it has no recovery."""
    scenario = _turning(hard_iron = {"t": [0.0, 4.0, 6.0, 10.0],
                                     "values": [[0, 0, 0], [0, 0, 0],
                                                [30, 0, 0], [30, 0, 0]]})
    result = evaluate(GyroIntegrator(), make(scenario), start = Warm())
    hard_iron = result.report["estimators"]["integrator"]["disturbances"]["hard_iron"]
    assert hard_iron["windows"] == 1 and result.windows["hard_iron"][0, 1] == 10.0
    assert np.isnan(hard_iron["recovery"]["median"])


# ─── Optional metrics ──────────────────────────────────────────────────────────

def test_without_claims_there_are_no_optional_metrics(resting):
    result = evaluate(Recorder(), resting)
    assert not {"bias", "nees"} & set(result.report["estimators"]["recorder"])
    assert not {"bias_error", "nees"} & set(result.series["recorder"])


def test_the_bias_is_scored_against_the_runs_truth(make):
    bias = [0.01, -0.01, 0.005]
    run = make(_resting(), _profile(bias = bias))
    right = evaluate(Claimant(bias = bias), run).report["estimators"]["claimant"]
    assert list(right["bias"]) == ["x", "y", "z", "norm"]
    assert right["bias"]["norm"]["max"] == pytest.approx(0.0, abs = 1e-12)
    wrong = evaluate(Claimant(), run).report["estimators"]["claimant"]
    assert wrong["bias"]["x"]["max"] == pytest.approx(np.degrees(0.01))


def test_without_a_declared_bias_the_truth_is_zero(resting):
    entry = evaluate(Claimant(bias = [0.0, 0.002, 0.0]), resting).report[
        "estimators"]["claimant"]
    assert entry["bias"]["y"]["max"] == pytest.approx(np.degrees(0.002))


def test_a_claim_withdrawn_once_is_not_scored(resting):
    class Fickle(Claimant):
        def bias(self):
            return None if len(self.calls) == 7 else super().bias()
    entry = evaluate(Fickle(), resting).report["estimators"]["claimant"]
    assert "bias" not in entry and "nees" in entry


def test_nees_reads_a_world_covariance_as_given(resting):
    P = np.diag([1e-3, 2e-3, 4e-3])
    answer = Rotation.from_rotvec([0.01, -0.02, 0.03]).as_quat(scalar_first = True)
    result = evaluate(Claimant(answer = answer, covariance = P), resting)
    q_ref = _aligned(resting)[4][-result.t.size:]
    expected = metrics.nees(result.series["claimant"]["q_est"], q_ref, P)
    np.testing.assert_allclose(result.series["claimant"]["nees"], expected)
    assert result.report["estimators"]["claimant"]["nees"] == \
        metrics.summarize_nees(expected)


def test_a_body_covariance_is_rotated_to_the_world_by_the_estimate(resting):
    P_body = np.diag([1e-3, 2e-3, 4e-3])
    answer = Rotation.from_euler("ZYX", [70.0, 20.0, -30.0],
                                 degrees = True).as_quat(scalar_first = True)
    body = evaluate(Claimant(answer = answer, covariance = P_body, frame = "body"),
                    resting)
    R = Rotation.from_quat(answer, scalar_first = True).inv().as_matrix()
    world = evaluate(Claimant(answer = answer, covariance = R @ P_body @ R.T),
                     resting)
    np.testing.assert_allclose(body.series["claimant"]["nees"],
                               world.series["claimant"]["nees"], rtol = 1e-10)


# ─── Result: save, the series archive, the summary ─────────────────────────────

def test_save_writes_the_report_and_the_series(resting, tmp_path):
    result = evaluate({"a": Claimant(), "b": Recorder()}, resting)
    report, archive = result.save(tmp_path / "out" / "report")
    assert report == tmp_path / "out" / "report.json"
    assert archive == tmp_path / "out" / "report.series.zip"
    assert json.loads(report.read_text())["schema_version"] == 2

    names = set(zipfile.ZipFile(archive).namelist())
    per_label = {"q_est", "total", "tilt", "heading", "blind", "corrected", "euler"}
    assert names == ({"t.npy", "gimbal__mask.npy"}
                     | {f"{kind}__windows.npy"
                        for kind in enumerations.Disturbances.KINDS}
                     | {f"a__{name}.npy" for name in per_label | {"bias_error", "nees"}}
                     | {f"b__{name}.npy" for name in per_label})


def test_the_archive_redraws_the_report(resting, tmp_path):
    result = evaluate(Recorder(answer = [0.9, 0.1, 0.2, 0.3]), resting)
    report, archive = result.save(tmp_path / "r.json")
    assert report.name == "r.json" and archive.name == "r.series.zip"
    with zipfile.ZipFile(archive) as bundle:
        total = np.load(bundle.open("recorder__total.npy"))
        t = np.load(bundle.open("t.npy"))
    entry = json.loads(report.read_text())["estimators"]["recorder"]
    assert entry["total"] == {stat: float(np.degrees(value))
                              for stat, value in metrics.summarize(total).items()}
    np.testing.assert_array_equal(t, result.t)


def test_the_series_are_read_only(resting):
    series = evaluate(Recorder(), resting).series
    with pytest.raises(ValueError):
        series["recorder"]["total"][0] = 1.0
    with pytest.raises(TypeError):
        series["other"] = {}


def test_the_summary_lists_every_label(make):
    run = make(_resting(), _profile((2, 1, 4)))
    summary = evaluate([Recorder(), Refuser()], run, missing = "skip").summary()
    assert "recorder" in summary
    assert "refuser" in summary and "refused (skip unsupported: accel, mag)" in summary
    assert "cold start at 3.000 s" in summary


def test_the_defaults_are_the_constants(resting):
    thresholds = evaluate(Recorder(), resting).report["thresholds"]
    assert thresholds == {
        "dynamic": ranges.MetricRanges.DYNAMIC_THRESHOLD,
        "dipole": ranges.MetricRanges.DIPOLE_THRESHOLD,
        "gimbal": pytest.approx(np.degrees(ranges.MetricRanges.GIMBAL_LIMIT))}
    assert evaluate(Recorder(), resting, start = Cold()).report["start"]["kind"] == "cold"