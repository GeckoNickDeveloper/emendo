"""
What evaluate, simulate and truth print (v1.3.0): on by default, to stderr,
plain when piped, with a live bar and colour in a terminal.

A TERMINAL IS FAKED: stderr replaced by a StringIO that says it is a tty, so
the bar and the colours can be read back as text.

NOT `integration`: core dependencies only.
"""

import io
import json

import pytest

from _filters import GyroIntegrator, Recorder, Refuser
from emendo.bench import Warm, _harness, evaluate, simulate, truth
from emendo.studio import _templates

GREEN, ORANGE, RESET = "\033[32m", "\033[38;5;208m", "\033[0m"


class Terminal(io.StringIO):
    def isatty(self):
        return True


def _documents(tmp_path, limits = None):
    """A 3 s rest, then motion; silent sensors at one rate."""
    scenario = _templates.scenario()
    authored = scenario["config"]["authored"]
    t = [10.0 * i / 5 for i in range(6)]
    authored["position"] = {"t": t, "values": [[2.0 * i, 0.0, 0.0] for i in range(6)]}
    authored["attitude"] = {"t": t, "values": [[0.0, 0.0, 15.0 * i] for i in range(6)]}
    authored["rest"] = {"before": 3.0}
    scenario["config"].update(kinematic = "quintic", spline_order = 5,
                              attitude = "clamped_spline")
    scenario["name"] = "ride"
    if limits:
        scenario["limits"] = limits
    profile = _templates.profile()
    profile["name"] = "imu"
    paths = tmp_path / "s.json", tmp_path / "p.json"
    paths[0].write_text(json.dumps(scenario))
    paths[1].write_text(json.dumps(profile))
    return paths


@pytest.fixture
def paths(tmp_path):
    return _documents(tmp_path)


@pytest.fixture
def run(paths):
    return simulate(*paths, verbose = False)


@pytest.fixture
def terminal(monkeypatch):
    """
    Call it in the test's body: pytest resumes its own capture between setup
    and the body, replacing a sys.stderr patched any earlier.
    """
    def install() -> Terminal:
        stream = Terminal()
        monkeypatch.setattr("sys.stderr", stream)
        monkeypatch.delenv("NO_COLOR", raising = False)
        return stream
    return install


# ─── Off, and where it goes ────────────────────────────────────────────────────

def test_verbose_false_prints_nothing(paths, run, capsys):
    simulate(*paths, verbose = False)
    truth(*paths, verbose = False)
    evaluate([Recorder(), Refuser()], run, verbose = False)
    assert capsys.readouterr() == ("", "")


def test_it_prints_to_stderr_never_stdout(run, capsys):
    evaluate(Recorder(), run)
    out, err = capsys.readouterr()
    assert out == "" and "Running evaluation" in err


# ─── Piped: plain lines ────────────────────────────────────────────────────────

def test_an_evaluation_reads_like_the_mock_up(run, capsys):
    evaluate({"a": Recorder(), "b": GyroIntegrator(), "c": Refuser()}, run,
             start = Warm())
    lines = capsys.readouterr().err.splitlines()
    assert lines[0] == "Running evaluation: `ride` scenario with `imu` profile."
    assert lines[1].startswith("Duration: 13.0 s - Frequency: 100 Hz - Scored "
                               "samples: 1001 - warm start at 3.000 s")
    assert lines[2] == "=" * 50
    assert lines[3] == "Estimator: `a`" and lines[4].startswith("  done in ")
    assert "total rms" in lines[4] and lines[4].endswith(("s", "never converged"))
    assert lines[5] == "-" * 20 and lines[6] == "Estimator: `b`"
    assert lines[8] == "-" * 20 and lines[9] == "Estimator: `c`"
    assert lines[10] == "  refused: warm start unsupported"
    assert len(lines) == 11


def test_piped_output_has_no_bar_and_no_colour(run, capsys):
    evaluate([Recorder(), Refuser()], run, missing = "skip")
    err = capsys.readouterr().err
    assert "\r" not in err and "\033" not in err and "[100%]" not in err


@pytest.mark.parametrize("build, starts", [
    (simulate, "Simulated `ride` scenario with `imu` profile: 13.0 s, seed 0, in "),
    (truth, "Ground truth: `ride` scenario with `imu` profile: 13.0 s, in ")])
def test_a_run_is_one_line(paths, capsys, build, starts):
    build(*paths)
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 1 and lines[0].startswith(starts)


def test_a_violated_run_says_so_wherever_it_is_used(tmp_path, capsys):
    paths = _documents(tmp_path, {"max_angular_rate": 0.01, "enforce": "warn"})
    run = simulate(*paths)
    evaluate(Recorder(), run)
    lines = capsys.readouterr().err.splitlines()
    assert lines[1] == "CONSTRAINTS VIOLATED: rate"
    assert lines.count("CONSTRAINTS VIOLATED: rate") == 2


# ─── A terminal: the bar, and colour ───────────────────────────────────────────

def test_a_terminal_gets_the_bar_and_green_for_done(run, terminal):
    stream = terminal()
    evaluate(Recorder(), run)
    text = stream.getvalue()
    assert "\r[100%][" in text
    assert f"{GREEN}  done in " in text and text.rstrip("\n").endswith(RESET)


def test_a_refusal_is_orange(run, terminal):
    stream = terminal()
    evaluate(Refuser(), run, start = Warm())
    assert f"{ORANGE}  refused: warm start unsupported{RESET}" in stream.getvalue()


def test_a_violation_is_orange(tmp_path, terminal):
    paths = _documents(tmp_path, {"max_angular_rate": 0.01})
    stream = terminal()
    simulate(*paths)
    assert f"{ORANGE}CONSTRAINTS VIOLATED: rate{RESET}" in stream.getvalue()


def test_no_color_keeps_the_bar_and_drops_the_colour(run, terminal, monkeypatch):
    stream = terminal()
    monkeypatch.setenv("NO_COLOR", "1")
    evaluate([Recorder(), Refuser()], run, start = Warm())
    text = stream.getvalue()
    assert "\033" not in text and "\r[100%][" in text


def test_the_bar_is_cleared_before_the_result_line(run, terminal):
    stream = terminal()
    evaluate(Recorder(), run)
    before_result = stream.getvalue().split("  done in ")[0]
    assert before_result.endswith("\r" + GREEN)


def test_a_failing_filter_leaves_no_half_drawn_line(run, terminal):
    class Broken(Recorder):
        def update(self, dt, accel, gyro, mag):
            if len(self.calls) > 500:
                raise RuntimeError("the filter's own bug")
            return super().update(dt, accel, gyro, mag)
    stream = terminal()
    with pytest.raises(RuntimeError):
        evaluate(Broken(), run)
    assert stream.getvalue().endswith("\r")


# ─── Cheap: the loop reports about a hundred times ────────────────────────────

def test_progress_is_reported_about_a_hundred_times_and_ends_complete(run):
    calls = []
    evaluate_inputs = _inputs(run)
    _harness.run(Recorder(), evaluate_inputs, Warm(),
                 progress = lambda done, total: calls.append((done, total)))
    total = calls[-1][1]
    assert calls[0] == (0, total) and calls[-1] == (total, total)
    assert len(calls) <= _harness.REPORTS + 2
    assert [done for done, _ in calls] == sorted(done for done, _ in calls)


def _inputs(run):
    from emendo.ahrs import Environment
    from emendo.bench import _align
    t, accel, gyro, mag, quat_ref, _ = _align.align(dict(run.arrays))
    env = Environment(magnetic_reference = run.metadata["magnetic_reference"],
                      gravity_magnitude = run.metadata["gravity_magnitude"])
    return _harness.Inputs(t = t, channels = {"accel": accel, "gyro": gyro,
                                              "mag": mag},
                           quat_ref = quat_ref, env = env, start_index = 0)