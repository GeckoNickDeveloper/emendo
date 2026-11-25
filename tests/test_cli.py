"""
The command line (§10, v1.3.0): `emendo studio`, and nothing else.

The commands that generated runs and scored filters moved to emendo.bench, and
their tests with them (tests/test_bench_run.py, tests/test_bench_evaluate.py).
The launcher's own arguments and failures are tests/test_studio_cli.py. This
file keeps what concerns the program as a whole: one command, and
`python -m emendo.cli` being the same program as the entry point (C11).

NOT `integration`: core dependencies only.
"""

import subprocess
import sys

import pytest

from emendo.cli import main


def _module(*arguments):
    return subprocess.run([sys.executable, "-m", "emendo.cli", *arguments],
                          capture_output = True, text = True, check = False)


@pytest.mark.parametrize("command", ["truth", "generate", "evaluate", "run"])
def test_only_studio_is_left(command, capsys):
    with pytest.raises(SystemExit) as raised:
        main([command])
    assert raised.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


# ─── python -m emendo.cli (C11) ───────────────────────────────────────────────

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


def test_python_m_returns_the_entry_points_exit_status(capsys):
    with pytest.raises(SystemExit) as raised:
        main(["studio", "--port", "0"])
    completed = _module("studio", "--port", "0")
    assert completed.returncode == raised.value.code == 2
    assert "outside 1-65535" in completed.stderr