"""
tests/test_studio_cli.py

`emendo studio`, the launcher (studio §3.4): arguments, --dev implying
--no-launch, making the workspace, and the three start-up failures.

NOT `integration`: the server is replaced by fakes, so this runs without the
`studio` extra — which is exactly the condition one of these tests describes.
"""

import errno
from pathlib import Path

import pytest

import emendo.studio
from emendo.cli import main


class _Recorder:
    """Fakes emendo.studio.bind and serve; records what the launcher asked."""

    def __init__(self, bind_raises = None):
        self.bind_raises = bind_raises
        self.port = None
        self.serve_kwargs = None

    def bind(self, port):
        self.port = port
        if self.bind_raises is not None:
            raise self.bind_raises
        return "socket"

    def serve(self, sock, **kwargs):
        assert sock == "socket"
        self.serve_kwargs = kwargs
        return 0


@pytest.fixture
def fake(monkeypatch):
    def install(**kwargs):
        recorder = _Recorder(**kwargs)
        monkeypatch.setattr(emendo.studio, "bind", recorder.bind)
        monkeypatch.setattr(emendo.studio, "serve", recorder.serve)
        return recorder
    return install


@pytest.mark.parametrize("argv,port,launch,dev", [
    (["studio"],                          4242, True,  False),
    (["studio", "--port", "5000"],        5000, True,  False),
    (["studio", "--no-launch"],           4242, False, False),
    (["studio", "--dev"],                 4242, False, True),   # implies --no-launch
    (["studio", "--dev", "--no-launch"],  4242, False, True),
])
def test_arguments_reach_the_server(fake, argv, port, launch, dev):
    recorder = fake()
    assert main(argv) == 0
    assert recorder.port == port
    assert recorder.serve_kwargs == {"workspace": Path.cwd(), "launch": launch,
                                     "dev": dev}


def test_workspace_reaches_the_server(fake, tmp_path):
    recorder = fake()
    assert main(["studio", "--workspace", str(tmp_path)]) == 0
    assert recorder.serve_kwargs["workspace"] == tmp_path.resolve()


def test_a_missing_workspace_is_created(fake, tmp_path):
    """Ruling: `emendo studio` makes the workspace it was pointed at."""
    recorder = fake()
    workspace = tmp_path / "fresh"
    assert main(["studio", "--workspace", str(workspace)]) == 0
    assert workspace.is_dir()
    assert recorder.serve_kwargs["workspace"] == workspace.resolve()


def test_missing_parents_are_created_too(fake, tmp_path):
    recorder = fake()
    workspace = tmp_path / "a" / "b" / "c"
    assert main(["studio", "--workspace", str(workspace)]) == 0
    assert workspace.is_dir()
    assert recorder.serve_kwargs["workspace"] == workspace.resolve()


def test_a_workspace_that_cannot_be_created_is_exit_2(fake, tmp_path):
    """A file in the way of a parent: argparse sees only the leaf, which does
    not exist, so it is mkdir that refuses — and says so."""
    fake()
    (tmp_path / "file").write_text("in the way")
    assert main(["studio", "--workspace",
                 str(tmp_path / "file" / "workspace")]) == 2


def test_a_file_where_the_workspace_should_be_is_refused_by_argparse(fake,
                                                                     tmp_path):
    fake()
    occupied = tmp_path / "taken"
    occupied.write_text("not a workspace")
    with pytest.raises(SystemExit) as raised:
        main(["studio", "--workspace", str(occupied)])
    assert raised.value.code == 2


def test_an_existing_workspace_is_left_alone(fake, tmp_path):
    fake()
    (tmp_path / "scenarios").mkdir()
    (tmp_path / "scenarios" / "walk.json").write_text("{}")
    assert main(["studio", "--workspace", str(tmp_path)]) == 0
    assert (tmp_path / "scenarios" / "walk.json").read_text() == "{}"


def test_the_workspace_is_not_created_when_the_port_is_taken(fake, tmp_path):
    """It is made after bind(), so a refused port leaves nothing behind."""
    fake(bind_raises = OSError(errno.EADDRINUSE, "in use"))
    workspace = tmp_path / "fresh"
    assert main(["studio", "--workspace", str(workspace)]) == 2
    assert not workspace.exists()


@pytest.mark.parametrize("value", ["0", "65536", "-1", "abc", "42.0"])
def test_port_outside_1_to_65535_is_refused_by_argparse(fake, value):
    with pytest.raises(SystemExit) as raised:
        main(["studio", "--port", value])
    assert raised.value.code == 2


@pytest.mark.parametrize("module", ["flask", "werkzeug", "pydantic"])
def test_missing_extra_is_one_line_and_exit_2(fake, capsys, module):
    fake(bind_raises = ModuleNotFoundError(f"No module named {module!r}",
                                           name = module))
    assert main(["studio"]) == 2
    err = capsys.readouterr().err
    assert "pip install 'emendo[studio]'" in err
    assert "Traceback" not in err


def test_an_unrelated_missing_module_is_not_disguised(fake):
    fake(bind_raises = ModuleNotFoundError("No module named 'numpy'", name = "numpy"))
    with pytest.raises(ModuleNotFoundError):
        main(["studio"])


def test_busy_port_names_the_port_and_the_flag(fake, capsys):
    fake(bind_raises = OSError(errno.EADDRINUSE, "Address already in use"))
    assert main(["studio", "--port", "5000"]) == 2
    err = capsys.readouterr().err
    assert "5000" in err and "--port" in err


def test_other_bind_failures_are_worded_too(fake, capsys):
    fake(bind_raises = OSError(errno.EACCES, "Permission denied"))
    assert main(["studio", "--port", "80"]) == 2
    assert "Permission denied" in capsys.readouterr().err