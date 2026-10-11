"""
`emendo studio` — the launcher (studio §3.4).

A LAUNCHER AND NOTHING ELSE. The server is emendo/studio/; this module owns the
arguments and turns the server's start-up failures into sentences. It is not a
composition like the other four commands: it runs no step of §9.

DEFAULT_PORT LIVES HERE, not in the server: it is argument policy, not a
property of the server's design.

THE FRAMEWORK IS NEVER IMPORTED HERE. cli/__main__.py imports this module at
load time with every other command, and emendo.studio exports only thin
functions (see its docstring), so `emendo truth` never needs Flask.

THREE START-UP FAILURES, all exit status 2, matching main()'s convention for
errors that stop a command before it runs: the `studio` extra missing, the port
unavailable, and the workspace impossible to create. The first two can only
come from bind(), which is the first call to touch the server package, so the
handlers wrap that call alone and a failure while serving is never mislabelled
as either.

THE WORKSPACE IS CREATED IF IT IS NOT THERE, missing parents included (ruling,
reversing the earlier "a typo must not silently become a new workspace"). It is
created AFTER bind(), so a port that is already in use does not leave an empty
directory behind.
"""

# Imports
import argparse
import errno
import sys
from pathlib import Path

# Implementation
DEFAULT_PORT = 4242

# The modules whose absence means "the studio extra is not installed".
EXTRA_MODULES = ("flask", "werkzeug", "pydantic")


def port_number(text: str) -> int:
    """argparse type: an integer in 1-65535 (ruling). 0 would pick a random port
    and make the printed URL unpredictable."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
    if not 1 <= value <= 65535:
        raise argparse.ArgumentTypeError(f"{value} is outside 1-65535")
    return value


def workspace_directory(text: str) -> Path:
    """argparse type: a directory, created later if it is not there. What is
    refused here is a path that exists and is NOT a directory — a file cannot
    become a workspace however the command is run."""
    path = Path(text).expanduser().resolve()
    if path.exists() and not path.is_dir():
        raise argparse.ArgumentTypeError(f"not a directory: {text}")
    return path


def command(*, port: int, launch: bool, dev: bool,
            workspace: Path | None = None) -> int:
    """`workspace` None means the directory `emendo studio` was launched from."""
    from ..studio import bind, serve

    workspace = workspace or Path.cwd()

    try:
        sock = bind(port)
    except ModuleNotFoundError as error:
        if error.name not in EXTRA_MODULES:
            raise
        print("error: `emendo studio` needs the studio extra: "
              "pip install 'emendo[studio]'", file = sys.stderr)
        return 2
    except OSError as error:
        if error.errno == errno.EADDRINUSE:
            print(f"error: port {port} is in use; choose another with --port",
                  file = sys.stderr)
        else:
            print(f"error: cannot listen on port {port}: {error.strerror}",
                  file = sys.stderr)
        return 2

    # --dev implies --no-launch (ruling): in development the author works at
    # ng serve's URL, and opening this server's page would be noise.
    try:
        workspace.mkdir(exist_ok = True, parents = True)
    except OSError as error:
        print(f"error: cannot create the workspace {workspace}: "
              f"{error.strerror}", file = sys.stderr)
        return 2
    
    return serve(sock, workspace = workspace, launch = launch and not dev,
                 dev = dev)