"""
The command line (§10): `emendo studio`, and nothing else (v1.3.0).

ONE COMMAND, AND IT IS A LAUNCHER (studio §3.4): it serves the authoring
frontend on 127.0.0.1, where scenarios and profiles are made. Generating runs
and scoring filters moved to Python (emendo.bench) when emendo stopped shipping
filters: a filter is code, and code is handed over in code.

`python -m emendo.cli` is the same program as the `emendo` entry point; the
program lives here because the package's __init__ imports `main` (C11).
"""

# Imports
import argparse

from . import _studio

# Implementation
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog = "emendo",
        description = "Reproducible synthetic IMU data for AHRS benchmarking.",
    )
    commands = parser.add_subparsers(dest = "command", required = True)

    # A launcher, not a composition (studio §3.4). Loopback only: there is no
    # --host, because the bind is the security model.
    studio = commands.add_parser(
        "studio", help = "the authoring frontend, served on 127.0.0.1",
    )
    studio.add_argument("--port", type = _studio.port_number,
                        default = _studio.DEFAULT_PORT,
                        help = "default: %(default)s")
    studio.add_argument("--no-launch", action = "store_true",
                        help = "do not open a browser")
    studio.add_argument("--workspace", type = _studio.workspace_directory,
                        default = None,
                        help = "where scenarios/ and profiles/ live "
                               "(default: the current directory)")
    studio.add_argument("--dev", action = "store_true",
                        help = "CORS for loopback origins, for ng serve; "
                               "implies --no-launch")

    return parser


def main(argv: list[str] | None = None) -> int:
    """
    Returns a POSIX exit status. The launcher reports its own start-up
    failures as 2, with one line (studio §3.4); argparse does the same for a
    mistyped argument.
    """
    arguments = build_parser().parse_args(argv)
    return _studio.command(
        port = arguments.port,
        launch = not arguments.no_launch,
        dev = arguments.dev,
        workspace = arguments.workspace,
    )