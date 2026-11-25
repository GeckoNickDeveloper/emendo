"""
The command line (§10).

TWO COMPOSITIONS (§10.2):

    truth      steps 1-5    scenario + profile -> ground truth
    generate   steps 1-8    truth + the device stage

AND A THIRD THAT IS NOT A COMPOSITION (studio §3.4):

    studio     —            launch the authoring server on 127.0.0.1

Implemented as compositions rather than parallel code paths. If `generate`
computed ground truth differently from `truth`, the two would diverge silently
and nobody would know which was right.

EVALUATION LEFT THE COMMAND LINE in v1.3.0: emendo ships no estimators, so
filters are scored from Python (emendo.bench). `truth` and `generate` follow
once bench exists; `studio` stays.

ONE OVERRIDE: --seed. Everything else lives in the two files, where it is
versioned, hashed and published (§13.4).
"""

# Imports
import argparse
import json
import sys
from pathlib import Path

from ..errors import EmendoError
from ..profiles import ProfileSerializer
from ..scenarios import ScenarioSerializer
from . import _generate, _studio, _truth

# Implementation
def load_scenario(path: Path):
    """Source is passed through so an error names the FILE, not just a field."""
    return ScenarioSerializer.from_dict(
        json.loads(Path(path).read_text(encoding = "utf-8")), source = str(path),
    )


def load_profile(path: Path):
    return ProfileSerializer.from_dict(
        json.loads(Path(path).read_text(encoding = "utf-8")), source = str(path),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog = "emendo",
        description = "Reproducible synthetic IMU data for AHRS benchmarking.",
    )
    commands = parser.add_subparsers(dest = "command", required = True)

    # ── truth ─────────────────────────────────────────────────────────────────
    truth = commands.add_parser(
        "truth",
        help = "ground truth only — no noise, no bias, no devices",
    )
    truth.add_argument("-S", "--scenario", type = Path, required = True)
    truth.add_argument("-I", "--profile", type = Path, required = True,
                       help = "read for sampling rate ONLY (§10.2)")
    truth.add_argument("--out", type = Path, required = True)

    # ── generate ──────────────────────────────────────────────────────────────
    generate = commands.add_parser(
        "generate", help = "a full run: ground truth plus simulated measurements",
    )
    generate.add_argument("-S", "--scenario", type = Path, required = True)
    generate.add_argument("-I", "--profile", type = Path, required = True)
    generate.add_argument("--seed", type = int, default = 0,
                          help = "one integer; nine streams (§8.7)")
    generate.add_argument("--out", type = Path, required = True)

    # ── studio ────────────────────────────────────────────────────────────────
    #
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
    Returns a POSIX exit status.

    2 for a configuration error, not 1. A malformed scenario and a violated
    constraint are different failures, and a sweep script should be able to tell
    them apart without parsing stderr.
    """
    arguments = build_parser().parse_args(argv)

    try:
        return _dispatch(arguments)
    except EmendoError as error:
        print(f"error: {error}", file = sys.stderr)
        return 2
    except FileNotFoundError as error:
        print(f"error: {error}", file = sys.stderr)
        return 2


def _dispatch(arguments) -> int:
    if arguments.command == "truth":
        written = _truth.command(
            load_scenario(arguments.scenario),
            load_profile(arguments.profile),
            arguments.out,
        )
        print(written)
        return 0

    if arguments.command == "generate":
        written = _generate.command(
            load_scenario(arguments.scenario),
            load_profile(arguments.profile),
            arguments.out,
            seed = arguments.seed,
        )
        print(written)
        return 0

    if arguments.command == "studio":
        return _studio.command(
            port = arguments.port,
            launch = not arguments.no_launch,
            dev = arguments.dev,
            workspace = arguments.workspace,
        )

    return 2