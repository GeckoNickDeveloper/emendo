"""
The command line (§10).

FOUR COMMANDS, THREE OF THEM COMPOSITIONS (§10.2):

    truth      steps 1-5    scenario + profile -> ground truth
    generate   steps 1-8    truth + the device stage
    evaluate   step 9       a run + estimators -> a report
    run        1-9          generate + evaluate, in process, no intermediate file
    
AND A FIFTH THAT IS NOT A COMPOSITION (studio §3.4):

    studio     —            launch the authoring server on 127.0.0.1

Implemented as compositions rather than four parallel code paths. If `generate`
computed ground truth differently from `truth`, the two would diverge silently
and nobody would know which was right.

FOUR OVERRIDES EXIST: --seed, --estimator, --dynamic-threshold and --missing
(§10.3). --dynamic-threshold is the |acc_kinematic_body| threshold (m/s^2)
that splits dynamic_error from static_error; --missing says how a slower
sensor fills the fastest one's grid (enumerations.Missing). The future home of
both is decided with the CLI redesign. No
--frequency, no --kinematic, ever. A run whose parameters came half from a file
and half from a shell history is not reproducible, and §13.4 makes
reproducibility the point. Everything else lives in the two files, where it is
versioned, hashed and published.

`evaluate` TAKES NEITHER -S NOR -I. That is §1.3 made observable at the command
line: if it ever needed them, the separation would have broken.
"""

# Imports
import argparse
import json
import sys
from pathlib import Path

from ..errors import EmendoError
from ..constants import enumerations
from ..profiles import ProfileSerializer
from ..scenarios import ScenarioSerializer
from . import _evaluate, _generate, _report, _studio, _truth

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

    # ── evaluate ──────────────────────────────────────────────────────────────
    #
    # No -S and no -I, deliberately (§1.3, §10.2).
    evaluate = commands.add_parser(
        "evaluate", help = "score estimators against an existing run",
    )
    evaluate.add_argument("run", type = Path)
    evaluate.add_argument("-E", "--estimator", action = "append", required = True,
                          dest = "estimators", type = _evaluate.estimator_name)
    evaluate.add_argument("--missing", choices = enumerations.Missing.MODES,
                          default = enumerations.Missing.MODES[0],
                          help = "how a slower channel fills the fastest grid")
    evaluate.add_argument("--dynamic-threshold", type = float, default = 1.0,
                          metavar = "M_S2",
                          help = "m/s^2 above which a sample counts as dynamic; "
                                 "the boundary depends on the study (§11.2)")
    evaluate.add_argument("--out", type = Path)

    # ── run ───────────────────────────────────────────────────────────────────
    whole = commands.add_parser(
        "run", help = "generate and evaluate in one go",
    )
    whole.add_argument("-S", "--scenario", type = Path, required = True)
    whole.add_argument("-I", "--profile", type = Path, required = True)
    whole.add_argument("-E", "--estimator", action = "append", required = True,
                       dest = "estimators", type = _evaluate.estimator_name)
    whole.add_argument("--seed", type = int, default = 0)
    whole.add_argument("--dynamic-threshold", type = float, default = 1.0)
    whole.add_argument("--missing", choices = enumerations.Missing.MODES,
                    default = enumerations.Missing.MODES[0])
    whole.add_argument("--out", type = Path, required = True)
    whole.add_argument("--keep-run", action = "store_true",
                       help = "also write the .zip, not just the report")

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

    if arguments.command == "evaluate":
        report = _evaluate.command(
            arguments.run, arguments.estimators,
            dynamic_threshold = arguments.dynamic_threshold,
            missing = arguments.missing,
        )
        print(_report.summarize(report))
        if arguments.out:
            print(_report.write(report, arguments.out))
        return _status(report)

    if arguments.command == "run":
        # A COMPOSITION, not a fifth path. The .zip is written because
        # `evaluate` reads one — keeping the whole run in memory would mean two
        # implementations of the same assembly, which is the thing §10.2
        # forbids. --keep-run only decides whether it survives.
        written = _generate.command(
            load_scenario(arguments.scenario),
            load_profile(arguments.profile),
            arguments.out,
            seed = arguments.seed,
        )
        
        try:
            report = _evaluate.command(
                written, arguments.estimators,
                dynamic_threshold = arguments.dynamic_threshold,
                missing = arguments.missing,
            )
            print(_report.summarize(report))
            print(_report.write(report, arguments.out))
        except BaseException:
            # A FAILED run leaves nothing behind (ruling) — unless --keep-run,
            # where the .zip is the half that DID succeed and is what one
            # reaches for to find out why the other half did not.
            if not arguments.keep_run:
                written.unlink(missing_ok = True)
            raise

        if not arguments.keep_run:
            written.unlink()

        return _status(report)

    if arguments.command == "studio":
        return _studio.command(
            port = arguments.port,
            launch = not arguments.no_launch,
            dev = arguments.dev,
            workspace = arguments.workspace,
        )

    return 2


def _status(report: dict) -> int:
    """
    1 when the scenario declared `reject` and its own limits were exceeded
    (§6.9).

    NOT a judgement about the estimator — it scored fine or badly, and either is
    a result. This says the INPUT was invalid: the trajectory left the envelope
    its author declared acceptable, so the numbers describe something nobody
    asked for.

    `warn` always exits 0. A scenario deliberately probing an estimator past its
    envelope is legitimate, and that is what the field is for.
    """
    constraints = report["constraints"]
    if report.get("enforce") == "reject" and constraints["violated"]:
        return 1
    return 0