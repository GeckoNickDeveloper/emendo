"""
What emendo prints while it works (v1.3.0): a slim, line-based display.

    Running evaluation: `figure-eight` scenario with `mems-consumer` profile.
    Duration: 15.0 s - Frequency: 800 Hz - Scored samples: 8001 - cold start at 5.000 s
    ==================================================
    Estimator: `slow`
      done in 0.84 s: total rms 1.80°, max 3.89°, converged at 2.86 s
    --------------------
    Estimator: `ekf`
    [ 42%][##############################                                ]

ON BY DEFAULT, OFF WITH verbose=False, on evaluate, simulate and truth.

STDERR, NEVER STDOUT. What a script prints or pipes stays its own.

A TERMINAL GETS MORE. The live bar, redrawn in place, and colour — green for
a filter scored, orange for one refused and for violated constraints — only
when stderr is a terminal, and colour only without NO_COLOR (no-color.org).
Piped or logged, the same lines arrive plain, with no carriage returns and no
escape codes, so a log file reads like the screen did.

CHEAP. The harness reports progress about a hundred times per filter, and the
bar redraws at most every REDRAW seconds: the scoring loop is not slowed by
being watched.
"""

# Imports
import math
import os
import shutil
import sys
import time

# Implementation
#: Seconds between two redraws of the bar.
REDRAW = 0.1

_GREEN, _ORANGE, _RESET = "\033[32m", "\033[38;5;208m", "\033[0m"
_HEADER_RULE, _FILTER_RULE = "=" * 50, "-" * 20


class Display:
    """One evaluation's or one simulation's output. Silent when not verbose."""

    def __init__(self, verbose: bool):
        self.on = bool(verbose)
        self.stream = sys.stderr
        isatty = getattr(self.stream, "isatty", None)
        self.tty = self.on and callable(isatty) and isatty()
        self.colour = self.tty and not os.environ.get("NO_COLOR")
        self._bar_drawn = False
        self._last_draw = -math.inf

    # ── Lines ────────────────────────────────────────────────────────────────

    def line(self, text: str = "", colour: str | None = None) -> None:
        if not self.on:
            return
        self._clear_bar()
        if colour and self.colour:
            text = f"{colour}{text}{_RESET}"
        self.stream.write(text + "\n")
        self.stream.flush()

    def violated(self, names) -> None:
        self.line("CONSTRAINTS VIOLATED: " + ", ".join(names), _ORANGE)

    # ── Runs ─────────────────────────────────────────────────────────────────

    def built(self, run, elapsed: float) -> None:
        """The one line simulate and truth print."""
        metadata = run.metadata
        what = (f"`{metadata['scenario']['name']}` scenario with "
                f"`{metadata['profile']['name']}` profile")
        duration = float(run.arrays["t_reference"][-1])
        if run.truth_only:
            self.line(f"Ground truth: {what}: {duration:.1f} s, "
                      f"in {elapsed:.2f} s")
        else:
            self.line(f"Simulated {what}: {duration:.1f} s, seed "
                      f"{metadata['seed']}, in {elapsed:.2f} s")
        if run.violated:
            self.violated(metadata["constraints"]["names"])

    # ── Evaluations ──────────────────────────────────────────────────────────

    def header(self, report: dict, duration: float) -> None:
        start = report["start"]
        self.line(f"Running evaluation: `{report['scenario']['name']}` scenario "
                  f"with `{report['profile']['name']}` profile.")
        self.line(f"Duration: {duration:.1f} s - Frequency: {report['rate']:g} Hz"
                  f" - Scored samples: {report['samples']} - {start['kind']} "
                  f"start at {start['at']:.3f} s")
        if report["constraints"]["violated"]:
            self.violated(report["constraints"]["names"])
        self.line(_HEADER_RULE)

    def estimator(self, label: str, first: bool) -> None:
        if not first:
            self.line(_FILTER_RULE)
        self.line(f"Estimator: `{label}`")
        self._last_draw = -math.inf

    def progress(self, done: int, total: int) -> None:
        """Redraw the bar in place: a terminal only, at most every REDRAW s."""
        if not self.tty:
            return
        now = time.perf_counter()
        if now - self._last_draw < REDRAW and done < total:
            return
        self._last_draw = now
        fraction = done / total if total else 1.0
        label = f"[{round(100 * fraction):3d}%]"
        width = max(10, shutil.get_terminal_size((80, 24)).columns - len(label) - 3)
        filled = round(width * fraction)
        self.stream.write(f"\r{label}[{'#' * filled}{' ' * (width - filled)}]")
        self.stream.flush()
        self._bar_drawn = True

    def done(self, entry: dict, elapsed: float) -> None:
        total = entry["total"]
        convergence = entry["convergence_time"]
        converged = ("never converged" if convergence != convergence
                     else f"converged at {convergence:.2f} s")
        self.line(f"  done in {elapsed:.2f} s: total rms {total['rms']:.2f}°, "
                  f"max {total['max']:.2f}°, {converged}", _GREEN)

    def refused(self, reason: str) -> None:
        self.line(f"  refused: {reason}", _ORANGE)

    def interrupted(self) -> None:
        """End a half-drawn bar's line, so a traceback starts on its own."""
        self._clear_bar()

    def _clear_bar(self) -> None:
        if self._bar_drawn:
            width = shutil.get_terminal_size((80, 24)).columns
            self.stream.write("\r" + " " * (width - 1) + "\r")
            self._bar_drawn = False