"""
`emendo truth` — steps 1 to 5 of §9's flow.

WHAT IT DOES: scenario + profile -> ground truth, no devices. The output is what
a PERFECT instrument would have read, plus what actually happened.

READS ONE FIELD FROM THE PROFILE (§10.2). sampling.frequency, and — because the
device pipeline runs oversampled — sampling.oversampling. Not noise, not bias,
not saturation, not aliasing. That boundary is stated in the spec so it is not
eroded by convenience: the moment `truth` reads a noise density, it is no longer
the instrument-free half and the separation §7.2 rests on has quietly gone.

THE GRID IS BUILT HERE, and this is the one piece of arithmetic the CLI owns.
Everything below it is rate-free by construction (§5.2) — the generator, the
ground truth and the checker all take whatever t they are given — so somebody
has to decide, and the profile is where the rate is declared.
"""

# Imports
from pathlib import Path

import numpy as np

from ..profiles import Profile
from ..scenarios import Scenario
from ..sensors import GroundTruth
from ..sensors.constraints import ConstraintChecker
from ..sensors.generators import Generator
from . import _output

# Implementation
def oversampled_grid(scenario: Scenario, profile: Profile) -> np.ndarray:
    """
    The evaluation grid: linspace over [0, duration] at the OVERSAMPLED rate.

    OVERSAMPLED, NOT THE OUTPUT RATE. Noise is injected, quantisation applied
    and the anti-alias filter run before decimation (§8.3), so the devices need
    ideal channels at frequency x oversampling. Evaluating at the output rate
    and resampling up would invent information the spline could have produced
    exactly, and would band-limit the noise to the wrong Nyquist.

    linspace, NEVER arange. arange accumulates float error over N steps and its
    endpoint is not guaranteed to land on `duration` — which matters because
    AuthoredData's coincident-endpoint restriction makes duration exactly the
    last knot, and a grid overshooting it by one ulp trips the generator's
    domain check (§5.2).

    CLOSED interval: N = floor(T * rate) + 1 includes both ends.
    """
    duration = scenario.config.authored.duration
    rate = profile.config.sampling.oversampled_rate
    samples = int(np.floor(duration * rate)) + 1
    return np.linspace(0.0, duration, samples)


def evaluate(scenario: Scenario, profile: Profile) -> tuple:
    """
    Build the generator, the ground truth and the constraint report.

    Returns (generator, truth, sample, report, t). Shared with `generate`, which
    is `truth` plus the device stage — §10.2 requires them to be compositions
    rather than four parallel code paths, and this is the piece they share.

    THE CHECKER RUNS IN PARALLEL, NOT IN SEQUENCE (§7.3). It reads the same
    Generator that GroundTruth does and never touches the truth itself.
    Constraints are properties of the TRAJECTORY — no gravity, no attitude, no
    frame conversion.

    AUTHORITATIVE TIER, on the oversampled grid. The exact peaks and spans are
    grid-free either way (§6.5), so the grid only affects the per-sample counts;
    using the oversampled one keeps the flag array index-aligned with Reference,
    and both decimate to any device grid by the same factor.
    """
    t = oversampled_grid(scenario, profile)

    generator = Generator(scenario.config)
    truth = GroundTruth(generator)
    sample = truth.evaluate(t)

    checker = ConstraintChecker(generator, scenario.limits)
    flags = checker.flags(t)
    report = checker.report(
        flags,
        tier = "authoritative",
        grid_rate = profile.config.sampling.oversampled_rate,
        t = t,
    )

    return generator, truth, sample, report, flags


def command(scenario: Scenario, profile: Profile, out: Path) -> Path:
    """Write a truth-only artifact."""
    _, truth, sample, report, flags = evaluate(scenario, profile)

    arrays = _output.truth_arrays(sample)
    arrays["flags"] = flags

    return _output.write(
        out,
        arrays,
        _output.metadata(
            scenario = scenario, profile = profile, truth = truth,
            report = report, seed = 0, sample = sample,
        ),
    )