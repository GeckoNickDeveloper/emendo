"""
§9's steps 1 to 8: scenario + profile -> a run's arrays and metadata.

MOVED FROM THE COMMAND LINE (v1.3.0), where `truth` and `generate` composed
these steps; bench is now §9's assembly helper. Studio still composes its own.

ONE PIPELINE, TWO DEPTHS. truth stops after ground truth; simulate is truth
plus the device stage. They are compositions of one another rather than
parallel paths: if simulate computed ground truth differently from truth, the
two would diverge silently and nobody would know which was right.

THE GRID IS BUILT HERE. Everything below it is rate-free by construction
(§5.2) — the generator, the ground truth and the checker all take whatever t
they are given — so somebody has to decide, and the profile is where the rate
is declared.

A REJECTED SCENARIO STOPS HERE (§6.9). When its author declared
`enforce: "reject"` and the trajectory left its limits, nothing is built from
it: ConstraintViolationError, right after the check and before the devices.
Under "warn" the run is built and says it is violated.
"""

# Imports
import numpy as np

from ..errors import ConstraintViolationError
from ..profiles import Profile
from ..scenarios import Scenario
from ..sensors import IMU, GroundTruth
from ..sensors.constraints import ConstraintChecker
from ..sensors.generators import Generator
from . import _artifact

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


def ground_truth(scenario: Scenario, profile: Profile) -> tuple:
    """
    Steps 1 to 6: the ground truth and the constraint report.

    Returns (truth, sample, report, flags).

    READS ONE THING FROM THE PROFILE (§10.2): its sampling. Not noise, not
    bias, not saturation. The moment this reads a noise density it is no
    longer the instrument-free half, and the separation §7.2 rests on has
    quietly gone.

    THE CHECKER RUNS IN PARALLEL, NOT IN SEQUENCE (§7.3). It reads the same
    Generator that GroundTruth does and never touches the truth itself.

    AUTHORITATIVE TIER, on the oversampled grid. The exact peaks and spans are
    grid-free either way (§6.5), so the grid only affects the per-sample counts;
    using the oversampled one keeps the flag array index-aligned with Reference.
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
    refuse_rejected(scenario.limits.enforce, report.to_dict(), scenario.name)

    return truth, sample, report, flags


def refuse_rejected(enforce: str, constraints: dict, name: str) -> None:
    """
    Raise ConstraintViolationError when a "reject" scenario's own limits were
    exceeded. Shared with evaluate, which applies it to a loaded run.
    """
    if enforce == "reject" and constraints["violated"]:
        raise ConstraintViolationError(
            f"scenario {name!r} declares enforce \"reject\" and exceeds its "
            f"own limits: {', '.join(constraints['names'])}",
            report = constraints,
        )


def truth(scenario: Scenario, profile: Profile) -> tuple[dict, dict]:
    """Steps 1 to 5 (and 6): a truth-only run's (arrays, metadata)."""
    truth, sample, report, flags = ground_truth(scenario, profile)

    arrays = _artifact.truth_arrays(sample)
    arrays["flags"] = flags
    metadata = _artifact.metadata(
        scenario = scenario, profile = profile, truth = truth,
        report = report, seed = 0, sample = sample,
    )
    return arrays, metadata


def simulate(scenario: Scenario, profile: Profile, seed: int) -> tuple[dict, dict]:
    """
    Steps 1 to 8: a full run's (arrays, metadata).

    THE SEED TREE STARTS HERE (§8.7). One integer becomes a SeedSequence, which
    spawns three device children, each spawning three axis children — nine
    streams from one number, and the tree is what makes them independent rather
    than merely different.

    ONE SCENARIO, ONE LEVEL-1 CHILD. §8.7's level 1 is the corpus index, so a
    single run spawns once and uses child 0. A sweep over many scenarios spawns
    len(scenarios) children from the same master, which is what makes scenario
    k's noise identical whether it ran alone or as part of a batch.
    """
    truth, sample, report, flags = ground_truth(scenario, profile)

    master = np.random.SeedSequence(seed)
    scenario_seed = master.spawn(1)[0]

    imu = IMU(profile.config)
    measurement = imu.measure(sample.ideal, sample.t, scenario_seed)

    arrays = _artifact.truth_arrays(sample)
    arrays["flags"] = flags
    arrays.update(_artifact.measurement_arrays(measurement))

    # The gyroscope's true bias, as truth (§11.8): what a filter's bias() is
    # scored against. On the reference grid, where the device adds it, before
    # the anti-alias filter; only when the profile declares one, so a run
    # without a bias is file for file what it was.
    bias = profile.config.gyroscope.bias_at(sample.t)
    if bias is not None:
        arrays["gyro_bias_ref"] = np.ascontiguousarray(bias)

    metadata = _artifact.metadata(
        scenario = scenario, profile = profile, truth = truth,
        report = report, seed = seed, measurement = measurement,
        sample = sample,
    )
    return arrays, metadata