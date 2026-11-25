"""
`emendo generate` — §9's flow through step 8.

GENERATE IS TRUTH PLUS THE DEVICE STAGE (§10.2), implemented as a composition
rather than a parallel path. Four commands sharing one pipeline is the point:
if `generate` computed ground truth differently from `truth`, the two would
diverge silently and nobody would know which was right.
"""

# Imports
from pathlib import Path

import numpy as np

from ..profiles import Profile
from ..scenarios import Scenario
from ..sensors import IMU
from . import _output, _truth

# Implementation
def command(scenario: Scenario, profile: Profile, out: Path, seed: int) -> Path:
    """
    Write a full run: reference, ideal channels, measurements and metadata.

    THE SEED TREE STARTS HERE (§8.7). One integer becomes a SeedSequence, which
    spawns three device children, each spawning three axis children — nine
    streams from one number, and the tree is what makes them independent rather
    than merely different.

    ONE SCENARIO, ONE LEVEL-1 CHILD. §8.7's level 1 is the corpus index, so a
    single run spawns once and uses child 0. A sweep over many scenarios spawns
    len(scenarios) children from the same master, which is what makes scenario
    k's noise identical whether it ran alone or as part of a batch.
    """
    _, truth, sample, report, flags = _truth.evaluate(scenario, profile)

    master = np.random.SeedSequence(seed)
    scenario_seed = master.spawn(1)[0]

    imu = IMU(profile.config)
    measurement = imu.measure(sample.ideal, sample.t, scenario_seed)

    arrays = _output.truth_arrays(sample)
    arrays["flags"] = flags
    arrays.update(_output.measurement_arrays(measurement))

    # The gyroscope's true bias, as truth (§11.8): what a filter's bias() is
    # scored against. On the reference grid, where the device adds it, before
    # the anti-alias filter; only when the profile declares one, so a run
    # without a bias is file for file what it was.
    bias = profile.config.gyroscope.bias_at(sample.t)
    if bias is not None:
        arrays["gyro_bias_ref"] = np.ascontiguousarray(bias)

    return _output.write(
        out,
        arrays,
        _output.metadata(
            scenario = scenario, profile = profile, truth = truth,
            report = report, seed = seed, measurement = measurement,
            sample = sample,
        ),
    )