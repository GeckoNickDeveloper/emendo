"""
`emendo evaluate` — §9's step 9, and nothing else.

TAKES NEITHER -S NOR -I (§10.2). It reads a run artifact and an estimator name.
If this command ever needed a scenario or a profile, §1.3 would have broken —
and the failure would be an ImportError, because this module imports ahrs/ and
metrics/ and nothing from sensors/.

That is the separation made OBSERVABLE rather than merely documented: someone
with their own recordings runs this half, and `import emendo.sensors` never
happens.

THE GRIDS DO NOT MATCH, and reconciling them is this command's job. Reference is
oversampled; the three channels are each decimated by their own factor (§8.6).
An estimator runs on ONE timebase, so something has to choose it — and the
choice belongs here rather than inside an estimator, because a filter silently
resampling its own inputs would make two filters incomparable for reasons
unrelated to filtering.
"""

# Imports
import argparse
from pathlib import Path

import numpy as np

from .. import metrics
from ..ahrs import EstimatorRegistry
from ..errors import ConfigurationError
from . import _output

# Implementation
def estimator_name(text: str) -> str:
    """
    argparse type for -E: a registered estimator name.

    A CLI ERROR, NOT emendo's (ruling). The registry's KeyError is right for a
    library caller who passed a bad name in code; at the command line the same
    mistake is a mistyped argument, and argparse is what reports those — exit
    2, the usage line, and the registered names, before a run is read or a
    filter built.
    """
    names = EstimatorRegistry.names()
    if text not in names:
        raise argparse.ArgumentTypeError(
            f"unknown estimator {text!r} (registered: {', '.join(names)})")
    return text


def magnetic_reference(run: Path, metadata: dict) -> np.ndarray:
    """
    The local field every estimator is configured with: (3,) ENU, uT.

    READ FROM THE RUN, NEVER COMPUTED (§1.3). Computing it needs the magnetic
    model, which lives on the generating side; `generate` publishes it in the
    metadata instead, beside the anchor and date it was evaluated for. A file
    without it was not written by this emendo, and is refused by name rather
    than with a KeyError.
    """
    if "magnetic_reference" not in metadata:
        raise ConfigurationError(
            f"{run}: no magnetic_reference in its metadata, so no estimator can "
            f"be configured. Regenerate it with `emendo generate`."
        )
    return np.asarray(metadata["magnetic_reference"], dtype = float)

def align(arrays: dict) -> tuple:
    """
    Put the three channels and the reference on one grid.

    Returns (t, accel, gyro, mag, quat_ref, acc_kinematic_body).

    THE SLOWEST CHANNEL WINS. Each device grid is oversampled_rate / integer, so
    they nest: the coarsest is a subset of every other, and of the reference.
    Aligning to it is exact SUBSAMPLING — no interpolation, no invented samples,
    no filter applied twice.

    The alternative, upsampling to the fastest, would interpolate measurements
    the instrument never took. For an estimator that is strictly worse: it
    smooths noise the filter is supposed to see.

    GROUP DELAY IS NOT CORRECTED (§16.5). Index i of a channel corresponds to
    index i*d of the reference NOMINALLY; the measurement lags by the device's
    filter delay, which is in the metadata. Left alone because the lag is
    common-mode within a comparison — every estimator on the same run sees it,
    so rankings are unaffected — and because correcting it here would bake one
    analyst's choice into every result.
    """
    channels = ("accelerometer", "gyroscope", "magnetometer")
    lengths = {name: arrays[f"t_{name}"].size for name in channels}
    slowest = min(lengths, key = lengths.__getitem__)
    t = arrays[f"t_{slowest}"]

    aligned = []
    for name in channels:
        step, remainder = divmod(lengths[name], lengths[slowest])
        if remainder:
            raise ConfigurationError(
                f"{name} has {lengths[name]} samples and {slowest} has "
                f"{lengths[slowest]}; the grids do not nest, so aligning would "
                f"require interpolation. Use rate_divisor values that share a "
                f"common base."
            )
        aligned.append(arrays[name][::step][:t.size])

    reference_step = arrays["t_reference"].size // t.size
    quat_ref = arrays["quat_ref"][::reference_step][:t.size]
    acceleration = arrays["acc_kinematic_body"][::reference_step][:t.size]

    return (t, *aligned, quat_ref, acceleration)


def command(run: Path, estimators: list[str],
            dynamic_threshold: float = 1.0) -> dict:
    """
    Score one or more estimators against a run. Returns a report dict.

    THE ESTIMATOR NEVER SEES THE REFERENCE. It is given t and three channels;
    quat_ref goes only to the metrics. That is §7.2's ideal/reference split
    surviving all the way to the end of the pipeline — an estimator handed the
    answer key would score perfectly and mean nothing.
    """
    arrays, metadata = _output.read(run)

    if "accelerometer" not in arrays:
        raise ConfigurationError(
            f"{run}: truth-only artifact — no measurements to evaluate. "
            f"Use `emendo generate` to produce a run with device outputs."
        )

    t, accel, gyro, mag, quat_ref, acceleration = align(arrays)
    magnetic_ref = magnetic_reference(run, metadata)

    results = {}
    for name in estimators:
        estimator = EstimatorRegistry.resolve(name)(magnetic_ref = magnetic_ref)
        q_est = estimator.run(t, accel, gyro, mag)

        total = metrics.attitude_error(q_est, quat_ref)
        tilt = metrics.tilt_error(q_est, quat_ref)
        heading = metrics.heading_error(q_est, quat_ref)
        static, dynamic = metrics.dynamic_error(
            total, acceleration, threshold = dynamic_threshold,
        )

        results[name] = {
            # The VERSION, not just the name (§10.4). "madgwick scored 2.1
            # degrees" is not reproducible without knowing which madgwick — a
            # filter whose gain defaults changed between releases is a different
            # filter with the same name.
            "version": estimator.version,
            "total": metrics.summarize(total),
            "tilt": metrics.summarize(tilt),
            "heading": metrics.summarize(heading),
            "convergence_time": metrics.convergence_time(total, t),
            "steady_state": metrics.steady_state_error(total),
            "static_error": static,
            "dynamic_error": dynamic,
            "dynamic_threshold": dynamic_threshold,
        }

    return {
        "run": str(run),
        "samples": int(t.size),
        "rate": float(1.0 / np.median(np.diff(t))) if t.size > 1 else 0.0,
        # Carried forward so a report is self-describing: a reader should not
        # need the run file to know which scenario and seed produced it.
        "scenario": metadata["scenario"],
        "profile": metadata["profile"],
        "seed": metadata["seed"],
        "constraints": metadata["constraints"],
        "enforce": metadata["enforce"],
        "estimators": results,
    }