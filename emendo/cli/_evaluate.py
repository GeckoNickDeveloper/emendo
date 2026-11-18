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
from ..constants import enumerations, ranges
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

def _interval(t: np.ndarray) -> float:
    """Mean sample interval: span over (samples - 1). Never span over samples."""
    return float(t[-1] - t[0]) / (t.size - 1) if t.size > 1 else np.inf


def _subsample(name: str, values: np.ndarray, t_from: np.ndarray,
               t: np.ndarray) -> np.ndarray:
    """
    values, sampled on t_from, reduced to the samples that fall on t.

    THE STEP COMES FROM INTERVALS, NOT COUNTS. A closed grid has k*M + 1
    samples, so a ratio of counts is k - 1 + something, and slicing by it drifts
    one sample per M. The ratio of intervals is the decimation itself, and it
    stays right when a decimation does not divide the record, where the device's
    slice drops the tail and a ratio of (samples - 1) would not be an integer.

    THE TIMES ARE THE PROOF. The step is only a candidate: the selected times
    must equal t, sample for sample, or the grids do not nest and the run is
    refused. Nothing is scored on a grid that was not checked.
    """
    step = 1
    if t.size > 1:
        step = max(1, round(_interval(t) / _interval(t_from)))
    selected = t_from[::step][:t.size]
    tolerance = ranges.Epsilons.GRID_ALIGNMENT
    if (selected.size != t.size
            or not np.allclose(selected, t, rtol = 0.0, atol = tolerance)):
        raise ConfigurationError(
            f"{name} ({t_from.size} samples) does not nest with the slowest "
            f"channel ({t.size} samples); aligning would require interpolation. "
            f"Use decimation values that divide one another."
        )
    return values[::step][:t.size]


#: Device name -> the estimator's name for the same channel.
_CHANNELS = {"accelerometer": "accel", "gyroscope": "gyro",
             "magnetometer": "mag"}


def _onto(name: str, values: np.ndarray, t_from: np.ndarray, t: np.ndarray,
          missing: str) -> np.ndarray:
    """
    A slower channel placed on the fastest grid t.

    Every sample it took must sit on t (to GRID_ALIGNMENT); a channel that does
    not nest is refused, never interpolated. Between its samples: the last one
    again ("repeat"), or NaN ("skip"), which Estimator.run hands on as None.
    """
    tolerance = ranges.Epsilons.GRID_ALIGNMENT
    index = np.clip(np.searchsorted(t, t_from - tolerance), 0, t.size - 1)
    if not np.allclose(t[index], t_from, rtol = 0.0, atol = tolerance):
        raise ConfigurationError(
            f"{name} ({t_from.size} samples) does not nest in the fastest "
            f"channel's grid ({t.size} samples); scoring would require "
            f"interpolation. Use decimation values that divide one another."
        )
    if missing == "skip":
        out = np.full((t.size, values.shape[1]), np.nan)
        out[index] = values
        return out
    latest = np.searchsorted(t_from, t + tolerance, side = "right") - 1
    return values[latest]


def align(arrays: dict, missing: str = "repeat") -> tuple:
    """
    Put the three channels and the reference on one grid.

    Returns (t, accel, gyro, mag, quat_ref, acc_kinematic_body).

    THE FASTEST CHANNEL WINS (multi-rate scoring, ruling of 17 November 2026).
    The run is scored at the rate the fastest sensor actually sampled, so no
    measurement is thrown away; a slower channel fills the instants it did not
    sample according to `missing` (enumerations.Missing): its last sample
    again, or NaN for "skip". Nothing is interpolated: each channel's own
    samples must sit on the fastest grid, and the reference is subsampled onto
    it exactly (_subsample).

    GROUP DELAY IS NOT CORRECTED (§8.3, §10.5, ruling). Each measurement lags
    by its device's filter delay; that is intended, stays in the data, and the
    report records each sensor's delay beside the scores.
    """
    if missing not in enumerations.Missing.MODES:
        raise ConfigurationError(
            f"missing must be one of {enumerations.Missing.MODES}; "
            f"got {missing!r}"
        )
    devices = tuple(_CHANNELS)
    fastest = min(devices, key = lambda name: _interval(arrays[f"t_{name}"]))
    t = arrays[f"t_{fastest}"]

    placed = [_onto(name, arrays[name], arrays[f"t_{name}"], t, missing)
              for name in devices]
    t_reference = arrays["t_reference"]
    quat_ref = _subsample("reference", arrays["quat_ref"], t_reference, t)
    acceleration = _subsample("reference", arrays["acc_kinematic_body"],
                              t_reference, t)

    return (t, *placed, quat_ref, acceleration)


def refusal(estimator, accel: np.ndarray, gyro: np.ndarray,
            mag: np.ndarray) -> str | None:
    """
    Why `estimator` cannot be scored on these channels, or None if it can.

    A channel with missing samples (NaN rows, "skip") that the estimator's
    SOURCE has no update without is a comparison that cannot be made fairly,
    so it is not made: the estimator is reported as refused, with no scores.
    """
    sparse = [label for label, values in (("accel", accel), ("gyro", gyro),
                                          ("mag", mag))
              if np.isnan(values).any()]
    unsupported = [label for label in sparse
                   if label not in estimator.SKIPPABLE]
    if not unsupported:
        return None
    return f"skip unsupported: {', '.join(unsupported)}"


def command(run: Path, estimators: list[str],
            dynamic_threshold: float = 1.0, missing: str = "repeat") -> dict:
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

    t, accel, gyro, mag, quat_ref, acceleration = align(arrays, missing)
    magnetic_ref = magnetic_reference(run, metadata)

    results = {}
    for name in estimators:
        estimator = EstimatorRegistry.resolve(name)(magnetic_ref = magnetic_ref)
        refused = refusal(estimator, accel, gyro, mag)
        if refused is not None:
            results[name] = {"version": estimator.version, "refused": refused}
            continue
        q_est = estimator.run(t, accel, gyro, mag)

        total = metrics.attitude_error(q_est, quat_ref)
        tilt = metrics.tilt_error(q_est, quat_ref)
        heading = metrics.heading_error(q_est, quat_ref)
        blind, corrected = metrics.field_error_split(q_est, quat_ref,
                                                magnetic_ref)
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
            # C4. The blind axis is the undisturbed anchor field's direction.
            # Summarized as a magnitude like every other error; the signed
            # mean is kept beside it, because a constant twist is a bias.
            "blind_axis": metrics.summarize(np.abs(blind)),
            "blind_axis_bias": float(np.mean(blind)),
            "corrected_axes": metrics.summarize(corrected),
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
        # Multi-rate scoring: how slower channels were filled, and each
        # sensor's anti-alias delay, which stays in the data uncompensated.
        "missing": missing,
        "group_delay": {name: metadata["devices"][name]["group_delay_seconds"]
                        for name in _CHANNELS},
        "estimators": results,
    }