"""
evaluate: filters x a run -> a Result (§9 step 9, v1.3.0).

TAKES A RUN, NOT A SCENARIO OR A PROFILE (§1.3). Everything a filter is told
about the place — the field, gravity — comes from the run's metadata, and the
truth it is scored against from the run's arrays.

ONE START, ONE GRID, EVERY FILTER. The run is aligned once onto the fastest
sensor's grid (§10.5), the start index found once, and every filter scored
against the same truth over the same span: the comparison is the point.

THE SCORED SPAN starts at the start index k — the initial rest's last sample,
or sample 0 without a rest — and every time in the report is relative to it.
The rest is never scored: a cold filter has seen all of it at once.

FAIL BEFORE RUNNING. Labels, versions, params, thresholds and the start are
checked before the first filter runs, so a typo in the tenth label does not
cost nine filters' worth of waiting.
"""

# Imports
import json
import math
import re
import time
from collections.abc import Mapping

import numpy as np

from .. import metrics
from ..ahrs import BaseEstimator, Environment
from ..constants import conventions, enumerations, ranges, schema
from ..errors import ConfigurationError
from . import _harness, _pipeline
from ._align import align, reference_on
from ._display import Display
from ._result import Result
from ._run import Run
from ._starts import Cold, Warm

# Implementation
#: A label names files in the series archive: <label>__<metric>.npy.
LABEL = re.compile(r"^[A-Za-z0-9._-]+$")
SEPARATOR = "__"


def evaluate(estimators, run, *, start: Cold | Warm | None = None,
             missing: str = enumerations.Missing.MODES[0],
             dynamic_threshold: float = ranges.MetricRanges.DYNAMIC_THRESHOLD,
             dipole_threshold: float = ranges.MetricRanges.DIPOLE_THRESHOLD,
             gimbal_limit: float = ranges.MetricRanges.GIMBAL_LIMIT,
             verbose: bool = True) -> Result:
    """
    Score one or more filters on one run.

    estimators         one BaseEstimator, a list of them (labelled by name), or a
                       dict of label -> estimator. Labels are [A-Za-z0-9._-],
                       without "__", and unique.
    run                a Run, or the path to a saved one.
    start              Cold() (default) or Warm(offset=...).
    missing            how a slower channel fills the fastest grid: "repeat"
                       (default) or "skip" (§10.5).
    dynamic_threshold  m/s²: |acc_kinematic_body| above it is dynamic.
    dipole_threshold   µT: |dipole field| above it is disturbed.
    gimbal_limit       rad: |pitch| beyond it leaves roll and yaw out.
    verbose            print the evaluation's progress to stderr (default).
    """
    run = run if isinstance(run, Run) else Run.load(run)
    metadata = run.metadata
    if run.truth_only:
        raise ConfigurationError(
            f"{run.path or 'this run'}: a truth-only run has no measurements "
            f"to evaluate; build one with simulate")
    _pipeline.refuse_rejected(metadata["enforce"], metadata["constraints"],
                              metadata["scenario"]["name"])

    start = Cold() if start is None else start
    if not isinstance(start, (Cold, Warm)):
        raise TypeError(f"start must be Cold() or Warm(...); got {start!r}")
    labelled = _labelled(estimators)
    heads = {label: _head(estimator) for label, estimator in labelled}
    _positive("dynamic_threshold", dynamic_threshold)
    _positive("dipole_threshold", dipole_threshold)
    if not 0.0 < gimbal_limit < math.pi / 2:
        raise ConfigurationError(
            f"gimbal_limit must be in (0, pi/2) rad; got {gimbal_limit!r}",
            loc = ("gimbal_limit",))

    arrays = dict(run.arrays)
    t, accel, gyro, mag, quat_ref, acceleration = align(arrays, missing)
    k = _start_index(t, metadata, start)
    channels = dict(zip(conventions.Channels.ESTIMATOR, (accel, gyro, mag)))
    for values in channels.values():
        values.setflags(write = False)
    inputs = _harness.Inputs(t = t, channels = channels, quat_ref = quat_ref,
                             env = _environment(run, metadata), start_index = k)

    span = _Span(arrays, t, quat_ref, acceleration, k,
                 dynamic_threshold, dipole_threshold, gimbal_limit)

    entries, series = {}, {}
    report = {
        "schema_version": schema.Schema.REPORT_CURRENT,
        "run": None if run.path is None else str(run.path),
        "samples": int(span.t.size),
        "rate": float(1.0 / np.median(np.diff(t))) if t.size > 1 else 0.0,
        # Carried forward so a report is self-describing: a reader should not
        # need the run file to know which scenario and seed produced it.
        "scenario": metadata["scenario"],
        "profile": metadata["profile"],
        "seed": metadata["seed"],
        "constraints": metadata["constraints"],
        "enforce": metadata["enforce"],
        "missing": missing,
        "group_delay": {device: metadata["devices"][device]["group_delay_seconds"]
                        for device in conventions.Channels.ALL},
        "start": {**start.describe(), "at": float(t[k])},
        "thresholds": {"dynamic": float(dynamic_threshold),
                       "dipole": float(dipole_threshold),
                       "gimbal": float(np.degrees(gimbal_limit))},
        "angle_units": "deg",
        "estimators": entries,
    }

    display = Display(verbose)
    display.header(report, duration = float(t[-1]))
    for number, (label, estimator) in enumerate(labelled):
        display.estimator(label, first = number == 0)
        began = time.perf_counter()
        try:
            trace = _harness.run(estimator, inputs, start,
                                 progress = display.progress if display.tty else None)
        except BaseException:
            display.interrupted()
            raise
        if isinstance(trace, str):
            entries[label] = {**heads[label], "start": start.describe(),
                              "refused": trace}
            display.refused(trace)
            continue
        try:
            entries[label], series[label] = span.score(trace, heads[label],
                                                       inputs.env)
        except ValueError as error:                 # a singular covariance
            entries[label] = {**heads[label], "start": start.describe(),
                              "refused": f"invalid covariance: {error}"}
            display.refused(entries[label]["refused"])
            continue
        display.done(entries[label], time.perf_counter() - began)
    return Result(report, series, span.t, span.windows, span.gimbal)


# ── Checks ───────────────────────────────────────────────────────────────────

def _labelled(estimators) -> list[tuple[str, BaseEstimator]]:
    """(label, estimator) pairs, checked: the dict key, else the name."""
    if isinstance(estimators, BaseEstimator):
        pairs = [(estimators.name, estimators)]
    elif isinstance(estimators, Mapping):
        pairs = list(estimators.items())
    elif isinstance(estimators, (list, tuple)):
        pairs = [(getattr(estimator, "name", None), estimator)
                 for estimator in estimators]
    else:
        raise TypeError(f"estimators must be an estimator, a list or a dict; "
                        f"got {type(estimators).__name__}")
    if not pairs:
        raise ValueError("no estimators to evaluate")

    seen = set()
    for label, estimator in pairs:
        if not isinstance(estimator, BaseEstimator):
            raise TypeError(f"{label!r}: not a BaseEstimator "
                            f"({type(estimator).__name__})")
        if (not isinstance(label, str) or not LABEL.match(label)
                or SEPARATOR in label):
            raise ValueError(
                f"label {label!r} must be letters, digits, '.', '_' or '-', "
                f"without '{SEPARATOR}': it names files in the series archive")
        if label in seen:
            raise ValueError(
                f"label {label!r} is used twice; give one of the filters "
                f"another name= or a dict key")
        seen.add(label)
    return pairs


def _head(estimator: BaseEstimator) -> dict:
    """name, version and params: what every entry carries, refused or not."""
    version = estimator.version
    if not isinstance(version, str) or not version.strip():
        raise TypeError(f"{estimator.name}: version must be a non-empty "
                        f"string; got {version!r}")
    params = estimator.params
    try:
        if not isinstance(params, dict):
            raise TypeError
        params = json.loads(json.dumps(params, allow_nan = False))
    except (TypeError, ValueError):
        raise TypeError(f"{estimator.name}: params must be a JSON-serialisable "
                        f"dict, matrices as nested lists; got {params!r}") from None
    return {"name": estimator.name, "version": version, "params": params}


def _positive(name: str, value) -> None:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0.0):
        raise ConfigurationError(f"{name} must be a finite positive number; "
                                 f"got {value!r}", loc = (name,))


def _environment(run: Run, metadata: dict) -> Environment:
    """READ FROM THE RUN, NEVER COMPUTED (§1.3)."""
    if "magnetic_reference" not in metadata:
        raise ConfigurationError(
            f"{run.path or 'this run'}: no magnetic_reference in its metadata, "
            f"so no filter can be told the field; simulate it again")
    return Environment(magnetic_reference = metadata["magnetic_reference"],
                       gravity_magnitude = metadata["gravity_magnitude"])


def _start_index(t: np.ndarray, metadata: dict, start) -> int:
    """The initial rest's last sample on t, or 0 without a rest."""
    rest = (metadata.get("rest_stillness") or {}).get("before")
    if rest is None:
        if start.kind == "cold":
            raise ConfigurationError(
                "a cold start initialises on the scenario's initial rest, and "
                "this run's scenario declares none (rest.before): add one, or "
                "use Warm()")
        return 0
    k = int(np.searchsorted(t, rest["seconds"] + ranges.Epsilons.GRID_ALIGNMENT,
                            side = "right")) - 1
    if k >= t.size - 1:
        raise ConfigurationError("the initial rest covers the whole run: "
                                 "nothing is left to score")
    return k


# ── Scoring ──────────────────────────────────────────────────────────────────

class _Span:
    """The scored span's truth, masks and windows, shared by every filter."""

    def __init__(self, arrays, t, quat_ref, acceleration, k,
                 dynamic_threshold, dipole_threshold, gimbal_limit):
        self.k = k
        self.t = t[k:] - t[k]
        self.quat_ref = quat_ref[k:]
        self.acceleration = acceleration[k:]
        self.dynamic_threshold = dynamic_threshold
        self.gimbal = metrics.gimbal_mask(self.quat_ref, gimbal_limit)

        size = self.t.size
        dipole = reference_on(arrays, "dipole_magnetic_field", t)
        hard_iron = reference_on(arrays, "hard_iron", t)
        bias = reference_on(arrays, "gyro_bias_ref", t)
        self.masks = {
            "dipole": (np.zeros(size, dtype = bool) if dipole is None
                       else metrics.dipole_mask(dipole[k:], dipole_threshold)),
            # Against the RUN's first sample; the rest holds it, so the same.
            "hard_iron": (np.zeros(size, dtype = bool) if hard_iron is None
                          else metrics.hard_iron_mask(hard_iron)[k:]),
            "dynamic": metrics.dynamic_mask(self.acceleration, dynamic_threshold),
        }
        self.windows = {kind: metrics.disturbance_windows(self.masks[kind], self.t)
                        for kind in enumerations.Disturbances.KINDS}
        # A run without a declared bias has a zero one (ruling).
        self.bias_ref = np.zeros((size, 3)) if bias is None else bias[k:]

    def score(self, trace: _harness.Trace, head: dict,
              env: Environment) -> tuple[dict, dict]:
        """One filter's report entry (degrees) and series (radians)."""
        q, ref = trace.q_est, self.quat_ref
        total = metrics.attitude_error(q, ref)
        tilt = metrics.tilt_error(q, ref)
        heading = metrics.heading_error(q, ref)
        blind, corrected = metrics.field_error_split(q, ref, env.magnetic_reference)
        euler = metrics.euler_error(q, ref)
        static, dynamic = metrics.dynamic_error(total, self.acceleration,
                                                threshold = self.dynamic_threshold)
        kept = ~self.gimbal

        entry = {
            **head,
            "total": _degrees(total),
            "tilt": _degrees(tilt),
            "heading": _degrees(heading),
            # C4. The blind axis is the undisturbed anchor field's direction.
            # Summarized as a magnitude like every other error; the signed
            # mean is kept beside it, because a constant twist is a bias.
            "blind_axis": _degrees(np.abs(blind)),
            "corrected_axes": _degrees(corrected),
            **{axis: _degrees(np.abs(euler[kept, column]))
               for column, axis in enumerate(conventions.Angles.AUTHORED_ORDER)},
            "gimbal_excluded": int(self.gimbal.sum()),
            "blind_axis_bias": float(np.degrees(np.mean(blind))),
            "convergence_time": metrics.convergence_time(total, self.t),
            "steady_state": float(np.degrees(metrics.steady_state_error(total))),
            "static_error": float(np.degrees(static)),
            "dynamic_error": float(np.degrees(dynamic)),
            "disturbances": {kind: self._disturbance(kind, total)
                             for kind in enumerations.Disturbances.KINDS},
        }
        series = {"q_est": q, "total": total, "tilt": tilt, "heading": heading,
                  "blind": blind, "corrected": corrected, "euler": euler}

        if trace.bias is not None:
            error = metrics.bias_error(trace.bias, self.bias_ref)
            entry["bias"] = {
                **{axis: _degrees(np.abs(error[:, column]))
                   for column, axis in enumerate(("x", "y", "z"))},
                "norm": _degrees(np.linalg.norm(error, axis = 1)),
            }
            series["bias_error"] = error
        if trace.covariance is not None:
            values = metrics.nees(q, ref, trace.covariance)
            entry["nees"] = metrics.summarize_nees(values)
            series["nees"] = values
        return entry, series

    def _disturbance(self, kind: str, total: np.ndarray) -> dict:
        windows = self.windows[kind]
        recovery = metrics.recovery_time(total, self.t, windows)
        settled = recovery[~np.isnan(recovery)]
        return {
            "windows": int(windows.shape[0]),
            "duration": float(np.sum(windows[:, 1] - windows[:, 0])),
            "error": _degrees(total[self.masks[kind]]),
            "recovery": {
                "median": float(np.median(settled)) if settled.size else math.nan,
                "max": float(np.max(settled)) if settled.size else math.nan,
            },
        }


def _degrees(values: np.ndarray) -> dict:
    """§11.4's four reductions of a radian quantity, in degrees."""
    return {stat: float(np.degrees(value))
            for stat, value in metrics.summarize(values).items()}