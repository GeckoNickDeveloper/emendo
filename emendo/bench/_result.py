"""
What an evaluation produced: a report, and the series behind it (v1.3.0).

TWO FILES, ONE CALL. Result.save("report") writes:

    report.json         the numbers (§10.4): degrees, deg/s, seconds
    report.series.zip   every per-sample quantity they were reduced from, flat
                        like the run artifact (§13.2), in radians:

        t.npy                       the scored span, from the start (s)
        <label>__q_est.npy          what the filter answered, (M, 4)
        <label>__total.npy, __tilt, __heading, __blind, __corrected   (M,)
        <label>__euler.npy          (M, 3) roll, pitch, yaw errors
        <label>__bias_error.npy     (M, 3) rad/s, if bias() answered
        <label>__nees.npy           (M,), if covariance() answered
        <kind>__windows.npy         (K, 2) [start, end) s, per disturbance kind
        gimbal__mask.npy            (M,) samples left out of roll, pitch, yaw

Enough to redraw every number in the report, and — with the run's quat_ref
beside q_est — to compute any metric emendo does not ship (C8).

JSON, NOT A TABLE. A report is consumed by a script far more often than read
by a person; summary() is the human form, derived from the same dict.
"""

# Imports
import io
import json
import zipfile
from os import PathLike
from pathlib import Path
from types import MappingProxyType

import numpy as np

from .. import metrics

# Implementation
class Result:
    """An evaluation's report and series. Built by evaluate."""

    def __init__(self, report: dict, series: dict, t: np.ndarray,
                 windows: dict, gimbal: np.ndarray):
        self._report = report
        self._series = MappingProxyType({
            label: MappingProxyType({name: _frozen(values)
                                     for name, values in arrays.items()})
            for label, arrays in series.items()})
        self._t = _frozen(t)
        self._windows = MappingProxyType({kind: _frozen(values)
                                          for kind, values in windows.items()})
        self._gimbal = _frozen(gimbal)

    @property
    def report(self) -> dict:
        """A copy of the report: what report.json holds."""
        return json.loads(json.dumps(self._report))

    @property
    def series(self) -> MappingProxyType:
        """label -> metric -> read-only array, radians, over the scored span."""
        return self._series

    @property
    def t(self) -> np.ndarray:
        """The scored span's times, from the start (s)."""
        return self._t

    @property
    def windows(self) -> MappingProxyType:
        """kind -> (K, 2) [start, end) disturbance windows, s from the start."""
        return self._windows

    @property
    def gimbal(self) -> np.ndarray:
        """(M,) samples left out of the roll, pitch and yaw summaries."""
        return self._gimbal

    @property
    def violated(self) -> bool:
        """The run's trajectory exceeded its own limits (under "warn")."""
        return bool(self._report["constraints"]["violated"])

    def save(self, path: "str | PathLike") -> tuple[Path, Path]:
        """
        Write <path>.json and <path>.series.zip. Returns both paths.

        `path` names both: "out/mahony" gives out/mahony.json and
        out/mahony.series.zip. A trailing ".json" is accepted and dropped.
        """
        base = Path(path)
        if base.suffix == ".json":
            base = base.with_suffix("")
        base.parent.mkdir(parents = True, exist_ok = True)
        report = base.with_name(base.name + ".json")
        archive = base.with_name(base.name + ".series.zip")

        report.write_text(json.dumps(self._report, indent = 2), encoding = "utf-8")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
            for name, values in self._members():
                buffer = io.BytesIO()
                np.save(buffer, values, allow_pickle = False)
                bundle.writestr(f"{name}.npy", buffer.getvalue())
        return report, archive

    def summary(self) -> str:
        """
        A table for the terminal: total error in §11.4's fixed order, then
        convergence. Derived from the same dict the file gets.
        """
        report = self._report
        start = report["start"]
        lines = [
            f"{report['scenario']['name']} x {report['profile']['name']} "
            f"(seed {report['seed']}, {report['samples']} samples, "
            f"{start['kind']} start at {start['at']:.3f} s)",
        ]
        if report["constraints"]["violated"]:
            # A run whose trajectory exceeded its own limits may still be
            # useful ("warn"), but a result read without knowing that is a
            # result misread.
            lines.append("  CONSTRAINTS VIOLATED: "
                         + ", ".join(report["constraints"]["names"]))

        width = max([16, *(len(label) + 2 for label in report["estimators"])])
        lines.append("  " + "estimator".ljust(width)
                     + "".join(column.rjust(10) for column in metrics.ORDER)
                     + "conv".rjust(10))
        for label, entry in report["estimators"].items():
            row = "  " + label.ljust(width)
            if "refused" in entry:
                lines.append(row + f"refused ({entry['refused']})")
                continue
            row += "".join(f"{entry['total'][column]:10.3f}"
                           for column in metrics.ORDER)
            convergence = entry["convergence_time"]
            row += f"{convergence:10.3f}" if convergence == convergence else "       n/a"
            lines.append(row)
        return "\n".join(lines)

    def __repr__(self) -> str:
        labels = ", ".join(self._report["estimators"])
        return f"Result({labels}; {self._report['samples']} samples)"

    def _members(self):
        """(name, array) for every member of the series archive."""
        yield "t", self._t
        for label, arrays in self._series.items():
            for name, values in arrays.items():
                yield f"{label}__{name}", values
        for kind, values in self._windows.items():
            yield f"{kind}__windows", values
        yield "gimbal__mask", self._gimbal


def _frozen(values) -> np.ndarray:
    array = np.array(values)
    array.setflags(write = False)
    return array