"""
`emendo evaluate --out` — writing the report (§10.4).

JSON, NOT A FORMATTED TABLE. A report is consumed by a script far more often
than read by a person, and §13.5's sweep aggregates hundreds of them. The
human-readable form is the terminal summary below, which is derived from the
same dict rather than being a second rendering of the same numbers.

ANGLES ARE WRITTEN IN DEGREES. Everything inside the library is radians
(conventions.Angles.INTERNAL) and every published array stays that way — but a
report is read, and "2.1" is a number a person can hold while "0.0367" is not.
The unit is named in the file so the conversion is not a guess.
"""

# Imports
import json
from pathlib import Path

import numpy as np

from .. import metrics

# Implementation
ANGLE_KEYS = ("total", "tilt", "heading", "blind_axis", "corrected_axes")
SCALAR_ANGLE_KEYS = ("steady_state", "static_error", "dynamic_error",
                     "blind_axis_bias")


def to_degrees(report: dict) -> dict:
    """
    Convert every angular figure to degrees, leaving times and counts alone.

    Deliberately NOT done at the metric — §11 returns radians because that is
    the internal convention and a metric is a library function. The conversion
    is a presentation choice and belongs at the presentation layer.
    """
    out = json.loads(json.dumps(report))     # deep copy, json-safe by construction
    out["angle_units"] = "deg"

    for name, result in out["estimators"].items():
        if "refused" in result:                 # no scores to convert
            continue
        for key in ANGLE_KEYS:
            result[key] = {stat: float(np.degrees(value))
                           for stat, value in result[key].items()}
        for key in SCALAR_ANGLE_KEYS:
            result[key] = float(np.degrees(result[key]))

    return out


def write(report: dict, out: Path) -> Path:
    """Write the report as JSON, in degrees."""
    out = Path(out).with_suffix(".json")
    out.parent.mkdir(parents = True, exist_ok = True)
    out.write_text(json.dumps(to_degrees(report), indent = 2), encoding = "utf-8")
    return out


def summarize(report: dict) -> str:
    """
    A terminal summary, derived from the same dict the file gets.

    COLUMNS IN §11.4's FIXED ORDER. Every published table has the same columns
    in the same places, which is what makes a comparison across runs — or across
    papers — possible without inspecting headers.
    """
    degrees = to_degrees(report)
    lines = [
        f"{degrees['scenario']['name']} x {degrees['profile']['name']} "
        f"(seed {degrees['seed']}, {degrees['samples']} samples)",
    ]

    constraints = degrees["constraints"]
    if constraints["violated"]:
        # Surfaced prominently: a run whose trajectory exceeded its own limits
        # may still be useful (§6.9's "warn"), but a result read without knowing
        # that is a result misread.
        lines.append(f"  CONSTRAINTS VIOLATED: {', '.join(constraints['names'])}")

    header = "  " + "estimator".ljust(16) + "".join(
        column.rjust(10) for column in metrics.ORDER
    ) + "conv".rjust(10)
    lines.append(header)

    for name, result in degrees["estimators"].items():
        row = "  " + f"{name}".ljust(16)
        if "refused" in result:
            lines.append(row + f"refused ({result['refused']})")
            continue
        row += "".join(f"{result['total'][column]:10.3f}"
                       for column in metrics.ORDER)
        convergence = result["convergence_time"]
        row += f"{convergence:10.3f}" if convergence == convergence else "       n/a"
        lines.append(row)

    return "\n".join(lines)