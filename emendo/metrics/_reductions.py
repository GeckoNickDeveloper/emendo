"""
Summary statistics (§11.4).

FOUR REDUCTIONS, IN A FIXED ORDER. §11.4 fixes the set and the order so every
published table has the same columns in the same places — a comparison across
papers is only possible if "the numbers" means the same numbers.

NO MASK PARAMETER. A caller wanting a subset slices first: rms(e[dynamic]) says
plainly what it does, while rms(e, mask=dynamic) is the same operation in a
second spelling, and two call sites doing the same thing should not look
different. numpy already provides the slice.

EMPTY INPUT RETURNS nan, not 0.0. An empty selection means "no samples met this
condition", and zero would read as perfect performance.
"""

# Imports
import numpy as np

# Implementation
#: The order §11.4 fixes. A report renders columns in this sequence, and a
#: consumer reading two reports can line them up without inspecting headers.
ORDER = ("rms", "median", "p95", "max")


def rms(values: np.ndarray) -> float:
    """
    Root mean square.

    The default summary because it penalises large excursions more than a mean
    does — an estimator with a brief 30-degree failure and one with a steady
    3-degree offset should not report the same number, and a mean would come
    close to saying they do.
    """
    values = np.asarray(values, dtype = float)
    if values.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(values ** 2)))


def median(values: np.ndarray) -> float:
    """
    The typical error, insensitive to a few bad samples.

    Reported ALONGSIDE rms rather than instead of it: a large gap between the
    two is itself the finding, saying the error is dominated by excursions
    rather than by a steady offset.
    """
    values = np.asarray(values, dtype = float)
    if values.size == 0:
        return float("nan")
    return float(np.median(values))


def p95(values: np.ndarray) -> float:
    """
    95th percentile — a bad moment, but not the worst one.

    Between median and max, and more stable than either for comparing runs: it
    captures tail behaviour without being decided by a single sample.
    """
    values = np.asarray(values, dtype = float)
    if values.size == 0:
        return float("nan")
    return float(np.percentile(values, 95.0))


def maximum(values: np.ndarray) -> float:
    """
    The worst sample.

    Named `maximum` rather than `max` so it does not shadow the builtin at
    every call site that does `from ._reductions import *`-style imports. ORDER
    still spells it "max", because that is the column name.

    Fragile by nature — one sample decides it — which is why it is the last of
    the four and not the headline.
    """
    values = np.asarray(values, dtype = float)
    if values.size == 0:
        return float("nan")
    return float(np.max(values))


def summarize(values: np.ndarray) -> dict[str, float]:
    """
    All four, keyed and in ORDER.

    What a report row is built from. Keyed by the same strings ORDER lists, so a
    consumer iterating ORDER gets the columns in the fixed sequence.
    """
    return {
        "rms": rms(values),
        "median": median(values),
        "p95": p95(values),
        "max": maximum(values),
    }