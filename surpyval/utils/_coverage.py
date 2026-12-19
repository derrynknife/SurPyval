"""The coverage count behind every Monte Carlo coverage in SurPyval: the
calibration studies' ``check_coverage`` (``surpyval/tests/calibration/
_montecarlo.py``) and the check a user runs on a fitted model
(``Parametric.coverage_check``). One engine, so the two count the same
way.

A replicate's interval ``[lower, upper]`` covers the truth when
``lower <= truth <= upper``. A ``nan`` end is a miss: an interval the
method failed to produce is not an interval that covered. A one-sided
bound is an interval with an infinite end.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = ["covered", "coverage_counts", "rate_se", "CoverageCounts"]


def rate_se(p: float, reps: int) -> float:
    """Monte Carlo standard error of a proportion ``p`` estimated from
    ``reps`` replicates, ``sqrt(p (1 - p) / reps)``.

    Examples
    --------
    >>> from surpyval.utils._coverage import rate_se
    >>> round(rate_se(0.95, 1000), 5)
    0.00689
    """
    return math.sqrt(p * (1.0 - p) / reps)


def covered(lower: Any, upper: Any, truth: Any) -> npt.NDArray:
    """Whether each replicate's ``[lower, upper]`` holds ``truth``: one
    row per replicate (and optionally one column per quantity, against
    the matching entry of ``truth``). A ``nan`` end is a miss.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.utils._coverage import covered
    >>> covered([0.0, 2.0, np.nan], [1.0, 3.0, 9.0], 0.5)
    array([ True, False, False])
    """
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    return (lower <= truth) & (truth <= upper)


@dataclass(frozen=True)
class CoverageCounts:
    """The counts of a coverage over ``reps`` replicates, one entry per
    quantity: ``hits`` (the interval held the truth), ``below`` (the
    whole interval lay below the truth: its upper end was short),
    ``above`` (the whole interval lay above it), ``missing`` (an end was
    ``nan``). Every replicate is in exactly one of the four.
    """

    hits: npt.NDArray
    below: npt.NDArray
    above: npt.NDArray
    missing: npt.NDArray
    reps: int

    @property
    def coverage(self) -> npt.NDArray:
        """``hits / reps``: a missing interval is a miss."""
        return np.asarray(self.hits / self.reps, dtype=float)

    @property
    def standard_error(self) -> npt.NDArray:
        """The Monte Carlo standard error of each coverage, at the
        coverage observed: ``sqrt(c (1 - c) / reps)``."""
        c = self.coverage
        return np.sqrt(c * (1.0 - c) / self.reps)


def coverage_counts(lower: Any, upper: Any, truth: Any) -> CoverageCounts:
    """Count the coverage of ``truth`` by ``[lower, upper]`` over the first
    axis (see :func:`covered`), and the misses by side.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.utils._coverage import coverage_counts
    >>> counts = coverage_counts([0.0, 2.0, np.nan, -1.0],
    ...                          [1.0, 3.0, 9.0, 0.2], 0.5)
    >>> counts.hits, counts.above, counts.below, counts.missing
    (array([1]), array([1]), array([1]), array([1]))
    >>> counts.coverage
    array([0.25])
    """
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if lower.ndim == 1:
        lower = lower[:, None]
        upper = upper[:, None]
    truth = np.asarray(truth, dtype=float)
    hit = covered(lower, upper, truth)
    missing = np.isnan(lower) | np.isnan(upper)
    # every replicate in exactly one count, an inverted interval too
    below = ~missing & ~hit & (upper < truth)
    above = ~missing & ~hit & ~below
    return CoverageCounts(
        hits=hit.sum(axis=0),
        below=below.sum(axis=0),
        above=above.sum(axis=0),
        missing=missing.sum(axis=0),
        reps=int(lower.shape[0]),
    )
