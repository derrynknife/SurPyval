"""Data with no maximum under a competing-risks regression whose causes are
fitted together, told before the search, a cause at a time.

A cause's hazard enters the likelihood of every row, but of the other
causes' failures only through the survival of this one: for cause ``k`` a
unit that failed from another cause, or ran on, is one still running.

**Covariates that separate the cause's failures from the other units.**
Let the cause's coefficients move so that its hazard stays as it is at its
own failures and falls at some other unit, or rises at one found failed by
its first inspection. Everything else is held. Then every row's factor
rises or stays:

- a unit still running at ``x``, whichever other cause it failed from
  there: :math:`S_k(x \\mid Z)`;
- one found to have failed from another cause ``j`` in :math:`(a, b]`:
  :math:`\\int_a^b f_j \\prod_{i \\neq j} S_i`, which holds :math:`S_k` at
  each point;
- one found to have failed from cause ``k`` by its first inspection
  ``b``: :math:`E[g(T); T \\le b]` with ``T`` the life under cause ``k``
  alone and ``g`` the other causes' survival, which falls with the age.
  This rises as ``T`` moves to earlier ages;
- one found failed by then from a cause not known: one less the product of
  the causes' survivals.

A window of cause ``k`` that starts later, or of a cause not known, can
move either way: its unit is held still, as an exact failure is. With
delayed entry the factors are those of the cumulative hazard after the
entry, and the same holds for proportional hazards; of other families
nothing is said there.

**One age.** Where every failure from the cause is at one age, known
exactly, and no unit is known to have been running after it, the cause's
law can gather there, and the density with it grows without bound. (With
its failures known by windows alone the likelihood is bounded, and how it
moves then hangs on the other causes: nothing is said.)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.univariate.regression._no_maximum import (
    Words,
    baseline_start,
    refusal_wanted,
    refuse_separated,
)
from surpyval.utils.no_maximum import refused_in
from surpyval.utils.no_maximum_proof import one_age, rows_of
from surpyval.utils.surpyval_data import SurpyvalData

#: What is said of a cause's coefficients, and what to do. (These models
#: take no penalty and hold no parameter.)
WORDS = Words(
    because=(
        "a covariate separates the failures from this cause from the other "
        "units, as a group in which nothing failed from it does"
    ),
    instead="Merge the group with another, or leave the covariate out.",
    give=(
        "give this cause a baseline with no shape of its own, such as the "
        "Exponential"
    ),
)


def refuse_one_age(
    label: Any, dist: Any, low: npt.NDArray, high: npt.NDArray, n: npt.NDArray
) -> None:
    """Refuse (:class:`~surpyval.utils.no_maximum.NoFiniteMaximumError`)
    data in which every failure from the cause ``label``, whose baseline is
    ``dist``, is at one age known exactly, if that baseline can gather
    there. ``low`` and ``high`` as for :func:`refuse_separated_cause`."""
    rows = rows_of(
        low, high, np.zeros((low.size, 0)), n, start=dist.support[0]
    )
    if not (rows.exact.any() and one_age(rows)):
        return
    c = np.select([low == high, np.isinf(high), np.isinf(low)], [0, 1, -1], 2)
    x = np.column_stack([low, high])
    x = np.where(np.isfinite(x), x, x[:, ::-1])
    with refused_in(f"cause {label!r}"):
        baseline_start(
            dist, SurpyvalData(x, c, n, group_and_sort=True), True, words=WORDS
        )


def refuse_separated_cause(
    label: Any,
    dist: Any,
    low: npt.NDArray,
    high: npt.NDArray,
    Z: npt.NDArray,
    n: npt.NDArray,
    names: list[str],
    constant: bool,
    still: npt.NDArray | None = None,
) -> None:
    """Refuse data in which the covariates separate the failures from the
    cause ``label``, whose baseline is ``dist``, from the other units (not
    where a refusal is not wanted: ``refusal_wanted``).

    ``low`` and ``high`` are the ages between which each unit failed from
    this cause: equal for an exact failure, ``high`` infinite for a unit
    known to have been running at ``low``, free of this cause's failure,
    and ``low`` minus infinite for one found failed by its first
    inspection. ``Z`` are the columns whose coefficients, called ``names``,
    are free, and ``constant`` whether the baseline takes in a constant.
    The rows ``still`` are not to be moved, for a reason of the
    caller's."""
    if not names or not refusal_wanted():
        return
    start = float(dist.support[0])
    if still is not None:
        # (an exact failure, at any age, is a row that may not move)
        at = 1.0 + max(start, 0.0)
        low, high = np.where(still, at, low), np.where(still, at, high)
    with refused_in(f"cause {label!r}"):
        refuse_separated(
            rows_of(low, high, Z, n, start=start), constant, names, WORDS
        )
