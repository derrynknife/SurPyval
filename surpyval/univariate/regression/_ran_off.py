"""Which Wald bounds of a regression with no finite maximum are right all the
same (``surpyval.utils.wald_maximum``), from the fit's own record of what ran
off.

Where covariates separate the failures from the units still running (Albert
and Anderson 1984), the coefficients move along a direction that lowers no
unit's likelihood. A unit seen to fail has the density of its age as its
likelihood, so its linear predictor, the constant of the baseline and all, does
not move along it: the likelihood would fall. The others go to a probability
of 1. What is left is the likelihood of the units that do not move, which has
an ordinary maximum, with an ordinary curvature. So

- a parameter that did not run off has the Wald bound of that likelihood; and
- so has a function of the predictor at a row of covariates that agrees, in
  the columns of the coefficients that ran off, with every unit that failed.
  Its predictor is one that does not move.

Anything else depends on a predictor that ran off.

That is so at the limit, and a search stops short of it, sometimes well short
(a proportional odds fit has been seen to stop where a survival bound was 10%
from the limit's). What is left to go is what the units that move still weigh
in the likelihood: the number of failures that the fit expects of them, where
none failed. A bound stays only where that is below :data:`FEW`.

``tests/univariate/regression/test_wald_without_maximum.py`` compares the
bounds that stay with those of the fit of the units that are left.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.warnings import ignoring_warnings

#: The failures expected of the units that move, in all, below which the fit is
#: taken to have reached its limit.
FEW = 1e-4


def names_of(limits: "dict[int, float]", names: Iterable[str]) -> frozenset:
    """The names of the parameters in ``limits``
    (``_fit_skeleton.verdict_limits``: index to limit), among ``names``."""
    names = list(names)
    return frozenset(names[i] for i in limits if i < len(names))


def rows_that_stay(
    rows: npt.ArrayLike, columns: Collection[int], Z: Any, c: Any
) -> npt.NDArray:
    """Which of ``rows`` of covariates have a predictor that did not run off
    with the coefficients of ``columns``, one ``bool`` each: those that agree
    there with every failure of the fit's data ``Z`` and ``c``. None does
    where the failures differ there.

    Examples
    --------
    Nobody failed in the second group. The first group's bounds are right:

    >>> from surpyval.univariate.regression._ran_off import rows_that_stay
    >>> Z, c = [[0.0], [0.0], [1.0], [1.0]], [0, 0, 1, 1]
    >>> rows_that_stay([[0.0], [1.0]], [0], Z, c).tolist()
    [True, False]
    """
    off = np.asarray(sorted(columns), dtype=int)
    at = np.atleast_2d(np.asarray(rows, dtype=float))[:, off]
    failed = failures_at(columns, Z, c)
    if failed is None:
        return np.zeros(len(at), dtype=bool)
    return np.asarray(np.all(at == failed, axis=1))


def failures_at(columns: Collection[int], Z: Any, c: Any) -> Any:
    """The covariates in ``columns`` that every failure has, or ``None``."""
    off = np.asarray(sorted(columns), dtype=int)
    failed = np.asarray(Z, dtype=float)[np.asarray(c) == 0][:, off]
    if not off.size or not len(failed) or np.any(failed != failed[0]):
        return None
    return failed[0]


def at_its_limit(model: Any, columns: Collection[int], data: Any) -> bool:
    """Whether the fit ``model`` is as good as at the limit that its
    coefficients of ``columns`` run off to: no unit that moves with them was
    seen to fail, and the fit expects fewer than :data:`FEW` failures of all
    of them. ``data`` has ``x``, ``Z``, ``c``, the counts ``n`` and, where
    units entered late, ``tl``. Only units seen to fail at an age, or still
    running, are judged: with any other, this is ``False``."""
    if data is None or np.ndim(data["Z"]) != 2:
        return False
    x, Z, c, n = (np.asarray(data[k], dtype=float) for k in "xZcn")
    if x.ndim != 1 or not np.all((c == 0) | (c == 1)):
        return False
    moves = ~rows_that_stay(Z, columns, Z, c)
    if not moves.any() or np.any(c[moves] == 0):
        return False
    with ignoring_warnings(), np.errstate(all="ignore"):
        H = np.asarray(model.Hf(x[moves], Z[moves]), dtype=float)
        tl = data.get("tl")
        if tl is not None:
            entered = np.asarray(tl, dtype=float)[moves]
            late = np.isfinite(entered)
            if late.any():
                H[late] -= np.asarray(
                    model.Hf(entered[late], Z[moves][late]), dtype=float
                )
        return bool(np.sum(n[moves] * H) < FEW)


def with_held(cov: npt.NDArray, off: Collection[int]) -> npt.NDArray:
    """The covariance ``cov`` with the parameters ``off`` held at their
    values, their rows and columns ``nan``: the inverse of the rest of the
    information. (That of a coefficient that ran off is rounding, and so is
    what it shares with the others in ``cov``.) One held already, ``nan`` on
    the diagonal of ``cov`` (a frailty's ``theta`` of 0), stays held.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.regression._ran_off import with_held
    >>> with_held(np.linalg.inv([[4.0, 1.0], [1.0, 2.0]]), [1]).round(3)
    array([[0.25,  nan],
           [ nan,  nan]])
    """
    out = np.full(np.shape(cov), np.nan)
    there = np.flatnonzero(~np.isnan(np.diag(cov)))
    information = np.linalg.inv(np.asarray(cov)[np.ix_(there, there)])
    stays = ~np.isin(there, list(off))
    out[np.ix_(there[stays], there[stays])] = np.linalg.inv(
        information[np.ix_(stays, stays)]
    )
    return out
