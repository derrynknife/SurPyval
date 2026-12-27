r"""Fits by spacings to data that were seen in one window, by the search that
finds the highest of the likelihood's peaks.

With one window for all the units, the product of spacings takes the window's
chance away once for each spacing, tied failure and censored unit. It is the
likelihood of the made up rows of ``direct_moments_and_spacings``, each in that
window: a row's own chance over the window's (Theorem 6 of
``docs/proofs/direct_moments_and_spacings.rst``). So a maximum-likelihood fit
of those rows is the fit by spacings, with all that is known of the likelihood
in a window: that the fit is the highest point, and which other peaks there
are.
"""

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.utils.no_maximum import PASSED_CHECKS, quiet_maximum_warnings
from surpyval.utils.surpyval_data import SurpyvalData
from surpyval.utils.warnings import ignoring_warnings

#: The families whose laws at the ends of their parameters are known
#: (``_truncated_maximum``). Of all but the two logistic ones every peak is
#: looked for (``_one_curve``)
_FAMILIES = (
    "Weibull_",
    "Gumbel_",
    "GumbelLEV_",
    "Normal_",
    "LogNormal_",
    "Logistic_",
    "LogLogistic_",
)


class Windowed(NamedTuple):
    """The parameters of the highest peak found, the log of the product of
    spacings there, the most that this can be higher anywhere (``None`` where
    that is not shown), and the other peaks. Or, where there is no highest
    point: ``towards``, the law that the product keeps rising towards, with
    the log of its own product."""

    params: npt.NDArray
    log_product: float
    gap: "float | None"
    other_peaks: tuple
    towards: "str | None" = None


def made_up_rows(
    x: npt.ArrayLike,
    c: npt.ArrayLike,
    n: npt.ArrayLike,
    window: "tuple[float, float]",
) -> SurpyvalData:
    """The rows whose likelihood is the product of spacings of the ages ``x``
    with the flags ``c`` and the counts ``n``, all seen in ``window``.

    Examples
    --------
    >>> from surpyval.univariate.parametric.fitters import (
    ...     spacings_in_a_window as windowed,
    ... )
    >>> rows = windowed.made_up_rows([3, 5, 8], [0, 0, 1], [1, 2, 1], (2, 9))
    >>> for row in zip(rows.x.tolist(), rows.c.tolist(), rows.n.tolist()):
    ...     print(row)
    ([3.0, 3.0], -1, 1)
    ([3.0, 5.0], 2, 1)
    ([5.0, 5.0], 0, 1)
    ([5.0, 5.0], 1, 1)
    ([8.0, 8.0], 1, 1)
    """
    ages, flags = np.asarray(x, dtype=float), np.asarray(c)
    counts = np.asarray(n)
    failed = flags == 0
    known, at = np.unique(ages[failed], return_inverse=True)
    ties = np.bincount(at.ravel(), counts[failed], known.size).astype(int)
    tied, others = ties > 1, ~failed
    low = [known[:1], known[:-1], known[-1:], known[tied], ages[others]]
    high = [known[:1], known[1:], known[-1:], known[tied], ages[others]]
    kinds = [
        [-1],
        np.full(known.size - 1, 2),
        [1],
        np.zeros(tied.sum()),
        flags[others],
    ]
    many = [np.ones(known.size + 1), ties[tied] - 1, counts[others]]
    size = known.size + 1 + int(tied.sum()) + int(others.sum())
    return SurpyvalData(
        np.column_stack([np.concatenate(low), np.concatenate(high)]),
        c=np.concatenate(kinds).astype(int),
        n=np.concatenate(many).astype(int),
        t=np.tile(np.asarray(window, dtype=float), (size, 1)),
    )


def is_above(
    dist: Any,
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    window: "tuple[float, float]",
    params: npt.NDArray,
    level: float,
) -> bool:
    """Whether the log of the product of spacings at ``params`` is above
    ``level``. By the made up rows: far out, a difference of chances of failure
    has no digits left.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters import (
    ...     spacings_in_a_window as windowed,
    ... )
    >>> data = np.array([3.0, 5.0]), np.zeros(2), np.ones(2), (2.0, np.inf)
    >>> windowed.is_above(sp.Weibull, *data, [5.0, 1.0], -99.0)
    True
    """
    with np.errstate(all="ignore"), ignoring_warnings():
        rows = made_up_rows(x, c, n, window)
        value = -float(dist._neg_ll_func(rows, *params, 0.0, 0.0, 1.0))
    return value > level + 1e-9 * max(1.0, abs(level))


def solve_in_a_window(
    dist: Any,
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    window: "tuple[float, float]",
) -> "Windowed | None":
    """The highest peak of the product of spacings, or ``None`` where the
    family's are not looked for in a window, or the search for it ended at no
    peak.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters import (
    ...     spacings_in_a_window as windowed,
    ... )
    >>> x, one = np.array([3.0, 5.0, 8.0, 9.0, 14.0]), np.ones(5, dtype=int)
    >>> found = windowed.solve_in_a_window(
    ...     sp.Weibull, x, 0 * one, one, (2.0, np.inf)
    ... )
    >>> found.params.round(3), found.gap <= 1e-6
    (array([7.298, 1.079]), True)
    """
    if family_of(dist) not in _FAMILIES or not np.any(c == 0):
        return None
    from ._truncated_maximum import limit_to_beat
    from .mle import asked_for

    with np.errstate(all="ignore"), ignoring_warnings():
        try:
            rows = made_up_rows(x, c, n, window)
            with asked_for(), quiet_maximum_warnings():
                fit = dist._fit_from_surpyval_data(rows, how="MLE")
        except (ValueError, ArithmeticError):
            return None
    if fit.maximum == "no finite maximum":
        with np.errstate(all="ignore"):
            limit = limit_to_beat(dist, rows)
        # (no peak that was found is above that law)
        if limit is None or not np.isfinite(limit.log_likelihood):
            return None
        if -float(fit._neg_ll) > limit.log_likelihood:
            return None
        nowhere = np.full(dist.k, np.nan)
        return Windowed(nowhere, limit.log_likelihood, None, (), limit.what)
    if fit.maximum not in PASSED_CHECKS:
        return None
    return Windowed(
        np.asarray(fit.params, dtype=float),
        -float(fit._neg_ll),
        fit.maximum_gap,
        tuple(fit.other_peaks),
    )
