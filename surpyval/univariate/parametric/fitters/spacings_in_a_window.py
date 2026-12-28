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
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    quiet_maximum_warnings,
)
from surpyval.utils.surpyval_data import SurpyvalData
from surpyval.utils.warnings import ignoring_warnings

from .direct_moments_and_spacings import same_chances

#: The families whose laws at the ends of their parameters are known
#: (``_truncated_maximum``), and whose peaks are looked for (``_one_curve``,
#: ``_logistic_peaks``)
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
    that is not shown), the other peaks, and whether the search for it
    ``passed`` its checks, with the ``theorem`` that ``gap`` is by and the one
    that says that there is a highest. Or, where there is no highest point:
    ``towards``, the law that the product keeps rising towards, with the log of
    its own product."""

    params: npt.NDArray
    log_product: float
    gap: "float | None" = None
    other_peaks: tuple = ()
    passed: bool = True
    towards: "str | None" = None
    theorem: str = ""
    exists_theorem: str = ""


#: That the product is the likelihood of the made up rows
_THEOREM = "proofs/direct_moments_and_spacings: Theorem 6"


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


def log_product(dist: Any, rows: SurpyvalData, params: npt.ArrayLike) -> float:
    """The log of the product of spacings at ``params``, by its made up
    ``rows``. Far out in a tail the family's own (``neg_mean_D``) has no digits
    left, as it takes each spacing from two chances of failure next to 1.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters import (
    ...     spacings_in_a_window as windowed,
    ... )
    >>> data = [3, 5, 8], [0, 0, 1], [1, 2, 1], (2, 9)
    >>> rows = windowed.made_up_rows(*data)
    >>> round(windowed.log_product(sp.Weibull, rows, [5.0, 2.0]), 6)
    -8.237128
    """
    values = np.asarray(params, dtype=float)
    if not np.all(np.isfinite(values)):
        return -np.inf
    with np.errstate(all="ignore"), ignoring_warnings():
        found = -float(dist._neg_ll_func(rows, *values, 0.0, 0.0, 1.0))
    return found if np.isfinite(found) else -np.inf


def is_its_own(
    dist: Any,
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    window: "tuple[float, float]",
    found: Windowed,
) -> bool:
    """Whether the product of spacings of ``dist`` itself is what was
    ``found``, and not one with a function that was put in its place: by the
    chances of failure, and by the product itself where their differences have
    digits left."""
    params = found.params
    with np.errstate(all="ignore"):
        low, high = (
            float(dist.ff(end, *params)) if np.isfinite(end) else whole
            for end, whole in zip(window, (0.0, 1.0))
        )
        by = np.asarray(dist.ff(x, *params), dtype=float)
        spaced = np.diff(np.r_[low, np.sort(by[c == 0]), high])
        parts = np.r_[spaced, high - by[c == 1], by[c == -1] - low]
        counts = np.r_[np.ones(spaced.size), n[c == 1], n[c == -1]]
        # What the last digit of a chance and of a standardised age does
        size = 1.0 + abs(float(params[0] / params[1]))
        lost = float(np.sum(counts / parts)) + np.sum(n) / (high - low)
        rounding = 16.0 * np.finfo(float).eps * (size + params[1]) * lost
        ends = [end for end in window if np.isfinite(end)]
        if not same_chances(dist, params, np.r_[x, ends]):
            return False
        if not (np.all(parts > 0) and rounding < 0.1):
            return True
        total = float(np.sum(n))
        own = -total * float(dist.neg_mean_D(x, c, n, *window, *params))
    size = max(abs(found.log_product), total)
    return abs(own - found.log_product) <= 1e-6 * size + rounding


def solve_in_a_window(
    dist: Any,
    rows: SurpyvalData,
) -> "Windowed | None":
    """The highest peak of the product of spacings with the made up
    ``rows``, or ``None`` where the
    family's are not looked for in a window, or the search for it ended at no
    peak.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters import (
    ...     spacings_in_a_window as windowed,
    ... )
    >>> rows = windowed.made_up_rows(
    ...     [3, 5, 8, 9, 14], [0] * 5, [1] * 5, (2, np.inf)
    ... )
    >>> found = windowed.solve_in_a_window(sp.Weibull, rows)
    >>> found.params.round(3), found.gap <= 1e-6
    (array([7.298, 1.079]), True)
    """
    if family_of(dist) not in _FAMILIES:
        return None
    from surpyval.utils.maximum_check import asked, existence

    from .._existence import theorem_of_fit
    from ._truncated_maximum import limit_to_beat
    from .mle import asked_for

    fit: Any = None
    with np.errstate(all="ignore"), ignoring_warnings():
        try:
            with asked_for(), quiet_maximum_warnings():
                fit = dist._fit_from_surpyval_data(rows, how="MLE")
        except NoFiniteMaximumError:
            pass
        except (ValueError, ArithmeticError):
            return None
        passed = fit is not None and fit.maximum in PASSED_CHECKS
        limit = None if passed else limit_to_beat(dist, rows)
    # (without a verdict the best found is a peak only above the family's
    # limits, and no best one is known to be missing only if it is not)
    ran_off = fit is None or fit.maximum == "no finite maximum"
    if limit is not None and (
        fit is None or not limit.beaten_by(-float(fit._neg_ll))
    ):
        if not ran_off:
            return None
        nowhere, level = np.full(dist.k, np.nan), limit.log_likelihood
        return Windowed(nowhere, level, towards=limit.what)
    if fit is None or not (passed or fit.maximum == "unverified"):
        return None
    by = "" if fit.maximum_gap is None else theorem_of_fit(fit)
    there = existence(fit) if by else None
    there_is = ""
    if there is not None and there.exists:
        there_is = there.theorem or asked(fit).theorem
    return Windowed(
        np.asarray(fit.params, dtype=float),
        -float(fit._neg_ll),
        fit.maximum_gap,
        tuple(fit.other_peaks),
        passed,
        theorem=f"{_THEOREM}; {by}" if by else "",
        exists_theorem=f"{_THEOREM}; {there_is}" if there_is else "",
    )
