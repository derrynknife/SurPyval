r"""The Weibull regressions by moments and by spacings, worked out without a
search. The proofs are in ``docs/proofs/regressions_by_moments.rst``.

*The coefficients.* Each age over its fitted mean ``exp(u'theta)``,
``u = (1, z)``, is to be 1 on average and to have nothing to do with any
covariate. That is the lowest point of a strictly convex function, the minus
log-likelihood of an Exponential regression, and there is exactly one (Theorem
1). Newton's steps, halved where they overshoot, reach it from any start
(Theorem 3), and how far off a place is at most is known there (Theorem 2).

*The baseline.* By moments its shape is that of the Weibull whose variance over
the square of its mean is that of the ratios (Theorem 4); by spacings it is the
one with the highest product of spacings of the ages brought to covariates of 0
(Theorem 5). Neither has an answer where the covariates explain every age, and
only there.
"""

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.univariate.parametric.fitters.direct_moments_and_spacings import (  # noqa: E501
    Spaced,
    solve_spacings,
    weibull_moments,
)

_Array = npt.NDArray[np.float64]

#: Newton's steps, and halvings of one (enough to come back from the largest
#: double). Samples have taken 3 to 8 steps
_STEPS, _HALVINGS = 200, 1100
#: A place whose ``s`` (Theorem 2) is below this is the last: the step from it
#: leaves its square
_LAST = 1e-8
#: Ratios with a spread below this are fitted by spacings to a power of them
_CLOSE = 1e-3
#: The families told by a scale and a shape; the others by the mean and the
#: spread of the log
_BY_SHAPE = ("Weibull_", "LogLogistic_")


class Coefficients(NamedTuple):
    """What the covariates do to the age: the first step of a fit."""

    #: The log of the middle age at covariates of 0, and what each covariate
    #: adds. By moments the middle is the mean.
    theta: _Array
    #: The covariates' means, and the log of the middle age there
    middle: _Array
    log_middle: float
    #: The log of each age over its fitted middle
    log_ratio: _Array
    #: What that can be off by from rounding, at each row
    rounding: _Array
    steps: int

    @property
    def explained(self) -> bool:
        """Whether the covariates explain every age, but for rounding."""
        return bool(np.all(np.abs(self.log_ratio) <= self.rounding))

    def log_middle_at(self, at: npt.ArrayLike) -> float:
        """The log of the middle age at the covariates ``at``."""
        away = np.asarray(at, dtype=float) - self.middle
        return self.log_middle + float(self.theta[1:] @ away)


class _Seen(NamedTuple):
    """One look at a place: ``Q``, its slope, a root ``R`` of its second
    slopes, ``R'R = A``, and the ratios."""

    Q: float
    g: _Array
    R: _Array
    r: _Array


def _look(U: _Array, y: _Array, n: _Array, theta: _Array) -> _Seen:
    eta = U @ theta
    r = np.exp(y - eta)
    Q = float(n @ (r + eta))
    if not np.isfinite(Q):
        return _Seen(np.inf, eta, U, r)
    R = np.linalg.qr(np.sqrt(n * r)[:, None] * U, mode="r")
    return _Seen(Q, U.T @ (n * (1.0 - r)), R, r)


def moment_coefficients(
    x: npt.ArrayLike, Z: npt.ArrayLike, n: npt.ArrayLike
) -> "Coefficients | None":
    """The coefficients by moments of the ages ``x``, all above 0, at the
    covariates ``Z``, of which with a constant none repeats the others.
    ``None`` where the steps did not arrive, which only rounding can cause.

    Examples
    --------
    With one covariate that names two groups, the fitted means are the means
    of the groups:

    >>> import numpy as np
    >>> from surpyval.univariate.regression._direct_moments import (
    ...     moment_coefficients,
    ... )
    >>> found = moment_coefficients(
    ...     [1.0, 3.0, 6.0, 10.0], [[0.0], [0.0], [1.0], [1.0]], np.ones(4)
    ... )
    >>> np.exp(found.theta).round(6)
    array([2., 4.])
    """
    ages = np.asarray(x, dtype=float)
    given = np.asarray(Z, dtype=float).reshape(len(ages), -1)
    counts = np.asarray(n, dtype=float)
    logs = np.log(ages)
    # Each covariate about its mean and in units of its spread
    middle = counts @ given / counts.sum()
    spread = np.sqrt(counts @ (given - middle) ** 2 / counts.sum())
    U = np.column_stack([np.ones(len(ages)), (given - middle) / spread])
    # and the ages in units of their mean, at which the steps start
    top = float(np.max(logs))
    unit = top + float(np.log(counts @ np.exp(logs - top) / counts.sum()))
    y = logs - unit
    theta = np.zeros(U.shape[1])
    with np.errstate(all="ignore"):
        steps = _to_the_lowest(U, y, counts, theta)
    if steps is None:
        return None
    theta, taken = steps
    slopes = theta[1:] / spread
    log_middle = unit + float(theta[0])
    out = np.r_[log_middle - float(slopes @ middle), slopes]
    size = 1.0 + np.abs(logs) + abs(out[0]) + np.abs(given) @ np.abs(slopes)
    return Coefficients(
        out,
        middle,
        log_middle,
        y - U @ theta,
        16.0 * np.finfo(float).eps * size,
        taken,
    )


def _to_the_lowest(
    U: _Array, y: _Array, n: _Array, theta: _Array
) -> "tuple[_Array, int] | None":
    """Newton's steps to the lowest ``Q`` (Theorem 3), and their number."""
    seen = _look(U, y, n, theta)
    for taken in range(1, _STEPS + 1):
        if not np.all(np.isfinite(seen.R)) or np.any(np.diag(seen.R) == 0):
            return None
        length = np.linalg.solve(seen.R.T, -seen.g)
        d = np.linalg.solve(seen.R, length)
        fall = float(length @ length)
        K = float(np.sqrt(np.max(_leverages(seen.R, U))))
        if not np.isfinite(fall) or not np.isfinite(K):
            return None
        s = K * np.sqrt(fall)
        # What the rounding of ``Q`` hides
        level = 64.0 * np.finfo(float).eps * max(1.0, abs(seen.Q))
        share = 1.0
        for _ in range(_HALVINGS):
            new = theta + share * d
            there = _look(U, y, n, new)
            if there.Q <= seen.Q - 0.25 * share * fall + level:
                break
            share = 0.5 * share
        else:
            return None
        theta, seen = new, there
        if s <= _LAST:
            return theta, taken
    return None


def means_off(
    found: Coefficients, x: npt.ArrayLike, Z: npt.ArrayLike, n: npt.ArrayLike
) -> float:
    """How far the log of a fitted mean of ``found`` can be from that of the
    solution, at any unit, by one look (Theorem 2); infinite where the look
    cannot tell.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.regression import _direct_moments as direct
    >>> rows = ([1.0, 3.0, 6.0, 10.0], [[0.0], [0.0], [1.0], [1.0]])
    >>> found = direct.moment_coefficients(*rows, np.ones(4))
    >>> direct.means_off(found, *rows, np.ones(4)) < 1e-12
    True
    """
    counts = np.asarray(n, dtype=float)
    given = np.asarray(Z, dtype=float).reshape(len(counts), -1)
    spread = np.sqrt(counts @ (given - found.middle) ** 2 / counts.sum())
    U = np.column_stack(
        [np.ones(len(counts)), (given - found.middle) / spread]
    )
    r = np.exp(found.log_ratio)
    with np.errstate(all="ignore"):
        R = np.linalg.qr(np.sqrt(counts * r)[:, None] * U, mode="r")
        if not np.all(np.isfinite(R)) or np.any(np.diag(R) == 0):
            return np.inf
        length = np.linalg.solve(R.T, U.T @ (counts * (1.0 - r)))
        s = np.sqrt(np.max(_leverages(R, U)) * float(length @ length))
    return float(-np.log1p(-s)) if s < 1 else np.inf


def _leverages(R: _Array, U: _Array) -> _Array:
    """``u' A^-1 u`` at each row, ``A = R'R``."""
    return np.sum(np.linalg.solve(R.T, U.T) ** 2, axis=0)


class Baseline(NamedTuple):
    """A family's own parameters for the ages over their fitted means."""

    params: _Array
    #: The fit by spacings, where it is one
    spaced: "Spaced | None" = None


def weibull_by_moments(
    found: Coefficients, n: npt.ArrayLike, dist: Any = None
) -> "Baseline | None":
    """The Weibull with the mean 1 and the variance of the ages over their
    fitted means (Theorem 4), of which ``found`` has the logs.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.regression import _direct_moments as direct
    >>> found = direct.moment_coefficients(
    ...     [1.0, 3.0, 6.0, 10.0], [[0.0], [0.0], [1.0], [1.0]], np.ones(4)
    ... )
    >>> direct.weibull_by_moments(found, np.ones(4)).params.round(4)
    array([1.124 , 2.7316])
    """
    counts = np.asarray(n, dtype=float)
    # (from the log, as a ratio next to 1 has lost its digits)
    ratio = float(counts @ np.expm1(found.log_ratio) ** 2 / counts.sum())
    if not (np.isfinite(ratio) and ratio > 0):
        return None
    return Baseline(weibull_moments(1.0, ratio)[0])


def by_spacings(
    found: Coefficients, n: npt.ArrayLike, dist: Any
) -> "Baseline | None":
    """The ``dist`` with the highest product of spacings of the same ages
    (Theorem 5), for any of the families of ``solve_spacings``.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.univariate.regression import _direct_moments as direct
    >>> found = direct.moment_coefficients(
    ...     [1.0, 3.0, 6.0, 10.0], [[0.0], [0.0], [1.0], [1.0]], np.ones(4)
    ... )
    >>> direct.by_spacings(found, np.ones(4), sp.Weibull).params.round(4)
    array([1.1815, 1.7676])
    """
    ratios, counts, k = spaced_rows(found, n)
    rows = (dist, ratios, np.zeros(len(ratios)), counts)
    # (the one peak all the same, where how close it is could not be shown)
    spaced = solve_spacings(*rows) or solve_spacings(*rows, proven=False)
    if spaced is None:
        return None
    first, second = spaced.params
    if family_of(dist) in _BY_SHAPE:
        params = np.array([first ** (1.0 / k), second * k])
    else:
        params = np.array([first / k, second / k])
    return Baseline(params, spaced)


def spaced_rows(
    found: Coefficients, n: npt.ArrayLike
) -> "tuple[_Array, _Array, float]":
    """:func:`tied_ratios`, to the power ``k`` that is given with them: 1, but
    where the ratios are next to 1, which have lost the digits of their logs.
    The law of ``k`` times the log has its spread ``k`` times as large, and the
    same peak."""
    ratios, counts = tied_ratios(found, n)
    spread = float(np.std(ratios))
    if not 0 < spread < _CLOSE:
        return ratios, counts, 1.0
    return (*tied_ratios(found, n, 1.0 / spread), 1.0 / spread)


def tied_ratios(
    found: Coefficients, n: npt.ArrayLike, k: float = 1.0
) -> "tuple[_Array, _Array]":
    """The ages over their fitted means, in order, with their counts, to the
    power ``k``. Those no further apart than their rounding are one age."""
    order = np.argsort(found.log_ratio, kind="stable")
    logs = found.log_ratio[order]
    counts = np.asarray(n, dtype=float)[order]
    off = found.rounding[order]
    begins = np.r_[True, np.diff(logs) > off[1:] + off[:-1]]
    group = np.cumsum(begins) - 1
    return np.exp(k * logs[begins]), np.bincount(group, counts)
