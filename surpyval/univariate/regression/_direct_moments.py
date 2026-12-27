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


class Coefficients(NamedTuple):
    """The solution of the equations of moments."""

    #: The log of the mean age at covariates of 0, and what each covariate adds
    theta: _Array
    #: The log of each age over its fitted mean
    log_ratio: _Array
    #: What that can be off by from rounding, at each row
    rounding: _Array
    steps: int

    @property
    def explained(self) -> bool:
        """Whether the covariates explain every age, but for rounding."""
        return bool(np.all(np.abs(self.log_ratio) <= self.rounding))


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
    out = np.r_[unit + theta[0] - float(slopes @ middle), slopes]
    size = 1.0 + np.abs(logs) + abs(out[0]) + np.abs(given) @ np.abs(slopes)
    return Coefficients(
        out, y - U @ theta, 16.0 * np.finfo(float).eps * size, taken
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


def _leverages(R: _Array, U: _Array) -> _Array:
    """``u' A^-1 u`` at each row, ``A = R'R``."""
    return np.sum(np.linalg.solve(R.T, U.T) ** 2, axis=0)


class Fitted(NamedTuple):
    """An answer in the terms of ``WeibullAFT``: ``(alpha, beta)`` at
    covariates of 0, and the coefficients in SurPyval's sign, above 0 where the
    life is shorter."""

    alpha: float
    beta: float
    coefficients: _Array
    steps: int
    #: The fit of the baseline by spacings
    spaced: "Spaced | None" = None


def by_moments(found: Coefficients, n: npt.ArrayLike) -> "Fitted | None":
    """The Weibull regression by moments, with the coefficients ``found``
    (Theorem 4); ``None`` where the covariates explain every age.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.regression import _direct_moments as direct
    >>> found = direct.moment_coefficients(
    ...     [1.0, 3.0, 6.0, 10.0], [[0.0], [0.0], [1.0], [1.0]], np.ones(4)
    ... )
    >>> fit = direct.by_moments(found, np.ones(4))
    >>> round(fit.alpha, 4), round(fit.beta, 4), fit.coefficients.round(4)
    (2.2481, 2.7316, array([-1.3863]))
    """
    if found.explained:
        return None
    counts = np.asarray(n, dtype=float)
    # (from the log, as a ratio next to 1 has lost its digits)
    ratio = float(counts @ np.expm1(found.log_ratio) ** 2 / counts.sum())
    if not (np.isfinite(ratio) and ratio > 0):
        return None
    scale, beta = weibull_moments(1.0, ratio)[0]
    alpha = float(np.exp(found.theta[0]) * scale)
    return Fitted(alpha, float(beta), -found.theta[1:], found.steps)


def by_spacings(
    found: Coefficients, n: npt.ArrayLike, dist: Any
) -> "Fitted | None":
    """The same with the baseline ``dist``, a Weibull, by spacings of the ages
    brought to covariates of 0 (Theorem 5).

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.univariate.regression import _direct_moments as direct
    >>> found = direct.moment_coefficients(
    ...     [1.0, 3.0, 6.0, 10.0], [[0.0], [0.0], [1.0], [1.0]], np.ones(4)
    ... )
    >>> fit = direct.by_spacings(found, np.ones(4), sp.Weibull)
    >>> round(fit.alpha, 4), round(fit.beta, 4), fit.coefficients.round(4)
    (2.3629, 1.7676, array([-1.3863]))
    """
    if found.explained:
        return None
    ratios, counts = tied_ratios(found, n)
    spaced = solve_spacings(dist, ratios, np.zeros(len(ratios)), counts)
    if spaced is None:
        return None
    alpha = float(np.exp(found.theta[0]) * spaced.params[0])
    return Fitted(
        alpha,
        float(spaced.params[1]),
        -found.theta[1:],
        found.steps,
        spaced,
    )


def tied_ratios(
    found: Coefficients, n: npt.ArrayLike
) -> "tuple[_Array, _Array]":
    """The ages over their fitted means, in order, with their counts. Those no
    further apart than their rounding are one age."""
    order = np.argsort(found.log_ratio, kind="stable")
    logs = found.log_ratio[order]
    counts = np.asarray(n, dtype=float)[order]
    off = found.rounding[order]
    begins = np.r_[True, np.diff(logs) > off[1:] + off[:-1]]
    group = np.cumsum(begins) - 1
    return np.exp(logs[begins]), np.bincount(group, counts)
