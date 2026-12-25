"""The confidence bounds of a quantile, from those of a survival curve
(Brookmeyer and Crowley 1982): the times at which the curve's pointwise
interval holds ``1 - p``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq

#: Why the quantile of a step curve has no BCa interval, and what to use.
NO_BCA_QUANTILE = (
    "its acceleration is a jackknife, which is inconsistent for the quantile "
    "of a curve that moves in steps (Efron and Tibshirani 1993, section "
    "11.6)",
    "method='bootstrap'",
)


def quantiles_of_bounds(
    times: npt.ArrayLike,
    lower_sf: npt.ArrayLike,
    upper_sf: npt.ArrayLike,
    p: npt.ArrayLike,
) -> npt.NDArray:
    """``[lower, upper]`` for the quantile at each probability ``p``,
    from the pointwise bounds ``lower_sf`` and ``upper_sf`` of a step
    survival curve at its ``times``.

    A time enters the interval once the lower bound of the curve has
    fallen to ``1 - p``, and leaves it once the upper bound is below it.
    An end that no time reaches (the curve's bound stops above ``1 - p``,
    as censoring leaves it) is ``nan``: the interval is open there. So is
    each end at a ``p`` that is ``nan`` or outside [0, 1].

    Examples
    --------
    >>> from surpyval.utils.quantile_bounds import quantiles_of_bounds
    >>> quantiles_of_bounds(
    ...     [1, 2, 3], [0.7, 0.4, 0.1], [0.95, 0.8, 0.45], [0.5, 0.75]
    ... )
    array([[ 2.,  3.],
           [ 3., nan]])
    """
    times = np.asarray(times, dtype=float)
    lower_sf = np.asarray(lower_sf, dtype=float)
    upper_sf = np.asarray(upper_sf, dtype=float)
    p = np.atleast_1d(np.asarray(p, dtype=float))
    out = np.full((p.size, 2), np.nan)
    for i, p_i in enumerate(p):
        if not 0 <= p_i <= 1:
            continue
        with np.errstate(invalid="ignore"):
            reached = (lower_sf <= 1.0 - p_i, upper_sf < 1.0 - p_i)
        for side, hit in enumerate(reached):
            if hit.any():
                out[i, side] = times[np.argmax(hit)]
    return out


def inverted_bounds(
    sf_bound: Callable[[int, str, float], npt.ArrayLike],
    times: npt.ArrayLike,
    p: npt.ArrayLike,
    which: npt.ArrayLike,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """The bounds on the quantile at each ``p`` of a regression whose
    predicted curves are steps at ``times``: :func:`quantiles_of_bounds`
    of ``sf_bound(k, side, alpha)``, the one-sided bound at every one of
    ``times`` on the survival of the ``k``-th covariate row (``side`` is
    ``"lower"`` or ``"upper"``), for the ``k`` that ``which`` gives each
    ``p``. ``[lower, upper]`` on a last axis for a ``"two-sided"``
    ``bound``.

    Examples
    --------
    >>> from surpyval.utils.quantile_bounds import inverted_bounds
    >>> curves = {"lower": [0.7, 0.4, 0.1], "upper": [0.95, 0.8, 0.45]}
    >>> inverted_bounds(
    ...     lambda k, side, alpha: curves[side],
    ...     [1, 2, 3], [0.5], [0], 0.05, "lower"
    ... )
    array([2.])
    """
    p = np.asarray(p, dtype=float)
    which = np.asarray(which)
    two = bound == "two-sided"
    sides = ("lower", "upper") if two else (bound,)
    unread = np.full(np.shape(times), np.nan)
    out = np.full((p.size, 2), np.nan)
    for k in np.unique(which):
        ends = {
            side: sf_bound(int(k), side, alpha_ci / 2 if two else alpha_ci)
            for side in sides
        }
        at = which == k
        out[at] = quantiles_of_bounds(
            times, ends.get("lower", unread), ends.get("upper", unread), p[at]
        )
    if two:
        return out
    return out[:, 0] if bound == "lower" else out[:, 1]


def quantiles_of_draws(
    times: npt.ArrayLike, sf_draws: npt.ArrayLike, p: npt.ArrayLike
) -> npt.NDArray:
    """The quantile at each ``p`` of each of the curves ``sf_draws``, one a
    row, that step at ``times``: the first time at which the curve is down
    to ``1 - p``. ``inf`` where it stops above, and ``nan`` for a curve with
    no value at any time (a refit that cannot predict).

    Examples
    --------
    >>> from surpyval.utils.quantile_bounds import quantiles_of_draws
    >>> curves = [[0.9, 0.4, 0.2], [0.8, 0.6, float("nan")]]
    >>> quantiles_of_draws([1, 2, 3], curves, [0.1, 0.5])
    array([[ 1.,  2.],
           [ 1., inf]])
    """
    times = np.asarray(times, dtype=float)
    curves = np.atleast_2d(np.asarray(sf_draws, dtype=float))
    p = np.atleast_1d(np.asarray(p, dtype=float))
    with np.errstate(invalid="ignore"):
        # (a rounding above 1 - p is it)
        down = curves[:, :, None] <= (1.0 - p) * (1.0 + 1e-12)
    out = np.where(down.any(axis=1), times[np.argmax(down, axis=1)], np.inf)
    lost = np.isnan(curves).all(axis=1)
    return np.where(lost[:, None] | np.isnan(p), np.nan, out)


def interval_of_quantiles(
    draws: npt.ArrayLike,
    p: npt.ArrayLike,
    alpha_ci: float,
    bound: str,
    instead: str,
) -> npt.NDArray:
    """The percentile interval of the refits' quantiles ``draws`` (one refit
    a row, one probability of ``p`` a column), ``inf`` in a refit whose
    curve does not reach the probability: an end there is open, and ``nan``,
    as that of an inverted band is. ``instead`` is what a warning says to
    use where few refits have a curve."""
    from surpyval._bootstrap import percentile_interval

    p = np.asarray(p, dtype=float)
    out = percentile_interval(
        draws,
        alpha_ci,
        bound,
        nan_skip=True,
        instead=instead,
        names=[f"p = {v:g}" for v in p],
    )
    out = np.where(np.isinf(out), np.nan, out)
    missing = np.isnan(p)
    return np.where(
        missing[:, None] if bound == "two-sided" else missing, np.nan, out
    )


def inverted_curve(
    sf_bound: Callable[[float, str, float], float],
    estimates: npt.ArrayLike,
    p: npt.ArrayLike,
    start: float,
    typical: float,
    alpha_ci: float,
    bound: str,
    guesses: Any = None,
) -> npt.NDArray:
    """The bounds on the quantile at each ``p`` of a life whose survival is
    smooth, from ``start`` on (``-inf`` for the whole line): the times at
    which the curve's own bounds, ``sf_bound(t, side, alpha)``, are
    ``1 - p``. ``estimates`` are the quantiles themselves (``inf`` where the
    survival stops above ``1 - p``), ``typical`` a length of the size of a
    life past ``start``, and ``guesses``, in the shape of the result, times
    to look first where each ``sf_bound`` is dear.

    The interval runs outwards from the estimate for as long as the curve's
    interval holds ``1 - p``. An end with none is ``inf``: the curve's upper
    bound stays above ``1 - p``.

    Examples
    --------
    An exponential life whose rate is between 0.5 and 2:

    >>> import numpy as np
    >>> from surpyval.utils.quantile_bounds import inverted_curve
    >>> rate = {"lower": 2.0, "upper": 0.5}
    >>> inverted_curve(
    ...     lambda t, side, alpha: np.exp(-rate[side] * t),
    ...     [np.log(2)], [0.5], 0.0, 1.0, 0.05, "two-sided"
    ... ).round(4)
    array([[0.3466, 1.3863]])
    """
    p = np.asarray(p, dtype=float)
    estimates = np.asarray(estimates, dtype=float)
    two = bound == "two-sided"
    sides = ("lower", "upper") if two else (bound,)
    out = np.full((p.size, len(sides)), np.nan)
    whole = np.isneginf(start)

    # (looked for on the log of the time past the start; on the whole line,
    # on a scale that is a log far out on either side)
    def time(y: float) -> float:
        with np.errstate(over="ignore"):
            if whole:
                return float(typical * np.sinh(y))
            return start + float(np.exp(y))

    def place(t: float) -> float:
        if whole:
            return float(np.arcsinh(t / typical))
        return float(np.log(max(t - start, 1e-300)))

    for i, (share, middle) in enumerate(zip(p, estimates)):
        if not 0 < share < 1 or np.isnan(middle):
            continue
        for j, side in enumerate(sides):
            if side == "upper" and np.isinf(middle):
                out[i, j] = np.inf
                continue

            def ahead(y: float, side: str = side, p: float = share) -> float:
                S = sf_bound(time(y), side, alpha_ci / 2 if two else alpha_ci)
                with np.errstate(divide="ignore"):
                    H = np.log(-np.log(S))
                return float(H - np.log(-np.log1p(-p)))

            first = place(middle) if np.isfinite(middle) else place(typical)
            guess = np.nan if guesses is None else guesses[i][j]
            step = 0.25
            if np.isfinite(guess) and guess > start:
                step = max(abs(place(guess) - first), 1e-3)
            out[i, j] = time(_root(ahead, first, step))
    return out if two else out[:, 0]


def _root(ahead: Callable[[float], float], first: float, step: float) -> float:
    """The root of ``ahead``, which rises, nearest ``first``: looked for
    upwards where it is short there and downwards where it is past, with
    steps that double. ``inf`` where it is still short 80 log
    units on, ``-inf`` where it is past that far down."""
    at = ahead(first)
    if np.isnan(at):
        return np.nan
    if at == 0:
        return first
    up = at < 0
    last, value = first, at
    while abs(last - first) < 80:
        reach = last + (step if up else -step)
        found = ahead(reach)
        if np.isnan(found):  # (no bound that far out: come closer)
            step /= 2
            if step < 1e-6:
                return np.nan
            continue
        if (found >= 0) == up:
            ends = sorted((last, reach))
            if np.isinf(found) or np.isinf(value):
                return _halved(ahead, *ends)
            return float(brentq(ahead, *ends, xtol=1e-9, rtol=1e-12))
        last, value, step = reach, found, 2 * step
    return np.inf if up else -np.inf


def _halved(ahead: Callable[[float], float], low: float, high: float) -> float:
    """The root of ``ahead`` between ``low`` and ``high``, where one end has
    no finite value to interpolate."""
    for _ in range(60):
        middle = 0.5 * (low + high)
        if ahead(middle) >= 0:
            high = middle
        else:
            low = middle
        if high - low < 1e-10:
            break
    return 0.5 * (low + high)
