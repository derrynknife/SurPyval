r"""The moments of any distribution given a window of ages, for a fit by
moments to truncated data (``moments_in_windows`` says what is asked for, and
has the Weibull).

Of a continuous law with both ends in reach :math:`E[g(X) | a < X \le b]` is
the mean of ``g`` at the quantiles of the chances between ``F(a)`` and
``F(b)``, by nodes that crowd at the two. Without an end it is what the part
below ``a`` leaves of the whole law's moment, so that a heavy tail counts in
full. Where next to none of the law is in the window, and its chances have no
digits left, the nodes are ages, and weigh as their densities. Of a discrete
law the chances of the counts are added up.
"""

from __future__ import annotations

from math import comb
from typing import Any

import numpy as np
import numpy.typing as npt

from .moments_in_windows import _Q, _U, _W

_Array = npt.NDArray[np.float64]

#: The chance of a window below which its quantiles have lost their digits
_FAINT = 1e-6
#: The most counts that are added up
_COUNTS = 2_000_000


def about(central: Any, at: float) -> _Array:
    """The moments about ``at`` from ``(mean, variance, mu3, ...)``.

    Examples
    --------
    >>> from surpyval.univariate.parametric.fitters import (
    ...     moments_given_a_window as given,
    ... )
    >>> given.about([3.0, 4.0], 1.0)
    array([2., 8.])
    """
    central = np.asarray(central, dtype=float)
    off = central[0] - at
    parts = np.concatenate([[1.0, 0.0], central[1:]])
    return np.array(
        [
            sum(comb(k, j) * parts[j] * off ** (k - j) for j in range(k + 1))
            for k in range(1, central.size + 1)
        ]
    )


def _powers(off: _Array, k: int) -> _Array:
    return np.stack([off**j for j in range(1, k + 1)])


def moments_given(
    dist: Any,
    params: Any,
    window: "tuple[_Array, _Array]",
    at: float,
    whole: _Array,
) -> _Array:
    """``E[(X - at)^k | start < X <= end]`` for the windows (a column each)
    and as many ``k`` as ``whole`` has, the same without a window.

    Examples
    --------
    An Exponential that lasted to 2 has a mean of 2 more than at the start:

    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters import (
    ...     moments_given_a_window as given,
    ... )
    >>> windows = np.array([2.0, 2.0]), np.array([np.inf, 3.0])
    >>> given.moments_given(
    ...     sp.Exponential, [0.1], windows, 0.0, np.array([10.0])
    ... ).round(4)
    array([[12.    ,  2.4917]])
    """
    with np.errstate(all="ignore"):
        if dist.discrete:
            return _of_counts(dist, params, window, at, whole)
        return _of_ages(dist, params, window, at, whole)


def _of_counts(
    dist: Any, params: Any, window: Any, at: float, whole: _Array
) -> _Array:
    start, end = window
    first = float(dist.support[0])
    first = first + 1.0 if first == np.floor(first) else np.ceil(first)
    last = max(
        np.max(np.where(np.isfinite(end), end, first)),
        np.max(np.where(np.isfinite(start), start, first)),
    )
    if last - first > _COUNTS:
        raise ValueError(
            f"Method of moments adds up the chances of the counts up to the "
            f"last end of a window, here {last:.6g}, which is too many. Use "
            "how='MLE'"
        )
    counts = np.arange(first, last + 1.0)
    chance = np.asarray(dist.df(counts, *params), dtype=float)
    terms = np.vstack([np.ones(counts.size), _powers(counts - at, whole.size)])
    sums = np.column_stack(
        [np.zeros(len(terms)), np.cumsum(terms * chance, axis=1)]
    )
    below = np.clip(np.floor(start) - first + 1.0, 0, counts.size)
    upto = np.clip(np.floor(end) - first + 1.0, 0, counts.size)
    low, high = sums[:, below.astype(int)], sums[:, upto.astype(int)]
    total = np.append(1.0, whole)[:, None]
    part = np.where(np.isinf(end), total, high) - low
    return np.asarray(part[1:] / part[0])


def _of_ages(
    dist: Any, params: Any, window: Any, at: float, whole: _Array
) -> _Array:
    start, end = window
    k = whole.size
    F, S = (
        lambda x, f=f: np.asarray(f(x, *params), dtype=float)
        for f in (dist.ff, dist.sf)
    )
    below = np.where(np.isfinite(start), F(_some(start)), 0.0)
    left = np.where(np.isfinite(start), S(_some(start)), 1.0)
    upto = np.where(np.isfinite(end), F(_some(end)), 1.0)
    past = np.where(np.isfinite(end), S(_some(end)), 0.0)
    out = np.empty((k, start.size))
    chance = np.where(below < 0.5, upto - below, left - past)
    endless = np.isinf(end)
    faint = ~(chance > _FAINT)
    plain = endless & (below == 0)
    out[:, plain] = whole[:, None]

    def between(which: _Array, low: _Array, high: _Array) -> _Array:
        """The moments between two chances."""
        low, high = low[:, None], high[:, None]
        p = np.where(
            _U < 0.5, low + _U * (high - low), high - _Q * (high - low)
        )
        x = np.asarray(dist.qf(p, *params), dtype=float)
        x = np.clip(x, start[which, None], end[which, None])
        return np.asarray(_powers(x - at, k) @ _W)

    some = ~endless & ~faint
    if np.any(some):
        out[:, some] = between(some, below[some], upto[some])
    some = endless & ~plain & ~faint
    if np.any(some):
        before = np.zeros(np.sum(some)), below[some]
        low = np.zeros((k, int(np.sum(some))))
        p = before[1][:, None] * _U
        x = np.asarray(dist.qf(p, *params), dtype=float)
        x = np.minimum(x, start[some, None])
        low = _powers(x - at, k) @ _W
        out[:, some] = (whole[:, None] - before[1] * low) / left[some]
    some = faint & ~plain
    if np.any(some):
        out[:, some] = _by_density(dist, params, start[some], end[some], at, k)
    return out


def _some(x: _Array) -> _Array:
    """The ends with any number for those that there are not."""
    here = np.isfinite(x)
    return np.where(here, x, np.min(x[here]) if np.any(here) else 1.0)


def _by_density(
    dist: Any, params: Any, start: _Array, end: _Array, at: float, k: int
) -> _Array:
    """The moments in windows that next to none of the law is in."""

    def logs(x: _Array) -> _Array:
        out = np.asarray(dist.log_df(x, *params), dtype=float)
        return np.where(np.isnan(out), -np.inf, out)

    size = np.where(np.isfinite(start), np.abs(start), 0.0)
    size = np.maximum(size, np.where(np.isfinite(end), np.abs(end), 0.0))
    # (where the one end is at 0 that says nothing of how far the law goes)
    one = np.where(np.isfinite(start), start, _some(end))
    size = np.maximum(size, np.abs(one - at))
    # an end that is not there: as far as the density falls by 1e-17
    low, high = start.copy(), end.copy()
    for ends, other, sign in ((low, high, -1.0), (high, low, 1.0)):
        gone = np.isinf(ends)
        if not np.any(gone):
            continue
        known = np.where(np.isfinite(other), other, 0.0)
        near = logs(known + sign * 1e-9 * np.maximum(size, 1e-300))
        reach = 1e-6 * np.maximum(size, 1e-300)
        for _ in range(80):
            far = logs(known + sign * reach) > near - 40.0
            if not np.any(far & gone):
                break
            reach = np.where(far, 2.0 * reach, reach)
        ends[gone] = (known + sign * reach)[gone]
    wide = (high - low)[:, None]
    x = np.where(_U < 0.5, low[:, None] + _U * wide, high[:, None] - _Q * wide)
    weight = logs(x)
    weight = np.exp(weight - np.max(weight, axis=1, keepdims=True)) * _W
    weight = weight / weight.sum(axis=1, keepdims=True)
    return np.asarray(np.sum(_powers(x - at, k) * weight, axis=2))
