"""A peak of the likelihood of a Normal or a LogNormal on any rows in any
windows, by Newton's steps.

What a row is worth is the log of the chance of what is known of its unit less
that of its window. In ``h = mu / sigma^2`` and ``k = 1 / sigma^2`` the log of
the integral of ``exp(h y - k y^2 / 2)`` over a range is convex, its slopes the
means of ``y`` and ``-y^2 / 2`` in the range and its second slopes their
covariances. So minus the log-likelihood is a difference of two convex sums:
that over the windows, less that over what is known. Where it curves up all
round the steps are Newton's, and elsewhere the second sum is taken as a
straight line, which it is above: each is a way down, and is halved while it
does not go down enough.

Where they end is a peak, and no more is said of it: such data can have
several (``docs/proofs/counting_peaks``, Theorem 8). ``fitters.mle`` starts its
search there and checks what that finds as any other answer.
"""

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.univariate.parametric.fitters.direct_shape import (
    _CLIMBED,
    _LOG,
    _given,
    _log_apart,
    _weighs_apart,
    searched_for,
)
from surpyval.univariate.parametric.fitters.direct_windows import _cut
from surpyval.utils.newton_down import half_of, lengths

Array = npt.NDArray
#: The most steps, and the most halvings of one
_STEPS, _HALVINGS = 60, 40
#: The steps have run off where the spread is this often, or this small a
#: share of, what it was at the start
_OFF = 1e6
#: They have arrived where the log-likelihood has no more to gain than this
#: share of the units
_ARRIVED = 1e-20


class _Ranges(NamedTuple):
    """Ranges on the scale of the climb: where each starts and ends, how long
    it is, and its weight, below 0 for what is known of a unit."""

    start: Array
    end: Array
    long: Array
    n: Array


class _Rows(NamedTuple):
    """The failures at known ages, of which only their number, their mean and
    their mean square about it count; and the ranges."""

    failed: float
    mean: float
    square: float
    ranges: _Ranges


class _Look(NamedTuple):
    """Minus the log-likelihood, its slope in ``k`` and ``h``, its second
    slopes, and those of the windows alone."""

    value: float
    slope: Array
    H: Array
    above: Array


def peak(dist: Any, data: Any, start: npt.ArrayLike) -> "Array | None":
    """The mean and spread at a peak of the likelihood of ``dist``, the
    package's own Normal or LogNormal, on ``data``, a ``SurpyvalData`` with
    some windows: the one that Newton's steps from ``start`` end at. ``None``
    for other laws and data, and where they do not end.

    Examples
    --------
    >>> from surpyval import Normal, SurpyvalData
    >>> from surpyval.univariate.parametric.fitters.direct_any import peak
    >>> data = SurpyvalData([4, 7, 9, 12, 12], c=[0, 0, -1, 1, 1], tl=3)
    >>> peak(Normal, data, [9.0, 4.0]).round(3).tolist()
    [9.978, 4.516]
    """
    of = _CLIMBED.get(family_of(dist))
    if of is None or searched_for() or _weighs_apart(data):
        return None
    mean, spread = (float(p) for p in np.asarray(start, dtype=float))
    if not (np.isfinite(mean) and 0 < spread < np.inf):
        return None
    x, c, n, t = _given(data)
    if of == _LOG and not np.any(np.isfinite(t) & (t != 0)):
        # (a LogNormal has no age before 0)
        return None
    if not (np.any(np.isfinite(t)) and np.all(n > 0)):
        return None
    with np.errstate(all="ignore"):
        placed = _placed(of, x, c, n, t, spread)
        if placed is None:
            return None
        rows, origin = placed
        at = _climb(rows, np.array([1.0, (mean - origin) / spread]))
        if at is None:
            return None
        k, h = at
        found = np.array([origin + spread * h / k, spread / np.sqrt(k)])
    return found if np.all(np.isfinite(found)) else None


def _placed(
    of: str, x: Array, c: Array, n: Array, t: Array, spread: float
) -> "tuple[_Rows, float] | None":
    """The rows on the scale of the climb, and the place that they are counted
    from."""
    low, high = (x[:, 0], x[:, 1]) if x.ndim == 2 else (x, x)
    known = c == 0
    if of == _LOG and np.any(low[known] <= 0):
        return None
    ends = np.column_stack([t, low, high])
    if of == _LOG:
        ends = np.where(ends > 0, ends, 0.0)
    # What is known of a unit is that it failed in its window, after ``low``
    # and by ``high``
    first = np.where((c == -1) | known, ends[:, 0], ends[:, 2])
    last = np.where((c == 1) | known, ends[:, 1], ends[:, 3])
    seen = ends[known, 2] if known.any() else ends[np.isfinite(ends)]
    seen = seen[seen > 0] if of == _LOG else seen
    origin = float(np.sort(seen)[len(seen) // 2])

    def off(v: Array) -> Array:
        if of != _LOG:
            return (v - origin) / spread
        return _log_apart(origin, v - origin, v) / spread

    def apart(a: Array, b: Array) -> Array:
        if of != _LOG:
            return (b - a) / spread
        long = np.where(np.isfinite(b), _log_apart(a, b - a, b), np.inf)
        return np.where(a > 0, long, np.inf) / spread

    # (a unit whose window is all that is known of it says nothing; a window
    # without ends has a chance of 1)
    told = ~known & ~((first == ends[:, 0]) & (last == ends[:, 1]))
    kept = known | told
    a = np.concatenate([ends[kept, 0], first[told]])
    b = np.concatenate([ends[kept, 1], last[told]])
    ranges = _joined(
        off(a), off(b), apart(a, b), np.concatenate([n[kept], -n[told]])
    )
    if not np.all(ranges.long > 0):
        return None
    failed = float(np.sum(n[known]))
    y = off(ends[known, 2])
    middle = float(n[known] @ y) / failed if failed else 0.0
    square = float(n[known] @ (y - middle) ** 2) / failed if failed else 0.0
    rows = _Rows(failed, middle, square, ranges)
    if of == _LOG:
        origin = float(np.log(origin))
    return rows, origin


def _joined(start: Array, end: Array, long: Array, n: Array) -> _Ranges:
    """The ranges that are the same together."""
    order = np.lexsort((end, start))
    a, b = start[order], end[order]
    new = np.ones(len(order), dtype=bool)
    new[1:] = (a[1:] != a[:-1]) | (b[1:] != b[:-1])
    first = order[new]
    weight = np.bincount(np.cumsum(new) - 1, n[order], len(first))
    kept = weight != 0
    first = first[kept]
    return _Ranges(start[first], end[first], long[first], weight[kept])


def _look(rows: _Rows, at: Array) -> _Look:
    """The data looked at from ``at``, ``k`` and ``h``."""
    k, h = at
    mu, sigma = h / k, 1.0 / np.sqrt(k)
    s2 = sigma * sigma
    ranges = rows.ranges
    cut = _cut(
        (ranges.start - mu) / sigma,
        (ranges.end - mu) / sigma,
        ranges.long / sigma,
    )
    n = ranges.n
    # (counted from the middle of the law, or from an end)
    place = np.where(cut.side == 0, 0.0, cut.at * sigma)
    value = float(n @ (cut.log_size - 0.5 * cut.at**2))
    # Of y and -y^2 / 2 about the mean of the law, in the ranges less in the
    # law itself: a range that holds all of it says nothing
    from_mu = place + sigma * cut.mean
    square = place * place + 2 * place * sigma * cut.mean + s2 * cut.mean_2
    whole = np.isneginf(ranges.start) & np.isposinf(ranges.end)
    from_mu = np.where(whole, 0.0, from_mu)
    square = np.where(whole, s2, square)
    v, w, q = s2 * cut.v, s2 * sigma * cut.w, s2 * s2 * cut.q
    # (the covariances of y - mu and (y - mu)^2)
    v_2 = 2 * place * v + w
    q_2 = 4 * place * place * v + 4 * place * w + q
    first = float(n @ from_mu)
    second = float(n @ square)
    if rows.failed:
        off = rows.mean - mu
        about = off * off + rows.square
        value += rows.failed * (0.5 * k * about + np.log(sigma))
        first -= rows.failed * off
        second -= rows.failed * about
    in_h = first
    in_k = -(0.5 * second + mu * first)

    def bend(m: Array) -> Array:
        a, b, d = float(m @ v), float(m @ v_2), float(m @ q_2)
        # (of -y^2 / 2 = -(y - mu)^2 / 2 - mu (y - mu), up to a constant)
        hk = -(0.5 * b + mu * a)
        kk = 0.25 * d + mu * b + mu * mu * a
        return np.array([[kk, hk], [hk, a]])

    return _Look(
        value,
        np.array([in_k, in_h]),
        bend(n),
        bend(np.maximum(n, 0.0)),
    )


def _climb(rows: _Rows, at: Array) -> "Array | None":
    """Down to where the slope is 0 and the likelihood curves down from there
    on every side."""
    size = rows.failed + float(np.sum(np.abs(rows.ranges.n)))
    seen, last = _look(rows, at), np.inf
    for _ in range(_STEPS):
        if not np.isfinite(seen.value):
            return None
        half, plain = half_of(seen.H), True
        if half is None:
            half, plain = half_of(seen.above), False
            if half is None:
                return None
        gain = float(lengths(half, seen.slope[None, :])[0]) ** 2
        if not np.isfinite(gain):
            return None
        # (at the rounding: a step that no longer brings it down)
        if plain and (
            gain <= _ARRIVED * size or (gain <= 1e-14 * size and gain >= last)
        ):
            return at
        last = gain if plain else np.inf
        H = seen.H if plain else seen.above
        move = -_solved(H, seen.slope)
        share = 1.0
        if at[0] + move[0] <= 0:
            share = -0.9 * at[0] / move[0]
        rounding = 1e-13 * max(1.0, abs(seen.value), size)
        for _ in range(_HALVINGS):
            there = at + share * move
            after = _look(rows, there)
            if after.value <= seen.value - 0.1 * share * gain + rounding:
                break
            share *= 0.5
        else:
            return None
        at, seen = there, after
        if not _OFF**-2 < at[0] < _OFF**2:
            return None
    return None


def _solved(H: Array, slope: Array) -> Array:
    scale = np.sqrt(np.diag(H))
    return np.linalg.solve(H / np.outer(scale, scale), slope / scale) / scale
