r"""Every peak of a likelihood whose second parameter has one best value at
each value of the first.

The Weibull, the Gumbel, the GumbelLEV and the Gompertz are one law on the age
``y`` or its log: a hazard :math:`k e^{b y}`. (A GumbelLEV is that of ``-y``.)
At any ``b``, in any windows and for any kind of row, the log-likelihood is
concave in ``k``, so there is one best ``k`` or none
(``docs/proofs/counting_peaks.rst``, Theorems 1 and 2). The highest value over
``k`` is then a curve in ``b`` alone, and the peaks of the likelihood are those
of the curve. It is followed from end to end here: a grid of ``b``, and each
hump of it made finer.

*A row.* With :math:`E(p, q) = \int_p^q e^{b y} dy`, a unit known to have
failed between ``p`` and ``q``, in the data because it failed between ``l`` and
``r``, adds

.. math::
    - k E(l, p) + \phi(k E(p, q)) - \phi(k E(l, r)) , \quad \phi(v) = \log(1
    - e^{-v}) ,

``phi`` being 0 for an end at infinity, and an exact failure :math:`\log k + b
y` in the place of the second. The ``E`` are kept as logs, as a ``k`` on its
way to an edge is.

*The Normal and the LogNormal* have ``z = b y - a``, ``b`` one over sigma, and
the log-likelihood is concave in ``a`` at any ``b``: its slope is the sum over
the rows of the mean of ``z`` in the range less that in the window, and its
bend the variance in the one less that in the other, which is no smaller. The
second parameter is ``a`` in the place of :math:`\log k`.

*Between two points of the grid* a small peak can stand beside a higher one.
There the curve rises at both points, or falls at both, and is level somewhere
between them. Its slope is had from one more look at each point, as at the best
``k`` it is the slope with that ``k`` held; the cubic through the values and
slopes of the two then says where to put more points
(:func:`_looked_between`).

*No best* ``k``. Where every unit that failed did so in a window that is shut
the likelihood can rise all the way to ``k = 0``, a power law in the windows.
The curve goes on there with that limit, and a hump there is no peak: ``k`` is
minus infinity in its log. A Normal has a best ``a`` at every ``b`` or at none.
"""

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import erfcx, ndtr

from surpyval.univariate.parametric.fitters import (
    _logistic_ceiling,
    _logistic_peaks,
)
from surpyval.univariate.parametric.fitters._truncated_maximum import (
    _FAR_OFF,
    Rows,
    Spans,
    _member_terms,
    _scaled,
    truncated_rows,
)
from surpyval.utils.aliases import is_own
from surpyval.utils.own_law import known_class

Array = npt.NDArray

#: The families, and whether they are on the log of the age.
FAMILIES = {
    "Weibull_": True,
    "Gumbel_": False,
    "GumbelLEV_": False,
    "Gompertz_": False,
    "Normal_": False,
    "LogNormal_": True,
}
_NORMAL = ("Normal_", "LogNormal_")

#: Points of the grid for each factor of ten of ``b``
_A_DECADE = 12
#: Rounds that each hump is made finer in, and the points across it in each
_ROUNDS, _ACROSS = 11, 9
#: Members times rows held at once
_AT_ONCE = 400_000
#: Steps for the best ``k``, at most, and how close to it (Newton's last step
#: squares that)
_STEPS, _CLOSE = 60, 1e-7
#: What is no dip between two peaks: a share of the log-likelihood's size. (On
#: 5,000 units it was off by 1e-6 at a shape of 1e9, where the curve is level.)
_LEVEL = 1e-8


class Curve(NamedTuple):
    """The rows on the law's own scale, the ages ``y`` scaled to lie within
    half a unit of 0: where each window ``opens`` and ``closes``, where each
    range starts and ends, the lengths ``before`` the range, ``across`` it and
    of the ``window``, the counts, and what the scale adds for the exact
    failures (``density``). ``middle``, ``wide`` and ``turned`` take a member
    back to the parameters of the ``family``."""

    opens: Array
    start: Array
    end: Array
    closes: Array
    before: Array
    across: Array
    window: Array
    exact: Array
    n: Array
    density: float
    middle: float
    wide: float
    turned: bool
    family: str
    #: Whether every number is worked out row by row, so that none is lost in
    #: a difference of two sums: for :mod:`.solved_peaks`
    by_rows: bool = False


class Along(NamedTuple):
    """The curve at some ``b``: the log of the best ``k`` (minus infinity
    where the likelihood rises all the way to 0, and infinity where it rises
    all the way up), or the best ``a`` of a Normal, and the highest
    log-likelihood."""

    log_k: Array
    value: Array


class Top(NamedTuple):
    """A peak: the family's parameters there, and the log-likelihood."""

    params: Array
    log_likelihood: float


def curve_of(dist: Any, data: Any, far: float = _FAR_OFF) -> "Curve | None":
    """The curve of ``dist`` on truncated ``data``, or ``None`` where the
    family is not one of those here or the rows say nothing of ``b``. (``far``
    is that of ``_truncated_maximum._scaled``.)"""
    name = known_class(dist)
    if not is_own(dist) or name not in FAMILIES:
        return None
    rows = truncated_rows(dist, data)
    if rows is None or not len(rows.n):
        return None
    if np.any(rows.exact & ~(rows.start > rows.tl)):
        # (a failure at the very age from which it was watched)
        return None
    if name == "Gompertz_":
        # (its life starts at age 0, a window like any other)
        rows = rows._replace(
            tl=np.maximum(rows.tl, 0.0), start=np.maximum(rows.start, 0.0)
        )
    return curve_from(name, rows, far)


def curve_from(name: str, rows: Rows, far: float = _FAR_OFF) -> "Curve | None":
    """The curve of the family ``name`` for ``rows``, in their order;
    ``None`` where every age is the same."""
    scaled, spans, middle, wide, density = _scaled(rows, FAMILIES[name], far)
    if not wide > 0:
        return None
    opens, start, end, closes = scaled.tl, scaled.start, scaled.end, scaled.tr
    turned = name == "GumbelLEV_"
    if turned:
        opens, start, end, closes = -closes, -end, -start, -opens
        spans = Spans(spans.early, spans.across, spans.late, spans.window)
    return Curve(
        opens,
        start,
        end,
        closes,
        spans.late,
        spans.across,
        spans.window,
        scaled.exact,
        scaled.n,
        density,
        middle,
        wide,
        turned,
        name,
    )


def _log_integral(b: Array, low: Array, high: Array, span: Array) -> Array:
    """The log of the integral of ``e^{b y}`` from ``low`` to ``high``, which
    are ``span`` apart."""
    v = np.abs(b * span)
    near = v < 1e-9
    # (from the end at which the integrand is the higher)
    share = np.where(
        near,
        np.log(np.where(near & np.isfinite(span), span, 1.0)) - 0.5 * v,
        np.log(-np.expm1(-np.where(near, 1.0, v)))
        - np.log(np.where(b == 0, 1.0, np.abs(b))),
    )
    top = np.where(b > 0, high, low)
    out = b * np.where(np.isfinite(top), top, 0.0) + share
    out = np.where(np.isfinite(top) | (span == 0), out, np.inf)
    out = np.where((b == 0) & np.isinf(span), np.inf, out)
    return np.where(span == 0, -np.inf, out)


def _sizes(curve: Curve, b: Array) -> "tuple[Array, Array, Array]":
    """The logs of the ``E`` before each range, across it and across the
    window, for each ``b`` (a column)."""
    before = _log_integral(b, curve.opens, curve.start, curve.before)
    across = _log_integral(b, curve.start, curve.end, curve.across)
    window = _log_integral(b, curve.opens, curve.closes, curve.window)
    # (where the hazard falls some units never fail: a range without an end
    # has those too)
    across = np.where(np.isposinf(curve.end), np.inf, across)
    window = np.where(np.isposinf(curve.closes), np.inf, window)
    return before, across, window


def _phi(log_v: Array) -> Array:
    """``log(1 - e^{-v})``."""
    v = np.exp(np.minimum(log_v, 700.0))
    return np.where(
        log_v < -30.0,
        log_v,
        np.where(v < 0.7, np.log(-np.expm1(-v)), np.log1p(-np.exp(-v))),
    )


def _slopes(log_v: Array) -> "tuple[Array, Array]":
    """The first and second derivative of :func:`_phi` in ``log v``."""
    v = np.exp(np.clip(log_v, -700.0, 700.0))
    with np.errstate(over="ignore"):
        one = np.where(v < 1e-8, 1.0 - 0.5 * v, v / np.expm1(v))
    return one, np.where(v < 1e-5, -0.5 * v, one * (1.0 - v - one))


def likelihood(curve: Curve, b: npt.ArrayLike, log_k: npt.ArrayLike) -> Array:
    """The log-likelihood at each ``b`` and ``k``: with a ``k`` of 0 its
    limit there."""
    b, c = np.broadcast_arrays(np.atleast_1d(b), np.atleast_1d(log_k))
    out = np.empty(len(b))
    each = max(_AT_ONCE // len(curve.n), 1)
    with np.errstate(all="ignore"):
        for i in range(0, len(b), each):
            some = slice(i, i + each), None
            if curve.family in _NORMAL:
                out[i : i + each] = _normal_value(curve, b[some], c[some])
                continue
            sizes = _sizes(curve, b[some])
            out[i : i + each] = _value(curve, b[some], c[some], sizes)
    return np.where(np.isnan(out), -np.inf, out)


def _value(
    curve: Curve, b: Array, c: Array, sizes: tuple, by: npt.ArrayLike = 0.0
) -> Array:
    """The log-likelihood where the log of ``k`` is ``c - by``, and
    ``sizes`` are less ``by``."""
    before, across, window = sizes
    exact = curve.exact
    # (as k falls to 0 a failure in a shut window has the chance of its
    # range in the window, in the measure of e^{b y})
    limit = np.isneginf(c)
    c0 = np.where(limit, 0.0, c)
    shut = np.isfinite(window)
    ranged = np.where(np.isfinite(across), across, 0.0)
    open_end = np.isinf(across) & ~exact & (across > 0)
    in_range = np.where(open_end, 0.0, _phi(c0 + ranged))
    in_window = np.where(shut, _phi(c0 + np.where(shut, window, 0.0)), 0.0)
    rate = b * np.where(exact, curve.start, 0.0) - np.where(exact, by, 0.0)
    terms = np.where(exact, c0 + rate, in_range)
    terms = terms - in_window - np.exp(c0 + before)
    if np.any(limit):
        seen = np.where(exact, rate, ranged)
        small = np.where(open_end & ~shut, 0.0, seen - window)
        small = np.where(open_end & shut, 0.0, small)
        terms = np.where(limit, small, terms)
    return np.sum(curve.n * terms, axis=1) + curve.density


def follow(curve: Curve, b: npt.ArrayLike) -> Along:
    """The curve at each of ``b``."""
    b = np.atleast_1d(np.asarray(b, dtype=float))
    log_k, value = np.empty(len(b)), np.empty(len(b))
    each = max(_AT_ONCE // len(curve.n), 1)
    with np.errstate(all="ignore"):
        for i in range(0, len(b), each):
            some = slice(i, i + each)
            at = b[some, None]
            if curve.family in _NORMAL:
                log_k[some] = a = _best_normal(curve, at)
                found = np.where(np.isfinite(a), a, np.nan)[:, None]
                value[some] = _normal_value(curve, at, found)
                continue
            sizes = _sizes(curve, at)
            # (log k from a number near it, as far out it is as large as b:
            # k times the largest E before a range is at most the units)
            by = np.max(sizes[0], axis=1, keepdims=True)
            by = np.where(np.isfinite(by), by, 0.0)
            sizes = tuple(v - by for v in sizes)
            c = _best(curve, sizes, at)
            log_k[some] = c - by[:, 0]
            found = np.where(np.isposinf(c), np.nan, c)[:, None]
            value[some] = _value(curve, at, found, sizes, by)
    return Along(log_k, np.where(np.isnan(value), -np.inf, value))


def _rises_from_none(curve: Curve, b: Array) -> Array:
    """What has the sign of the slope in ``k`` at 0, where every failure is in
    a window that ends: for such a row half of ``E`` from its range on less
    half of that up to it, and for a unit still running the whole of that up
    to it. (The first of :func:`_best`, without the length of the range, which
    is in two of its terms and can be all but the whole of them.)"""
    shut = np.isfinite(curve.closes)
    before = _log_integral(b, curve.opens, curve.start, curve.before)
    room = np.where(shut, _finite(curve.closes) - _finite(curve.end), 0.0)
    after = _log_integral(b, curve.end, curve.closes, room)
    big = np.maximum(
        np.max(before, axis=1, keepdims=True),
        np.max(after, axis=1, keepdims=True),
    )
    big = np.where(np.isfinite(big), big, 0.0)
    part = np.where(shut, 0.5, 1.0)
    each = 0.5 * np.exp(after - big) - part * np.exp(before - big)
    return np.sum(curve.n * each, axis=1)


def _best(curve: Curve, sizes: tuple, b: "Array | None" = None) -> Array:
    """The log of the best ``k`` at each ``b``: the one place where the slope
    changes its sign, by Newton's steps held to a range that halves. The
    largest ``E`` before a range has the log 0."""
    before, across, window = sizes
    n, exact = curve.n, curve.exact
    ranged = np.isfinite(across) & ~exact
    shut = np.isfinite(window)
    # At k = 0 the slope in log k is a count of units, and with none the
    # slope in k says which way it goes
    count = np.sum(n * (ranged | exact), axis=1) - np.sum(n * shut, axis=1)
    big = np.max(np.where(shut, window, before), axis=1, keepdims=True)
    first = np.sum(
        n
        * (
            0.5 * np.exp(np.where(shut, window - big, -np.inf))
            - 0.5 * np.exp(np.where(ranged, across - big, -np.inf))
            - np.exp(before - big)
        ),
        axis=1,
    )
    if curve.by_rows and b is not None:
        first = _rises_from_none(curve, b)
    down = (count <= 0) & (first <= 0)
    # (every range starts with its window)
    up = ~np.any(before > -np.inf, axis=1)

    A, B, W = before, np.where(ranged, across, 0), np.where(shut, window, 0)

    def slope(c: Array, i: Array) -> "tuple[Array, Array]":
        """What has the sign of the slope at the members ``i``, and how that
        changes: the log of the gains over the losses, which far up is a
        line."""
        at = c[:, None]
        gone = np.exp(np.minimum(at + A[i], 600.0))
        gain, more = np.sum(n * exact) * np.ones(len(c)), np.zeros(len(c))
        loss = lost = np.sum(n * gone, axis=1)
        if ranged.any():
            r1, r2 = _slopes(at + B[i])
            gain = gain + np.sum(n * ranged[i] * r1, axis=1)
            more = np.sum(n * ranged[i] * r2, axis=1)
        if shut.any():
            w1, w2 = _slopes(at + W[i])
            loss = loss + np.sum(n * shut[i] * w1, axis=1)
            lost = lost + np.sum(n * shut[i] * w2, axis=1)
        return np.log(gain) - np.log(loss), more / gain - lost / loss

    out = np.where(up, np.inf, np.where(down, -np.inf, 0.0))
    # (from where the largest of the parts is 1)
    return _where_level(slope, out)


def _where_level(
    slope: "Callable[[Array, Array], tuple[Array, Array]]", start: Array
) -> Array:
    """Where a falling function of one number for each member is 0, by Newton's
    steps held to a range that halves; a ``start`` that is infinite stays.
    ``slope(c, i)`` gives it at ``c`` for the members ``i``, and how it
    changes there."""
    out = np.array(start, dtype=float)
    left = np.flatnonzero(np.isfinite(out))
    c, step = out[left], np.full(len(left), 2.0)
    low, high = np.full(len(left), -np.inf), np.full(len(left), np.inf)
    for i in range(_STEPS):
        if not len(left):
            break
        g, h = slope(c, left)
        low, high = np.where(g > 0, c, low), np.where(g > 0, high, c)
        held = np.isfinite(low) & np.isfinite(high)
        newton = c - g / np.where(h < 0, h, -1.0)
        inside = (h < 0) & (newton > low) & (newton < high)
        # (where the steps do not close in, halve)
        inside &= held | (np.abs(newton - c) <= 50.0)
        inside &= ~held | (i % 3 < 2) | (high - low < 1e-3)
        new = np.where(held, 0.5 * low + 0.5 * high, c + np.sign(g) * step)
        new = np.where(inside, newton, new)
        step = np.where(held | inside, step, 2.0 * step)
        near = _CLOSE * (1.0 + np.abs(c))
        done = (np.abs(new - c) <= near) | (held & (high - low <= near))
        done |= g == 0
        out[left] = np.where(g == 0, c, new)
        left, c, step = left[~done], new[~done], step[~done]
        low, high = low[~done], high[~done]
    return out


def _mean_and_variance(
    low: Array, high: Array, span: Array
) -> "tuple[Array, Array]":
    """Those of a standard normal ``z`` between ``low`` and ``high``, ``span``
    apart."""
    # In a tail, mirrored to the upper one, from its near end p: with R the
    # tail over the density, the chance over the density at p is R(p) -
    # e^{-w} R(q)
    tail, upper = (low >= 0) | (high <= 0), low >= 0
    p = np.where(tail, np.where(upper, low, -high), 0.0)
    ends = np.isfinite(span)
    q = p + np.where(ends, span, 0.0)
    w = np.where(ends, 0.5 * span * (p + q), np.inf)
    left = np.where(ends, np.exp(-w), 0.0)
    chance = _HALF_PI * (erfcx(p * _ROOT) - left * erfcx(q * _ROOT))
    mean = -np.expm1(-w) / chance
    variance = 1.0 + (p - left * q) / chance - mean**2
    mean = np.where(upper, mean, -mean)
    # About the middle
    a, b = np.where(tail, -1.0, low), np.where(tail, 1.0, high)
    da, db = (_DENSITY * np.exp(-0.5 * v * v) for v in (a, b))
    inside = ndtr(b) - ndtr(a)
    about = (da - db) / inside
    a, b = (np.where(np.isfinite(v), v, 0.0) for v in (a, b))
    varies = 1.0 + (a * da - b * db) / inside - about**2
    # (a stretch next to nothing long has no digits of them left)
    most = np.minimum(np.where(ends, span, 1.0) ** 2 / 12.0, 1.0)
    most = np.where(ends, most, 1.0)
    return (
        np.clip(np.where(tail, mean, about), low, high),
        np.clip(np.where(tail, variance, varies), 0.0, most),
    )


_ROOT, _HALF_PI = float(np.sqrt(0.5)), float(np.sqrt(0.5 * np.pi))
_DENSITY = float(1.0 / np.sqrt(2.0 * np.pi))


def _best_normal(curve: Curve, b: Array) -> Array:
    """The best ``a`` at each ``b`` (a column) for a Normal: at none where
    every range starts, or every one ends, with its window."""
    n, exact = curve.n, curve.exact
    if not np.any(curve.start > curve.opens):
        return np.full(len(b), np.inf)
    if not np.any(curve.end < curve.closes):
        return np.full(len(b), -np.inf)
    seen = ~(np.isneginf(curve.opens) & np.isposinf(curve.closes))
    ranged = ~exact

    def slope(a: Array, i: Array) -> "tuple[Array, Array]":
        at, by = a[:, None], b[i]
        total = np.sum((n * exact) * (by * _finite(curve.start) - at), axis=1)
        bend = np.full(len(a), -float(np.sum(n)))
        for which, low, high, span, sign in (
            (ranged, curve.start, curve.end, curve.across, 1.0),
            (seen, curve.opens, curve.closes, curve.window, -1.0),
        ):
            if not which.any():
                continue
            mean, variance = _mean_and_variance(
                by * low[which] - at,
                by * high[which] - at,
                by * span[which],
            )
            total += sign * np.sum(n[which] * mean, axis=1)
            if sign > 0:
                bend += np.sum(n[which] * variance, axis=1)
            else:
                bend += np.sum(n[which] * (1.0 - variance), axis=1)
        return total, bend

    # From the middle of what is seen
    ages = np.concatenate([curve.start, curve.end])
    middle = float(np.median(ages[np.isfinite(ages)]))
    return _where_level(slope, b[:, 0] * middle)


def _finite(v: Array) -> Array:
    return np.where(np.isfinite(v), v, 0.0)


def _normal_value(curve: Curve, b: Array, a: Array) -> Array:
    """The log-likelihood of a Normal at each ``b`` and ``a``."""
    rows = Rows(
        curve.start,
        curve.end,
        curve.opens,
        curve.closes,
        curve.n,
        curve.exact,
    )
    early = _finite(curve.closes) - _finite(curve.end)
    early = np.where(np.isfinite(curve.closes), early, np.inf)
    early = np.where(curve.end == curve.closes, 0.0, early)
    spans = Spans(curve.before, curve.across, early, curve.window)
    terms = _member_terms("normal", rows, spans, a / b, 1.0 / b)
    return np.sum(curve.n * terms, axis=1) + curve.density


def _grid(curve: Curve) -> Array:
    """The ``b`` to look at: from where the law is level across all the ages
    to where it is gathered between the two that are the nearest."""
    ages = np.concatenate(curve[:4])
    ages = np.unique(ages[np.isfinite(ages)])
    gaps = np.diff(ages)
    near = float(np.min(gaps[gaps > 1e-9], initial=1.0))
    low, high = -3.0, np.log10(30.0 / near)
    many = int(np.ceil((high - low) * _A_DECADE)) + 1
    up = np.logspace(low, high, many)
    if curve.family == "Gompertz_":
        return np.concatenate([-up[::-1], [0.0], up])
    return up


#: Where the curve is looked at once more between two points of the grid: where
#: its slope there can fall below this share of what it is at them; at how many
#: places; and how often
_FLAT, _BETWEEN, _AGAIN = 0.1, 3, 2
#: And what is no change from one point to the next, as a share
_STILL = 1e-6


def _looked_between(
    curve: Curve, b: Array, along: Along
) -> "tuple[Array, Along]":
    """``b`` and the curve there, with some places more: between neighbours
    where a peak can stand that neither shows, as the curve rises, or falls,
    at both. The cubic through the values and slopes of the two says where
    that can be: it is level, or nearly, somewhere between them."""
    new = np.ones(len(b), dtype=bool)
    slope = np.zeros(len(b))
    for _ in range(_AGAIN):
        # (the best k stays where it is for the slope: it is at a top)
        by = np.minimum(1e-6 * np.abs(b[new]), 1e-5)
        beside = likelihood(curve, b[new] + by, along.log_k[new])
        with np.errstate(all="ignore"):
            slope[new] = (beside - along.value[new]) / by * np.abs(b[new])
            # (in the log of b, over the stretch from one to the next)
            step = np.abs(np.diff(np.log(np.abs(b))))
            one, two = slope[:-1] * step, slope[1:] * step
            mean = np.diff(along.value)
            sign = np.sign(one)
            c1, c2 = 6.0 * mean - 4.0 * one - 2.0 * two, one + two - 2.0 * mean
            at = np.clip(-c1 / (6.0 * c2), 0.0, 1.0)
            least = np.fmin(
                sign * (one + c1 * at + 3.0 * c2 * at**2), sign * two
            )
            flat = least < _FLAT * np.fmin(np.abs(one), np.abs(two))
        fine = np.isfinite(step) & np.isfinite(least)
        # (not where the curve is level but for rounding, as it is far out)
        size = _STILL * np.maximum(1.0, np.abs(along.value[1:]))
        fine &= np.abs(mean) > size
        # (nor beside a top that the points show)
        top = np.zeros(len(b) + 2)
        top[1:-1] = along.value
        top[[0, -1]] = -np.inf
        shown = (top[1:-1] >= top[:-2]) & (top[1:-1] >= top[2:])
        fine &= (one * two > 0) | ~(shown[:-1] | shown[1:])
        # (next to a point that has been added, not next to old ones again)
        fresh = new[:-1] | new[1:]
        i = np.flatnonzero(flat & fine & fresh)
        if not len(i):
            break
        part = np.arange(1, _BETWEEN + 1) / (_BETWEEN + 1.0)
        more = b[i, None] * (b[i + 1, None] / b[i, None]) ** part
        found = follow(curve, more.ravel())
        where = np.repeat(i + 1, _BETWEEN)
        b = np.insert(b, where, more.ravel())
        along = Along(
            np.insert(along.log_k, where, found.log_k),
            np.insert(along.value, where, found.value),
        )
        slope = np.insert(slope, where, 0.0)
        new = np.insert(np.zeros(len(new), dtype=bool), where, True)
    return b, along


def _humps(value: Array, known: Array) -> "list[int]":
    """Where ``value`` is above both its neighbours, a dip that is no more
    than rounding left out, and there is a best ``k`` there or next to it."""
    size = _LEVEL * np.maximum(1.0, np.abs(np.nan_to_num(value, neginf=0.0)))
    found: "list[int]" = []
    for i in range(1, len(value) - 1):
        if not (value[i] >= value[i - 1] and value[i] > value[i + 1]):
            continue
        if found:
            j = found[-1]
            dip = float(np.min(value[j : i + 1]))
            if min(value[i], value[j]) - dip <= size[i]:
                if value[i] > value[j]:
                    found[-1] = i
                continue
        found.append(i)
    # (one that does not fall on both sides is on its way to a limit; and its
    # top can be over a neighbour that has a best k)
    return [
        i
        for i in found
        if np.any(known[i - 1 : i + 2])
        and value[i] - np.min(value[: i + 1]) > size[i]
        and value[i] - np.min(value[i:]) > size[i]
    ]


def params_at(curve: Curve, b: float, log_k: float) -> Array:
    """The family's own parameters of a member."""
    slope = b / curve.wide
    if curve.family in _NORMAL:
        return np.array([curve.middle + curve.wide * log_k / b, 1.0 / slope])
    if curve.family == "Gompertz_":
        # (rate e^{shape x} = k / wide e^{b (x - middle) / wide})
        level = log_k - np.log(curve.wide) - slope * curve.middle
        return np.array([slope, np.exp(level)])
    # H = e^{b (y - place)}: k / b = e^{- b place}
    place = curve.wide * (np.log(b) - log_k) / b
    place = curve.middle + (-place if curve.turned else place)
    if curve.family == "Weibull_":
        return np.array([np.exp(place), slope])
    return np.array([place, 1.0 / slope])


def member_at(curve: Curve, params: npt.ArrayLike) -> "tuple[float, float]":
    """``b`` and the log of ``k`` of the member with the family's own
    ``params``: :func:`params_at` the other way."""
    first, second = (float(v) for v in np.asarray(params, dtype=float))
    if curve.family == "Gompertz_":
        level = np.log(second) + np.log(curve.wide) + first * curve.middle
        return first * curve.wide, float(level)
    if curve.family == "Weibull_":
        place, b = float(np.log(first)), second * curve.wide
    else:
        place, b = first, curve.wide / second
    away = (place - curve.middle) / curve.wide
    if curve.family in _NORMAL:
        return b, float(b * away)
    return b, float(np.log(b) - b * (-away if curve.turned else away))


def every_peak(
    curve: Curve,
    along_it: "Callable[[Curve, npt.ArrayLike], Along]" = follow,
    params_of: "Callable[[Curve, float, float], Array]" = params_at,
    grid: "Array | None" = None,
) -> "list[Top]":
    """The peaks that are found, the highest first. (``along_it`` and
    ``params_of`` are another likelihood's, with one best value of all its
    other parameters at each ``b``: a regression's; and ``grid`` other ``b``
    to look at first.) One alone is given as the
    grid has it, near its top: a search from there, or the one that a fit has
    made already, does the rest. (Not one beside a ``b`` without a best
    ``k``: its top can be over there, and is no peak then.)"""
    if grid is None and along_it is follow and len(curve.n) > _MANY:
        return _by_fewer(curve)
    b = _grid(curve) if grid is None else grid
    along = along_it(curve, b)
    if along_it is follow:
        # (by the slope of one sample's likelihood)
        b, along = _looked_between(curve, b, along)
    known = np.isfinite(along.log_k)
    at = _humps(along.value, known)
    if not at:
        return []
    tops, log_k, value = b[at], along.log_k[at], along.value[at]
    if len(at) > 1 or not np.all(known[at[0] - 1 : at[0] + 2]):
        low, high = b[[i - 1 for i in at]], b[[i + 1 for i in at]]
        each, part = np.arange(len(at)), np.linspace(0.0, 1.0, _ACROSS)
        for _ in range(_ROUNDS):
            fine = low[:, None] + (high - low)[:, None] * part
            found = along_it(curve, fine.ravel())
            values = found.value.reshape(fine.shape)
            top = np.clip(np.argmax(values, axis=1), 1, _ACROSS - 2)
            low, high = fine[each, top - 1], fine[each, top + 1]
        tops, value = fine[each, top], values[each, top]
        log_k = found.log_k.reshape(fine.shape)[each, top]
    out = []
    for one, c, v in zip(tops, log_k, value):
        if not np.isfinite(c):
            continue
        params = params_of(curve, float(one), float(c))
        if np.all(np.isfinite(params)):
            out.append(Top(params, float(v)))
    return sorted(out, key=lambda one: -one.log_likelihood)


#: The rows above which the humps are looked for on this many
_MANY = 500
#: And above which not even equal ones are put together first
_TOO_MANY = 20_000


def _by_fewer(curve: Curve) -> "list[Top]":
    """:func:`every_peak` for many rows: the humps of the curve of some of
    them, each climbed from with all. One that only the others would show is
    missed."""
    some, whole = _fewer(curve)
    found = every_peak(some)
    if whole:
        # (equal rows were put together, and nothing is left out)
        return found
    out: "list[Top]" = []
    for one in found:
        b = member_at(curve, one.params)[0]
        # (one alone is only a place to go on from)
        top = climbed(curve, b, 5) if len(found) > 1 else _member(curve, b)
        if top is not None and not any(
            np.allclose(top.params, other.params, rtol=1e-3) for other in out
        ):
            out.append(top)
    return sorted(out, key=lambda one: -one.log_likelihood)


def _fewer(curve: Curve) -> "tuple[Curve, bool]":
    """The rows with equal ones put together, and ``True``; or, where that
    leaves more than ``_MANY``, as many of them from all along the ages, each
    with an equal share of the units, and ``False``."""
    if len(curve.n) > _TOO_MANY:
        # (they are in the order of their ages: enough of them to choose from)
        reached = np.cumsum(curve.n)
        shares = (np.arange(10 * _MANY) + 0.5) * reached[-1] / (10 * _MANY)
        keep = np.searchsorted(reached, shares)
        some = _some_rows(curve, keep, np.full(10 * _MANY, shares[0] * 2))
        return _fewer(some)[0], False
    rows = np.column_stack([*curve[:4], curve.exact])
    order = np.lexsort(rows.T)
    rows = rows[order]
    first = np.append(True, np.any(rows[1:] != rows[:-1], axis=1))
    at = np.flatnonzero(first)
    n = np.add.reduceat(curve.n[order], at)
    keep = order[at]
    if len(at) > _MANY:
        reached = np.cumsum(n)
        shares = (np.arange(_MANY) + 0.5) * reached[-1] / _MANY
        keep = keep[np.searchsorted(reached, shares)]
        n = np.full(_MANY, reached[-1] / _MANY)
    return _some_rows(curve, keep, n), len(at) <= _MANY


def _some_rows(curve: Curve, keep: Array, n: Array) -> Curve:
    """The rows ``keep``, counted ``n``."""
    return curve._replace(
        opens=curve.opens[keep],
        start=curve.start[keep],
        end=curve.end[keep],
        closes=curve.closes[keep],
        before=curve.before[keep],
        across=curve.across[keep],
        window=curve.window[keep],
        exact=curve.exact[keep],
        n=n,
    )


def _member(curve: Curve, b: float) -> "Top | None":
    along = follow(curve, b)
    log_k = float(along.log_k[0])
    if not np.isfinite(log_k):
        return None
    params = params_at(curve, b, log_k)
    known = np.all(np.isfinite(params))
    return Top(params, float(along.value[0])) if known else None


def climbed(curve: Curve, b: float, rounds: int = 9) -> "Top | None":
    """The peak by ``b``, by parabolas through three points of the curve ever
    closer to one another; ``None`` where they do not end between two that are
    lower."""
    step = 0.1 * max(abs(b), 0.1)
    inside = False
    for _ in range(rounds):
        value = follow(curve, [b - step, b, b + step]).value
        bend = value[0] - 2.0 * value[1] + value[2]
        inside = bool(value[1] >= max(value[0], value[2]) and bend < 0)
        if not np.all(np.isfinite(value)):
            return None
        if bend < 0:
            away = 0.5 * (value[0] - value[2]) / bend
        else:
            away = 2.0 * np.sign(value[2] - value[0])
        b = b + step * float(np.clip(away, -2.0, 2.0))
        if inside:
            step /= 6.0
    return _member(curve, b) if inside else None


class Limit(NamedTuple):
    """Where the curve goes on rising to: its log-likelihood, the slope
    ``b`` in the family's own units where that is seen, and whether it is
    towards the ends of the slopes (1 or -1) or to a rate of 0 (0)."""

    log_likelihood: float
    slope: float
    side: int


def higher_limit(
    dist: Any, data: Any, log_likelihood: float
) -> "Limit | None":
    """Where the curve is higher than a fit's ``log_likelihood`` and there is
    no peak: on its way to a law that no member is. ``None`` where that is not
    seen, and for more than ``_MANY`` rows, for which nobody looks."""
    curve = curve_of(dist, data)
    if curve is None or len(curve.n) > _MANY:
        return None
    b = _grid(curve)
    along = follow(curve, b)
    i = int(np.argmax(along.value))
    top = float(along.value[i])
    if not top > log_likelihood + 1e-6 * max(1.0, abs(log_likelihood)):
        return None
    if np.isneginf(along.log_k[i]):
        return Limit(top, float(b[i]) / curve.wide, 0)
    # (level from there to one of the ends, by all that can be told)
    level = 1e-9 * max(1.0, abs(top))
    for side, rest in ((1, along.value[i:]), (-1, along.value[: i + 1])):
        if np.min(rest) >= top - level:
            return Limit(top, float(b[i]) / curve.wide, side)
    return None


def the_highest(dist: Any, data: Any, kept: "dict | None") -> "Top | None":
    """The top of the highest of :func:`peaks_of`, found to more digits."""
    tops = peaks_of(dist, data, kept)
    if tops and known_class(dist) in _logistic_peaks.FAMILIES:
        return tops[0]
    curve = curve_of(dist, data) if tops else None
    if curve is None or len(curve.n) > _MANY:
        return None
    with np.errstate(all="ignore"):
        return climbed(curve, member_at(curve, tops[0].params)[0])


def peaks_of(dist: Any, data: Any, kept: "dict | None") -> "list[Top]":
    """The peaks of ``dist`` on ``data`` (of a Logistic or LogLogistic by
    :mod:`._logistic_peaks`), the highest first: none where the
    family or the data are not covered, or the search for them fails (it is
    never to take a fit with it). ``kept`` holds them for the other starts of
    the same fit."""
    if kept is not None and "peaks" in kept:
        return kept["peaks"]
    found: "list[Top]" = []
    try:
        curve, ages = curve_of(dist, data), _logistic_peaks.ages_of(dist, data)
        if curve is not None:
            found = every_peak(curve)
        elif ages is not None and not ages.one:
            between = _logistic_ceiling.where_to_look(ages)
            tops = _logistic_peaks.every_peak(ages, between)
            found = [Top(*one) for one in tops]
    except (ArithmeticError, ValueError):
        found = []
    if kept is not None:
        kept["peaks"] = found
    return found


def others(
    tops: "list[Top]", params: npt.ArrayLike, log_likelihood: float
) -> "list[Top]":
    """``tops`` but for the one that a fit with ``params`` is at."""
    if len(tops) < 2:
        return []
    at = np.asarray(params, dtype=float)
    level = 1e-6 * max(1.0, abs(log_likelihood))

    def off(one: Top) -> float:
        if abs(one.log_likelihood - log_likelihood) > level:
            return np.inf
        size = np.maximum(np.abs(at), np.abs(one.params))
        apart = np.abs(at - one.params) / np.where(size > 0, size, 1.0)
        return float(np.max(apart))

    apart = [off(one) for one in tops]
    mine = int(np.argmin(apart))
    if not np.isfinite(apart[mine]):
        return []
    return [one for j, one in enumerate(tops) if j != mine]
