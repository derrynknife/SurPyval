"""The maximum-likelihood fit of a LogNormal with an offset, worked out
without a search.

At each offset the rest is a LogNormal of the ages from it, whose best mean
and spread are one answer that Newton's steps end at (``fitters.
direct_normal``). So one equation in the offset is left, that the slope of the
likelihood in it is 0 with the others at their best: Cohen (1951) and Hill
(1963) have it for failures at known ages.

With one of these before every unit found failed the likelihood has no highest
point: it grows without end as the offset closes on the first failure
(``docs/proofs/offsets_mixtures.rst``, Theorem 5). What is worked out is the
highest ordinary peak: the slope is read at offsets from far below the data to
close to the first failure, all at once, and between two of them where it turns
from rising to falling there is a peak, which is then closed in on. Where the
slope comes near 0 without passing it, more offsets are read. There can be any
number of peaks (Theorem 7), and that all are seen is not proven; how many
there are is, by ``fitters.offset_profile``, on request, or before data are
refused for having none.

Where no peak is seen, or the highest is on the first failure to half the
digits, there is a window, or nobody failed at a known age, the fit is searched
for as any other. So are a bootstrap's refits.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq
from scipy.special import log_ndtr

from surpyval.utils.no_maximum import estimates_only_active

from .concave import family_of
from .direct_normal import _below, _between, best_normal
from .direct_shape import Solved, searched_for
from .no_ceiling import offset_has_no_ceiling

Array = npt.NDArray

#: How far before the first failure the furthest and the nearest offset that
#: is read are, the one in ranges of the ages, the other as a share of the
#: distance from the first failure to the next age
_FURTHEST, _NEAREST = 1e4, 1e-2
#: How many are read for each tenfold of that distance, at the least
_READINGS = 5
#: And where an offset is taken to be on the first failure, down to this many
#: ranges; how often a dip in the slope is looked into; and the most numbers
#: looked at in one go
_COARSE, _LEAST, _ZOOMS, _AT_ONCE = 2, 1e-20, 6, 60_000
#: Newton's steps, and halvings of one, at most
_STEPS, _HALVINGS = 60, 40
#: The step, in standard errors, from which no other is needed: the next
#: would be about its square. (To read the sign of a slope, and to close in)
_ROUGH, _SMALL = 1e-3, 1e-7
#: From this many units on that are no failures at a known age, all offsets are
#: read for about ``_SOME`` of them first. Then those next to a turn, and one
#: in ``_EACH`` of the others, are for all
_MANY, _SOME, _EACH = 2000, 400, 8


class _Units(NamedTuple):
    """The units, with their ages from the first failure at a known age: the
    failures; those with one end, whose ``sign`` is 1 for a unit found failed
    by it and -1 for one still running; and those that failed between two."""

    failed: Array
    n_failed: Array
    one: Array
    sign: Array
    n_one: Array
    low: Array
    high: Array
    n_two: Array
    first: float
    range: float
    #: As near to it as this an offset is on the first failure
    #: (``_first_failure_gap``)
    close: float


class _At(NamedTuple):
    """The slope of the log-likelihood in the offset at each of the offsets
    asked for, times its distance from the first failure, the others at their
    best, which are the ``b`` and ``a`` of ``b u - a``."""

    slope: Array
    best: Array


def _units(dist: Any, data: Any) -> "_Units | None":
    if family_of(dist) != "LogNormal_" or not offset_has_no_ceiling(
        dist, data, None, False
    ):
        return None
    x, c, n, t = (
        np.asarray(v, dtype=float) for v in (data.x, data.c, data.n, data.t)
    )
    if np.any(np.isfinite(t)) or not np.all(n > 0):
        return None
    low, high = (x[:, 0], x[:, 1]) if x.ndim == 2 else (x, x)
    known, two, one = c == 0, c == 2, (c == 1) | (c == -1)
    end = np.where(c == 1, low, high)[one]
    used = np.concatenate([low[known], end, low[two], high[two]])
    if not np.all(np.isfinite(used)) or np.any(high[two] <= low[two]):
        return None
    first = float(np.min(low[known]))
    width = float(np.max(used) - first)
    if not 0 < width < np.inf:
        return None
    return _Units(
        low[known] - first,
        n[known],
        end - first,
        np.where(c[one] == 1, -1.0, 1.0),
        n[one],
        low[two] - first,
        high[two] - first,
        n[two],
        first,
        width,
        float(np.sqrt(np.finfo(float).eps) * np.ptp(x[np.isfinite(x)])),
    )


def _logs(d: Array, v: Array) -> "tuple[Array, Array]":
    """The log of each age ``d`` from the offsets ``v`` before the first
    failure, less that of ``v``, and whether it is after the offset."""
    share = d / v[:, None]
    after = share > -1.0
    return np.log1p(np.where(after, share, 0.0)), after


class _Rows(NamedTuple):
    """The units at some offsets, their logs with a mean near 0 and a spread
    near 1: of the failures only their mean and mean square about it."""

    failures: float
    #: The logs of the failures, as they are, and their mean
    y: Array
    middle: Array
    mean: Array
    square: Array
    one: Array
    n_one: Array
    low: Array
    high: Array
    #: Whether the first of two ages is after the offset
    after: Array
    #: The spread of the logs, which they were divided by
    size: Array


def _rows(units: _Units, v: Array) -> _Rows:
    y, _ = _logs(units.failed, v)
    count = float(np.sum(units.n_failed))
    mean = y @ units.n_failed / count
    square = (y - mean[:, None]) ** 2 @ units.n_failed / count
    one, there = _logs(units.one, v)
    low, after = _logs(units.low, v)
    high, _ = _logs(units.high, v)
    n_one = np.where(there, units.n_one, 0.0)
    # (one failure age: the others say what a spread is)
    around = (one - mean[:, None]) ** 2
    total = count + np.sum(n_one, axis=1) + float(np.sum(units.n_two))
    size = square * count + np.sum(n_one * around, axis=1)
    size = size + (high - mean[:, None]) ** 2 @ units.n_two
    size = np.sqrt(np.where(square > 0, square, size / total))

    def scaled(y: Array) -> Array:
        return (y - mean[:, None]) / size[:, None]

    zero = np.zeros_like(mean)
    return _Rows(
        count,
        y,
        mean,
        zero,
        square / size**2,
        scaled(one),
        n_one,
        scaled(low),
        scaled(high),
        after,
        size,
    )


class _Look(NamedTuple):
    """Minus the log-likelihood, its slopes and second slopes in ``b`` and
    ``a``, and minus the slope of each unit's term in its log age, over
    ``b``."""

    value: Array
    slope: Array
    H: Array
    one: Array
    low: Array
    high: Array


def _elementwise(rows: _Rows, b: Array, a: Array) -> tuple:
    """What a unit that failed between two ages adds (``direct_normal``,
    Lemma 2): its value, the densities at the two ends over its chance, and
    their products with the mean's distance from each."""
    z_1, z_2 = b * rows.low - a, b * rows.high - a
    after = np.broadcast_to(rows.after, z_1.shape)
    first, last = z_1[after], z_2[after]
    found = _between(first, last - first)
    h, m = _below(z_2[~after])
    out = []
    for inside, by in (
        (found.value, -log_ndtr(z_2[~after])),
        (found.p_1, 0.0),
        (found.p_2, h),
        (found.p_1 * found.e_1, 0.0),
        (found.p_2 * found.e_2, h * m),
        (found.p_1 * found.p_2, 0.0),
    ):
        one = np.empty(z_1.shape)
        one[after], one[~after] = inside, by
        out.append(one)
    return tuple(out)


def _look(units: _Units, rows: _Rows, at: Array) -> _Look:
    b, a = at[:, :1], at[:, 1:]
    n, sq = rows.failures, rows.square
    b_, a_ = at[:, 0], at[:, 1]
    value = n * (0.5 * (a_**2 + b_**2 * sq) - np.log(b_))
    g_b, g_a = n * (b_ * sq - 1.0 / b_), n * a_
    h_bb, h_ba, h_aa = (
        n * (sq + b_**-2),
        np.zeros_like(b_),
        np.full_like(b_, n),
    )
    r_one = low = high = np.zeros((len(at), 0))
    if units.one.size:
        s, u, w = units.sign, rows.one, rows.n_one
        z = s * (b * u - a)
        h, m = _below(z)
        value = value - np.sum(w * log_ndtr(z), axis=1)
        r_one = s * h
        g_b = g_b - np.sum(w * r_one * u, axis=1)
        g_a = g_a + np.sum(w * r_one, axis=1)
        k = w * h * m
        h_bb = h_bb + np.sum(k * u * u, axis=1)
        h_ba = h_ba - np.sum(k * u, axis=1)
        h_aa = h_aa + np.sum(k, axis=1)
    if units.low.size:
        w = units.n_two
        term, p_1, p_2, k_1, k_2, p_12 = _elementwise(rows, b, a)
        u_1 = np.where(rows.after, rows.low, 0.0)
        u_2 = rows.high
        value = value + term @ w
        low, high = -p_1, p_2
        g_b = g_b - (p_2 * u_2 - p_1 * u_1) @ w
        g_a = g_a + (p_2 - p_1) @ w
        long = np.where(rows.after, u_2 - u_1, 0.0)
        h_bb = h_bb + (k_1 * u_1**2 + k_2 * u_2**2 + p_12 * long**2) @ w
        h_ba = h_ba - (k_1 * u_1 + k_2 * u_2) @ w
        h_aa = h_aa + (k_1 + k_2) @ w
    H = np.stack([h_bb, h_ba, h_aa], axis=1)
    return _Look(value, np.stack([g_b, g_a], axis=1), H, r_one, low, high)


def _best(
    units: _Units, rows: _Rows, at: Array, small: float
) -> "tuple[Array, _Look]":
    """The best ``b`` and ``a`` at each offset, ``nan`` where Newton's steps
    do not end at one, and the last look."""
    if not units.one.size and not units.low.size:
        at = np.stack([rows.square**-0.5, np.zeros(len(at))], axis=1)
        return at, _look(units, rows, at)
    seen = _look(units, rows, at)
    size = 1e-12 * (rows.failures + np.abs(seen.value))
    done = np.zeros(len(at), dtype=bool)
    for _ in range(_STEPS):
        bb, ba, aa = seen.H.T
        g_b, g_a = seen.slope.T
        det = bb * aa - ba * ba
        move = np.stack([ba * g_a - aa * g_b, ba * g_b - bb * g_a], axis=1)
        move = move / det[:, None]
        down = -np.sum(move * seen.slope, axis=1)
        # (a point that is lost is moved no more: its slope is nan)
        lost = ~(np.isfinite(down) & (det > 0))
        at = np.where(lost[:, None], np.nan, at)
        move = np.where((lost | done)[:, None], 0.0, move)
        with np.errstate(all="ignore"):
            most = np.where(move[:, 0] < 0, -0.9 * at[:, 0] / move[:, 0], 1.0)
        share = np.minimum(1.0, most)
        for _ in range(_HALVINGS):
            there = at + share[:, None] * move
            after = _look(units, rows, there)
            worse = after.value > seen.value - 0.1 * share * down + size
            worse &= ~(lost | done)
            if not worse.any():
                break
            share = np.where(worse, 0.5 * share, share)
        else:
            there = np.where(worse[:, None], np.nan, there)
        at, seen = there, after
        done = done | lost | ~(down > small**2)
        if done.all():
            return at, seen
    return np.where(done[:, None], at, np.nan), seen


def _slope(
    units: _Units,
    v: Array,
    near: "Array | None" = None,
    small: float = _SMALL,
) -> _At:
    """The slope at the offsets ``v`` before the first failure
    (``docs/proofs/offsets_mixtures.rst``, "A LogNormal's peak"). Newton's
    steps start from ``near``, if it is given, and end at one that is
    ``small``."""
    rows = _rows(units, v)
    start = np.tile([1.0, 0.0], (len(v), 1)) if near is None else near
    at, seen = _best(units, rows, start, small)
    # The slopes in the mean add to 0, so what they all have in common, one
    # over the first failure's age, is taken out: far out that is nearly all
    b = at[:, 0] / rows.size

    def less(d: Array) -> Array:
        """``1 / age - 1 / v``, times ``v``; 0 for one before the offset."""
        age = v[:, None] + d
        return np.where(age > 0, -d / np.where(age > 0, age, 1.0), 0.0)

    z = b[:, None] * (rows.y - rows.middle[:, None]) - at[:, 1:]
    of_failed = less(units.failed)
    slope = (1.0 + of_failed) @ units.n_failed
    slope = slope + b * ((z * of_failed) @ units.n_failed)
    if units.one.size:
        w = rows.n_one * seen.one
        slope = slope - b * np.sum(w * less(units.one), axis=1)
    if units.low.size:
        slope = slope - b * (
            (seen.low * less(units.low) + seen.high * less(units.high))
            @ units.n_two
        )
    return _At(slope, at)


def _readings(units: _Units) -> Array:
    """The distances of the offsets read, from the furthest in to about where
    there is only the rise to the first failure left: that begins as far
    before it as e^-q of the range, ``q`` near the number of failures over
    that of those at the first (``docs/proofs/offsets_mixtures.rst``,
    Theorem 10)."""
    ages = np.concatenate([units.failed, units.one, units.low, units.high])
    last = _FURTHEST * units.range
    first = float(np.sum(units.n_failed[units.failed == 0]))
    rise = 1.5 * float(np.sum(units.n_failed)) / first
    near = min(
        _NEAREST * float(np.min(ages[ages > 0])),
        units.range * float(np.exp(-max(rise, 1.0))),
    )
    near = max(near, _LEAST * units.range)
    # (closer than ``close`` an offset is on the first failure: there it only
    # has to be seen that there is a peak)
    middle = min(max(near, units.close), last)
    tens = np.log10(last / middle)
    v = np.geomspace(last, middle, int(np.ceil(_READINGS * tens)) + 1)
    if near < middle:
        more = int(np.ceil(_COARSE * np.log10(middle / near))) + 1
        v = np.concatenate([v, np.geomspace(middle, near, more)[1:]])
    return v


def _dips(slope: Array) -> list:
    """Where a slope comes nearer to 0 than on either side, without another
    sign, and a parabola through the three goes on to less than half of it:
    between the readings it can pass 0 twice."""
    s = np.sign(slope[1:-1])
    size, one, other = s * slope[1:-1], s * slope[:-2], s * slope[2:]
    turn = (other - one) ** 2 / (8.0 * (one + other - 2.0 * size))
    low = (size <= np.minimum(one, other)) & (turn >= 0.5 * size)
    return (np.flatnonzero((s != 0) & low) + 1).tolist()


def _into(units: _Units, log_v: Array, slope: Array, best: Array) -> tuple:
    """A closer reading of a dip, three readings with the lowest in the
    middle, until the slope passes 0 or the dip is seen to end short of it."""
    for _ in range(_ZOOMS):
        t = np.linspace(log_v[0], log_v[2], 9)
        near = np.tile(best[1], (9, 1))
        found = _slope(units, np.exp(t), near, _ROUGH)
        sign = np.sign(slope[1])
        size = sign * found.slope
        if np.any(size < 0) or not np.all(np.isfinite(size)):
            return t, found.slope, found.best
        i = min(max(int(np.argmin(size)), 1), 7)
        part = slice(i - 1, i + 2)
        if size[i] > 0.5 * np.max(size[part]) and size[i] > 0.9 * abs(
            slope[1]
        ):
            break
        log_v, slope, best = t[part], found.slope[part], found.best[part]
    return log_v, slope, best


def _thinned(units: _Units) -> _Units:
    """The failures, and some of the others, for their number."""
    every = (units.one.size + units.low.size) // _SOME
    return units._replace(
        one=units.one[::every],
        sign=units.sign[::every],
        n_one=units.n_one[::every] * every,
        low=units.low[::every],
        high=units.high[::every],
        n_two=units.n_two[::every] * every,
    )


def _read(units: _Units) -> "list[tuple[Array, Array, Array]]":
    """The slopes at stretches of offsets, by the logs of their distances
    from the first failure, and the best ``b`` and ``a`` there."""
    v = _readings(units)
    near = np.tile([1.0, 0.0], (len(v), 1))
    place = np.arange(len(v))

    def at(units: _Units, v: Array, near: Array) -> "tuple[Array, Array]":
        rows = units.failed.size + units.one.size + 2 * units.low.size
        each = max(int(_AT_ONCE // rows), 1)
        found = [
            _slope(units, v[i : i + each], near[i : i + each], _ROUGH)
            for i in range(0, len(v), each)
        ]
        slope = np.concatenate([one.slope for one in found])
        return slope, np.concatenate([one.best for one in found])

    if units.one.size + units.low.size >= _MANY:
        slope, told = at(_thinned(units), v, near)
        near = np.where(np.isfinite(told), told, near)
        read = np.arange(len(v)) % _EACH == 0
        read[-1] = True
        signs = np.sign(slope)
        for i in [*np.flatnonzero(signs[1:] != signs[:-1]), *_dips(slope)]:
            read[max(i - 1, 0) : i + 3] = True
        v, near = v[read], near[read]
        place = np.flatnonzero(read)
    slope, best = at(units, v, near)
    log_v = np.log(v)
    out = [(log_v, slope, best)]
    for i in _dips(slope):
        if place[i + 1] - place[i - 1] > 2:
            # (there were readings of some units in between, without one)
            continue
        part = slice(i - 1, i + 2)
        out.append(_into(units, log_v[part], slope[part], best[part]))
    return out


def _peaks(units: _Units) -> "list[float]":
    """The distance of the offset from the first failure at each peak
    seen."""
    out = []
    for log_v, slope, best in _read(units):
        for i in np.flatnonzero((slope[:-1] > 0) & (slope[1:] <= 0)):
            start = best[i : i + 1]

            def of(t: float) -> float:
                nonlocal start
                found = _slope(units, np.exp(np.array([t])), start)
                if np.all(np.isfinite(found.best)):
                    start = found.best
                return float(found.slope[0])

            try:
                at = brentq(of, log_v[i], log_v[i + 1], xtol=1e-13, rtol=1e-14)
            except (ValueError, RuntimeError):
                continue
            out.append(float(np.exp(at)))
    return out


def solve_offset(dist: Any, data: Any) -> "Solved | None":
    """The highest peak seen of the likelihood of ``dist``, the package's own
    LogNormal, with an offset on ``data``, a ``SurpyvalData``: the offset, the
    mean and the spread; the covariance of the last two with the offset held;
    and the log-likelihood. ``None`` for other laws and other data, where no
    peak is seen, and where the highest is on the first failure. (Its ``gap``
    is from the best at that offset.)

    Examples
    --------
    >>> from surpyval import LogNormal, SurpyvalData
    >>> from surpyval.univariate.parametric.fitters.direct_offset import (
    ...     solve_offset,
    ... )
    >>> data = SurpyvalData([12, 15, 17, 18, 20, 21, 22, 25, 26, 30, 45])
    >>> solve_offset(LogNormal, data).params.round(3).tolist()
    [6.902, 2.636, 0.514]
    """
    if searched_for(data) or estimates_only_active():
        # (a bootstrap's refit is searched for from the fit: many samples
        # have no peak, and what is then used is where the search stops)
        return None
    units = _units(dist, data)
    if units is None:
        return None
    best, at = None, 0.0
    with np.errstate(all="ignore"):
        for v in _peaks(units):
            found = _with_offset(units, v)
            if found is None:
                continue
            if best is None or found.log_likelihood > best.log_likelihood:
                best, at = found, v
        # (one on the first failure is what a search calls running onto it)
        if best is None or at <= units.close:
            return None
        # As the offset leaves the ages in floating point
        return _with_offset(units, units.first - (units.first - at))


def _with_offset(units: _Units, v: float) -> "Solved | None":
    """The best mean and spread at an offset ``v`` before the first
    failure."""
    gamma = units.first - v
    at = np.array([v])
    y, _ = _logs(units.failed, at)
    one, there = _logs(units.one, at)
    low, after = _logs(units.low, at)
    high, _ = _logs(units.high, at)
    there, after = there[0], after[0]
    codes = np.where(units.sign > 0, -1, 1)[there]
    found = best_normal(
        np.concatenate([y[0], one[0][there], np.where(after, low, high)[0]]),
        np.concatenate(
            [np.zeros(y.shape[1], int), codes, np.where(after, 2, -1)]
        ),
        np.concatenate([units.n_failed, units.n_one[there], units.n_two]),
        np.concatenate(
            [
                np.zeros(y.shape[1] + int(there.sum())),
                np.where(after, (high - low)[0], 0.0),
            ]
        ),
    )
    if found is None:
        return None
    # (the density of an age, and not of its log)
    logs = float(units.n_failed @ (y[0] + np.log(v)))
    mu, sigma = found.params
    params = np.array([gamma, mu + np.log(v), sigma])
    level = found.log_likelihood - logs
    if not (np.all(np.isfinite(params)) and np.isfinite(level)):
        return None
    return Solved(params, found.covariance, level, found.gap, found.looks)
