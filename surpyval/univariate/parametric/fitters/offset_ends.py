r"""The offsets next to the first failure, of a Weibull: what is known of all
of them at once (:mod:`.offset_profile`, which has the cells before them).

Next to an exact first failure the best shape falls to 0. :func:`shapes_below`
shows that it is below a given one at every offset within ``v`` of it: at that
shape the log-likelihood falls with the shape, whatever the offset there, for
the best scale. As it has one peak at most at an offset, the best shape is
lower.

Where the best shape is below 1 a likelihood of units that were there from the
start rises with the offset, but for those that failed by some age and are not
known to have lived to the first failure: the chance of a failure, and that of
a range, rises as the time from the offset falls, since the density falls. So
with ``n1`` failures at the first age the slope of the profile in the offset is
at least ``n1 (1 - b) / v`` less ``b`` times the sum of ``n / d`` over those
others, ``d`` the time to their age, for a shape of ``b`` at most
(:func:`rises_to_the_first`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.enclosures import Iv, choose, iv_exp, iv_log

from . import offset_pairs as _pairs

_Array = npt.NDArray

#: What a shape next to an exact first failure is shown to be below
_LOW = 0.75


def _hull(a: Iv, b: Iv) -> Iv:
    return Iv(np.minimum(a.lo, b.lo), np.maximum(a.hi, b.hi))


class _Next:
    """The rows at the offsets from 0 to ``exp(-q)`` before the first failure,
    for a shape ``b``. The time ``w`` from the offset to each age is kept as
    its log, minus infinity for an age that the offset is past."""

    def __init__(self, rows: Any, q: float, b: float) -> None:
        self.rows, self.q, self.b = rows, q, b
        self.w = self._logs(rows.d)
        pairs = rows.pairs
        if pairs is not None:
            self.first = self._logs(pairs.low)
            self.last = self._logs(pairs.high)

    def _logs(self, d: Iv) -> Iv:
        far = d + iv_exp(Iv(-self.q))
        most = np.where(d.hi == 0, -self.q, iv_log(far.clip(low=0.0)).hi)
        return Iv(iv_log(d.clip(low=0.0)).lo, most)

    def _hazard(self, a: Iv, log: Iv) -> Iv:
        """``e^a w^b``"""
        return iv_exp(a + self.b * log).clip(low=0.0)

    def _with_log(self, a: Iv, log: Iv) -> Iv:
        """``e^a w^b log w``, which falls from 0 at 0 to its least at ``log w
        = -1 / b`` and rises from there."""

        def at(x: _Array) -> Iv:
            some = x > -np.inf
            x_ = Iv(np.where(some, x, 0.0))
            return choose(some, iv_exp(self.b * x_) * x_, Iv(0.0))

        out = _hull(at(log.lo), at(log.hi))
        turn = -1.0 / Iv(self.b)
        across = (log.lo <= turn.hi) & (log.hi >= turn.lo)
        least = (turn / Iv(np.e * (1 - 1e-15))).lo
        out = Iv(np.where(across, np.minimum(out.lo, least), out.lo), out.hi)
        return iv_exp(a) * out

    def _pair(self, a: Iv) -> "tuple[Iv, Iv]":
        """Of the pairs: the cumulative hazard at the earlier age and that
        between the two."""
        gap, b = self.rows.pairs.gap, self.b
        u, v = self._hazard(a, self.first), self._hazard(a, self.last)
        between = (v - u).clip(low=0.0)
        # (it is b e^a times the integral of w^(b - 1): between the time
        # between the ages times that at the later and at the earlier one)
        ends = _hull(
            gap * b * iv_exp(a + (b - 1.0) * self.last),
            gap * b * iv_exp(a + (b - 1.0) * self.first),
        )
        # (that is of ages neither of which the offset is past)
        whole = self.rows.pairs.low.lo >= 0
        return u, Iv(
            np.where(whole, np.maximum(between.lo, ends.lo), between.lo),
            np.where(whole, np.fmin(between.hi, ends.hi), between.hi),
        )

    def in_a(self, a: float) -> Iv:
        """The slope of the log-likelihood in ``a``."""
        rows, a_ = self.rows, Iv(a)
        W = self._hazard(a_, self.w)
        by = _pairs.small_hazard(W)
        kinds = [rows.kind == 0, rows.kind == 1]
        each = choose(kinds[0], 1.0 - W, choose(kinds[1], -W, by))
        out = (each * rows.n).sum()
        if rows.pairs is not None:
            u, D = self._pair(a_)
            out = out + ((_pairs.small_hazard(D) - u) * rows.pairs.n).sum()
        return out

    def in_b(self, a: Iv) -> Iv:
        """That in the shape."""
        rows, b = self.rows, self.b
        W, WL = self._hazard(a, self.w), self._with_log(a, self.w)
        L, zero = self.w, Iv(0.0)
        failed, running = rows.kind == 0, rows.kind == 1
        by = ~(failed | running)
        # (a failure's log is minus infinity where the offset is on it)
        out = ((choose(failed, L, zero) - choose(by, zero, WL)) * rows.n).sum()
        out = out + rows.failures / b
        # (p(W) log w of a unit found failed)
        L_ = Iv(np.maximum(L.lo, -1e300), np.maximum(L.hi, -1e300))
        late = choose(by, L_, zero) * _pairs.small_hazard(W)
        out = out + (choose(by, late, zero) * rows.n).sum()
        if rows.pairs is not None:
            pairs = rows.pairs
            u, D = self._pair(a)
            y = self.last
            p, P = _pairs.small_hazard(D), _pairs.large_hazard(D)
            # w (y2 - y1) and that times k P of the later age, by way of both
            # ways to write it
            spare = (u * y - self._with_log(a, self.first)).clip(low=0.0)
            over = P * D.inverse()
            one = over * spare
            way = b * (y - self.first)
            other = _pairs.small_hazard(way.clip(low=0.0)) * P / b
            both = Iv(np.fmax(one.lo, other.lo), np.fmin(one.hi, other.hi))
            both = choose(self.first.hi > -np.inf, both, Iv(0.0))
            out = out + ((y * (p - u) + both) * pairs.n).sum()
        return out

    def best(self, where: float) -> float:
        """The best ``a`` for the offset ``where``, as a number."""
        rows, b = self.rows, self.b
        n = rows.n.mid
        w = np.maximum(rows.d.mid + where, 0.0) ** b
        exact, running = rows.kind == 0, rows.kind == 1
        R, by = float(np.sum(n[exact])), ~(exact | running)
        pairs = rows.pairs
        if pairs is not None:
            m = pairs.n.mid
            u_ = np.maximum(pairs.low.mid + where, 0.0) ** b
            v_ = np.maximum(pairs.high.mid + where, 0.0) ** b

        def small(D: _Array) -> _Array:
            tiny = D < 1e-8
            d = np.where(tiny, 1.0, np.minimum(D, 700.0))
            return np.where(tiny, 1.0, d / np.expm1(d))

        def slope(a: float) -> float:
            W = np.exp(a) * w
            out = R - W[~by] @ n[~by] + small(W[by]) @ n[by]
            if pairs is not None:
                u, v = np.exp(a) * u_, np.exp(a) * v_
                out += (small(v - u) - u) @ m
            return float(out)

        low, high = -1.0, 1.0
        while slope(low) < 0 and low > -300:
            low *= 2
        while slope(high) > 0 and high < 300:
            high *= 2
        for _ in range(60):
            a = 0.5 * (low + high)
            low, high = (a, high) if slope(a) > 0 else (low, a)
        return 0.5 * (low + high)


def shapes_below(rows: Any, q: float, b: float) -> bool:
    """Whether the best shape is below ``b`` at every offset within
    ``exp(-q)`` before the first failure (in the rows' unit)."""
    v = float(np.exp(-q))
    with np.errstate(all="ignore"):
        near = _Next(rows, q, b)
        ends = [near.best(where) for where in (0.0, 0.5 * v, v)]
        room = max(0.02, max(ends) - min(ends))
        low, high = min(ends) - room, max(ends) + room
        if not (near.in_a(low).lo > 0 and near.in_a(high).hi < 0):
            return False
        return bool(near.in_b(Iv(low, high)).hi < 0)


def falls_to_the_first(rows: Any, q: float) -> bool:
    """Whether the profile falls all the way to the first age by which a unit
    was found failed, from the offset ``exp(-q)`` before it, where no unit is
    known to have failed at that age or before it (Theorem 10b)."""
    d, n, k = rows.d, rows.n, rows.kind
    low, high, m, some = _no_pairs(rows)
    V = iv_exp(Iv(-q))
    # (the offset is past every earlier age)
    if q < 1.0 or np.any((d.hi < 0) & (-d.hi < V.hi)):
        return False
    if np.any((low.hi < 0) & (-low.hi < V.hi)):
        # (the start of an interval that ends at the first age is one too)
        return False
    failed, after = k == 0, d.lo > 0
    inside, at_0 = some & (low.lo > 0), some & (low.hi == 0) & (low.lo == 0)
    apart = inside | at_0
    zero, one = Iv(0.0), Iv(1.0)

    def total(which: _Array, v: Iv, count: Iv) -> Iv:
        return (choose(which, v, zero) * count).sum()

    def size(x: Iv, which: _Array) -> Iv:
        """The most that the log of a later age is, either way."""
        most = iv_log(choose(which, x, one)).size
        # (the latest age is the unit, but for rounding)
        far = Iv(np.maximum(choose(which, x, one).hi, 1.0))
        return Iv(np.maximum(most, iv_log(far + V).hi))

    y, y_ = size(d, after), size(high, some)
    by = (k == -1) & after
    known = total(k != 1, one, n) + m.sum()
    logs = total((failed | by) & after, y, n) + total(some, y_, m)
    most = max(
        float(np.max(np.where(after, y.hi, 0.0), initial=0.0)),
        float(np.max(np.where(some, y_.hi, 0.0), initial=0.0)),
    )
    logs = logs + known * most
    free = total(failed, one, n) + total(inside, one, m)
    # The shape that the best one is shown to be below
    b = min(float((0.5 * free / logs).lo), 0.9)
    if not b > 0 or not shapes_below(rows, q, b):
        return False
    # The most that the cumulative hazard is at an age, from what those that
    # were seen running have together
    at = np.r_[d.lo[after & (k != -1)], low.lo[inside]]
    count = np.r_[n.lo[after & (k != -1)], m.lo[inside]]
    last = float(max(np.max(d.hi, initial=0.0), np.max(high.hi, initial=0.0)))
    ahead = Iv(np.array([np.sum(count[at >= a]) * (1 - 1e-12) for a in at]))
    grown = iv_exp(b * iv_log((Iv(last) / Iv(at)).clip(low=1.0)))
    h = Iv(float(np.min((known / ahead * grown).hi)))
    # What the intervals leave of their count, and lose
    way = b * iv_log(choose(inside, high, one) / choose(inside, low, one))
    got = total(failed, one, n)
    got = got + total(inside, (1.0 - 0.5 * way).clip(low=0.0), m)
    if np.any(at_0):
        room = Iv(q) - choose(at_0, y_, zero)
        if np.any(room.lo <= 0):
            return False
        got = got - total(at_0, (1.0 + h) * y_ / room, m)
    least = min(
        float(np.min(np.where(after, d.lo, np.inf), initial=np.inf)),
        float(np.min(np.where(apart, high.lo, np.inf), initial=np.inf)),
    )
    near = total(failed, choose(failed, one / choose(failed, d, one), zero), n)
    near = near + b * known / least
    lost = choose(inside, (1.0 + h) / choose(inside, low, one), zero)
    near = near + total(inside, lost, m)
    return bool((got - b * logs - V * q * near).lo > 0)


def _no_pairs(rows: Any) -> "tuple[Iv, Iv, Iv, _Array]":
    """The ages of the pairs, their counts, and which end after the first
    age; one of none where there are none."""
    pairs = rows.pairs
    if pairs is None:
        nothing = Iv(np.zeros(1))
        return nothing, nothing, nothing, np.zeros(1, bool)
    return pairs.low, pairs.high, pairs.n, pairs.high.lo > 0


def rises_to_the_first(rows: Any, q: float) -> bool:
    """Whether the profile rises all the way to an exact first failure from
    the offset ``exp(-q)`` before it."""
    by, at_0 = rows.kind == -1, rows.d.hi == 0
    first = rows.n[at_0 & (rows.kind == 0)].sum()
    # Those found failed by that same age, and by a later one
    same = [rows.n[by & at_0].sum()]
    lost = [(rows.n / rows.d)[by & ~at_0].sum()]
    pairs = rows.pairs
    if pairs is not None:
        at_0 = pairs.high.hi == 0
        same.append(pairs.n[at_0].sum())
        over = (pairs.low.lo < 0) & ~at_0
        lost.append((pairs.n / pairs.high)[over].sum())
    beside, against = sum(same, Iv(0.0)), sum(lost, Iv(0.0))
    b = float((_LOW * first / (first + beside)).lo)
    if not shapes_below(rows, q, b):
        return False
    left = first * (1.0 - Iv(b)) - beside * b
    return bool((left - iv_exp(Iv(-q)) * (against * b)).lo > 0)
