"""How far the log-likelihood of a Clayton, Gumbel, Frank or Joe copula of
several series can curve up over a cell of its parameter.

As :mod:`_curvature`, whose formulas for two series these are when there are
two. A *term* is the likelihood of a row with ``k`` series observed, at
``u_1, ..., u_k``, and others known to be at most some value. With ``psi``
the generator and ``T`` the sum of ``psi^-1`` over all ``n`` of them it is

    |psi^(k)(T)| * prod_observed |d psi^-1(u_j) / du_j| .

A series that is right censored, or known to an interval, is a difference of
two terms, so that every other row, and the mass of every truncation window,
is a signed sum of terms (:meth:`CellsND.signed`).

*The derivatives of the generators.* Each is written with a polynomial that
has no negative coefficient in its arguments, which are not negative either.
So the polynomial and all its partial derivatives rise in each argument, and
their ranges over a cell are their values at its ends:

- Gumbel, ``A = T^(1/theta)``: ``theta^k T^k |psi^(k)(T)| = e^-A A r_k(A,
  theta - 1)``. From one ``k`` to the next, the coefficient of ``A^j`` in ``A
  r_k`` becomes ``(k theta - j)`` times itself and that of ``A^(j - 1)``, and
  ``k theta - j = k (theta - 1) + (k - j)``.
- Joe, ``s = 1 - e^-T``: ``theta^k |psi^(k)(T)| = (1 - s) s^(1/theta - k)
  N_k``, with ``N_k`` the sum over ``j`` of ``b_kj theta^(k - j) (1 - s)^(j -
  1) s^(k - j)``, where ``b_(k+1) j = j b_kj + ((j - 1) theta - 1) b_k(j-1)``,
  and ``(j - 1) theta - 1 = (j - 1)(theta - 1) + (j - 2)``.
- Frank, ``p = (1 - e^-theta) e^-T``: ``theta |psi^(k)(T)| = p E_(k-1)(p) /
  (1 - p)^k``, ``E`` the Eulerian polynomials.
- Clayton: ``|psi^(k)(T)| = prod_(i<k) (1 + i theta) (1 + theta T)^(-1/theta -
  k)``, with no polynomial left.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.intervals import (
    Interval,
    Jet,
    exp,
    inverse,
    log,
    log1p,
    reciprocal,
    square,
    widened,
)

from ._curvature import (
    _discount,
    _log_chance,
    _log_one_less,
    _mean_exp,
    _mean_reciprocal,
    _neglog,
)

#: What the value of a polynomial with no negative coefficient can be off by,
#: as a share: a few dozen terms, each a few products.
_POLYNOMIAL = 1e-13

Terms = dict[tuple[int, ...], int]


# -- polynomials with no negative coefficient --------------------------------
def _add(p: Terms, q: Terms) -> Terms:
    out = dict(p)
    for e, c in q.items():
        out[e] = out.get(e, 0) + c
    return out


def _times(p: Terms, q: Terms) -> Terms:
    out: Terms = {}
    for e, c in p.items():
        for f, d in q.items():
            at = tuple(a + b for a, b in zip(e, f))
            out[at] = out.get(at, 0) + c * d
    return {e: c for e, c in out.items() if c}


def _slope(p: Terms, i: int) -> Terms:
    out: Terms = {}
    for e, c in p.items():
        if e[i]:
            at = tuple(a - (j == i) for j, a in enumerate(e))
            out[at] = c * e[i]
    return out


@functools.lru_cache(maxsize=None)
def gumbel_polynomial(k: int) -> Terms:
    """``r_k`` in ``(A, theta - 1)``."""
    rows: dict[int, Terms] = {1: {(0, 0): 1}}
    for n in range(1, k):
        new: dict[int, Terms] = {}
        for j, p in rows.items():
            new[j] = _add(
                new.get(j, {}), _times(p, {(0, 1): n, (0, 0): n - j})
            )
            new[j + 1] = _add(new.get(j + 1, {}), p)
        rows = new
    out: Terms = {}
    for j, p in rows.items():
        out = _add(out, _times(p, {(j - 1, 0): 1}))
    return out


@functools.lru_cache(maxsize=None)
def joe_polynomial(k: int) -> Terms:
    """``N_k`` in ``(theta - 1, s, 1 - s)``."""
    rows: dict[int, Terms] = {1: {(0, 0, 0): 1}}
    for _ in range(1, k):
        new: dict[int, Terms] = {}
        for j, p in rows.items():
            new[j] = _add(new.get(j, {}), _times(p, {(0, 0, 0): j}))
            step: Terms = {(1, 0, 0): j, (0, 0, 0): j - 1}
            new[j + 1] = _add(new.get(j + 1, {}), _times(p, step))
        rows = new
    out: Terms = {}
    for j, p in rows.items():
        p = _times(p, {(0, k - j, j - 1): 1})
        for _ in range(k - j):
            p = _times(p, {(0, 0, 0): 1, (1, 0, 0): 1})
        out = _add(out, p)
    return out


@functools.lru_cache(maxsize=None)
def eulerian_polynomial(m: int) -> Terms:
    """``E_m``: 1, 1, 1 + p, 1 + 4p + p^2, ..."""
    c = [1]
    for n in range(2, m + 1):
        c = [
            (j + 1) * (c[j] if j < len(c) else 0)
            + (n - j) * (c[j - 1] if j else 0)
            for j in range(n)
        ]
    return {(j,): a for j, a in enumerate(c)}


def _values(p: Terms, x: Sequence[Any]) -> Any:
    """``p`` at ``x``, by Horner's rule in the last argument."""
    if not p:
        return 0.0
    if len(x) == 1:
        top = max(e[0] for e in p)
        out = np.zeros_like(x[0])
        for j in range(top, -1, -1):
            out = out * x[0] + float(p.get((j,), 0))
        return out
    by: dict[int, Terms] = {}
    for e, c in p.items():
        by.setdefault(e[-1], {})[e[:-1]] = c
    out = 0.0
    for j in range(max(by), -1, -1):
        out = out * x[-1]
        if j in by:
            out = out + _values(by[j], x[:-1])
    return out


def _range(p: Terms, x: Sequence[Interval]) -> Interval:
    if not p:
        return Interval(np.zeros(1))
    lo, hi = (_values(p, [getattr(a, end) for a in x]) for end in ("lo", "hi"))
    return widened(np.atleast_1d(lo), np.atleast_1d(hi), _POLYNOMIAL)


def _not_negative(a: Interval) -> Interval:
    return Interval(np.maximum(a.lo, 0.0), np.maximum(a.hi, 0.0))


def _polynomial(p: Terms, x: Sequence[Jet]) -> Jet:
    """The jet of ``p`` at arguments that are not negative."""
    at = [_not_negative(a.v) for a in x]
    v = _range(p, at)
    d: Interval | None = None
    dd: Interval | None = None
    for i, a in enumerate(x):
        if a.d is None:
            continue
        pi = _slope(p, i)
        g = _range(pi, at)
        d = g * a.d if d is None else d + g * a.d
        if a.dd is not None:
            dd = g * a.dd if dd is None else dd + g * a.dd
        for j in range(i, len(x)):
            other = x[j].d
            pij = _slope(pi, j)
            if other is None or not pij:
                continue
            both = square(a.d) if i == j else a.d * other * 2.0
            more = _range(pij, at) * both
            dd = more if dd is None else dd + more
    return Jet(v, d, dd)


# -- the families -------------------------------------------------------------
Point = tuple[Interval, Interval]
Part = tuple[Point, Point | None]


def _total(jets: Sequence[Jet]) -> Jet:
    return functools.reduce(lambda a, b: a + b, jets)


def _by_middle(points: Sequence[Interval], down: bool) -> list[Interval]:
    """The ranges in the order, row by row, of their middles: any order is
    right, and this one makes the terms small."""
    lo = np.stack([p.lo for p in points])
    hi = np.stack([p.hi for p in points])
    middle = lo + hi
    at = np.argsort(-middle if down else middle, axis=0, kind="stable")
    lo = np.take_along_axis(lo, at, axis=0)
    hi = np.take_along_axis(hi, at, axis=0)
    return [Interval(a, b) for a, b in zip(lo, hi)]


#: A share, anywhere from 0 to 1, of what a censored series adds to ``T``
_SHARE = Jet(Interval(np.zeros(1), np.ones(1)))


class CellsND:
    """A family over cells of its parameter, from ``lo`` to ``hi`` (columns:
    one row per cell). A point is the range of ``u`` and that of ``1 - u``,
    each with one column per row."""

    SWITCH: float | None = None

    def __init__(self, lo: Any, hi: Any) -> None:
        self.lo, self.hi = lo, hi
        self.near = self.SWITCH is not None and lo.min() < self.SWITCH
        self.t = Jet(Interval(lo, hi), Interval(np.ones_like(lo)))

    def term(
        self, seen: list[Point], below: list[Point], parts: list[Part] = []
    ) -> Jet | None:
        """The log of the likelihood of rows observed at ``seen`` and at
        most ``below`` in others; ``None`` where it does not depend on the
        parameter (one series or none).

        With ``parts``, series known to be above the first point of each and,
        unless it is ``None``, not above the second: the log of what the
        likelihood is the integral of, over the share ``z`` from 0 to 1 of
        each one's ``psi^-1``, wherever in that range ``z`` is; ``None`` where
        no other series is left."""
        count = len(seen) + len(below)
        ends = [q for _, q in parts if q is not None]
        if count + len(parts) < 2 or count + len(ends) == 0:
            return None
        return self._term(seen, [*below, *ends], parts)

    def _term(
        self, seen: list[Point], below: list[Point], parts: list[Part]
    ) -> Jet:
        raise NotImplementedError

    def _one_less(self, x: Interval) -> Jet:
        """``log(1 - e^(-theta x))``."""
        return _log_one_less(self.lo, self.hi, x)


def _both(a: Jet, b: Jet) -> Jet:
    """Two forms of one function: the narrower range of each."""

    def narrow(p: Interval | None, q: Interval | None) -> Interval:
        zero = Interval(np.zeros(1))
        p, q = p or zero, q or zero
        return Interval(np.fmax(p.lo, q.lo), np.fmin(p.hi, q.hi))

    return Jet(narrow(a.v, b.v), narrow(a.d, b.d), narrow(a.dd, b.dd))


class ClaytonND(CellsND):
    """With ``a_j = -log u_j``, ``a_0`` the largest and ``q = log(1 +
    sum_(j>0) e^(-theta (a_0 - a_j)) (1 - e^(-theta a_j)))``, the log of a term
    is

        sum_(i<k) log(1 + i theta) + sum_seen (a_j - theta (a_0 - a_j))
            - a_0 - (k + 1/theta) q

    and near ``theta = 0``, with ``R = log(1 + theta T)/theta``, ``sum_(i<k)
    log(1 + i theta) + (1 + theta) sum_seen a_j - (k theta + 1) R``. A part
    from ``a`` down to ``a - g`` adds ``e^(theta a) (1 - e^(-theta g)) /
    theta`` to ``T``."""

    SWITCH = 1.0

    def _term(
        self, seen: list[Point], below: list[Point], parts: list[Part]
    ) -> Jet:
        t, k = self.t, len(seen)
        order = k + len(parts)
        a = [_neglog(p[0]) for p in seen]
        every = _by_middle([*a, *(_neglog(p[0]) for p in below)], True)
        cut = [_neglog(p[0]) for p, _ in parts]
        gaps = [_ratio_of_logs(p, q) for p, q in parts]
        rise = [log(t * float(i) + 1.0) for i in range(1, order)]
        first = every[0]
        logs = [self._one_less(g) - t * (first - s) for s, g in zip(cut, gaps)]
        terms = [exp(self._one_less(s) - t * (first - s)) for s in every[1:]]
        terms += [_SHARE * exp(f) for f in logs]
        q = log1p(_total(terms))
        out = -Jet(first) - q * float(order) - inverse(t) * q
        out = _total([out, *rise, *(Jet(s) - t * (first - s) for s in a)])
        if parts:
            out = _total([out, *logs, log(t) * -float(len(parts))])
        if not self.near:
            return out
        lo, hi = -self.hi, -self.lo

        def grown(x: Interval) -> Jet:
            """``(e^(theta x) - 1)/theta``, a discount at ``-theta``."""
            f = _discount(lo, hi, x)
            assert f.d is not None
            return Jet(f.v, -f.d, f.dd)

        # A part's: e^(theta (a - g)) times that of g
        pieces = [
            _log_discount(self, g) + t * Jet(s) for s, g in zip(cut, gaps)
        ]
        S = _total(
            [*(grown(p) for p in every), *(_SHARE * exp(f) for f in pieces)]
        )
        R = S * _mean_reciprocal(-(t * S))
        other = -((t * float(order) + 1.0) * R)
        other = _total([other, *rise, *pieces])
        if k:
            seen_a = functools.reduce(lambda p, q: p + q, a)
            other = other + (t + 1.0) * Jet(seen_a)
        return _both(out, other)


class GumbelND(CellsND):
    """With ``x_j = -log u_j``, ``X_j`` its log, ``X_0`` the largest, ``W =
    log(1 + sum_(j>0) e^(-theta (X_0 - X_j)))`` and ``A = e^(X_0 +
    W/theta)``, the log of a term is

        -A + sum_seen (x_j - (theta - 1)(X_0 - X_j)) - (k - 1) X_0
            - (k - 1/theta) W + log r_k(A, theta - 1)

    and ``-A`` with none observed. A part from ``X`` down to ``X - g`` adds
    ``e^(theta X) (1 - e^(-theta g))`` to ``T``."""

    def _term(
        self, seen: list[Point], below: list[Point], parts: list[Part]
    ) -> Jet:
        t, k = self.t, len(seen)
        order = k + len(parts)
        x = [_neglog(p[0]) for p in seen]
        X = [_log(p) for p in x]
        every = _by_middle([*X, *(_log(_neglog(p[0])) for p in below)], True)
        first = every[0]
        logs = []
        for p, q in parts:
            cut = _log(_neglog(p[0]))
            f = -(t * (first - cut))
            if q is not None:
                f = f + self._one_less(_log_ratio(p, q))
            logs.append(f)
        terms = [exp(-(t * (first - s))) for s in every[1:]]
        terms += [_SHARE * exp(f) for f in logs]
        W = log1p(_total(terms))
        w = inverse(t) * W
        A = exp(Jet(first) + w)
        if not order:
            return -A
        less = t + -1.0
        own = [Jet(p) - less * (first - s) for p, s in zip(x, X)]
        out = _total([w - A - W * float(order), *own, *logs])
        if parts:
            out = out + log(t) * -float(len(parts))
        # (the powers of e^(X_0): theta of them for each part)
        out = out - Jet(first * float(k)) + Jet(first)
        if order > 1:
            out = out + log(_polynomial(gumbel_polynomial(order), [A, less]))
        return out


class JoeND(CellsND):
    """With ``x_j = -log(1 - u_j)``, ``x_0`` the smallest, and ``S = 1 +
    sum_(j>0) e^(-theta (x_j - x_0)) prod_(i<j) (1 - e^(-theta x_i))``, so that
    ``s = 1 - e^-T = S e^(-theta x_0)``, the log of a term is

        (k - 1) x_0 - (theta - 1) sum_seen (x_j - x_0) - (k - 1/theta) log S
            + sum_below log(1 - e^(-theta x_j)) + log N_k(theta - 1, s, 1 - s)

    and ``log(1 - s^(1/theta))`` with none observed. A part adds ``-log(1 -
    w)`` to ``T``, where ``w = e^(-theta x) (1 - e^(-theta g)) / (1 -
    e^(-theta (x + g)))`` for one from ``x`` up to ``x + g``."""

    def _term(
        self, seen: list[Point], below: list[Point], parts: list[Part]
    ) -> Jet:
        t, k = self.t, len(seen)
        order = k + len(parts)
        x = [_neglog(p[1]) for p in seen]
        y = [_neglog(p[1]) for p in below]
        every = _by_middle([*x, *y], False)
        first = every[0]
        terms, before = [], self._one_less(first)
        for s in every[1:]:
            terms.append(exp(before - t * (s - first)))
            before = before + self._one_less(s)
        logs = []
        for p, q in parts:
            f = -(t * _neglog(p[1]))
            if q is not None:
                gap = _ratio_of_logs((q[1], q[0]), (p[1], p[0]))
                f = f + self._one_less(gap) - self._one_less(_neglog(q[1]))
            f = f + log(_mean_reciprocal(_at_most_1(exp(f))))
            logs.append(f)
            moved = _SHARE * exp(f)
            # e^(theta x_0) (1 - e^(-z s)), beside the others
            terms.append(
                _SHARE * exp(before + f + t * first) * _mean_exp(-moved)
            )
            before = before - moved
        L = log1p(_total(terms))
        r = inverse(t)
        if not order:
            # 1 - s^(1/theta) = 1 - e^-m, log m = log(-log(1 - p)) - log theta
            p1 = exp(before)
            whole = _complement_jet(r * L - Jet(first))
            small = before + log(_mean_reciprocal(p1)) - log(t)
            return _both(whole, _log_chance(small))
        less = t + -1.0
        out = -((-r + float(order)) * L)
        out = _total([out, *(self._one_less(s) for s in y)])
        out = _total([out, *(-(less * (s - first)) for s in x)])
        out = out + Jet(first * float(k)) - Jet(first)
        if parts:
            down = [-(_SHARE * exp(f)) for f in logs]
            up = [f + t * first for f in logs]
            out = _total([out, *up, *down, log(t) * -float(len(parts))])
        if order > 1:
            share = _at_most_1(exp(L - t * first))
            # (one less s is e^-T, whose range is its own)
            N = _polynomial_of_a_share(
                joe_polynomial(order), less, share, exp(before).v
            )
            out = out + log(N)
        return out


def _at_most_1(f: Jet) -> Jet:
    return Jet(Interval(f.v.lo, np.minimum(f.v.hi, 1.0)), f.d, f.dd)


def _polynomial_of_a_share(p: Terms, d: Jet, s: Jet, rest: Interval) -> Jet:
    """``p(d, s, 1 - s)``, the range of ``1 - s`` being ``rest``."""
    minus = Jet(
        rest,
        None if s.d is None else -s.d,
        None if s.dd is None else -s.dd,
    )
    at = [_not_negative(a.v) for a in (d, s, minus)]
    dp, ps, pr = (_slope(p, i) for i in range(3))
    # Along s, 1 - s falls: the partial derivatives go together
    along = _range(ps, at) - _range(pr, at)
    twice = (
        _range(_slope(ps, 1), at)
        + _range(_slope(pr, 2), at)
        - _range(_slope(ps, 2), at) * 2.0
    )
    cross = _range(_slope(dp, 1), at) - _range(_slope(dp, 2), at)
    assert s.d is not None and s.dd is not None
    return Jet(
        _range(p, at),
        _range(dp, at) + along * s.d,
        _range(_slope(dp, 0), at)
        + cross * s.d * 2.0
        + twice * square(s.d)
        + along * s.dd,
    )


class FrankND(CellsND):
    """With ``u_0`` the smallest, ``c = 1 - e^-theta``, ``p = prod (1 -
    e^(-theta u_j)) / c^(n - 1)`` and ``D_n = e^(theta u_0) c^(n - 1) (1 -
    p)``, which is 1 for the first series and from each to the next

        D_j = c D_(j-1) + e^(-theta (u_j - u_0)) (1 - e^(-theta (1 - u_j)))
              prod_(i<j) (1 - e^(-theta u_i)),

    the log of a term is

        (k - 1) log theta - theta sum_seen (u_j - u_0) - k log D_n
            + (n - 1)(k - 1) log c + sum_below log(1 - e^(-theta u_j))
            + log E_(k-1)(p)

    and ``log(-log(1 - p)/theta)`` with none observed. Near ``theta = 0``, with
    ``g(t) = (1 - e^(-theta t))/theta`` and ``G = prod g(u_j) / g(1)^(n - 1)``,
    it is ``-theta sum_seen u_j + sum_below log g(u_j) - (n - 1) log g(1) - k
    log(1 - theta G) + log E_(k-1)(theta G)``. A part from ``u`` to ``v`` adds
    ``-log(1 - w)`` to ``T``, ``w = e^(-theta u) g(v - u) / g(v)``."""

    SWITCH = 3.0

    def _term(
        self, seen: list[Point], below: list[Point], parts: list[Part]
    ) -> Jet:
        t, k = self.t, len(seen)
        order = k + len(parts)
        points = [*seen, *below]
        n = len(points)
        one = Interval(np.ones(1))
        log_c = self._one_less(one)
        middle = np.stack([p[0].lo + p[0].hi for p in points])
        at = np.argsort(middle, axis=0, kind="stable")

        def ordered(side: int, end: str) -> npt.NDArray:
            values = np.stack([getattr(p[side], end) for p in points])
            return np.asarray(np.take_along_axis(values, at, axis=0))

        us = [Interval(*z) for z in zip(ordered(0, "lo"), ordered(0, "hi"))]
        vs = [Interval(*z) for z in zip(ordered(1, "lo"), ordered(1, "hi"))]
        first = us[0]
        before = self._one_less(first)
        c = exp(log_c)
        D = Jet(Interval(np.ones(1)))
        for u, v in zip(us[1:], vs[1:]):
            step = exp(before + self._one_less(v) - t * (u - first))
            D = c * D + step
            before = before + self._one_less(u)
        logs, down = [], []
        for p, q in parts:
            f = _log_discount(self, p[1] if q is None else _apart(p, q))
            f = f - _log_discount(self, one if q is None else q[0])
            f = f - t * p[0]
            f = f + log(_mean_reciprocal(_at_most_1(exp(f))))
            logs.append(f)
            moved = _SHARE * exp(f)
            step = _SHARE * exp(before + f + t * first) * _mean_exp(-moved)
            D = D + step
            before = before - moved
            down.append(-moved)
        log_D = log(D)
        log_p = before - log_c * float(n - 1)
        log_p = Jet(
            Interval(log_p.v.lo, np.minimum(log_p.v.hi, 0.0)),
            log_p.d,
            log_p.dd,
        )
        E = eulerian_polynomial(order - 1) if order > 2 else None
        if order:
            out = _total(
                [
                    log(t) * float(k - 1) - log_D * float(order),
                    log_c * float((n - 1) * (order - 1)),
                    *(-(t * (q[0] - first)) for q in seen),
                    *(t * first for _ in parts),
                    *(self._one_less(q[0]) for q in below),
                    *logs,
                    *down,
                ]
            )
            if E:
                out = out + log(_polynomial(E, [exp(log_p)]))
        else:
            out = log(Jet(first) + inverse(t) * (log_c * float(n - 1) - log_D))
        if not self.near:
            return out
        g1 = log(_discount(self.lo, self.hi, one)) * float(n - 1)
        g = [log(_discount(self.lo, self.hi, q)) for q in us]
        G = exp(_total([*g, *down]) - g1)
        x = t * G
        if not order:
            return _both(out, log(G) + log(_mean_reciprocal(x)))
        other = _total(
            [
                -g1 - log(-x + 1.0) * float(order),
                *(-(t * q[0]) for q in seen),
                *(log(_discount(self.lo, self.hi, q[0])) for q in below),
                *logs,
                *down,
            ]
        )
        if E:
            other = other + log(_polynomial(E, [x]))
        return _both(out, other)


def _log_discount(cells: CellsND, x: Interval) -> Jet:
    """``log((1 - e^(-theta x))/theta)``."""
    out = cells._one_less(x) - log(cells.t)
    if cells.near:
        out = _both(out, log(_discount(cells.lo, cells.hi, x)))
    return out


def _apart(p: Point, q: Point) -> Interval:
    """``v - u``, of two points with ``u < v``."""
    a, b = q[0] - p[0], p[1] - q[1]
    return _not_negative(
        Interval(np.maximum(a.lo, b.lo), np.minimum(a.hi, b.hi))
    )


def _ratio_of_logs(p: Point, q: Point | None) -> Interval:
    """``log(v/u)`` for two points with ``u < v`` (1 where ``None``)."""
    if q is None:
        return _neglog(p[0])
    ratio = _apart(p, q) * reciprocal(p[0])
    return _not_negative(widened(np.log1p(ratio.lo), np.log1p(ratio.hi)))


def _log_ratio(p: Point, q: Point) -> Interval:
    """``log(log u / log v)`` for two points with ``u < v``."""
    ratio = _ratio_of_logs(p, q) * reciprocal(_neglog(q[0]))
    return _not_negative(widened(np.log1p(ratio.lo), np.log1p(ratio.hi)))


def _log(a: Interval) -> Interval:
    with np.errstate(divide="ignore"):
        lo, hi = np.log(np.maximum(a.lo, 0.0)), np.log(a.hi)
    return widened(lo, hi)


def _complement_jet(f: Jet) -> Jet:
    """``log(1 - e^f)`` for ``f`` below 0."""
    f = Jet(Interval(f.v.lo, np.minimum(f.v.hi, 0.0)), f.d, f.dd)
    g = -exp(f)
    v = widened(-np.expm1(f.v.hi), -np.expm1(f.v.lo))
    return log(Jet(v, g.d, g.dd))


CELLS: dict[str, type[CellsND]] = {
    "Clayton": ClaytonND,
    "Gumbel": GumbelND,
    "Joe": JoeND,
    "Frank": FrankND,
}
