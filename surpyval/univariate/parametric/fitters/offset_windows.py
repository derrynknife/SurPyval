r"""The most that the likelihood of a Weibull with an offset is on a cell of
offsets and shapes, whatever its scale, on failures, ranges and running units
in any windows: seen only if they failed after some age (``tl``), before one
(``tr``) or between two. :mod:`.offset_windows_best` finds the best with it.

(``docs/proofs/offsets_mixtures.rst``, Theorems 11c to 11g.)

Two numbers for an offset and a shape
-------------------------------------
Ages are measured from a middle one, ``m``, in units of the farthest. With
``s = 1 / (m - gamma)`` and :math:`y(d) = \log(1 + s d) / s` the cumulative
hazard of a Weibull is

.. math:: H(d) = e^{a + b\, y(d)}, \qquad \beta = b / s .

An offset far before the data is ``s`` close to 0, where ``y(d) = d``: a
Gumbel. So nothing runs off there. A shape of 1 is ``b = s``. Cells are of
``s`` and of ``c = b - s >= 0``, as a multiple of a line in ``s`` (along the
ridge of the likelihood a large part of ``c`` moves with ``s``).

The scale
---------
At a held offset and shape the log-likelihood is concave in the hazard's
multiplier ``e^a``, whatever the windows (``counting_peaks``, Theorem 2). So on
a cell it is followed along a plane ``a = a_0 + a_s s + a_e e`` that stays by
the best scale, by a bound of its second order; and how far it is below the
best scale's value is at most the square of its slope in ``e^a`` over twice
the least bend (:func:`ceiling`).

Ages that the offset passes
---------------------------
Where the offset is past the age from which a unit was watched, it was watched
from the start. That comes in with a kink, or with a slope without limit. On a
cell that it happens on, and where it nearly does, such an age is put at the
latest that it is there: that makes what was seen more likely, never less.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.enclosures import (
    Iv,
    choose,
    exp_ratio_at,
    iv_exp,
    iv_log,
    iv_log1p,
    log1p_ratio_at,
)

from ._curve_ceiling import sizes_of

Array = npt.NDArray
_ZERO, _ONE = Iv(0.0), Iv(1.0)

#: An age is taken as passed where the offset comes this much closer to it on
#: a cell, as a share
_NEAR = 0.05
#: An age that units entered at is taken by its distance from the offset where
#: that changes by more than this share on a cell
_SOFT, _SOFT_TO = 0.8, 0.35
#: Below this much hazard over the longest stretch the plane does not follow
#: the best scale: where that goes to 0 its log has a slope without limit
_LITTLE = 2.0
#: The least hazard over the longest stretch that a cell is looked at with
_LEAST = -13.0


class WindowRows(NamedTuple):
    """The rows, by what they say. An age is the place of one in ``d``, or -1
    for none: no start, or no end."""

    #: The ages, in units of ``unit`` from ``middle``
    d: Iv
    #: The place of the first age by which a unit is known to have failed
    first: int
    # failures at a known age: watched from, failed at, and the window's end
    xl: Array
    x: Array
    xr: Array
    nx: Array
    # failed between p and q, seen only if it was between l and r
    rl: Array
    rp: Array
    rq: Array
    rr: Array
    nr: Array
    # still running at p, watched from l
    ul: Array
    up: Array
    nu: Array
    middle: float
    unit: float

    @property
    def end(self) -> float:
        """The ``s`` at which the offset is at the first age by which a unit
        is known to have failed, or just beyond."""
        return float(np.nextafter(-1.0 / self.d.hi[self.first], np.inf))

    @property
    def size(self) -> int:
        """How many rows there are, by what it costs to read them."""
        return int(2 * self.nx.size + 3 * self.nr.size + self.nu.size)


def read_rows(
    low: Array, p: Array, q: Array, high: Array, n: Array, exact: Array
) -> "WindowRows | None":
    """The rows of units that failed between ``p`` and ``q``, seen only if it
    was between ``low`` and ``high``; ``None`` where no unit is known to have
    failed, or no age after the first such is known."""
    ages = np.concatenate([low, p, q, high])
    ages = np.unique(ages[np.isfinite(ages)])
    first = float(np.min(q, initial=np.inf))
    if not (np.isfinite(first) and ages[-1] > first):
        return None
    both = np.isfinite(p) & np.isfinite(q)
    one = np.where(both, 0.5 * (p + q), np.where(np.isfinite(q), q, p))
    middle = float(np.median(one))
    if not middle > first:
        middle = float(np.median(ages[ages > first]))
    unit = float(np.max(np.abs(ages - middle)))

    def at(v: Array) -> Array:
        found = np.searchsorted(ages, np.where(np.isfinite(v), v, ages[0]))
        return np.where(np.isfinite(v), found, -1)

    def rows(keep: Array, *which: Array) -> "tuple[Array, Array]":
        cols = np.stack([at(v[keep]) for v in which])
        if not cols.shape[1]:
            return cols, np.zeros(0)
        alike, back = np.unique(cols, axis=1, return_inverse=True)
        return alike, np.bincount(np.ravel(back), weights=n[keep])

    runs = ~exact & np.isposinf(q)
    (xl, x, xr), nx = rows(exact, low, p, high)
    (rl, rp, rq, rr), nr = rows(~exact & ~runs, low, p, q, high)
    (ul, up), nu = rows(runs, low, p)
    return WindowRows(
        d=(Iv(ages) - middle) / unit,
        first=int(np.searchsorted(ages, first)),
        xl=xl,
        x=x,
        xr=xr,
        nx=nx,
        rl=rl,
        rp=rp,
        rq=rq,
        rr=rr,
        nr=nr,
        ul=ul,
        up=up,
        nu=nu,
        middle=middle,
        unit=unit,
    )


class Cells(NamedTuple):
    """Cells of the offset and the shape: ``s`` from ``s1`` to ``s2``, and ``c
    = (C + D s) + e (A + B s)`` with ``e`` from ``e1`` to ``e2``. Each is
    looked at from the point ``s, e`` in it. Columns of one length."""

    s1: Array
    s2: Array
    s: Array
    e1: Array
    e2: Array
    e: Array
    A: Array
    B: Array
    C: Array
    D: Array

    def pick(self, keep: Any) -> "Cells":
        """Some of them."""
        return Cells(*(v[keep] for v in self))

    @property
    def size(self) -> int:
        """How many there are."""
        return len(self.s)

    @property
    def c(self) -> Array:
        """``c`` at the points, in plain numbers."""
        line = self.A + self.B * self.s
        return np.maximum(self.C + self.D * self.s + self.e * line, 0.0)


# -- averages of a power and of an exponential, and their derivatives ---------
# (as in ``utils.enclosures``, several at once: near 0 by their series there)

_NEAR_0 = 1.0 / 16.0
_LOG_SERIES = [log1p_ratio_at(k) for k in range(3)]
_EXP_SERIES = [exp_ratio_at(k) for k in range(3)]


def _with_series(
    far: "list[Iv]", x: Array, near: Array, series: "list[Any]"
) -> "list[Iv]":
    if not np.any(near):
        return far
    out = []
    for v, f in zip(far, series):
        close = f(Iv(x[near]))
        lo, hi = np.array(v.lo), np.array(v.hi)
        lo[near], hi[near] = close.lo, close.hi
        out.append(Iv(lo, hi))
    return out


def _log_ratio(x: Array, upto: int) -> "list[Iv]":
    """``log(1 + x) / x`` at numbers above -1, and as many of its derivatives
    as asked for, two at most."""
    near = np.abs(x) <= _NEAR_0
    far = Iv(np.where(near, 1.0, x))
    under = far.inverse()
    out = [iv_log1p(far) * under]
    if upto:
        over = (1.0 + far).inverse()
        out.append((over - out[0]) * under)
        if upto == 2:
            out.append((-over.square() - 2.0 * out[1]) * under)
    return _with_series(out, x, near, _LOG_SERIES)


def _flat(x: Array, upto: int) -> "list[Iv]":
    """``(1 - e^{-x}) / x`` at numbers of 0 or more, likewise."""
    near = x <= _NEAR_0
    far = Iv(np.where(near, 1.0, np.minimum(x, 1e300)))
    under = far.inverse()
    fall = iv_exp(-far).clip(low=0.0)
    out = [(1.0 - fall) * under]
    if upto:
        out.append((fall - out[0]) * under)
        if upto == 2:
            out.append((-fall - 2.0 * out[1]) * under)
    return _with_series(out, x, near, _EXP_SERIES)


def _eta_at(x: Array) -> Iv:
    """``x / (e^x - 1)`` at numbers."""
    v = np.minimum(x, 700.0)
    out = iv_exp(Iv(-v)) / _flat(v, 0)[0]
    big = x > 700.0
    return Iv(np.where(big, 0.0, out.lo), np.where(big, 1e-300, out.hi))


def etas_of(v: Iv) -> "tuple[Iv, Iv]":
    """The first two derivatives of ``log(1 - e^{-v})`` in ``log v``: ``eta =
    v / (e^v - 1)``, which falls from 1 to 0, and ``eta (1 - v - eta)``, whose
    second factor falls from 0."""
    low = _eta_at(v.lo)
    high = low if v.lo is v.hi else _eta_at(v.hi)
    eta = Iv(high.lo, low.hi).clip(low=0.0, high=1.0)
    top = np.minimum(v.hi, 1e300)
    rest = Iv(
        (1.0 - Iv(top) - high).lo, (1.0 - Iv(np.minimum(v.lo, 1e300)) - low).hi
    ).clip(high=0.0)
    two = eta * rest
    # Its size is at most v eta, which falls from v = 2 on
    start = np.clip(v.lo, 0.0, 700.0)
    most = np.where(v.lo > 700.0, 1e-290, (Iv(start) * low).hi)
    return eta, Iv(
        np.where(v.lo >= 2.0, np.maximum(two.lo, -most), two.lo), two.hi
    )


def _chi(v: Array) -> Iv:
    """``1 - ((v / 2) / sinh(v / 2))^2`` at numbers ``v``. It rises from 0 to
    1, and over ``v^2`` it falls from 1 / 12."""
    near = v <= 0.1
    x = Iv(np.where(near, 1.0, np.minimum(v, 700.0)))
    fall = iv_exp(-x)
    size = 1.0 - fall * (x / (1.0 - fall)).square()
    small = Iv(np.minimum(v, 0.1)).square()
    # (v^2 / 12 - v^4 / 240 + ..., of falling terms of either sign)
    low = (small * (1.0 - small / 20.0) / 12.0).lo
    return Iv(
        np.where(near, low, np.clip(size.lo, 0.0, 1.0)),
        np.where(near, (small / 12.0).hi, np.clip(size.hi, 0.0, 1.0)),
    )


class _Ys(NamedTuple):
    """``y`` of every age, and its first two slopes in ``s``: a row a cell."""

    y: Iv
    one: Iv
    two: Iv


def _ys(d: Iv, s: Array, upto: int = 2) -> _Ys:
    """At the numbers ``s``, a column, with as many slopes as asked for. What
    is given for an age that the offset has reached is not to be used."""
    u = Iv(s) * d
    ok = u.lo > -1.0
    low = _log_ratio(np.where(ok, u.lo, 0.0), upto)
    high = _log_ratio(np.where(ok, u.hi, 0.0), upto)
    # (log(1 + u) / u falls in u, its slope rises, and so on)
    y = d * Iv(high[0].lo, low[0].hi)
    if not upto:
        return _Ys(y, y, y)
    one = d.square() * Iv(low[1].lo, high[1].hi)
    if upto == 1:
        return _Ys(y, one, one)
    two = d.square() * d * Iv(high[2].lo, low[2].hi)
    return _Ys(y, one, two)


def _hull(a: Iv, b: Iv) -> Iv:
    return Iv(np.minimum(a.lo, b.lo), np.maximum(a.hi, b.hi))


def _meet(a: Iv, b: Iv) -> Iv:
    """Where two ranges that hold the same number meet."""
    return Iv(np.maximum(a.lo, b.lo), np.minimum(a.hi, b.hi))


def _take(v: Iv, at: Array) -> Iv:
    return Iv(v.lo[:, at], v.hi[:, at])


def _sum(v: Iv) -> Iv:
    """Of each row of ``v``, as a column."""
    t = v.sum()
    return Iv(t.lo[:, None], t.hi[:, None])


def _curve(w: Iv) -> "tuple[Iv, Iv, Iv]":
    """``log((1 - e^{-w}) / w)``, which falls from 0; its slope, which rises
    from -1/2 to 0; and its second derivative, which falls from 1/12 to 0."""
    ends = []
    for x in (w.lo, w.hi):
        f = _flat(x, 2)
        slope = f[1] / f[0]
        ends.append((iv_log(f[0]), slope, f[2] / f[0] - slope.square()))
    (a0, a1, a2), (b0, b1, b2) = ends
    return Iv(b0.lo, a0.hi), Iv(a1.lo, b1.hi), Iv(b2.lo, a2.hi)


def _log_chance(z: Iv) -> Iv:
    """``log(1 - e^{-v})`` at ``v = e^z``, which rises with ``z``."""

    def at(x: Array) -> Iv:
        small = x < 0.0
        low = Iv(np.where(small, x, 0.0))
        v = iv_exp(low)
        flat = Iv(_flat(v.hi, 0)[0].lo, _flat(v.lo, 0)[0].hi)
        big = iv_exp(Iv(np.clip(np.where(small, 1.0, x), 0.0, 6.5)))
        rest = iv_log1p(-iv_exp(-big)).clip(high=0.0)
        rest = Iv(rest.lo, np.where(x > 6.0, 0.0, rest.hi))
        return choose(small, low + iv_log(flat), rest)

    low = at(z.lo)
    return low if z.lo is z.hi else Iv(low.lo, at(z.hi).hi)


def _across(d: Iv, s1: Array, s2: Array, lo: Array, hi: Array) -> _Ys:
    """Bounds of ``y(hi) - y(lo)`` and its slopes in ``s`` on cells, each an
    integral over the ages between, from the most and least of what is
    integrated."""
    size = d[hi] - d[lo]
    between = Iv(d.lo[lo], d.hi[hi])
    over = None
    for s in (s1, s2):
        for v in (d[lo], d[hi]):
            way = 1.0 + Iv(s) * v
            way = Iv(np.maximum(way.lo, 1e-300), np.maximum(way.hi, 1e-300))
            way = way.inverse()
            over = way if over is None else _hull(over, way)
    assert over is not None
    square = over.square()
    return _Ys(
        size * over,
        -(size * (between * square)),
        2.0 * size * (between.square() * (square * over)),
    )


class _Frame:
    """What the ages and the shapes are on some cells."""

    def __init__(self, rows: WindowRows, cells: Cells, rate: bool) -> None:
        self.rows, self.cells, self.rate = rows, cells, rate
        d = rows.d
        s1, s2, s = (v[:, None] for v in (cells.s1, cells.s2, cells.s))
        self.s1, self.s2, self.s = s1, s2, s
        u1, u2 = Iv(s1) * d, Iv(s2) * d
        #: Ages that the offset is past all over a cell, and those that it
        #: passes there, or comes close to
        self.past = u1.hi <= -1.0
        near = 1.0 + u2.lo < _NEAR * (1.0 + u1.hi)
        self.passing = near & ~self.past
        A, turn = Iv(cells.A)[:, None], Iv(cells.B)[:, None]
        #: The slope of ``c`` in ``e``, with its own in ``s``; ``b = c + s``
        self.L, self.turn = _hull(A + turn * Iv(s1), A + turn * Iv(s2)), turn
        self.L_at = A + turn * Iv(s)
        base, rise = Iv(cells.C)[:, None], Iv(cells.D)[:, None]
        least = _hull(base + rise * Iv(s1), base + rise * Iv(s2))
        self.e = Iv(cells.e1[:, None], cells.e2[:, None])
        self.e_at = Iv(cells.e[:, None])
        self.c = (least + self.e * self.L).clip(low=0.0)
        self.c_at = (base + rise * Iv(s) + self.e_at * self.L_at).clip(low=0.0)
        #: The slope of ``c`` in ``s``
        self.c_s = rise + self.e * turn
        self.c_s_at = rise + self.e_at * turn
        self.b, self.b_at = self.c + Iv(s1, s2), self.c_at + Iv(s)
        #: The shape less 2, and the ages that units entered at whose hazard
        #: has a second derivative as the offset passes them: those before the
        #: first failure, for a shape of 2 or more
        self.over_2 = self.b / Iv(s1, s2) - 2.0
        self.way = Iv(1.0 + u2.lo, 1.0 + u1.hi)
        close = self.way.lo < _SOFT * self.way.hi
        self.soft = close & (self.over_2.lo >= 0.0) & ~self.past
        self.soft &= self.way.hi < np.where(near, _SOFT_TO, 1.0)
        self.soft[:, rows.first :] = False
        self.gone_at = (1.0 + Iv(s) * d).lo <= 0.0
        # (y falls in s: the most that it is)
        u = np.clip(u1.hi, -1.0 + 2.0**-50, None)
        held = Iv((d * _log_ratio(np.where(self.passing, u, 0.0), 0)[0]).hi)
        none = Iv(np.zeros_like(held.lo))

        def hold(v: Iv, to: Iv) -> Iv:
            return choose(self.passing, to, v)

        at, low, high = _ys(d, s, 1), _ys(d, s1), _ys(d, s2)
        self.held = held
        #: At the points, and the same with the ages that are passed held
        self.at = at
        self.middle = _Ys(hold(at.y, held), hold(at.one, none), none)
        self.whole = _Ys(
            hold(_hull(low.y, high.y), held),
            hold(_hull(low.one, high.one), none),
            hold(_hull(low.two, high.two), none),
        )
        self.least = np.where(self.passing | self.past, -np.inf, high.y.lo)

    def y_of(self, where: _Ys, age: Array) -> _Ys:
        return _Ys(*(_take(v, age) for v in where))

    def between(self, lo: Array, hi: Array) -> "tuple[_Ys, _Ys]":
        """``y(hi) - y(lo)`` with its slopes, at the points and all over."""
        d = self.rows.d
        held = self.passing[:, lo] & ~self.soft[:, lo]
        size = d[hi] - d[lo]
        way = 1.0 + Iv(self.s) * d[lo]
        ok = (way.lo > 0) & ~held
        way = Iv(np.where(ok, way.lo, 1.0), np.where(ok, way.hi, 1.0))
        part = size / way
        u = Iv(self.s) * part
        a, b = _log_ratio(u.lo, 0)[0], _log_ratio(u.hi, 0)[0]
        top, low = self.y_of(self.middle, hi), self.y_of(self.middle, lo)
        # (an age that is soft is where it is, though the offset passes it;
        # the one that the stretch ends at can be held all the same)
        own = self.y_of(self.at, lo)
        low_y, low_one = choose(ok, own.y, low.y), choose(ok, own.one, low.one)
        near = ok & ~self.passing[:, hi]
        gap = choose(near, part * Iv(b.lo, a.hi), top.y - low_y)
        slope = top.one - low_one
        top, low = self.y_of(self.whole, hi), self.y_of(self.whole, lo)
        most = _across(d, self.s1, self.s2, lo, hi)
        g1, g2 = top.one - low.one, top.two - low.two
        g1 = choose(held, g1, _meet(g1, most.one))
        g2 = choose(held, g2, _meet(g2, most.two))
        step = Iv(self.s1 - self.s, self.s2 - self.s)
        over = choose(held, top.y - low.y, _meet(gap + g1 * step, most.y))
        return _Ys(gap, slope, slope), _Ys(over, g1, g2)


class _Logs(NamedTuple):
    """Of stretches: the log of the hazard over each without the scale, with
    its slopes and second derivatives in a cell's ``s`` and ``e``."""

    log: Iv
    s: Iv
    e: Iv
    ss: "Iv | None" = None
    se: "Iv | None" = None
    ee: "Iv | None" = None

    def where(self, keep: Array, log: Iv, slope: Iv) -> "_Logs":
        """These where ``keep``, and elsewhere ``log`` with ``slope`` for
        every slope and second derivative."""

        def one(v: "Iv | None") -> "Iv | None":
            return None if v is None else choose(keep, v, slope)

        return _Logs(
            choose(keep, self.log, log),
            choose(keep, self.s, slope),
            choose(keep, self.e, slope),
            one(self.ss),
            one(self.se),
            one(self.ee),
        )


def _logs(f: _Frame, mid: bool, hi: Array, gap: _Ys, whole: Array) -> _Logs:
    """Of stretches up to the ages ``hi``, with ``gap`` the ``y`` between
    their ends; from the start where ``whole``. The scale is the log of the
    multiplier of ``H``, or, for a frame with ``rate``, that of the hazard."""
    at = f.y_of(f.middle if mid else f.whole, hi)
    b, L = (f.b_at, f.L_at) if mid else (f.b, f.L)
    b_s = 1.0 + (f.c_s_at if mid else f.c_s)
    size = choose(whole, _ONE, gap.y)
    w = b * size
    none = Iv(np.zeros_like(w.lo))
    short = (w.lo < 1.0) & ~whole if f.rate else np.zeros_like(whole)
    way = gap.one / size
    log, Z_s, Z_e = b * at.y, b_s * at.y + b * at.one, L * at.y
    long_ = ~short if f.rate else w.lo > 0.0
    eta, two = etas_of(
        Iv(np.where(long_, w.lo, 1.0), np.where(long_, w.hi, 1.0))
    )
    eta, two = choose(whole, none, eta), choose(whole, none, two)
    over = b.inverse() if np.any(long_) else none
    r_s, r_e = b_s * over, L * over
    o_s = r_s + way
    less = 1.0 if f.rate else 0.0
    l_log = choose(whole, none, _log_chance(iv_log(w)))
    l_s, l_e = eta * o_s, eta * r_e
    if f.rate:
        flat, u, v = _curve(
            Iv(np.where(short, w.lo, 1.0), np.where(short, w.hi, 1.0))
        )
        w_s, w_e = b_s * size + b * gap.one, L * size
        l_log = choose(short, iv_log(size) + flat, l_log - iv_log(b))
        l_s = choose(short, way + u * w_s, l_s - r_s)
        l_e = choose(short, u * w_e, l_e - r_e)
    if mid:
        return _Logs(log + l_log, Z_s + l_s, Z_e + l_e)
    ss = eta * (gap.two / size - way.square()) + two * o_s.square()
    ss = ss - (eta - less) * r_s.square()
    se = (eta - less) * (f.turn * over - r_s * r_e) + two * (o_s * r_e)
    ee = (two - eta + less) * r_e.square()
    if f.rate:
        near = gap.two / size - way.square() + v * w_s.square()
        near = near + u * (2.0 * b_s * gap.one + b * gap.two)
        ss = choose(short, near, ss)
        near = v * (w_s * w_e) + u * (f.turn * size + L * gap.one)
        se = choose(short, near, se)
        ee = choose(short, v * w_e.square(), ee)
    return _Logs(
        log + l_log,
        Z_s + l_s,
        Z_e + l_e,
        2.0 * b_s * at.one + b * at.two + ss,
        f.turn * at.y + L * at.one + se,
        ee,
    )


def _soft(
    f: _Frame, v: _Logs, lo: Array, hi: Array, use: Array, alone: Array
) -> "tuple[_Logs, Array]":
    """The slopes and second derivatives of stretches from ages that the
    offset comes close to, or passes, for shapes of 2 or more, and where
    nothing is shown of them; beside what is known already (``v``) but where
    ``alone``. With ``W = 1 + s l`` what such an age adds goes
    as ``W^beta``: ``W`` is taken out of its derivatives, and ``W^2`` out of
    what they are times."""
    l_ = f.rows.d[lo]
    s = Iv(f.s1, f.s2)
    W = _take(f.way, lo)
    W = Iv(np.where(use, np.maximum(W.lo, 0.0), 0.5), np.where(use, W.hi, 1.0))
    over = s.inverse()
    at = f.y_of(f.whole, hi)
    b, L, b_s = f.b, f.L, 1.0 + f.c_s
    # W log W, which falls up to 1/e and rises from there
    log_W = iv_log(W)
    ends = [Iv(x) * iv_log(Iv(x)) for x in (np.fmax(W.lo, 1e-300), W.hi)]
    h = _hull(*ends)
    low = np.where((W.lo < 0.37) & (W.hi > 0.36), -0.3679, h.lo)
    h = Iv(low, h.hi) * over
    flat = l_ * over
    # of the age: W y, W y_s and W^2 y_ss
    y, y1 = h, flat - h * over
    y2 = 2.0 * (W * h) * over.square() - 2.0 * W * flat * over - flat * l_
    lower = b_s * y + b * y1, L * y
    lower2 = (
        W * (2.0 * b_s * y1) + b * y2,
        W * (f.turn * y + L * y1),
    )
    upper = b_s * at.y + b * at.one, L * at.y
    upper2 = (
        2.0 * b_s * at.one + b * at.two,
        f.turn * at.y + L * at.one,
    )
    # the hazard at the age over that at the end, and over W^2 too
    by = b * at.y
    shape = f.over_2
    use = use & np.isfinite(shape.hi)
    small = np.where(use & (W.lo > 0), log_W.lo, 0.0)
    shape = Iv(np.where(use, shape.lo, 0.0), np.where(use, shape.hi, 0.0))
    share = iv_exp(
        Iv(
            ((Iv(shape.hi) + 2.0) * Iv(small)).lo,
            ((Iv(shape.lo) + 2.0) * log_W).hi,
        )
        - by
    )
    scaled = iv_exp(
        Iv((Iv(shape.hi) * Iv(small)).lo, (Iv(shape.lo) * log_W).hi) - by
    )
    passed = W.lo <= 0
    share = Iv(np.where(passed, 0.0, share.lo), share.hi)
    scaled = Iv(np.where(passed, 0.0, scaled.lo), scaled.hi)
    bad = use & ~(share.hi < 0.99)
    share = Iv(
        np.where(use & ~bad, share.lo, 0.0),
        np.where(use & ~bad, share.hi, 0.0),
    )
    rest = (1.0 - share).inverse()
    eps = scaled * rest
    d_s, d_e = W * upper[0] - lower[0], W * upper[1] - lower[1]
    both, square = eps * rest, W.square()
    r_s = r_e = _ZERO
    ss = eps * (square * upper2[0] - lower2[0]) - both * d_s.square()
    se = eps * (square * upper2[1] - lower2[1]) - both * (d_s * d_e)
    ee = -(both * d_e.square())
    if f.rate:
        o = b.inverse()
        r_s, r_e = b_s * o, L * o
        ss = ss + r_s.square()
        se = se - f.turn * o + r_s * r_e
        ee = ee + r_e.square()
    bad = bad | np.isnan(ss.lo + ss.hi + se.lo + se.hi + ee.lo + ee.hi)
    found = (
        upper[0] + eps * W * d_s - r_s,
        upper[1] + eps * W * d_e - r_e,
        upper2[0] + ss,
        upper2[1] + se,
        ee,
    )
    out = []
    for old, new in zip(v[1:], found):
        assert old is not None
        new = choose(alone, new, _meet(new, old))
        out.append(choose(use & ~bad, new, old))
    return _Logs(v.log, *out), np.any(bad & alone, axis=1)


def _held_at_corner(f: _Frame, v: _Logs, whole: Array, hi: Array) -> _Logs:
    """On cells that ``b = 0`` is on: a stretch from the start is at least
    ``k e^{-b0 |y|} / b0`` there, for the largest ``b0``."""
    top = Iv(f.b.hi)
    y = Iv(np.minimum(_take(f.whole.y, hi).lo, 0.0))
    log = Iv((top * y - iv_log(top)).lo)
    return v.where(~whole, log, _ZERO)


def _split_at_corner(f: _Frame) -> "tuple[Array, Array]":
    """On cells that ``b = 0`` is on, where units were found failed and others
    ran on, all watched from the start: nearly the same hazard is behind both,
    whatever it is. The share of those that ran on that is left to hold the
    hazard after it down, and the most that the found ones and the rest of
    those that ran on add."""
    r, C = f.rows, f.cells.size
    gone = f.past | f.passing
    failed = (r.rl < 0) & (r.rp < 0) & (r.rr < 0)
    by, until = r.rq[failed], r.up[r.ul < 0]
    # (one that ran to an age that the offset can be past says nothing)
    lived = np.where(gone[:, until], 0.0, r.nu[r.ul < 0])
    found = float(np.sum(r.nr[failed]))
    ran = Iv(lived).sum().lo.clip(0.0)[:, None]
    far = [np.zeros((C, 1))]
    far.append(np.where(gone[:, until], 0.0, f.whole.y.size[:, until]))
    far.append(f.whole.y.size[:, by])
    use = (ran > 0) & (found > 0) & ~np.any(gone[:, by], axis=1)[:, None]
    wide = iv_exp(Iv(f.b.hi) * Iv(np.max(np.concatenate(far, 1), 1)[:, None]))
    left = np.minimum(np.sqrt(f.b.hi), 0.5)
    least = (Iv(np.where(use, ran, 1.0)) * (1.0 - Iv(left)) / wide.square()).lo
    rest = Iv(np.where(least > 0, least, 1.0))
    # (none is left to hold the hazard down where that runs over the numbers)
    use &= np.isfinite(wide.hi) & (least > 0)
    had = Iv(found if found > 0 else 1.0)
    both = rest + had
    most = had * iv_log(had / both) + rest * iv_log(rest / both)
    return np.where(use, left, 1.0), np.where(use, most.hi, 0.0)


class _Terms(NamedTuple):
    """The stretches of ages that the rows are made of, on some cells."""

    #: Their ends, and whether each counts on each cell and is from the start
    lo: Array
    hi: Array
    use: Array
    whole: Array
    #: How many units each is for: 0 where it does not count
    n: Array
    #: Those before (the unit lived through them), those across (it failed in
    #: them) and the windows, of failures at a known age and of ranges
    before: slice
    across: slice
    windows: slice
    windows_x: slice
    windows_r: slice
    #: From an age that the offset comes close to (:func:`_soft`)
    soft: Array
    #: Ranges that are left out, and cells where nothing is known
    full: Array
    bad: Array


def _terms(f: _Frame, corner: bool) -> _Terms:
    """What is left out, and what an age that is passed or nearly so makes of
    a row, is Theorem 11e."""
    r, C = f.rows, f.cells.size
    gone = f.past | f.passing

    def is_(v: Array, at: Array) -> Array:
        return np.where(at < 0, False, v[:, at])

    def start(lo: Array) -> Array:
        return (lo < 0) | is_(f.past, lo)

    def below(lo: Array, hi: Array) -> Array:
        """Where an age that is held is not shown to be before another."""
        held = is_(f.passing & ~f.soft, lo)
        return held & (f.least[:, hi] <= f.held.hi[:, lo])

    lost = is_(gone, r.rp) & ~((r.rp == r.rl) & is_(f.soft, r.rp))
    lost = (r.rp < 0) | lost | below(r.rl, r.rp)
    full = lost & (r.rq == r.rr)
    if corner:
        # (the hazard from the start is held down there: that is for what the
        # units lived through, and not for a chance to have failed)
        full = full | start(r.rl) | lost
    x_ends = np.broadcast_to(r.xr >= 0, (C, r.xr.size))
    r_ends = ~full & (r.rr >= 0)
    parts = [
        (r.nx, ~(is_(f.passing, r.x) | below(r.xl, r.x)), start(r.xl)),
        (r.nr, ~lost & (r.rp != r.rl), start(r.rl)),
        (r.nu, ~(is_(gone, r.up) | below(r.ul, r.up)), start(r.ul)),
        (r.nr, ~full, lost),
        (r.nx, x_ends, start(r.xl)),
        (r.nr, r_ends, start(r.rl) | lost),
    ]
    ends = np.cumsum([0] + [p[0].size for p in parts])
    use, whole = (
        np.concatenate(
            [np.broadcast_to(p[k], (C, p[0].size)) for p in parts], 1
        )
        for k in (1, 2)
    )
    # (a window's end that is nearly reached would have to be held at its
    # earliest: nothing is said there)
    bad = np.any(x_ends & (below(r.xl, r.xr) | is_(f.passing, r.xr)), axis=1)
    bad |= np.any(r_ends & is_(f.passing, r.rr), axis=1)
    # (nor where a range that is held at its latest is not shown to end by
    # the end of its window: the scale's second derivative would not be known)
    bad |= np.any(r_ends & below(r.rq, r.rr), axis=1)
    lo = np.concatenate([r.xl, r.rl, r.ul, r.rp, r.xl, r.rl])
    return _Terms(
        lo,
        np.concatenate([r.x, r.rp, r.up, r.rq, r.xr, r.rr]),
        use,
        whole,
        np.concatenate([p[0] for p in parts]) * use,
        slice(0, ends[3]),
        slice(ends[3], ends[4]),
        slice(ends[4], None),
        slice(ends[4], ends[5]),
        slice(ends[5], None),
        use & ~whole & is_(f.soft, lo),
        full,
        bad,
    )


def plain_etas(v: Array) -> "tuple[Array, Array]":
    """``v / (e^v - 1)`` and its slope in ``log v``, in plain numbers."""
    small = v < 1e-5
    w = np.where(small, 1.0, np.minimum(v, 700.0))
    eta = np.where(small, 1.0 - 0.5 * v, w / np.expm1(w))
    return eta, np.where(small, -0.5 * v, eta * (1.0 - v - eta))


def best_scale(
    logs: Array, before: Array, across: Array, failures: float
) -> "tuple[Array, Array]":
    """The best log of the scale for each row of ``logs`` (what the stretches
    have without it), in plain numbers, and whether the best is none at all:
    ``before`` is how many lived through each stretch, and ``across`` how many
    failed in it, less how many are seen only if they did."""
    used = (before != 0) | (across != 0)
    far = np.max(np.where(used, logs, -np.inf), axis=1, keepdims=True)
    far = np.where(np.isfinite(far), far, 0.0)
    size = failures + np.sum(np.abs(across), axis=1, keepdims=True)
    # (a failure whose window has no end keeps the scale from running off,
    # however many units ran on: the best is then not none, but may be small)
    shut = failures + np.sum(across, axis=1, keepdims=True) <= 1e-12 * size
    low = np.where(shut, _LEAST, -600.0) - far

    def slope(a: Array) -> "tuple[Array, Array]":
        # Where a failure and its window both have next to no chance, 1 - 1
        # would hide what is left: the ones are added up on their own
        v = np.exp(np.minimum(logs + a, 600.0))
        eta, two = plain_etas(v)
        ones = np.where(v < 1, across, 0.0)
        whole = failures + np.sum(ones, axis=1, keepdims=True)
        whole = np.where(np.abs(whole) <= 1e-12 * size, 0.0, whole)
        rest = np.where(v < 1e-3, v / 2 - v * v / 12, 1.0 - eta)
        rest = np.where(v < 1, -rest, eta)
        S = np.sum(across * rest - before * v, axis=1, keepdims=True)
        T = np.sum(across * two - before * v, axis=1, keepdims=True)
        return whole + S, T

    none = slope(low)[0] <= 0
    a = -far
    lo, hi = low.copy(), np.full_like(low, np.inf)
    # Newton's steps, no longer than ``most``, which doubles while they go on
    # one way; and halves, where the steps do not shrink
    most = np.full_like(low, 3.0)
    last = older = np.full_like(low, np.inf)
    for _ in range(200):
        S, T = slope(a)
        lo, hi = np.where(S > 0, a, lo), np.where(S > 0, hi, a)
        step = np.where(T < 0, -S / np.where(T < 0, T, -1.0), np.sign(S) * 1e9)
        long = np.abs(step) >= most
        new = a + np.clip(step, -most, most)
        most = np.where(long, 2.0 * most, 3.0)
        closed = np.isfinite(hi)
        slow = closed & (np.abs(new - a) > 0.5 * older)
        half = np.where(closed, 0.5 * (lo + np.where(closed, hi, 0.0)), a + 2)
        out = (new <= lo) | (new >= hi)
        new = np.where(out | slow, half, new)
        last, older = np.abs(new - a), last
        done = last < 1e-13 * (1.0 + np.abs(a))
        a = new
        if np.all(done | none | (a > 1e6)):
            break
    return np.where(none, low, a), none


def _plane(
    f: _Frame, t: _Terms, M: _Logs, follow: bool
) -> "tuple[Iv, Iv, Iv]":
    """The scale at the points of the cells and its slopes in ``s`` and ``e``:
    any are good, and those of the best scale are best but where it is next to
    nothing."""
    before, across = np.zeros_like(t.n), np.zeros_like(t.n)
    before[:, t.before] = t.n[:, t.before]
    across[:, t.across] = t.n[:, t.across]
    across[:, t.windows] = -t.n[:, t.windows]
    logs = np.where(t.use, M.log.mid, -np.inf)
    a, none = best_scale(logs, before, across, float(np.sum(f.rows.nx)))
    v = np.exp(np.minimum(logs + a, 600.0))
    bend = across * plain_etas(v)[1] - before * v
    bottom = np.sum(bend, axis=1, keepdims=True)
    top = np.argmax(logs, axis=1)[:, None]
    little = np.max(v, axis=1, keepdims=True) < (0.0 if follow else _LITTLE)
    level = none | little | ~(bottom < 0)
    slopes = []
    for g, width in (
        (M.s.mid, f.s2 - f.s1),
        (M.e.mid, (f.cells.e2 - f.cells.e1)[:, None]),
    ):
        flat = -np.take_along_axis(g, top, axis=1)
        turn = -np.sum(bend * np.where(t.use, g, 0.0), axis=1, keepdims=True)
        turn = turn / np.where(level, -1.0, bottom)
        most = 0.5 / np.maximum(width, 1e-300)
        slopes.append(
            np.where(level, flat, np.clip(turn, flat - most, most + flat))
        )
    # (two ages that come out as one, or a start and an age that do, leave no
    # number: any plane will do, as nothing is said of such a cell)
    a, by_s, by_e = (
        np.where(np.isnan(v), 0.0, v) for v in (a, slopes[0], slopes[1])
    )
    return Iv(a), Iv(by_s), Iv(by_e)


class Found(NamedTuple):
    """Of each cell: what the log-likelihood is at its point, the most
    anywhere on it, and about how much of the difference comes of the width
    in ``s`` and in ``e``; whether the best scale is shown to be near the one
    that it was looked at with, whose log is next; and the slopes and second
    derivatives along the plane."""

    at: Iv
    top: Array
    by_s: Array
    by_e: Array
    near: Array
    a: Array
    slopes: "tuple[Iv, Iv]"
    bends: "tuple[Iv, Iv, Iv]"


def ceiling(
    rows: WindowRows,
    cells: Cells,
    rate: bool = False,
    corner: bool = False,
    follow: bool = False,
) -> Found:
    """The most that the log-likelihood is on each cell, whatever the scale
    (Theorem 11d; infinite where that is not shown), for a density in units
    of ``rows.unit``. ``rate`` takes the hazard's own multiplier for the
    scale: for cells with ``b`` close to 0, where no unit that failed after a
    known age was watched from the start. ``corner`` is for cells with ``b =
    0`` on them, with ``rate``. ``follow`` takes a plane that follows the best
    scale everywhere, as next to a peak."""
    with np.errstate(all="ignore"):
        return _ceiling(rows, cells, rate, corner, follow)


def _ceiling(
    rows: WindowRows, cells: Cells, rate: bool, corner: bool, follow: bool
) -> Found:
    f = _Frame(rows, cells, rate)
    t = _terms(f, corner)
    gaps = f.between(t.lo, t.hi)
    extra = np.zeros((cells.size, 1))
    if corner:
        left, extra = _split_at_corner(f)
        n = np.array(t.n)
        share = np.where(t.whole[:, t.before], left, 1.0)
        # (rounded down: what it is times is taken off)
        n[:, t.before] = (Iv(n[:, t.before]) * Iv(share)).lo.clip(0.0)
        t = t._replace(n=n)
    # (from the start at the point, where the offset is past the age there)
    alone = t.soft & f.passing[:, t.lo]
    whole_at = t.whole | (t.soft & f.gone_at[:, t.lo] & (t.lo >= 0))
    gap_at, gap = (
        _Ys(choose(keep, g.y, _ONE), *(choose(keep, v, _ZERO) for v in g[1:]))
        for g, keep in zip(
            gaps, (t.use & ~whole_at, t.use & ~t.whole & ~alone)
        )
    )
    bad = t.bad | np.any(~(gap.y.lo > 0), axis=1)
    M = _logs(f, True, t.hi, gap_at, whole_at)
    R = _logs(f, False, t.hi, gap, t.whole)
    if np.any(t.soft):
        R, lost = _soft(f, R, t.lo, t.hi, t.soft, alone)
        bad = bad | lost
    if corner:
        M, R = (_held_at_corner(f, v, t.whole, t.hi) for v in (M, R))
    M, R = (v.where(t.use, _ZERO, _ZERO) for v in (M, R))
    assert R.ss is not None and R.se is not None and R.ee is not None
    a, a_s, a_e = _plane(f, t, M, follow)
    N = Iv(t.n)

    def added(before: Iv, chance: Iv) -> Iv:
        """Minus the first over the stretches before, and the second over
        those across less those of the windows."""
        parts = [
            -(N[:, t.before] * before[:, t.before]),
            N[:, t.across] * chance[:, t.across],
            -(N[:, t.windows] * chance[:, t.windows]),
        ]
        return _sum(
            Iv(
                np.concatenate([v.lo for v in parts], 1),
                np.concatenate([v.hi for v in parts], 1),
            )
        )

    # At the points
    Z = M.log + a
    z = sizes_of(Z)
    eta = etas_of(z)[0]
    g_s, g_e = a_s + M.s, a_e + M.e
    x = _at_known_ages(f, a, a_s, a_e, rate)
    value = x[0] + added(z, _log_chance(Z)) + Iv(extra)
    D_s, D_e = x[1] + added(z * g_s, eta * g_s), x[2] + added(
        z * g_e, eta * g_e
    )
    S = float(np.sum(rows.nx)) + added(z, eta)
    # All over the cells
    ds = Iv(f.s1 - f.s, f.s2 - f.s)
    de = Iv(cells.e1 - cells.e, cells.e2 - cells.e)[:, None]
    g_s, g_e = a_s + R.s, a_e + R.e
    z = sizes_of(Z + g_s * ds + g_e * de)
    eta, two = etas_of(z)
    ss, se, ee = g_s.square(), g_s * g_e, g_e.square()
    K = (
        x[3] + added(z * (ss + R.ss), eta * R.ss + two * ss),
        x[4] + added(z * (se + R.se), eta * R.se + two * se),
        x[5] + added(z * (ee + R.ee), eta * R.ee + two * ee),
    )
    # (without what is a square times a number below 0: on a wide cell that
    # is a large number of either sign, taken entry by entry)
    seen = np.zeros_like(t.n)
    seen[:, t.windows] = 1.0
    two_ = two * Iv(seen)
    K_ = (
        x[3] + added(z * R.ss, eta * R.ss + two_ * ss),
        x[4] + added(z * R.se, eta * R.se + two_ * se),
        x[5] + added(z * R.ee, eta * R.ee + two_ * ee),
    )
    S_s, S_e = added(z * g_s, two * g_s), added(z * g_e, two * g_e)
    all_S = S + S_s * ds + S_e * de
    bend, far = _least_bend(f, t, z, np.maximum(all_S.hi, -all_S.lo))
    close = np.maximum(all_S.hi, -all_S.lo) <= far * bend
    close |= (far >= 1.0) & (all_S.hi <= far * bend)
    close &= bend > 0
    mu = Iv(np.where(close, bend, 1.0))
    gain = (S.size, S_s.size, S_e.size)
    steps = [_Steps(ds, de, (D_s, D_e), k) for k in (K, K_)]
    most = [(value + v.most(*gain, mu)).hi for v in steps]
    top = np.where(close, np.fmin(*most), np.inf)
    # (or by the slope in the scale: where it falls all over, by what it is;
    # else, where the best scale is not shown to be near, by what it is at
    # some multiples of this one)
    none = np.zeros_like(top)
    plain = np.fmin(*(v.most(none, none, none, _ONE).hi for v in steps))
    back = Iv(np.fmax(-all_S.lo, 0.0))
    other = (value + Iv(plain) + back).hi
    top = np.fmin(top, np.where(all_S.hi <= 0, other, np.inf))
    k = np.flatnonzero(~close[:, 0] & ~bad)
    if k.size:
        more = Iv(_gain(rows, t, z[k], all_S[k], k))
        top[k] = np.fmin(top[k], (value[k] + Iv(plain[k]) + more).hi)
    top = np.where(np.isnan(top) | bad[:, None], np.inf, top)
    by = []
    for D, bends, w, bent in ((D_s, K[0], ds, S_s), (D_e, K[2], de, S_e)):
        h = np.maximum(-w.lo, w.hi)
        less = D.size * h + 0.5 * np.maximum(bends.hi, 0.0) * h**2
        # (where the scale's best is not known to be near, by its slope)
        gain = 0.5 * (bent.size * h) ** 2 / np.maximum(bend, 1e-300)
        by.append(less + np.where(close, gain, bent.size * h))
    return Found(
        value[:, 0],
        top[:, 0],
        by[0][:, 0],
        by[1][:, 0],
        close[:, 0],
        a.lo[:, 0],
        (D_s[:, 0], D_e[:, 0]),
        (K[0][:, 0], K[1][:, 0], K[2][:, 0]),
    )


#: The multiples of the scale at which :func:`_gain` looks at the slope
_ABOVE = np.array([1, 1.2, 1.5, 2, 3, 5, 10, 30, 200, 1e4, 1e7])
_UNDER = np.array([1, 0.8, 0.6, 0.4, 0.2, 0.05, 0])


def _gain(
    rows: WindowRows, t: _Terms, z: Iv, all_S: Iv, cells: Array
) -> Array:
    """The most that any scale adds to what the plane's gives, on cells where
    the stretches have the hazards ``z`` and ``all_S`` is the slope in the
    scale (Theorem 11d (c)). That slope falls as the scale grows: between two
    multiples of it, it is at most what it is at the lower one."""
    n = t.n[cells]
    failed = float(np.sum(rows.nx))
    before, across, windows = (
        Iv(n[:, k]) for k in (t.before, t.across, t.windows)
    )

    def slope(x: float, up: bool) -> Iv:
        """``x`` times it: bounded from above for ``up``, else from below."""
        v = x * z
        low, high = (v.lo, v.hi) if up else (v.hi, v.lo)
        out = _sum(-(before * Iv(low[:, t.before])))
        out = out + _sum(across * _eta_at(low[:, t.across]))
        return out - _sum(windows * _eta_at(high[:, t.windows])) + failed

    def added(multiples: Array, up: bool) -> Array:
        total = np.zeros((cells.size, 1))
        open_ = np.ones((cells.size, 1), bool)
        for k, x in enumerate(multiples[:-1]):
            if up:
                S = slope(x, True).hi
                S = np.fmin(S, all_S.hi) if k == 0 else S
            else:
                S = -slope(x, False).lo
                S = np.fmin(S, -all_S.lo) if k == 0 else S
            open_ &= ~(S <= 0)
            if not np.any(open_):
                return total
            step = Iv(abs(multiples[k + 1] - x)) / Iv(x)
            total = np.where(open_, (Iv(total) + Iv(S) * step).hi, total)
        return np.where(open_ & up, np.inf, total)

    return np.maximum(added(_ABOVE, True), added(_UNDER, False))


def _at_known_ages(
    f: _Frame, a: Iv, a_s: Iv, a_e: Iv, rate: bool
) -> "tuple[Iv, ...]":
    """What the log of the hazard adds at the failures at known ages: at the
    points, its slopes there, and its second derivatives all over."""
    r = f.rows
    nx, N = Iv(r.nx), float(np.sum(r.nx))
    none = Iv(np.zeros((f.cells.size, 1)))
    if not r.nx.size:
        return (none,) * 6
    at, all_ = f.y_of(f.middle, r.x), f.y_of(f.whole, r.x)
    y, y1 = _sum(nx * at.y), _sum(nx * at.one)
    Y, Y1, Y2 = (_sum(nx * v) for v in all_)
    bent = f.c_s
    out = [
        N * a + f.c_at * y,
        N * a_s + f.c_s_at * y + f.c_at * y1,
        N * a_e + f.L_at * y,
        2.0 * bent * Y1 + f.c * Y2,
        f.turn * Y + f.L * Y1,
        none,
    ]
    if rate:
        return tuple(out)
    over, over_at = f.b.inverse(), f.b_at.inverse()
    b_s, b_s_at = 1.0 + bent, 1.0 + f.c_s_at
    return (
        out[0] + N * iv_log(f.b_at),
        out[1] + N * (b_s_at * over_at),
        out[2] + N * (f.L_at * over_at),
        out[3] - N * (b_s * over).square(),
        out[4] + N * (f.turn * over - b_s * f.L * over.square()),
        out[5] - N * (f.L * over).square(),
    )


def _least_bend(
    f: _Frame, t: _Terms, z: Iv, slope: Array
) -> "tuple[Array, Array]":
    """The least that minus the second derivative in the scale is from ``1 -
    far`` to ``1 + far`` of the plane's, and a ``far`` that is as a rule
    enough for the ``slope``."""
    r = f.rows
    alone = float(np.sum(r.nx[r.xr < 0]))

    def at(far: Array) -> Array:
        up, down = Iv(1.0 + far), Iv(np.maximum(1.0 - far, 0.0))
        out = Iv(alone) / up.square()
        if r.nx.size:
            seen = Iv(_chi((Iv(z.lo[:, t.windows_x]) * up).lo).lo)
            n = Iv(np.where(r.xr >= 0, r.nx, 0.0))
            out = out + _sum(n * (seen / up.square()))
        if r.nr.size:
            seen = Iv(_chi((Iv(z.lo[:, t.windows_r]) * up).lo).lo)
            big = Iv(z.hi[:, t.across])
            hid = Iv(_chi((big * down).hi).hi) / down.square()
            hid_ = (big.square() / 12.0).hi
            hid_ = np.where(far < 1.0, np.fmin(hid.hi, hid_), hid_)
            shut = (Iv((seen / up.square()).lo) - Iv(hid_)).lo
            open_ = ((1.0 - Iv(_chi((big * up).hi).hi)) / up.square()).lo
            each = np.where(r.rr >= 0, shut, open_) * ~t.full
            out = out + _sum(Iv(r.nr) * Iv(np.fmax(each, 0.0)))
        return out.lo

    far = np.full_like(slope, 0.3)
    bend = at(far)
    for _ in range(2):
        want = 1.1 * slope / np.maximum(bend, 1e-300)
        want = np.clip(np.nan_to_num(want, nan=1e9), 1e-4, 1e9)
        less = at(want)
        good, had = slope <= want * less, slope <= far * bend
        take = np.where(good, ~had | (less > bend), ~had)
        bend, far = np.where(take, less, bend), np.where(take, want, far)
    return bend, far


class _Steps(NamedTuple):
    """The steps from the points of cells to the rest of them, and the slopes
    and second derivatives of what is bounded."""

    ds: Iv
    de: Iv
    D: "tuple[Iv, Iv]"
    K: "tuple[Iv, Iv, Iv]"

    def most(self, s0: Array, k_s: Array, k_e: Array, mu: Iv) -> Iv:
        """The most that ``D t + t K t / 2 + (s0 + k |t|)^2 / (2 mu)`` is over
        the steps ``t``: a quadratic for each sign of them."""
        S, ks, ke = Iv(s0), Iv(k_s), Iv(k_e)
        extra = S * ks / mu, S * ke / mu
        k11 = (self.K[0] + ks.square() / mu).hi
        k22 = (self.K[2] + ke.square() / mu).hi
        both = ks * ke / mu
        out = None
        for u in (1.0, -1.0):
            for v in (1.0, -1.0):
                a = self.ds.hi if u > 0 else -self.ds.lo
                b = self.de.hi if v > 0 else -self.de.lo
                one = _quadratic(
                    (u * self.D[0] + extra[0]).hi,
                    (v * self.D[1] + extra[1]).hi,
                    k11,
                    (u * v * self.K[1] + both).hi,
                    k22,
                    a,
                    b,
                )
                out = one if out is None else np.maximum(out, one)
        last = (S.square() / (2.0 * mu)).hi
        return Iv(out) + Iv(np.nan_to_num(last, nan=np.inf, posinf=np.inf))


def _quadratic(
    d1: Array,
    d2: Array,
    k11: Array,
    k12: Array,
    k22: Array,
    a: Array,
    b: Array,
) -> Array:
    """The most that ``d1 x + d2 y + (k11 x^2 + 2 k12 x y + k22 y^2) / 2`` is
    for an ``x`` from 0 to ``a`` and a ``y`` from 0 to ``b``: where its slope
    is 0, or on an edge."""

    def value(x: Array, y: Array) -> Array:
        out = d1 * x + d2 * y + 0.5 * k11 * x * x + k12 * x * y
        return out + 0.5 * k22 * y * y

    def best(d: Array, k: Array, end: Array) -> Array:
        bent = -d / np.where(k < 0, k, -1.0)
        ends = np.where(d + 0.5 * k * end > 0, end, 0.0)
        return np.clip(np.where(k < 0, bent, ends), 0.0, end)

    none = np.zeros(np.broadcast_shapes(d1.shape, a.shape))
    out = none
    for x in (none, a + none):
        out = np.maximum(out, value(x, best(d2 + k12 * x, k22, b)))
    for y in (none, b + none):
        out = np.maximum(out, value(best(d1 + k12 * y, k11, a), y))
    det = k11 * k22 - k12 * k12
    bent = (det > 0) & (k11 < 0)
    safe = np.where(bent, det, 1.0)
    x, y = (d2 * k12 - d1 * k22) / safe, (d1 * k12 - d2 * k11) / safe
    inside = bent & (x >= 0) & (x <= a) & (y >= 0) & (y <= b)
    out = np.where(inside, np.maximum(out, value(x, y)), out)
    size = np.abs(d1) * a + np.abs(d2) * b + np.abs(k12) * a * b
    size = size + np.abs(k11) * a * a + np.abs(k22) * b * b
    # (each of the steps above is right to some digits of the terms)
    out = out + 1e-13 * size
    return np.where(np.isnan(out), np.inf, out)
