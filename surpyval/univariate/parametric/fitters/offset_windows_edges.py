r"""The edges of the Weibulls with an offset and a shape of 1 or more, on data
in windows: what the likelihood can be at most as the shape grows, and as the
law comes close to one that is level over all ages; and the data on which it
has no upper limit. :mod:`.offset_windows` has the cells in between.

(``docs/proofs/offsets_mixtures.rst``, Theorems 11c, 11f and 11g.)
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.enclosures import (
    Iv,
    choose,
    iv_exp,
    iv_expm1,
    iv_log,
    iv_log1p,
)

from .offset_windows import (
    Cells,
    WindowRows,
    _Frame,
    _hull,
    _log_chance,
    _sum,
    _ys,
    etas_of,
)

Array = npt.NDArray
_ZERO, _ONE = Iv(0.0), Iv(1.0)
#: ``-log(1 - 1/e)``: a stretch with a hazard of 1 or less has at least this
#: share of it as its chance
_ROOM = (-iv_log(1.0 - iv_exp(Iv(-1.0)))).hi


def one_age(rows: WindowRows) -> "bool | None":
    """Whether one age explains every row: with all the failures just there,
    each is as likely as can be (Theorem 11c). ``True`` where the likelihood
    then rises with the shape for as long as that grows: without limit where a
    unit failed at a known age, and towards a chance of 1 for every row where
    that age is within all the ranges. ``None`` where it is on the end of one,
    of which that is not shown, and ``False`` where no age does."""
    m = rows.d.lo.size
    # (the ages are the odd places, and what is between them the even ones)
    count = np.zeros(2 * m + 2)
    total = 0

    def mark(first: Array, last: Array, keep: Array) -> None:
        good = keep & (first <= last)
        np.add.at(count, first[good], 1)
        np.add.at(count, last[good] + 1, -1)

    r = rows
    runs = np.full(r.nu.shape, -1)
    for low, p, q, high, n in (
        (r.xl, r.x, r.x, r.xr, r.nx),
        (r.rl, r.rp, r.rq, r.rr, r.nr),
        (r.ul, r.up, runs, runs, r.nu),
    ):
        total += n.size
        none, end = np.zeros_like(low), np.full_like(low, 2 * m)
        start = np.where(p >= 0, 2 * p + 1, 0)
        start = np.maximum(start, np.where(low >= 0, 2 * low + 2, 0))
        last = np.where(q >= 0, 2 * q + 1, 2 * m)
        mark(none, 2 * low + 1, (low >= 0) & (p == low))
        mark(2 * high + 2, end, (high >= 0) & (q == high))
        mark(start, last, np.ones(n.shape, bool))
    explains = np.cumsum(count)[: 2 * m + 1] >= total
    if not np.any(explains):
        return False
    return True if r.nx.size or np.any(explains[::2]) else None


def closes_at_first(rows: WindowRows) -> "bool | None":
    """Whether the likelihood rises without limit as the offset closes on the
    first age by which a unit is known to have failed, at a shape of 1
    (Theorem 11c): units failed just then, and were seen only if they had by
    then, and they are more than those found failed by then that would have
    been seen later too. ``None`` where there are such, but not more, and
    ``False`` where there are none."""
    at, r = rows.first, rows
    close = float(np.sum(r.nx[(r.x == at) & (r.xr == at)]))
    held = float(np.sum(r.nr[(r.rq == at) & (r.rr != at)]))
    if not close:
        return False
    return True if close > held else None


def corner(rows: WindowRows, cells: Cells) -> Array:
    """The most on cells that ``b = 0`` is on, where a unit that was watched
    from the start failed at a known age, or between two (Theorem 11g)."""
    with np.errstate(all="ignore"):
        f, r = _Frame(rows, cells, False), rows
        b0, s = Iv(f.b.hi), Iv(f.s1, f.s2)
        out = Iv(np.zeros((cells.size, 1)))
        if r.nx.size:
            x = f.y_of(f.whole, r.x).y
            gap = f.between(np.maximum(r.xl, 0), r.x)[1].y
            seen = np.broadcast_to(r.xl < 0, x.lo.shape)
            less = np.where(r.xr < 0, 1.0, 0.0)
            late = Iv(np.where(seen, 1.0, np.maximum(gap.lo, 0.0))).inverse()
            each = choose(seen, iv_log(b0) - less, iv_log(late + b0))
            out = out + _sum(r.nx * (each - s * x))
        if r.nr.size:
            use = (r.rl < 0) & (r.rp >= 0)
            gap = f.between(np.maximum(r.rp, 0), r.rq)[1].y
            most = iv_log(iv_expm1(b0 * Iv(np.where(use, gap.hi, 1.0))))
            each = Iv(np.where(use, np.minimum(most.hi, 0.0), 0.0))
            out = out + _sum(r.nr * each)
        bad = np.any(f.past | f.passing, axis=1)
        top = out.hi[:, 0]
        return np.where(bad | np.isnan(top), np.inf, top)


class _Places(NamedTuple):
    """The ages and the places ``T`` (where the hazard is 1) on some strips of
    offsets: what bounds every gap between two of them."""

    #: Ends of the ages, and the pieces' ends
    lo: Array
    hi: Array
    T1: Array
    T2: Array
    #: ``y(u) - y(v) >= g(u) - g(v)`` for ``u > v``: of the ages, and of the
    #: pieces' two ends
    g: Iv
    g1: Iv
    g2: Iv
    #: Ages that the offset is past at a strip's start
    gone: Array
    #: The most that ``-s y`` is, at the ages and at the first piece's end
    sy: Array
    sy_first: Array
    #: How much ``y`` falls over the strip, at the ages and the pieces' ends
    move: Array
    move1: Array


def _places(rows: WindowRows, s1: Array, s2: Array, pieces: int) -> _Places:
    d = rows.d
    ages, n = d.mid, d.lo.size
    after = ages[rows.first + 1 :]
    low = 0.5 * (ages[rows.first] + after[0])
    k = np.linspace(0.0, 1.0, max(pieces // 2, 2))
    T = np.concatenate([np.quantile(after, k), low + (after[-1] - low) * k])
    T = np.unique(np.maximum(T, low))
    both = Iv(np.concatenate([d.lo, T]), np.concatenate([d.hi, T]))
    left = both.lo < 0.0
    at1, at2 = (_ys(both, v[:, None], 0).y for v in (s1, s2))
    u1, u2 = Iv(s1[:, None]) * both, Iv(s2[:, None]) * both
    gone = u2.lo <= -1.0
    # (1 / (1 + s v) grows with s before the middle, and falls after it)
    g = choose(both.hi <= 0.0, at1, choose(left, _hull(at1, at2), at2))
    sy = -iv_log1p(Iv(np.where(left, np.where(gone, 0.0, u2.lo), u1.lo)))
    most = np.where(gone, np.inf, sy.hi)
    move = np.where(gone, np.inf, np.maximum((at1 - at2).hi, 0.0))
    pad = np.zeros((s1.size, 1))

    def ends(v: Array, before: bool) -> Array:
        parts = [pad, v[:, n:]] if before else [v[:, n:], pad]
        return np.concatenate(parts, 1)[:, :, None]

    return _Places(
        d.lo,
        d.hi,
        np.concatenate([[-np.inf], T])[:, None],
        np.concatenate([T, [np.inf]])[:, None],
        g[:, :n],
        Iv(ends(g.lo, True), ends(g.hi, True)),
        Iv(ends(g.lo, False), ends(g.hi, False)),
        u1.lo[:, :n] <= -1.0,
        most[:, :n],
        most[:, n],
        move[:, :n],
        ends(move, True),
    )


class _Total:
    """What the rows add up to at most, how fast that falls in ``b``, and how
    fast as the place goes down to the offset: a row a strip, a column a
    piece."""

    def __init__(self, shape: "tuple[int, int]") -> None:
        self.top, self.fall, self.push = (np.zeros(shape) for _ in range(3))

    def add(self, n: Array, top: Array, fall: Array, push: Array) -> None:
        count = Iv(n)
        self.top = (Iv(self.top) + (count * Iv(top)).sum()).hi
        self.fall = (Iv(self.fall) + (count * Iv(fall)).sum()).lo
        self.push = (Iv(self.push) + (count * Iv(push)).sum()).lo


def large_shapes(
    rows: WindowRows, s1: Array, s2: Array, least: Array, pieces: int = 40
) -> Array:
    """The most that the log-likelihood is on each strip of offsets, from
    ``s1`` to ``s2``, for any ``b`` of ``least`` or more and any scale
    (Theorem 11f): infinite where that is not shown."""
    with np.errstate(all="ignore"):
        at = _places(rows, s1, s2, pieces)
        total = _Total((s1.size, at.T1.size))
        b = Iv(least[:, None, None])
        near = _known_ages(rows, at, s2, b, total)
        r, none = rows, np.full(rows.nu.shape, -1)
        _ranges(at, b, total, r.rl, r.rp, r.rq, r.rr, r.nr)
        _ranges(at, b, total, r.ul, r.up, none, none, r.nu)
        ok = (Iv(least)[:, None] * Iv(total.fall)).lo >= float(np.sum(r.nx))
        ok[:, 0] &= (Iv(least) * Iv(total.push[:, 0])).lo >= (Iv(s2) * near).hi
        top = np.where(ok & ~np.isnan(total.top), total.top, np.inf)
        return np.max(top, axis=1)


def _pick(v: Iv, at: Array) -> Iv:
    return Iv(v.lo[:, None, at], v.hi[:, None, at])


def _since(at: _Places, b: Iv, lo: Array, hi: Array) -> Iv:
    """The least that ``1 - e^{-b (y(hi) - y(lo))}`` is, over pieces."""
    none = ((lo < 0) | at.gone[:, lo])[:, None]
    gap = np.maximum((_pick(at.g, hi) - _pick(at.g, lo)).lo, 0.0)
    gap = Iv(np.where(none, 1.0, gap))
    return choose(none, _ONE, Iv((-iv_expm1(-(b * gap))).lo))


def _last(at: _Places, high: Array) -> Iv:
    """The least that ``g`` is at the place or the window's end, whichever is
    first."""
    g = np.minimum(at.g1.lo, _pick(at.g, high).lo)
    return Iv(np.where(high >= 0, g, at.g1.lo))


def _known_ages(
    rows: WindowRows, at: _Places, s2: Array, b: Iv, total: _Total
) -> float:
    """Adds the failures at known ages, and gives how many of them are before
    the first place."""
    r = rows
    if not r.nx.size:
        return 0.0
    under, over = at.hi[r.x] < at.T1, at.lo[r.x] > at.T2
    part = _since(at, b, r.xl, r.x)
    drop = np.maximum((_last(at, r.xr) - _pick(at.g, r.x)).lo, 0.0)
    drop = Iv(np.where(under, drop, 0.0))
    rise = Iv(np.where(over, (_pick(at.g, r.x) - at.g2).lo, 0.0).clip(0.0))
    zeta = Iv(np.where(over, (Iv(iv_exp(b * rise).lo) * part).lo, 0.0))
    eta = etas_of(zeta)[0]
    each = iv_log(b) - iv_log(part)
    sy = at.sy[:, None, r.x]
    # Before the place: the gap to it, or to the window's end, counts
    room = np.where(r.xr >= 0, _ROOM, 0.0)
    move = np.where(
        r.xr >= 0, np.maximum(at.move[:, None, r.xr], at.move1), at.move1
    )
    less = (Iv(s2[:, None, None]) * (Iv(move) - Iv(at.g.lo[:, None, r.x]))).hi
    less = np.where(at.lo[r.x] < 0.0, less, sy)
    before = (each + room + Iv(less) - b * drop).hi
    after = (each + Iv(sy) + iv_log(eta)).hi
    top = np.where(under, before, after)
    # The first piece, up to a place between the first age and the next
    T = at.T2[0, 0]
    near = (r.x == rows.first) & (r.xr != rows.first)
    near &= (at.hi[r.x] < T) & ((r.xr < 0) | (at.lo[r.xr] >= T))
    first = (each + _ROOM + Iv(at.sy_first[:, None, None])).hi
    top[:, 0] = np.where(near, first[:, 0], top[:, 0])
    push = np.where(over, np.maximum((zeta - 1.0 + eta).lo, 0.0), 0.0)
    fall = np.where(under, drop.lo, (Iv(push) * rise).lo)
    total.add(r.nx, top, fall, push)
    return float(np.sum(r.nx[near]))


def _ranges(
    at: _Places,
    b: Iv,
    total: _Total,
    low: Array,
    p: Array,
    q: Array,
    high: Array,
    n: Array,
) -> None:
    """Adds the units that failed between two ages, or ran on."""
    if not n.size:
        return
    under = (q >= 0) & (q != high) & (at.hi[q] < at.T1)
    over = (p >= 0) & (p != low) & (at.lo[p] > at.T2)
    drop = np.maximum((_last(at, high) - _pick(at.g, q)).lo, 0.0)
    drop = Iv(np.where(under, drop, 0.0))
    rise = Iv(np.where(over, (_pick(at.g, p) - at.g2).lo, 0.0).clip(0.0))
    risen = (Iv(iv_exp(b * rise).lo) * _since(at, b, low, p)).lo
    zeta = Iv(np.where(over, risen, 0.0))
    early = np.minimum(_log_chance(-(b * drop)).hi + _ROOM, 0.0)
    top = np.where(under, early, -zeta.lo)
    eta = etas_of(Iv(iv_exp(-(b * drop)).hi))[0]
    fall = np.where(under, (eta * drop).lo, (zeta * rise).lo)
    total.add(n, top, fall, zeta.lo)
