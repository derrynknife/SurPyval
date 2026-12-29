"""What shows that a likelihood-ratio bound of a model with an offset goes no
further, and that the estimate's own piece of the region goes that far
(``docs/proofs/offset_bounds.rst``, whose names are used here).

The bounded quantity is held at a value just past the end that was found. Then
one free number ``x`` is left at each offset, and the standard value of each
row is ``z = x g + h``, with ``g`` and ``h`` functions of the offset alone:

- a survival, a chance of failure, a cumulative hazard or a quantile
  (:class:`AtTime`): ``x`` is the shape ``b``, ``g`` the log of the row's age
  over that of the time, and ``h`` the standard value held;
- the place, ``log alpha`` or ``mu`` (:class:`AtPlace`): ``x = b``, ``g`` the
  log of the age less the place, ``h = 0``;
- the shape (:class:`AtShape`): ``x`` is the constant, ``g = 1`` and ``h = b
  log age``.

Minus the log-likelihood is convex in ``x``. :func:`clears` covers the offsets
with cells and has a floor under it on each (Theorem 2 of the page), whatever
``x``. :func:`wall` has one at a single offset, whatever ``a`` and ``b``
(Theorem 1), and :func:`joined` a ceiling on a path (Theorem 3).

Every number that is claimed is the end of a range that holds the exact one
(``utils.enclosures``). A unit still running whose age the offset comes near or
passes on a cell is left out of a floor, as it only adds to minus the
log-likelihood, and is put at its most in a ceiling.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq

from surpyval.univariate.parametric.fitters._line_laws import (
    LOGISTIC,
    NORMAL,
    SMALLEST,
)
from surpyval.univariate.parametric.fitters._offset_twos import (
    Twos,
    log_p,
    terms,
)
from surpyval.univariate.parametric.fitters.offset_cells import (
    _KINDS,
    _Far,
    _hull,
    _Near,
    _pick,
    _Rows,
)
from surpyval.utils.enclosures import Iv, iv_log, trusted

Array = npt.NDArray

_NUMBERS = {"smallest": SMALLEST, "normal": NORMAL, "logistic": LOGISTIC}

#: The most times a cell is halved; and the most rows times cells looked at,
#: and the most cells, before a proof is given up: about 4 seconds. (Over some
#: 2,800 proofs, and some with up to 4,900 rows, none took more than 280,000
#: and 1,300.)
_HALVED, _WORK, _CELLS = 26, 800_000, 2_500
#: From which standard value on the best free number is not next to it
_STEEP = 6.0
#: The sizes about the best ``x`` to look within, in its own standard errors
_RADII = (0.05, 0.3, 1.0)


class Data(NamedTuple):
    """The rows, as ``offset_cells`` has them, and what the likelihood has
    beside them: the unit of the ages, for each failure."""

    rows: _Rows
    unit: float
    first: float
    #: Those that failed between two ages
    twos: "Twos | None" = None

    @property
    def size(self) -> int:
        twos = 0 if self.twos is None else self.twos.n.lo.size
        # (each of them takes about eight of the others' time)
        return int(self.rows.kind.size + 8 * twos)

    def after_first(self, x: float) -> Iv:
        """A time, from the first failure, in the unit."""
        apart: Iv = (Iv(np.array([x])) - self.first) / self.unit
        return apart


def data_of(
    name: str,
    exact: Any,
    right: Any,
    left: Any,
    first: float,
    unit: float,
    two: Any = None,
) -> "Data | None":
    """From pairs of times and counts: failed at a time, still running, and
    found failed. ``first`` is the first failure's; ``two`` has the two times
    and the counts of those that failed between them."""
    if not trusted():
        return None
    x = np.concatenate([one[0] for one in (exact, right, left)])
    n = np.concatenate([one[1] for one in (exact, right, left)])
    kinds = np.repeat([0, 1, -1], [len(o[0]) for o in (exact, right, left)])
    apart = (Iv(x) - first) / unit
    zero = x == first
    d = Iv(np.where(zero, 0.0, apart.lo), np.where(zero, 0.0, apart.hi))
    if np.any(d.lo[kinds != 1] < 0):
        return None
    twos = None
    if two is not None and len(two[2]):
        low, high = Iv(two[0]), Iv(two[1])
        d_1, wide = (low - first) / unit, (high - low) / unit
        at_0 = two[0] == first
        d_1 = Iv(np.where(at_0, 0.0, d_1.lo), np.where(at_0, 0.0, d_1.hi))
        if not np.all(wide.lo > 0):
            return None
        twos = Twos(name, d_1, wide, Iv(two[2]))
    return Data(_Rows(name, d, Iv(n), kinds), unit, first, twos)


# -- what is held -------------------------------------------------------------


class _On(NamedTuple):
    """``g`` and ``h`` of each row on cells, and their first two derivatives
    in the chart's own coordinate."""

    g: "tuple[Iv, Iv, Iv]"
    h: "tuple[Iv, Iv, Iv]"


#: Numbers above the log of the most that a law's density is, and of the most
#: that ``z`` times it is, for each of the three
_MOST, _MOST_BY_Z = -0.9, -1.38


def _each_failure(data: Data, level: float) -> Iv:
    """What is left of ``level`` for a failure, with the log of the unit."""
    return Iv(level) / data.rows.failures - iv_log(Iv(data.unit))


class AtTime:
    """The standard value ``z`` held at the time ``d`` from the first
    failure."""

    shape = True

    def __init__(self, z: float, d: Iv) -> None:
        self.z, self.d = z, d

    def on(self, chart: Any, ages: Any, low: Array, high: Array) -> _On:
        own = chart.ages(self.d, low, high)
        zero = Iv(0.0)
        parts = tuple(a - b for a, b in zip(ages, own))
        return _On(parts, (Iv(self.z), zero, zero))

    def there(self, chart: Any, low: Array, high: Array) -> Array:
        """The cells on which the time is after the offset throughout."""
        out: Array = chart.reached(self.d, low, high)[0][:, 0]
        return out


def next_to(data: Data, held: AtTime, gap: float) -> float:
    """A floor under minus the log-likelihood, with what is ``held``, at every
    offset before that time by ``gap`` or less, in the unit (Lemma 2)."""
    rows, law = data.rows, _KINDS[data.rows.name][0]
    failed = rows.kind == 0
    d, n = rows.d[failed], rows.n[failed]
    # Where -log c - log g(z + c) is about least: 1 / c is minus the score
    c = np.geomspace(1e-3, 1e3, 4001)
    least = -np.log(c) - _NUMBERS[rows.name].log_g(held.z + c)
    c_ = Iv(float(c[np.nanargmin(np.where(np.isfinite(least), least, 1e300))]))
    s = -law.first(held.z + c_)
    if not s.lo > 0:
        return -np.inf
    each = iv_log(s) + 1.0 - law.value(held.z + c_) - s * c_
    after = d - held.d
    far = iv_log(after / gap)
    if not np.all(far.lo > 0):
        return -np.inf
    total = (iv_log(after) + iv_log(far) + each + iv_log(Iv(data.unit))) * n
    return float(total.sum().lo)


class AtPlace:
    """The log of an age, in units, held as the place."""

    shape = True

    def __init__(self, place: Iv) -> None:
        self.place = place

    def on(self, chart: Any, ages: Any, low: Array, high: Array) -> _On:
        zero = Iv(0.0)
        y, y1, y2 = ages
        return _On((y - self.place, y1, y2), (zero, zero, zero))

    def there(self, chart: Any, low: Array, high: Array) -> Array:
        return np.ones(len(low), dtype=bool)

    def furthest(self, data: Data, level: float) -> float:
        """The log of a gap, in units, from which on minus the log-likelihood
        is above ``level`` whatever ``b`` (Lemma 1)."""
        least = _each_failure(data, level) + _MOST_BY_Z
        place = float(self.place.mid)

        def over(gap: float) -> float:
            return float(np.log(gap - place) + gap - least.mid)

        # (both rise with the gap)
        far = max(place + 1.0, float(least.mid)) + 1.0
        near = place + 1e-12 * (1.0 + abs(place))
        gap = brentq(over, near, far) + 1e-3 if over(near) < 0 else far
        shown = iv_log(Iv(gap) - self.place) + gap
        return float(gap) if shown.lo > least.hi else np.inf


class AtShape:
    """The shape ``b`` held."""

    shape = False

    def __init__(self, b: float) -> None:
        self.b, self.log_b = b, iv_log(Iv(b))

    def on(self, chart: Any, ages: Any, low: Array, high: Array) -> _On:
        zero = Iv(0.0)
        y, y1, y2 = ages
        one = Iv(np.ones(y.shape))
        return _On((one, zero, zero), (self.b * y, self.b * y1, self.b * y2))

    there = AtPlace.there

    def furthest(self, data: Data, level: float) -> float:
        """``AtPlace.furthest``, whatever the constant (Lemma 1)."""
        least = _each_failure(data, level) + _MOST + self.log_b
        return float(least.hi) + 1e-3


# -- the best of the free numbers, as a start ---------------------------------


def _terms(rows: _Rows, z: Array) -> "tuple[Array, Array]":
    """The slope of each row's term in ``z`` and minus its second, as
    numbers."""
    law, kind = _NUMBERS[rows.name], rows.kind
    one, two = np.empty_like(z), np.empty_like(z)
    failed = kind == 0
    one[:, failed] = law.score(z[:, failed])
    two[:, failed] = law.bend(z[:, failed])
    for some, log, sign in (
        (kind == 1, law.log_sf, -1.0),
        (kind == -1, law.log_ff, 1.0),
    ):
        at = z[:, some]
        p = np.exp(law.log_g(at) - log(at))
        one[:, some] = sign * p
        two[:, some] = p * (p - sign * law.score(at))
    return one, two


def _between(law: Any, z: Array, D: Array) -> "tuple[Array, Array, Any]":
    """The densities at two values ``D`` apart over the chance between them,
    and minus the second derivative of its log where the two move by what is
    asked, as numbers."""
    log = law.log_range(z, D)
    a, b = np.exp(law.log_g(z) - log), np.exp(law.log_g(z + D) - log)

    def bend(u: Array, v: Array) -> Array:
        out: Array = (b * v - a * u) ** 2
        return out - b * law.score(z + D) * v**2 + a * law.score(z) * u**2

    return a, b, bend


def _by_two(
    held: Any, twos: Twos, chart: Any, low: Array, high: Array
) -> "tuple[Any, Any]":
    """``g`` and ``h`` of the first standard value of those between two ages
    and of how far the second is above it, and their derivatives: a pair of
    ranges for each."""
    one = held.on(chart, twos.ages(chart, low, high), low, high)
    apart, zero = twos.apart(chart, low, high), Iv(0.0)
    if held.shape:
        g, h = apart, (zero,) * 3
    else:
        g, h = (zero,) * 3, tuple(held.b * v for v in apart)
    return tuple(zip(one.g, g)), tuple(zip(one.h, h))


def _line(x: Iv, g: Any, h: Any) -> "tuple[Iv, Iv]":
    return x * g[0] + h[0], x * g[1] + h[1]


def _best(data: Data, chart: Any, held: Any, s: Array, x: Array) -> Array:
    """The best ``x`` at each place ``s`` of the chart, from ``x``."""
    rows = data.rows
    ahead = chart.reached(rows.d, s, s)[0]
    on = held.on(chart, chart.ages(rows.d, s, s), s, s)
    g = np.broadcast_to(on.g[0].mid, ahead.shape)
    h = np.broadcast_to(on.h[0].mid, ahead.shape)
    n = np.where(ahead, rows.n.mid, 0.0)
    many = rows.failed if held.shape else 0.0
    twos = data.twos
    if twos is not None:
        by = _by_two(held, twos, chart, s, s)
        G, H = (tuple(v.mid for v in part[0]) for part in by)
    # How far x moves when a standard value moves by 1
    one_of = np.max(np.where(ahead, np.abs(g), 0.0), axis=1)
    if twos is not None:
        ends = np.abs(G[0]), np.abs(G[0] + G[1])
        one_of = np.maximum(one_of, np.max(np.maximum(*ends), axis=1))
    under, over = np.full(len(x), -np.inf), np.full(len(x), np.inf)
    if not held.shape:
        # (a constant that puts the rows where they can be: outside that the
        # chances have no digits)
        there = np.sum(ahead * (h + x[:, None]), axis=1) / ahead.sum(axis=1)
        x = x + np.clip(there, -_STEEP, 2.0) - there
    for _ in range(80):
        z = np.where(ahead, x[:, None] * g + h, 0.0)
        top = np.max(z, axis=1)
        one, two = _terms(rows, z)
        F = -np.sum(one * g * n, axis=1) - many / x
        M = np.sum(two * g * g * n, axis=1) + many / x**2
        if twos is not None:
            z, D = (x[:, None] * a + b for a, b in zip(G, H))
            a, b, c = _between(_NUMBERS[rows.name], z, D)
            ends = G[0], G[0] + G[1]
            F = F - np.sum((b * ends[1] - a * ends[0]) * twos.n.mid, axis=1)
            M = M + np.sum(c(*ends) * twos.n.mid, axis=1)
        step = -F / M
        # (convex in x, so the slope tells on which side the best is. From
        # where it is flat a step can go far past it, so a step is held to a
        # few standard errors; and from where it is steep each comes back by
        # about 1 in the standard value, however small those errors are)
        under = np.where(F < 0, np.maximum(under, x), under)
        over = np.where(F > 0, np.minimum(over, x), over)
        # (where it is all but level those errors say nothing)
        most = np.clip(4.0 / np.sqrt(M), 2.0 / one_of, 50.0 / one_of)
        step = np.clip(step, -most, most)
        if held.shape:
            # (one of 100 would take 100 of those: halved until it is near)
            steep = (F > 0) | ~np.isfinite(F)
            step = np.where(steep & (top > _STEEP), -0.5 * x, step)
            step = np.maximum(step, -0.7 * x)
        after = x + step
        out = (after <= under) | (after >= over)
        middle = 0.5 * (under + over)
        after = np.where(out & np.isfinite(middle), middle, after)
        step = np.where(np.isfinite(after), after - x, 0.0)
        x = x + step
        if np.all(np.abs(step) <= 1e-13 * np.abs(x)):
            break
    return x


# -- the floor with one number held (Theorem 2) -------------------------------


def _floor(
    data: Data, chart: Any, held: Any, low: Array, high: Array, x: Array
) -> "tuple[Array, Array]":
    """A floor on each cell, minus infinity where none is shown, with ``x``
    the best at its middle; and minus the log-likelihood there."""
    rows, k = data.rows, len(low)
    n, zero = rows.n, Iv(0.0)
    failed = rows.kind == 0
    N = rows.failures if held.shape else Iv(0.0)
    d, m = rows.d[failed], n[failed]
    s0 = 0.5 * (low + high)
    half = Iv(np.maximum((Iv(high) - s0).hi, (Iv(s0) - low).hi))
    ahead, _ = chart.reached(rows.d, low, high)

    def added(v: Iv) -> Iv:
        return (_pick(ahead, v, zero) * n).sum()

    # At the middle
    on = held.on(chart, chart.ages(rows.d, s0, s0), s0, s0)
    x_ = Iv(x)
    X = x_[:, None]
    z = X * on.g[0] + on.h[0]
    t, u = rows.first(z), rows.bend(z)
    logs = N * iv_log(x_) if held.shape else rows.failures * held.log_b
    logs = logs - rows.failures * iv_log(Iv(data.unit))
    value = (chart.logs(d, s0) * m).sum() - added(rows.value(z)) - logs
    one, _ = chart.own(d, m, s0, s0)
    z1 = X * on.g[1] + on.h[1]
    slope = -added(t * on.g[0]) - (N / x_ if held.shape else 0.0)
    M = added(u * on.g[0].square()) + (N / x_.square() if held.shape else 0.0)
    cross = added(u * z1 * on.g[0]) - added(t * on.g[1])
    moved = added(t * z1)
    twos = data.twos
    if twos is not None:
        G, H = _by_two(held, twos, chart, s0, s0)
        z_, D_ = _line(X, G[0], H[0])
        of, go = terms(rows.name, z_, D_), _line(X, G[1], H[1])
        value = value - twos.total(log_p(rows.name, z_, D_))
        slope = slope - twos.total(of.first(G[0]))
        M = M + twos.total(of.twice(G[0]))
        cross = cross + twos.total(of.bend(G[0], go) - of.first(G[1]))
        moved = moved + twos.total(of.first(go))
        G, H = _by_two(held, twos, chart, low, high)
    T, size = -cross.mid / M.mid, 1.0 / np.sqrt(M.mid)
    known = np.isfinite(T) & np.isfinite(size)
    T, size = np.where(known, T, 0.0), np.where(known, size, 0.0)
    along = slope * T - moved - one
    f = Iv(slope.size)
    floor = np.full(k, -np.inf)
    g, h = held.on(chart, chart.ages(rows.d, low, high), low, high)
    bent = -chart.own(d, m, low, high)[1]
    T_ = Iv(T)
    for radius in _RADII:
        r = Iv(radius * size)
        off = (Iv(np.abs(T)) * half + r).hi
        X_ = x_ + Iv(-off, off)
        ok = X_.lo > 0 if held.shape else np.ones(k, dtype=bool)
        within = Iv(np.where(ok, X_.lo, 1.0), np.where(ok, X_.hi, 1.0))
        X = within[:, None]
        z = X * g[0] + h[0]
        t, u = rows.first(z), rows.bend(z)
        way = T_[:, None] * g[0] + X * g[1] + h[1]
        turn = 2.0 * T_[:, None] * g[1] + X * g[2] + h[2]
        inv = N / within.square() if held.shape else Iv(0.0)
        least = added(u * g[0].square()) + inv
        both = added(u * way * g[0]) - added(t * g[1]) + inv * T_
        bend = added(u * way.square()) - added(t * turn) + bent
        bend = bend + inv * T_.square()
        if twos is not None:
            t_ = T_[:, None]
            of = terms(rows.name, *_line(X, G[0], H[0]))
            go, on_ = _line(X, G[1], H[1]), _line(X, G[2], H[2])
            go = tuple(t_ * a + b for a, b in zip(G[0], go))
            on_ = tuple(2.0 * t_ * a + b for a, b in zip(G[1], on_))
            least = least + twos.total(of.twice(G[0]))
            both = both + twos.total(of.bend(G[0], go) - of.first(G[1]))
            bend = bend + twos.total(of.twice(go) - of.first(on_))
        least = Iv(least.lo)
        most = f + Iv(both.size) * half
        above = Iv(np.maximum(least.lo, 1e-300))
        inside = ok & (least.lo > 0) & ((most / above).hi < r.lo)
        lost = most.square() / (2.0 * above)
        # (the least of s d + bend d^2 / 2 over the cell)
        s = Iv(along.size)
        down = (
            s * half + 0.5 * Iv(np.maximum(-bend.lo, 0.0)) * half.square()
        ).hi
        curve = np.maximum(bend.lo, 1e-300)
        whole = (s.square() / (2.0 * Iv(curve))).hi
        down = np.where(bend.lo > 0, np.minimum(down, whole), down)
        here = (Iv(value.lo) - Iv(lost.hi) - Iv(down)).lo
        floor = np.where(inside & (here > floor), here, floor)
        if inside.all():
            break  # (over a wider stretch the ranges are only wider)
    floor = np.where(held.there(chart, low, high), floor, -np.inf)
    if twos is not None:
        floor = np.where(twos.there(chart, low, high), floor, -np.inf)
    return np.where(np.isnan(floor), -np.inf, floor), value.mid


def clears(
    data: Data,
    chart: Any,
    held: Any,
    edges: Array,
    level: float,
    x: Array,
) -> bool:
    """Whether minus the log-likelihood is shown to be above ``level`` on
    each cell of the chart between ``edges``, with what is ``held``; ``x`` are
    starts for the free number at the cells' middles."""
    low, high, start = edges[:-1], edges[1:], x
    work = cells = 0
    for _ in range(_HALVED):
        work += len(low) * data.size
        cells += len(low)
        if work > _WORK or cells > _CELLS:
            return False
        start = _best(data, chart, held, 0.5 * (low + high), start)
        if not np.all(np.isfinite(start)):
            return False
        floor, value = _floor(data, chart, held, low, high, start)
        if np.any(value <= level):
            return False
        left = ~(floor > level)
        if not left.any():
            return True
        low, high, start = low[left], high[left], start[left]
        middle = 0.5 * (low + high)
        low, high = np.r_[low, middle], np.r_[middle, high]
        start = np.r_[start, start]
    return False


# -- at one offset, whatever a and b (Theorem 1) ------------------------------


def _ages_of(rows: _Rows) -> Any:
    return lambda chart, low, high: chart.ages(rows.d, low, high)


def _moves(
    chart: Any, of: Any, low: Array, high: Array
) -> "tuple[Iv, Iv, Iv]":
    """The log of an age over the first failure's (over the coordinate, in the
    far chart) on cells, and its first two derivatives; ``of`` gives the ages'
    own coordinates there."""
    ages = of(chart, low, high)
    if chart is not _Near:
        return ages.y, ages.y1, ages.y2
    # (log(1 + d e^q) rises with q for a later age and falls for an earlier)
    ends = [of(chart, v, v).y + Iv(v[:, None]) for v in (low, high)]
    return _hull(*ends), ages.y1 + 1.0, ages.y2


def _lines(
    data: Data, chart: Any, q: Array, at: Array, ahead: Array
) -> "tuple[Iv, Iv, Iv]":
    """``y``, and ``z = A + b y`` for ``at`` its ``(A, b)``, with ``y`` as
    ``_moves`` has it; and minus the log-likelihood of the rows that are
    ``ahead``."""
    rows = data.rows
    failed = rows.kind == 0
    y = _pick(ahead, _moves(chart, _ages_of(rows), q, q)[0], Iv(0.0))
    z = Iv(at[:, :1]) + Iv(at[:, 1:]) * y
    b = Iv(at[:, 1])
    of = (_pick(ahead, rows.value(z), Iv(0.0)) * rows.n).sum()
    own = (chart.logs(rows.d[failed], q) * rows.n[failed]).sum()
    each = iv_log(b) - iv_log(Iv(data.unit))
    value = own - of - rows.failures * each
    twos = data.twos
    if twos is not None:
        A_, b_ = Iv(at[:, :1]), Iv(at[:, 1:])
        z_, D_ = _pair_at(twos, chart, q, A_, b_)[:2]
        value = value - twos.total(log_p(rows.name, z_, D_))
    return y, z, value


def _pair_at(
    twos: Twos, chart: Any, q: Array, A: Iv, b: Iv
) -> "tuple[Iv, Iv, Iv, Iv]":
    """The first standard value of those between two ages and how far the
    second is above it, at ``z = A + b y``; and the ``y`` of both."""
    y = _moves(chart, twos.ages, q, q)[0]
    apart = twos.apart(chart, q, q)[0]
    return A + b * y, b * apart, y, apart


def wall(data: Data, q: float, at: Array) -> float:
    """A floor under minus the log-likelihood at the offset ``exp(-q)`` before
    the first failure, over all ``a`` and ``b``; ``at`` is about the best."""
    rows = data.rows
    q_, at = np.array([q]), np.asarray(at, dtype=float).reshape(1, 2)
    ahead = _Near.reached(rows.d, q_, q_)[0]
    n, N = rows.n, rows.failures
    twos = data.twos
    if twos is not None and not twos.there(_Near, q_, q_)[0]:
        return -np.inf

    def added(v: Iv) -> Iv:
        return (_pick(ahead, v, Iv(0.0)) * n).sum()

    y, z, value = _lines(data, _Near, q_, at, ahead)
    t, u = rows.first(z), rows.bend(z)
    b = Iv(at[:, 1])
    # (the slopes and the second slopes in A at the middle c of the ages, and
    # in b)
    c = float((added(u * y).mid / added(u).mid)[0])
    w = y - c
    one, two = -added(t), -added(t * w) - N / b
    first, second = added(u), added(u * w.square()) + N / b.square()
    if twos is not None:
        z_, D_, y_, apart = _pair_at(
            twos, _Near, q_, Iv(at[:, :1]), b[:, None]
        )
        ways = (Iv(1.0), Iv(0.0)), (y_ - c, apart)
        of = terms(rows.name, z_, D_)
        one, two = (
            v - twos.total(of.first(way)) for v, way in zip((one, two), ways)
        )
        first, second = (
            v + twos.total(of.twice(way))
            for v, way in zip((first, second), ways)
        )
    size = 1.0 / np.sqrt([first.mid[0], second.mid[0]])
    slope = (one * size[0]).square() + (two * size[1]).square()
    slope = Iv(_root(slope.hi))
    for r in _RADII:
        off = r * size
        reach = b + Iv(-off[1], off[1])
        if not reach.lo[0] > 0:
            break
        z = Iv(at[:, :1]) + b[:, None] * y
        z = z + Iv(-off[0], off[0]) + Iv(-off[1], off[1]) * w
        u = rows.bend(z)
        aa, ab = added(u), added(u * w)
        bb = added(u * w.square()) + N / reach.square()
        if twos is not None:
            near = z_ + Iv(-off[0], off[0]) + Iv(-off[1], off[1]) * ways[1][0]
            of = terms(rows.name, near, reach[:, None] * apart)
            aa = aa + twos.total(of.twice(ways[0]))
            bb = bb + twos.total(of.twice(ways[1]))
            ab = ab + twos.total(of.bend(*ways))
        aa, bb = aa * size[0] ** 2, bb * size[1] ** 2
        ab = Iv((ab * size[0] * size[1]).size)
        least = np.minimum(aa.lo, bb.lo) * (1.0 - 1e-15)
        mu = Iv((Iv(least) - ab).lo)
        # (within r in both, so within the circle of r)
        if mu.lo[0] > 0 and slope.hi[0] < (0.5 * mu * r).lo[0]:
            low = Iv(value.lo) - slope.square() / (2.0 * mu)
            return float(low.lo[0])
    return -np.inf


def _root(x: Array) -> Array:
    out: Array = np.sqrt(np.maximum(x, 0.0)) * (1.0 + 1e-15)
    return out


# -- a path (Theorem 3) -------------------------------------------------------


def _ceiling(
    data: Data, chart: Any, low: Array, high: Array, at: Array
) -> Array:
    """The most that minus the log-likelihood is on each cell of the chart, on
    the way from the ``(A, b)`` of ``at[0]`` at its start to those of ``at[1]``
    at its end."""
    rows, twos = data.rows, data.twos
    n, N, zero = rows.n, rows.failures, Iv(0.0)
    failed = rows.kind == 0
    d, m = rows.d[failed], n[failed]
    q0 = 0.5 * (low + high)
    half = Iv(np.maximum((Iv(high) - q0).hi, (Iv(q0) - low).hi))
    ahead, passed = chart.reached(rows.d, low, high)

    def added(v: Iv) -> Iv:
        return (_pick(ahead, v, zero) * n).sum()

    # (numbers that say what the way is: no rounding in them matters)
    middle = 0.5 * (at[0] + at[1])
    way = (at[1] - at[0]) / np.where(high > low, high - low, 1.0)[:, None]
    A1, b1 = Iv(way[:, :1]), Iv(way[:, 1:])
    y, z, value = _lines(data, chart, q0, middle, ahead)
    b = Iv(middle[:, 1:])
    z1 = A1 + b1 * y + b * _moves(chart, _ages_of(rows), q0, q0)[1]
    slope = -chart.own(d, m, q0, q0)[0] - added(rows.first(z) * z1)
    slope = slope - N * b1[:, 0] / b[:, 0]
    if twos is not None:
        z_, D_, y, apart = _pair_at(twos, chart, q0, Iv(middle[:, :1]), b)
        turn = _moves(chart, twos.ages, q0, q0)[1]
        wide = twos.apart(chart, q0, q0)[1]
        go = A1 + b1 * y + b * turn, b1 * apart + b * wide
        slope = slope - twos.total(terms(rows.name, z_, D_).first(go))
    # Over the cell
    a_, b_ = (
        Iv(middle[:, i : i + 1])
        + Iv(way[:, i : i + 1]) * Iv(-half.hi, half.hi)[:, None]
        for i in (0, 1)
    )
    if np.any(b_.lo <= 0):
        return np.full(len(low), np.inf)
    y, turn, more = _moves(chart, _ages_of(rows), low, high)
    y = _pick(ahead, y, zero)
    z = a_ + b_ * y
    z1 = A1 + b1 * y + b_ * turn
    bend = -chart.own(d, m, low, high)[1]
    bend = bend + added(rows.bend(z) * z1.square())
    bend = bend - added(rows.first(z) * (2.0 * b1 * turn + b_ * more))
    bend = bend + N * (b1[:, 0] / b_[:, 0]).square()
    if twos is not None:
        y, turn, more = _moves(chart, twos.ages, low, high)
        apart, wide, wider = twos.apart(chart, low, high)
        go = A1 + b1 * y + b_ * turn, b1 * apart + b_ * wide
        on = 2.0 * b1 * turn + b_ * more, 2.0 * b1 * wide + b_ * wider
        of = terms(rows.name, a_ + b_ * y, b_ * apart)
        bend = bend + twos.total(of.twice(go) - of.first(on))
    top = Iv(value.hi) + Iv(slope.size) * half
    top = top + 0.5 * Iv(np.maximum(bend.hi, 0.0)) * half.square()
    if passed is not None:
        # What a unit still running adds rises with z, so it is at its most
        # where its age is
        w = iv_log(Iv(np.where(passed.some, passed.w, 1.0)))
        # (a log of at most 0, in the far chart, times the least scale)
        y = w + Iv(high[:, None]) if chart is _Near else w * passed.scale
        z = a_ + Iv(b_.lo, b_.hi) * Iv(y.hi)
        most = -rows.value(Iv(z.hi))
        top = top + (_pick(passed.some, most, zero) * n).sum()
    out = np.where(np.isnan(top.hi), np.inf, top.hi)
    if twos is not None:
        out = np.where(twos.there(chart, low, high), out, np.inf)
    return out


def joined(
    data: Data,
    chart: Any,
    best: Any,
    ends: "tuple[float, float]",
    level: float,
) -> bool:
    """Whether minus the log-likelihood is shown to be at most ``level`` all
    along a path from one of the two places ``ends`` of the chart to the other;
    ``best`` gives about the best ``(A, b)`` at some places, which it goes
    by."""
    q = np.linspace(min(ends), max(ends), 3)
    low, high = q[:-1], q[1:]
    if not low[0] < high[-1]:
        return True
    work = cells = 0
    for _ in range(_HALVED):
        work += len(low) * data.size
        cells += len(low)
        if work > _WORK or cells > _CELLS:
            return False
        at = best(np.r_[low, high])
        two = np.array([at[: len(low)], at[len(low) :]])
        left = ~(_ceiling(data, chart, low, high, two) <= level)
        if not left.any():
            return True
        low, high = low[left], high[left]
        middle = 0.5 * (low + high)
        low, high = np.r_[low, middle], np.r_[middle, high]
    return False


def most_at(data: Data, chart: Any, q: float, at: Array) -> float:
    """The most that minus the log-likelihood is at one place of the chart and
    the ``(A, b)`` ``at``."""
    q_ = np.array([q])
    at = np.asarray(at, dtype=float).reshape(1, 2)
    # (a cell of no length)
    return float(_ceiling(data, chart, q_, q_, np.array([at, at]))[0])


def held_value(data: Data, held: Any, x: float) -> "tuple[float, float]":
    """The least that minus the log-likelihood is at the limit, an offset of
    minus infinity, with what is ``held``, as a number, and the free number
    there, from ``x``."""
    zero = np.zeros(1)
    best = _best(data, _Far, held, zero, np.array([x]))
    if not np.isfinite(best[0]) or not best[0] > 0:
        return np.inf, x
    value = _floor(data, _Far, held, zero, zero, best)[1]
    return float(value[0]), float(best[0])
