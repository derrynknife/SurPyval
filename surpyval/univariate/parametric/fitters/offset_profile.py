r"""Every peak of a likelihood with an offset, for the families whose
likelihood has no highest point with one (:mod:`.no_ceiling`): the Weibull,
the LogNormal and the LogLogistic, on exact failures, units still running and
units found failed by an age; and for the Weibull on intervals too, on
inspection data, and on failures and running units with late entry. It is
proven how many peaks there are, that
there is none, or that a fit is on the highest (:func:`highest_peak`).

It takes longer than most fits (some 0.3 to 3 seconds for up to 200 different
ages, and in proportion to them beyond), so no fit runs it unasked.

One number is left
------------------
Let the offset be ``v`` before the first exact failure, the age of a unit be
``w`` from the offset, and ``z = a + b log w``. For a given ``v`` the
log-likelihood is strictly concave in ``(a, b)`` (:mod:`.concave`), so it has
one highest point at most there. Call its value ``P(v)``, the profile. The
best ``(a, b)`` moves smoothly with ``v``, so the slope of the whole
log-likelihood is zero exactly where that of ``P`` is, and a peak of one is a
peak of the other. All peaks are found by the signs of the slope of ``P`` over
``0 < v < inf``.

Three charts
------------
With ``d`` the age from the first failure, that range is covered by

- *far* (:class:`_Far`): ``s = 1 / v`` from 0 to 1, with ``y = log(1 + s d) /
  s`` in place of ``log w``. It is ``d`` at ``s = 0``: the limit of the family
  as the offset runs off (a Gumbel, a Normal, a Logistic) is an ordinary point.
- *near* (:class:`_Near`): ``q = -log v`` from 0 on, with ``y = log w``.
- *the corner* (:class:`_Corner`): ``e = 1 / q`` down to 0, with ``y = e log
  w``, which tends to -1 for the first failure and to 0 for every later row.
  Beside what a law of ``z`` adds, ``P`` has the terms ``R log e + n1 / e``,
  less ``log w`` for each later failure, for ``R`` failures of which ``n1`` at
  the first age. With ``A`` the most that the slope in ``e`` of the law's part
  is on ``0 <= e <= E`` the slope of ``P`` is at most ``(R E - n1 + E^2 A) /
  e^2``: where that is below 0, ``P`` rises all the way to the first failure
  from ``q = 1 / E`` on.

In each, ``(a, b)`` is scaled with it: a change of coordinates, which moves no
peak.

A cell
------
On a cell of a chart, with ``s`` its middle, the best ``(a, b)`` at ``s`` is
found by Newton's method, and the line ``t(s') = t + T (s' - s)`` along which
it moves from there. Let ``e`` be the distance from that line, in standard
errors at the middle. For ``e`` of at most ``r``, and all over the cell, each
row's ``z``, its movement along the line and the first and second derivative
of its term are bounded from their values at the ends, as each is monotone
(:mod:`.offset_cells`). Summed over the rows these bound

- ``m``, the least that the log-likelihood curves down in ``e``;
- ``k``, the most that its slope in ``e`` changes along the line, for a step
  of 1; and
- its second derivative along the line, between ``B1`` and ``B2``.

With ``f`` the slope in ``e`` at the middle (rounding, and what Newton's
method left), the slope at ``e = 0`` is at most ``f + k h`` on the cell, ``h``
half its width. Where ``(f + k h) / m < r`` the slope points inwards all round
the circle of that radius, so the best ``(a, b)`` is inside it, for each ``s'``
of the cell. It exists, then, and is the only one. The second derivative of
``P`` is between ``B1`` and ``B2 + k^2 / m``, and its slope is that at the
middle with these times ``h`` added.

So on each cell the slope of ``P`` is shown to have one sign, or to only rise
or only fall, or the cell is halved. The signs at the ends of the cells of the
second kind then say whether it turns there, once, or not at all. Where that
settles every cell, all turns are known.

A unit running before the first failure
---------------------------------------
As the offset passes the age of such a unit its term, ``log S(z)`` with ``z``
running to minus infinity, goes to 0 and stays there. Its derivatives in ``v``
need not be bounded, but its slopes in ``(a, b)`` are, and small, and it only
raises ``P`` as the offset comes in (:func:`_as_it_passes`).

How far below the highest peak a fit is
---------------------------------------
On the stretch where ``P`` curves down by ``B`` or more, a point at which its
slope is ``g`` is at most ``g^2 / (2 B)`` below its top, and ``f^2 / (2 m)``
for its own ``(a, b)``. That gives a ceiling for every peak, from a point next
to it, and the fit is below the highest of them by no more than its own
log-likelihood is.

A known hazard ratio ``h`` is a shift of ``a`` for a Weibull. For the others a
failure is one and ``h - 1`` units still running, and a unit still running is
``h`` of them: so for ``h >= 1`` and no unit found failed by an age.

Rounding: every bound is the end of a range that holds the exact number
(:mod:`.offset_cells`), from the ages as they are stored. Ages so near the
first failure's that the ranges grow too wide leave the question open.

Open: windows that end, late entry together with intervals or units found
failed, a limited share, zeros, held parameters, and intervals and late entry
for the other families.

How many peaks
--------------
There is no limit to it for any of the three families, with exact failures
alone: for every ``K`` some data have ``K`` or more (``docs/proofs/
offsets_mixtures.rst``, Theorems 6 to 7a). Four ages give a Weibull two, and
four others a LogLogistic; eight, with units still running, give a LogLogistic
three, each just before the age of such a unit (``test_offset_profile.py``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.enclosures import Iv, iv_log, iv_log1p, trusted

from .concave import family_of, kinds_of_data
from .offset_cells import (
    _cells,
    _Corner,
    _Far,
    _Found,
    _Middle,
    _Near,
    _point,
    _Rows,
    _solved,
    _spans,
    _within,
)
from .offset_ends import falls_to_the_first, rises_to_the_first
from .offset_kinks import BEND, CORNER
from .offset_late import above_one, below_one
from .offset_pairs import Pairs
from .offset_pairs import value as pairs_value
from .share_proof import _FAMILIES

_Array = npt.NDArray


def _signs(found: _Found) -> _Array:
    """1 where the profile rises all over a cell, -1 where it falls, 2 and -2
    where its slope only rises or only falls, 0 where none is shown. (And
    ``_LOW`` where the best shape is below 1 all over it, for data with late
    entry; and those of :mod:`.offset_kinks` at an age that is passed.)"""
    (a, b), (c, d) = found.slope, found.bend
    with np.errstate(all="ignore"):
        out = np.select([a > 0, b < 0, c > 0, d < 0], [1, -1, 2, -2], 0)
        out = np.where((out == 0) & (found.kink > 0), found.kink, out)
    return np.where(found.ok, out, 0).astype(int)


#: The sign of a cell on which every shape of a peak would be below 1
_LOW = 3


def _covered(
    rows: _Rows, chart: Any, edges: _Array, start: _Array, budget: list
) -> "tuple[_Array, _Array, _Array, _Array] | None":
    """``(low, high, sign, best (a, b) at the middle)`` of cells that cover
    ``edges``, each with a sign (:func:`_signs`); ``None`` where the work
    runs out."""
    low, high = edges[:-1], edges[1:]
    t = start
    done: list = []
    turn = 0
    while low.size:
        # (a cell of few rows takes no less time than one of 100)
        budget[0] -= low.size * max(rows.kind.size, 100)
        if budget[0] < 0:
            return None
        middle = 0.5 * (low + high)
        t = _solved(rows, chart, t, middle)
        found = _cells(rows, chart, low, high, t)
        sign = _signs(found)
        if rows.late:
            low_shape = below_one(rows, chart is _Far, low, high)
            sign = np.where(low_shape, _LOW, sign)
        ok = sign != 0
        turn += 1
        if turn >= _HALVED and not np.all(ok):
            return None
        done.append((low[ok], high[ok], sign[ok], t[ok]))
        low, high, middle, t = low[~ok], high[~ok], middle[~ok], t[~ok]
        if np.any(high - low < 1e-13 * (1.0 + high)):
            return None
        low, high = np.r_[low, middle], np.r_[middle, high]
        t = np.r_[t, t]
    parts = [np.concatenate([one[i] for one in done]) for i in range(4)]
    order = np.argsort(parts[0])
    return tuple(part[order] for part in parts)  # type: ignore


def _path(rows: _Rows, chart: Any, s: _Array, t: _Array) -> _Array:
    """The best ``(a, b)`` at each of ``s``, each from the one before."""
    out = np.empty((len(s), 2))
    for i in range(len(s)):
        t = _solved(rows, chart, t[None], s[i : i + 1])[0]
        out[i] = t
    return out


#: The most times that a cell is halved. (Next to the age of a running unit, or
#: of an entry, the slope changes with a root of the time to it, so where it is
#: near 0 there the cells have to be small.)
_HALVED = 44
#: The most rows times cells worked through
_WORK = 4_000_000


#: What the unit of ages is multiplied with where the offset passes some
_UNEVEN = 1.0 + 1.0 / (8.0 * np.pi)


class _Data(NamedTuple):
    """The rows, with their ages measured from the first failure, ``first``,
    in units of ``unit``. ``shift`` is what a known hazard ratio adds to the
    ``a`` of an extreme value law."""

    rows: _Rows
    #: The ages as they were given
    x: _Array
    first: float
    unit: float
    shift: float
    hr: float
    #: What the rows leave out of the log-likelihood of a unit that failed
    left_out: Iv
    #: The way from the family's parameters to ``a + b log(age)`` and back
    to: Callable
    back: Callable
    #: The ages of the pairs as they were given, and the counts
    between: "tuple[_Array, _Array, _Array] | None" = None

    def rest(self) -> Iv:
        """The log-likelihood in the data's unit less that of the rows, whose
        ages are in ``unit``: that, and what the rows leave out."""
        return self.rows.failures * (self.left_out - iv_log(Iv(self.unit)))


def _read(dist: Any, data: Any, hr: float) -> "_Data | None":
    """The data, where the module's argument is for them."""
    family = family_of(dist)
    if family not in ("Weibull_", "LogNormal_", "LogLogistic_"):
        return None
    kinds = kinds_of_data(data, (-np.inf, np.inf))
    some = {"exact", "right", "left"}
    if family == "Weibull_":
        some.add("interval")
        if kinds <= {"exact", "right", "entry"}:
            some.add("entry")
    if not kinds <= some or not kinds & {"exact", "interval"}:
        return None
    failed, running, by = (
        np.asarray(n, dtype=float) for n in (data.n_o, data.n_r, data.n_l)
    )
    ages = [data.x_o, data.x_r, data.x_l]
    counts = [Iv(failed), Iv(running), Iv(by)]
    kind, shift, left_out = [0, 1, -1], 0.0, Iv(0.0)
    if hr != 1 and family == "Weibull_":
        shift = float(np.log(hr))
    elif hr != 1:
        # A failure adds the hazard and hr times the log survival: as itself
        # and hr - 1 units still running
        if hr < 1 or by.size:
            return None
        ages.append(data.x_o)
        counts[1] = hr * counts[1]
        counts.append((Iv(hr) - 1.0) * failed)
        kind.append(1)
        left_out = iv_log(Iv(hr))
    late = np.isfinite(data.tl_unique)
    if np.any(late):
        ages.append(data.tl_unique[late])
        counts.append(-Iv(np.asarray(data.n_t_unique, dtype=float)[late]))
        kind.append(1)
    # (the first age by which a unit is known to have failed)
    exact_first = np.min(data.x_o, initial=np.inf)
    by_first = np.min(np.concatenate([data.x_l, data.x_ir]), initial=np.inf)
    first = float(min(exact_first, by_first))
    if by_first <= exact_first and family != "Weibull_":
        return None
    x = np.concatenate(ages).astype(float)
    d = x - first
    kinds_ = np.repeat(kind, [v.size for v in ages])
    ends = np.asarray(data.x_ir, dtype=float) - first
    unit = float(np.max(np.concatenate([d, ends])))
    if not 0 < unit < np.inf:
        return None
    if np.any(d < 0) or np.any(np.asarray(data.x_il) < first):
        # (ages at equal steps are on no edge of a cell then)
        unit *= _UNEVEN
    # One failure age that explains every row, as those still running stopped
    # by it: a law can gather there, whatever the offset
    later = np.any(d[kinds_ == 0] > 0), np.any(np.asarray(data.x_il) > first)
    if not any(later) and not np.any(np.asarray(data.x_r) > first):
        return None
    if exact_first > first and not any(later):
        # (no failure at an age, nor between two after the first)
        return None
    name, _, to, back = _FAMILIES[family]
    apart = (Iv(x) - first) / unit
    at_first = x == first
    rows = _Rows(
        name,
        Iv(np.where(at_first, 0.0, apart.lo), np.where(at_first, 0, apart.hi)),
        Iv(
            np.concatenate([n.lo for n in counts]),
            np.concatenate([n.hi for n in counts]),
        ),
        kinds_,
        _pairs_of(data, first, unit) if ends.size else None,
        not np.all(np.isfinite(np.asarray(data.t, dtype=float)[:, 0])),
    )
    early = np.unique(np.concatenate([x, np.asarray(data.x_il, dtype=float)]))
    before = (Iv(early[early < first]) - first) / unit
    if np.any(before.hi[:-1] >= before.lo[1:]):
        # (ages too close to each other, next to the first failure's size)
        return None
    between = (
        np.asarray(data.x_il, dtype=float),
        np.asarray(data.x_ir, dtype=float),
        np.asarray(data.n_i, dtype=float),
    )
    return _Data(
        rows,
        x,
        first,
        unit,
        shift,
        hr,
        left_out,
        to,
        back,
        between if ends.size else None,
    )


def _pairs_of(data: Any, first: float, unit: float) -> Pairs:
    """The units found failed between two ages."""
    low, high, n = (
        Iv(np.asarray(v, dtype=float))
        for v in (data.x_il, data.x_ir, data.n_i)
    )

    def since(x: Iv) -> Iv:
        d, at = (x - first) / unit, x.lo == first
        return Iv(np.where(at, 0.0, d.lo), np.where(at, 0.0, d.hi))

    return Pairs(since(low), since(high), (high - low) / unit, n)


def _start(rows: _Rows) -> _Array:
    """An ``(a, b)`` to look from, far out."""
    exact = rows.kind == 0
    d, n = rows.d.mid, rows.n.mid[exact]
    if not n.size and rows.pairs is not None:
        d = np.r_[d, rows.pairs.high.mid]
    mean = float(np.average(d[exact], weights=n)) if n.size else 0.0
    sd = 0.0
    if n.size:
        sd = float(np.sqrt(np.average((d[exact] - mean) ** 2, weights=n)))
    if not sd > 0:
        # (one failure age: from every row)
        if rows.pairs is not None:
            d = np.r_[rows.d.mid, rows.pairs.high.mid]
        mean, sd = float(np.mean(d)), float(np.std(d))
    return np.array([-mean / sd, 1.0 / sd])


def is_read_here(dist: Any, data: Any, hr: float = 1.0) -> bool:
    """Whether the module's argument is for ``dist`` and ``data``."""
    return trusted() and _read(dist, data, hr) is not None


class _Turn(NamedTuple):
    """A stretch of offsets on which the profile turns once."""

    chart: Any
    low: float
    high: float
    #: The best ``(a, b)`` at its middle
    t: _Array
    peak: bool
    #: Whether the offset passes an age on it: it falls from there on, and the
    #: peak is at the age itself (``CORNER``) or before it
    kink: int = 0


def _cover(rows: _Rows) -> "tuple[list[_Turn], int] | None":
    """Every place where the profile turns, from the furthest offset to the
    first failure, and 1 where it rises as the offset comes in from minus
    infinity, or -1; ``None`` where that is not settled."""
    exact = rows.kind == 0
    R = rows.failed
    d = rows.d.mid
    n1 = float(np.sum(rows.n.mid[exact & (d == 0)]))
    if n1 == 0:
        # (found failed by it: the best shape falls as slowly as 1 / q)
        n1 = float(np.sum(rows.n.mid[(rows.kind == -1) & (d == 0)]))
        if rows.pairs is not None:
            n1 += float(np.sum(rows.pairs.n.mid[rows.pairs.high.hi == 0]))
    if rows.pairs is not None:
        R += float(np.sum(rows.pairs.n.mid))
    budget = [_WORK]
    # Far out, to an offset one unit before the first failure
    s = np.linspace(0.0, 1.0, 9)
    path = _path(rows, _Far, 0.5 * (s[1:] + s[:-1]), _start(rows))
    far = _covered(rows, _Far, s, path, budget)
    if far is None:
        return None
    # (log(1 + d) is log(d + exp(0)): the two charts are the same there)
    t = _path(rows, _Far, np.array([1.0]), path[-1])[0]
    q = [0.0]
    for _ in range(12):
        most = max(1.5 * q[-1], 1.5 * R / n1, 6.0, q[-1] + 4.0)
        while q[-1] < most:
            q.append(q[-1] + max(0.25, 0.08 * q[-1]))
        if rows.late:
            last = np.array(q[-1:]), np.array([np.inf])
            if below_one(rows, False, *last)[0]:
                break
        elif rows.bounded:
            if falls_to_the_first(rows, q[-1]):
                break
        elif rows.pairs is not None:
            if rises_to_the_first(rows, q[-1]):
                break
        elif _corner_rises(rows, q[-1]):
            break
    else:
        return None
    at = np.array(q)
    path = _path(rows, _Near, 0.5 * (at[1:] + at[:-1]), t)
    near = _covered(rows, _Near, at, path, budget)
    if near is None:
        return None
    found = _turns(rows, _Far, far), _turns(rows, _Near, near)
    if found[0] is None or found[1] is None:
        return None
    if found[0][2] * found[1][1] < 0:
        # (an age that is passed just where the charts meet)
        return None
    return found[0][0] + found[1][0], found[0][1]


def _turns(
    rows: _Rows, chart: Any, cells: tuple
) -> "tuple[list[_Turn], int, int] | None":
    """The turns on ``cells`` (:func:`_covered`) of a chart, and the signs of
    the slope at its two ends, 0 where one is not known."""
    low, high, sign, t = cells
    at = np.append(low, high[-1])
    # A turn is on a cell on which the slope only rises or only falls, or
    # between two that disagree, and then at the kink of an age that is passed
    known = np.zeros(len(at), int)
    one = np.abs(sign) == 1
    known[:-1][one] = sign[one]
    kink = (sign == CORNER) | (sign == BEND)
    last = np.where(one, sign, np.where(kink, -1, 0))
    if np.any((last != 0) & (known[1:] == -last)):
        return None
    known[1:][last != 0] = last[last != 0]
    two = np.abs(sign) == 2
    asked = np.append(two | kink, False) | np.append(False, two)
    asked &= known == 0
    asked[0] |= known[0] == 0 and sign[0] != _LOW
    if np.any(asked):
        s = at[asked]
        where = _solved(rows, chart, np.r_[t, t[-1:]][asked], s)
        known[asked] = _signs(_cells(rows, chart, s, s, where))
    if np.any(np.abs(known[asked]) != 1):
        return None
    turned = np.flatnonzero(two & (known[1:] != known[:-1]))
    # (between two different signs the slope passes 0, and only once where it
    # only falls, or only rises; between two that are the same it does not)
    turns = [
        _Turn(chart, float(low[i]), float(high[i]), t[i], bool(known[i] > 0))
        for i in turned
    ]
    for i in np.flatnonzero(kink):
        stretch = chart, float(low[i]), float(high[i]), t[i]
        if known[i] < 0 and sign[i] == CORNER:
            # (it falls, turns, and rises to the age)
            turns.append(_Turn(*stretch, False))
        if known[i] > 0 or sign[i] == CORNER:
            turns.append(_Turn(*stretch, True, int(sign[i])))
    return turns, int(known[0]), int(known[-1])


def _corner_rises(rows: _Rows, q: float) -> bool:
    """Whether the profile rises all the way from the offset ``exp(-q)``
    before the first failure to it."""
    at_0 = rows.d.hi == 0
    others = float(np.min(rows.d.size[~at_0]))
    e = Iv(1.0) / q
    if q < 4.0 or np.exp(-q) > 0.999e-3 * others:
        return False
    low, high = np.array([0.0]), np.array([float(e.hi)])
    t = _solved(rows, _Corner, np.array([[0.0, 1.0]]), 0.5 * high)
    found = _cells(rows, _Corner, low, high, t)
    if not found.ok[0]:
        return False
    first = rows.n[at_0 & (rows.kind == 0)].sum()
    most = Iv(max(float(found.slope[1][0]), 0.0))
    return bool((e * rows.failures - first + e.square() * most).hi < 0)


class Peak(NamedTuple):
    """A peak: the offset, the parameters and the log-likelihood there."""

    gamma: float
    params: "npt.NDArray"
    log_likelihood: float


class Verdict(NamedTuple):
    """What :func:`highest_peak` found."""

    #: How many peaks the likelihood has away from the first failure, with a
    #: shape of ``least_shape`` or more
    peaks: int
    #: Whether the likelihood rises as the offset comes in from minus
    #: infinity: some member is then above the family's limit there
    rises_from_the_limit: bool
    #: The offset and the parameters of the highest peak, if there is one
    gamma: "float | None" = None
    params: "npt.NDArray | None" = None
    log_likelihood: "float | None" = None
    #: The most that the given fit (else the highest peak, as it is given
    #: here) is below the highest peak, in log-likelihood; ``None`` where it
    #: is not known to be next to it
    short_by: "float | None" = None
    #: All of them, the highest first
    tops: "tuple[Peak, ...]" = ()
    #: The least that the log-likelihood of that fit is, whatever the rounding
    least: float = -np.inf
    #: Whether the likelihood has an upper limit over every shape: the higher
    #: of its peaks and of the family's limit as the offset runs off
    bounded: bool = False
    #: The least shape of the peaks that are counted: 1 for data with late
    #: entry, where one can be below it, and else 0
    least_shape: float = 0.0


def _at_the_top(rows: _Rows, turn: _Turn) -> "tuple[float, _Array]":
    """Where on a peak's stretch the slope is 0, and the best ``(a, b)``."""
    low, high, t = turn.low, turn.high, turn.t[None]
    s = 0.5 * (low + high)
    for _ in range(60):
        at = np.array([s])
        t = _solved(rows, turn.chart, t, at)
        if _point(rows, turn.chart, t, at).slope.mid[0] > 0:
            low = s
        else:
            high = s
        s = 0.5 * (low + high)
        if high - low <= 1e-15 * (1.0 + abs(high)):
            break
    return s, _solved(rows, turn.chart, t, np.array([s]))[0]


def _at_an_age(rows: _Rows, turn: _Turn) -> "tuple[_Rows, _Turn, float]":
    """The rows where the offset is past the age that it passes on a peak's
    stretch, the part of the chart that the age itself is known to be on, and
    the age."""
    at = np.array([turn.low]), np.array([turn.high])
    ages, pairs = [], rows.pairs
    passed = turn.chart.reached(rows.d, *at)[1]
    if passed is not None:
        ages.append(rows.d[passed.some[0]])
    if pairs is not None:
        through = turn.chart.reached(pairs.low, *at)[1]
        if through is not None:
            ages.append(pairs.low[through.some[0]])
    first = next(one for one in ages if one.lo.size)[0:1]
    behind = (rows.d.lo == first.lo) & (rows.kind == 1)
    d, n, kind = rows.d[~behind], rows.n[~behind], rows.kind[~behind]
    if pairs is not None:
        some = pairs.low.lo == first.lo
        high = pairs.high[some]
        d = Iv(np.r_[d.lo, high.lo], np.r_[d.hi, high.hi])
        more = pairs.n[some]
        n = Iv(np.r_[n.lo, more.lo], np.r_[n.hi, more.hi])
        kind = np.r_[kind, np.full(int(some.sum()), -1)]
        pairs = Pairs(*(v[~some] for v in pairs)) if not some.all() else None
    v = (-first).inverse() if turn.chart is _Far else -iv_log(-first)
    here = turn._replace(low=float(v.lo[0]), high=float(v.hi[0]))
    rest = rows._replace(d=d, n=n, kind=kind, pairs=pairs)
    return rest, here, float(first.mid[0])


class _Top(NamedTuple):
    """A peak that was found: its stretch, where the slope is about 0 and the
    best ``(a, b)``, the log-likelihood there, the most that the peak is above
    that, and the age that it is at, if it is at one."""

    turn: _Turn
    s: float
    t: _Array
    height: Iv
    above: Iv
    age: "float | None" = None


def _top_of(rows: _Rows, turn: _Turn) -> _Top:
    if turn.kink == CORNER:
        # (at the age, and so on the rows without those last seen by it)
        rest, here, age = _at_an_age(rows, turn)
        low, high = np.array([here.low]), np.array([here.high])
        s = 0.5 * (here.low + here.high)
        t = _solved(rest, turn.chart, turn.t[None], np.array([s]))
        slope = _cells(rest, turn.chart, low, high, t).slope
        most = Iv(float(np.max(np.abs([v[0] for v in slope]))))
        above = most * (Iv(here.high) - here.low)
        above = above + _across(rest, turn.chart, s, t[0])[1]
        height = _height(rest, turn.chart, s, t[0])
        return _Top(turn, s, t[0], height, above, age)
    s, best = _at_the_top(rows, turn)
    height = _height(rows, turn.chart, s, best)
    if not turn.kink:
        return _Top(turn, s, best, height, _below(rows, turn, s, best))
    # The slope falls up to the age, and is below 0 beyond it: so from a point
    # where it is above 0 the peak is no further than either, and no higher
    # than by that slope
    end = min(turn.high, _at_an_age(rows, turn)[1].high)
    above = Iv(np.inf, np.inf)
    for step in 10.0 ** np.arange(-14, -5):
        at = np.array([max(s - step * (1.0 + abs(s)), turn.low)])
        t = _solved(rows, turn.chart, best[None], at)
        found = _cells(rows, turn.chart, at, at, t)
        if found.ok[0] and found.slope[0][0] > 0:
            above = Iv(float(found.slope[1][0])) * (Iv(end) - float(at[0]))
            above = above + _across(rows, turn.chart, float(at[0]), t[0])[1]
            above = above + _height(rows, turn.chart, float(at[0]), t[0])
            above = Iv((above - height).hi).clip(low=0.0)
            break
    return _Top(turn, s, best, height, above)


def _height(rows: _Rows, chart: Any, s: float, t: _Array) -> Iv:
    """The log-likelihood at a point of a chart (ages in ``rows``'s unit)."""
    at = np.array([s])
    use = chart.reached(rows.d, at, at)[0]
    z = Iv(t[0]) + t[1] * chart.ages(rows.d, at, at).y
    term = rows.value(z)
    term = Iv(np.where(use, term.lo, 0.0), np.where(use, term.hi, 0.0))
    failed = rows.kind == 0
    logs = chart.logs(rows.d[failed], at)
    out = (term * rows.n).sum() + rows.failures * iv_log(Iv(float(t[1])))
    if rows.pairs is not None:
        spans = _spans(rows.pairs, chart, at, at)
        b = Iv(np.array([float(t[1])]))[:, None]
        between = pairs_value(Iv(t[0]) + b * spans.high.y, spans.width(b))
        out = out + (between * rows.pairs.n).sum()
    # (b in the far chart is the shape over s, and the density over 1 + s d)
    return (out - (logs * rows.n[failed]).sum())[0]


def highest_peak(
    dist: Any,
    data: Any,
    fitted: "tuple[float, npt.ArrayLike] | None" = None,
    hr: float = 1.0,
) -> "Verdict | None":
    """The peaks of the likelihood of ``dist`` with an offset on ``data``, all
    parameters free, and how far below the highest of them the ``fitted``
    offset and parameters can be; ``None`` where that is not settled, or the
    data are not among those of the module.

    Examples
    --------
    >>> from surpyval import SurpyvalData, Weibull
    >>> from surpyval.univariate.parametric.fitters.offset_profile import (
    ...     highest_peak,
    ... )
    >>> data = SurpyvalData([12, 15, 17, 18, 20, 21, 22, 25, 26, 30, 35])
    >>> found = highest_peak(Weibull, data)
    >>> found.peaks, round(found.gamma, 3), found.params.round(3).tolist()
    (1, 10.539, [12.76, 1.807])
    >>> data = SurpyvalData([12, 12.1, 12.3, 12.8, 14, 16, 20, 31])
    >>> highest_peak(Weibull, data).peaks
    0
    """
    known = _read(dist, data, hr) if trusted() else None
    if known is None:
        return None
    rows = known.rows
    with np.errstate(all="ignore"):
        try:
            covered = _cover(rows)
        except np.linalg.LinAlgError:
            return None
        if covered is None:
            return None
        turns, starts = covered
        tops = [_top_of(rows, turn) for turn in turns if turn.peak]
        least_shape = 0.0
        if rows.late:
            least_shape = 1.0
            sides = [_side_of_one(rows, one.turn, one.s) for one in tops]
            if 0 in sides:
                return None
            tops = [one for one, side in zip(tops, sides) if side > 0]
        if not tops:
            return Verdict(
                *(0, starts > 0),
                bounded=rows.bounded,
                least_shape=least_shape,
            )
        tops.sort(key=lambda one: -float(one.height.mid))
        rest = known.rest()
        peaks = tuple(_in_own_unit(known, one, rest) for one in tops)
        best = peaks[0]
        fitted = best[:2] if fitted is None else fitted
        short, least = None, _least(known, fitted)
        if _is_on(known, tops[0].turn, fitted):
            above = [float((one.height + one.above).hi) for one in tops]
            short = float((Iv(max(above)) + rest).hi) - least
            short = max(short * (1.0 + 1e-15), 0.0)
            short = short if np.isfinite(short) else None
    return Verdict(
        *(len(tops), starts > 0, *best, short, peaks, least),
        *(rows.bounded, least_shape),
    )


def _side_of_one(rows: _Rows, turn: _Turn, s: float) -> int:
    """1 where the shape of the peak on the stretch ``turn``, found at ``s``,
    is shown to be above 1, -1 where it is below, and 0 where neither is."""
    chart, half = turn.chart, turn.high - turn.low
    low, high = turn.low, turn.high
    for _ in range(12):
        at = np.array([low]), np.array([high])
        if above_one(rows, chart is _Far, *at)[0]:
            return 1
        if below_one(rows, chart is _Far, *at)[0]:
            return -1
        # Closer to it, where the slope still has its two signs at the ends
        half *= 0.1
        ends = np.array([max(s - half, turn.low), min(s + half, turn.high)])
        t = _solved(rows, chart, np.stack([turn.t, turn.t]), ends)
        signs = _signs(_cells(rows, chart, ends, ends, t))
        inner = (signs[0] == 1 or ends[0] == turn.low) and (
            signs[1] == -1 or ends[1] == turn.high
        )
        if not inner:
            return 0
        low, high = float(ends[0]), float(ends[1])
    return 0


def _in_own_unit(known: _Data, top: _Top, rest: Iv) -> Peak:
    """A peak in the data's own unit."""
    gap, a, b = _from_chart(top.turn.chart, top.s, top.t)
    gamma = known.first - known.unit * gap
    if np.spacing(known.first) > 1e-9 * known.unit * gap:
        gamma, a, b = _on_a_number(known, top, gamma)
    params = known.back(a - b * np.log(known.unit) - known.shift, b)
    if top.age is not None:
        # (that age, as it was given)
        ages = known.x
        if known.between is not None:
            ages = np.r_[ages, known.between[0]]
        gamma = ages[np.argmin(np.abs(ages - gamma))]
    return Peak(float(gamma), np.array(params), float((top.height + rest).mid))


def _on_a_number(
    known: _Data, top: _Top, gamma: float
) -> "tuple[float, float, float]":
    """The offset next to a peak's ``gamma`` that the profile is highest at,
    with its ``a`` and ``b``, among the numbers of a computer: the peak can be
    closer to the first failure than they are to one another."""
    found = []
    ends = np.nextafter(gamma, -np.inf), np.nextafter(gamma, np.inf)
    for at in (ends[0], gamma, ends[1]):
        gap = (known.first - at) / known.unit
        if gap > 0:
            s = -float(np.log(gap))
            t = _solved(known.rows, _Near, top.t[None], np.array([s]))[0]
            height = float(_height(known.rows, _Near, s, t).mid)
            found.append((height, float(at), float(t[0]), float(t[1])))
    return max(found)[1:]


def _from_chart(
    chart: Any, s: float, t: _Array
) -> "tuple[float, float, float]":
    """The offset's distance from the first failure and ``a`` and ``b`` of
    ``a + b log(age)``, from a point of a chart."""
    if chart is _Far:
        # (a + b log(1 + s d) / s, and log(1 + s d) = log(age) + log(s))
        shape = float(t[1]) / s
        return 1.0 / s, float(t[0]) + shape * float(np.log(s)), shape
    return float(np.exp(-s)), float(t[0]), float(t[1])


def _is_on(
    known: _Data, turn: _Turn, fitted: "tuple[float, npt.ArrayLike]"
) -> bool:
    """Whether the fit's offset is on the stretch ``turn`` about a peak, or a
    little to its side where the profile curves down all the same."""
    gap = (known.first - float(fitted[0])) / known.unit
    if not gap > 0:
        return False
    s = 1.0 / gap if turn.chart is _Far else -float(np.log(gap))
    # (by more than the rounding of ``s``)
    room = 1e-12 * (1.0 + abs(s))
    if turn.low + room <= s <= turn.high - room:
        return True
    low, high = min(turn.low, max(s - room, 0.0)), max(turn.high, s + room)
    if high - low > 3.0 * (turn.high - turn.low):
        return False
    rows, chart = known.rows, turn.chart
    middle = np.array([0.5 * (low + high)])
    found = _cells(
        rows,
        chart,
        np.array([low]),
        np.array([high]),
        _solved(rows, chart, turn.t[None], middle),
    )
    return bool(found.ok[0] and found.bend[1][0] < 0)


def _below(rows: _Rows, turn: _Turn, s: float, t: _Array) -> Iv:
    """The most that the point ``(s, t)`` of a chart is below the peak on the
    stretch ``turn``, which it is on: by the slope of the profile there and
    the least that the profile curves, and by how far its ``(a, b)`` is from
    the best (infinite where that is not known)."""
    low, high = np.array([turn.low]), np.array([turn.high])
    middle = _solved(rows, turn.chart, turn.t[None], 0.5 * (low + high))
    whole = _cells(rows, turn.chart, low, high, middle)
    slope, across = _across(rows, turn.chart, s, t)
    if not (whole.ok[0] and turn.low <= s):
        return Iv(np.inf, np.inf)
    if whole.bend[1][0] < 0:
        along = 0.5 * slope.square() / -Iv(float(whole.bend[1][0]))
    else:
        # (that it curves down there is known from when the stretch was found)
        along = slope * (Iv(turn.high) - turn.low)
    return along + across


def _across(rows: _Rows, chart: Any, s: float, t: _Array) -> "tuple[Iv, Iv]":
    """The most that the profile's slope at ``s`` is, either way, and the most
    that the point ``(s, t)`` is below the best ``(a, b)`` there; infinite
    where that is not known to be next to it."""
    at = np.array([s])
    parts = _Middle(rows, chart, at, at, t[None])
    r = parts.r
    some, need = _within(rows, parts, np.array([0]), r)
    # (the bend is given as endless at an age that is passed, or about to be:
    # then ``need`` has the slopes of what those units add too)
    if not need[0] < r[0] or not some[3, 0] < 1e300:
        return Iv(np.inf, np.inf), Iv(np.inf, np.inf)
    # (need is the slope in (a, b) over the least curvature)
    return (
        Iv(float(np.max(np.abs(some[:2, 0])))),
        0.5 * Iv(float(parts.start[0])) * float(need[0]),
    )


def far_out(known: _Data) -> "tuple[float, float]":
    """The least and the most that the highest log-likelihood of the family's
    limit is, as the offset runs off (the start of the far chart): infinite
    where that is not known. (Both minus infinity where its hazard would fall
    with the age: then the best with a constant hazard is above all that have
    one that rises.)"""
    rows = known.rows
    start = np.array([0.0])
    if rows.late and below_one(rows, True, start, start)[0]:
        return -np.inf, -np.inf
    with np.errstate(all="ignore"):
        try:
            t = _solved(rows, _Far, _start(rows)[None], np.array([0.0]))[0]
        except np.linalg.LinAlgError:
            return -np.inf, np.inf
        top = _height(rows, _Far, 0.0, t) + known.rest()
        most = float((top + _across(rows, _Far, 0.0, t)[1]).hi)
    if not np.isfinite(most):
        return -np.inf, np.inf
    return float(top.lo), most


def _least(known: _Data, fitted: "tuple[float, npt.ArrayLike]") -> float:
    """The least that the log-likelihood of the fit can be, whatever the
    rounding."""
    gamma, params = float(fitted[0]), np.asarray(fitted[1], dtype=float)
    one, two = Iv(float(params[0])), Iv(float(params[1]))
    if known.rows.name == "normal":
        b = two.inverse()
        a = -one * b
    else:
        a, b = -two * iv_log(one), two
    a = a + (iv_log(Iv(known.hr)) if known.shift else 0.0)
    rows = known.rows
    # (a unit that was last seen before the offset says nothing)
    seen = known.x > gamma
    if np.any(~seen & (rows.kind != 1)):
        return -np.inf
    y = iv_log(Iv(np.where(seen, known.x, gamma + 1.0)) - gamma)
    term = rows.value((a + b * y)[None])[0]
    failed = rows.kind == 0
    term = Iv(np.where(seen, term.lo, 0.0), np.where(seen, term.hi, 0.0))
    out = (term * rows.n).sum() - (y[failed] * rows.n[failed]).sum()
    out = out + rows.failures * (iv_log(b) + known.left_out)
    if known.between is not None:
        out = out + _least_between(*known.between, gamma, a, b)
    return float(out.lo)


def _least_between(
    low: _Array, high: _Array, n: _Array, gamma: float, a: Iv, b: Iv
) -> Iv:
    """What the pairs add to it."""
    if np.any(high <= gamma):
        return Iv(-np.inf, np.inf)
    both = low > gamma
    last = Iv(high) - gamma
    at = Iv(np.where(both, low, high)) - gamma
    way = b * iv_log1p((Iv(high) - np.where(both, low, high)) / at)
    way = Iv(np.where(both, way.lo, 800.0), np.where(both, way.hi, 800.0))
    return (pairs_value(a + b * iv_log(last), way) * n).sum()
