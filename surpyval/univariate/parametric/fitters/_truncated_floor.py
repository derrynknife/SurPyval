"""What shows that a likelihood-ratio bound of a Weibull on truncated data goes
no further, and that the estimate's own range goes that far
(``docs/proofs/truncated_bounds.rst``, whose names are used here).

The cumulative hazard is ``H(x) = exp(phi + b log x)``. Along a straight line
in ``(b, phi)`` the log of the cumulative hazard at each age is linear, and the
log-likelihood is a function of one number ``x``, which need not be concave.
:func:`below` covers the whole of a line with cells and has a ceiling on each,
off the value and the slope in its middle and the greatest second slope on it
(Theorem 1 of the page), and what is beyond the last cells has one of its own
(Theorems 2 and 3). :func:`joined` has a floor on a stretch of a line, off the
values at the two ends of each cell (Theorem 4).

Every number that is claimed is the end of a range that holds the exact one
(``utils.enclosures``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.enclosures import (
    Iv,
    choose,
    exp_ratio_at,
    iv_exp,
    iv_expm1,
    iv_log,
    iv_log1p,
    monotone,
    trusted,
)

Array = npt.NDArray

#: The most rounds of cells, the most cells, and the most ages times cells,
#: before a proof is given up
_ROUNDS, _CELLS, _WORK = 40, 4_000, 10_000_000
#: The first cell about the best place on a line, in its own standard errors,
#: how much wider each is than the one before, and the widest as a share of
#: ``b`` where that is the number along the line
_FIRST, _WIDER, _SHARE = 0.5, 1.5, 0.3
#: The most ages times cells looked at in one go
_AT_ONCE = 200_000


class Rows(NamedTuple):
    """Rows of one kind each, as often as ``n``: known to have failed after
    ``a`` and by ``c`` (at ``c = a`` where ``exact``), in the data because it
    failed after ``l`` and by ``r``. Places in the list of ages; -1 is an age
    of 0, and -2 one of infinity."""

    a: Array
    c: Array
    l: Array  # noqa: E741
    r: Array
    exact: Array
    n: Array


class Data(NamedTuple):
    """The ages over ``unit``, a power of 2, and how often each part of the
    log-likelihood is in it (the page's (1))."""

    unit: float
    age: Array
    rows: Rows
    #: Of the log of ``b``, of ``z`` at each age and of ``H`` there
    of_log: float
    of_z: Array
    of_H: Array
    #: The pairs of ages ``p < q`` (``p`` -1 for an age of 0), and their counts
    p: Array
    q: Array
    of_pair: Array
    #: Of each pair with ``p > 0`` the log of ``q / p``
    apart: Iv
    #: The logs of the ages
    y: Iv
    #: The part that is the same for every member
    rest: Iv

    @property
    def size(self) -> int:
        return len(self.age) + 3 * len(self.p)


def data_of(data: Any) -> Data | None:
    """The rows of a ``SurpyvalData``, ``None`` where the page says nothing of
    them."""
    x, c, n, t = (
        np.asarray(v, dtype=float) for v in (data.x, data.c, data.n, data.t)
    )
    if not trusted() or getattr(data, "w", None) is not None:
        return None
    first, last = (x[:, 0], x[:, 1]) if x.ndim == 2 else (x, x)
    low, high = np.maximum(t[:, 0], 0.0), t[:, 1]
    exact = c == 0
    a = np.where(c == -1, low, np.maximum(first, 0.0))
    b = np.where(c == 1, high, last)
    fair = (low <= a) & (b <= high) & np.where(exact, low < a, a < b)
    if not (np.all(fair) and np.all(n > 0) and np.all(np.isfinite(a))):
        return None
    if np.any(exact & (a <= 0)) or not np.all(np.isin(c, (0, 1, -1, 2))):
        return None
    # (a row that fills its window says nothing)
    says = exact | (a > low) | (b < high)
    parts = np.stack([a, b, low, high])[:, says]
    exact, n = exact[says], n[says]
    ages = np.unique(parts[(parts > 0) & np.isfinite(parts)])
    if not len(ages):
        return None
    unit = 2.0 ** np.round(np.log2(ages[len(ages) // 2]))
    age = ages / unit
    if not np.all((age > 1e-290) & (age < 1e290) & (age * unit == ages)):
        return None
    place = np.searchsorted(ages, np.where(np.isfinite(parts), parts, 0.0))
    place = np.where(parts <= 0, -1, np.where(np.isinf(parts), -2, place))
    kinds, back = np.unique(
        np.vstack([place, exact]).astype(int), axis=1, return_inverse=True
    )
    counts = np.bincount(back.ravel(), weights=n)
    a, c, l, r, known = kinds  # noqa: E741
    rows = Rows(a, c, l, r, known.astype(bool), counts)
    return _counted(unit, age, rows)


def _counted(unit: float, age: Array, rows: Rows) -> Data | None:
    """The parts of (1), each with its count."""
    a, c, l, r, exact, n = rows  # noqa: E741
    of_z, of_H = np.zeros(len(age)), np.zeros(len(age))
    np.add.at(of_z, a[exact], n[exact])
    np.add.at(of_H, a[a >= 0], -n[a >= 0])
    np.add.at(of_H, l[l >= 0], n[l >= 0])
    known, shut = ~exact & (c >= 0), r >= 0
    pairs = np.concatenate(
        [np.stack([a, c])[:, known], np.stack([l, r])[:, shut]], axis=1
    )
    times = np.concatenate([n[known], -n[shut]])
    both, back = np.unique(pairs, axis=1, return_inverse=True)
    of_pair = np.bincount(back.ravel(), weights=times, minlength=both.shape[1])
    p, q = both[:, of_pair != 0]
    of_pair = of_pair[of_pair != 0]
    np.add.at(of_z, q, of_pair)
    after = p >= 0
    of_log = float(np.sum(n[exact]) + np.sum(of_pair[after]))
    low = Iv(age[np.where(after, p, q)])
    apart = iv_log1p((Iv(age[q]) - low) / low)
    if np.any(after & ~(apart.lo > 0)):
        return None
    rest = (of_pair[after] * iv_log(apart[after])).sum()
    y = iv_log(Iv(age))
    return Data(
        unit, age, rows, of_log, of_z, of_H, p, q, of_pair, apart, y, rest
    )


# -- functions of one number --------------------------------------------------
# ``j(v) = log((1 - e^-v) / v)``; its slope times ``v``, and its second slope
# times ``v^2``: each falls, falls and rises throughout (Lemma 1 of the page).


def _j_at(v: Iv) -> Iv:
    return iv_log(exp_ratio_at(0)(v)).clip(high=0.0)


def _slope_at(v: Iv) -> Iv:
    near = v.lo <= 1.0
    small, large = (
        Iv(np.where(near, v.lo, 1.0)),
        Iv(np.where(near, 1.0, v.lo)),
    )
    close = small * exp_ratio_at(1)(small) / exp_ratio_at(0)(small)
    return choose(near, close, large / iv_expm1(large) - 1.0).clip(-1.0, 0.0)


def _bend_at(v: Iv) -> Iv:
    near = v.lo <= 1.0
    small, large = (
        Iv(np.where(near, v.lo, 1.0)),
        Iv(np.where(near, 1.0, v.lo)),
    )
    r = exp_ratio_at(0)(small)
    close = exp_ratio_at(2)(small) / r - (exp_ratio_at(1)(small) / r).square()
    far = large / iv_expm1(large) * (large / -iv_expm1(-large))
    return choose(near, small.square() * close, 1.0 - far).clip(0.0, 1.0)


def _inverse_at(v: Iv) -> Iv:
    """``1 / (e^v - 1)``"""
    return iv_expm1(v).inverse()


def _finite(v: Iv) -> Iv:
    # (each function is next to its limit long before)
    return Iv(np.clip(v.lo, 0.0, 1e300), np.clip(v.hi, 0.0, 1e300))


def j(v: Iv) -> Iv:
    # (no bound below at infinity, where it is minus infinity)
    out = monotone(_j_at, _finite(v), False)
    return Iv(np.where(v.hi > 1e300, -np.inf, out.lo), out.hi)


#: Past this the two slopes are within ``1e-290`` of -1 and of 1, and a number
#: for ``e^v`` can be past the largest
_FAR = 700.0


def j_slope(v: Iv) -> Iv:
    out = monotone(_slope_at, v.clip(0.0, _FAR), False)
    return Iv(np.where(v.hi > _FAR, -1.0, out.lo), out.hi)


def j_bend(v: Iv) -> Iv:
    out = monotone(_bend_at, v.clip(0.0, _FAR))
    return Iv(out.lo, np.where(v.hi > _FAR, 1.0, out.hi))


# -- a line -------------------------------------------------------------------


class Line:
    """The members ``b = b0 + x db``, ``phi = phi0 + x dphi``, where ``phi``
    is ``z`` at the age whose log is ``origin``, or at the age ``held`` of the
    list, whose log a number is not."""

    def __init__(
        self,
        data: Data,
        origin: Any,
        b0: Any,
        db: Any,
        phi0: Any,
        dphi: Any,
        held: int | None = None,
    ) -> None:
        self.data, self.held = data, held
        self.b0, self.db = _one(b0), _one(db)
        self.u = data.y - _one(origin if held is None else data.y[held])
        if held is not None:
            self.u.lo[held] = self.u.hi[held] = 0.0
        self.start = _one(phi0) + self.b0 * self.u
        self.way = _one(dphi) + self.db * self.u
        self.flat = (data.of_z * self.start).sum() + data.rest
        self.rises = (data.of_z * self.way).sum()
        self.after = data.p >= 0
        self.turns = bool(self.db.size.max() > 0)
        some = np.flatnonzero(data.of_H)
        even = len(some) > 0 and np.sum(data.of_H) == 0
        self.level = int(some[0]) if even else None

    def _b(self, x: Iv) -> Iv:
        return self.b0 + x * self.db

    def _parts(self, x: Iv) -> tuple[Iv, Iv, Iv]:
        """``b``, ``H`` at the ages, and ``D`` of the pairs."""
        b, d = self._b(x), self.data
        H = iv_exp(self.start + x * self.way)
        D = H[..., d.q]
        if self.after.any():
            share = (-iv_expm1(-(b * d.apart))).clip(0.0, 1.0)
            none = np.where(self.after, 0.0, 1.0)
            D = D * Iv(np.maximum(share.lo, none), np.maximum(share.hi, none))
        return b, H, D

    def _hazards(self, b: Iv, H: Iv) -> Iv:
        """The sum of ``C H``. Where the ``C`` add to 0 it is also that of
        ``C (H - H_0)``, one ``H_0`` for all, which keeps its digits where
        the ``H`` are large and nearly equal: what is in both ranges."""
        d = self.data
        out = (d.of_H * H).sum()
        if self.level is None:
            return out
        over = iv_expm1(b * (d.y - d.y[self.level]))
        other = H[:, self.level] * (d.of_H * over).sum()
        return Iv(np.fmax(out.lo, other.lo), np.fmin(out.hi, other.hi))

    def j_of(self, x: Iv, b: Iv, D: Iv) -> Iv:
        """``j(D)`` of the pairs. Where ``D`` can be so large that ``1 / D``
        loses its digits, or past the largest number, from its log: ``j(D)`` is
        ``log(1 - e^-D) - log D``."""
        out, past = j(D), D.hi > 1e200
        if not np.any(past):
            return out
        log = (self.start + x * self.way)[..., self.data.q]
        if self.after.any():
            share = (-iv_expm1(-(b * self.data.apart))).clip(0.0, 1.0)
            share = iv_log(choose(self.after, share, Iv(1.0)))
            log = log + share.clip(high=0.0)
        # (what is left out below is nothing next to the rounding)
        far = -log
        low = np.where(past, np.fmax(out.lo, far.lo), out.lo)
        return Iv(low, np.where(past, np.fmin(out.hi, far.hi), out.hi))

    def value(self, x: Iv, log: bool = True) -> Iv:
        """The log-likelihood at ranges ``x`` (a column), without the log of
        ``b`` where not ``log``."""
        d, (b, H, D) = self.data, self._parts(x)
        out = self.flat + x[:, 0] * self.rises + self._hazards(b, H)
        if log and d.of_log:
            out = out + d.of_log * iv_log(b)[:, 0]
        if len(d.p):
            inside = d.of_pair * self.j_of(x, b, D)
            out = out + inside.sum()
            if self.after.any():
                v = (b * d.apart)[:, self.after]
                out = out + (d.of_pair[self.after] * j(v)).sum()
        return out

    def slope(self, x: Iv) -> Iv:
        """Its slope."""
        d, (b, H, D) = self.data, self._parts(x)
        out = self.rises + (d.of_H * (self.way * H)).sum()
        over = self.db * b.inverse()
        if self.turns and d.of_log:
            out = out + d.of_log * over[:, 0]
        if len(d.p):
            by, _ = self._moves(b)
            out = out + (d.of_pair * (j_slope(D) * by)).sum()
            if self.turns and self.after.any():
                v = (b * d.apart)[:, self.after]
                more = (d.of_pair[self.after] * j_slope(v)).sum()
                out = out + more * over[:, 0]
        return out

    def _moves(self, b: Iv) -> tuple[Iv, Iv]:
        """The first and the second slope of ``D``, over ``D``."""
        d = self.data
        at_q = self.way[d.q]
        one, two = at_q, at_q.square()
        if self.turns and self.after.any():
            at_p = self.way[np.where(self.after, d.p, d.q)]
            share = monotone(_inverse_at, (b * d.apart).clip(0.0), False)
            share = self.db * d.apart * share
            zero = ~self.after
            share = Iv(
                np.where(zero, 0.0, share.lo), np.where(zero, 0.0, share.hi)
            )
            one, two = one + share, two + (at_q + at_p) * share
        return one, two

    def bend(self, x: Iv) -> Array:
        """A number above its second slope on each of the ranges ``x``."""
        d, (b, H, D) = self.data, self._parts(x)
        out = (d.of_H * (self.way.square() * H)).sum()
        if self.turns:
            over = (self.db * b.inverse()).square()[:, 0]
            turn = Iv(np.full(len(b.lo), -d.of_log))
            if self.after.any():
                v = (b * d.apart)[:, self.after]
                turn = turn + (d.of_pair[self.after] * j_bend(v)).sum()
            out = out + turn * over
        if len(d.p):
            one, two = self._moves(b)
            each = j_bend(D) * one.square() + j_slope(D) * two
            out = out + (d.of_pair * each).sum()
        return out.hi


def _one(x: Any) -> Iv:
    """A range of one number, as an array of one."""
    if not isinstance(x, Iv):
        x = Iv(float(x))
    return Iv(np.reshape(x.lo, 1), np.reshape(x.hi, 1))


def _column(lo: Array, hi: Array | None = None) -> Iv:
    return Iv(lo[:, None], None if hi is None else hi[:, None])


def _in_parts(
    f: Callable[[Array, Array], tuple], size: int, lo: Array, hi: Array
) -> tuple:
    """``f`` of the cells, so many at a time."""
    many = max(1, _AT_ONCE // max(size, 1))
    parts = [
        f(lo[i : i + many], hi[i : i + many]) for i in range(0, len(lo), many)
    ]
    return tuple(np.concatenate(v) for v in zip(*parts))


# -- a ceiling over a whole line ----------------------------------------------


def below(line: Line, best: float, spread: float, level: float) -> bool:
    """Whether the log-likelihood was shown to be below ``level`` at every
    member of the line: all ``b > 0`` where ``b`` is what changes along it
    (then ``x`` is ``b``), and else every ``phi``. ``best`` is about the best
    place on it, and ``spread`` its standard error there."""
    if not (np.isfinite(best) and 0 < spread < np.inf):
        return False
    if line.turns:
        # (next to b = 0 the place is that of a limit, and cells of its size
        # would not come to an end: what counts there is the b at which the
        # H begin to differ)
        least = 1e-3 / (1.0 + float(np.max(np.abs(line.u.mid))))
        if best < least:
            best = spread = least
    ends = (_by_b if line.turns else _by_phi)(line, best, spread, level)
    if ends is None:
        return False
    edges = _edges(line.turns, best, spread, *ends)
    if not (edges[0] <= ends[0] and edges[-1] >= ends[1]):
        return False
    lo, hi = edges[:-1], edges[1:]
    seen = 0

    def ceiling(lo: Array, hi: Array) -> tuple:
        x = 0.5 * (lo + hi)
        h = np.maximum(hi - x, x - lo) * (1 + 1e-15) + 5e-324
        value, slope = line.value(_column(x)), line.slope(_column(x))
        return value.lo, top_of(
            value.hi, slope.size, h, line.bend(_column(lo, hi))
        )

    for _ in range(_ROUNDS):
        seen += len(lo)
        if seen > _CELLS or seen * line.data.size > _WORK:
            return False
        value, top = _in_parts(ceiling, line.data.size, lo, hi)
        if not np.all(value < level):
            return False
        left = ~(top < level)
        if not left.any():
            return True
        # (in three, so that the best place stays in the middle of a cell)
        lo, hi = lo[left], hi[left]
        one, two = lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0
        if not np.all((lo < one) & (one < two) & (two < hi)):
            return False
        lo, hi = np.concatenate([lo, one, two]), np.concatenate([one, two, hi])
    return False


def top_of(value: Array, slope: Array, h: Array, bend: Array) -> Array:
    """A number above ``value + slope |d| + bend d^2 / 2`` for every ``|d| <=
    h``."""
    with np.errstate(all="ignore"):
        up = 1.0 + 1e-14
        edge = slope * h * up
        at_end = edge + 0.5 * h * h * np.where(bend > 0, bend * up, bend / up)
        peak = 0.5 * slope * slope / np.abs(bend) * up
        inside = (bend < 0) & (slope < np.abs(bend) * h)
        more = np.where(inside, peak, np.maximum(at_end, 0.0))
        out = value + more
        out = out + 1e-15 * (np.abs(value) + edge + np.abs(at_end))
    return np.where(np.isnan(out), np.inf, out)


def _edges(
    by_b: bool, best: float, spread: float, first: float, last: float
) -> Array:
    """Cells from ``first`` to ``last``, one about ``best``."""
    sides = []
    for way, end in ((-1.0, first), (1.0, last)):
        out: list[float] = []
        at, h = best, _FIRST * spread
        while way * (end - at) > 0 and len(out) < _CELLS:
            step = min(h, _SHARE * at) if by_b else h
            at, h = at + way * step, h * _WIDER
            out.append(at)
        # (the last is at the end or past it, and never at or below 0)
        if by_b and way < 0 and out:
            out[-1] = end
        sides.append(out)
    return np.array(sides[0][::-1] + sides[1])


#: Halvings of b after 59: where H is large at every age, M log b falls by
#: less than is lost to it down to there
_LOW = (62, 66, 71, 78, 87, 100, 120, 150, 200, 280, 400, 600, 900)


def _by_b(
    line: Line, best: float, spread: float, level: float
) -> tuple[float, float] | None:
    """Two ``b`` past which, towards 0 and towards infinity, the
    log-likelihood was shown to be below the level (Theorem 2)."""
    first = None
    for k in (*range(1, 60), *_LOW):
        b = best * 0.5**k
        value = line.value(_column(np.zeros(1), np.array([b])), log=False)
        top = value + line.data.of_log * iv_log(Iv(np.array([b])))
        if line.data.of_log >= 0 and top.hi[0] < level:
            first = b
            break
    if first is None:
        return None
    b = best + 2.0 * spread
    for _ in range(60):
        at = _column(np.array([b]))
        falls = line.value(at).hi[0] < level and _falls_on(line, b)
        if falls or ceiling_to_one_age(line, b) < level:
            return first, b
        b = best + 1.5 * (b - best)
    return None


def _falls_on(line: Line, b: float) -> bool:
    """Whether the slope was shown to be below 0 at every shape from ``b``
    on."""
    d, B = line.data, Iv(np.array([b]))
    H = iv_exp(line.start + B * line.way)
    a, c, l, r, exact, n = d.rows  # noqa: E741

    def at(v: Iv, k: Array, none: float = 0.0) -> Iv:
        """Of the ages ``k``, and ``none`` where there is no age."""
        out = v[np.maximum(k, 0)]
        gone = k < 0
        return Iv(np.where(gone, none, out.lo), np.where(gone, none, out.hi))

    u_a, H_a, u_l, H_l = at(line.u, a), at(H, a), at(line.u, l), at(H, l)
    with np.errstate(all="ignore"):
        # Minus H at the one age, and H at the entry, where they are not one:
        # for an age after the one that is held, and for one before it
        past = -(u_a * H_a - _above_0(u_l) * H_l)
        capped = iv_exp(line.start + B * Iv(np.minimum(line.u.hi, 0.0)))
        before = _above_0(-u_a) * at(capped, a)
        early = u_a.lo < 0
        top = np.where(early, before.hi, past.hi)
        # (an entry that is not told to be before the age that is held)
        top = np.where(early & (u_l.hi > 0) & (l >= 0), np.inf, top)
        total = Iv(np.where((a < 0) | (a == l), 0.0, top))
        # The window's end
        total = total + Iv(_above_0(-at(line.u, r)).hi)
        known = 1.0 / B + u_a
        total = total + choose(exact, known, _between(line, B, H, a, c))
        slope = (n * total).sum()
    return bool(slope.hi < 0)


def _above_0(v: Iv) -> Iv:
    return Iv(np.maximum(v.lo, 0.0), np.maximum(v.hi, 0.0))


def _between(line: Line, B: Iv, H: Iv, a: Array, c: Array) -> Iv:
    """A number above the slope of ``log(1 - e^-D)`` from ``B`` on, for the
    rows known to have failed between ``a`` and ``c``; 0 for the others."""
    some, after = c >= 0, a >= 0
    q = np.maximum(c, 0)
    u_c, u_a, H_c = line.u[q], line.u[np.where(after, a, q)], H[q]
    # (e^{-b w}, w the log of c over a; 0 for an a of 0)
    fall = iv_exp(-(B * _above_0(u_c - u_a)))
    fall = Iv(np.where(after, fall.lo, 0.0), np.where(after, fall.hi, 0.0))
    rest = (1.0 - fall).clip(0.0)
    early = u_c * (1.0 - 0.5 * H_c).clip(0.0) + (u_c - u_a) * (fall / rest)
    share = (j_slope(H_c * rest) + 1.0).clip(0.0, 1.0)
    late = (u_c + _above_0(-u_a) * fall) / rest * share
    top = np.where(u_c.hi <= 0, early.hi, late.hi)
    # (the age that is held, whose u is 0 to rounding: one of the two holds)
    both = np.maximum(early.hi, late.hi)
    top = np.where((u_c.lo <= 0) & (u_c.hi > 0), both, top)
    return Iv(np.where(some, top, 0.0))


def _by_phi(
    line: Line, best: float, spread: float, level: float
) -> tuple[float, float] | None:
    """The same with ``b`` held, for ``phi`` (Theorem 3)."""
    d = line.data
    rises = float(np.sum(d.of_z))
    first, step = None, spread
    for _ in range(60):
        step *= 1.5
        x = best - step
        at = _column(np.array([x]))
        by, H, D = line._parts(at)
        top = line.flat + x * line.rises
        top = top + Iv(np.maximum((d.of_H * H).sum().hi, 0.0))
        b = line.b0
        if line.after.any():
            v = (b * d.apart)[line.after]
            top = top + (d.of_pair[line.after] * j(v)).sum()
        if d.of_log:
            top = top + d.of_log * iv_log(b)
        if len(d.p):
            top = (
                top + (np.minimum(d.of_pair, 0.0) * line.j_of(at, by, D)).sum()
            )
        if rises >= 0 and top.hi[0] < level:
            first = x
            break
    if first is None:
        return None
    step = spread
    failed = float(np.sum(d.rows.n[d.rows.exact]))
    for _ in range(60):
        step *= 1.5
        x = best + step
        at = _column(np.array([x]))
        _, H, D = line._parts(at)
        slope = failed + (d.of_H * H).sum()
        # (from here on no greater: the sum is below 0)
        sinks = (d.of_H * H).sum().hi[0] < 0
        if len(d.p):
            more = np.maximum(d.of_pair, 0.0) * (j_slope(D) + 1.0)
            slope = slope + more.sum()
        if sinks and slope.hi[0] < 0 and line.value(at).hi[0] < level:
            return first, x
    return None


# -- a path of members --------------------------------------------------------


def joined(line: Line, level: float) -> bool:
    """Whether every member of the line with ``0 <= x <= 1`` was shown to have
    a log-likelihood of at least ``level``."""
    edges = np.linspace(0.0, 1.0, 9)
    lo, hi = edges[:-1], edges[1:]
    seen = 0

    def floor(lo: Array, hi: Array) -> tuple:
        one = line.value(_column(lo)).lo
        two = line.value(_column(hi)).lo
        other = line.value(_column(lo)).hi, line.value(_column(hi)).hi
        bend = np.maximum(line.bend(_column(lo, hi)), 0.0)
        h = (hi - lo) * (1 + 1e-15)
        least = np.minimum(one, two)
        lost = 0.5 * bend * h * h * (1 + 1e-14)
        # (a cell along which it rises by more than it can sag)
        apart = np.maximum(one - other[1], two - other[0])
        under = np.where(apart >= lost, 0.0, 0.25 * lost)
        bottom = (
            least - under * (1 + 1e-14) - 1e-15 * np.abs(least) * (under > 0)
        )
        return least, np.where(np.isnan(bottom), -np.inf, bottom)

    for _ in range(_ROUNDS):
        seen += len(lo)
        if seen > _CELLS or seen * line.data.size > _WORK:
            return False
        least, bottom = _in_parts(floor, line.data.size, lo, hi)
        if not np.all(least >= level):
            return False
        left = ~(bottom >= level)
        if not left.any():
            return True
        lo, hi = lo[left], hi[left]
        middle = 0.5 * (lo + hi)
        lo, hi = np.concatenate([lo, middle]), np.concatenate([middle, hi])
    return False


# -- sides without an end -----------------------------------------------------


def floor_to_0(line: Line, phi: float) -> float:
    """A number below the log-likelihood at every member of the line with this
    ``phi`` or a lower one, for a line of one ``b`` and data in which the
    counts of ``z`` add to 0 (Theorem 5, the first part)."""
    d, at = line.data, _column(np.array([phi]))
    _, H, D = line._parts(at)
    out = line.flat + Iv(np.minimum((d.of_H * H).sum().lo, 0.0))
    if d.of_log:
        out = out + d.of_log * iv_log(line.b0)
    if len(d.p):
        out = out + (np.maximum(d.of_pair, 0.0) * j(D)).sum()
        if line.after.any():
            v = (line.b0 * d.apart)[line.after]
            out = out + (d.of_pair[line.after] * j(v)).sum()
    return float(out.lo[0])


def floor_at_0(line: Line, b: float) -> float:
    """A number below the log-likelihood at every member of the line with this
    ``b`` or a lower one, for a line of one ``phi`` and data without the log
    of ``b`` (the second part)."""
    out = line.value(_column(np.zeros(1), np.array([b])), log=False)
    return float(out.lo[0])


def floor_to_pareto(data: Data, nu: float, b: float) -> float:
    """A number below the log-likelihood at every member with this ``b`` or a
    lower one and ``phi = nu - log b``, for data in which every unit has an
    entry (the third part)."""
    # (the last digits of nu hang on those of phi: all near it are taken)
    off = 1e-14 * (1.0 + abs(nu))
    near = Iv(np.array([nu - off]), np.array([nu + off]))
    x, rate = _column(np.zeros(1), np.array([b])), iv_exp(near)

    def over(v: Iv) -> Iv:
        """``(e^v - 1) / v``"""
        return monotone(exp_ratio_at(0), -v, False)

    # (the pairs that start at an age of 0 are H without end at their other)
    shut = data.p < 0
    of_z = data.of_z.copy()
    np.subtract.at(of_z, data.q[shut], data.of_pair[shut])
    out = near * data.of_log + x[:, 0] * (of_z * data.y).sum() + data.rest
    each = data.of_H * (data.y * over(x * data.y))
    out = out + rate * each.sum()
    if np.any(~shut):
        v = (x * data.apart[~shut]).clip(0.0)
        D = rate * data.apart[~shut] * iv_exp(x * data.y[data.p[~shut]])
        out = out + (data.of_pair[~shut] * (j(v) + j(D * over(v)))).sum()
    if np.any(shut):
        # (H there is nu e^(b y) / b, and b is no more than the one given)
        least = (rate / Iv([b])) * iv_exp(Iv([b]) * data.y[data.q[shut]])
        flat = rate / Iv([b])
        H = Iv(np.minimum(least.lo, flat.lo))
        some = np.maximum(data.of_pair[shut], 0.0)
        out = out + (some * iv_log((-iv_expm1(-H)).clip(0.0, 1.0))).sum()
    return float(out.lo[0])


def ceiling_to_one_age(line: Line, b: float) -> float:
    """A number above the log-likelihood at every member of the line with this
    ``b`` or a higher one, infinite but for a line of one ``H`` at an age of
    the list and data that allow this one age of failure (Theorem 6 of
    ``docs/proofs/every_range.rst``)."""
    a, c, l, r, exact, n = line.data.rows  # noqa: E741
    k = line.held
    if k is None or exact.any() or not line.turns:
        return np.inf
    ends, starts = (c == k) & (c != r), (a == k) & (a != l)
    if not (ends.any() and starts.any()):
        return np.inf
    H = iv_exp(line.start + Iv(np.array([b])) * line.way)
    some = ends | starts
    early, late = l[some], r[some]
    with np.errstate(all="ignore"):
        # (the share of the window, which grows with b)
        in_by = choose(early < 0, Iv(1.0), iv_exp(-H[np.maximum(early, 0)]))
        out_by = choose(late < 0, Iv(0.0), iv_exp(-H[np.maximum(late, 0)]))
        window = (in_by - out_by).clip(0.0, 1.0)
        share = choose(ends[some], -iv_expm1(-H[k]), iv_exp(-H[k]))
        each = iv_log((share / window).clip(0.0, 1.0))
        total = (n[some] * each).sum()
    return float(np.where(np.isnan(total.hi), np.inf, total.hi))


def floor_to_one_age(data: Data, k: int, b: float, phi: float) -> float:
    """A number below the log-likelihood at every member with ``b`` or a
    higher one and the same ``H`` at the age ``k``, for data that allow this
    one age of failure (the fourth part)."""
    a, c, l, r, _, n = data.rows  # noqa: E741
    line = Line(data, data.y[k], 0.0, 1.0, _one(phi) + _one(b) * data.y[k], 0)
    H = iv_exp(line.start + _one(b) * line.way)

    def at(v: Array, none: float) -> Iv:
        out = H[np.maximum(v, 0)]
        gone = v < 0
        return Iv(np.where(gone, none, out.lo), np.where(gone, none, out.hi))

    with np.errstate(all="ignore"):
        H_a, H_c = at(a, 0.0), at(c, np.inf)
        # Gone by k or an age before it, as all in its window are: what is
        # lost is the share that failed before a
        early = (c == r) & (c >= 0) & (c <= k)
        back = (H_c - H_a).clip(0.0)
        lost = iv_exp(H_c) * H_a / back
        some = iv_log((1.0 - lost).clip(0.0))
        # Else of those alive at the entry, or at a
        alive = (H_c - H_a).clip(0.0)
        part = iv_log((-iv_expm1(-alive)).clip(0.0, 1.0))
        part = Iv(np.where(c < 0, 0.0, part.lo), np.where(c < 0, 0.0, part.hi))
        most = part - choose(a == l, 0.0 * H_a, H_a)
        each = np.where(early, some.lo, most.lo)
        total = (n * Iv(np.where(np.isnan(each), -np.inf, each))).sum()
    return float(total.lo)
