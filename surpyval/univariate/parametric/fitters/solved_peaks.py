"""The best Weibull, Gumbel, GumbelLEV or Gompertz on any rows in any windows,
worked out and not searched for, whatever the number of peaks
(``docs/proofs/solved_many_peaks.rst``): ``fit(..., solve=True)``.

At each ``b`` there is one best rate, so the likelihood is one curve
(:mod:`._one_curve`). The ``b`` are cut into pieces, and for each a number is
worked out that the curve does not pass on it (:mod:`._curve_ceiling`). A piece
whose number is below a value already seen is dropped and the others are cut,
until none is higher than that value by more than a millionth. What is left
holds every best answer (Theorem 3).

*The Gompertz* has every ``b``: a hazard that rises, falls or is level
(``docs/proofs/solved_gompertz.rst``). Its pieces lie on both sides of 0, which
is an end of two of them, and those below 0 are worked out by the size of ``b``
on the ages turned round.

The values of the curve on a grid are looked at first. That only makes the
rest quick: the pieces are chosen after them, and nothing rests on them.
"""

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters import _curve_ceiling as ceiling
from surpyval.univariate.parametric.fitters._curve_ceiling import (
    _A_STEP,
    Side,
    _falling,
    ceiling_from,
    ceiling_to,
    known_at,
    over_strips,
    second_derivative,
    side_of,
    sizes_of,
)
from surpyval.univariate.parametric.fitters._curve_count import (
    _Slope,
    slopes_over,
)
from surpyval.univariate.parametric.fitters._one_curve import (
    Curve,
    _grid,
    _some_rows,
    curve_from,
    every_peak,
    follow,
    member_at,
    params_at,
)
from surpyval.univariate.parametric.fitters._strips import (
    _CENTRE,
    _LAYOUT,
    edges_about,
)
from surpyval.univariate.parametric.fitters._truncated_maximum import (
    Limit,
    best_limit,
    limits_bound,
    rows_of,
    settled,
    truncated_rows,
)
from surpyval.univariate.parametric.fitters.windowed_gompertz import limit_of
from surpyval.utils.aliases import is_own
from surpyval.utils.enclosures import Iv, trusted
from surpyval.utils.maximum_proof import not_below_rounding
from surpyval.utils.own_law import known_class

Array = npt.NDArray

#: The families that this is for
FAMILIES = ("Weibull_", "Gumbel_", "GumbelLEV_", "Gompertz_")
#: The one of them with shapes on both sides of 0
_BOTH = "Gompertz_"

#: How far above the answer anything may be, for it to be called the best
WITHIN = 1e-6
#: The least distance of two ages, as a share of all, for this method: closer,
#: their difference has no digits
CLOSE = 1e-15
#: The most work, in pieces times rows (of different rows): 20 to 30 s
WORK = 1_200_000
#: A value of the curve is this share of the work of a ceiling
_A_VALUE = 0.05
#: The grid is no more than this share of the most work
_FIRST = 0.25
#: After each such share of the most work the gap has to be smaller, by this
#: factor, than it was before
_SHARE, _SMALLER = 0.1, 0.9
#: A round has at most this many pieces for each that it cuts, and an end is
#: moved at most so often
_CUTS, _MOVES = 12, 60
#: The peaks of the grid that the first pieces are short by, at most, and how
#: far below the highest these are
_RIVALS, _NEAR = 12, 20.0
#: Into how many parts a stretch with a best answer is looked at
_PARTS = 16


class Peak(NamedTuple):
    """A best answer: its ``b``, the family's parameters and the
    log-likelihood there; how far off ``b`` can be; and whether the slopes
    show that there is just one on its stretch."""

    b: float
    params: Array
    log_likelihood: float
    off: float
    one: bool


class Found(NamedTuple):
    """The best answers that are left, the highest first: several where none
    is shown to be lower than another. The ``gap``: no member anywhere is
    higher than the first by more. Whether that is within :data:`WITHIN`
    (``ended``), and ``why`` not. Whether a best answer is shown to exist
    (``exists``): where it is not there is none in ``best``, and the ``gap`` is
    that above the best ``limit``. The ``work``, in pieces times rows, the
    ``looks``, the pieces, and the ``rounds``. Peaks that are lower than the
    best (``lower``) are given where the method shows them on its way."""

    best: "list[Peak]"
    gap: float
    ended: bool
    why: str
    exists: bool
    limit: float
    work: int
    looks: int
    rounds: int
    lower: "tuple[Peak, ...]" = ()


def solvable(dist: Any, data: Any) -> "Curve | None":
    """The curve of ``dist`` on ``data`` with every number worked out row by
    row and equal rows as one; ``None`` where this method does not serve:
    another family, one age alone, ages that differ in their last digits
    (:func:`ages_hidden`), or a failure at the very start of its own
    window (at its end, for a ``GumbelLEV``)."""
    if not is_own(dist) or known_class(dist) not in FAMILIES:
        return None
    rows = _rows(dist, data)
    if not len(rows.n) or not trusted():
        return None
    curve = curve_from(known_class(dist), rows)
    if curve is None or np.any(curve.exact & ~(curve.before > 0)):
        return None
    if _nearest(curve) < CLOSE:
        return None
    return _together(curve._replace(by_rows=True))


def _rows(dist: Any, data: Any) -> Any:
    """The rows of ``data`` as ``dist`` reads them: for a Gompertz every
    window starts at the age 0 or later."""
    rows = truncated_rows(dist, data)
    rows = rows_of(data, dist.support) if rows is None else rows
    if known_class(dist) != _BOTH:
        return rows
    return rows._replace(
        tl=np.maximum(rows.tl, 0.0), start=np.maximum(rows.start, 0.0)
    )


def _nearest(curve: Curve) -> float:
    """The least distance of two ages, as a share of the stretch from the
    first to the last (on the scale of the law)."""
    ages = np.concatenate(curve[:4])
    ends = np.concatenate([curve.before, curve.across, curve.window])
    apart = np.diff(np.unique(ages[np.isfinite(ages)]))
    ends = ends[ends > 0]
    return float(min(np.min(apart, initial=1.0), np.min(ends, initial=1.0)))


def ages_hidden(dist: Any, data: Any) -> bool:
    """Whether some ages are so close to each other, beside the last window
    end or age, that none of their digits are left."""
    rows = _rows(dist, data)
    curve = curve_from(known_class(dist), rows) if len(rows.n) else None
    return curve is not None and _nearest(curve) < CLOSE


def _together(curve: Curve) -> Curve:
    """Equal rows as one, counted together."""
    parts = curve[:8]
    each = np.column_stack([np.asarray(v, dtype=float) for v in parts])
    _, first, which = np.unique(
        each, axis=0, return_index=True, return_inverse=True
    )
    if len(first) == len(each):
        return curve
    n = np.bincount(np.ravel(which), weights=curve.n)
    return _some_rows(curve, first, n)


class _Work:
    """What is spent, against the most that may be."""

    def __init__(self, rows: int, most: float) -> None:
        self.rows, self.most = rows, most
        self.done, self.looks, self.rounds = 0.0, 0, 0
        self.many = max(min(64, 40_000 // rows), 10_000 // rows, 1)

    def of(self, pieces: int) -> float:
        steps = int(np.ceil(pieces / self.many))
        return float(pieces * self.rows + steps * _A_STEP)

    def look(self, pieces: int) -> None:
        self.done += self.of(pieces)
        self.looks += pieces

    def of_values(self, many: int) -> float:
        return _A_VALUE * many * self.rows

    def values(self, many: int) -> None:
        self.done += self.of_values(many)

    def over(self, more: float = 0.0) -> bool:
        return self.done + more > self.most


class _Sides:
    """The rows of a curve for ``b`` from 0 up and, for a Gompertz, for those
    below 0 (``down``), whose pieces are taken by their size. No piece has 0
    inside."""

    def __init__(self, curve: Curve) -> None:
        self.curve, self.up = curve, side_of(curve)
        both = curve.family == _BOTH
        self.down = side_of(curve, -1) if both else None

    def of(self, b: float) -> "tuple[Side, float]":
        """The side that ``b`` is on, and its size."""
        if self.down is None or b >= 0:
            return self.up, b
        return self.down, -b

    def unit(self, b: Any) -> Any:
        """What a small step in ``b`` is small beside: for a Gompertz, to
        which 0 is a slope like any other, no less than 1 (the ages are within
        a half of 0)."""
        return b if self.down is None else np.maximum(np.abs(b), 1.0)

    def over(
        self, f: "Callable[[Side, Array, Array], Array]", lo: Array, hi: Array
    ) -> Array:
        """``f`` of the pieces from ``lo`` to ``hi``, a number for each."""
        if self.down is None:
            return f(self.up, lo, hi)
        out, below = np.empty(len(lo)), hi <= 0
        if below.any():
            out[below] = f(self.down, -hi[below], -lo[below])
        if not below.all():
            out[~below] = f(self.up, lo[~below], hi[~below])
        return out

    def slopes(self, lo: Array, hi: Array) -> _Slope:
        """:func:`slopes_over` of the pieces, all in ``b`` itself."""
        if self.down is None:
            return slopes_over(self.up, lo, hi)
        below = (hi <= 0) & (lo < 0)
        ends = np.empty((4, len(lo)))
        for some, side, sign in (
            (below, self.down, -1.0),
            (~below, self.up, 1.0),
        ):
            if some.any():
                a, b = (hi, lo) if sign < 0 else (lo, hi)
                slope, bend = slopes_over(side, sign * a[some], sign * b[some])
                slope = sign * slope
                ends[:, some] = slope.lo, slope.hi, bend.lo, bend.hi
        return _Slope(Iv(ends[0], ends[1]), Iv(ends[2], ends[3]))


def _tops(curve: Curve, b: Array, work: _Work) -> "tuple[Array, Array]":
    """Where the curve is the highest by its values at ``b`` and, at each of
    their humps, some steps by the parabola through three values; and how
    high, the highest first."""
    value = follow(curve, b).value
    work.values(len(b))
    near = np.concatenate([[-np.inf], value, [-np.inf]])
    hump = (near[1:-1] >= near[:-2]) & (near[1:-1] > near[2:])
    at = np.flatnonzero(hump & np.isfinite(value))
    at = at[np.argsort(-value[at], kind="stable")][: 4 * _RIVALS]
    x, seen = b[at].copy(), value[at].copy()
    here = x.copy()
    both = curve.family == _BOTH
    # (the others end at 0)
    room = np.full(len(at), np.inf) if both else 0.5 * here
    step = np.minimum(0.5 * np.gradient(b)[at], room)
    for _ in range(8 if len(at) else 0):
        beside = np.concatenate([here - step, here, here + step])
        v = follow(curve, beside).value.reshape(3, -1)
        work.values(3 * len(at))
        which = np.argmax(v, axis=0)
        most = v[which, np.arange(len(at))]
        x = np.where(most > seen, here + (which - 1) * step, x)
        seen = np.maximum(seen, most)
        with np.errstate(all="ignore"):
            bend = v[0] - 2 * v[1] + v[2]
            away = np.where(bend < 0, 0.5 * (v[0] - v[2]) / bend, which - 1.0)
        away = np.clip(np.nan_to_num(away), -1.5, 1.5)
        new = here + step * away
        here = new if both else np.maximum(new, 0.5 * here)
        room = room if both else 0.5 * here
        step = np.minimum(np.where(which == 1, step / 8, step), room)
        size = np.maximum(np.abs(here), 1.0) if both else here
        if np.all(step < 1e-6 * size):
            break
    order = np.argsort(-seen, kind="stable")
    return x[order], seen[order]


def _between(sides: _Sides, b: float, value: float) -> "tuple[float, float]":
    """Two numbers that the curve is surely between at ``b``, by outward
    rounding: ``value`` is in plain numbers, and can be off by more than the
    ceilings are."""
    side, size = sides.of(b)
    at = np.array([size])
    on_it = ceiling._along(side, at, at)
    low, high = float(on_it.value.lo[0]), float(on_it.value.hi[0])
    if not (np.isfinite(low) and np.isfinite(high)):
        return value, np.inf
    return min(value, low), max(value, high)


def _surely(sides: _Sides, b: float, value: float) -> float:
    """The lower of :func:`_between`."""
    return _between(sides, b, value)[0]


def _rests(side: Side) -> ceiling._Stretches:
    """The stretches from each range to the end of its window."""
    curve = side.curve
    shut = np.isfinite(curve.closes)
    with np.errstate(invalid="ignore"):
        span = np.where(shut, curve.closes - curve.end, 0.0)
    there = shut & (span > 0)
    # (its end is where the integrand is the largest, as in ``side_of``)
    last = curve.closes if side.sign > 0 else curve.end
    top = np.where(there, side.sign * (last - side.middle), 0.0)
    none = np.zeros(len(span), dtype=bool)
    return ceiling._Stretches(top, np.where(there, span, 1.0), none, there)


def _hidden(sides: _Sides, b: float) -> float:
    """What rounding leaves open of the curve at ``b``: no ceiling can come
    nearer to a value there."""
    side, size = sides.of(b)
    at = np.array([size])
    value = ceiling._along(side, at, at).value
    wide = float(value.hi[0] - value.lo[0])
    return wide if np.isfinite(wide) else 0.0


def _next_to_no_rate(
    side: Side, rests: Any, lo: Array, hi: Array, limit: float
) -> Array:
    """For rows of which every failure is in a window that ends: a ceiling of
    the pieces by what the likelihood is at a rate of 0, where it is at most
    the best ``limit``, and what a better rate adds (Lemma 3). The slope there
    is half of the ``rests``, for each window that ends, less half of what is
    before its range, or for a unit still running all of that."""
    lo, hi = (np.asarray(v, dtype=float)[:, None] for v in (lo, hi))
    n = side.n
    with np.errstate(all="ignore"):
        middle, mean, _, h = ceiling.stretches_of(
            side, lo, 0.5 * (lo + hi), hi
        )
        kinds = (side.before, side.across, side.window)
        # (all in units of the longest at the middle)
        logs = [
            np.where(some.there, one.log.hi, -np.inf)
            for some, one in zip(kinds, middle)
        ]
        unit = np.max(np.concatenate(logs, axis=1), axis=1)[:, None]
        E1, E2 = (
            ceiling.only_rows(some, sizes_of(one.log - Iv(unit) + h * rate))
            for some, one, rate in zip(kinds[1:], middle[1:], mean[1:])
        )
        low, high = known_at(rests, lo), known_at(rests, hi)
        late = known_at(rests, 0.5 * (lo + hi)).log
        beside = np.where(rests.there, late.hi, -np.inf)
        own = np.max(np.concatenate([logs[0], beside], axis=1), axis=1)
        own = np.where(np.isfinite(own), own, 0.0)[:, None]
        after = ceiling.only_rows(
            rests,
            sizes_of(late - Iv(own) + h * Iv(low.mean.lo, high.mean.hi)),
        )
        gone = ceiling.only_rows(
            side.before, sizes_of(middle[0].log - Iv(own) + h * mean[0])
        )
        half = np.where(np.isfinite(side.curve.closes), 0.5, 1.0)
        slope = (n * (0.5 * after - half * gone)).sum().hi
        up = np.maximum(slope, 0.0)
        up = (Iv(up) * sizes_of(Iv((own - unit)[:, 0]))).hi
        out = np.where(slope <= 0, limit, np.inf)
        # The least curvature for rates up to ``far``, twice the way there
        far = np.full(len(up), 0.1)
        less = (n * (E1.square() * (1.0 / 12.0))).sum().hi
        for _ in range(6):
            chi = Iv(ceiling._chi((far[:, None] * Iv(E2.lo)).lo)[0])
            bend = ((n * chi).sum() / Iv(far).square() - Iv(less)).lo
            some = np.where(bend > 0, bend, 1.0)
            holds = (bend > 0) & (up <= (Iv(far) * Iv(bend)).lo)
            gain = Iv(up).square() / (2.0 * Iv(some))
            top = (Iv(np.full(len(up), limit)) + gain).hi
            out = np.where(holds, np.minimum(out, top), out)
            far = np.where(bend > 0, 2.0 * up / some, 0.3 * far)
            far = np.clip(far, 1e-9, 3.0)
    return np.where(np.isnan(out), np.inf, out)


class _Pieces:
    """The ceilings of the pieces of ``sides``, with the best limit of the
    family for the rates next to 0."""

    def __init__(self, sides: _Sides, limit: Limit, work: _Work) -> None:
        curve = sides.curve
        self.sides, self.work = sides, work
        failed = np.isfinite(curve.end) | curve.exact
        best = limit.log_likelihood
        shut = bool(np.all(np.isfinite(curve.closes[failed])))
        self.none = shut and np.isfinite(best)
        self.limit = best + limit.rounding + 1e-12 * (1.0 + abs(best))

    def over(self, lo: Array, hi: Array, enough: float) -> Array:
        """A number for each piece that the curve does not pass on it. Where
        the first way gives one up to ``enough`` no other is tried."""
        out, many = np.empty(len(lo)), self.work.many
        for i in range(0, len(lo), many):
            some = slice(i, i + many)
            out[some] = self.sides.over(over_strips, lo[some], hi[some])
        self.work.look(len(lo))
        more = np.flatnonzero((out > enough) & self.none)
        for i in range(0, len(more), many):
            left = more[i : i + many]
            low = self.sides.over(self._low, lo[left], hi[left])
            out[left] = np.minimum(out[left], low)
        return out

    def _low(self, side: Side, lo: Array, hi: Array) -> Array:
        return _next_to_no_rate(side, _rests(side), lo, hi, self.limit)


def _the_limit(dist: Any, data: Any) -> "Limit | None":
    """The best limit of the likelihood; ``None`` where none is known to be
    the best of them."""
    if known_class(dist) == _BOTH:
        rows = _rows(dist, data)
        # (none is, if one age explains every row)
        return None if settled(rows) is False else limit_of(rows)
    if truncated_rows(dist, data) is not None:
        known = limits_bound(dist, data)
        return best_limit(dist, data) if known else None
    # (imported here: it imports the fitters)
    from surpyval.univariate.parametric._maximum_exists import read_data

    answer = read_data(dist, data)
    if answer is None or answer.refusal is not None:
        return None
    if answer.limit is None:
        return Limit(-np.inf)
    return Limit(answer.limit.log_likelihood)


_TOO_MUCH = "that would have taken too much work"
_NOT_SMALLER = "it stopped getting smaller"
_ROUNDING = "rounding hides the rest"
_OUT_OF_RANGE = "a parameter is out of the range of the numbers"


def solve(
    dist: Any, data: Any, within: float = WITHIN, most: float = WORK
) -> "Found | None":
    """The best answers of ``dist`` on ``data``; ``None`` where the method
    does not serve (:func:`solvable`), or no best limit is known.

    Examples
    --------
    Failures seen in windows that end:

    >>> from surpyval import SurpyvalData, Weibull
    >>> from surpyval.univariate.parametric.fitters.solved_peaks import solve
    >>> data = SurpyvalData([4, 7, 9, 12, 15], c=[0, -1, 0, 0, 0], tr=20)
    >>> found = solve(Weibull, data)
    >>> found.best[0].params.round(3).tolist(), found.gap < 1e-6
    ([10.359, 2.096], True)
    """
    curve = solvable(dist, data)
    limit = None if curve is None else _the_limit(dist, data)
    if curve is None or limit is None:
        return None
    if limit.log_likelihood == np.inf:
        why = "the likelihood has no upper limit"
        return Found([], np.inf, False, why, False, np.inf, 0, 0, 0)
    explained = curve.family == _BOTH and limit.log_likelihood == 0.0
    if explained and not curve.exact.any():
        # (no row of ranges alone adds more than 0, and each member less)
        return Found([], 0.0, True, "", False, 0.0, 0, 0, 0)
    work = _Work(len(curve.n), most)
    pieces = _Pieces(_Sides(curve), limit, work)
    with np.errstate(all="ignore"):
        grid = _grid(curve)
        if work.of_values(len(grid)) > _FIRST * most:
            # (the highest of some of the rows, climbed from with all)
            tops = every_peak(curve)
            grid = np.array([member_at(curve, one.params)[0] for one in tops])
            if not len(grid):
                return None
            work.done = most
            grid = np.unique(np.outer(grid, (0.97, 1.0, 1.03)))
            if curve.family == _BOTH:
                # (one next to 0 has some room about it as well)
                near = np.add.outer(grid, (-0.03, 0.0, 0.03))
                grid = np.unique(near)
        x, seen = _tops(curve, grid, work)
        if not len(x):
            return Found([], np.inf, False, "", False, np.inf, 0, 0, 0)
        return _narrowed(pieces, x, seen, limit, within)


def _narrowed(
    pieces: _Pieces, x: Array, seen: Array, limit: Limit, within: float
) -> Found:
    """The rounds of the method, from the high places ``x`` of the grid."""
    sides, work = pieces.sides, pieces.work
    curve, at = sides.curve, float(x[0])
    both = sides.down is not None
    # (the likelihood comes as near to the best limit as one likes)
    known = limit.log_likelihood - limit.rounding
    H = max(_surely(sides, at, float(seen[0])), known)

    def ended(why: str, top: float, left: "tuple[Array, Array]") -> Found:
        best: "list[Peak]" = []
        if not why and (limit.passed or limit.beaten_by(H)):
            best = _places(pieces, *left, H, at)
            if not best:
                # (the slopes and the ceilings do not agree)
                why = _ROUNDING
        # (what is lower is no best answer, and a rate of 0 no member)
        if not best or best[0].log_likelihood < H - within:
            best = [_peak(curve, _climbed(sides, at), np.inf, False)]
        # (none are known where the best rate is 0)
        best = [one for one in best if not np.any(np.isnan(one.params))]
        some = [one for one in best if _in_range(curve, one)]
        if both and len(some) < len(best):
            # (one of the best may be higher than all of the others)
            why, some = _OUT_OF_RANGE, []
        best = some
        value = best[0].log_likelihood if best else -np.inf
        above = bool(best) and (limit.passed or limit.beaten_by(value))
        best = best if above else []
        low = _surely(sides, best[0].b, value) if above else known
        gap = max(top - low, 0.0)
        gap = not_below_rounding(gap, max(float(np.sum(curve.n)), abs(low)))
        return Found(
            best,
            float(gap),
            not why,
            why,
            above,
            limit.log_likelihood,
            int(work.done),
            work.looks,
            work.rounds,
        )

    nothing = np.empty(0), np.empty(0)
    # The two ends, moved out until nothing beyond them is higher
    first, by_first = (_from_below, 2.0) if both else (ceiling_to, 0.1)
    ends, tops = [min(0.05, at / 20.0), max(8.0, 2.0 * at)], [np.inf, np.inf]
    if both:
        # (the highest place is to be inside, but not if a limit is higher)
        far = 2.0 * at if H > known else 0.0
        ends = [min(-8.0, far), max(8.0, far)]
    for i, bound, by in ((0, first, by_first), (1, ceiling_from, 2.0)):
        for _ in range(_MOVES):
            if work.over(work.of(1)):
                return ended(_TOO_MUCH, np.inf, nothing)
            tops[i] = min(tops[i], bound(*sides.of(ends[i])))
            work.look(1)
            if tops[i] <= H + within:
                break
            ends[i] *= by
        else:
            small = "ever steeper falling hazards" if both else "small shapes"
            why = f"no bound is shown for {('large shapes', small)[i == 0]}"
            return ended(why, np.inf, nothing)
    # The pieces, short by each place that is high and longer away from it
    rivals = x[(seen > H - _NEAR) & (x > ends[0]) & (x < ends[1])][:_RIVALS]
    if both:
        edges = _edges_across(ends[0], ends[1], rivals)
    else:
        middle = np.array([np.sqrt(ends[0] * ends[1])])
        rivals = rivals if len(rivals) else middle
        edges = np.unique(
            np.concatenate([edges_about(ends[0], ends[1], b) for b in rivals])
        )
        edges = edges[np.append(True, np.diff(edges) > 1e-9 * edges[1:])]
        # (never short of the end, if another was next to it)
        edges[-1] = ends[1]
    lo, hi = edges[:-1], edges[1:]
    kept = [np.empty(0)] * 3
    top, mark = np.inf, (work.done, np.inf)
    # (what is spent before is not held against the first round, which is the
    # first to show a gap at all)
    before, work.done = work.done, 0.0 if work.done < work.most else np.inf
    while len(lo):
        if work.over(work.of(len(lo))):
            return ended(_TOO_MUCH, top, nothing)
        narrow = np.any(hi - lo < 1e-12 * sides.unit(hi))
        if narrow or (work.rounds > 1 and _hidden(sides, at) > within):
            return ended(_ROUNDING, top, nothing)
        U = pieces.over(lo, hi, H + within)
        work.rounds += 1
        work.done, before = work.done + before, 0.0
        # (never more than was shown before of all the pieces)
        top = min(top, float(np.max(np.concatenate([kept[2], U, tops]))))
        done = U <= H + within
        kept = [np.append(a, b[done]) for a, b in zip(kept, (lo, hi, U))]
        lo, hi, U = lo[~done], hi[~done], U[~done]
        if not len(lo):
            break
        v = follow(curve, 0.5 * (lo + hi)).value
        work.values(len(lo))
        if np.max(v) > H:
            i = int(np.argmax(v))
            x, seen = _tops(curve, np.linspace(lo[i], hi[i], 9), work)
            if len(x) and seen[0] > H:
                at = float(x[0])
                H = max(H, _surely(sides, at, float(seen[0])))
        if work.done > mark[0] + _SHARE * work.most:
            if not top - H < _SMALLER * mark[1]:
                return ended(_NOT_SMALLER, top, nothing)
            mark = work.done, top - H
        # Into as many parts as should be enough, two at least: a ceiling is
        # off by the square of the length
        room = np.maximum(H + within - v, within)
        off = np.where(np.isfinite(U), U - v, np.inf)
        many = np.nan_to_num(1.3 * np.sqrt(off / room), nan=_CUTS)
        cut = np.clip(np.ceil(many), 2, _CUTS)
        parts = [np.linspace(a, b, int(c) + 1) for a, b, c in zip(lo, hi, cut)]
        lo = np.concatenate([one[:-1] for one in parts])
        hi = np.concatenate([one[1:] for one in parts])
    left = kept[2] >= H
    top = float(np.max(np.concatenate([kept[2], tops])))
    return ended("", top, (kept[0][left], kept[1][left]))


#: The ages of which the falling end is worked out, at most
_AGES = 6


def _from_below(side: Side, B: float) -> float:
    """A number that the log-likelihood of a Gompertz does not pass at any
    ``b`` from ``-B`` down (``docs/proofs/solved_gompertz.rst``, Lemma 2): the
    least of those with the units weighed as of the first age, and as of some
    at which one that is found failed, in a window without an end, had
    entered. The last of these is one of them, and tends to the limit."""
    curve = side.curve
    failed = (curve.start == curve.opens) & np.isfinite(curve.end)
    failed &= np.isposinf(curve.closes)
    ages = np.unique(curve.opens[failed])
    if len(ages) > _AGES:
        some = np.linspace(0, len(ages) - 1, _AGES).round().astype(int)
        ages = ages[some]
    return min(_falling(side, B, age) for age in (None, *ages.tolist()))


def _edges_across(low: float, high: float, rivals: Array) -> Array:
    """:func:`edges_about` for ``b`` on both sides of 0, an edge itself: the
    pieces are as wide next to 0 as at 1."""
    ends = np.arcsinh([low, high])
    out = [np.arange(ends[0], ends[1], _LAYOUT[1.0][1])]
    if len(rivals):
        out = []
    for near in np.arcsinh(rivals):
        for way, end in ((1.0, ends[1] - near), (-1.0, near - ends[0])):
            faster, widest, _, beyond = _LAYOUT[1.0]
            apart, at = [], _CENTRE
            while at < end:
                apart.append(at)
                at += min(faster * at, widest)
            out.append(near + way * np.array(apart))
    inside = np.unique(np.sinh(np.concatenate(out)))
    size = np.maximum(np.abs(inside), 1.0)
    # (0 and the ends stay, and what is next to one of them goes)
    keep = np.append(True, np.diff(inside) > 1e-9 * size[1:])
    for one in (low, 0.0, high):
        keep &= np.abs(inside - one) > 1e-9 * size
    keep &= (inside > low) & (inside < high)
    return np.unique(np.concatenate([inside[keep], [low, 0.0, high]]))


def _in_range(curve: Curve, one: Peak) -> bool:
    """Whether the numbers of a computer hold the parameters: the rate of a
    Gompertz is that at the age 0, which can be far from every age seen. (One
    below the least normal number has lost its digits.)"""
    held = bool(np.all(np.isfinite(one.params)))
    least = float(np.finfo(float).tiny)
    return held and (curve.family != _BOTH or bool(one.params[1] >= least))


def _climbed(sides: _Sides, b: float) -> float:
    """``b`` after some of Newton's steps for the slope of the curve, in the
    middles of its ranges: the values alone tell a top to half their digits."""

    def at(x: float) -> "tuple[float, float]":
        found = sides.slopes(np.array([x]), np.array([x]))
        return float(found.slope.mid[0]), float(found.bend.mid[0])

    with np.errstate(all="ignore"):
        slope, bend = at(b)
        for _ in range(4):
            if not (np.isfinite(slope) and bend < 0):
                break
            new = b - slope / bend
            if sides.down is None:
                near = 0.9 * b < new < 1.1 * b
            else:
                near = abs(new - b) < 0.1 * sides.unit(b)
            if not near:
                break
            beside = at(new)
            if not abs(beside[0]) < 0.5 * abs(slope):
                break
            b, (slope, bend) = new, beside
    return b


def _places(
    pieces: _Pieces, lo: Array, hi: Array, H: float, at: float
) -> "list[Peak]":
    """The stretches of the pieces that are left, and the peak on each
    (Theorem 3)."""
    order = np.argsort(lo)
    groups: "list[list[float]]" = []
    for a, b in zip(lo[order], hi[order]):
        end = groups[-1][1] if groups else -np.inf
        if groups and a <= end + 1e-12 * pieces.sides.unit(end):
            groups[-1][1] = max(groups[-1][1], b)
        else:
            groups.append([a, b])
    found = [_on_a_stretch(pieces, a, b, H, at) for a, b in groups]
    out = [one for one in found if one is not None]
    # (those that are shown to be lower are no best answers)
    ends = [
        _between(pieces.sides, one.b, one.log_likelihood) for one, _ in out
    ]
    first = max((low for low, _ in ends), default=0.0)
    return in_order(
        [
            one
            for (one, short), (_, high) in zip(out, ends)
            if not high + short < first
        ]
    )


#: Two answers no further apart than this share of the log-likelihood are as
#: good as each other
LEVEL = 1e-9


def in_order(best: "list[Peak]") -> "list[Peak]":
    """The highest first; of those that are as good as each other, whose last
    digits hang on the processor, the one with the largest shape (the largest
    ``b``) first."""
    top = max((one.log_likelihood for one in best), default=0.0)
    near = top - LEVEL * (1.0 + abs(top))

    def key(one: Peak) -> "tuple[float, float]":
        level = one.log_likelihood
        return (-top if level >= near else -level), -one.b

    return sorted(best, key=key)


def _on_a_stretch(
    pieces: _Pieces, a: float, b: float, H: float, at: float
) -> "tuple[Peak, float] | None":
    """The best answer on a stretch, and how much higher than it the curve can
    be there; ``None`` where the slopes show that there is none."""
    sides = pieces.sides
    curve, x = sides.curve, at
    for _ in range(12):
        x = at if a < at < b else 0.5 * (a + b)
        part = np.linspace(a, b, _PARTS + 1)
        if a < 0 < b:
            part = np.unique(np.append(part, 0.0))
        # (the slope at the best place known, in the same call)
        some = sides.slopes(np.append(part[:-1], x), np.append(part[1:], x))
        pieces.work.look(len(part))
        slope, bend = some.slope, some.bend
        if np.all(slope.lo[:-1] > 0) or np.all(slope.hi[:-1] < 0):
            return None
        c = -float(np.max(bend.hi[:-1]))
        far = max(abs(float(slope.lo[-1])), abs(float(slope.hi[-1])))
        if c > 0:
            # One peak at most on it, and it is where the slope is 0
            off = min(far / c, max(x - a, b - x))
            if off > 1e-9 * sides.unit(x) and np.isfinite(bend.mid[-1]):
                to = x - float(slope.mid[-1]) / float(bend.mid[-1])
                to = to if a < to < b else x
                g = sides.slopes(np.array([to]), np.array([to])).slope
                pieces.work.look(1)
                near = max(abs(float(g.lo[0])), abs(float(g.hi[0])))
                if near < far:
                    x, far = to, near
                    off = min(far / c, max(x - a, b - x))
            return _peak(curve, x, off, True), 0.5 * far**2 / c
        # The parts that can still hold the best, by the slope and the ceiling
        may = (slope.lo[:-1] <= 0) & (slope.hi[:-1] >= 0)
        may &= pieces.over(part[:-1], part[1:], -np.inf) >= H
        left = np.flatnonzero(may)
        if not len(left):
            return None
        new = float(part[left[0]]), float(part[left[-1] + 1])
        if new[1] - new[0] > 0.9 * (b - a):
            break
        a, b = new
    # (level, or two as good as each other close together)
    return _peak(curve, x, max(x - a, b - x), False), np.inf


def _peak(curve: Curve, b: float, off: float, one: bool) -> Peak:
    along = follow(curve, b)
    k = float(along.log_k[0])
    params = params_at(curve, b, k) if np.isfinite(k) else np.full(2, np.nan)
    return Peak(b, params, float(along.value[0]), off, one)


def covariance_at(curve: Curve, b: float) -> Array:
    """The inverse of the observed information in the family's own parameters
    at the best member with the slope ``b``."""
    if curve.family == _BOTH:
        return _covariance_of_both(curve, b)
    side = side_of(curve)
    with np.errstate(all="ignore"):
        kinds = [known_at(some, np.array([[b]])) for some in side[:3]]
        c = float(follow(curve, b).log_k[0]) + b * side.middle
        # On ages from the member's own place, where the log of k is log b
        place = (np.log(b) - c) / b
        sizes = [sizes_of(one.log + c) for one in kinds]
        rates = [one.mean - place for one in kinds]
        varies = [one.varies for one in kinds]
        whole, cross = second_derivative(side, sizes, rates, varies)
        flat = [Iv(np.ones_like(one.lo)) for one in rates]
        none = [Iv(np.zeros_like(one.lo)) for one in rates]
        level = second_derivative(side, sizes, flat, none)[0]
        bb, bk, kk = (float(one.mid[0]) for one in (whole, cross, level))
        size = bb * kk - bk**2
        inverse = np.array([[-kk, bk], [bk, -bb]]) / size
        # (the place is (log b - log k) / b)
        turn = np.array([[1.0 / b**2, -1.0 / b], [1.0, 0.0]])
        wide = curve.wide
        if curve.family == "Weibull_":
            scale = np.array([wide * params_at(curve, b, _k(curve, b))[0], 1])
            scale[1] = 1.0 / wide
        else:
            way = -1.0 if curve.turned else 1.0
            scale = np.array([way * wide, -wide / b**2])
        turn = scale[:, None] * turn
        out = turn @ inverse @ turn.T
    return 0.5 * (out + out.T)


def _covariance_of_both(curve: Curve, b: float) -> Array:
    """:func:`covariance_at` for a Gompertz, in ``(shape, rate)``."""
    side, size = _Sides(curve).of(b)
    log_k = _k(curve, b)
    with np.errstate(all="ignore"):
        kinds = [known_at(some, np.array([[size]])) for some in side[:3]]
        c = log_k + b * side.middle
        # On ages from the middle of the hazards before the ranges, where the
        # two slopes have the least to do with each other
        sizes = [sizes_of(one.log + c) for one in kinds]
        weight = np.where(side.before.there, side.n * sizes[0].mid, 0.0)
        place = float(np.sum(weight * kinds[0].mean.mid) / np.sum(weight))
        rates = [one.mean - place for one in kinds]
        varies = [one.varies for one in kinds]
        whole, cross = second_derivative(side, sizes, rates, varies)
        flat = [Iv(np.ones_like(one.lo)) for one in rates]
        none = [Iv(np.zeros_like(one.lo)) for one in rates]
        level = second_derivative(side, sizes, flat, none)[0]
        bb, bk, kk = (float(one.mid[0]) for one in (whole, cross, level))
        # (the ages are turned round for ``b`` below 0)
        bk, place = side.sign * bk, side.sign * place + side.middle
        inverse = np.array([[-kk, bk], [bk, -bb]]) / (bb * kk - bk**2)
        rate = float(params_at(curve, b, log_k)[1])
        # log rate = c - b (place + middle / wide), and no more of b
        away = place + curve.middle / curve.wide
        turn = np.array([[1.0 / curve.wide, 0.0], [-away * rate, rate]])
        out = turn @ inverse @ turn.T
    return 0.5 * (out + out.T)


def _k(curve: Curve, b: float) -> float:
    return float(follow(curve, b).log_k[0])
