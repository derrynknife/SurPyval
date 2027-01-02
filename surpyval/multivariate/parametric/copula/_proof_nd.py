"""Whether the log-likelihood of a Clayton, Gumbel, Frank or Joe copula of
three or more series has a highest point, its margins held, and whether a fit
is proven to be it.

The parameter is one number, so the argument is that of :mod:`_proof`: numbers
``K`` that ``L''`` is not above over each cell of a grid, parabolas from the
fit outwards, and a bound that falls from some parameter on. What is new for
more series (the argument in full is in ``research/best_answer/copulas``):

*The curvature.* :mod:`_curvature_nd` has the terms; a row with right- or
interval-censored series, and the mass of a truncation window, is a signed sum
``P`` of them. Over a cell the ranges of ``P'`` and ``P''`` are those of the
sums. The range of ``P`` itself comes from its values at the two ends of the
cell, which the package works out without cancellation, and lines from there
with the least and the greatest ``P'``. Then ``(log P)'' = P''/P - (P'/P)^2``.

*Far out.* A row is at most as likely as what it says of some of its series.
So one observed in ``k >= 2`` of them is below the density of those (at most a
concave function of ``theta``, :meth:`ProblemND._dense_beyond`), and one
observed in one of them below its chance in any pair, for which the bounds of
two series hold.

*A window's mass.* For ``theta_1 < theta_2`` let ``phi = psi_1^-1(psi_2)``. In
all four families ``e^(-v phi)`` is the Laplace transform of a law ``G_v`` for
each ``v`` that the frailty ``V_1`` of ``psi_1`` can be. So the copula with
``theta_2`` is a mixture over ``V_1``, given which each series has the law it
has with ``theta_1``, but the series are no longer independent: they share a
draw from ``G_v``. Each falls below its limit the more surely the larger
that draw, so by Chebyshev's inequality the chance that all are above their
limits, or all below, is at least the product. It therefore rises with
``theta``.

*No maximum* (:func:`runs_off`), towards ``theta`` without bound:

- every row observed in two series or more has the same probability in all it
  was observed in, there is one at least, and what any row says of its other
  series holds at that probability with room to spare: those densities grow
  without bound, and every other factor tends to a number above 0;
- or no row is observed in two series, and each is likeliest at the limit,
  which no parameter reaches.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import gammaln

from surpyval.utils.intervals import Interval, widened
from surpyval.utils.maximum_proof import PROVEN_WITHIN

from . import _powers
from . import archimedean_nd as nd
from ._curvature import Curvature, _of_log, _of_mass, _tighter
from ._curvature_nd import CELLS, CellsND, Point
from ._proof import (
    _APART,
    _NEAR_A_SIDE,
    _ROUNDING,
    _WORK_CELL,
    _WORK_KIND,
    _WORK_VALUE,
    Problem,
    Proof,
    Rows,
    _by_its_numbers,
    _far_end,
    _Higher,
    _Stopped,
    _Work,
    prove_problem,
)
from .copula import _U_CLIP

#: The accuracy of the package's mass of a row with censored series, as a
#: share (``_LAST`` and ``_CANCELLED`` in ``archimedean_nd``).
_MASS = 1e-9

#: The work that a proof may take at a fit and on request, in the units of
#: ``_proof._Work``: about a fifth of the fit's own, and seconds.
AT_A_FIT, ON_REQUEST = 0.3, 50.0

#: A new start is made where it gains this share of a cell, and a cell is
#: split into so many.
_GAIN, _PARTS = 0.15, 4

#: The rounding of a term of a signed sum, as a share of one more than the
#: size of its log.
_DIGITS = 4e-15


class Group(NamedTuple):
    """Rows that say the same kind of thing: observed in as many series,
    left censored in as many, and so on. The families do not tell the series
    apart, so each kind has its columns, whichever series they were."""

    seen: npt.NDArray
    below: npt.NDArray
    above: npt.NDArray
    #: The lower and the upper ends of the intervals
    least: npt.NDArray
    most: npt.NDArray
    n: npt.NDArray
    #: 1, or -1 for the mass of a truncation window
    sign: float = 1.0

    @property
    def k(self) -> int:
        return self.seen.shape[1]

    @property
    def differences(self) -> int:
        return self.above.shape[1] + self.least.shape[1]


def groups_of(dims: list, weights: Any) -> list[Group]:
    """The rows by kind, and then the truncation windows."""
    weights = np.asarray(weights, dtype=float)
    U, low, high = (
        np.column_stack([np.asarray(d[k], dtype=float) for d in dims])
        for k in ("u", "ulo", "uhi")
    )
    codes = np.column_stack([np.asarray(d["c"]) for d in dims])
    out = _grouped(codes, U, low, high, weights, 1.0)
    if any(d["has_trunc"] for d in dims):
        ul, ur = (
            np.column_stack([np.asarray(d[k], dtype=float) for d in dims])
            for k in ("ul", "ur")
        )
        left, right = ul > 0.0, ur < 1.0
        ul, ur = (np.clip(z, _U_CLIP, 1 - _U_CLIP) for z in (ul, ur))
        # (9: a series with no window says nothing)
        codes = np.select([left & right, left, right], [2, 1, -1], 9)
        at = np.where(codes == 1, ul, ur)
        out += _grouped(codes, at, ul, ur, weights, -1.0)
    return out


def _grouped(
    codes: Any, U: Any, low: Any, high: Any, weights: Any, sign: float
) -> list[Group]:
    kinds = (0, -1, 1, 2)
    counts = np.column_stack([(codes == c).sum(axis=1) for c in kinds])
    out = []
    counted = weights > 0
    for kind in np.unique(counts[counted], axis=0):
        if kind.sum() < 2:
            continue  # (no two series: it does not depend on the parameter)
        rows = np.flatnonzero(counted & (counts == kind).all(axis=1))

        def of(code: int, values: Any) -> npt.NDArray:
            here = codes[rows] == code
            at = np.argsort(~here, axis=1, kind="stable")
            at = at[:, : int(here[0].sum())]
            return np.asarray(np.take_along_axis(values[rows], at, axis=1))

        out.append(
            Group(
                np.sort(of(0, U), axis=1),
                np.sort(of(-1, U), axis=1),
                np.sort(of(1, U), axis=1),
                of(2, low),
                of(2, high),
                weights[rows],
                sign,
            )
        )
    return out


def _rounding(g: Group) -> npt.NDArray:
    """How far each row's log-likelihood may be off by rounding, as a share
    of one more than its size, times its count (as in ``_proof``)."""
    U = np.hstack([g.seen, g.below, g.above, g.least, g.most])
    near = np.minimum(U, 1.0 - U).min(axis=1)
    out = 1.0 + _NEAR_A_SIDE / near
    if g.least.shape[1]:
        # A difference of two values of psi^-1 has the rounding of the larger
        out = out * np.sum(1.0 / np.maximum(g.most - g.least, 1e-300), axis=1)
    return np.asarray(_ROUNDING * out * g.n)


def _lost(family: Any, g: Group, t: float, rows: npt.NDArray) -> npt.NDArray:
    """What the signed sum of each row can lose to cancellation, as a share
    of its mass (``exp(rows)``): the rounding of its largest term, the row
    without its lower limits, for each of its terms, over the mass; or, where
    it has cancelled so far that the package takes the mass another way, of
    that."""
    whole = log_mass(
        family,
        g._replace(
            below=np.hstack([g.below, g.most]),
            above=g.above[:, :0],
            least=g.least[:, :0],
            most=g.most[:, :0],
        ),
        t,
    )
    m = g.differences
    least = nd._CANCELLED if m <= nd._FEW else nd._CANCELLED_MANY
    with np.errstate(over="ignore"):
        share = np.minimum(np.exp(whole - rows), 1.0 / least)
    return np.asarray(_DIGITS * 2.0**m * share * (1.0 + np.abs(whole)))


def _points(lo: Any, hi: Any) -> list[Point]:
    """The columns, as the points of ``_curvature_nd``."""
    return [
        (widened(a, b), widened(1.0 - b, 1.0 - a)) for a, b in zip(lo.T, hi.T)
    ]


class ProblemND(Problem):
    """The log-likelihood of one family of three or more series on given
    rows, as a function of its parameter."""

    def __init__(
        self, family: Any, dims: list, weights: Any, times: float = 1.0
    ) -> None:
        self.work = _Work(len(weights), times)
        self.family = self.base = family
        self.name = family.name
        self.mirrored = self.gaussian = False
        self.weights = np.asarray(weights, dtype=float)
        self.known = True
        self.groups = groups_of(dims, weights)
        self.roundings = [_rounding(g) for g in self.groups]
        self.cells: type[CellsND] = CELLS[self.name]
        self.low = float(family.bounds[0][0])
        self.high = np.inf
        self.calls = 0
        self.boxed = False
        self.points = [
            None if g.differences else _points(U, U)
            for g in self.groups
            for U in [np.hstack([g.seen, g.below])]
        ]

    def value(self, t: float) -> tuple[float, float]:
        """``L``, without the margins' densities and the rows that do not
        depend on the parameter, and the most that rounding can have changed
        it by."""
        self.calls += 1
        value = error = 0.0
        for g, off in zip(self.groups, self.roundings):
            self.work.take(_WORK_VALUE + 2**g.differences * g.n.size)
            rows = self._mass(g, t)
            if not np.isfinite(rows).all():
                return -np.inf, np.inf
            value += g.sign * float(g.n @ rows)
            error += float(off @ (1.0 + np.abs(rows)))
            if g.differences:
                error += float(g.n @ _lost(self.family, g, t, rows))
        return value, self.strain(t) * error

    # -- its curvature ------------------------------------------------------
    def bends(self, edges: npt.NDArray, whole: bool = False) -> npt.NDArray:
        family = self.cells
        if family.SWITCH is not None:
            i = int(np.searchsorted(edges, family.SWITCH))
            if 0 < i < edges.size - 1:
                parts = (edges[: i + 1], edges[i:])
                return np.concatenate([self.bends(e, whole) for e in parts])
        lo, hi = edges[:-1, None], edges[1:, None]
        cells = family(lo, hi)
        total = np.zeros(lo.shape[0])
        for g, points in zip(self.groups, self.points):
            n, series = g.n, g.k + g.below.shape[1]
            if points is None:
                each = _WORK_CELL * (series + g.differences)
                self.work.take(
                    2**g.differences
                    * (_WORK_KIND + each * lo.shape[0] * n.size)
                )
                curve = self._signed(cells, g, edges)
            else:
                self.work.take(
                    _WORK_KIND + _WORK_CELL * series * lo.shape[0] * n.size
                )
                f = cells.term(points[: g.k], points[g.k :])
                assert f is not None
                curve = _of_log(f)
            top = curve.bend.hi if g.sign > 0 else -curve.bend.lo
            top = np.where(np.isnan(top), np.inf, top)
            total = total + np.sum(
                np.broadcast_to(top, (lo.shape[0], n.size)) * n, axis=1
            )
        return total

    def _mass(self, g: Group, t: float) -> npt.NDArray:  # type: ignore
        """The log of the likelihood of each row of ``g`` at ``t``."""
        return log_mass(self.family, g, t)

    def _signed(
        self, cells: CellsND, g: Group, edges: npt.NDArray
    ) -> Curvature:
        """The curvature of rows with series that are differences."""
        logs = np.array([self._mass(g, float(t)) for t in edges])
        a, b = logs[:-1], logs[1:]
        base = Interval(0.5 * (a + b))
        seen, below = _points(g.seen, g.seen), _points(g.below, g.below)
        free: list = [None] * g.above.shape[1]
        sides = list(zip(free, _points(g.above, g.above)))
        sides += list(zip(_points(g.most, g.most), _points(g.least, g.least)))
        d = dd = Interval(np.zeros((1, 1)))
        for S in itertools.product((0, 1), repeat=len(sides)):
            chosen = [side[s] for side, s in zip(sides, S)]
            f = cells.term(seen, below + [p for p in chosen if p is not None])
            if f is None or f.d is None or f.dd is None:
                continue
            top = f.v - base
            size = widened(np.exp(top.lo), np.exp(top.hi))
            first = size * f.d
            second = size * f.dd + first * f.d
            if sum(S) % 2:
                first, second = -first, -second
            d, dd = d + first, dd + second
        w = cells.hi - cells.lo
        mass = _between(np.exp(a - base.lo), np.exp(b - base.lo), d, w)
        curve = _of_mass(mass, d, dd)
        # The same row as an integral of positive terms (lemma 3)
        box = cells.term(seen, below, [(b, a) for a, b in sides])
        if box is not None:
            one = _of_log(box)
            more = 0.25 * (one.slope.hi - one.slope.lo) ** 2
            bend = Interval(one.bend.lo, one.bend.hi + more)
            curve = _tighter(curve, Curvature(one.slope, bend))
        return curve

    def climb(self, *args: Any) -> tuple[float, float, float]:
        """:func:`climb`, which goes on while there is work left."""
        return climb(*args)

    # -- far out ------------------------------------------------------------
    def beyond(self, t: float, side: int) -> float:
        """A number that ``L`` is nowhere above from ``t`` on."""
        if side < 0:
            return np.inf  # (that end is a member of the family)
        far = 0.0
        dense: list = []
        for g in self.groups:
            if g.sign < 0:
                far -= float(g.n @ self._window_beyond(g, t))
            elif g.k >= 2:
                dense.append(g)
            elif g.k == 1:
                far += self._one_seen_beyond(g, t)
            else:
                far += float(g.n @ np.log(self._none_seen_beyond(g, t)))
        if not dense:
            return far
        value = slope = 0.0
        for g in dense:
            v, s = self._dense_beyond(g, t)
            value, slope = value + v, slope + s
        # (concave, so it falls from t on if it falls there)
        return far + value if slope < 0 else np.inf

    def _dense_beyond(self, g: Group, t: float) -> tuple[float, float]:
        """The value and the slope at ``t`` of a concave function of the
        parameter that the log density of the ``k`` observed series of the
        rows of ``g`` is nowhere above, summed over them.

        With the letters of :mod:`_curvature_nd`, the terms left out being
        below 0 (``q``, ``W`` and ``log S`` are not negative):

        - Clayton: ``sum_(0<i<k) log(1 + i theta) - theta sum (a_0 - a_j) +
          sum a_j - a_0``.
        - Gumbel: ``-(theta - 1) sum (X_0 - X_j) - (k - 1) X_0 + sum x_j - x_0
          + sum_(0<i<k) log(i theta - 1 + k x_0)``, as ``A <= k^(1/theta)
          x_0`` and ``r_(i+1) <= (i theta - 1 + A) r_i``.
        - Joe: ``-(theta - 1) sum (x_j - x_0) + (k - 1) x_0 + log((k - 1)!
          theta^(k - 1))``, the last a bound on ``N_k``.
        - Frank: ``-theta sum (u_j - u_0) + (k - 1) log(theta / (1 -
          e^-theta)) + log (k - 1)!``, as ``D_k >= c^(k - 1)`` and
          ``E_(k-1) <= (k - 1)!`` on [0, 1].
        """
        U, n, k = g.seen, g.n, g.k
        N = float(n.sum())
        i = np.arange(1.0, k)
        factorial = N * float(gammaln(k))
        if self.name == "Frank":
            d = float(n @ (U - U.min(axis=1, keepdims=True)).sum(axis=1))
            value = N * (k - 1) * np.log(t / -np.expm1(-t))
            return (
                value + factorial - t * d + self._slack(N, value),
                N * (k - 1) * (1.0 / t - 1.0 / np.expm1(t)) - d,
            )
        x = -np.log1p(-U) if self.name == "Joe" else -np.log(U)
        least, most = x.min(axis=1), x.max(axis=1)
        if self.name == "Joe":
            d = float(n @ (x - least[:, None]).sum(axis=1))
            rest = (k - 1) * float(n @ least) + factorial
            value = N * (k - 1) * np.log(t)
            out = value - (t - 1.0) * d + rest
            return out + self._slack(N, rest), N * (k - 1) / t - d
        rest = float(n @ (x.sum(axis=1) - most))
        if self.name == "Clayton":
            d = float(n @ (most[:, None] - x).sum(axis=1))
            value = N * float(np.sum(np.log1p(i * t)))
            return (
                value - t * d + rest + self._slack(N, rest),
                N * float(np.sum(i / (1.0 + i * t))) - d,
            )
        X, first = np.log(x), np.log(most)
        d = float(n @ (first[:, None] - X).sum(axis=1))
        inner = i * t - 1.0 + k * most[:, None]
        value = float(n @ np.sum(np.log(inner), axis=1))
        rest -= (k - 1) * float(n @ first)
        size = abs(rest) + float(n @ np.abs(first)) + abs(value)
        return (
            value - (t - 1.0) * d + rest + self._slack(N, size),
            float(n @ np.sum(i / inner, axis=1)) - d,
        )

    @staticmethod
    def _slack(n: float, size: float) -> float:
        return 1e-9 * (1.0 + n + abs(size))

    def _one_seen_beyond(self, g: Group, t: float) -> float:
        """For rows observed in one series: at most the chance, given it, of
        what they say of any one other."""
        best = 0.0
        one = g.seen[:, 0]
        for kind, sides in (
            ("below", (g.below, g.most)),
            ("above", (g.above, g.least)),
        ):
            for U in sides:
                for v in U.T:
                    r = Rows(kind, one, one, v, v, g.n, False)
                    best = min(best, self._given_beyond(r, t, 1))
        return best

    def _none_seen_beyond(self, g: Group, t: float) -> npt.NDArray:
        """For rows observed in none: at most the chance of what they say of
        one series, and of one below and another above, which falls."""
        chance = np.ones(g.n.size)
        down = np.hstack([g.below, g.most])
        up = np.hstack([g.above, g.least])
        for u in down.T:
            chance = np.minimum(chance, u)
        for v in up.T:
            chance = np.minimum(chance, 1.0 - v)
        for a, b in zip(g.least.T, g.most.T):
            chance = np.minimum(chance, b - a + 1e-15)
        for i, u in enumerate(down.T):
            for j, v in enumerate(up.T):
                if i >= g.below.shape[1] and j >= g.above.shape[1]:
                    if i - g.below.shape[1] == j - g.above.shape[1]:
                        continue  # (one interval's own two ends)
                side = self.family.pair._quadrant(u, v, False, True, (t,))
                chance = np.minimum(chance, side * (1.0 + 1e-9) + 1e-15)
        return chance

    def _window_beyond(self, g: Group, t: float) -> npt.NDArray:
        """The log of a number that the mass of each window is nowhere below
        from ``t`` on."""
        if not g.least.shape[1] and not (
            g.below.shape[1] and g.above.shape[1]
        ):
            return self._mass(g, t) - _MASS
        out = 1.0 - (
            np.sum(1.0 - g.below, axis=1)
            + np.sum(g.above, axis=1)
            + np.sum(1.0 - g.most + g.least, axis=1)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(out > 0, np.log(out), -np.inf) - _MASS


def log_mass(family: Any, g: Group, t: float) -> npt.NDArray:
    """The log of the likelihood of each row of ``g`` at the parameter ``t``,
    without the margins' densities."""
    name, theta = family.name, family._theta([t])

    def add(U: npt.NDArray) -> npt.NDArray:
        return np.asarray(nd._log_t(name, U, theta), dtype=float)

    with np.errstate(all="ignore"):
        upper = add(g.most)
        start = np.logaddexp.reduce(
            np.hstack([add(g.seen), add(g.below), upper]),
            axis=1,
            initial=-np.inf,
        )
        s = np.hstack([add(g.above), nd._log_difference(add(g.least), upper)])
        out = nd._log_mass(name, start, s, g.k, theta)
        return np.asarray(
            out + np.sum(nd._log_dt(name, g.seen, theta), axis=1)
        )


def climb(
    value: Callable[[float], tuple[float, float]],
    bends: Callable[[npt.NDArray], npt.NDArray],
    edges: npt.NDArray,
    K: npt.NDArray,
    top: float,
    slope: float,
    level: float,
    snapped: Callable[[float], float] = float,
) -> tuple[float, float, float]:
    """As :func:`._proof._climb`, but where the parabolas are stuck the cells
    since the last start are split and gone over again, not only the one they
    are stuck in, until the work allowed is done.

    The curvature of rows with several censored series is far from its
    ceiling on a wide cell, and costs many times a value of ``L``: so a new
    start is made wherever it gains a fair part of a cell."""
    highest = top
    x, j = float(edges[0]), 0
    start = (x, top, slope, j)
    looked = False
    while j < K.size:
        end = float(edges[j + 1])
        k, s = float(K[j]), end - x
        ok = np.isfinite(k)
        if ok:
            peak = max(top, top + slope * s + 0.5 * k * s * s)
            if k < 0 < slope < -k * s:
                peak = max(peak, top - 0.5 * slope * slope / k)
        if ok and peak <= level:
            highest = max(highest, peak)
            top = top + slope * s + 0.5 * k * s * s
            slope = slope + k * s
            x, j = end, j + 1
            continue
        room = level - top
        reach = 0.0
        if ok and room > 0:
            root = slope * slope + 2.0 * k * room
            reach = 2.0 * room / (slope + np.sqrt(max(root, 0.0)))
        reach = min(reach, s)
        new = x + 0.9 * reach
        wide = end - float(edges[j])
        if ok and new - start[0] > _GAIN * wide:
            h = 0.02 * (new - start[0])
            new = snapped(new)
            back = snapped(new - h)
            h = new - back
            if not (back >= start[0] and x <= new <= x + reach and h > 0):
                raise _Stopped
            (a, e0), (b, e1) = value(back), value(new)
            if not np.isfinite(a + b):
                raise _Stopped
            if b - e1 > level:
                raise _Higher(new)
            highest = max(highest, level)
            i = max(int(np.searchsorted(edges, back, "right")) - 1, 0)
            bend = max(float(np.max(K[i : j + 1 if new > x else j])), 0.0)
            slope = (b - a + e0 + e1) / h + 0.5 * bend * h
            x, top = new, b + e1
            start = (x, top, slope, j)
            continue
        if not looked:
            # Before more work: the function may well be higher further on
            looked = True
            ahead = edges[j + 1 :]
            for at in ahead[:: max(ahead.size // 8, 1)]:
                a, e0 = value(float(at))
                if a - e0 > level:
                    raise _Higher(float(at))
        # From the last start: the cells that curve up most, and this one
        first = start[3]
        cells = np.arange(first, j + 1)
        cost = np.where(np.isfinite(K[cells]), K[cells], np.inf)
        cost = cost * np.diff(edges)[cells] ** 2
        cost[-1] = np.inf
        split = np.sort(cells[np.argsort(-cost, kind="stable")[:3]])
        if not wide > 1e-9 * (1.0 + abs(x)):
            raise _Stopped
        for c in split[::-1]:
            a, b = float(edges[c]), float(edges[c + 1])
            if a < x < b and x - a > 0.1 * (b - a):
                fine = np.r_[a, x, np.linspace(x, b, _PARTS + 1)[1:]]
            else:
                fine = np.linspace(a, b, _PARTS + 1)
            new_K = bends(fine)
            # (what held for the whole cell holds for its parts)
            new_K = np.fmin(new_K, K[c])
            edges = np.concatenate([edges[:c], fine, edges[c + 2 :]])
            K = np.concatenate([K[:c], new_K, K[c + 1 :]])
        x, top, slope, _ = start
        j = min(int(np.searchsorted(edges, x, "right")) - 1, K.size - 1)
        start = (x, top, slope, j)
    return highest, top, slope


def _between(a: Any, b: Any, d: Interval, w: Any) -> Interval:
    """The range of a function over a cell of width ``w``, from its values
    ``a`` and ``b`` at the ends (to a share ``_MASS``) and the range ``d`` of
    its slope: it is above the higher of the lines from the ends with the
    steepest slopes down, and below the lower of those with the steepest
    up."""

    def least(a: Any, b: Any, down: Any, up: Any) -> Any:
        # a - down s and b - up (w - s), where they cross
        down, up = np.maximum(down, 0.0), np.maximum(up, 0.0)
        both = down + up
        with np.errstate(all="ignore"):
            cross = (up * a + down * b - down * up * w) / both
            inner = (cross <= a) & (cross <= b)
        return np.where((both > 0) & inner, cross, np.minimum(a, b))

    lo = least(a, b, -d.lo, d.hi)
    hi = -least(-a, -b, d.hi, -d.lo)
    return widened(lo, hi, 4 * _MASS)


def covers(family: Any) -> bool:
    """Whether ``family`` is one of the four copulas of more series."""
    return type(family) is nd.ArchimedeanCopulaND


def _by_numbers(dims: list, weights: Any) -> bool:
    """Whether the likelihood of every counted row is that of its
    probabilities, which is what is proven here, and not taken from its
    margins' logs (``_rows_in_logs``)."""
    counted = np.asarray(weights, dtype=float) > 0
    return all(bool(_by_its_numbers(d)[counted].all()) for d in dims)


def prove(
    family: Any,
    dims: list,
    weights: Any,
    theta: float,
    within: float = PROVEN_WITHIN,
    times: float = 1.0,
) -> Proof:
    """As :func:`._proof.prove`, for the copula of three or more series, with
    ``times`` the work that a proof at a fit may take."""
    if not (np.isfinite(theta) and _by_numbers(dims, weights)):
        return Proof(theta, None)
    problem = ProblemND(family, dims, weights, times)
    if times <= 1:
        # It would not be done in time: the first cells alone take this
        first = sum(
            _WORK_KIND + _WORK_CELL * (g.k + g.below.shape[1]) * 36 * g.n.size
            for g in problem.groups
        )
        if first > problem.work.left or any(
            g.differences for g in problem.groups
        ):
            return Proof(theta, None)
    return prove_problem(problem, None, theta, within)


def runs_off(groups: list[Group]) -> str | None:
    """How the likelihood of rows of three or more series, the margins held,
    is proven to have no maximum as ``theta`` grows: ``"unbounded"``,
    ``"limit"`` or ``None``.

    Towards perfect dependence, all series at one probability:

    - ``"unbounded"``. The density of ``k >= 2`` series at one probability
      ``u`` grows as ``theta^(k - 1)``. What a row says of its others, given
      them, tends to 1 where it holds at ``u`` with room to spare: each of the
      others adds to ``T`` a share of it that tends to 0 where it is at most
      something above ``u``, and one that grows without bound where it is above
      something below ``u``, and ``psi^(k)(T (1 + e)) / psi^(k)(T)`` tends to
      1, and to 0. With none observed, or one, the chance of a row tends to
      that of the part of the diagonal in it, a number above 0. A window's
      mass is at most 1, and divides.
    - ``"limit"``. Given one series, the chance of the others tends to 1 in
      the same way, and is below it at every ``theta``. The chance that all
      series are below their limits, or all above, tends to that of the most
      demanding one, and is below it. All of them come near together.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.multivariate.parametric.copula._proof_nd import (
    ...     groups_of,
    ...     runs_off,
    ... )
    >>> u = np.array([0.2, 0.5, 0.7])
    >>> dim = {"c": np.zeros(3), "u": u, "ulo": u, "uhi": u,
    ...        "ul": 0 * u, "ur": 0 * u + 1, "has_trunc": False}
    >>> runs_off(groups_of([dim, dim, dim], np.ones(3)))
    'unbounded'
    """
    dense = any(g.k >= 2 for g in groups if g.sign > 0)
    if not groups or not (dense or all(g.sign > 0 for g in groups)):
        return None
    for g in groups:
        if g.sign < 0:
            continue
        top = np.hstack([g.below, g.most, np.ones((g.n.size, 1))]).min(axis=1)
        end = np.hstack([g.above, g.least, np.zeros((g.n.size, 1))])
        bottom = end.max(axis=1)
        if g.k:
            u = g.seen[:, 0]
            # (at the clip, two values may not have been one)
            tied = (g.seen == g.seen[:, :1]).all(axis=1) & (
                (u > _U_CLIP) & (u < 1.0 - _U_CLIP) | (g.k == 1)
            )
            if not (tied & (top - u > _APART) & (u - bottom > _APART)).all():
                return None
        elif dense:
            if not (top - bottom > _APART).all():
                return None
        elif g.least.shape[1] or (g.below.shape[1] and g.above.shape[1]):
            return None
    return "unbounded" if dense else "limit"


def exists(family: Any, dims: list, weights: Any, theta: float) -> bool | None:
    """Whether the likelihood is proven to have a maximum over the family's
    parameter, the margins held (``True``), or to have none (``False``);
    ``None`` where neither is.

    It is continuous on the closed range ``theta`` has below infinity, so it
    has a maximum where it is lower than at some ``theta``, the one given say,
    from some other on. That is always so where a row sees two series at
    different probabilities (:meth:`ProblemND._dense_beyond`)."""
    problem = ProblemND(family, dims, weights, np.inf)
    if runs_off(problem.groups) is not None:
        return False
    power = _powers.total(dims, weights)
    if power > 0:
        return False
    if not problem.groups:
        return True  # (the likelihood is level)
    if power < 0 and not _powers.windowed(dims):
        return True
    if not _by_numbers(dims, weights):
        return None
    with np.errstate(all="ignore"):
        here, error = problem.value(theta)
        try:
            _far_end(problem, theta, 1, here - error)
        except _Stopped:
            return None
    return True
