"""Proofs for :mod:`~surpyval.univariate.equivalence`: that a fit is the
maximum, or that there is none.

**In logs the two clocks' likelihood is a one-sample fit's.** A failure at
``(h, s)`` adds ``f(T) (1 + k s / h)``, ``T = h + k s``, which is ``f(T) T /
h``: the density of ``log T``, and a term without parameters. (With ``h = 0``
it is ``f(k s) k = f(T) T / s``.) So ``k`` counts only through the ``log T_i``,
and so does a covariate's pace, which adds to them. The ceilings of
:mod:`~surpyval.univariate._profile_proof` need no more: ``log(h + k s)``
bends down in the share ``k / (1 + k)``, being the log of a straight line,
and up in ``log k``.

**There is a maximum, or none** (at least one exact failure; Weibull,
LogNormal, LogLogistic, and a Gamma with failures alone):

1. *One combined age.* Some ``k`` gives every failure one combined age that
   every other row allows: no upper limit (:func:`refuse_one_age`). The only
   candidates are where two failures' ages cross, a ratio of the data's own
   numbers, so it is decided in fractions. An Exponential can't concentrate.
2. *k to infinity.* Else the best log-likelihood at each ``k`` is finite and
   continuous in the share from 0 to 1. At 1 it is that of a fit to the second
   clock alone, which the model does not have. So there is a maximum exactly
   where some ``k`` does at least as well, and none where every ``k`` does
   worse (:func:`rises_to_infinity`). Where some failure, but not every
   one, has no reading on the second clock, their ages part without limit
   towards 1, the likelihood falls without limit, and there is a maximum. The
   same is so towards 0 with the first clock, whose end the model has.

   Where no failure has one, the others' ages run off from theirs. A unit
   running, or an interval's start, among them does the same; if there is
   none, the rest become certain, and there is no maximum
   (:func:`_refuse_certain_at_an_end`).

**Late entry** is proven for an Exponential with any rows, which is concave
in the rate and the rate times ``k`` (:func:`_exponential`), and for a
Weibull with failures and running units
(:mod:`~surpyval.univariate._late_entry_proof`), both without covariates.

Not proven: other late entry, and a Gamma with rows that are not exact
failures.
"""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate._late_entry_proof import LateEntry
from surpyval.univariate._late_entry_proof import judge as judge_late
from surpyval.univariate._late_entry_proof import scale_short
from surpyval.univariate._profile_proof import (
    NO_PATH,
    OTHER_LIFE,
    SLACK,
    WHY_PROVEN,
    Existence,
    Nodes,
    Path,
    Rows,
    Verdict,
    as_array,
    as_it_is,
    ceilings,
    climbed,
    concave_verdict,
    cover,
    fit_nodes,
    from_z,
    lowest,
    peak_inside,
    rows_of,
    same_place,
    settle,
    slopes,
    to_z,
)
from surpyval.utils import maximum_check as known
from surpyval.utils.aliases import canonical_name, is_own
from surpyval.utils.linalg import finite_svd
from surpyval.utils.maximum_check import MaximumCheck
from surpyval.utils.maximum_proof import PROVEN_WITHIN, prove
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    fitted_anyway,
    no_maximum_refusal,
)

_Array = npt.NDArray


class TwoClocks(Path):
    """The log of ``h + k s`` of each point, with ``k`` in units that make
    the two clocks of one size: from 0 to infinity, where the second clock
    alone counts. Bends up in ``log k`` and down in ``k / (1 + k)``.

    With ``w`` each failure's density has the factor ``(1 + k w) / (h + k
    s)`` too (a power rate of ageing). The log of its upper part bends as the
    log ages do, and that of its lower part the other way, so each is below
    its tangent or its chord."""

    def __init__(
        self,
        rows: Rows,
        h: _Array,
        s: _Array,
        best: float,
        w: _Array | None = None,
    ) -> None:
        self.rows, self.h, self.s, self.best = rows, h, s, best
        self.w, self.n = w, rows.n[: rows.exact]
        self._last: Any = None
        #: Points that count for nothing at an age of 0
        self.light = np.zeros(h.size, dtype=bool)
        self.light[rows.exact : rows.exact + rows.right] = True
        self.light[rows.low] = True
        #: Whether a point is at an age of 0 whatever k is
        self.at_zero = bool(np.any((h == 0) & (s == 0)))
        #: Whether the life can be fitted at each end
        self.at_low = bool(np.all((h > 0) | self.light))
        self.at_high = bool(np.all((s > 0) | self.light))

    def ages(self, q: _Array) -> tuple[_Array, _Array | None, _Array]:
        # (the ranges on either side of a value ask for its ages in turn)
        key = q.tobytes()
        if self._last is not None and self._last[0] == key:
            return self._last[1]
        far = np.isinf(q)
        k = np.where(far, 1.0, q)
        T = k[:, None] * self.s
        T[~far] += self.h
        gone = None
        if self.at_zero or np.any(far) or np.any(q == 0):
            gone = T == 0
            T[gone] = 1.0
        y = np.log(T) - np.where(far, 0.0, np.log1p(k))[:, None]
        if gone is not None:
            y[gone] = np.where(self.light, 0.0, -np.inf)[np.nonzero(gone)[1]]
            gone = gone if gone.any() else None
        c = np.zeros(q.size)
        if self.w is not None:
            c = (np.log(self._rate(q)) - y[:, : self.rows.exact]) @ self.n
        self._last = (key, (y, gone, c))
        return y, gone, c

    def _rate(self, q: _Array) -> _Array:
        """Each failure's ``(1 + k w) / (1 + k)``."""
        k = q[:, None]
        end = np.isinf(k)
        k = np.where(end, 1.0, k)
        w = as_array(self.w)
        return as_array(np.where(end, w, (1.0 + k * w) / (1.0 + k)))

    def least_in_share(
        self, nodes: Nodes, y: _Array, q: _Array, to: _Array
    ) -> tuple[_Array, _Array, _Array, _Array]:
        """The least that ``S`` can be at ``to``, by the bends in ``k / (1 +
        k)``, and the largest ``|y|`` in it; what the log ages move by, and
        the step."""
        y_to, gone, _ = self.ages(to)
        if gone is not None:
            y_to = np.where(gone & self.light, -np.inf, y_to)
        far, far_to = np.isinf(q), np.isinf(to)
        a, b = np.where(far, 1.0, q), np.where(far_to, 1.0, to)
        step = np.where(
            far,
            -1.0 / (1.0 + b),
            np.where(
                far_to,
                1.0 / (1.0 + a),
                (b - a) / ((1.0 + a) * (1.0 + b)),
            ),
        )
        tangent = (self.s - self.h) * np.exp(-y) * step[:, None]
        return *lowest(nodes.pull, y, tangent, y_to - y), y_to - y, step

    def in_share(
        self, nodes: Nodes, y: _Array, q: _Array, to: _Array
    ) -> _Array:
        """The ceilings at ``to``, by the bends in ``k / (1 + k)``."""
        S, size, moved, step = self.least_in_share(nodes, y, q, to)
        move = np.zeros(q.size)
        if self.w is not None:
            e = self.rows.exact
            rise = (self.w - 1.0) / self._rate(q) * step[:, None]
            move = (rise - moved[:, :e]) @ self.n
        return ceilings(self.rows, nodes, S, move, size)

    def _late(self, q: _Array) -> _Array:
        """The slope of the log age in ``log k``: the second clock's part."""
        k = q[:, None]
        with np.errstate(all="ignore"):
            part = 1.0 / (1.0 + self.h / (k * self.s))
        return np.where(self.s == 0, 0.0, np.where(k == 0, 0.0, part))

    def half(self, nodes: Nodes, y: _Array, q: _Array, to: _Array) -> _Array:
        S, size = as_it_is(nodes.pull, y)
        first = ceilings(self.rows, nodes, S, np.zeros(q.size), size)
        out = self.in_share(nodes, y, q, to)
        both = (q > 0) & (to > 0) & np.isfinite(q) & np.isfinite(to)
        if both.any():
            other = self._in_log(
                nodes, y, np.where(both, q, 1.0), np.where(both, to, 1.0)
            )
            out = np.where(both, np.minimum(out, other), out)
        return np.maximum(first, out)

    def _in_log(
        self, nodes: Nodes, y: _Array, q: _Array, to: _Array
    ) -> _Array:
        """The ceilings at ``to``, by the bends in ``log k``."""
        y_to = self.ages(to)[0]
        chord = y_to - y + (np.log1p(to) - np.log1p(q))[:, None]
        tangent = self._late(q) * np.log(to / q)[:, None]
        S, size = lowest(nodes.pull, y, tangent, chord)
        move = np.zeros(q.size)
        if self.w is not None:
            rise = np.log1p(to[:, None] * self.w)
            rise -= np.log1p(q[:, None] * self.w)
            move = (rise - tangent[:, : self.rows.exact]) @ self.n
        return ceilings(self.rows, nodes, S, move, size)

    def to_end(self, nodes: Nodes, y: _Array, q: _Array, up: bool) -> _Array:
        if (up and np.isinf(q[0])) or (not up and q[0] == 0):
            return np.array([-np.inf])
        # (No C is added for a power rate: its two clocks are above 0 at every
        # reading, so that all slopes rise to 1. The pulls add up to 0, so
        # what is asked for below, a sum above 0, then never is.)
        # The slope of a log age in log k rises to 1, or stays at 0 (s = 0);
        # it falls to 0, or stays at 1 (h = 0)
        here = self._late(q)
        limit = np.where(self.s > 0, 1.0, 0.0)
        if not up:
            here, limit = -here, np.where(self.h > 0, 0.0, -1.0)
        pull = nodes.pull
        if pull.ndim == 3:
            here, limit = here[:, None, :], limit[None, None, :]
        rise = np.sum(np.where(pull > 0, pull * here, pull * limit), axis=-1)
        steady = rise > 1e-9 * np.sum(np.abs(pull), axis=-1)
        if pull.ndim == 3:
            steady = np.all(steady, axis=1)
        S, size = as_it_is(pull, y)
        top = ceilings(self.rows, nodes, S, np.zeros(1), size)
        return np.where(steady, top, np.inf)

    def between(self, one: _Array, two: _Array) -> _Array:
        inner = (one > 0) & np.isfinite(two)
        a, b = np.where(inner, one, 1.0), np.where(inner, two, 2.0)
        a, b = np.log(a), np.log(b)
        mid = 0.5 * (a + b)
        if 0 < self.best < np.inf:
            c = np.log(self.best)
            da, db = np.abs(a - c), np.abs(b - c)
            with np.errstate(all="ignore"):
                root = np.sqrt(da * db)
            root = np.where(np.minimum(da, db) == 0, 0.75 * (da + db), root)
            same = (a >= c) | (b <= c)
            mid = np.where(same, c + np.where(a >= c, root, -root), mid)
        # an end: half as far from it
        with np.errstate(all="ignore"):
            share = two / (1.0 + two) / 2.0
            low = share / (1.0 - share)
            rest = 0.5 / (1.0 + one)
            high = (1.0 - rest) / rest
        low = np.where(np.isinf(two), 1.0, low)
        return np.where(inner, np.exp(mid), np.where(one == 0, low, high))

    def further(self, q: float, up: bool) -> float | None:
        if up:
            q = 10.0 * max(q, 1.0) ** 1.7
            return q if q < 1e280 else None
        q = 0.1 * min(q, 1.0) ** 1.7
        return q if q > 1e-280 else None

    def grid(self, theta: _Array, shape: float) -> _Array:
        """Where the life is fitted first: closer together the nearer to
        the fit."""
        ends = ([0.0] if self.at_low else []) + (
            [np.inf] if self.at_high else []
        )
        if not 0 < self.best < np.inf:
            share = np.geomspace(1e-3, 0.5, 9)
            inside = np.concatenate([share / (1 - share), (1 - share) / share])
            return np.unique(np.concatenate([ends, [self.best], inside]))
        y, gone, _ = self.ages(np.array([self.best]))
        part = self._late(np.array([self.best]))[0]
        pull = pulls(self.rows, y, theta, shape, gone)
        bend = shape * float(np.sum(np.abs(pull) * part * (1.0 - part)))
        if self.w is not None:
            bend += 0.25 * float(np.sum(self.n))
        first = min(np.sqrt(SLACK / max(bend, 1e-300)), 0.1)
        if not first > 0:
            first = 0.01
        far = first * 2.7 ** np.arange(
            1 + int(np.ceil(np.log(14.0 / first) / np.log(2.7)))
        )
        at = self.best * np.exp(np.concatenate([-far, [0.0], far]))
        return np.unique(np.concatenate([ends, at]))


def pulls(
    rows: Rows, y: _Array, theta: _Array, shape: float, gone: Any
) -> _Array:
    z = (rows.X @ theta)[None, :] + shape * np.where(np.isfinite(y), y, 0.0)
    return -rows.n * slopes(rows, z, gone)[0]


class Units(NamedTuple):
    """The units the clocks are measured in on a :class:`TwoClocks`."""

    h: float
    s: float

    def inner(self, k: float) -> float:
        """``k`` on the path."""
        return k * self.s / self.h

    def outer(self, q: float) -> float:
        """``k`` as the model has it."""
        return q * self.h / self.s

    def shift(self, q: float) -> float:
        """What the log of a combined age is above the path's."""
        return float(np.log(self.h) + np.log1p(q))


def path_of(dist: Any, d: Any, k: float) -> tuple[TwoClocks, Units] | None:
    """The path of the data ``d`` of a fit of ``dist`` at ``k``, and its
    units; ``None`` where the ceiling does not serve."""
    if d.i_tl.size:
        return None
    kinds = {
        "exact": d.i_obs,
        "right": d.i_right,
        "left": d.i_left,
        "interval": d.i_int,
    }
    made = rows_of(canonical_name(dist), kinds, d.n, d.Z)
    if made is None:
        return None
    rows, row, lower = made
    h = np.where(lower, d.h_lo[row], d.h[row])
    s = np.where(lower, d.s_lo[row], d.s[row])
    units = Units(float(np.max(h)), float(np.max(s)))
    if not (units.h > 0 and units.s > 0):
        return None
    h, s, best = h / units.h, s / units.s, units.inner(k)
    path = TwoClocks(rows, h, s, best)
    if rows.interval:
        fewer, kept = rows.without_intervals()
        path.relaxed = TwoClocks(fewer, h[kept], s[kept], best)
    return path, units


def _exponential(d: Any, rate: float, k: float) -> Verdict:
    """The proof for an Exponential life, any censoring and late entry.

    Its cumulative hazard at ``(h, s)`` is ``u h + v s``, ``u`` the rate and
    ``v = k u``. A failure adds the log of that (and its negative), a unit
    running its negative, a late entry the thing itself; one found failed adds
    ``log(1 - exp(-(u h + v s)))`` and an interval that of its width and the
    negative of its start. All are concave in ``(u, v)``, over ``u > 0`` and
    ``v >= 0``. Where the fit is at ``v = 0`` with a slope below 0 in ``v``,
    the tangent planes there fall with ``v``, and those of ``u`` alone are
    left. ``u = 0``, the second clock alone, is not in the model: the best
    there, with its gap, has to be lower."""
    unit_h, unit_s = float(np.max(d.h)), float(np.max(d.s))
    if not (unit_h > 0 and unit_s > 0):
        return Verdict()
    clocks = np.column_stack([d.h / unit_h, d.s / unit_s])
    low = np.column_stack([d.h_lo / unit_h, d.s_lo / unit_s])
    entry = np.column_stack([d.hl / unit_h, d.sl / unit_s])
    n = d.n
    exact, left, wide = d.i_obs, d.i_left, d.i_int
    alone = n @ entry
    for rows, at in ((d.i_right, clocks), (exact, clocks), (wide, low)):
        alone = alone - n[rows] @ at[rows]
    A = clocks[exact]
    B = np.concatenate([clocks[left], (clocks - low)[wide]])
    nA, nB = n[exact], np.concatenate([n[left], n[wide]])

    def fun(t: _Array) -> tuple[float, _Array]:
        a, b = A @ t, B @ t
        value = alone @ t + nA @ np.log(a) + nB @ np.log(-np.expm1(-b))
        return float(value), alone + (nA / a) @ A + (nB / np.expm1(b)) @ B

    def information(t: _Array) -> _Array:
        a, b = A @ t, B @ t
        bend = nB / (-np.expm1(-b) * np.expm1(b))
        return (A.T * (nA / a**2)) @ A + (B.T * bend) @ B

    at = np.array([rate * unit_h, rate * k * unit_s])
    to_rate = np.array([unit_h, unit_s])

    def back(t: _Array) -> _Array:
        u, v = np.append(t, 0.0)[:2] / to_rate
        return np.array([u, v / u])

    with np.errstate(all="ignore"):
        if not _second_alone(fun, information, A, B, nA, nB, alone) < (
            fun(at)[0] - _BELOW
        ):
            return Verdict()

    if k > 0:
        return concave_verdict(
            fun, information, at, lambda t: bool(np.all(t > 0)), back
        )

    def fun_u(t: _Array) -> tuple[float, _Array]:
        value, slope = fun(np.array([t[0], 0.0]))
        # (no proof from a plane that rises with v)
        return value, slope[:1] if slope[1] <= 0 else np.array([np.nan])

    return concave_verdict(
        fun_u,
        lambda t: information(np.array([t[0], 0.0]))[:1, :1],
        at[:1],
        lambda t: bool(t[0] > 0),
        back,
    )


def _second_alone(
    fun: Any,
    information: Any,
    A: _Array,
    B: _Array,
    nA: _Array,
    nB: _Array,
    alone: _Array,
) -> float:
    """A ceiling of :func:`_exponential`'s log-likelihood at ``u = 0``, where
    it is concave in ``v``."""
    if np.any(A[:, 1] == 0) or np.any(B[:, 1] == 0):
        # (a failure that cannot have been)
        return -np.inf
    total = float(nB @ B[:, 1] - alone[1])
    if not total > 0:
        return np.inf

    def fun_v(t: _Array) -> tuple[float, _Array]:
        value, slope = fun(np.array([0.0, t[0]]))
        return value, slope[1:]

    proof = prove(
        fun_v,
        lambda t: information(np.array([0.0, t[0]]))[1:, 1:],
        [float(nA.sum() + nB.sum()) / total],
        lambda t: bool(t[0] > 0),
    )
    if not proof.holds or proof.short_by is None:
        return np.inf
    return fun_v(proof.at)[0] + proof.short_by


def _with_late_entry(d: Any, own: _Array, k: float, full: bool) -> Verdict:
    """The proof for a Weibull, of failures and units running of which some
    entered late (:mod:`~surpyval.univariate._late_entry_proof`)."""
    if d.i_left.size or d.i_int.size or not d.i_obs.size:
        return Verdict()
    order = np.concatenate([d.i_obs, d.i_right])
    unit = np.array([np.max(d.h), np.max(d.s)])
    if not np.all(unit > 0):
        return Verdict()
    rows = LateEntry(
        np.column_stack([d.h, d.s])[order] / unit,
        np.column_stack([d.hl, d.sl])[order] / unit,
        d.n[order],
        d.i_obs.size,
    )
    inner = k * unit[1] / unit[0]
    q = inner / (1.0 + inner)
    alpha, s = float(own[0]), float(own[1])
    hazard = d.n @ (((d.h + k * d.s) / alpha) ** s)
    hazard -= d.n @ (((d.hl + k * d.sl) / alpha) ** s)
    gap, better = judge_late(rows, q, s, scale_short(hazard, rows.R), full)
    if better is None:
        return Verdict(gap=gap)
    q, s = better
    k = q / (1.0 - q) * unit[0] / unit[1]
    W = d.n @ ((d.h + k * d.s) ** s) - d.n @ ((d.hl + k * d.sl) ** s)
    return Verdict(better=np.array([(W / rows.R) ** (1.0 / s), s, k]))


def refuse_every_k(dist: Any, d: Any) -> None:
    """Refuse an Exponential's data for which every ``k`` does equally well
    (the end of Theorem 4 of docs/proofs/equivalence_ageing.rst).

    In ``u`` and ``v = k u`` the failures, the units found failed and the
    widths of the intervals bend the log-likelihood, each along its own
    readings, and the rest is linear. If those are all in one proportion,
    and the linear part's total is in the same one, only one combination of
    ``u`` and ``v`` counts."""
    if canonical_name(dist) != "Exponential" or d.names or not is_own(dist):
        return
    if fitted_anyway():
        return
    end, start = np.column_stack([d.h, d.s]), np.column_stack([d.h_lo, d.s_lo])
    entry = np.column_stack([d.hl, d.sl])
    along = np.concatenate([end[d.i_obs], end[d.i_left]])
    parts = [end[d.i_obs], end[d.i_right], start[d.i_int], entry]
    counts = [d.n[d.i_obs], d.n[d.i_right], d.n[d.i_int], -d.n]

    def exact(row: Any) -> list[Fraction]:
        return [Fraction(float(v)) for v in row]

    curved = [exact(row) for row in np.unique(along, axis=0)]
    for i in d.i_int:
        (h1, s1), (h0, s0) = exact(end[i]), exact(start[i])
        curved.append([h1 - h0, s1 - s0])
    h, s = curved[0]
    if any(h * other[1] != s * other[0] for other in curved[1:]):
        return
    total = [Fraction(0), Fraction(0)]
    for rows, n in zip(parts, counts):
        for row, count in zip(rows, n):
            for j, v in enumerate(exact(row)):
                total[j] += int(count) * v
    if h * total[1] != s * total[0]:
        return
    a, b = d.clocks
    raise ValueError(
        f"Every k fits an Exponential life to these data equally well: all "
        f"the failures used {b} and {a} in one proportion, and so did all "
        "the units taken together, so k cannot be estimated. Give the fit "
        "failures of units that use the clocks at different rates, or fit "
        f"the distribution to {a} alone."
    )


def judge(
    name: str,
    dist: Any,
    d: Any,
    own: _Array,
    k: float,
    beta: _Array,
    full: bool = False,
) -> Verdict:
    """What is proven of the fit with the distribution's parameters ``own``,
    ``k`` and the coefficients ``beta``. ``full`` takes as long as it needs,
    for a proof asked for and not made at every fit."""
    if not is_own(dist):
        return Verdict()
    family = canonical_name(dist)
    if family == "Exponential" and not d.names:
        concave = _exponential(d, float(own[0]), k)
        if concave.gap is not None or concave.better is not None:
            return concave
    if family == "Weibull" and d.i_tl.size and not d.names:
        return _with_late_entry(d, own, k, full)
    made = path_of(dist, d, k)
    if made is None:
        return Verdict()
    path, units = made
    q = units.inner(k)
    with np.errstate(all="ignore"):
        theta, s = to_z(family, own, beta, path.rows, units.shift(q))
        found = settle(path, q, theta, s, full=full)
        if found.gap is None:
            if rises_to_infinity(path, found.value - PROVEN_WITHIN):
                inside, peak, there_already = peak_inside(path), None, False
                if inside is not None:
                    there_already = same_place(q, inside[0])
                    q, theta, s = inside
                    there = from_z(family, theta, s, path.rows, units.shift(q))
                    peak = np.concatenate(
                        [there[0], [units.outer(q)], there[1]]
                    )
                return Verdict(
                    refusal=_one_clock(name, d),
                    better=peak,
                    at_peak=there_already,
                )
            if found.at_end or found.better is None:
                return Verdict()
        if found.better is None:
            return Verdict(gap=found.gap)
        q, theta, s = found.better
        own, beta = from_z(family, theta, s, path.rows, units.shift(q))
    return Verdict(better=np.concatenate([own, [units.outer(q)], beta]))


def maximum_exists(name: str, dist: Any, d: Any) -> Existence:
    """Whether the log-likelihood of ``dist`` on the two clocks of ``d`` has
    a highest value, with no fit made first."""
    if not is_own(dist):
        return Existence(None, OTHER_LIFE)
    try:
        refuse_one_age(name, dist, d)
    except NoFiniteMaximumError as refused:
        return Existence(False, str(refused))
    if canonical_name(dist) == "Exponential" and not d.names:
        age = float(d.n @ d.h) / float(np.sum(d.n[d.c != 1]))
        if age > 0:
            concave = _exponential(d, 1.0 / age, d.k_ref())
            if concave.gap is not None or concave.better is not None:
                return Existence(True)
    made = path_of(dist, d, d.k_ref())
    if made is None:
        return Existence(None, NO_PATH)
    path, _ = made
    done = climbed(path)
    if done is None:
        return Existence(None, "the life could be fitted at no k")
    found_at, q = done
    if found_at.gap is not None:
        return Existence(True)
    if rises_to_infinity(path, found_at.value - PROVEN_WITHIN):
        return Existence(False, _one_clock(name, d))
    if np.isinf(q):
        return Existence(None, "k at infinity does best, but not provably")
    return Existence(None, "the ceilings did not settle every k")


def _one_clock(name: str, d: Any) -> str:
    a, b = d.clocks
    return no_maximum_refusal(
        name,
        f"it rises all the way as k, what one unit of {b} is worth in {a}, "
        f"goes to infinity: the failures are explained by {b} alone, and "
        f"{a} adds nothing",
        f"Fit the distribution to {b} alone, or swap the clocks "
        f"(fit({b}, {a})), where the same finding is k = 0",
    )


#: How far below its limit a likelihood has to be shown to be, away from it:
#: at least this, and at least so many times what its rounding is taken to be.
#: (A refusal is not to rest on an estimate of rounding close to its size.)
_BELOW = 1e-7
_TIMES_ROUNDING = 1000.0


def rises_to_infinity(path: TwoClocks, least: float) -> bool:
    """Whether it is proven that the log-likelihood is nowhere as high as
    its limit, the best fit to the second clock alone; not looked into where
    that limit is below ``least``.

    Near the limit, from a share ``k / (1 + k)`` of ``t`` to 1, the ceiling
    from the limit's own fit is a convex function of the share, equal to the
    limit at 1. Where it is lower at ``t`` it is lower all the way. The rest
    is covered as for a fit, with a target below the limit.

    With no exact failure the ceiling of the limit's own tangents at a shape
    ``s`` is the limit less ``s S``, and ``S`` is 0 at 1. Where the line
    below ``S`` is above 0 at ``t``, every shape is lower from there on. (The
    two pairs of tangents used elsewhere cross above the limit.)"""
    if not path.at_high:
        return False
    end = np.array([np.inf])
    y, gone, c = path.ages(end)
    pair = path.rows.shape == "pair"
    limit = fit_nodes(path.rows, y, None, gone)
    if not limit.found[0]:
        return False
    value = float(limit.value[0] + c[0])
    if value < least:
        return False
    below = max(_BELOW, _TIMES_ROUNDING * float(np.max(limit.slack)))
    for rest in 0.5 ** np.arange(1, 40):
        q = (1.0 - rest) / rest
        to = np.array([q])
        if pair:
            S, size, *_ = path.least_in_share(limit, y, end, to)
            if S[0] > _TIMES_ROUNDING * limit.loose[0] * size[0]:
                break
        elif path.in_share(limit, y, end, to)[0] + c[0] < value - 2.0 * below:
            break
    else:
        return False
    ends = [0.0] if path.at_low else []
    grid = np.concatenate([ends, q * 0.5 ** np.arange(12)])
    path.best = q
    found = cover(path, grid, value, None, -below, ends=(True, False))
    return bool(found.top < value)


# -- one combined age for every row ------------------------------------------
#: How close, relative to their size, two combined ages worked out in doubles
#: are for their order to be settled in fractions.
_CLOSE = 1e-9


class _Group(NamedTuple):
    """Units with the same covariates: where each says the failure age was,
    as readings of the two clocks."""

    exact: _Array
    #: Rows whose age is at or above theirs, and at or below
    above: _Array
    below: _Array
    #: What the clocks ran from entry to where a row was found failed. Those
    #: rows are not in ``above``: whatever is before the entry does as well
    widths: _Array


def _rank(X: _Array) -> int:
    size = finite_svd(X / np.maximum(np.max(np.abs(X), axis=0), 1e-300))[1]
    return int(np.sum(size > 1e-9 * size[0]))


def _groups(d: Any) -> list[_Group] | None:
    """The units by their covariates, where these only name groups; else
    ``None``: a group's scale can then be anything, whatever the others'."""
    if d.Z.shape[1]:
        rows, which = np.unique(d.Z, axis=0, return_inverse=True)
        X = np.column_stack([np.ones(len(rows)), rows])
        if len(rows) > X.shape[1] or _rank(X) < len(rows):
            return None
        which = np.ravel(which)
    else:
        which = np.zeros(d.h.size, dtype=int)
    end, start = np.column_stack([d.h, d.s]), np.column_stack([d.h_lo, d.s_lo])
    entry = np.column_stack([d.hl, d.sl])
    # (Proposition 2 of docs/proofs/equivalence_ageing.rst)
    found = (d.c == 2) & np.all(start == entry, axis=1)
    out = []
    for g in range(int(which.max()) + 1):
        here = which == g
        out.append(
            _Group(
                np.unique(end[here & (d.c == 0)], axis=0),
                np.concatenate(
                    [end[here & (d.c == 1)], start[here & (d.c == 2) & ~found]]
                ),
                np.concatenate(
                    [end[here & (d.c == -1)], end[here & (d.c == 2)]]
                ),
                (end - start)[here & found],
            )
        )
    return out


def _combined(rows: _Array, k: Fraction | None) -> _Array:
    """The combined ages at ``k`` in doubles; at ``None``, k at infinity, the
    second clock alone."""
    if k is None:
        return rows[:, 1]
    return rows[:, 0] + float(k) * rows[:, 1]


def _exactly(row: _Array, k: Fraction | None) -> Fraction:
    h, s = Fraction(float(row[0])), Fraction(float(row[1]))
    return s if k is None else h + k * s


def _agrees(group: _Group, k: Fraction | None, strictly: bool) -> bool:
    """Whether at ``k`` one age above 0 suits every row of the group,
    ``strictly`` inside each row's range or at an end of it. In fractions, for
    the rows that doubles do not settle."""
    if any(
        not _exactly(row, k) > 0 for row in np.unique(group.widths, axis=0)
    ):
        # (found failed after no time at all on the clocks at this k)
        return False
    if len(group.exact):
        at = {_exactly(row, k) for row in group.exact}
        if len(at) > 1:
            return False
        low = high = at.pop()
        above, below = [low], [high]
    else:
        above, below = [Fraction(0)], []
    for rows, side, top in (
        (group.above, above, True),
        (group.below, below, False),
    ):
        if len(rows):
            ages = _combined(rows, k)
            end = np.max(ages) if top else np.min(ages)
            near = np.abs(ages - end) <= _CLOSE * max(1.0, abs(end))
            near |= np.abs(ages - end) <= _CLOSE * np.max(np.abs(ages))
            kept = np.unique(rows[near], axis=0)
            side += [_exactly(row, k) for row in kept]
    least = max(above)
    if not below:
        return True
    most = min(below)
    return least < most if strictly else 0 < most and least <= most


def _where_alike(groups: list[_Group]) -> list[Fraction | None]:
    """Values of ``k`` at which every exact failure of a group has one
    combined age, with the other rows of its group on their sides: the only
    one there can be, or the ends of a range of them and one inside."""
    for group in groups:
        if len(group.exact) > 1:
            (h1, s1), (h2, s2) = [
                [Fraction(float(v)) for v in row] for row in group.exact[:2]
            ]
            if s1 == s2:
                return [None]
            k = (h1 - h2) / (s2 - s1)
            return [k] if k >= 0 else []
    # h - h0 + k (s - s0) is at most 0 above, at least 0 below
    least, most = Fraction(0), None
    for group in groups:
        if not len(group.exact):
            continue
        h0, s0 = group.exact[0]
        for rows, sign in ((group.above, 1.0), (group.below, -1.0)):
            a, b = sign * (rows[:, 0] - h0), sign * (rows[:, 1] - s0)
            with np.errstate(all="ignore"):
                ends = -a / b
            for part, last in ((b > 0, True), (b < 0, False)):
                if not part.any():
                    continue
                at = ends[part]
                row = rows[part][np.argmin(at) if last else np.argmax(at)]
                k = (Fraction(float(h0)) - Fraction(float(row[0]))) / (
                    Fraction(float(row[1])) - Fraction(float(s0))
                )
                if last:
                    most = k if most is None else min(most, k)
                else:
                    least = max(least, k)
    if most is None:
        return [least, least + 1, None]
    if most < least:
        return []
    return [least, (least + most) / 2, most]


def _where_apart(groups: list[_Group]) -> list[Fraction | None]:
    """With no exact failure: a ``k`` at which the ranges of each group's
    rows have most in common. What they lack is the largest of straight
    lines in ``k``, a convex function, so its lowest point is found by
    thirds."""

    def lacking(k: float) -> float:
        worst = -np.inf
        for group in groups:
            above = group.above[:, 0] + k * group.above[:, 1]
            below = group.below[:, 0] + k * group.below[:, 1]
            if below.size:
                worst = max(
                    worst, float(np.max(above, initial=0.0) - np.min(below))
                )
        return worst

    ends = np.concatenate([np.vstack([g.above, g.below]) for g in groups])
    unit = float(np.max(ends[:, 0]) / max(np.max(ends[:, 1]), 1e-300))
    low, high = 0.0, 1e6 * max(unit, 1e-300)
    for _ in range(200):
        one, two = low + (high - low) / 3.0, high - (high - low) / 3.0
        if lacking(one) <= lacking(two):
            high = two
        else:
            low = one
    return [Fraction(0), Fraction((low + high) / 2.0), None]


def _refuse_certain_at_an_end(name: str, d: Any) -> None:
    """Raise :class:`NoFiniteMaximumError` where every failure seen has a
    reading of 0 on one of the clocks, and so has every unit running and every
    interval's start, but some other row has not.

    On the other clock alone those ages are the same whatever ``k`` is. The
    other row, found failed by an age (or an interval's end), only takes
    from the likelihood, the log of a probability below 1; and that
    probability goes to 1 as the clock it has a reading on comes to count for
    everything. So the likelihood of the rest is a limit that every ``k``
    is below."""
    if not d.i_obs.size or d.i_tl.size:
        return
    for end, start, other, which in (
        (d.s, d.s_lo, d.clocks[1], "infinity"),
        (d.h, d.h_lo, d.clocks[0], "0"),
    ):
        known = np.concatenate([end[d.i_obs], end[d.i_right], start[d.i_int]])
        if np.any(known > 0) or not np.any(end > 0):
            continue
        raise NoFiniteMaximumError(
            no_maximum_refusal(
                name,
                f"every failure seen was at 0 on {other}, and no unit was "
                f"seen running with any age on it, so as k goes to {which} "
                "the units found failed become certain to have, and the "
                "likelihood rises all the way",
                f"Give the fit failures, or units running, with some age on "
                f"{other}, or fit the distribution to the other clock alone",
            )
        )


def refuse_one_age(name: str, dist: Any, d: Any) -> None:
    """Raise :class:`NoFiniteMaximumError` where some ``k`` gives every
    group of units one combined age that suits all of its rows.

    *With an exact failure* (of a life that can be concentrated: not an
    Exponential) the density of each grows without limit as the life is
    concentrated there. A row whose range ends at that very age keeps a
    probability above a constant, and a late entry divides by at most 1. A row
    found failed after a late entry allows any age up to its end: one before
    its entry leaves it no chance to be running at its end (Proposition 2). As
    ``k`` goes to infinity the ages, in units of ``k``, are the readings of
    the second clock and differ from them by one over ``k``, so there too, if
    the life is concentrated in proportion to ``k``.

    *With none*, and the age inside every range, the probability of each row
    goes to 1, which no parameters give."""
    if fitted_anyway() or not is_own(dist):
        return
    _refuse_certain_at_an_end(name, d)
    exact = d.i_obs.size > 0
    if exact and canonical_name(dist) == "Exponential":
        return
    if d.names:
        kinds = d.Z[d.i_obs] if exact else d.Z
        if len(np.unique(kinds, axis=0)) > d.Z.shape[1] + 1:
            return
    groups = _groups(d)
    if groups is None:
        return
    if not exact and canonical_name(dist) == "Exponential":
        # (it can put every failure at 0, and no later)
        if any(len(g.above) and np.any(g.above > 0) for g in groups):
            return
    where = _where_alike(groups) if exact else _where_apart(groups)
    for k in where:
        if all(_agrees(group, k, not exact) for group in groups):
            break
    else:
        return
    a, b = d.clocks
    failures = int(np.sum(d.n[d.c != 1]))
    if k is None:
        what = f"{b} alone (k at infinity) puts"
    else:
        what = f"k = {float(k):.6g} puts"
    many = "the only failure" if failures == 1 else "every failure"
    each = " of a group" if len(groups) > 1 else ""
    if exact:
        why = (
            f"{what} {many}{each} at one combined age, with every other unit "
            "on the right side of it, so a life ever more concentrated there "
            "explains the data ever better"
        )
    else:
        why = (
            f"{what} one combined age inside the range of every unit{each}, "
            "so a life ever more concentrated there explains the data ever "
            "better"
        )
    raise NoFiniteMaximumError(
        no_maximum_refusal(
            name,
            why,
            f"Give the fit more failures, at other ages and other rates of "
            f"{b} per {a} (it has {failures})",
            wrong="has no upper limit" if exact else "has no maximum",
        )
    )


# -- what a fitted model is asked --------------------------------------------
def _asked(model: Any) -> tuple | None:
    """The name, data and parameters of a fitted model (the distribution's,
    ``k``, the coefficients estimated); ``None`` where it was restored
    without its data."""
    d = getattr(model, "_data", None)
    if d is None:
        return None
    params = np.asarray(model.params, dtype=float)
    size, name = len(model.dist.bounds), canonical_name(model.dist)
    beta = params[size + 1 :]
    beta = beta[np.isfinite(beta)]
    return name + "Equivalence", d, params[:size], float(params[size]), beta


_PAGE = "proofs/equivalence_ageing: "


def theorem_of_existence(dist: Any, d: Any, exists: bool) -> str:
    """The theorem that says whether these data have a best answer, once
    :func:`maximum_exists` has found that ``exists``; ``""`` for data that
    none is written for."""
    if d.i_tl.size or not d.i_obs.size:
        return ""
    if d.names:
        return _PAGE + "Theorem 13" if exists else ""
    family = canonical_name(dist)
    if family == "Gamma":
        alone = d.i_obs.size == d.n.size
        return _PAGE + "Theorem 3" if alone else ""
    return _PAGE + f"Theorem {2 if family == 'Exponential' else 1}"


def _theorem_of_proof(dist: Any, d: Any, own: _Array, k: float) -> str:
    """The theorem that :func:`judge` shows a fit to be the best by."""
    family = canonical_name(dist)
    if family == "Exponential" and not d.names:
        if _exponential(d, float(own[0]), k).gap is not None:
            return _PAGE + "Theorem 4"
    if family == "Weibull" and d.i_tl.size:
        return _PAGE + "Theorem 14"
    return _PAGE + "Theorems 11, 12 and 13"


def theorem_of_fit(model: Any) -> str:
    """The theorem that a ``"verified"`` fit is the best by."""
    asked = _asked(model)
    if asked is None:
        return ""
    return _theorem_of_proof(model.dist, asked[1], asked[2], asked[3])


def model_exists(model: Any) -> known.Existence:
    """``maximum_exists`` of a fitted model."""
    asked = _asked(model)
    if asked is None:
        return known.Existence(None, "the model does not have its data")
    d = asked[1]
    found = maximum_exists(asked[0], model.dist, d)
    if found.exists is None:
        return known.Existence(None, found.reason)
    by = theorem_of_existence(model.dist, d, found.exists)
    return known.Existence(found.exists, found.reason, by)


def model_check(model: Any) -> MaximumCheck:
    """``maximum_check()`` of a fitted model."""
    from surpyval.univariate.equivalence import _log_lik

    asked = _asked(model)
    if asked is None:
        return MaximumCheck.not_known("the model does not have its data")
    name, d, own, k, beta = asked
    found = judge(name, model.dist, d, own, k, beta, full=True)
    if found.refusal is not None:
        by = theorem_of_existence(model.dist, d, False)
        return replace(MaximumCheck.none(found.refusal), theorem=by)
    if found.gap is not None:
        return replace(
            MaximumCheck.proven(found.gap, WHY_PROVEN),
            theorem=_theorem_of_proof(model.dist, d, own, k),
            exists_theorem=theorem_of_existence(model.dist, d, True),
        )
    if found.better is not None:
        m, there = own.size, found.better
        value = _log_lik(
            model.dist, d, list(there[:m]), there[m], there[m + 1 :]
        )
        rise = float(value) + float(model.neg_ll())
        if rise > 0:
            return MaximumCheck.beaten(there, rise)
    return MaximumCheck.not_known(
        NO_PATH if is_own(model.dist) else OTHER_LIFE
    )
