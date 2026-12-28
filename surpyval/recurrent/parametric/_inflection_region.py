"""The likelihood-ratio region of an ``InflectionS`` fit, for its bounds.

The region of this model is often long, curved and open: ``b`` next to 0
and ``psi`` next to -1 (a hyperbola), a constant rate, and an
exponentially rising one (``a`` and ``psi`` growing together) can all be
in it, and the estimate can be next to any of them. The shared search,
which walks out from the estimate, stopped short of its far ends, often in
silence, and by the last digits of the data (#2043).

Here the whole of it is looked over instead. At a shape of the curve,
``(b, psi)``, the failures expected over the observation, ``M``, scale with
``a``, and the log-likelihood is ``n log M - M`` plus a constant: greatest
at ``M = n``, and ``d`` below that at the two roots of ``r - 1 - log(r) =
d / n``, ``r = M / n``, which are Lambert's function
(``_change_point_region`` has the same). So what is left is a plane, in

    log(b T)   and   log(1 + psi),       T the last time.

It is ruled in lines, along each of which the deviance at the best ``a`` is
worked out at once at many places: the stretches of a line inside the
region are found by solving for their ends. The bound on ``b`` or ``psi``
is where the least deviance of the line there reaches the critical value.
The bound on a function is its extreme over the stretches, at either root,
searched on from the best few places by the simplex method. The deviance
is measured from the greatest likelihood on the plane, which the fit can
be below.
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq, minimize
from scipy.special import gammaln, lambertw

from surpyval.univariate.regression._likelihood_ratio import LikelihoodRegion
from surpyval.utils.warnings import caller_stacklevel

#: The plane: ``log(b T)`` from where the curve is its limit at ``b`` of 0
#: to 1e-7, to where it rises to its end in a hundredth of the
#: observation; ``log(1 + psi)`` from where ``psi`` keeps seven digits of
#: it, to that of the steepest curve that rises after the observation.
_LOG_B = (-18.0, 6.0)
_LOG_Q = (-20.0, 420.0)
#: The distance between lines, and between the places first looked at on
#: one.
_APART = 0.15
_FIRST = 0.25
#: How many times the likelihood has while the region is looked for.
_TIMES = 129
#: The distance between lines for the start of a fit.
_COARSE = 0.3
#: How many lines a function is worked out on, at most, how many places on
#: each stretch, and how many of the best the simplex starts from.
_LINES = 24
_PLACES = 4
_STARTS = 8
#: How near an edge of the plane an end is taken to be at it (the least and
#: the greatest ``log(b T)``, then those of ``log(1 + psi)``), and how far
#: back from it the function is compared: where it has changed by more than
#: this share, it is still going out there, and has no end. (A function with
#: a limit is at it there, to 1e-6. A time that grows like ``log(psi)``
#: changes by an eighth or more, over a stretch longer than the one at the
#: edge where ``exp(-b t)`` underflows and it stands still.)
_NEAR = ((1.5, 1.5), (1.5, 30.0))
_BACK = ((2.0, 2.0), (2.0, 150.0))
_GOING = 1e-3
#: The gain in log-likelihood by which a place is more likely than the fit.
_BETTER = 1e-7
_GOLDEN = (np.sqrt(5.0) - 1.0) / 2.0


class _Plane:
    """The likelihood of the data split ``s``
    (``split_for_nhpp_likelihood``, none right truncated) over the plane,
    at the best ``a``."""

    def __init__(self, s: dict) -> None:
        def joined(*keys: str) -> npt.NDArray:
            return np.concatenate(
                [np.asarray(s[k], dtype=float).ravel() for k in keys]
            )

        starts = joined("x_left_prev", "x_i_l", "x_o_prev", "x_right_prev")
        ends = joined("x_left", "x_i_r", "x_o", "x_right")
        counts = joined("n_left", "n_i")
        x = joined("x_o")
        self.T = float(ends.max())
        self.n = float(x.size + counts.sum())
        self.x, self.each = x / self.T, np.ones(x.size)
        # (every stretch's expected count is a difference of the curve at
        # two times: over all of them, each time once, with its weight)
        times, at = np.unique(
            np.concatenate([ends, starts]) / self.T, return_inverse=True
        )
        weight = np.zeros(times.size)
        np.add.at(weight, at[: ends.size], 1.0)
        np.add.at(weight, at[ends.size :], -1.0)
        kept = (weight != 0) & (times > 0)
        self.times, self.weight = times[kept], weight[kept]
        seen = counts > 0
        self.counts = counts[seen]
        self.first = starts[: counts.size][seen] / self.T
        self.last = ends[: counts.size][seen] / self.T

    def rough(self) -> _Plane:
        """The same with at most ``_TIMES`` weighted times in place of the
        failures' (and of the systems' ends): it finds where the region is,
        and what is found is worked out by the likelihood itself."""
        out = copy.copy(self)
        out.x, out.each = _fewer(self.x, self.each)
        out.times, out.weight = _fewer(self.times, self.weight)
        return out

    @staticmethod
    def _parts(u: Any, log_b: Any, log_q: Any) -> tuple:
        """``1 - exp(-b u)`` and ``1 + psi exp(-b u)``."""
        q, spent = np.exp(log_q), -np.exp(log_b) * u
        gone = -np.expm1(spent)
        slowed = np.where(
            q < 1.0, q + (1.0 - q) * gone, 1.0 + (q - 1.0) * np.exp(spent)
        )
        return gone, slowed

    def nll(
        self, log_b: npt.ArrayLike, log_q: npt.ArrayLike
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The least negative log-likelihood over ``a`` at each place
        (``inf`` where there is none), and that ``a``."""
        # (not made one shape: what depends on one of them is worked out once
        # a line)
        lb = np.asarray(log_b, dtype=float)[..., None]
        lq = np.asarray(log_q, dtype=float)[..., None]
        with np.errstate(all="ignore"):
            gone, slowed = self._parts(self.times, lb, lq)
            mean = np.sum(self.weight * gone / slowed, axis=-1)
            ll = self.n * np.log(self.n / mean) - self.n
            if self.x.size:
                _, slowed = self._parts(self.x, lb, lq)
                rate = lb + lq - np.exp(lb) * self.x - 2.0 * np.log(slowed)
                ll = ll + np.sum(self.each * (rate - np.log(self.T)), axis=-1)
            if self.counts.size:
                g1, s1 = self._parts(self.last, lb, lq)
                g0, s0 = self._parts(self.first, lb, lq)
                ll = ll + np.sum(
                    self.counts * np.log(g1 / s1 - g0 / s0), axis=-1
                )
            good = np.isfinite(ll) & (mean > 0)
        return np.where(good, -ll, np.inf), np.where(
            good, self.n / np.where(good, mean, 1.0), np.nan
        )


def _fewer(
    times: npt.NDArray, weight: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    """``times`` with their weights shared out to the nearest two of at most
    ``_TIMES`` of their quantiles, in proportion."""
    if times.size <= _TIMES:
        return times, weight
    nodes = np.unique(np.quantile(times, np.linspace(0.0, 1.0, _TIMES)))
    if nodes.size == 1:
        return nodes, np.array([np.sum(weight)])
    k = np.clip(np.searchsorted(nodes, times) - 1, 0, nodes.size - 2)
    share = (times - nodes[k]) / (nodes[k + 1] - nodes[k])
    out = np.zeros(nodes.size)
    np.add.at(out, k, weight * (1.0 - share))
    np.add.at(out, k + 1, weight * share)
    return nodes, out


class _Lines:
    """The plane ruled in lines of constant ``log(b T)`` (``along`` 1) or
    ``log(1 + psi)`` (``along`` 0): ``at`` where each is, and on each the
    lowest places of the negative log-likelihood, ``low`` (``(lines, 3)``,
    with ``inf`` for none), at ``place``."""

    def __init__(
        self, plane: _Plane, along: int, at: npt.NDArray, turns: int = 18
    ) -> None:
        self.plane, self.along = plane, along
        self.at = at
        if along:
            # (past psi of exp(2 b T) the curve is the rising limit; as close
            # together as that where a line is long)
            lo = _LOG_Q[0]
            ends = np.minimum(2.0 * np.exp(at) + 25.0, _LOG_Q[1])
            knee = np.minimum(ends, 8.0)
            steps = int(np.ceil(0.5 * (45.0 - lo) / _FIRST))
            share = np.linspace(0.0, 1.0, steps + 1)
            grid = np.concatenate(
                [
                    lo + (knee[:, None] - lo) * share,
                    knee[:, None] + (ends - knee)[:, None] * share[1:],
                ],
                axis=1,
            )
        else:
            # (next to psi of -1 the curve is a hyperbola, of a ``b`` as
            # small as 1 + psi and less)
            low = np.minimum(_LOG_B[0], at - 12.0)[:, None]
            steps = int(np.ceil((_LOG_B[1] - _LOG_B[0] + 12.0) / _FIRST))
            grid = low + (_LOG_B[1] - low) * np.linspace(0.0, 1.0, steps + 1)
        self.grid = grid
        self.values = self.value(at[:, None], grid)
        self.place, self.low = self._lowest(turns)

    def value(self, at: npt.ArrayLike, place: npt.ArrayLike) -> npt.NDArray:
        """The negative log-likelihood at ``place`` on the line ``at``."""
        pair = (at, place) if self.along else (place, at)
        return self.plane.nll(*pair)[0]

    def _lowest(self, turns: int) -> tuple[npt.NDArray, npt.NDArray]:
        v = self.values
        padded = np.pad(v, ((0, 0), (1, 1)), constant_values=np.inf)
        dips = (v <= padded[:, :-2]) & (v <= padded[:, 2:]) & np.isfinite(v)
        ranked = np.where(dips, v, np.inf)
        k = np.argsort(ranked, axis=1)[:, :3]
        rows = np.arange(v.shape[0])[:, None]
        some = np.isfinite(ranked[rows, k])
        last = v.shape[1] - 1
        a = self.grid[rows, np.maximum(k - 1, 0)]
        d = self.grid[rows, np.minimum(k + 1, last)]
        at = self.at[:, None]
        for _ in range(turns):
            b, c = d - _GOLDEN * (d - a), a + _GOLDEN * (d - a)
            left = self.value(at, b) < self.value(at, c)
            a, d = np.where(left, a, b), np.where(left, c, d)
        place = 0.5 * (a + d)
        low = self.value(at, place)
        nearer = v[rows, k] < low
        place = np.where(nearer, self.grid[rows, k], place)
        low = np.where(nearer, v[rows, k], low)
        return place, np.where(some, low, np.inf)

    def least(self) -> npt.NDArray:
        """The least negative log-likelihood on each line."""
        return np.min(self.low, axis=1)

    def stretches(self, limit: float) -> list[tuple[int, float, float]]:
        """The stretches where the negative log-likelihood is below
        ``limit``, on at most ``_LINES`` of the lines that have one:
        ``(line, from, to)``, their ends just inside."""
        there = np.flatnonzero(self.least() < limit)
        every = max(1, int(np.ceil(there.size / _LINES)))
        out: list[tuple[int, float, float]] = []
        for i in np.unique(np.append(there[::every], there[-1:])):
            grid, inside = self.grid[i], self.values[i] < limit
            for m in np.sort(self.place[i][self.low[i] < limit]):
                if any(k == i and m <= hi for k, _, hi in out):
                    continue
                past = np.flatnonzero((grid > m) & ~inside)
                before = np.flatnonzero((grid < m) & ~inside)
                hi = grid[past[0]] if past.size else np.inf
                lo = grid[before[-1]] if before.size else -np.inf
                out.append((int(i), float(lo), float(hi)))
        if not out:
            return out
        lines = np.array([i for i, _, _ in out])
        solved = []
        for way in (1, 2):
            beyond = np.array([found[way] for found in out])
            # (from the furthest place seen inside, short of the first out)
            grid, at = self.grid[lines], self.at[lines]
            places = np.concatenate([grid, self.place[lines]], axis=1)
            lows = np.concatenate([self.values[lines], self.low[lines]], 1)
            within = lows < limit
            within &= places > np.array([lo for _, lo, _ in out])[:, None]
            within &= places < np.array([hi for _, _, hi in out])[:, None]
            in_ = (
                np.min(np.where(within, places, np.inf), axis=1)
                if way == 1
                else np.max(np.where(within, places, -np.inf), axis=1)
            )
            out_ = np.where(np.isfinite(beyond), beyond, in_)
            for _ in range(24):
                mid = 0.5 * (in_ + out_)
                good = self.value(at, mid) < limit
                in_, out_ = np.where(good, mid, in_), np.where(good, out_, mid)
            solved.append(in_)
        return [
            (int(i), float(lo), float(hi)) for i, lo, hi in zip(lines, *solved)
        ]


class InflectionRegion(LikelihoodRegion):
    """``LikelihoodRegion`` of an ``InflectionS`` fit, its bounds found
    over the plane of its shapes (the module's docstring)."""

    _plane: _Plane
    _rough: _Plane

    def _nll_hat(self) -> float:
        """The fit's negative log-likelihood, in the plane's terms."""
        b, psi = float(self.params[1]), float(self.params[2])
        nll, a = self._plane.nll(np.log(b * self._plane.T), np.log1p(psi))
        # (at the fit's own a, not the best there)
        r = float(self.params[0]) / float(a)
        return float(nll) + self._plane.n * (r - 1.0 - np.log(r))

    def _ruled(self, along: int) -> _Lines:
        """The lines one way, with more of them next to the greatest
        likelihood and the fit, kept: they depend on the fit alone."""
        kept = self.__dict__.setdefault("_lr_lines", {})
        if along not in kept:
            lo, hi = _LOG_B if along else (_LOG_Q[0], 25.0)
            at = np.arange(lo, hi + 0.5 * _APART, _APART)
            if not along:
                at = np.concatenate([at, np.geomspace(26.0, _LOG_Q[1], 40)])
            here = self._places()[1 - along]
            best = at[
                int(np.argmin(_Lines(self._rough, along, at, 0).least()))
            ]
            near = np.concatenate(
                [
                    c + s * np.geomspace(1e-3, 0.4, 14)
                    for c in (best, here)
                    for s in (-1.0, 1.0)
                ]
            )
            near = np.append(near, [best, here])
            near = near[(near >= lo) & (near <= at[-1])]
            kept[along] = _Lines(
                self._rough, along, np.unique(np.concatenate([at, near]))
            )
        return kept[along]

    def _places(self) -> tuple[float, float]:
        """The fit's place on the plane."""
        b, psi = float(self.params[1]), float(self.params[2])
        return (
            float(np.clip(np.log(b * self._plane.T), *_LOG_B)),
            float(np.clip(np.log1p(psi), *_LOG_Q)),
        )

    def _greatest(self) -> tuple[float, npt.NDArray]:
        """The least negative log-likelihood on the plane, or the fit's
        where nothing is better, and where."""
        kept = self.__dict__.get("_lr_greatest")
        if kept is None:
            lines = self._ruled(1)
            i, j = np.unravel_index(np.argmin(lines.low), lines.low.shape)
            start = np.array([lines.at[i], lines.place[i, j]])
            res = minimize(
                self._nll_at,
                start,
                method="Nelder-Mead",
                options={
                    "initial_simplex": start
                    + 0.05 * np.array([[0, 0], [1, 0], [0, 1]]),
                    "xatol": 1e-6,
                    "fatol": 1e-11,
                },
            )
            kept = self._nll_hat(), np.array(self._places())
            if float(res.fun) < kept[0] - _BETTER:
                kept = float(res.fun), np.asarray(res.x)
            self.__dict__["_lr_greatest"] = kept
        return kept

    def _nll_at(self, at: npt.NDArray) -> float:
        """The negative log-likelihood at a place (``inf`` off the
        plane)."""
        if not (
            _LOG_B[0] <= at[0] <= _LOG_B[1] and _LOG_Q[0] <= at[1] <= _LOG_Q[1]
        ):
            return np.inf
        return float(self._plane.nll(at[0], at[1])[0])

    def _fit_outside(self, crit: float) -> bool:
        """Whether the level rejects the fit itself (said once a bound)."""
        gap = 2.0 * (self._nll_hat() - self._greatest()[0])
        if gap < crit:
            return False
        warnings.warn(
            "This level rejects the fit itself: another InflectionS is more "
            f"likely, by {0.5 * gap:.3g} in log-likelihood, and the "
            "likelihood-ratio bounds are the range over the curves that the "
            "level allows. The estimate can be outside it. A smaller "
            "alpha_ci takes the fit in, or fit again with init= at another "
            "start.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )
        return True

    #: (its own searches are the answer: the quick one is not asked)
    _lr_quick = False

    def _lr_region(self, free: list[int], crit: float) -> tuple:
        """Nothing: the shared search is not run."""
        return [], [], None

    def _theta(
        self, at: npt.NDArray, left: float, a: float
    ) -> list[npt.NDArray]:
        """The parameters at the two ends of the region's ``a`` at a place
        whose deviance is ``left`` below the critical value."""
        n = self._plane.n
        w = -np.exp(-1.0 - max(left, 0.0) / (2.0 * n))
        b, psi = np.exp(at[0]) / self._plane.T, np.expm1(at[1])
        return [
            np.array([a * r, b, psi])
            for r in -lambertw(w, np.array([0, -1])).real
        ]

    def _furthest(
        self, psi_of: Callable, crit: float
    ) -> Callable[[npt.NDArray], tuple[float, float]]:
        """The least and the greatest ``psi_of`` over ``a`` at a place
        (``nan`` outside the region)."""
        nll_hat = self._greatest()[0]

        def range_at(at: npt.NDArray) -> tuple[float, float]:
            if not np.isfinite(self._nll_at(at)):
                return np.nan, np.nan
            nll, a = self._plane.nll(at[0], at[1])
            left = crit - 2.0 * (float(nll) - nll_hat)
            if not left >= 0:
                return np.nan, np.nan
            v = [float(psi_of(t)) for t in self._theta(at, left, float(a))]
            return min(v), max(v)

        return range_at

    def _cb_lr_psi_bounds(
        self,
        psi_of: Callable[[npt.NDArray], float],
        free: list[int],
        crit: float,
        want_lower: bool,
        want_upper: bool,
        ends: tuple[float, float],
        box: list[tuple[Any, Any]],
        seeds: list[list[npt.NDArray]],
        trace: list[npt.NDArray] | None = None,
        unsettled: set[float] | None = None,
    ) -> tuple[float, float]:
        """The least and the greatest of ``psi_of`` over the region."""
        psi_hat = float(psi_of(self.params))
        if not crit > 0:
            return psi_hat, psi_hat
        with np.errstate(all="ignore"):
            outside = self._fit_outside(crit)
            range_at = self._furthest(psi_of, crit)
            going = self._furthest(psi_of, 1.001 * crit)
            places, pieces = self._inside(crit)
            ranges = np.array([range_at(at) for at in places])
            joined = self._joined(pieces, ranges, None if outside else psi_hat)
            found = []
            for side, want in ((-1.0, want_lower), (1.0, want_upper)):
                k = 0 if side < 0 else 1
                values = np.where(joined, side * ranges[:, k], -np.inf)
                values = np.where(np.isnan(values), -np.inf, values)
                found.append(
                    self._end(range_at, going, places, values, side, psi_hat)
                    if want
                    else np.nan
                )
        return found[0], found[1]

    def _inside(self, crit: float) -> tuple[npt.NDArray, npt.NDArray]:
        """Places inside the region: some on each stretch of some of the
        lines, both ways, the greatest likelihood's first; and the piece of
        the region each is seen to be in, by number (one piece can be seen
        as more than one)."""
        kept = self.__dict__.setdefault("_lr_inside_places", {})
        if crit not in kept:
            _, best = self._greatest()
            limit = float(self._rough.nll(best[0], best[1])[0]) + 0.5 * crit
            out, pieces = [best], [0]
            for along in (1, 0):
                lines = self._ruled(along)
                there = lines.least() < limit
                before: list[tuple] = []
                here: list[tuple] = []
                for i, lo, hi in lines.stretches(limit):
                    if here and here[0][0] != i:
                        before, here = here, []
                    # (one with a stretch alongside on the line before, with
                    # no line outside the region between)
                    piece = max(pieces) + 1
                    for k, low, high, other in before:
                        if low <= hi and lo <= high and there[k:i].all():
                            pieces = [
                                piece if n == other else n for n in pieces
                            ]
                            here = [
                                (*h[:3], piece if h[3] == other else h[3])
                                for h in here
                            ]
                    here.append((i, lo, hi, piece))
                    # (a little inside, as the ends are the rough ones)
                    lo, hi = lo + 0.01 * (hi - lo), hi - 0.01 * (hi - lo)
                    for place in np.linspace(lo, hi, _PLACES):
                        at = (lines.at[i], place)
                        out.append(np.array(at if along else at[::-1]))
                        pieces.append(piece)
            kept[crit] = np.array(out), np.array(pieces)
        return kept[crit]

    @staticmethod
    def _joined(
        pieces: npt.NDArray, ranges: npt.NDArray, psi_hat: float | None
    ) -> npt.NDArray:
        """Which places' values are joined, through their pieces' and
        others', to the estimate's (to the most likely curve's where the fit
        itself is outside): the interval is one stretch of values."""
        fine = ~np.isnan(ranges).any(axis=1)
        if not fine.any():
            return fine
        low, high = (
            (psi_hat, psi_hat)
            if psi_hat is not None and not np.isnan(psi_hat)
            else tuple(ranges[np.flatnonzero(fine)[0]])
        )
        spans = {
            n: (np.min(ranges[own, 0]), np.max(ranges[own, 1]))
            for n in np.unique(pieces[fine])
            for own in [fine & (pieces == n)]
        }
        joined: set = set()
        while True:
            more = [
                n
                for n, (lo, hi) in spans.items()
                if n not in joined and lo <= high and hi >= low
            ]
            if not more:
                return fine & np.isin(pieces, list(joined))
            joined |= set(more)
            low = min(low, *(spans[n][0] for n in more))
            high = max(high, *(spans[n][1] for n in more))

    def _end(
        self,
        range_at: Callable,
        going: Callable,
        places: npt.NDArray,
        values: npt.NDArray,
        side: float,
        psi_hat: float,
    ) -> float:
        """The furthest value on ``side``: a simplex search from the best
        few of ``places``."""
        k = 0 if side < 0 else 1

        def loss(at: npt.NDArray) -> float:
            v = range_at(at)[k]
            return np.inf if np.isnan(v) else -side * v

        order = np.argsort(-values)
        order = order[values[order] > -np.inf]
        kinds = self._kinds(places)
        starts: list[int] = []
        for i in order:
            if all(np.max(np.abs(kinds[i] - kinds[j])) > 0.4 for j in starts):
                starts.append(int(i))
            if len(starts) == _STARTS:
                break

        def search(
            at: npt.NDArray, value: float, size: float, most: int
        ) -> tuple[npt.NDArray, float]:
            res = minimize(
                loss,
                at,
                method="Nelder-Mead",
                options={
                    "initial_simplex": self._simplex(loss, at, size),
                    "xatol": 1e-5,
                    "fatol": 1e-9,
                    "maxiter": most,
                },
            )
            if float(res.fun) < value:
                return np.asarray(res.x), float(res.fun)
            return at, value

        # (a short look from each, and on from the best two)
        looks = [search(places[i], -float(values[i]), 0.3, 30) for i in starts]
        looks.sort(key=lambda look: look[1])
        best, where = np.inf, None
        for at, value in looks[:2]:
            for _ in range(6):
                if value == -np.inf:
                    break
                was = value
                at, value = search(at, value, 0.1, 300)
                if not was - value > 1e-7:
                    break
            if value < best:
                best, where = value, at
        if where is None:
            return np.nan
        if best > -np.inf and self._no_end(going, where, side, psi_hat):
            return side * np.inf
        return -side * best

    @staticmethod
    def _no_end(
        range_at: Callable, where: npt.NDArray, side: float, psi_hat: float
    ) -> bool:
        """Whether the function is still going out on ``side`` at an end
        found at an edge of the plane (``range_at`` of a region a little
        larger, so that a step along the edge is not out of it)."""

        def value(at: npt.NDArray) -> float:
            v = side * range_at(at)[0 if side < 0 else 1]
            return -np.inf if np.isnan(v) else v

        here = value(where)
        least = _GOING * max(abs(here), abs(psi_hat))
        for axis, limits in enumerate((_LOG_B, _LOG_Q)):
            for edge, near, far, way in zip(
                limits, _NEAR[axis], _BACK[axis], (1.0, -1.0)
            ):
                if abs(where[axis] - edge) > near:
                    continue
                # (as b goes to 0 the curve is kept by the other coordinate
                # alone, or by the difference of the two)
                back = [where.copy()]
                back[0][axis] += way * far
                if way > 0:
                    back.append(where + far)
                before = max(value(at) for at in back)
                if before > -np.inf and here - before > least:
                    return True
        return False

    @staticmethod
    def _kinds(places: npt.NDArray) -> npt.NDArray:
        """Coordinates in which places far apart have different curves:
        next to ``b`` of 0 the curve depends on ``(1 + psi) / b`` alone,
        and with a large ``psi`` on ``b`` alone."""
        log_b, log_q = places[:, 0], places[:, 1]
        return np.column_stack(
            [
                np.maximum(log_b, -3.0),
                np.minimum(log_q - log_b, 6.0 + np.exp(log_b)),
            ]
        )

    @staticmethod
    def _simplex(loss: Callable, at: npt.NDArray, size: float) -> npt.NDArray:
        """A first simplex at ``at`` whose other corners are inside the
        region, where a shorter step or the other way there is."""
        out = [at]
        for j in (0, 1):
            corner = None
            for step in size * np.array([1, -1, 0.3, -0.3, 0.1, -0.1, 0.02]):
                corner = at.copy()
                corner[j] += step
                if np.isfinite(loss(corner)):
                    break
            assert corner is not None
            out.append(corner)
        return np.array(out)

    def _lr_param_side(self, idx: int, crit: float, direction: Any) -> float:
        """The end of the profile interval of a parameter on one side."""
        hat = float(self.params[idx])
        if not crit > 0:
            return hat
        side = 1.0 if direction > 0 else -1.0
        if idx == 0:
            found = self._cb_lr_psi_bounds(
                lambda theta: float(np.log(theta[0])),
                [],
                crit,
                side < 0,
                side > 0,
                (-np.inf, np.inf),
                [],
                [],
            )
            return float(np.exp(found[0 if side < 0 else 1]))
        with np.errstate(all="ignore"):
            outside = self._fit_outside(crit)
            nll_hat, best = self._greatest()
            lines = self._ruled(1 if idx == 1 else 0)
            rough_hat = float(self._rough.nll(best[0], best[1])[0])
            inside = lines.least() < rough_hat + 0.5 * crit
            limit = nll_hat + 0.5 * crit
            here = best[idx - 1] if outside else self._places()[idx - 1]
            k = int(np.argmin(np.abs(lines.at - here)))
            step = int(side)
            while 0 <= k + step < lines.at.size and inside[k + step]:
                k += step
            if not 0 <= k + step < lines.at.size:
                end = (0.0, np.inf) if idx == 1 else (-1.0, np.inf)
                return end[0 if side < 0 else 1]

            def over(at: float) -> float:
                line = _Lines(self._plane, lines.along, np.array([at]), 32)
                return float(min(line.least()[0] - limit, 1e3))

            # (the rough likelihood's crossing, moved until it holds the
            # likelihood's own)
            in_, out_ = float(lines.at[k]), float(lines.at[k + step])
            gap = side * max(abs(out_ - in_), 1e-3)
            while over(in_) >= 0 and side * (in_ - here) > 0:
                out_, in_ = in_, in_ - gap
            while over(out_) < 0:
                in_, out_ = out_, out_ + gap
            if over(in_) < 0:
                in_ = float(brentq(over, in_, out_, xtol=1e-10))
        if idx == 1:
            return float(np.exp(in_) / self._plane.T)
        return float(np.expm1(in_))

    def _lr_side_warnings(
        self, name: str, idx: int, crit: float, direction: Any, value: float
    ) -> None:
        """None: an end is solved, or is the edge of the space."""


def most_likely(data: Any) -> tuple[float, npt.NDArray] | None:
    """``(log-likelihood, parameters)`` of the most likely ``InflectionS``
    over the plane, or ``None`` on right-truncated data."""
    s = data.split_for_nhpp_likelihood()
    if np.size(s["sel_to"]) or np.size(s["gap_to"]):
        return None
    with np.errstate(all="ignore"):
        plane = _Plane(s)
        lines = _Lines(plane.rough(), 1, np.arange(*_LOG_B, _COARSE))
        i, j = np.unravel_index(np.argmin(lines.low), lines.low.shape)
        at = lines.at[i], lines.place[i, j]
        nll, a = plane.nll(*at)
        if not np.isfinite(nll):
            return None
        params = [float(a), np.exp(at[0]) / plane.T, np.expm1(at[1])]
    # (the plane leaves out the counts' factorials)
    return -float(nll) - float(np.sum(gammaln(plane.counts + 1))), np.array(
        params
    )


def inflection_region(model: Any, *args: Any, **kwargs: Any) -> Any:
    """The searches over the likelihood of ``model``, an ``InflectionS``
    fit (``LikelihoodRegion``'s arguments): an ``InflectionRegion``, or the
    plain ``LikelihoodRegion`` on right-truncated data, where ``a`` has no
    closed form, and for a fit off the plane."""
    from surpyval.utils.model_data import event_data

    s = event_data(model).split_for_nhpp_likelihood()
    if np.size(s["sel_to"]) or np.size(s["gap_to"]):
        return LikelihoodRegion(*args, **kwargs)
    region = InflectionRegion(*args, **kwargs)
    region._plane = _Plane(s)
    region._rough = region._plane.rough()
    b, psi = float(region.params[1]), float(region.params[2])
    with np.errstate(all="ignore"):
        at = np.log(b * region._plane.T), np.log1p(psi)
    if not (at[0] <= _LOG_B[1] and at[1] <= _LOG_Q[1]):
        # (a fit that ran off to a jump, as to two failures)
        return LikelihoodRegion(*args, **kwargs)
    return region
