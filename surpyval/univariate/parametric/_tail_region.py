"""The likelihood-ratio ends of a location and scale family whose region has no
end on one side, as the level allows an exponential law that the family tends
to (``_lr_tails``).

The shared searches run out along such a region: to spreads of 1e15 times the
data's range, where the chances of the data's windows have lost their digits,
and a point far outside of the level is read as inside of it (a survival of
1/e for 8e-5, with no word). There are two parameters only, and what is asked
for here is one of these, each a line in the location ``m`` and the spread
``s`` (of the time, or of its log):

- a parameter at a value: ``m``, or ``s``;
- the time by which a given share has failed, or the mean of a law on the
  whole line: ``m = Q - s z``, with ``z`` the law's own;
- the survival to a given time ``y``: ``m = y - s u``, with ``u`` the law's own
  quantile of it.

The end is the first value, from the estimate, at which the least deviance
along its line reaches the level (:meth:`TailRegion.crossing`). So the value
given is one that the level allows, at a point whose deviance is worked out,
and beside it, a hair further out, is one that it does not. Nothing is looked
at beyond ``_WIDEST`` of the data's range, where the digits hold; an end that
is not found there, or within the work there is for it, is left to the shared
search.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq, minimize_scalar
from scipy.special import log_ndtr

#: The largest spread looked at, in the data's ranges: a chance of a window is
#: then a difference of 1e-5 or more of its terms, good to 1e-10 or so
_WIDEST = 1e5
#: ... and the smallest
_NARROWEST = 1e-6
#: How many spreads from the data a location is looked at: the log of a density
#: there is as large, and so is that of its window's chance. Their difference
#: is good to 1e-8 or so, a tenth of ``_FLAT``, and to less further out. (And
#: how many widths of the narrowest window, for the same)
_FAR = 1e7
#: The most times of the data that the location is looked for around
_AROUND = 8
#: The most steps, each half as long again as the last, out to a crossing
_STEPS = 60
#: At how many spreads a function's extreme over the region is looked for
_ROUND = 120
#: ... and how often the way to the end of a stretch of locations is halved
_HALVES = 40
#: ... and how often a place between two is looked for
_ZOOMS = 4
#: How many of the lowest places on a line are followed down
_VALLEYS = 3
#: A likelihood this far above the best there is is one that lost its digits.
#: (Or the fit had stopped below a higher peak: that one is then left out.)
_ABOVE = 1e-6
#: A deviance that falls by less than this over the last doubling of the
#: distance, or of the spread, to the last place looked at is at its limit
#: there (its last digits come to 1e-9 or so far out)
_FLAT = 1e-7
#: How far from the level the deviance at an end may be
_ON_IT = 1e-6
#: The most likelihoods that one end may take, and the most rows of the data
#: that these may read in all
_LOOKS = 60_000
_ROWS = 2e8

#: How many likelihoods of a scan cost what one of the package's does
_TOGETHER = 50

#: Where a location is, in spreads from a time of the data
_NEAR = np.sinh(np.linspace(-6.5, 6.5, 27))


def _less(q: Any) -> Any:
    """``log(1 - exp(q))`` for ``q`` up to 0."""
    return np.where(
        q > -np.log(2.0), np.log(-np.expm1(q)), np.log1p(-np.exp(q))
    )


def _ln_first(z: Any) -> Any:
    """The log of the chance of a smallest value up to ``z``."""
    return np.where(z < -30.0, z, _less(-np.exp(z)))


#: The logs of the density, of the survival and of the chance of a failure by
#: ``z``, of each family's own law, for the looks along a line (``_scan``)
_LAWS: dict[str, tuple[Callable[..., Any], ...]] = {
    "Normal": (
        lambda z: -0.5 * z * z - 0.5 * np.log(2.0 * np.pi),
        lambda z: log_ndtr(-z),
        log_ndtr,
    ),
    "Logistic": (
        lambda z: -np.logaddexp(0.0, z) - np.logaddexp(0.0, -z),
        lambda z: -np.logaddexp(0.0, z),
        lambda z: -np.logaddexp(0.0, -z),
    ),
    "Gumbel": (lambda z: z - np.exp(z), lambda z: -np.exp(z), _ln_first),
    "GumbelLEV": (
        lambda z: -z - np.exp(-z),
        lambda z: _ln_first(-z),
        lambda z: -np.exp(-z),
    ),
}
_LAWS["LogNormal"] = _LAWS["Normal"]
_LAWS["LogLogistic"] = _LAWS["Logistic"]
_LAWS["Weibull"] = _LAWS["Gumbel"]


class _OutOfWork(Exception):
    """More likelihoods than one end may take."""


class TailRegion:
    """The region of the plain two-parameter model of ``searches``, whose
    parameters are the location and the spread of the time, or (``log``) of
    its log; ``inverse`` where they are written as the scale of the time and
    one over the spread."""

    def __init__(self, searches: Any, log: bool, inverse: bool) -> None:
        self.searches, self.log, self.inverse = searches, log, inverse
        x = np.asarray(searches.surv_data.x, dtype=float).ravel()
        x = np.unique(x[np.isfinite(x) & ((x > 0) | (not log))])
        y = np.log(x) if log else x
        self.middle = float(np.median(y)) if y.size else 0.0
        self.wide = float(np.ptp(y)) if y.size else 0.0
        if y.size > _AROUND:
            y = np.quantile(y, np.linspace(0.0, 1.0, _AROUND))
        self.around = y
        self.best = float(searches._lr_reference_nll())
        self.at = self.of(np.asarray(searches.params, dtype=float))
        # (as far as a double holds the scale of a time)
        self.most = 700.0 if inverse else np.inf
        rows = np.size(searches.surv_data.c)
        self._begun: tuple[float, float] | None = None
        self.looks = min(_LOOKS, int(_ROWS / (200 + rows)))
        self.taken = 0
        self.unseen = False
        self._across: dict[tuple, list[tuple[float, float]]] = {}
        self._rows = self._as_rows(searches.surv_data)
        self._law = _LAWS[searches.dist.name]
        # (the density is of the time, and the scan's of its log)
        low, _, _, _, n, dead = self._rows
        self._apart = float(np.sum((n * low)[dead])) if log else 0.0

        # (the chance of a window is lost to rounding as the location's
        # distance, or the spread, over the window's width)
        with np.errstate(all="ignore"):
            widths = np.r_[
                self._rows[3] - self._rows[2],
                (self._rows[1] - self._rows[0])[~self._rows[5]],
            ]
        thin = _FAR * float(np.min(widths[widths > 0], initial=np.inf))
        self.furthest = max(thin, 10.0 * self.wide)
        self.widest = min(_WIDEST * self.wide, thin)

    # -- the coordinates ----------------------------------------------------

    def of(self, theta: npt.NDArray) -> tuple[float, float]:
        """The location, and the log of the spread, of the parameters."""
        with np.errstate(all="ignore"):
            if self.inverse:
                return float(np.log(theta[0])), float(-np.log(theta[1]))
            return float(theta[0]), float(np.log(theta[1]))

    def theta(self, place: float, spread: float) -> npt.NDArray:
        """The parameters at a location and a log of the spread."""
        with np.errstate(all="ignore"):
            if self.inverse:
                return np.array([np.exp(place), np.exp(-spread)])
            return np.array([place, np.exp(spread)])

    def deviance(self, place: float, spread: float) -> float:
        """Twice what the log-likelihood falls short of the best there is."""
        self.taken += 1
        if self.taken > self.looks:
            raise _OutOfWork
        if not abs(place) < self.most:
            return np.inf
        nll = float(self.searches._lr_raw_neg_ll(self.theta(place, spread)))
        if not np.isfinite(nll) or nll < self.best - _ABOVE:
            return np.inf
        return 2.0 * (nll - self.best)

    def _as_rows(self, data: Any) -> tuple[npt.NDArray, ...]:
        """The data as the scan takes them: each row's two ends, its window's
        two, its count and whether it is a known failure."""
        x = np.asarray(data.x, dtype=float)
        x = x.reshape(len(x), -1)
        c = np.asarray(data.c).ravel()
        low, high = x[:, 0].copy(), x[:, -1].copy()
        t = np.asarray(data.t, dtype=float).reshape(-1, 2)
        first, last = t[:, 0].copy(), t[:, 1].copy()
        with np.errstate(all="ignore"):
            if self.log:
                low, high, first, last = (
                    np.where(v > 0, np.log(np.maximum(v, 0.0)), -np.inf)
                    for v in (low, high, first, last)
                )
        low = np.where(c == -1, first, low)
        high = np.where(c == 1, last, high)
        n = np.asarray(data.n, dtype=float).ravel()
        return low, high, first, last, n, c == 0

    def _scan_nll(
        self, place: npt.NDArray, spread: npt.NDArray
    ) -> npt.NDArray:
        """The negative log-likelihood of the location and spread at many
        members together, but for ``_apart``: to look along a line with, and
        for no end by itself."""
        ln_f, ln_s, ln_ff = self._law
        low, high, first, last, n, dead = self._rows
        m, size = place[:, None], np.exp(spread)[:, None]

        def mass(a: npt.NDArray, b: npt.NDArray) -> npt.NDArray:
            a, b = (a - m) / size, (b - m) / size
            s_a, s_b, f_a, f_b = ln_s(a), ln_s(b), ln_ff(a), ln_ff(b)
            return np.where(
                s_a < -np.log(2.0),
                s_a + _less(s_b - s_a),
                f_b + _less(f_a - f_b),
            )

        known = ln_f((low - m) / size) - spread[:, None]
        value = np.where(dead, known, mass(low, high)) - mass(first, last)
        return -np.sum(n * value, axis=1)

    def _scan(self, place: npt.NDArray, spread: npt.NDArray) -> npt.NDArray:
        """:meth:`deviance` at many members together (``_scan_nll``)."""
        self.taken += 1 + place.size // _TOGETHER
        if self.taken > self.looks:
            raise _OutOfWork
        nll = self._scan_nll(place, spread) + self._apart
        with np.errstate(all="ignore"):
            fine = np.isfinite(nll) & (nll >= self.best - _ABOVE)
        return np.where(fine, 2.0 * (nll - self.best), np.inf)

    # -- the least along a line ---------------------------------------------

    def _places(self, spread: float) -> npt.NDArray:
        """Where the location is looked for at a spread: around the data's
        times by that spread, and out to both sides by the data's range."""
        size = float(np.exp(spread))
        # (a Normal's runs off as the square of its spread)
        far = np.sinh(np.linspace(-33.0, 33.0, 111)) * self.wide
        out = [self.middle + far, *(t + _NEAR * size for t in self.around)]
        at = np.unique(np.concatenate(out))
        return at[self._seen(at, size)]

    def _seen(self, place: npt.NDArray, size: Any) -> npt.NDArray:
        """Which places the digits hold at, at spreads ``size``, and a double
        holds the scale of a time. Past the last of them is not seen, as past
        the widest spread."""
        gone = np.abs(place - self.middle)
        near = gone < _FAR * size + 10.0 * self.wide
        return near & (gone < self.furthest) & (np.abs(place) < self.most)

    def _spreads(self, from_: float, slope: float) -> npt.NDArray:
        """The logs of the spread that are looked at on the line ``m = from_ -
        s slope``: all over, and where it passes the data's times by so many
        spreads (between these it can be 300 of its widths to the next)."""
        low, high = np.log([_NARROWEST * self.wide, self.widest])
        out = [np.linspace(low, high, 72)]
        with np.errstate(all="ignore"):
            for t in self.around:
                at = np.log((from_ - t) / (slope + _NEAR))
                out.append(at[np.isfinite(at) & (at > low) & (at < high)])
        at = np.unique(np.concatenate(out))
        size = np.exp(at)
        return at[self._seen(from_ - size * slope, size)]

    def _least(
        self,
        f: Callable[[float], float],
        at: npt.NDArray,
        values: npt.NDArray,
        enough: float,
        nearer: Callable[[float, float], float],
    ) -> float:
        """The least of ``f``, from the lowest of its places ``at``, by the
        scan's ``values`` there; the first
        that is below ``enough`` will do. Where it is lowest at the last of
        them on either side, what is past that is not known (``unseen``),
        unless it has stopped falling there, since the place ``nearer``: the
        limit is then reached, as a Logistic's is at one spread as its location
        runs off."""
        self.unseen = at.size < 2
        if self.unseen:
            # (all of the line is past what a double holds)
            return np.inf
        best = f(float(at[int(np.argmin(values))]))
        if best < enough:
            return best
        low_, high_ = nearer(float(at[0]), 1.0), nearer(float(at[-1]), -1.0)
        first = min(int(np.searchsorted(at, low_)), at.size - 1)
        last = max(int(np.searchsorted(at, high_, side="right")) - 1, 0)
        self.unseen = any(
            np.min(values) == values[end]
            and not values[before] - values[end] < _FLAT
            for end, before in (
                (0, max(first, 1)),
                (-1, min(last, at.size - 2)),
            )
        )
        padded = np.r_[np.inf, values, np.inf]
        low = np.flatnonzero(
            np.isfinite(values)
            & (values <= padded[:-2])
            & (values <= padded[2:])
        )
        for j in low[np.argsort(values[low])][:_VALLEYS]:
            a, b = at[max(j - 1, 0)], at[min(j + 1, at.size - 1)]
            found = minimize_scalar(
                f,
                bounds=(a, b),
                method="bounded",
                options={"xatol": 1e-9 * (b - a)},
            )
            best = min(best, float(found.fun))
            if best < enough:
                break
        return best

    def on_line(
        self, from_: float, slope: float, enough: float = -np.inf
    ) -> float:
        """The least deviance on the line ``m = from_ - s slope``."""

        def f(s: float) -> float:
            return self.deviance(from_ - float(np.exp(s)) * slope, s)

        def nearer(v: float, inwards: float) -> float:
            return v + inwards * float(np.log(2.0))

        at = self._spreads(from_, slope)
        values = self._scan(from_ - np.exp(at) * slope, at)
        return self._least(f, at, values, enough, nearer)

    def at_spread(self, spread: float, enough: float = -np.inf) -> float:
        """The least deviance at a log of the spread."""
        at = self._places(spread)

        def nearer(v: float, _: float) -> float:
            return 0.5 * (v + self.middle)

        return self._least(
            lambda m: self.deviance(m, spread),
            at,
            self._scan(at, np.full(at.size, spread)),
            enough,
            nearer,
        )

    # -- the extreme of any function ------------------------------------------

    def extreme(
        self,
        psi: Callable[[npt.NDArray], float],
        crit: float,
        way: float,
        sides: list[tuple[float, float]],
    ) -> tuple[float, bool] | None:
        """The most extreme value (the least for ``way`` -1) of a function
        ``psi`` of the parameters over the members that the level allows, of
        those with a location and a log of the spread within ``sides``, and
        whether it is one that turns within the spreads looked at. By a look at
        ``_ROUND`` spreads, and from the best few of them on to the turn."""
        low, high = np.log([_NARROWEST * self.wide, self.widest])
        low, high = max(low, sides[1][0]), min(high, sides[1][1])
        if not low < high:
            return None
        self.taken = 0

        def best_at(spread: float) -> tuple[float, npt.NDArray | None]:
            out: tuple[float, npt.NDArray | None] = (-np.inf, None)

            def value(m: float) -> float:
                v = way * float(psi(self.theta(float(m), spread)))
                return -np.inf if np.isnan(v) else v

            for a, b in self._stretches(spread, crit):
                a, b = max(a, sides[0][0]), min(b, sides[0][1])
                if a > b:
                    continue
                places = np.linspace(a, b, 7)
                found = [value(m) for m in places]
                j = int(np.argmax(found))
                top, at = found[j], float(places[j])
                if 0 < j < 6 and top > max(found[0], found[-1]):
                    turn = minimize_scalar(
                        lambda m: -value(m),
                        bounds=(places[j - 1], places[j + 1]),
                        method="bounded",
                    )
                    if -turn.fun > top:
                        top, at = -float(turn.fun), float(turn.x)
                if top > out[0]:
                    out = top, self.theta(at, spread)
            return out

        with np.errstate(all="ignore"):
            try:
                grid = np.linspace(low, high, _ROUND)
                looks = [best_at(float(v)) for v in grid]
                tops = np.array([v for v, _ in looks])
                padded = np.r_[-np.inf, tops, -np.inf]
                peaks = np.flatnonzero(
                    (tops > padded[:-2]) & (tops >= padded[2:])
                )
                last = _ROUND - 1
                for j in peaks[np.argsort(-tops[peaks])][:_VALLEYS]:
                    looks.append(looks[j])
                    if np.isinf(tops[j]):
                        continue
                    a, b = grid[max(j - 1, 0)], grid[min(j + 1, last)]
                    found = minimize_scalar(
                        lambda v: -best_at(float(v))[0],
                        bounds=(a, b),
                        method="bounded",
                        options={"xatol": 1e-9},
                    )
                    looks.append(best_at(float(found.x)))
            except _OutOfWork:
                return None
            top, theta = max(looks, key=lambda v: v[0])
            if theta is None or top == -np.inf:
                return None
            self.taken = 0
            if not self.deviance(*self.of(theta)) < crit + _ON_IT:
                return None
        at_edge = top in (tops[0], tops[-1]) and np.isfinite(top)
        return way * top, not at_edge

    def _stretches(
        self, spread: float, crit: float
    ) -> list[tuple[float, float]]:
        """The stretches of locations that the level allows at one spread;
        kept."""
        key = spread, crit
        if key in self._across:
            return self._across[key]

        def f(m: npt.NDArray) -> npt.NDArray:
            return self._scan(m, np.full(m.size, spread))

        at = self._places(spread)
        self._across[key] = []
        if at.size < 2:
            return []
        values = f(at)
        if not np.min(values) < crit:
            # (a stretch between two places)
            low = int(np.argmin(values))
            a, b = at[max(low - 1, 0)], at[min(low + 1, at.size - 1)]
            for _ in range(_ZOOMS):
                more = np.linspace(a, b, 41)
                found = f(more)
                low = int(np.argmin(found))
                if found[low] < crit:
                    break
                a, b = more[max(low - 1, 0)], more[min(low + 1, 40)]
            else:
                return []
            at, values = np.r_[at, more], np.r_[values, found]
            order = np.argsort(at)
            at, values = at[order], values[order]
        turns = np.diff(np.r_[False, values < crit, False] * 1)
        first = np.flatnonzero(turns == 1)
        last = np.flatnonzero(turns == -1) - 1
        here = np.r_[at[first], at[last]]
        there = np.r_[
            at[np.maximum(first - 1, 0)], at[np.minimum(last + 1, at.size - 1)]
        ]
        for _ in range(_HALVES):
            half = 0.5 * (here + there)
            allowed = f(half) < crit
            here = np.where(allowed, half, here)
            there = np.where(allowed, there, half)
        k = first.size
        pairs = [(float(here[j]), float(here[k + j])) for j in range(k)]
        self._across[key] = pairs
        return pairs

    # -- the ends -----------------------------------------------------------

    def _begin(self) -> tuple[float, float]:
        """Where the ends are looked for from: the estimate, or, where that has
        run off to where the digits do not hold, the best member short of
        there, on its way out."""
        if self._begun is not None:
            return self._begun
        self._begun = self.at
        place, spread = self.at
        low, high = np.log([_NARROWEST * self.wide, self.widest])
        with np.errstate(all="ignore"):
            seen = self._seen(np.array([place]), np.exp(spread))[0]
            if (seen and spread < high) or not self.wide > 0:
                return self._begun
            self.taken = 0
            looks = []
            for v in np.linspace(low, high - 0.1, _ROUND):
                at = self._places(float(v))
                if at.size > 1:
                    d = self._scan(at, np.full(at.size, v))
                    j = int(np.argmin(d))
                    ends = at[max(j - 1, 0)], at[min(j + 1, at.size - 1)]
                    looks.append((float(d[j]), float(v), ends))
            if not looks:
                return self._begun
            _, v, (a, b) = min(looks)
            found = minimize_scalar(
                lambda m: self.deviance(float(m), v),
                bounds=(a, b),
                method="bounded",
                options={"xatol": 1e-9 * (b - a)},
            )
            if np.isfinite(found.fun):
                self._begun = float(found.x), v
        return self._begun

    def _crossing(
        self,
        least: Callable[..., float],
        at: float,
        step: float,
        way: float,
        crit: float,
        within: tuple[float, float] = (-np.inf, np.inf),
    ) -> float | None:
        """Where ``least(v)`` first reaches ``crit`` on the ``way`` out from
        ``at``; ``None`` where that is not found while the digits hold, or
        within the work there is."""
        self.taken = 0

        def above(v: float) -> float:
            return min(least(v), 1e300) - crit

        with np.errstate(all="ignore"):
            try:
                start = at
                if not least(at, crit) < crit:
                    return None
                for _ in range(_STEPS):
                    there = at + way * step
                    if not within[0] < there < within[1]:
                        return None
                    if not least(there, crit) < crit:
                        break
                    at, step = there, 1.5 * step
                else:
                    return None
                # The first of them, where it turns within the step
                points = np.linspace(at, there, 9)
                for a, b in zip(points, points[1:]):
                    if b == there or not least(b, crit) < crit:
                        break
                low, high = above(a), above(b)
                if not low < 0 <= high:
                    return None
                root = float(
                    brentq(above, a, b, xtol=1e-13 * abs(b - a), rtol=1e-14)
                )
                # A jump, where a valley was not seen from one side, is no
                # crossing; and a hair further out has to be past the level
                beyond = root + way * 1e-6 * max(abs(root - start), abs(b - a))
                for v, on_it in ((root, True), (beyond, False)):
                    d = above(v)
                    if self.unseen or (abs(d) > _ON_IT if on_it else d <= 0):
                        return None
                return root
            except _OutOfWork:
                return None

    def crossing(self, idx: int, crit: float, way: float) -> float | None:
        """The end of the location (``idx`` 0) or of the log of the spread,
        below (``way`` -1) or above the estimate."""
        if idx:
            low, high = np.log([_NARROWEST * self.wide, self.widest])
            within = float(low), float(high)
            return self._crossing(
                self.at_spread, self._begin()[1], 0.25, way, crit, within
            )

        def least(m: float, enough: float = -np.inf) -> float:
            return self.on_line(m, 0.0, enough)

        within = -self.most, self.most
        return self._crossing(
            least, self._begin()[0], 0.25 * self.wide, way, crit, within
        )

    def time_end(self, z: float, crit: float, way: float) -> float | None:
        """The end of ``m + s z``: the time (or its log) by which a share has
        failed, or a mean."""

        def least(q: float, enough: float = -np.inf) -> float:
            return self.on_line(q, z, enough)

        place, spread = self._begin()
        start = place + float(np.exp(spread)) * z
        return self._crossing(least, start, 0.25 * self.wide, way, crit)

    def share_end(self, y: float, crit: float, way: float) -> float | None:
        """The end of ``(y - m) / s``: which of the law's own quantiles the
        time (or its log) ``y`` is."""

        def least(u: float, enough: float = -np.inf) -> float:
            return self.on_line(y, u, enough)

        place, spread = self._begin()
        start = (y - place) / float(np.exp(spread))
        step = 0.05 * max(1.0, abs(start))
        return self._crossing(least, start, step, way, crit)

    def function(self, dist: Any, name: str, u: float) -> float:
        """The survival (``name`` ``sf``), ``ff`` or ``Hf`` at the law's own
        quantile ``u``; at an infinite one, its limit."""
        if np.isinf(u):
            gone = u > 0
            return {
                "sf": 0.0 if gone else 1.0,
                "ff": 1.0 if gone else 0.0,
                "Hf": np.inf if gone else 0.0,
            }[name]
        # (from a time whose own coordinate is 0, so that nothing cancels)
        spread = max(1.0, abs(u) / 300.0)
        theta = self.theta(-u / spread, -float(np.log(spread)))
        time = np.array([1.0 if self.log else 0.0])
        with np.errstate(all="ignore"):
            return float(np.ravel(getattr(dist, name)(time, *theta))[0])
