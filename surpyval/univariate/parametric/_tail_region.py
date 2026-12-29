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

#: The largest spread looked at, in the data's ranges: a chance of a window is
#: then a difference of 1e-5 or more of its terms, good to 1e-10 or so
_WIDEST = 1e5
#: ... and the smallest
_NARROWEST = 1e-6
#: How many spreads from the data a location is looked at: the log of a density
#: there is as large, and so is that of its window's chance. Their difference
#: is good to 1e-8 or so, a tenth of ``_FLAT``, and to less further out
_FAR = 1e7
#: The most times of the data that the location is looked for around
_AROUND = 8
#: The most steps, each half as long again as the last, out to a crossing
_STEPS = 60
#: At how many spreads the members of the region are looked for
_ROUND = 60
#: ... and how often the way to an end of a stretch of them is halved
_HALVES = 20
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

#: Where a location is, in spreads from a time of the data
_NEAR = np.sinh(np.linspace(-6.5, 6.5, 27))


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
        self._members: dict[float, list[npt.NDArray]] = {}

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
        near = np.abs(place - self.middle) < _FAR * size + 10.0 * self.wide
        return near & (np.abs(place) < self.most)

    def _spreads(self, from_: float, slope: float) -> npt.NDArray:
        """The logs of the spread that are looked at on the line ``m = from_ -
        s slope``: all over, and where it passes the data's times by so many
        spreads (between these it can be 300 of its widths to the next)."""
        low, high = np.log(np.array([_NARROWEST, _WIDEST]) * self.wide)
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
        enough: float,
        nearer: Callable[[float, float], float],
    ) -> float:
        """The least of ``f``, from the lowest of its places ``at``; the first
        that is below ``enough`` will do. Where it is lowest at the last of
        them on either side, what is past that is not known (``unseen``),
        unless it has stopped falling there, since the place ``nearer``: the
        limit is then reached, as a Logistic's is at one spread as its location
        runs off."""
        self.unseen = at.size < 2
        if self.unseen:
            # (all of the line is past what a double holds)
            return np.inf
        values = np.array([f(float(v)) for v in at])
        best = float(np.min(values, initial=np.inf))
        if best < enough:
            return best
        low_, high_ = nearer(float(at[0]), 1.0), nearer(float(at[-1]), -1.0)
        first = min(int(np.searchsorted(at, low_)), at.size - 1)
        last = max(int(np.searchsorted(at, high_, side="right")) - 1, 0)
        self.unseen = any(
            best == values[end] and not values[before] - best < _FLAT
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

        return self._least(f, self._spreads(from_, slope), enough, nearer)

    def at_spread(self, spread: float, enough: float = -np.inf) -> float:
        """The least deviance at a log of the spread."""
        at = self._places(spread)

        def nearer(v: float, _: float) -> float:
            return 0.5 * (v + self.middle)

        return self._least(
            lambda m: self.deviance(m, spread), at, enough, nearer
        )

    def members(self, crit: float) -> list[npt.NDArray]:
        """Parameters that the level allows, from all over the region: at each
        of ``_ROUND`` spreads both ends of every stretch of locations at which
        the deviance is below ``crit``; kept."""
        if crit in self._members:
            return self._members[crit]
        out: list[npt.NDArray] = []
        low, high = np.log(np.array([_NARROWEST, _WIDEST]) * self.wide)
        self.taken = 0
        with np.errstate(all="ignore"):
            try:
                for spread in np.linspace(low, high, _ROUND):
                    out += self._across(float(spread), crit)
            except _OutOfWork:
                pass
        self._members[crit] = out
        return out

    def _across(self, spread: float, crit: float) -> list[npt.NDArray]:
        """The members at one spread, as the ends of the stretches."""

        def f(m: float) -> float:
            return self.deviance(float(m), spread)

        at = self._places(spread)
        if at.size < 2:
            return []
        values = np.array([f(m) for m in at])
        if not np.min(values) < crit:
            # (a stretch between two places)
            low = int(np.argmin(values))
            a, b = at[max(low - 1, 0)], at[min(low + 1, at.size - 1)]
            found = minimize_scalar(f, bounds=(a, b), method="bounded")
            if not found.fun < crit:
                return []
            low = int(np.searchsorted(at, found.x))
            at = np.insert(at, low, found.x)
            values = np.insert(values, low, found.fun)
        inside = values < crit
        ends = []
        for j in np.flatnonzero(inside):
            for k in (j - 1, j + 1):
                if not 0 <= k < at.size:
                    ends.append(at[j])
                elif not inside[k]:
                    here, there = at[j], at[k]
                    for _ in range(_HALVES):
                        half = 0.5 * (here + there)
                        if f(half) < crit:
                            here = half
                        else:
                            there = half
                    ends.append(here)
        return [self.theta(float(m), spread) for m in np.unique(ends)]

    # -- the ends -----------------------------------------------------------

    def _begin(self) -> tuple[float, float]:
        """Where the ends are looked for from: the estimate, or, where that has
        run off past the spreads at which the digits hold, the best location
        at the widest of them, on its way out."""
        if self._begun is None:
            spread = float(np.log(_WIDEST * self.wide)) - 0.1
            self._begun = self.at
            if self.at[1] > spread and self.wide > 0:
                self.taken = 0
                places = self._places(spread)
                with np.errstate(all="ignore"):
                    d = [self.deviance(float(m), spread) for m in places]
                    j = int(np.argmin(d))
                    a, b = (
                        places[max(j - 1, 0)],
                        places[min(j + 1, places.size - 1)],
                    )
                    found = minimize_scalar(
                        lambda m: self.deviance(float(m), spread),
                        bounds=(a, b),
                        method="bounded",
                        options={"xatol": 1e-9 * (b - a)},
                    )
                if np.isfinite(found.fun):
                    self._begun = float(found.x), spread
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
            low, high = np.log(np.array([_NARROWEST, _WIDEST]) * self.wide)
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
