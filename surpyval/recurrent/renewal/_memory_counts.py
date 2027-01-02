"""
The expected number of events of ARA and ARI with a memory of any number of
failures, calculated rather than simulated.

After a failure at ``s``, with those before it at ``z_1 > z_2 > ...``, the
intensity at ``t`` is

- ``h(t - R)`` under ARA, ``R = rho (s + q z_1 + ... + q**(m-1) z_(m-1))``;
- ``max(h(t) - R, 0)`` under ARI, with ``h(s), h(z_1), ...`` in their place,

``q = 1 - rho``. So a failure is a point ``(s, G)``, its time and the history
``G`` of ``m - 1`` numbers it leaves behind, and ``R`` is the same until the
next. The expected failures are a measure over these points, whose total up to
``t`` is the count. There is no equation for the count alone (as there is
with ``m = 1`` or full memory: ``_repair_counts``), and a grid over ``m``
numbers is out of reach; but the count to come is a smooth function of the
point, and hardly depends on the older failures, each of which matters
``q`` times as much as the one after it.

So time is cut into cells, and the failures expected in each are held as a few
weighted points. Every point already held sends the density of its next
failure over the cell, and what arrives is thinned to the fewest points with
the same moments: a measure on any number of points has the ``n`` moments of
one on ``n`` of them, with weights that are not negative (Tchakaloff's
theorem), and any smooth function then has almost the same mean over both. The
moments kept are those of the terms that can still move the count by
``least``, which the refinements lower until the count settles.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cached_property, lru_cache
from itertools import combinations
from typing import cast

import numpy as np
from scipy.interpolate import BPoly
from scipy.optimize import nnls
from scipy.signal import lfilter

from surpyval.recurrent.renewal._aged import AgedHazard
from surpyval.recurrent.renewal._g1_counts import Numbers, _apart
from surpyval.recurrent.renewal._settling import NotResolved

#: The refinements: the smallest term whose moment is kept, and the points at
#: which each density is taken in a cell.
LEVELS = (
    (1e-2, 8),
    (3e-3, 9),
    (1e-3, 10),
    (3e-4, 11),
    (1e-4, 12),
    (3e-5, 13),
    (1e-5, 14),
    (3e-6, 15),
    (1e-6, 16),
)
#: The change of the last refinement at which a count has settled.
TOL = 2e-5
#: The same for the chances of the numbers where units can run away.
AWAY_TOL = 1e-4
#: The answers whose spread is the error where no refinement settles a count.
#: (Of 174 runs of a repaired Uniform the last answer was further off than the
#: largest of the last three moves in 5%, than the spread of the last four
#: answers in 1%, and than that of five in none.)
_LAST = 5
#: The most moments kept at once, and the most where an ARI baseline falls
#: (which takes more of them, for fewer failures): past it a refinement is
#: not made. The time it takes grows with their cube.
_MOST_MOMENTS = (250, 500)
#: The failures followed at most, as many as a simulated history has.
_MOST_FAILURES = 10_000
#: The failures expected in a cell, at most.
_MOST = 1.0
#: A unit has run away when its next gap is this share, times the smallest
#: term kept, of its age.
_AWAY = 0.1
#: How much shorter than the last each gap of a G1 process has to be for the
#: gaps still to come to be added up.
_LEAST_SHRINK = 1e-4
#: Over a time below this share of a unit's age its hazard is as good as
#: constant.
_SMALL = 1e-5
#: The oldest age a hazard is asked for.
_FARTHEST = 1e250
#: In place of a gap of 0.
_NO_GAP = 1e-200
#: Counts at more times than this are read off a smooth curve through fewer.
_MANY = 32

#: Points with their weights: the last failure's time, the reduction in force
#: since, the history the next failure leaves, the expected number.
Sources = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


@lru_cache(maxsize=None)
def _gauss(n: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def _powers(moves: list[float], least: float, most: int) -> np.ndarray:
    """The exponents ``a`` whose term, of size ``prod(moves**a / a!)``, is
    at least ``least``."""
    found: list[tuple[tuple[int, ...], float]] = [((), 1.0)]
    for move in moves:
        more = []
        for powers, size in found:
            k = 0
            while size >= least:
                more.append((powers + (k,), size))
                k += 1
                size *= move / k
        found = more
        if len(found) > most:
            raise NotResolved
    return np.array([powers for powers, _ in found], dtype=int)


def _fewest(A: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weights with ``A @ out == A @ w``, none negative, and no more above 0
    than ``A`` has rows."""
    rows, count = A.shape
    if count <= rows:
        return w
    w = w.copy()
    # Moving the weights along a vector that A takes to 0 changes no moment:
    # far enough to bring one of them to 0, and so on with the vectors that
    # leave it there.
    free = np.linalg.qr(A.T, mode="complete")[0][:, rows:].T
    for j in range(len(free)):
        i = int(np.argmax(np.abs(free[j:]).max(axis=1)))
        free[[j, j + i]] = free[[j + i, j]]
        v = free[j]
        if v.max() < -v.min():
            v = -v
        up = v > 1e-14 * np.abs(v).max()
        ratio = np.full(count, np.inf)
        ratio[up] = w[up] / v[up]
        k = int(np.argmin(ratio))
        w = np.maximum(w - ratio[k] * v, 0.0)
        w[k] = 0.0
        free[j + 1 :] -= np.outer(free[j + 1 :, k] / v[k], v)
        free[j + 1 :, k] = 0.0
    return w


def _from_sample(
    F: np.ndarray, w: np.ndarray
) -> "tuple[np.ndarray, np.ndarray] | None":
    """:func:`_thinned` by non-negative least squares on a sample of the
    points, which is several times faster; ``None`` where the sample has no
    such weights, or they are not found."""
    rows, count = F.shape
    # evenly by how much each weighs in the moments, and the two at the ends
    share = np.cumsum(w * (1.0 + np.sum(F**2, axis=0) / rows))
    even = (np.arange(10 * rows) + 0.5) / (10 * rows) * share[-1]
    sample = np.minimum(np.searchsorted(share, even), count - 1)
    sample = np.unique(np.r_[0, sample, count - 1])
    whole = float(w.sum())
    try:
        x, miss = nnls(F[:, sample], F @ (w / whole))
    except RuntimeError:  # (too many iterations)
        return None
    if not miss <= 1e-10:
        return None
    return sample[x > 0], x[x > 0] * whole


def _thinned(F: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which of the points with moments ``F`` (a column each) to keep, and
    their weights, for the moments of all of them: no more than ``F`` has
    rows. The points are first taken in groups, neighbours together, each
    with its mean: most groups go, and what is left is split again."""
    sampled = _from_sample(F, w)
    if sampled is not None:
        return sampled
    rows = len(F)
    kept = np.arange(len(w))
    while len(kept) > rows:
        groups = min(len(kept), 2 * rows)
        first = np.arange(groups) * len(kept) // groups
        size = np.diff(np.r_[first, len(kept)])
        mass = np.add.reduceat(w, first)
        mean = np.add.reduceat(F[:, kept] * w, first, axis=1) / mass
        found = np.repeat(_fewest(mean, mass) / mass, size)
        kept, w = kept[found > 0], (w * found)[found > 0]
    return kept, w


class MemoryCount:
    """
    The expected number of failures of an ARA or ARI process whose memory is
    the last ``m`` failures, or all of them (``m = inf``): ``G`` is then one
    number, the reduction in force before the failure, which is all that
    ``R = rho g(s) + q R`` needs.

    ``total`` and ``rate`` are functions of an array: the lifetime's
    cumulative hazard and its hazard rate (ARA), or the baseline's
    cumulative intensity and its intensity (``ari``). ``ends`` is the
    lifetime's support, and ``falls`` whether an ARI baseline falls with
    time anywhere.
    """

    def __init__(
        self,
        total: Callable[[np.ndarray], np.ndarray],
        rate: Callable[[np.ndarray], np.ndarray],
        rho: float,
        m: float,
        ari: bool = False,
        falls: bool = False,
        ends: tuple[float, float] = (0.0, np.inf),
        away: bool = False,
        aged: "AgedHazard | None" = None,
    ) -> None:
        self.total, self.rate = total, rate
        self.rho, self.ari, self.falls = rho, ari, bool(falls)
        self.whole = bool(np.isinf(m))
        #: The failures the points carry apart.
        self.m = 1 if self.whole else int(m)
        self.ends = ends
        self._runaway: "_Runaway | None" = None
        self._whole: "tuple[np.ndarray, np.ndarray] | None" = None
        self.ran: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
        self.by_number = False
        #: The last of the times marched to.
        self.last = np.inf
        #: The time for which, after the last one marched to, a unit that is
        #: certain to have run away need not be followed.
        self.after = 0.0
        #: The weights in the reduction of the failures before the last.
        self.weights = rho * (1.0 - rho) ** np.arange(1, self.m)
        if self.whole:
            self.weights = np.array([1.0 - rho])
        #: The weight a failure has when it is forgotten.
        self.forgotten = 0.0 if self.whole else rho * (1.0 - rho) ** self.m
        #: How many gaps' worth of a change in the reduction there are, a
        #: share ``1 - rho`` of it left after each failure, until all that
        #: made it are forgotten.
        self.lasts = float(np.sum((1.0 - rho) ** np.arange(self.m)))
        if self.whole:
            self.lasts = 1.0 / max(rho, 0.02)
        # An age just above 0 matters as its cumulative hazard does, where
        # the hazard is infinite there.
        self.sharp = not ari and not np.isfinite(rate(np.zeros(1))[0])
        # And one that starts again at 0 has a chance to fail in what is left
        # of a cell that moves as sharply with the time it started.
        self.restarts = self.sharp and rho > 0.9
        #: Whether the failures can run away to infinitely many in a finite
        #: time: each repair makes the unit older (Kijima II with ``q > 1``),
        #: and the hazard rises with its age.
        self.away = away
        #: Whether each repair makes the unit older, and none can run away:
        #: its age can then be any number of powers of ten past the time.
        #: (``aged`` is the lifetime's hazard at such ages)
        self.older = bool(self.whole and rho < 0.0 and not ari and not away)
        self.aged = aged if self.older else None

    # -- running away -------------------------------------------------------
    def _pace(self, age: np.ndarray) -> np.ndarray:
        """The mean gap ahead of a unit far older than that, ``1 / h``."""
        with np.errstate(all="ignore"):
            gap = 1.0 / self.rate(age)
        gap = np.where(age >= self.ends[1], 0.0, gap)
        return np.clip(np.where(np.isfinite(gap), gap, 1e200), _NO_GAP, 1e200)

    def _together(self, age: np.ndarray) -> np.ndarray:
        """At most how many of a unit's mean gap ahead all its gaps to come
        take together, in the mean: with a rising hazard, the ``k``-th from
        here takes at most the pace at ``q**k`` times the age."""
        if self._whole is None:
            y = np.linspace(-100.0, 400.0, 20_001)
            pace = self._pace(np.exp(y))
            step = 0.5 * (pace[1:] + pace[:-1]) * np.diff(y)
            self._whole = y, np.r_[np.cumsum(step[::-1])[::-1], 0.0]
        q = 1.0 - self.rho
        # (those after the next: at most their integral over the log age)
        after = np.interp(np.log(q * age), *self._whole) / np.log(q)
        return 1.0 + (self._pace(q * age) + after) / self._pace(age)

    def _hurry(
        self, u: np.ndarray, G: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Of units after a failure at ``u``, what sets how fast they run
        away, in its logarithm (the age), and the mean gap ahead."""
        age = np.maximum(u - self._after(u, G), 1e-300)
        return np.log(age), self._pace(age)

    def _hand_over(
        self,
        u: np.ndarray,
        G: np.ndarray,
        w: np.ndarray,
        j: int,
        end: float,
        least: float,
    ) -> np.ndarray:
        """Take the failures at ``u``, the ``j``-th of their units, off the
        march where the unit is by now so old that it hardly ages over the
        gaps to come (see :class:`_Runaway`), or certain to have run away by
        the ``end`` of the cell. Which of them stay."""
        y, pace = self._hurry(u, G)
        age = np.exp(y)
        out = pace <= _AWAY * least * age
        # (the chance of longer is at most (z / n)**n exp(n - z), for z gaps
        # where all take n: Markov's inequality for exponential gaps)
        sure = (2.0 * self._together(age) + 40.0) * pace
        out |= np.maximum(end - u, self.after) >= sure
        if out.any():
            self.ran.append((u[out], y[out], w[out], j))
        return ~out

    def _reached_away(
        self, ahead: np.ndarray, y: np.ndarray, w: np.ndarray
    ) -> np.ndarray:
        """The chance of 1, 2, ... more failures within ``ahead`` of units
        handed over at the log-ages ``y``; the last, of infinitely many."""
        if self._runaway is None:
            self._runaway = _Runaway(self._pace, 1.0 - self.rho)
        return self._runaway.reached(ahead, y, w)

    def _of_those_away(self, t: float) -> np.ndarray:
        """By number, the chance of that many failures by ``t`` in all that
        the units handed over add; the last, of infinitely many."""
        parts = [
            (j, self._reached_away(t - u, y, w)) for u, y, w, j in self.ran
        ]
        size = max((j + len(more) for j, more in parts), default=1)
        found = np.zeros(size)
        for j, more in parts:
            found[j : j + len(more)] += more
            found[j + len(more) :] += more[-1]
        return found

    # -- the next failure ---------------------------------------------------
    def _mark(self, t: np.ndarray) -> np.ndarray:
        """What a failure at ``t`` takes a share of."""
        return self.rate(t) if self.ari else t

    def _after(self, t: np.ndarray, G: np.ndarray) -> np.ndarray:
        """The reduction a failure at ``t`` leaves in force."""
        if self.older:
            # (an age past the largest double stays one a hazard can take)
            with np.errstate(over="ignore"):
                reduction = self.rho * self._mark(t) + G @ self.weights
            return np.maximum(reduction, -1e10 * _FARTHEST)
        return self.rho * self._mark(t) + G @ self.weights

    def _clock(
        self, source: Sources
    ) -> tuple[np.ndarray, "np.ndarray | float"]:
        """When each source's lifetime started, and how far it is stretched:
        its age at ``t`` is ``(t - start) / stretch``."""
        return (0.0 * source[1] if self.ari else source[1]), 1.0

    def _sources(self, t: np.ndarray, G: np.ndarray, w: np.ndarray) -> Sources:
        reduction = self._after(t, G)
        if self.whole:
            G = reduction[:, None]
        elif self.m > 1:
            G = np.column_stack([self._mark(t), G[:, :-1]])
        return t, reduction, G, w

    def _alive(self, source: Sources, t: np.ndarray) -> np.ndarray:
        """The chance of no failure from each source's own up to ``t``."""
        s, reduction = source[:2]
        if self.ari:
            gained = self.total(t) - self.total(s) - reduction * (t - s)
        else:
            gained = self._spent(s - reduction, t - s, t - reduction)
        return np.exp(-np.maximum(gained, 0.0))

    def _spent(
        self,
        age: np.ndarray,
        t: np.ndarray,
        end: "np.ndarray | None" = None,
    ) -> np.ndarray:
        """The cumulative hazard from ``age`` over the time ``t``, to the age
        ``end``."""
        if self.aged is not None:
            return self.aged.gained(age, t)
        return self.total(age + t if end is None else end) - self.total(age)

    def _ahead(
        self, source: Sources, a: float, b: float, nodes: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The next failures of the sources in ``(a, b]``, as points: some
        for each source, even in the fourth root of the age (which smooths a
        hazard that is infinite at 0), with the exact chance of the cell."""
        s, reduction, G, w = source
        lo, hi = np.maximum(s, a), np.full(len(s), b)
        if self.falls:
            hi = self._until(lo, hi, reduction)
        if self.away and self.rho < 0.0 and np.isfinite(self.ends[1]):
            # (a failure past this age leaves the unit past its longest life)
            edge = reduction + self.ends[1] / (1.0 - self.rho)
            both = np.flatnonzero((lo < edge) & (edge < hi))
            lo, hi = np.r_[lo, edge[both]], np.r_[hi, hi[both]]
            hi[both] = edge[both]
            source = cast(Sources, tuple(np.r_[z, z[both]] for z in source))
            s, reduction, G, w = source
        chance = w * (self._alive(source, lo) - self._alive(source, hi))
        some = chance > 1e-17 * w.sum()
        s, reduction, G, chance = (
            s[some],
            reduction[some],
            G[some],
            chance[some],
        )
        start, stretch = self._clock((s, reduction, G, chance))
        lo, hi = lo[some], hi[some]
        first, last = lo, hi
        lo, hi = (lo - start) / stretch, (hi - start) / stretch
        if not self.ari:
            # (no failure is possible at an age outside the support)
            lo = np.maximum(lo, self.ends[0])
            hi = np.minimum(hi, self.ends[1])
        if self.away:
            hi = self._soon(lo, hi, nodes + 2.0)
        x, weight = _gauss(nodes)
        low = lo**0.25
        root = low[:, None] + (hi**0.25 - low)[:, None] * x
        age = root**4
        times = age * np.reshape(stretch, (-1, 1)) + start[:, None]
        gained = self.total(age) - self.total(lo)[:, None]
        rate = self.rate(age)
        old = np.flatnonzero(last - first < _SMALL * lo)
        if self.older and old.size:
            # (to the digits held the age stays as it is, not the time)
            ahead = (last - first)[old, None] * x
            times[old] = first[old, None] + ahead
            gained[old] = self._spent(lo[old, None], ahead)
            root[old] = 1.0
        if self.ari:
            rate = np.maximum(rate - reduction[:, None], 0.0)
            gained = gained - reduction[:, None] * (age - lo[:, None])
        f = rate * np.exp(-gained) * root**3 * weight
        f = np.where(np.isfinite(f), f, 0.0)
        whole = f.sum(axis=1, keepdims=True)
        f = np.where(whole > 0, f / np.where(whole > 0, whole, 1.0), weight)
        return (
            times.ravel(),
            np.repeat(G, nodes, axis=0),
            (f * chance[:, None]).ravel(),
        )

    def _soon(self, lo: np.ndarray, hi: np.ndarray, most: float) -> np.ndarray:
        """``hi``, or the age by which the cumulative hazard since ``lo``
        reaches ``most`` if that is before it: the next failure of a unit
        that has run away is due in much less than a cell."""
        start = self.total(lo)
        far = np.flatnonzero(~(self.total(hi) - start <= most))
        a, b, start = lo[far], hi[far], start[far]
        # (halved in the logarithm of the time ahead, which can be tiny)
        wide = b - a
        less, more = np.full(len(far), 0.0), np.full(len(far), 200.0)
        for _ in range(13):
            middle = 0.5 * (less + more)
            past = ~(self.total(a + wide * 0.5**middle) - start <= most)
            less = np.where(past, middle, less)
            more = np.where(past, more, middle)
        hi = hi.copy()
        hi[far] = a + wide * 0.5**less
        return hi

    def _until(
        self, lo: np.ndarray, hi: np.ndarray, reduction: np.ndarray
    ) -> np.ndarray:
        """Where a falling baseline leaves no intensity before ``hi``, the
        time it does."""
        cut = np.flatnonzero(self.rate(hi) < reduction)
        a, b, level = lo[cut], hi[cut], reduction[cut]
        for _ in range(50):
            middle = 0.5 * (a + b)
            above = self.rate(middle) >= level
            a, b = np.where(above, middle, a), np.where(above, b, middle)
        hi = hi.copy()
        hi[cut] = a
        return hi

    # -- thinning -----------------------------------------------------------
    def _thin(
        self,
        u: np.ndarray,
        G: np.ndarray,
        w: np.ndarray,
        density: float,
        least: float,
        groups: int,
        end: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fewer points with the same moments. ``density`` is the number of
        failures expected per unit of time in the cell, ``groups`` how many
        the points are split into if the baseline falls, and ``end`` the
        cell's."""
        if self.away:
            # What is to come depends on the age about as its logarithm does,
            # and on the time left in the cell in gaps of that age.
            y, pace = self._hurry(u, G)
            part = np.floor(y / np.log(2.0))
            part = np.maximum(part, part.max() - 60.0)
            left = np.floor(0.5 * _gaps_left(end - u, pace))
            part = 1000.0 * part + np.minimum(left, 100.0)
            parts = [np.flatnonzero(part == j) for j in np.unique(part)]
            if len(parts) > 1:
                kept = [
                    self._thin_some(
                        u[k], G[k], w[k], density, least, groups, end
                    )
                    for k in parts
                    if w[k].sum() > 0
                ]
                u, G, w = (np.concatenate(z) for z in zip(*kept))
                return u, G, w
        return self._thin_some(u, G, w, density, least, groups, end)

    def _thin_some(
        self,
        u: np.ndarray,
        G: np.ndarray,
        w: np.ndarray,
        density: float,
        least: float,
        groups: int,
        end: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # (first without those that make no difference together)
        some = w > 1e-3 * least / len(w) * w.sum()
        u, G, w = u[some], G[some], w[some] * (w.sum() / w[some].sum())
        reduction = self._after(u, G)
        if not self.falls:
            chosen, w = self._thin_group(
                u, G, w, reduction, density, least, end=end
            )
            return u[chosen], G[chosen], w
        # An intensity cut at 0 leaves a corner in the count to come, at the
        # points that have none left already and at those it leaves none just
        # as a cell ends. So the first are kept apart, and points with about
        # the same share of it removed are thinned together (or, with
        # m = 1, where all have the same, with about the same reduction).
        with np.errstate(divide="ignore", over="ignore"):
            share = np.round(reduction / self._mark(u), 12)
        out = share >= 1.0
        order = np.lexsort((reduction, share, out))
        part = np.cumsum(w[order])
        part = np.minimum((part / part[-1] * groups).astype(int), groups - 1)
        part += groups * out[order]
        p = w / w.sum()
        spread = 0.5 * np.sqrt(p @ (reduction - p @ reduction) ** 2)
        kept, weights = [], []
        for j in np.unique(part):
            k = order[part == j]
            chosen, more = self._thin_group(
                u[k], G[k], w[k], reduction[k], density, least, spread
            )
            kept.append(k[chosen])
            weights.append(more)
        chosen = np.concatenate(kept)
        return u[chosen], G[chosen], np.concatenate(weights)

    def _thin_group(
        self,
        u: np.ndarray,
        G: np.ndarray,
        w: np.ndarray,
        reduction: np.ndarray,
        density: float,
        least: float,
        wide: float = 0.0,
        end: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        p = w / w.sum()
        # What the count still to come depends on, each with how far a unit of
        # it moves that count: the time, the reduction, and the older
        # failures.
        if self.older:
            return self._thin_older(u, w, reduction, density, least, end)
        mean = p @ reduction
        gap = self._gap(float(p @ u), float(mean), 1.0 / density)
        parts: list[tuple[np.ndarray, float]] = [(u, 2.0 / gap)]
        if self.away:
            y, pace = self._hurry(u, G)
            if pace.max() < 0.25 / density:
                # (one that has run away: the gaps it has left in the cell)
                left = _gaps_left(end - u, pace)
                parts = [(left, 1.0), (y, 1.0)]
                if self.restarts:
                    parts.append((self._to_fail(u, reduction, end), 1.0))
                return self._least(parts, w, least)
        sd = np.sqrt(p @ (reduction - mean) ** 2)
        sway = 0.5 / (max(sd, wide) or abs(mean) or 1.0)
        size = sd or 1e-3 * abs(mean)
        if size > 0:
            moved = self._sway(float(p @ u), float(mean), size, gap)
            sway = min(sway, 2.0 * moved / size)
        if sd > 1e-12 * abs(mean):
            if self.sharp:
                # (the hazard spent before the repair, and by the cell's end)
                y = self.total(u - reduction)
                spread = np.sqrt(p @ (y - p @ y) ** 2)
                if spread > 0:
                    parts.append((y, 0.5 / spread))
            parts.append((reduction, sway))
        if self.restarts:
            parts.append((self._to_fail(u, reduction, end), 1.0))
        scale = self.forgotten * sway
        for j in range(self.m - 1, 1, -1):  # (z_1 follows from the rest)
            z = G[:, j - 1]
            if self.falls:  # (its intensity then has a long tail)
                size = float(p @ self._mark(u))
                parts.append((np.log1p(z / size), scale * (size + p @ z)))
            else:
                parts.append((z, scale))
        return self._least(parts, w, least)

    def _thin_older(
        self,
        u: np.ndarray,
        w: np.ndarray,
        reduction: np.ndarray,
        density: float,
        least: float,
        end: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """:meth:`_thin_group` where each repair makes the unit older: what
        is to come depends on its age as the logarithm of it does."""
        p = w / w.sum()
        at = float(p @ u)
        age = u - reduction
        far = ~(age < _FARTHEST)
        if np.any(far) and w[far].sum() > 1e-3 * least:
            read = self.rate if self.aged is None else self.aged.any_rate
            if not read(np.array([_FARTHEST]))[0] * self.last <= 1e-9:
                # (they would still fail, at ages no hazard can be read at)
                raise NotResolved
        y = np.log(np.clip(age, 1e-300, _FARTHEST))
        mean = float(p @ y)
        sd = max(float(np.sqrt(p @ (y - mean) ** 2)), 1e-3)
        ages = np.exp(mean + sd * np.arange(-1.0, 2.0))
        gap = self._gap(at, at - float(ages[1]), 1.0 / density)
        parts = [(u, 2.0 / gap)]
        # (how much sooner or later it fails, over the gaps to come)
        ahead = gap * np.array([[0.25], [1.0], [4.0]])
        with np.errstate(all="ignore"):
            spent = self._spent(ages, ahead)
            moved = 0.5 * (spent[:, 2] - spent[:, 0]) / spent[:, 1]
        moved = float(moved[np.argmax(np.abs(moved))]) / sd
        sway = self.lasts * abs(moved) if np.isfinite(moved) else 1.0
        if moved < 0.0:
            # Under a falling hazard an older unit fails later, and is then
            # behind one that was younger: being log(q) older costs it one
            # failure in all. (But never next to nothing: a repair can move the
            # age by many powers of ten.)
            sway = min(sway, max(1.0 / np.log(1.0 - self.rho), 0.5))
        parts.append((y, sway))
        if self.restarts:
            parts.append((self._to_fail(u, reduction, end), 1.0))
        return self._least(parts, w, least)

    def _to_fail(
        self, u: np.ndarray, reduction: np.ndarray, end: float
    ) -> np.ndarray:
        """The chance of a next failure by the ``end`` of the cell."""
        none = np.zeros((len(u), 0))
        source = (u, reduction, none, u)
        return 1.0 - self._alive(source, np.full(len(u), end))

    def _least(
        self,
        parts: list[tuple[np.ndarray, float]],
        w: np.ndarray,
        least: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The fewest of the points for the moments of the ``parts``, each
        with how far a unit of it moves the count: which, and their
        weights."""
        p = w / w.sum()
        # The coordinates of the moments: the directions the points spread
        # in, uncorrelated, and how far one standard deviation along each
        # moves the count, by all that changes along it. The furthest first.
        Y = np.array([(y - p @ y) * scale for y, scale in parts])
        columns: list[np.ndarray] = []
        moves: list[float] = []
        whole, left = np.sqrt(Y**2 @ p), Y.copy()
        while len(columns) < len(Y):
            sds = np.sqrt(left**2 @ p)
            sds[sds < 1e-9 * whole] = 0.0
            k = int(np.argmax(sds))
            if not sds[k] >= least:
                break
            c = left[k] / sds[k]
            columns.append(c)
            moves.append(float(np.linalg.norm((Y * c) @ p)))
            left = left - np.outer(left @ (p * c), c)
        if not columns:
            first = parts[0][0]
            middle = int(np.argmin(np.abs(first - p @ first)))
            return np.array([middle]), np.array([w.sum()])
        most = _MOST_MOMENTS[self.falls]
        try:
            powers = _powers(moves, least, most)
        except NotResolved:
            if not (self.away or self.older):
                raise
            # Units that repairs make older are far apart in what is to come:
            # these too far for the moments of one group.
            if len(w) <= most:
                return np.arange(len(w)), w
            order = np.argsort(columns[0], kind="stable")
            kept = []
            for half in np.array_split(order, 2):
                if w[half].sum() > 0:
                    some = [(y[half], scale) for y, scale in parts]
                    chosen, more = self._least(some, w[half], least)
                    kept.append((half[chosen], more))
            chosen, w = (np.concatenate(z) for z in zip(*kept))
            return chosen, w
        if len(w) <= len(powers):
            return np.arange(len(w)), w
        F = np.ones((len(powers), len(w)))
        for c, a in zip(columns, powers.T):
            table = np.vstack([np.ones(len(w))] + [c] * int(a.max()))
            F *= np.cumprod(table, axis=0)[a]
        F /= np.sqrt(F**2 @ p)[:, None]
        # The same moments of functions that are orthonormal under p.
        size, U = np.linalg.eigh((F * p) @ F.T)
        some = size > 1e-13 * size[-1]
        F = (U[:, some] / np.sqrt(size[some])).T @ F
        order = np.argsort(columns[0])
        chosen, w = _thinned(F[:, order], w[order])
        return order[chosen], w

    def _gap(self, u: float, reduction: float, most: float) -> float:
        """About how long after a failure at ``u`` the next comes, to a factor
        of two: ``most`` at most. (The failures of a cell may be few because
        most units are not yet old enough to fail, and one that has failed
        already may still be soon to fail again.)"""
        gaps = most * 0.5 ** np.arange(60.0)
        at, zero = np.full(60, u), np.zeros((60, 0))
        source = (at, np.full(60, reduction), zero, zero)
        soon = self._alive(source, u + gaps) >= np.exp(-1.0)
        return float(gaps[np.argmax(soon)]) if soon.any() else most

    def _sway(
        self, u: float, reduction: float, sd: float, gap: float
    ) -> float:
        """About how far a change of ``sd`` in the reduction moves the count
        to come: by the change, relative to it, of the cumulative intensity
        over the next ``gap``, or a few of them, for as long as it lasts."""
        ahead = gap * np.array([0.25, 1.0, 4.0])
        at = np.full(3, u)
        zero = np.zeros((3, 0))
        less, here, more = (
            -np.log(
                np.maximum(
                    self._alive((at, np.full(3, r), zero, zero), u + ahead),
                    1e-300,
                )
            )
            for r in (reduction - sd, reduction, reduction + sd)
        )
        with np.errstate(all="ignore"):
            moved = np.max(0.5 * np.abs(more - less) / here)
        return self.lasts * float(moved) if np.isfinite(moved) else np.inf

    # -- marching -----------------------------------------------------------
    def march(
        self,
        times: np.ndarray,
        level: int,
        now: float = 0.0,
        failures: np.ndarray | None = None,
        by_number: bool = False,
        start: Sources | None = None,
        states: "list[Sources] | None" = None,
    ) -> np.ndarray:
        """
        The expected failures in ``(now, t]`` at the increasing ``times`` of a
        unit with the past ``failures`` (oldest first; none if not given), at
        a level of refinement.

        With ``by_number``, a row for each time of the expected number of
        first, second, ... failures instead: the chance of at least 1, 2, ...

        ``states`` is given the points that stand for the unit at each of the
        ``times`` (without ``by_number``), from which a later march can
        ``start``.
        """
        least, nodes = LEVELS[level]
        first = self._state(now, failures) if start is None else start
        b = opening = self._first_cell(first, now, float(times[-1]), nodes)
        a = now
        held = [first]  # (by the number of failures, if so asked)
        found = np.zeros((len(times), 1))
        done = np.zeros(1)
        self.ran = []
        self.last = float(times[-1])
        self.by_number = by_number
        self.lost = np.zeros(len(times))
        k = 0
        while k < len(times):
            end = float(times[k])
            if b >= end - 1e-12 * (end - now):
                b = end
            elif b > a + 0.7 * (end - a):
                b = a + 0.5 * (end - a)
            if b <= a < end:
                raise NotResolved
            cell = self._cell(held, a, b, least, nodes)
            if cell is None:
                b = a + 0.4 * (b - a)
                continue
            gained = np.array(
                self._reached
                if self.away
                else [w.sum() for _, _, w in cell] or [0.0]
            )
            if by_number:
                for j, points in enumerate(cell):
                    more = self._sources(*points)
                    if j + 1 == len(held):
                        held.append(more)
                    else:
                        held[j + 1] = _joined(held[j + 1], more)
            elif cell:
                gained = np.array([gained.sum()])
                held[0] = _joined(
                    held[0],
                    *(self._sources(*z) for z in cell if len(z[2])),
                )
            size = max(len(done), len(gained))
            done = np.r_[done, np.zeros(size - len(done))]
            done[: len(gained)] += gained
            if done.sum() > _MOST_FAILURES:
                raise NotResolved
            width, a = b - a, b
            if b == end:
                away = self._of_those_away(b) if self.ran else np.zeros(1)
                size = max(len(done), len(away), found.shape[1])
                # (every number has the chance of infinitely many: those past
                # the last of the times before, theirs)
                wider = np.repeat(
                    self.lost[:, None], size - found.shape[1], axis=1
                )
                found = np.column_stack([found, wider])
                found[k] = away[-1]
                found[k, : len(away)] = away
                found[k, : len(done)] += done
                self.lost[k] = away[-1]
                k += 1
                if states is not None:
                    states.append(self._living(held[0], b))
            if len(held[0][3]) > 2000 or by_number:
                held = [self._living(source, b) for source in held]
            total = max(float(gained.sum()), 1e-300)
            # (one of the times can be the start itself)
            grown = min(0.9 * _MOST / total * width, a - now)
            b = a + grown if a > now else opening
        return found if by_number else found[:, 0]

    def chances(
        self,
        ends: np.ndarray,
        level: int,
        now: float,
        failures: np.ndarray,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """The chance of at least 1, 2, ... failures from ``now`` to each of
        the increasing ``ends``, and in each period between them; the last of
        each, of infinitely many (in a period too, if they came before it).
        """
        total = self.march(ends, level, now, failures, by_number=True)
        each = [np.r_[total[0], self.lost[0]]]
        found = [np.r_[t, away] for t, away in zip(total, self.lost)]
        states: list[Sources] = []
        if len(ends) > 1:
            self.after = float(np.diff(ends).min()) if self.away else 0.0
            self.march(ends[:-1], level, now, failures, states=states)
            self.after = 0.0
        for k, source in enumerate(states):
            start, end = float(ends[k]), ends[k + 1 : k + 2]
            some = self.march(end, level, start, None, True, source)[0]
            each.append(np.r_[some, self.lost[0]])
            if self.away:
                # (those not followed have run away by the period's end)
                there = source[3] @ self._alive(
                    source, np.full(len(source[3]), start)
                )
                each[-1] += max(1.0 - float(there), 0.0)
        return found, each

    def _new(self) -> Sources:
        """A new unit."""
        none = np.zeros(1)
        return none, none, np.zeros((1, self.weights.size)), np.ones(1)

    def _state(self, now: float, failures: np.ndarray | None) -> Sources:
        """The unit as it is ``now``."""
        first = self._new()
        if failures is not None and len(failures):
            past = np.asarray(failures, dtype=float)
            for s in past if self.whole else past[-self.m :]:
                first = self._sources(np.array([s]), first[2], np.ones(1))
        # The chance of having reached now is 1.
        alive = self._alive(first, np.array([now]))
        return (*first[:3], 1.0 / alive)

    def _first_cell(
        self, first: Sources, now: float, last: float, nodes: int
    ) -> float:
        """The end of a first cell with little chance of a failure."""
        b = last
        while b - now > 1e-280 and (
            self._ahead(first, now, b, nodes)[2].sum() > 0.05
        ):
            b = now + (b - now) / 4.0
        return b

    def counts(self, times: np.ndarray, level: int) -> np.ndarray:
        """:meth:`march` for a new unit. A long list of times does not cut
        time any finer than the process needs: the count, its slope and its
        curvature are known where each cell ends, and the times in between
        are read off the polynomial that has them all."""
        found = None
        if len(times) > _MANY:
            found = self._curve(times, level)
        return self.march(times, level) if found is None else found

    def _curve(self, times: np.ndarray, level: int) -> np.ndarray | None:
        """The counts at many times, or ``None`` if the count is not smooth
        enough for a curve through fewer of them."""
        least, nodes = LEVELS[level]
        # The error allowed the curve: well within that of the level.
        close = max(1e-6, 0.01 * least)
        last = float(times[-1])
        held = self._state(0.0, None)
        b = self._first_cell(held, 0.0, last, nodes)
        found = np.zeros(len(times))

        def step(
            source: Sources, a: float, b: float
        ) -> tuple[Sources, float] | None:
            cell = self._cell([source], a, b, least, nodes)
            if cell is None:
                return None
            more = _joined(source, *(self._sources(*z) for z in cell))
            return self._living(more, b), sum(float(w.sum()) for *_, w in cell)

        # (a count can start as any power of the time: no curve there)
        early = np.flatnonzero(times <= b)
        for k in early:
            one = step(held, 0.0, float(times[k]))
            if one is None:
                return None
            found[k] = one[1]
        one = step(held, 0.0, b)
        if one is None:
            return None
        held, count = one
        a, width = b, b
        here = [count, *self._slopes(held, a)]
        tried = 0
        # (a cell reaches a little further where that is the end, unless one
        # to the end has just been too wide)
        reach = 1.2
        while a < last:
            tried += 1
            if tried > len(times) / 3 or not np.all(np.isfinite(here)):
                return None
            b = last if a + reach * width >= last else a + width
            c = 0.5 * (a + b)
            half = step(held, a, c)
            whole = None if half is None else step(half[0], c, b)
            if half is None or whole is None:
                width *= 0.4
                continue
            middle = [here[0] + half[1], *self._slopes(half[0], c)]
            end = [middle[0] + whole[1], *self._slopes(whole[0], b)]
            if not np.all(np.isfinite([middle, end])):
                return None
            # How far a curve over both halves is off in the middle, some 64
            # times what the curves over each will be: in its height, or if
            # that is right by symmetry (halfway up a step) in its slope.
            both = BPoly.from_derivatives([a, b], [here, end])
            miss = max(
                abs(float(both(c)) - middle[0]),
                0.12 * (b - a) * abs(float(both(c, 1)) - middle[1]),
            ) / max(middle[0], 1.0)
            grow = 0.9 * (16.0 * close / max(miss, 1e-300)) ** (1 / 6)
            if grow < 0.9:
                width, reach = (b - a) * max(grow, 0.2), 1.0
                continue
            inside = (times > a) & (times <= b)
            curve = BPoly.from_derivatives([a, c, b], [here, middle, end])
            found[inside] = curve(times[inside])
            gained = max(end[0] - here[0], 1e-300)
            if end[0] > _MOST_FAILURES:
                raise NotResolved
            width = (b - a) * min(grow, 2.0, 1.8 * _MOST / gained)
            held, here, a, reach = whole[0], end, b, 1.2
            width = min(width, a)
        return found

    def _slopes(self, source: Sources, t: float) -> tuple[float, float]:
        """The rate at which failures come at ``t`` and how fast it changes,
        by those not yet failed: as each one's intensity does, and by the
        intensity after a failure in place of that before."""
        s, reduction, G, w = source
        at = np.full(len(s), t)
        after = self._sources(at, G, w)[1]

        def intensity(t: np.ndarray, reduction: np.ndarray) -> np.ndarray:
            if self.ari:
                return np.maximum(self.rate(t) - reduction, 0.0)
            return self.rate(t - reduction)

        near = 1e-4 * (at if self.ari else at - reduction)
        with np.errstate(all="ignore"):
            alive = w * self._alive(source, at)
            here = intensity(at, reduction)
            slope = (
                intensity(at + near, reduction)
                - intensity(at - near, reduction)
            ) / (2.0 * near)
            slope += here * (intensity(at, after) - here)
            return float(alive @ here), float(alive @ slope)

    def _living(self, source: Sources, t: float) -> Sources:
        """The sources without those that have failed by ``t``."""
        s, reduction, G, w = source
        left = w * self._alive(source, np.full(len(w), t))
        some = left > 1e-16 * max(float(left.sum()), 1e-300)
        return s[some], reduction[some], G[some], w[some]

    def _cell(
        self, held: list[Sources], a: float, b: float, least: float, nodes: int
    ) -> "list | None":
        """The points of the failures in ``(a, b]``: the next of those held,
        the next of those, and so on, each thinned. ``None`` if more are
        expected than a cell takes."""
        nexts = [self._ahead(source, a, b, nodes) for source in held]
        # The chance of any failure in the cell, and the number expected if
        # they come at an even rate.
        some = min(sum(float(w.sum()) for _, _, w in nexts), 0.99)
        expected: float = -np.log1p(-some)
        # (what the corner of a falling baseline costs falls with the cube)
        groups = round(0.8 / least ** (1 / 3))
        found: list = []
        before = len(self.ran)
        reached: list[float] = []
        total = 0.0
        while expected <= 1.5 * _MOST:
            j = len(found)
            parts = nexts[j : j + 1]
            if j and len(found[-1][2]):
                parts.append(
                    self._ahead(self._sources(*found[-1]), a, b, nodes)
                )
            if not parts:
                break
            u, G, w = (np.concatenate(z) for z in zip(*parts))
            mass = float(w.sum())
            total += mass
            expected = max(expected, total)
            if j >= len(held) - 1 and mass <= 1e-3 * least * expected:
                break
            if mass > 0:
                # (less of the cell's failures can be off by more)
                # (but a unit that runs away has many failures in a cell, and
                # what each is off by adds up)
                most = min(5.0 * least, 0.3) if self.away else 0.3
                share = min(least * expected / mass, most)
                density = expected / (b - a)
                if self.away:
                    stay = self._hand_over(u, G, w, j + 1, b, least)
                    u, G, w = u[stay], G[stay], w[stay]
                if len(w):
                    u, G, w = self._thin(u, G, w, density, share, groups, b)
            found.append((u, G, w))
            reached.append(mass)
        else:
            del self.ran[before:]
            return None
        self._reached = reached
        return found


class _Runaway:
    """
    What is still to come of a Kijima II unit with ``q > 1`` that is far older
    than its gaps are long. It hardly ages over one, so its gaps are
    exponential, and each repair makes it ``q`` times as old: from an age ``v``
    they have the means ``g_k = 1 / h(q**k v)``. The chance of ``k`` more
    failures within ``z g_0`` is then that of a sum of ``k`` exponentials, and
    of infinitely many that of all of them, where the means have a finite sum.

    ``pace(age)`` is the mean gap at an age. The chances are tabulated in
    ``z``, at ages a few percent apart, and read off in between.
    """

    #: Between the ages (in their logarithm) and the times tabulated.
    AGES, TIMES = 0.05, 0.01
    #: The share of the time still to come at which the rest is left out.
    REST = 1e-7

    def __init__(
        self, pace: Callable[[np.ndarray], np.ndarray], q: float
    ) -> None:
        self.pace, self.q = pace, q
        self.tables: dict[int, np.ndarray] = {}

    def _table(self, k: int) -> np.ndarray:
        """At the age ``exp(k AGES)``: the chance of at least 1, 2, ... more
        failures (rows) by each multiple of ``TIMES`` (columns), the last row
        that of infinitely many."""
        found = self.tables.get(k)
        if found is not None:
            return found
        number = 64
        while True:
            y = k * self.AGES + np.arange(number) * np.log(self.q)
            gap = self.pace(np.exp(np.minimum(y, 600.0)))
            if gap[0] <= _NO_GAP:
                # (past the end of the lifetime: all of them at once)
                self.tables[k] = np.ones((1, 2))
                return self.tables[k]
            gap = gap / gap[0]
            rest = np.cumsum(gap[::-1])[::-1]
            done = np.flatnonzero(rest <= self.REST * rest[0] + gap[-1])
            if gap[-1] <= 1e-3 * self.REST * rest[0]:
                break
            if number > 20_000:
                raise NotResolved
            number *= 2
        gap = gap[: int(done[0]) + 1]
        spread = np.sqrt(np.sum(gap**2))
        most = float(gap.sum() + 10.0 * spread + 25.0 * gap.max())
        z = np.arange(int(most / self.TIMES) + 2) * self.TIMES
        if len(z) * len(gap) > 5e7:
            raise NotResolved
        rows = np.empty((len(gap), len(z)))
        last = np.ones(len(z))
        for i, g in enumerate(gap):
            # The chance after one more exponential gap, exactly for one that
            # is straight between the times.
            x = self.TIMES / g if g > 0 else np.inf
            if x < 1e6:
                fall = np.exp(-x)
                old = -np.expm1(-x) / x - fall
                new = 1.0 + np.expm1(-x) / x
                into = new * last
                into[1:] += old * last[:-1]
                into[0] = 0.0
                last = lfilter([1.0], [1.0, -fall], into)
            rows[i] = last
        self.tables[k] = rows
        return rows

    def reached(
        self, ahead: np.ndarray, y: np.ndarray, w: np.ndarray
    ) -> np.ndarray:
        """The chance of at least 1, 2, ... more failures within ``ahead``, of
        units with log-ages ``y``, in all by their weights ``w``."""
        z = ahead / self.pace(np.exp(y)) / self.TIMES
        at = np.floor(y / self.AGES).astype(int)
        up = y / self.AGES - at
        found: list[np.ndarray] = []
        for k, share in ((at, 1.0 - up), (at + 1, up)):
            for j in np.unique(k):
                these = k == j
                table = self._table(int(j))
                x = np.minimum(z[these], table.shape[1] - 1.000001)
                low = x.astype(int)
                part, mass = x - low, w[these] * share[these]
                found.append(
                    table[:, low] @ (mass * (1.0 - part))
                    + table[:, low + 1] @ (mass * part)
                )
        size = max(len(row) for row in found)
        total = np.zeros(size)
        for row in found:
            total[: len(row)] += row
            total[len(row) :] += row[-1]
        return total


class StretchCount(MemoryCount):
    """
    The same for a G1 process, whose gaps are each ``ratio`` times as long as
    the one before: in place of a reduction, a point has the stretch of the
    gap it is in.
    """

    def __init__(
        self,
        total: Callable[[np.ndarray], np.ndarray],
        rate: Callable[[np.ndarray], np.ndarray],
        ratio: float,
        ends: tuple[float, float] = (0.0, np.inf),
        numbers: "Numbers | None" = None,
    ) -> None:
        # (gaps that each shrink have a finite sum, if they all end)
        away = ratio < 1.0 and not np.isfinite(total(np.array([np.inf]))[0])
        super().__init__(total, rate, 1.0, np.inf, ends=ends, away=away)
        self.ratio = ratio
        #: The chances of a new unit, which are those of one that has just
        #: failed at another scale of time.
        self.numbers = numbers if away else None
        self._ended: dict[float, float] = {}
        # (a gap starts at age 0 whatever the stretch)
        self.sharp = False
        self.restarts = self.restarts or away

    def _new(self) -> Sources:
        one = np.ones(1)
        return np.zeros(1), one, np.ones((1, 1)), one

    def _after(self, t: np.ndarray, G: np.ndarray) -> np.ndarray:
        return self.ratio * G[:, 0]

    def _hurry(
        self, u: np.ndarray, G: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        stretch = self._after(u, G)
        return np.log(stretch), stretch * self._typical

    @cached_property
    def _typical(self) -> float:
        """The time by which an unstretched gap has ended with the chance it
        would have after its mean, if exponential."""
        return float(self._by(np.ones(1))[0])

    def _by(self, spent: np.ndarray) -> np.ndarray:
        """The ages at which the cumulative hazard reaches ``spent``."""
        less, more = np.full(len(spent), -700.0), np.full(len(spent), 700.0)
        for _ in range(80):
            middle = 0.5 * (less + more)
            past = ~(self.total(np.exp(middle)) < spent)
            less = np.where(past, less, middle)
            more = np.where(past, middle, more)
        return np.exp(more)

    def _all_by(self, least: float) -> float:
        """A time by which all the gaps to come of an unstretched unit have
        ended, but for a chance of ``least``: that of one at least of them
        taking longer than its share is no more than the sum of theirs."""
        found = self._ended.get(least)
        if found is None:
            b = np.sqrt(self.ratio)
            if self.ratio > 1.0 - _LEAST_SHRINK:
                raise NotResolved  # (it takes too many gaps to add up)
            k = np.arange(int(np.log(1e-17) / np.log(self.ratio)) + 2)
            spent = -np.log(least * (1.0 - b)) - k * np.log(b)
            found = float(self.ratio**k @ self._by(spent))
            self._ended[least] = found
        return found

    def _hand_over(
        self,
        u: np.ndarray,
        G: np.ndarray,
        w: np.ndarray,
        j: int,
        end: float,
        least: float,
    ) -> np.ndarray:
        y, _ = self._hurry(u, G)
        if self.numbers is not None and self.by_number:
            out = np.ones(len(u), dtype=bool)
        else:
            sure = self._all_by(0.1 * least) * np.exp(y)
            out = np.maximum(end - u, self.after) >= sure
        if out.any():
            self.ran.append((u[out], y[out], w[out], j))
        return ~out

    def _reached_away(
        self, ahead: np.ndarray, y: np.ndarray, w: np.ndarray
    ) -> np.ndarray:
        if self.numbers is None or not self.by_number:
            return np.array([w.sum()])  # (certain to have run away)
        try:
            return self.numbers.average(ahead / np.exp(y), w)
        except ValueError:
            raise NotResolved from None

    def _clock(
        self, source: Sources
    ) -> tuple[np.ndarray, "np.ndarray | float"]:
        return source[0], source[1]

    def _alive(self, source: Sources, t: np.ndarray) -> np.ndarray:
        s, stretch = source[:2]
        return np.exp(-self.total(np.maximum(t - s, 0.0) / stretch))


def _gaps_left(ahead: np.ndarray, pace: np.ndarray) -> np.ndarray:
    """The time ``ahead`` in gaps of the mean ``pace``, on a scale on which
    the number of them that fit has the same spread everywhere: that of a
    count of ``n`` is about ``sqrt(n)``."""
    return 2.0 * np.sqrt(1.0 + ahead / pace)


def settled(
    solve: Callable[[int], np.ndarray], tol: float
) -> tuple[np.ndarray, float]:
    """``solve(level)`` refined until it settles, and how far the last
    refinement moved it.

    Each level takes the error down about threefold, so a change is taken to
    be at least a third of the one before it: two answers that are both some
    way off can agree by chance, and three seldom do.

    Where three refinements or more do not settle it, the error does not fall
    like that (a life with a corner leaves 1e-4 or so at every level, up or
    down): it is then how far apart the last ``_LAST`` answers lie."""
    tol = max(tol, TOL)
    start = 1
    try:
        found = solve(start)
    except NotResolved:
        start = 0
        found = solve(start)
    change = before = np.inf
    seen = [found]
    for level in range(start + 1, len(LEVELS)):
        try:
            finer = solve(level)
        except NotResolved:
            break
        moved = _apart(finer, found)
        change = moved if np.isinf(before) else max(moved, before / 3.0)
        if change <= tol and np.isfinite(before):
            return finer, change
        found, before = finer, moved
        seen.append(finer)
    if len(seen) > 3:
        change = max(
            change, *(_apart(a, b) for a, b in combinations(seen[-_LAST:], 2))
        )
    if start and np.isinf(change):
        # (none finer could be reached: the one before it is the check)
        change = _apart(found, solve(start - 1))
    return found, change


def _joined(*sources: Sources) -> Sources:
    return tuple(np.concatenate(z) for z in zip(*sources))  # type: ignore
