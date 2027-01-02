"""Whether a repair model has a maximum on its data, and whether a fit is it:
Kijima I and II (``GeneralizedRenewal``) and ``ARA`` with any memory, with a
Weibull, Rayleigh or Exponential life.

With covariates that only name groups each group has a scale of its own, and
the same holds with a sum over the groups in place of each logarithm
(``ProportionalIntensityRenewal``, ``ProportionalIntensityARA``). Of other
covariates nothing is said here.

The argument, and the ceiling it rests on, are in
:mod:`~surpyval.recurrent.renewal._repair_ceiling`. What it comes to:

- An *Exponential* life has no age. Every ``q`` has the likelihood of a
  homogeneous Poisson process, whose rate has a closed form.
- *Any of them, Weibull, where an item failed again at the same instant*:
  never. A hazard that falls with age is infinite at age 0, to which a perfect
  repair takes the item. An ordinary peak is still the usual estimate, as for
  a mixture's, and a fit there is a ``"local maximum"``.
- *ARA, Weibull*: there is a maximum, unless some ``rho`` puts every failure
  at one age and no row past it. *Rayleigh*: always (its shape is 2).
- *Kijima, Weibull*: not where some ``q`` does that. Otherwise ``q`` can run
  off with the shape going
  to 1, to a law of value ``B``: there is a maximum where the likelihood is
  above ``B`` somewhere, or comes down to it, and none where it stays below. A
  fit at an ordinary peak below ``B`` is kept, as a ``"local maximum"``, with a
  warning that names ``B``.
- *Kijima, Rayleigh*: always, but where a repair is seen mainly through
  failures at the same instant: those are the likelier the older the repair
  leaves the item, and ``q`` runs off.

Open: failures at the same instant that pull just as hard as the time watched
at the highest age (Kijima; the mean of the failures' places is then the
highest place watched), and what rounding hides. The answer is then ``None``.
Lives with other laws are not looked at.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.recurrent.renewal._no_maximum import _GATHERS, life_of
from surpyval.recurrent.renewal._repair_ceiling import (
    _TOPS,
    History,
    Limit,
    Profile,
    _log_mass,
    ceiling,
    limit_law,
    one_age_at,
    tail_ceiling,
    tail_way,
)
from surpyval.recurrent.renewal.renewal_model import event_positions
from surpyval.utils.linalg import finite_lstsq, finite_svd
from surpyval.utils.maximum_proof import PROVEN_WITHIN, not_below_rounding
from surpyval.utils.no_maximum_proof import exactly

#: The shapes of the lives this knows, ``None`` for one that is fitted.
_SHAPES = {"Weibull": None, "Rayleigh": 2.0, "Exponential": 1.0}

#: The most rows for which a fit proves its maximum by itself, which then
#: takes about a fifth of the fit's own time: Kijima's (whose q has no end to
#: its range), and ARA's.
ROWS_AT_A_FIT = {"i": 20, "ii": 20, "ara": 40}


Array = npt.NDArray


class Answer(NamedTuple):
    """Whether there is a maximum: ``True``, ``False`` or ``None`` (not
    known), with what runs off where there is none, and what to do."""

    exists: bool | None
    why: str = ""
    advice: str = ""
    #: A value, in the units of the log-likelihood, that the likelihood nears
    #: and does not reach, where ``exists`` is ``False`` and it has one
    limit: float | None = None
    #: Whether there is none only because a hazard can be infinite at one
    #: point (an ordinary peak is then the usual estimate)
    spike: bool = False
    #: Whether that is as an item failed twice at one instant
    tied: bool = False
    #: Whether an ordinary peak is not to be looked for: refused before the
    #: search
    no_peak: bool = False
    #: The law that is neared, in words, where there is a ``limit``
    law: str = ""


#: That there is none for a Weibull life, whatever the covariates, as an item
#: failed twice at one instant (the first condition of Theorems 3 and 4)
_TIED = Answer(
    False,
    "it has no upper limit as a repair leaves an item as good as "
    "new under a falling hazard (some item failed again at the "
    "same instant, and that hazard is infinite at age 0)",
    "Make the failures of one instant one row",
    spike=True,
    tied=True,
)


def _one_age(kind: str, q: float, within: str) -> Answer:
    """That there is none, as the repair ``q`` puts every failure at one
    age."""
    said = f"rho = {1.0 - q:.4g}" if kind == "ara" else f"q = {q:.4g}"
    return Answer(
        False,
        "it has no upper limit as the life concentrates on one "
        f"age (with {said}, every failure{within} is at "
        "the same age, and no item reached a higher one)",
        "Give more failures, or a life whose shape is known "
        "(Exponential or Rayleigh)",
        # (at q = 0 every time between failures is the same one, and there is
        # nothing in them to search for)
        no_peak=q == 0,
    )


class RepairProblem:
    """The likelihood of ``data`` under the life ``dist`` and ages of the
    ``kind`` ``"i"``, ``"ii"`` or ``"ara"`` with memory ``m``. ``Z`` are the
    rows' covariates, of items whose groups they name (:func:`groups_of`),
    ``group`` each row's and ``names`` the covariates of each group."""

    def __init__(
        self,
        data: Any,
        dist: Any,
        kind: str,
        m: float,
        group: Array | None = None,
        names: Array | None = None,
    ) -> None:
        self.names = names
        self.kind, self.name = kind, life_of(dist)
        gap = np.asarray(data.get_interarrival_times(), dtype=float)
        failed = np.asarray(data.c) == 0
        self.h = History(
            gap, failed, data.i, kind, m, _exact_gaps(data.x, data.i), group
        )
        self.shape = _SHAPES[self.name]
        self.p = Profile(self.h, self.shape)
        self.bounded = kind == "ara"
        k = self.h.kept
        d = np.where(self.h.gap[k] > 0, self.h.degree[k], 0)
        #: The sum of the failures' powers of q, and that of the highest that
        #: was watched in the group of each
        self.pull = int(self.h.degree[k][self.h.f].sum())
        self.reach = sum(int(g.N * d[g.rows].max()) for g in self.h.groups)
        self.limit: Limit | None = None
        #: From which log of q on p is settled by the tail, and how
        self.top, self.way = 0.0 if self.bounded else np.inf, ""

    def _tail(self, target: float) -> None:
        """Settle the tail, for a likelihood that has ``target`` somewhere."""
        assert self.limit is not None
        for top in _TOPS:
            if tail_ceiling(self.h, self.limit, top) <= target:
                self.top, self.way = top, "below"
                return
        for top in _TOPS:
            way = tail_way(self.h, self.limit, top)
            if way is not None:
                self.top, self.way = top, way
                return

    def has_maximum(self) -> Answer:
        """Whether there is a maximum (this module's docstring)."""
        h, N = self.h, self.h.N
        if self.name == "Exponential":
            return Answer(True)
        if self.shape is None and np.any(h.gap[h.kept] == 0):
            return _TIED._replace(
                spike=self.pull <= self.reach or self.bounded
            )
        if self.shape is None:
            q = one_age_at(h, 1.0 if self.bounded else np.inf)
            if q is not None:
                return _one_age(self.kind, float(q), self._within())
        if self.bounded:
            return Answer(True)
        if self.pull > self.reach:
            return Answer(
                False,
                "it has no upper limit as q runs off (a repair is seen "
                "through failures of an item at the same instant, and they "
                "are the likelier the older the repair leaves the item)",
                "Give each item's rows on from its last failure (and a c=1 "
                "row for the end of its observation), or make the failures "
                "of one instant one row",
            )
        if self.pull == self.reach:
            return Answer(None)
        if self.shape is not None:
            return Answer(True)
        if self.pull == 0:
            return self._no_later_failure()
        self.limit = limit_law(h)
        if self.limit is None:
            return Answer(None)
        if self._no_trend():
            # the limit is itself a member, of shape 1
            return Answer(True)
        B = self.limit.value
        margin = 1e-9 * (1 + abs(B) + N)
        with np.errstate(all="ignore"):
            at = self.p.ends(np.linspace(-3, 3, 9))[1]
            b = self.p.best_shape(at, np.full(9, 1.5), tol=1e-2)
            found = float(self.p.at(at, b).value.max())
            if found > B + margin:
                return Answer(True)
            self._tail(found)
            if self.way == "down":
                return Answer(True)
            if self.way != "up":
                return Answer(None)
            c = ceiling(self.p, self.top, B - 2 * margin, margin)
        if c.best > B + margin:
            return Answer(True)
        if c.top < self.limit.found - 0.5 * margin:
            return self._runs_off(B)
        return Answer(None)

    def _no_trend(self) -> bool:
        """Whether the best limit law has the same rate after a repair, in
        exact arithmetic: the failures' powers of ``q`` add up to what the time
        watched has of them."""
        h = self.h
        gaps = [exactly(h.exact[r]) for r in h.kept]
        powers = h.degree[h.kept].tolist()
        over = Fraction(self.pull)
        for rows, _, N in h.groups:
            own = np.arange(len(gaps))[rows].tolist()
            time = sum((gaps[r] for r in own), Fraction(0))
            over -= (
                int(N)
                * sum((gaps[r] * powers[r] for r in own), Fraction(0))
                / time
            )
        return over == 0

    def running(self, params: Array) -> bool:
        """Whether a fit is on its way to the limit, and at no peak: from
        some ``q`` on the best likelihood is proven to rise; with no failure
        after a repair, wherever the shape is not above 1."""
        if self.bounded or not params[0] > 0:
            return False
        if self.pull == 0:
            return self.name == "Weibull" and bool(params[2] <= 1)
        if not self.way:
            return bool(params[0] > 1e6)
        return self.way == "up" and bool(np.log(params[0]) >= self.top)

    def _within(self) -> str:
        return " of a group" if len(self.h.groups) > 1 else ""

    def _runs_off(self, value: float) -> Answer:
        assert self.limit is not None
        times = f"{np.exp(self.limit.c):.3g} times"
        law = f"a constant rate for each gap, {times} the first one's "
        law += "after a repair" if self.kind == "i" else "for every repair"
        return Answer(
            False,
            "it keeps rising as q runs off and the life's shape goes to 1 "
            "(whatever q and the life are, gaps of a constant rate that "
            "changes with the repairs are likelier, and that is the limit)",
            "Fit GeneralizedOneRenewal, whose gaps grow or shrink with the "
            "repairs, or ARA, whose repairs cannot make an item older",
            value - self.h.shift,
            law=law,
        )

    def _no_later_failure(self) -> Answer:
        """Kijima, with no failure after a repair."""
        h = self.h
        first = h.position == 0
        alone = Profile(
            History(
                h.gap[first],
                h.fails[first],
                np.arange(first.sum()),
                "i",
                group=h.group[first],
            )
        )
        shift = alone.h.shift
        with np.errstate(all="ignore"):
            value, highest, b = alone.best_at([-np.inf])
            # The value for b <= 1, which is not reached: a ceiling of it, and
            # what was found
            if b[0] < 1:
                bound = float(highest[0]) - shift
                found = float(value[0]) - shift
            else:
                at = alone.ends([-np.inf])[1]
                bound = float(alone.at(at, np.ones(1)).value[0]) - shift
                found = bound
            here, most, shape = self.p.best_at([-np.inf])
        margin = 1e-9 * (1 + abs(bound) + h.N)
        if shape[0] > 1 and here[0] > bound + margin:
            return Answer(True)
        if shape[0] < 1 - 1e-6 or most[0] < found - margin:
            return Answer(
                False,
                "it keeps rising as q runs off (no item failed again after "
                "a repair, and with a falling hazard that is the likelier "
                "the older the repair leaves the item)",
                "Watch the items for longer, or fit ARA, whose repairs "
                "cannot make an item older",
                bound - h.shift,
                law="that of the first gaps alone, with no failure ever after "
                "a repair",
            )
        return Answer(None)

    def value(self, q: float, shape: float) -> float:
        """The log-likelihood, with the scale at its best."""
        with np.errstate(all="ignore"):
            at = self.p.ends([np.log(q)])[1]
            value = self.p.at(at, np.array([shape])).value[0]
        return float(value) - self.h.shift

    def ceiling(self, target: float) -> tuple[float, tuple | None]:
        """What the log-likelihood is nowhere above (infinite where that is
        not shown), and the ``(q, scale, shape)`` of the best point met on the
        way, of a likelihood that is ``target`` somewhere. To be asked only
        where there is a maximum."""
        h, shift = self.h, self.h.shift
        target = target + shift
        with np.errstate(all="ignore"):
            if self.name == "Exponential" or (
                self.pull == 0 and not self.bounded
            ):
                # at q = 0 (an Exponential's anywhere: at q = 1, where two
                # failures at one instant are at no age of 0)
                log_q = 0.0 if self.name == "Exponential" else -np.inf
                value, most, b = self.p.best_at([log_q])
                top = float(most[0])
                best = (float(value[0]), log_q, float(b[0]))
            else:
                if self.shape is not None and not self.bounded:
                    self.top = self._rayleigh_top()
                elif not self.bounded and self.way != "down":
                    if self.limit is None:
                        self.limit = limit_law(h)
                    if self.limit is None:
                        return np.inf, None
                    self._tail(target)
                if not np.isfinite(self.top):
                    return np.inf, None
                c = ceiling(self.p, self.top, target, 0.9 * PROVEN_WITHIN)
                top = c.top
                if self.way == "up":
                    assert self.limit is not None
                    top = max(top, self.limit.value)
                best = c.best, c.log_q, c.shape
            point = self._point(best[1], best[2])
        return top - shift, point

    def shortfall(
        self, log_likelihood: float
    ) -> tuple[float | None, tuple | None]:
        """The most that ``log_likelihood`` can be below the maximum (``None``
        where that is not proven), and a point ``(q, scale, shape)`` that is
        better by more than is allowed, where one was met."""
        top, point = self.ceiling(log_likelihood)
        gap = top - log_likelihood
        if gap <= PROVEN_WITHIN:
            size = max(abs(log_likelihood), self.h.N)
            return not_below_rounding(max(gap, 0.0), size), None
        if point is not None:
            better = self.value(point[0], point[2])
            if better > log_likelihood + 0.1 * PROVEN_WITHIN:
                return None, point
        return None, None

    def settle(
        self, params: Array, log_likelihood: float
    ) -> tuple[float | None, Array | None]:
        """At a fit: :meth:`shortfall`, with the better point as the model's
        own parameters. On more than :data:`ROWS_AT_A_FIT` rows nothing is
        proven, and the better point is one of a grid's."""
        if self.h.f.size > ROWS_AT_A_FIT[self.kind]:
            gap, point = None, self._look(params, log_likelihood)
        else:
            gap, point = self.shortfall(log_likelihood)
        return gap, None if point is None else self._as_params(point)

    def ordinary_peak(self) -> Array | None:
        """The highest ordinary peak a fine grid of repairs meets, as the
        model's own parameters: where there is no maximum, the search can go
        past it on its way to the limit. It is a start for the search, not
        proven to be the highest."""
        if self.name == "Exponential":
            return None
        end = min(self.top, 14.0)
        # (With a shape below 1 the likelihood rises from q = 0 like q to that
        # power, and a peak can be just beside 0: at 4.5e-5, say.)
        grid = np.r_[
            -np.inf,
            np.arange(-30.0, -6.1, 0.25),
            np.arange(-6.0, end + 0.025, 0.05),
        ]
        with np.errstate(all="ignore"):
            value, _, b = self.p.best_at(grid)
        # (nothing past the ends of the grid is known: its last is no peak)
        up = np.r_[True, value[1:] > value[:-1]]
        down = np.r_[value[:-1] > value[1:], False]
        peaks = np.flatnonzero(up & down & np.isfinite(value))
        if not peaks.size:
            return None
        j = int(peaks[np.argmax(value[peaks])])
        with np.errstate(all="ignore"):
            return self._as_params(self._point(float(grid[j]), float(b[j])))

    def _as_params(self, point: tuple) -> Array:
        """``(q, scale, shape)`` as the model's own parameters."""
        q, scales, shape = point
        scale, coefficients = float(scales[0]), np.zeros(0)
        if self.names is not None:
            # (t / scale)**shape = (t / life's)**shape exp(gamma'z)
            log_k = -shape * np.log(scales)
            columns = np.column_stack([np.ones(len(scales)), self.names])
            own = finite_lstsq(columns, log_k, rcond=None)[0]
            scale, coefficients = float(np.exp(-own[0] / shape)), own[1:]
        life = [scale, shape]
        if self.name != "Weibull":
            rayleigh = self.name == "Rayleigh"
            life = [scale / 2**0.5 if rayleigh else 1.0 / scale]
        restoration = 1.0 - q if self.bounded else q
        return np.r_[restoration, life, coefficients]

    def _look(self, params: Array, log_likelihood: float) -> tuple | None:
        """A point of a grid of repairs, each with its best life, that is
        higher than the fit: the likelihood can have two peaks, and the
        search have taken the lower."""
        if self.name == "Exponential":
            return None
        grid = np.r_[-np.inf, np.linspace(-5.0, 0.0, 11)]
        if not self.bounded:
            grid = np.r_[grid, np.linspace(0.5, 5.0, 8)]
        guess = float(params[2]) if self.name == "Weibull" else 2.0
        with np.errstate(all="ignore"):
            at = self.p.ends(grid)[1]
            b = self.p.best_shape(at, np.full(grid.size, guess), tol=1e-2)
            value = self.p.at(at, b).value - self.h.shift
            j = int(np.nanargmax(value))
            if not value[j] > log_likelihood + PROVEN_WITHIN:
                return None
            return self._point(float(grid[j]), float(b[j]))

    def _rayleigh_top(self) -> float:
        """A log of ``q`` from which on a Rayleigh's likelihood falls (Theorem
        15 of ``docs/proofs/repair.rst``)."""
        h = self.h
        k = h.kept
        d = h.degree[k].astype(float)
        X = h.gap[k]
        place = np.maximum(h.degree[k], 1)
        log_a = np.where(d > 0, h.log_before[k - place + 1], 0.0)
        for top in _TOPS:
            _, at = self.p.ends([top])
            grown = np.where(d > 0, at.top[0] - d * top - log_a, 0.0)
            # (over the largest, as these outrun what a number can hold)
            size = float((log_a + d * top).max())
            mass = np.where(
                d > 0,
                X * np.exp(log_a + d * top - size),
                X * X / 2 * np.exp(-size),
            )
            most = mass * np.exp(grown)
            total = 0.0
            for rows, _, N in h.groups:
                own, low, high = d[rows], mass[rows], most[rows]
                # an age is this near what it tends to, at least
                near = float(np.exp(-grown[rows][X[rows] > 0].max()))
                # the mean of d with the least weight on the high ones
                total += (
                    near
                    * N
                    * min(
                        float(own @ w) / float(w.sum())
                        for w in (
                            np.where(own > cut, low, high)
                            for cut in np.r_[-1.0, np.unique(own)]
                        )
                    )
                )
            if self.pull - total < -1e-9 * h.N:
                return top
        return float("inf")

    def _point(self, log_q: float, shape: float) -> tuple:
        """``(q, scale, shape)``: a scale for each group with a failure."""
        at = self.p.ends([log_q])[1]
        b = np.array([[shape]])
        # the integral of t**(b - 1), and so the best scale
        logs = _log_mass(at, b, np.zeros((1, 1)))[0]
        scales = []
        for rows, _, N in self.h.groups:
            size = logs[rows].max()
            total = np.log(np.exp(logs[rows] - size).sum()) + size
            total += np.log(shape / N)
            scales.append(np.exp(total / shape) * self.h.unit)
        return float(np.exp(log_q)), np.array(scales), shape


class OtherLife:
    """The likelihood of a life that nothing shows a maximum of, without
    covariates: when it is proven to have none (Theorems 16 and 17 of
    ``docs/proofs/repair.rst``)."""

    def __init__(self, data: Any, dist: Any, kind: str, m: float) -> None:
        gap = np.asarray(data.get_interarrival_times(), dtype=float)
        failed = np.asarray(data.c) == 0
        self.kind, self.name, self.dist = kind, life_of(dist), dist
        #: In the data's units (``h`` has its own)
        self.gap, self.place = gap, event_positions(data.i)
        self.h = History(
            gap, failed, data.i, kind, m, _exact_gaps(data.x, data.i)
        )

    def has_maximum(self) -> Answer:
        """``False`` where that is proven, else ``None``."""
        h = self.h
        if np.any(h.gap[h.kept] == 0):
            return Answer(None)
        if self.name in _GATHERS:
            q = one_age_at(h, 1.0 if self.kind == "ara" else np.inf)
            if q is not None:
                return _one_age(self.kind, float(q), "")
        if self._old_as_new():
            return Answer(
                False,
                "it has no upper limit as the life concentrates on the first "
                "time between failures and q runs off (the hazard of this "
                "life falls with age in the end, so that a very old item can "
                "have any rate of failure)",
                "Fit ARA, whose repairs cannot make an item older, or a "
                "Weibull life",
                spike=True,
            )
        if self._older_is_likelier():
            return Answer(
                False,
                "it keeps rising as q runs off (no item failed again after a "
                "repair, and the hazard of this life falls to 0 with age, so "
                "that this is the likelier the older the repair leaves the "
                "item)",
                "Watch the items for longer, or fit ARA, whose repairs "
                "cannot make an item older",
                spike=True,
            )
        return Answer(None)

    def _older_is_likelier(self) -> bool:
        """The condition of Theorem 17 (b)."""
        falls = self.name in ("LogNormal", "LogLogistic")
        if not falls or self.kind == "ara":
            return False
        later = self.h.position > 0
        return bool(
            not np.any(self.h.fails[later]) and np.any(self.h.gap[later] > 0)
        )

    def _old_as_new(self) -> bool:
        """The condition of Theorem 17 (a)."""
        gain = {"LogNormal": 0.5, "LogLogistic": 1.0}.get(self.name)
        if gain is None or self.kind == "ara":
            return False
        h = self.h
        first = np.flatnonzero(h.position == 0).tolist()
        ages = {exactly(h.exact[r]) for r in first if h.fails[r]}
        if len(ages) != 1:
            return False
        age = ages.pop()
        if any(exactly(h.exact[r]) > age for r in first):
            return False
        later = h.fails & (h.position > 0)
        # (0 for Kijima I, whose ages are all of one power of q)
        lost = float((h.degree[later] - 1).sum())
        return gain * sum(h.fails[r] for r in first) > lost

    def running(self, params: Array) -> bool:
        """Whether a fit is on the way of Theorem 17, or far out."""
        if self.kind == "ara":
            return False
        if params[0] > 1e6:
            return True
        if not self._older_is_likelier():
            return False
        # The likelihood changes with q only through the hazard at the two
        # ends of each gap after a repair: no peak where it falls over all
        later = np.flatnonzero((self.place > 0) & (self.gap > 0))
        begins = float(params[0]) * self.gap[later - 1]
        ends = begins + self.gap[later]
        with np.errstate(all="ignore"):
            falls = self.dist.hf(ends, *params[1:]) < self.dist.hf(
                begins, *params[1:]
            )
        return bool(np.all(falls & (begins > 0)))

    def settle(self, params: Array, log_likelihood: float) -> tuple:
        """No ceiling is known."""
        return None, None


def _exact_gaps(x: npt.ArrayLike, item: npt.ArrayLike) -> list:
    """The gaps of each item's ages as they were written, in fractions."""
    ages = [exactly(v) for v in np.asarray(x, dtype=float).tolist()]
    items = np.asarray(item).tolist()
    return [
        age - (ages[r - 1] if r and items[r] == items[r - 1] else 0)
        for r, age in enumerate(ages)
    ]


def groups_of(Z: Array) -> tuple[Array, Array] | None:
    """Each row's group and the groups' covariates, where the covariates
    ``Z`` only name groups: there are as many as coefficients and a constant,
    so that any scales of the groups are some coefficients'. ``None`` where
    they do more."""
    names, group = np.unique(Z, axis=0, return_inverse=True)
    if len(names) != Z.shape[1] + 1:
        return None
    columns = np.column_stack([np.ones(len(names)), names])
    if (
        finite_svd(columns, compute_uv=False)[-1]
        < 1e-9 * np.abs(columns).max()
    ):
        return None
    return group.ravel(), names


def repair_problem(
    data: Any, dist: Any, ages: tuple, Z: Array | None = None
) -> RepairProblem | OtherLife | None:
    """The problem of a fit of the life ``dist`` to ``data`` with the ages
    ``(kind, m)`` and the covariates ``Z``, which only name groups; ``None``
    where nothing is known of it."""
    if life_of(dist) not in _SHAPES:
        plain = Z is None or Z.shape[1] == 0
        return OtherLife(data, dist, *ages) if plain else None
    if Z is None or Z.shape[1] == 0:
        return RepairProblem(data, dist, *ages)
    groups = groups_of(Z)
    if groups is None:
        return None
    group, names = groups
    problem = RepairProblem(data, dist, ages[0], ages[1], group)
    # (one without a failure has no best scale: refused before)
    if len(problem.h.groups) < len(names):
        return None
    problem.names = names
    return problem


def check_fit(model: Any) -> tuple[Answer, float | None, tuple | None]:
    """What is proven of the fitted ``model`` (``GeneralizedRenewal`` or
    ``ARA``), whatever the size of its data: whether there is a maximum, and
    :meth:`RepairProblem.shortfall`'s gap or better point, ``(q, scale,
    shape)`` with ``q``
    the ``1 - rho`` of ARA. A fit does this by itself for at most
    :data:`ROWS_AT_A_FIT` rows."""
    data, Z = model._neg_ll.args[0], None
    if getattr(model, "coeffs", None) is not None:
        Z = np.asarray(data.Z, dtype=float)[:, ~np.isnan(model.coeffs)]
    if getattr(model, "kijima_type", None) is not None:
        ages: Any = (model.kijima_type, 1.0)
    else:
        ages = ("ara", float(model.m))
    problem = repair_problem(data, model.model.dist, ages, Z)
    if problem is None:
        if Z is not None and Z.shape[1] == 1:
            return _by_boxes(model, data, Z[:, 0], ages)
        return Answer(None), None, None
    answer = problem.has_maximum()
    if answer.exists is not True or isinstance(problem, OtherLife):
        return answer, None, None
    return answer, *problem.shortfall(float(model.log_likelihood))


def _by_boxes(model: Any, data: Any, z: Array, ages: tuple) -> tuple:
    """:func:`check_fit` with one covariate that does more than name groups
    (:mod:`~surpyval.recurrent.renewal._repair_boxes`)."""
    from surpyval.recurrent.renewal import _repair_boxes

    unknown = Answer(None), None, None
    if life_of(model.model.dist) != "Weibull":
        return unknown
    kind, m = ages
    h = History(
        np.asarray(data.get_interarrival_times(), dtype=float),
        np.asarray(data.c) == 0,
        data.i,
        kind,
        m,
        group=np.unique(z, return_inverse=True)[1],
    )
    z = z - z.mean()
    size = float(np.abs(z).max())
    q = float(model.restoration)
    coefficient = float(model.coeffs[~np.isnan(model.coeffs)][0])
    shape = float(model.model.params[1])
    gap, point = _repair_boxes.prove(
        h,
        z / size,
        1.0 - q if kind == "ara" else q,
        shape,
        coefficient * size,
        float(model.log_likelihood) + h.shift,
    )
    if gap is not None:
        return Answer(True), gap, None
    if point is None:
        return unknown
    return Answer(None), None, (point[0], np.nan, float(np.exp(point[1])))


class EndsOfRepair:
    """What a fit with covariates that do more than name groups is held
    against: the best law at each end of the repair, ``q = 0`` and ``q = 1``.
    These are proportional hazards regressions, of the gaps and of the ages,
    with a proof of their own, and either can be the higher of two peaks."""

    def __init__(self, data: Any, dist: Any, ages: tuple, Z: Array) -> None:
        self.data, self.dist, self.Z = data, dist, Z
        self.bounded = ages[0] == "ara"

    def has_maximum(self) -> Answer:
        """``False`` for a Weibull life where an item failed twice at one
        instant, and else not known."""
        gap = np.asarray(self.data.get_interarrival_times(), dtype=float)
        tied = np.any((np.asarray(self.data.c) == 0) & (gap == 0))
        weibull = life_of(self.dist) == "Weibull"
        return _TIED if tied and weibull else Answer(None)

    def running(self, params: Array) -> bool:
        """Whether a fit is on its way to no peak."""
        return not self.bounded and bool(params[0] > 1e6)

    def higher(self, params: Array, neg_ll: Any) -> Array | None:
        """The parameters at an end that are better than the fit's."""
        from surpyval.recurrent import CrowAMSAA
        from surpyval.recurrent.renewal._g1_proof import G1Problem
        from surpyval.utils.intensity_proof import prove_intensity

        data = self.data
        failed = np.asarray(data.c) == 0
        gap = np.asarray(data.get_interarrival_times(), dtype=float)
        if np.any(failed & (gap == 0)):
            return None
        renewal = G1Problem(gap, 0 * gap, failed, self.dist, self.Z, False)
        found = []
        with np.errstate(all="ignore"):
            _, moved = renewal.settle(params[1:], 0.0)
            if moved is not None:
                found.append(np.r_[1.0 if self.bounded else 0.0, moved])
            minimal = prove_intensity(CrowAMSAA, data, params[1:], self.Z)
            if minimal is not None and minimal[1] is not None:
                end = 0.0 if self.bounded else 1.0
                found.append(np.r_[end, minimal[0]])
            value = float(neg_ll(params)) - PROVEN_WITHIN
            found = [at for at in found if float(neg_ll(at)) < value]
        return min(found, key=neg_ll) if found else None
