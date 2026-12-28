"""The likelihood-ratio bounds of an additive hazards model whose hazard is
linear in its parameters but for one, the baseline's shape.

A Weibull's hazard, and a Gompertz's, is a multiple of a known function of time
once its shape is held, so the likelihood region at each shape, a slice, is
convex and the extreme of a function over it is found as on a baseline of one
parameter (``_linear_region``). What is left is a search along a line.

The region can be in pieces. The bounds are read from the piece that holds the
estimate: the unbroken range of shapes about it at which some values of the
other parameters are inside the region, up to the first shape on each side at
which none are. The slices over that range make one connected set, so what a
function takes over it is unbroken too, and its bounds are the least and the
greatest of the slices' own.

The range can have no end. A shape that runs off leaves the baseline's hazard
0 but at one time: at 0, as a Weibull's shape falls to 0 or a Gompertz's
towards minus infinity, or at the last time a unit is known to have been
alive, as either grows. Both limits are linear in what is left, and a bound
there is the function's limit (:meth:`ShapeRegion._limit`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq, linprog, minimize_scalar

from .._prediction import baseline_kind
from ._linear_region import (
    Baseline,
    Edge,
    LinearRegion,
    _NotFound,
    concave,
    finite,
)
from ._ridge import _feasible, _signs

#: The most that the room above the region's least log-likelihood changes from
#: one slice to the next, as a share of the most there can be, where the range
#: of shapes is walked; and the step below which a jump is taken for one.
_CHANGE = 0.2
_SMALL = 1e-7
#: The points that the edge of each slice is climbed from.
_POINTS = 7
#: Logs of a share of the baseline's hazard past which nothing is left of it.
_NOTHING = 40.0
#: What stands for an infinite hazard, or cumulative hazard, and what is taken
#: for one.
_HUGE = 1e100
_AT_T = 1e90
_INFINITE = 1e80


@dataclass(frozen=True)
class Shapes:
    """A family of baselines ``w g(t)`` whose ``g`` depends on a shape, the
    ``at``-th of its two parameters."""

    at: int
    #: The shape as a place on a line without ends (in units of time ``T``),
    #: and back
    place: Callable[[float, float], float]
    shape: Callable[[float, float], float]
    #: The baseline at a shape, in units of time ``T``
    baseline: Callable[[float, float], Baseline]
    #: The place past which the baseline's share before ``T``, at a time ``T``
    #: is ``ratio`` times, is ``exp(-_NOTHING)``; and the place below which
    #: it is all spent at the first of the times ``first`` to ``T``
    late: Callable[[float], float]
    early: Callable[[float, float], float]
    #: The other parameter at each end, from ``w``: as the shape runs down,
    #: and up (``T`` the time where the baseline is left)
    at_first: Callable[[float], float]
    at_last: Callable[[float, float], float]
    rises: bool
    #: The shape at which the baseline's hazard is constant
    constant: float
    #: The longest step from a place that the baseline is much the same over
    stride: Callable[[float], float]


def _weibull(beta: float, T: float) -> Baseline:
    def G(t: npt.NDArray) -> npt.NDArray:
        with np.errstate(over="ignore"):
            return np.minimum((np.asarray(t, dtype=float) / T) ** beta, _HUGE)

    def g(t: npt.NDArray) -> npt.NDArray:
        with np.errstate(over="ignore", divide="ignore"):
            share = (np.asarray(t, dtype=float) / T) ** (beta - 1.0)
            return np.where(share < _HUGE, beta / T * share, share)

    def alpha_of(w: float) -> float:
        if not w > 0:
            return np.inf
        with np.errstate(over="ignore"):
            return float(T * np.exp(-np.log(w) / beta))

    return Baseline(
        g,
        G,
        lambda alpha: float((T / alpha) ** beta),
        alpha_of,
        False,
        lambda w: (alpha_of(w), alpha_of(w) / beta),
    )


def _gompertz(shape: float, T: float) -> Baseline:
    size = abs(shape) + 1.0 / T
    last = T if shape > 0 else 0.0

    def g(t: npt.NDArray) -> npt.NDArray:
        t = np.asarray(t, dtype=float)
        if shape == 0:
            return np.full_like(t, size)
        with np.errstate(over="ignore"):
            return size * np.exp(shape * (t - last))

    def G(t: npt.NDArray) -> npt.NDArray:
        t = np.asarray(t, dtype=float)
        if shape == 0:
            return size * t
        with np.errstate(over="ignore"):
            # (from the larger of the two exponentials)
            top = np.exp(shape * (t - last)) if shape > 0 else np.ones_like(t)
            share = -np.expm1(-abs(shape) * t) / abs(shape)
            return np.minimum(size * top * share, _HUGE)

    def rise(w: float) -> tuple[float, float]:
        if not w > 0:
            return np.inf, 1.0 / shape
        return T + float(np.log1p(shape / (w * size))) / shape, 1.0 / shape

    return Baseline(
        g,
        G,
        lambda rate: float(rate * np.exp(shape * last) / size),
        lambda w: w * size * float(np.exp(-shape * last)),
        True,
        rise if shape > 0 else None,
    )


SHAPES = {
    "Weibull": Shapes(
        1,
        lambda beta, T: float(np.log(beta)),
        lambda u, T: float(np.exp(u)),
        _weibull,
        lambda ratio: float(np.log(_NOTHING / np.log(ratio))),
        lambda first, T: float(np.log(1e-5 / (1.0 + np.log(T / first)))),
        lambda w: np.inf if w < 1 else 0.0,
        lambda w, T: T if w > 0 else np.inf,
        False,
        1.0,
        lambda u: 0.5,
    ),
    "Gompertz": Shapes(
        0,
        lambda shape, T: float(shape * T),
        lambda u, T: float(u / T),
        _gompertz,
        lambda ratio: float(_NOTHING / (1.0 - 1.0 / ratio)),
        lambda first, T: float(-_NOTHING * T / first),
        lambda w: np.inf if w > 0 else 0.0,
        lambda w, T: 0.0,
        True,
        0.0,
        lambda u: max(1.0, 0.25 * abs(u)),
    ),
}


def shape_region(search: Any) -> ShapeRegion | None:
    """The :class:`ShapeRegion` of a regression model's likelihood-ratio
    ``search``, or ``None`` where its hazard is not linear in the parameters
    at a held shape, or its likelihood is not concave there."""
    if not search.fitted._is_additive():
        return None
    family = SHAPES.get(baseline_kind(search.dist))
    if family is None or not concave(search.surv_data):
        return None
    region = ShapeRegion(search, family)
    return region if region.usable else None


@dataclass
class _Range:
    """The slices over the range of shapes, in order, from their places, and
    what the function's limits are read from where the range has no end (a
    ``None`` for a limit that is not known)."""

    places: list[float]
    slices: list[Any]
    limits: list[Any]
    ends: tuple[float, float]
    #: The place of the shape at which the hazard is constant
    constant: float = np.nan

    def about_tops(self, values: list[float]) -> list[list[int]]:
        """The slices beside each of the highest two that are at least as high
        as those beside them, by ``values`` of each, itself between them. A
        function can jump at the constant hazard's shape and hide a top next
        to it: with that slice among the others, and without."""
        out: list[list[int]] = []
        every = list(range(len(values)))
        for some in (
            every,
            [k for k in every if self.places[k] != self.constant],
        ):
            for near in _peaks([values[k] for k in some]):
                beside = some[max(near - 1, 0) : near + 2]
                if beside not in out:
                    out.append(beside)
        return out


class ShapeRegion:
    """The piece of the likelihood region of ``search`` that holds the
    estimate, over the shape, the baseline's ``w`` and the coefficients."""

    def __init__(self, search: Any, family: Shapes) -> None:
        self.search, self.family = search, family
        data = search.surv_data
        #: What each slice is a likelihood of: the fitter and its data
        self.fit = search.fitted.model, data
        params = np.array(search.params, dtype=float)
        self.coefs, self.other = params[2:], float(params[1 - family.at])
        free = {int(j) for j in search._free()}
        self.free = np.array(
            [0] * (1 - family.at in free)
            + [j - 1 for j in sorted(free) if j >= 2],
            dtype=int,
        )
        self.moves = family.at in free
        # The last time a unit is known to have been alive, and the times
        # before and after it that the data hold
        first = np.asarray(data.x_il, dtype=float)
        alive = np.concatenate([data.x_o, data.x_r, first[np.isfinite(first)]])
        times = [
            np.asarray(x, dtype=float)
            for x, _, _ in search.fitted.model._observed_points(data)
        ]
        self._slices: dict[float, LinearRegion | None] = {}
        self._outside: set[float] = set()
        self._ranges: dict[float, _Range] = {}
        self.usable = bool(alive.size) and float(np.max(alive)) > 0
        if not self.usable:
            return
        self.T = T = float(np.max(alive))
        every = np.unique(np.concatenate(times))
        every = every[every > 0]
        self.last_seen = float(every[-1])
        apart = np.concatenate([T / every[every < T], every[every > T] / T])
        self.here = family.place(float(params[family.at]), T)
        most = family.late(float(np.min(apart))) if apart.size else 1.0
        least = family.early(float(every[0]), T)
        self.caps = min(least, self.here - 1.0), max(most, self.here + 1.0)
        at_fit = self._at(self.here)
        at_fit.estimate[0] = at_fit.baseline.weight(self.other)
        self.top = at_fit.log_likelihood(at_fit.estimate[at_fit.free])[0]
        self.usable = np.isfinite(self.top) and (
            self.slice(self.here) is not None
        )

    # -- the slices --------------------------------------------------------

    def _at(self, place: float) -> LinearRegion:
        """The likelihood at the shape there, its estimate not settled."""
        baseline = self.family.baseline(
            self.family.shape(place, self.T), self.T
        )
        w = 0.0 if 0 in self.free else baseline.weight(self.other)
        region = LinearRegion(
            *self.fit, baseline, np.r_[w, self.coefs], self.free
        )
        region.shape = self.family.at, self.family.shape(place, self.T)
        return region

    def slice(self, place: float) -> LinearRegion | None:
        """The slice of the region at the shape there, its estimate the
        greatest likelihood at that shape; ``None`` where it was not
        found."""
        if place not in self._slices:
            region = self._at(place)
            self._slices[place] = self._settled(region)
            if region.start is None and region.free.size:
                self._outside.add(place)
        return self._slices[place]

    @property
    def about(self) -> LinearRegion:
        """The slice at the estimate's shape."""
        found = self.slice(self.here)
        assert found is not None
        return found

    def _settled(self, region: Any) -> Any:
        region.top = self.top
        if region.free.size:
            return region if region.settle(quick=True) else None
        inside = np.all(region.limits[1] >= 0)
        return region if inside else None

    def _drop(self, place: float, crit: float) -> float:
        """How far the greatest log-likelihood at the shape there is above
        the least of the region: ``-inf`` where no parameters are inside the
        support, and ``nan`` where it was not found."""
        found = self.slice(place)
        if found is None:
            return -np.inf if place in self._outside else np.nan
        return found.drop(crit)

    # -- the range of shapes -----------------------------------------------

    def _range(self, crit: float) -> _Range:
        if crit not in self._ranges:
            self._ranges[crit] = self._walk(crit)
        return self._ranges[crit]

    def _walk(self, crit: float) -> _Range:
        """The range of shapes about the estimate's at the critical value
        ``crit``."""
        places, ends = [self.here], [self.here, self.here]
        limits: list[Any] = []
        for side, way in ((0, -1.0), (1, 1.0)):
            if not self.moves or not crit > 0:
                break
            found = [self.here]
            try:
                end = self._end(way, self.caps[side], crit, found)
            except _NotFound:
                # (nothing is known of what is past those met)
                ends[side] = np.nan
                limits.append(None)
                places += found[1:]
                continue
            if end is None:
                limit = self._known(self._limit(way), found[-1], crit)
                if limit is not None and limit.drop(crit) < 0:
                    # (it ends past the cap, where there is next to nothing
                    # left between the two)
                    end = self.caps[side]
                else:
                    ends[side] = np.nan if limit is None else way * np.inf
                    limits.append(limit)
            if end is not None:
                ends[side] = end
                found.append(end)
            places += found[1:]
        # (about a constant hazard a mean can have a peak of its own: whether
        # the hazard's least is at the start or the end changes there)
        constant = self.family.place(self.family.constant, self.T)
        places = sorted(set(places))
        if places[0] < constant < places[-1] and constant not in places:
            places = sorted([*places, constant])
        shape = self.family.shape
        slices = [self.slice(place) for place in places]
        least = 0.0 if self.family.at else -np.inf
        low, high = (
            shape(u, self.T) if np.isfinite(u) else none if np.isinf(u) else u
            for u, none in zip(ends, (least, np.inf))
        )
        return _Range(places, slices, limits, (low, high), constant)

    def _known(
        self, limit: LinearRegion | None, last: float, crit: float
    ) -> LinearRegion | None:
        """``limit``, or ``None`` where the slices do not lead to it: where the
        greatest likelihood at the place ``last``, next to it, is not its own.
        It has coefficients that are finite, and they can run off with the
        shape: those of a group that never failed and outlived every other, at
        one age, cancel whatever hazard the baseline has by then."""
        if limit is None or isinstance(limit, _Ridge):
            return limit
        units = float(np.sum(self.search.surv_data.n))
        apart = abs(limit.drop(crit) - self._drop(last, crit))
        return limit if apart <= 1e-6 + 1e-4 * units else None

    def _end(
        self, way: float, cap: float, crit: float, found: list[float]
    ) -> float | None:
        """The first place on the side ``way`` where the region has no slice,
        the places of those met before it added to ``found``; ``None`` where
        there is none as far as ``cap``."""

        def room_at(place: float) -> float:
            return self._drop(place, crit)

        def crossing(inside: float, outside: float) -> float:
            if not np.isfinite(room_at(outside)):
                return inside
            ends = sorted((inside, outside))
            return float(brentq(room_at, *ends, xtol=1e-12, rtol=1e-14))

        place, room = self.here, room_at(self.here)
        most, step = _CHANGE * max(room, 0.5 * crit), 0.05
        seen = [(place, room)]
        while way * (cap - place) > 0:
            step = min(step, self.family.stride(place))
            then = place + way * min(step, way * (cap - place))
            middle = 0.5 * (place + then)
            between, left = room_at(middle), room_at(then)
            near = abs(left - room) <= most
            near = near and abs(between - 0.5 * (room + left)) <= 0.5 * most
            if not near and step > _SMALL:
                step /= 2
                continue
            if np.isnan(left) or np.isnan(between):
                raise _NotFound
            for at in ((middle, between), (then, left)):
                seen.append(at)
                if at[1] < 0:
                    return crossing(seen[-2][0], at[0])
                low = self._lowest(seen[-3:], crit)
                if low is not None:
                    # (it was below the level between two of them)
                    end = crossing(seen[-3][0], low)
                    found[:] = [u for u in found if way * (end - u) > 0]
                    return end
            if abs(left - room) < 0.4 * most:
                step *= 1.6
            place, room = then, left
            found.append(place)
        return None

    def _lowest(
        self, three: list[tuple[float, float]], crit: float
    ) -> float | None:
        """Where the room above the region's least log-likelihood is below 0
        about the middle one of three places, given with their own, which is
        the lowest of them; ``None`` where it is not, or another is."""
        if len(three) < 3 or not three[1][1] <= min(three[0][1], three[2][1]):
            return None
        ends = sorted((three[0][0], three[2][0]))
        res = minimize_scalar(
            lambda place: finite(self._drop(place, crit)),
            bounds=ends,
            method="bounded",
            options={"xatol": 1e-4 * (ends[1] - ends[0])},
        )
        return float(res.x) if res.fun < 0 else None

    def _limit(self, way: float) -> Any:
        """What the region tends to as the shape runs off on the side
        ``way``, or ``None`` where that is not known."""
        if 0 not in self.free:
            return None
        family, T = self.family, self.T
        estimate = np.r_[0.0, self.coefs]
        if way < 0:
            # All of the baseline is spent at the start
            start = Baseline(
                lambda t: np.where(np.asarray(t) > 0, 0.0, np.inf),
                lambda t: np.where(np.asarray(t) > 0, 1.0, 0.0),
                lambda _: 0.0,
                family.at_first,
                family.rises,
            )
            return self._settled(
                LinearRegion(*self.fit, start, estimate, self.free)
            )
        g, G = _spent_at(T)
        if T in np.asarray(self.search.surv_data.x_o, dtype=float):
            here = family.at_last(1.0, T)
            return _Ridge(
                self, Baseline(g, G, lambda _: 0.0, lambda _: here, True)
            )
        last = Baseline(
            g, G, lambda _: 0.0, lambda w: family.at_last(w, T), family.rises
        )
        found = self._settled(_Last(*self.fit, last, estimate, self.free))
        if found is None:
            return None
        found.last = T
        if self.last_seen <= T:
            none = Baseline(
                np.zeros_like,
                np.zeros_like,
                lambda _: 0.0,
                lambda _: 0.0,
                True,
            )
            free = self.free[self.free > 0]
            found.without = self._settled(
                LinearRegion(*self.fit, none, estimate, free)
            )
            if found.without is None:
                # (not found, or there is none: no coefficients give every
                # failure a hazard, and take none below 0)
                data = self.search.surv_data
                positive, signed = _signs(data, np.inf)
                found.needed = (
                    _feasible(positive, signed, self.coefs, list(free - 1))
                    is None
                )
        return found

    # -- the greatest value over the range ---------------------------------

    def _greatest(
        self, value: Callable[[Any], float], crit: float
    ) -> tuple[float, Any]:
        """The greatest ``value(slice)`` over the range of shapes, its limits
        included, and the slice that has it; ``nan`` where it is not
        found."""
        over = self._range(crit)
        ends = [
            np.nan if limit is None else value(limit) for limit in over.limits
        ]
        found = [
            np.nan if part is None else value(part) for part in over.slices
        ]
        every, parts = found + ends, over.slices + over.limits
        if np.inf in every:
            return np.inf, parts[every.index(np.inf)]
        if np.any(np.isnan(every)):
            return np.nan, None
        best = int(np.argmax(every))
        top, part = every[best], parts[best]
        for beside in over.about_tops(found):
            then, place = self._look_about(value, beside, over)
            if np.isnan(then):
                return np.nan, None
            if then > top:
                top, part = then, self.slice(place)
        return top, part

    def _look_about(
        self, value: Callable[[Any], float], beside: list[int], over: _Range
    ) -> tuple[float, float]:
        """The greatest ``value(slice)`` between the first and the last of the
        shapes ``beside`` one of the range, and its place; ``nan`` where one is
        not found."""
        lo, hi = over.places[beside[0]], over.places[beside[-1]]
        if not hi > lo:
            return -np.inf, lo
        tried: dict[float, float] = {}

        def below(place: float) -> float:
            region = self.slice(place)
            tried[place] = np.nan if region is None else value(region)
            return finite(-tried[place])

        minimize_scalar(
            below,
            bounds=(lo, hi),
            method="bounded",
            options={"xatol": 1e-5 * (hi - lo)},
        )
        if np.any(np.isnan(list(tried.values()))):
            return np.nan, lo
        place = max(tried, key=lambda u: tried[u])
        return tried[place], place

    def _ends(
        self,
        ends_of: Callable[[Any, tuple[bool, bool]], tuple[float, float]],
        crit: float,
        want: tuple[bool, bool],
    ) -> tuple[float, float]:
        """The least and the greatest over the range of shapes of a function
        with ``ends_of(slice, want)`` over each slice."""
        low = high = np.nan
        if want[0]:
            low = (
                0.0
                - self._greatest(
                    lambda part: -ends_of(part, (True, False))[0], crit
                )[0]
            )
        if want[1]:
            high = self._greatest(
                lambda part: ends_of(part, (False, True))[1], crit
            )[0]
        return low, high

    # -- the bounds, as LinearRegion has them -------------------------------

    def hazard(
        self, t: float, row: npt.NDArray, crit: float, want: tuple[bool, bool]
    ) -> tuple[float, float]:
        return self._ends(
            lambda part, want: part.hazard(t, row, crit, want), crit, want
        )

    def cumulative(
        self, t: float, row: npt.NDArray, crit: float, want: tuple[bool, bool]
    ) -> tuple[float, float]:
        return self._ends(
            lambda part, want: part.cumulative(t, row, crit, want), crit, want
        )

    def window(
        self,
        x: float,
        given: float,
        row: npt.NDArray,
        crit: float,
        want: tuple[bool, bool],
    ) -> tuple[float, float]:
        return self._ends(
            lambda part, want: part.window(x, given, row, crit, want),
            crit,
            want,
        )

    def parameter(self, idx: int, crit: float, way: float) -> float:
        """The end of the ``idx``-th parameter of the model on the side
        ``way`` (-1 or 1)."""
        if idx == self.family.at:
            return self._range(crit).ends[way > 0]
        own = 0 if idx < 2 else idx - 1
        top, _ = self._greatest(
            lambda part: way * part.parameter(own, crit, way), crit
        )
        return way * top + 0.0

    def along(
        self,
        reads: Callable[[LinearRegion], npt.NDArray | None],
        i: int,
        crit: float,
        want: tuple[bool, bool],
    ) -> tuple[float, float]:
        """The least and the greatest of the ``i``-th of some functions of
        which ``reads(slice)`` has what each reads of its parameters."""

        def ends_of(part: Any, want: tuple[bool, bool]) -> tuple:
            rows = reads(part)
            if rows is None:
                return np.nan, np.nan
            return part.ends(rows[i], crit, want)

        return self._ends(ends_of, crit, want)

    def density(
        self, t: float, row: npt.NDArray, crit: float, want: tuple[bool, bool]
    ) -> tuple[float, float]:
        """The least and the greatest density over the region at the time and
        the covariate row, of the parameters with neither the hazard nor the
        cumulative hazard negative there."""
        low = high = np.nan
        if want[0]:
            low = 0.0 - self._climbed(
                lambda part: part.low_density(t, row, crit),
                lambda part: -part.density(t, row, crit, (True, False))[0],
                crit,
            )
        if want[1]:
            high = self._greatest(
                lambda part: part.density(t, row, crit, (False, True))[1], crit
            )[0]
        return low, high

    def mean(
        self,
        row: npt.NDArray,
        crit: float,
        want: tuple[bool, bool],
        until: float = np.inf,
    ) -> tuple[float, float]:
        """The least and the greatest mean life over the region at the
        covariate row, or the mean restricted to ``until``, of the parameters
        whose hazard is negative at no time up to it there."""
        low = high = np.nan
        if want[0]:
            low = (
                0.0
                - self._greatest(
                    lambda part: -part.mean(row, crit, (True, False), until)[
                        0
                    ],
                    crit,
                )[0]
            )
        if want[1]:

            def highest(part: Any) -> float:
                return part.mean(row, crit, (False, True), until)[1]

            high = self._climbed(
                lambda part: part.high_mean(row, crit, until), highest, crit
            )
            lo, hi = self._range(crit).ends
            if lo < self.family.constant < hi and high < np.inf:
                # At that shape alone the covariates can take from a hazard
                # that is 0 nowhere else, and leave a mean
                place = self.family.place(self.family.constant, self.T)
                part = self.slice(place)
                high = np.maximum(
                    high, np.nan if part is None else highest(part)
                )
        return low, float(high)

    def _climbed(
        self,
        edge_of: Callable[[LinearRegion], Edge],
        whole: Callable[[Any], float],
        crit: float,
    ) -> float:
        """The greatest over the range of shapes of a function that is
        greatest on an edge of each slice, ``edge_of(slice)``: that edge is
        climbed from a few points of its own at each shape of the range, and,
        between the shapes beside the best, from the tops found at them.
        ``whole(limit)`` is a limit's own."""
        over = self._range(crit)
        ends = [
            np.nan if limit is None else whole(limit) for limit in over.limits
        ]
        if np.inf in ends:
            return np.inf
        if not over.places or None in over.slices:
            return np.nan
        tops = []
        for part in over.slices:
            edge = edge_of(part)
            tops.append(edge.tops(edge.sweep(_POINTS), 2))
        found = [float(np.max([at[0] for at in each])) for each in tops]
        best = float(np.max([*found, *ends]))
        if not np.isfinite(best):
            return best
        for beside in over.about_tops(found):
            starts = [turn for k in beside for _, turn in tops[k]]

            def value(part: Any, starts: list = starts) -> float:
                edge = edge_of(part)
                each = edge.tops([edge.at(turn) for turn in starts], 3)
                return float(np.max([at[0] for at in each]))

            then, place = self._look_about(value, beside, over)
            part = self.slice(place)
            if part is None:
                return np.nan
            best = float(np.max([best, then, edge_of(part).greatest()]))
        return best

    def time(
        self,
        H: float,
        row: npt.NDArray,
        t_hat: float,
        crit: float,
        want: tuple[bool, bool],
    ) -> tuple[float, float]:
        """The least and the greatest time over the region at which the
        cumulative hazard at the covariate row reaches ``H``."""
        if H == 0:
            return 0.0, 0.0
        return (
            self._reached(H, row, t_hat, crit, 1) if want[0] else np.nan,
            self._reached(H, row, t_hat, crit, 0) if want[1] else np.nan,
        )

    def _reached(
        self, H: float, row: npt.NDArray, t: float, crit: float, side: int
    ) -> float:
        """Where the least (``side`` 0) or the greatest (1) cumulative hazard
        of the region reaches ``H``: from the time at which it does in one
        slice, the slice that is furthest from it then, until none is past
        it."""
        sign = 1.0 if side == 0 else -1.0
        want = (side == 0, side == 1)
        for _ in range(50):

            def short_of(part: Any, t: float = t) -> float:
                return sign * (H - part.cumulative(t, row, crit, want)[side])

            short, part = self._greatest(short_of, crit)
            if np.isnan(short) or part is None:
                return np.nan
            if short <= 0:
                return t
            then = part.time(H, row, t, crit, want[::-1])[1 - side]
            if np.isnan(then) or not np.isfinite(then) or then == 0:
                return then
            if not sign * (then - t) > 1e-11 * t:
                return t
            t = then
        return np.nan


def _peaks(values: list[float]) -> Iterator[int]:
    """Where a list is at least as great as beside it: the best two."""
    high = np.concatenate([[-np.inf], values, [-np.inf]])
    at = [
        i
        for i in range(len(values))
        if high[i + 1] >= high[i] and high[i + 1] >= high[i + 2]
    ]
    yield from sorted(at, key=lambda i: -values[i])[:2]


def _spent_at(T: float) -> tuple[Callable, Callable]:
    """``g`` and ``G`` of a baseline all spent at the time ``T``: infinite
    from there on, at ``T`` itself a little less so to tell them apart."""

    def g(t: npt.ArrayLike) -> npt.NDArray:
        t = np.asarray(t, dtype=float)
        return np.select([t < T, t == T], [0.0, _AT_T], _HUGE)

    def G(t: npt.ArrayLike) -> npt.NDArray:
        t = np.asarray(t, dtype=float)
        return np.select([t < T, t == T], [0.0, 1.0], _HUGE * t / T)

    return g, G


def _until(b: float, until: float) -> float:
    """The mean life, restricted to ``until``, of a constant hazard ``b``."""
    if b == 0:
        return until
    return 1.0 / b if until == np.inf else float(-np.expm1(-b * until) / b)


class _Last(LinearRegion):
    """The limit as the shape grows where no unit failed at the last time one
    was known to be alive: the baseline is all spent there, ``w`` of it, and
    is infinite from then on wherever ``w`` is not 0."""

    #: The last time, and the same with no baseline left (``None`` where it
    #: is not known)
    last: float
    without: LinearRegion | None = None
    #: Whether there are no parameters with no baseline left
    needed = False

    def most(self, a: npt.NDArray, crit: float) -> float:
        a = np.asarray(a, dtype=float)
        if a[0] > _INFINITE:
            return np.inf
        if a[0] < -_INFINITE:
            if self.needed:
                return -np.inf
            if self.without is None:
                return np.nan
            if self.without.drop(crit) < 0:
                return -np.inf
            return self.without.most(np.r_[0.0, a[1:]], crit)
        return super().most(a, crit)

    def density(
        self, t: float, row: npt.NDArray, crit: float, want: tuple[bool, bool]
    ) -> tuple[float, float]:
        if t < self.last:
            return super().density(t, row, crit, want)
        # (either all of the baseline is spent at once, or its hazard is
        # infinite with some still left)
        return 0.0, np.inf

    def mean(
        self,
        row: npt.NDArray,
        crit: float,
        want: tuple[bool, bool],
        until: float = np.inf,
    ) -> tuple[float, float]:
        """Of a constant hazard ``b`` up to the last time, at which every
        life still there ends, but where no baseline is left: from ``b``'s
        ends, as it falls with it."""
        b = np.r_[0.0, np.asarray(row, dtype=float).ravel()]
        least, most = self.ends(b, crit, (True, True))
        if np.isnan(least) or np.isnan(most):
            return np.nan, np.nan
        if most < 0:
            return np.inf, -np.inf
        low = _until(most, min(until, self.last))
        high = _until(max(least, 0.0), min(until, self.last))
        if until > self.last and want[1] and not self.needed:
            if self.without is None:
                return low, np.nan
            if self.without.drop(crit) >= 0:
                least, most = self.without.ends(b, crit, (True, True))
                if np.isnan(least) or np.isnan(most):
                    return low, np.nan
                if most >= 0:
                    high = max(high, _until(max(least, 0.0), until))
        return low, high


class _Ridge(LinearRegion):
    """The limit as the shape grows where the last unit known to be alive
    failed. The likelihood is unbounded there (``_ridge``), so the
    coefficients can be any that leave no hazard below 0 at the observations
    before that time, ``w`` can be any, and past it the baseline's hazard is
    infinite."""

    def __init__(self, region: ShapeRegion, baseline: Baseline) -> None:
        data, T = region.search.surv_data, region.T
        self.baseline, self.free = baseline, region.free
        self.estimate = np.r_[0.0, region.coefs]
        self.start = None
        before = np.vstack(_signs(data, T))
        at_T = [
            np.asarray(Z)[np.asarray(x) == T]
            for x, Z, _ in region.search.fitted.model._observed_points(data)
        ]
        self.before, self.up_to = before, np.vstack([before, *at_T])
        self.last = T

    def drop(self, crit: float) -> float:
        return np.inf

    def most(self, a: npt.NDArray, crit: float) -> float:
        w, to = float(a[0]), np.asarray(a[1:], dtype=float)
        if w > 0:
            return np.inf
        if w < -_INFINITE:
            # (at T itself how much of it there is depends on the level)
            return -np.inf if w < -10 * _AT_T else np.nan
        rows = self.up_to if w < 0 else self.before
        free = self.free[self.free > 0] - 1
        held = self.estimate[1:].copy()
        held[free] = 0.0
        if not np.any(to[free]):
            return float(to @ held)
        size = np.max(np.abs(rows[:, free]), axis=0, initial=0.0)
        size[size == 0] = 1.0
        about = to[free] / size
        scale = float(np.max(np.abs(about)))
        found = linprog(
            -about / scale,
            A_ub=-rows[:, free] / size,
            b_ub=rows @ held,
            bounds=(None, None),
        )
        if found.status == 3:
            return np.inf
        if found.status != 0:
            return np.nan
        return float(to @ held - scale * found.fun)

    def density(
        self, t: float, row: npt.NDArray, crit: float, want: tuple[bool, bool]
    ) -> tuple[float, float]:
        if t >= self.last:
            return 0.0, np.inf
        # b exp(-b t) of any b between its ends: greatest at 1 / t
        b = np.r_[0.0, np.asarray(row, dtype=float).ravel()]
        least, most = self.ends(b, crit, (True, True))
        if np.isnan(least) or np.isnan(most):
            return np.nan, np.nan
        if most < 0:
            return np.inf, -np.inf
        ends = max(least, 0.0), most
        each = [y * np.exp(-y * t) if y < np.inf else 0.0 for y in ends]
        inside = ends[0] <= 1 / t <= ends[1]
        return min(each), (np.exp(-1.0) / t if inside else max(each))

    def mean(
        self,
        row: npt.NDArray,
        crit: float,
        want: tuple[bool, bool],
        until: float = np.inf,
    ) -> tuple[float, float]:
        """Of a constant hazard up to the last time, at which every life still
        there ends."""
        b = np.r_[0.0, np.asarray(row, dtype=float).ravel()]
        least, most = self.ends(b, crit, (True, True))
        if np.isnan(least) or np.isnan(most):
            return np.nan, np.nan
        if most < 0:
            return np.inf, -np.inf
        until = min(until, self.last)
        return _until(most, until), _until(max(least, 0.0), until)
