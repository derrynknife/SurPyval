"""The likelihood-ratio bounds of an additive hazards model whose hazard is
linear in its parameters.

The baseline hazard of an Exponential, and of a Rayleigh, is a multiple of a
known function of time, ``h_0(t) = w g(t)``: 1 for the one, ``w`` its rate,
and ``t`` for the other, ``w = 1 / sigma^2``. The hazard at a covariate row,
``h = w g(t) + beta'z``, and its integral, ``H = w G(t) + t beta'z``, are
then linear in ``w`` and the coefficients. The log-likelihood, a sum of ``log
h`` and ``-H`` (and of ``log(1 - exp(-H))``, for a life known to end before a
time or between two), is concave, and the limits of the support, ``h >= 0``
and ``H >= 0`` at the observations, are linear: the likelihood region is
convex. The extreme over it of anything linear in ``w`` and the coefficients
is a convex programme, with one answer wherever it is looked for from, and
the barrier method that finds it says how far from it it can still be (Boyd &
Vandenberghe 2004, ch. 11).

A density, a mean and a restricted mean at a row are not linear, but they
depend on two linear functions alone, and each is log-concave or log-convex in
them. One extreme is then a convex programme too, and the other is on the
edge of what the region allows the two, which is swept.

The searches of the other models walk the region from the estimate. Where
the fit is on the edge of its support, or the region comes up to it, they
could stop at the first limit they met, short of the region's extreme, on
some fits with no warning.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq, linprog, minimize_scalar

from .._prediction import baseline_kind

#: The bound's error, as a share of the function's standard error (times the
#: square root of the critical value), at which the search stops, and the most
#: it is given with where rounding ends the search first.
_TOLERANCE = 1e-9
_ENOUGH = 1e-6
#: How much steeper each barrier is than the one before it.
_STEEPER = 8.0
#: How near each barrier's maximum is found (:func:`_newton`).
_CENTRED = 1e-5
_ROUNDING = 1e-2
#: The most of the room to a limit that one step takes.
_ROOM = 0.9
#: The directions, between the two functions a bound depends on, that the
#: edge of what the region allows them is swept in first.
_DIRECTIONS = 24
#: The cumulative hazard past which nothing is left of a mean.
_GONE = 45.0


@dataclass(frozen=True)
class Baseline:
    """A baseline hazard ``w g(t)`` with ``g`` known: ``g``, its integral
    ``G`` from 0, and ``w`` from the baseline's parameter and back."""

    g: Callable[[npt.NDArray], npt.NDArray]
    G: Callable[[npt.NDArray], npt.NDArray]
    weight: Callable[[float], float]
    parameter: Callable[[float], float]
    #: Whether the parameter rises with ``w``
    rises: bool


BASELINES = {
    "Exponential": Baseline(
        np.ones_like, lambda t: t, lambda rate: rate, lambda w: w, True
    ),
    "Rayleigh": Baseline(
        lambda t: t,
        lambda t: 0.5 * t**2,
        lambda sigma: sigma**-2.0,
        lambda w: w**-0.5 if w > 0 else np.inf,
        False,
    ),
}


def linear_region(search: Any) -> LinearRegion | None:
    """The :class:`LinearRegion` of a regression model's likelihood-ratio
    ``search``, or ``None`` where its hazard is not linear in the parameters,
    or its likelihood is not concave (lives seen only if they ended before a
    time), or no point is known to be inside its support."""
    if not search.fitted._is_additive():
        return None
    baseline = BASELINES.get(baseline_kind(search.dist))
    if baseline is None or not concave(search.surv_data):
        return None
    region = LinearRegion(search, baseline)
    return region if region.usable else None


def concave(data: Any) -> bool:
    """Whether the likelihood of a hazard linear in its parameters is concave
    on ``data``: none of the lives was seen only if it ended before some
    time."""
    return not np.any(np.isfinite(np.asarray(data.x_tr, dtype=float)))


class LinearRegion:
    """The likelihood region of ``search`` (its estimate, data and parameters
    held), over the baseline's ``w`` and the coefficients."""

    def __init__(self, search: Any, baseline: Baseline) -> None:
        data = search.surv_data
        self.baseline = baseline
        self.estimate = np.array(search.params, dtype=float)
        self.estimate[0] = baseline.weight(self.estimate[0])
        self.free = np.asarray(search._free(), dtype=int)
        held = self.estimate.copy()
        held[self.free] = 0.0

        def split(rows: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
            # What each row reads of the free parameters, and of the rest
            return rows[:, self.free], rows @ held

        # log h at the failures; log(1 - exp(-u)) of a cumulative hazard, or
        # of one over an interval; and what is linear in the parameters
        h, H = self.reads_h, self.reads_H
        self.failed, self.n_failed = split(h(data.x_o, data.Z_o)), data.n_o
        first = np.nan_to_num(np.asarray(data.x_il, dtype=float))
        before = H(first, data.Z_i)
        over = H(data.x_ir, data.Z_i) - before
        self.ended = split(np.vstack([H(data.x_l, data.Z_l), over]))
        self.n_ended = np.concatenate([data.n_l, data.n_i])
        entry = np.asarray(data.x_tl, dtype=float)
        entry = np.where(np.isfinite(entry), entry, 0.0)
        total = (
            data.n_o @ H(data.x_o, data.Z_o)
            + data.n_r @ H(data.x_r, data.Z_r)
            + data.n_i @ before
            - data.n_t @ H(entry, data.Z_t)
        )
        self.lived = total[self.free]
        limits = [np.eye(1, held.size)]
        for x, Z, observed in search.fitted.model._observed_points(data):
            limits.append(H(x, Z))
            if observed:
                limits.append(h(x, Z))
        rows, offsets = split(np.vstack(limits))
        length = np.linalg.norm(rows, axis=1)
        some = length > 0
        rows = np.column_stack([rows, offsets])[some] / length[some, None]
        rows = np.unique(rows, axis=0)
        self.limits = rows[:, :-1], rows[:, -1]
        self.start = self._inside_support() if self.free.size else None
        self.usable = self.start is not None
        self._found: dict[tuple, npt.NDArray | None] = {}
        self._none: set[tuple] = set()

    # -- what a function reads of each parameter ---------------------------

    def reads_h(self, t: npt.ArrayLike, Z: npt.ArrayLike) -> npt.NDArray:
        """Of the hazard at each time and (centred) covariate row."""
        t, Z = self._pairs(t, Z)
        return np.column_stack([self.baseline.g(t), Z])

    def reads_H(self, t: npt.ArrayLike, Z: npt.ArrayLike) -> npt.NDArray:
        """Of the cumulative hazard there."""
        t, Z = self._pairs(t, Z)
        return np.column_stack([self.baseline.G(t), t[:, None] * Z])

    def _pairs(
        self, t: npt.ArrayLike, Z: npt.ArrayLike
    ) -> tuple[npt.NDArray, npt.NDArray]:
        t = np.asarray(t, dtype=float).ravel()
        shape = (t.size, self.estimate.size - 1)
        return t, np.asarray(Z, dtype=float).reshape(shape)

    # -- the likelihood, over the free parameters --------------------------

    def log_likelihood(
        self, v: npt.NDArray
    ) -> tuple[float, npt.NDArray, npt.NDArray]:
        """The log-likelihood at ``v``, but for what does not depend on it,
        its slope, and rows whose products with themselves add up to its
        curvature, less the sign; ``-inf`` outside its range."""
        rows, offset = self.failed
        h = rows @ v + offset
        ended, offset = self.ended
        u = ended @ v + offset
        if np.any(h <= 0) or np.any(u <= 0):
            return -np.inf, self.lived, rows
        value = float(
            self.n_failed @ np.log(h)
            + self.n_ended @ np.log(-np.expm1(-u))
            - self.lived @ v
        )
        with np.errstate(over="ignore"):
            rise = 1.0 / np.expm1(u)
        slope = (self.n_failed / h) @ rows - self.lived
        slope = slope + (self.n_ended * rise) @ ended
        bend = np.vstack(
            [
                rows * (np.sqrt(self.n_failed) / h)[:, None],
                ended * np.sqrt(self.n_ended * rise * (1 + rise))[:, None],
            ]
        )
        return value, slope, bend

    # -- a point inside ----------------------------------------------------

    def _inside_support(self) -> npt.NDArray | None:
        """A point with every limit clear: the estimate with its baseline
        raised by the failures over what was lived through, or no effect of
        the covariates, or the one with the most room to the nearest limit;
        ``None`` where none is."""
        rows, offset = self.limits
        about = self.estimate[self.free]
        tries = [np.where(self.free == 0, about, 0.0)]
        if 0 in self.free:
            raised = float(np.sum(self.n_failed) + np.sum(self.n_ended))
            raised /= max(float(self.lived[0]), np.finfo(float).tiny)
            tries.insert(0, about + np.where(self.free == 0, raised, 0.0))
        for middle in tries:
            if np.all(rows @ middle + offset > 0):
                return middle
        size = np.maximum(np.abs(about), 1e-3 * np.max(np.abs(about)))
        found = linprog(
            np.r_[np.zeros(about.size), -1.0],
            A_ub=np.column_stack([-rows * size, np.ones(len(rows))]),
            b_ub=offset,
            bounds=[(-1e3, 1e3)] * about.size + [(None, None)],
        )
        if found.status != 0 or not -found.fun > 0:
            return None
        return np.asarray(found.x[:-1] * size, dtype=float)

    def _inside_region(self, floor: float, drop: float) -> npt.NDArray | None:
        """A point inside the support with a log-likelihood above ``floor``:
        from the estimate, ``drop`` above it, a step towards the middle of
        the support. The likelihood is concave, so a short one is enough."""
        about, middle = self.estimate[self.free], self.start
        assert middle is not None
        step = 0.1
        for _ in range(60):
            v = about + step * (middle - about)
            if self.log_likelihood(v)[0] > floor + 0.25 * drop:
                return v
            step /= 4
        return None

    # -- the extreme of a function -----------------------------------------

    def _climb(
        self,
        value: Callable[[npt.NDArray], tuple],
        unit: float,
        crit: float,
        also: npt.NDArray | None = None,
    ) -> tuple[npt.NDArray, float] | None:
        """The point of the region at ``crit`` where the concave ``value(v)``
        (with its slope, and the rows of its curvature) is greatest, over the
        free parameters, and how far below its greatest it can still be, in
        ``unit``; ``None`` where the search does not get near it. ``also``
        are rows ``a`` for which ``a'theta`` is not to be negative either."""
        about = self.estimate[self.free]
        floor = self.log_likelihood(about)[0] - 0.5 * crit
        v = self._inside_region(floor, 0.5 * crit)
        if v is None or not (np.isfinite(unit) and unit > 0):
            return None
        rows, offset = self.limits
        if also is not None:
            held = self.estimate.copy()
            held[self.free] = 0.0
            length = np.linalg.norm(also[:, self.free], axis=1)
            also = also[length > 0] / length[length > 0, None]
            rows = np.vstack([rows, also[:, self.free]])
            offset = np.concatenate([offset, also @ held])
            if not np.all(rows @ v + offset > 0):
                return None

        def barrier(v: npt.NDArray, steep: float) -> tuple:
            gap = rows @ v + offset
            level, slope, bend = self.log_likelihood(v)
            left = level - floor
            room = np.append(gap, left)
            if not np.all(room > 0):
                return -np.inf, slope, bend, room
            f, f_slope, f_bend = value(v)
            if not np.isfinite(f):
                return -np.inf, slope, bend, room
            slope, scaled = slope / left, rows / gap[:, None]
            by = steep / unit
            return (
                by * f + np.log(left) + float(np.sum(np.log(gap))),
                by * f_slope + slope + np.sum(scaled, axis=0),
                np.vstack(
                    [
                        bend / np.sqrt(left),
                        slope,
                        scaled,
                        np.sqrt(by) * f_bend,
                    ]
                ),
                room,
            )

        # The barrier's own maximum is within limits / steep of the end (in
        # units). Rounding can stop the last ones: what the one before found
        # stands where it is near enough.
        limits = len(rows) + 1
        steep, found, within = 1.0, v, np.inf
        while within > _TOLERANCE:
            steep = min(steep, limits / _TOLERANCE)
            v, settled = _newton(lambda v, s=steep: barrier(v, s), found)
            if not settled:
                break
            found, within = v, limits / steep
            steep *= _STEEPER
        return None if within > _ENOUGH else (found, within)

    def _unit(self, to: npt.NDArray, crit: float) -> float:
        """About how far the linear function ``to @ v`` moves over the region:
        as far as it would were the likelihood quadratic, or, along what it
        falls from the estimate on a limit of the support, a line."""
        _, slope, bend = self.log_likelihood(self.estimate[self.free])
        if np.max(np.abs(slope)) > 1e-6 * np.max(np.abs(self.lived)):
            bend = np.vstack([bend, slope / np.sqrt(crit)])
        reach = np.linalg.norm(np.linalg.pinv(bend.T) @ to)
        return float(np.sqrt(crit) * reach)

    def furthest(
        self, a: npt.NDArray, crit: float, also: npt.NDArray | None = None
    ) -> npt.NDArray | None:
        """The parameters of the region at the critical value ``crit`` where
        ``a'theta`` is greatest, ``a`` over every parameter; ``None`` where
        they are not found. ``also`` is as :meth:`_climb`'s. (Kept: every
        bound at a covariate row is read from the same few.)"""
        a = np.asarray(a, dtype=float)
        key = _key(a, crit, also)
        if key not in self._found:
            theta, at_0 = self._furthest(a, crit, also)
            self._found[key] = theta
            if at_0:
                self._none.add(key)
        return self._found[key]

    def _furthest(
        self, a: npt.NDArray, crit: float, also: npt.NDArray | None
    ) -> tuple[npt.NDArray | None, bool]:
        """:meth:`furthest`, and whether ``a'theta`` is 0 there: a limit of
        the support is met to within the tolerance."""
        to = a[self.free]
        if not np.any(to) or not crit > 0:
            return self.estimate, False
        if not np.all(np.isfinite(to)):
            return None, False
        about, unit = self.estimate[self.free], self._unit(to, crit)
        flat = np.zeros((0, to.size))
        found = self._climb(
            lambda v: (float(to @ (v - about)), to, flat), unit, crit, also
        )
        if found is None:
            return None, False
        theta, (v, within) = self.estimate.copy(), found
        theta[self.free] = v
        value = float(a @ theta)
        at_0 = abs(value) <= 10 * within * unit
        if at_0:
            theta[self.free] = v - to * value / float(to @ to)
        return theta, at_0

    def most(self, a: npt.NDArray, crit: float) -> float:
        """The greatest value over the region of ``a'theta``; ``nan`` where
        it is not found."""
        a = np.asarray(a, dtype=float)
        theta = self.furthest(a, crit)
        if theta is None:
            return np.nan
        return 0.0 if _key(a, crit, None) in self._none else float(a @ theta)

    def ends(
        self, a: npt.NDArray, crit: float, want: tuple[bool, bool]
    ) -> tuple[float, float]:
        """The least and the greatest value of ``a'theta`` over the region
        (``nan`` for one not asked for)."""
        return (
            0.0 - self.most(-a, crit) if want[0] else np.nan,
            self.most(a, crit) if want[1] else np.nan,
        )

    # -- the bounds at a covariate row -------------------------------------

    def hazard(
        self, t: float, row: npt.NDArray, crit: float, want: tuple[bool, bool]
    ) -> tuple[float, float]:
        """The least and the greatest hazard over the region at the time and
        the (centred) covariate row, as :meth:`ends`. A negative one is
        outside the model's support."""
        return self.ends(self.reads_h([t], row)[0], crit, want)

    def cumulative(
        self, t: float, row: npt.NDArray, crit: float, want: tuple[bool, bool]
    ) -> tuple[float, float]:
        """:meth:`hazard`, of the cumulative hazard."""
        return self.ends(self.reads_H([t], row)[0], crit, want)

    def window(
        self,
        x: float,
        given: float,
        row: npt.NDArray,
        crit: float,
        want: tuple[bool, bool],
    ) -> tuple[float, float]:
        """:meth:`hazard`, of the cumulative hazard from ``given`` to ``given
        + x``."""
        to, start = self.reads_H([given + x, given], np.vstack([row, row]))
        return self.ends(to - start, crit, want)

    def parameter(self, idx: int, crit: float, way: float) -> float:
        """The end of the ``idx``-th parameter of the model on the side
        ``way`` (-1 or 1)."""
        if idx == 0 and not self.baseline.rises:
            way = -way
        end = way * self.most(
            way * np.eye(1, self.estimate.size, idx)[0], crit
        )
        if idx or np.isnan(end):
            return end + 0.0
        return float(self.baseline.parameter(max(end, 0.0) + 0.0))

    def time(
        self,
        H: float,
        row: npt.NDArray,
        t_hat: float,
        crit: float,
        want: tuple[bool, bool],
    ) -> tuple[float, float]:
        """The least and the greatest time over the region at which the
        cumulative hazard at the covariate row reaches ``H``, ``t_hat`` at
        the estimate; ``inf`` where the region holds one that never does."""
        if H == 0:
            return 0.0, 0.0
        if baseline_is_constant(self.baseline):
            low, high = self.hazard(1.0, row, crit, want[::-1])
            low, high = (
                np.nan if np.isnan(h) else H / h if h > 0 else np.inf
                for h in (high, low)
            )
            return low, high
        return (
            self._reached(H, row, t_hat, crit, 1) if want[0] else np.nan,
            self._reached(H, row, t_hat, crit, 0) if want[1] else np.nan,
        )

    def _reached(
        self, H: float, row: npt.NDArray, t: float, crit: float, side: int
    ) -> float:
        """Where the least (``side`` 0) or the greatest (1) cumulative hazard
        of the region reaches ``H``. ``H(t)`` is convex in ``t`` from 0 at
        every parameter, so each reaches it once, and so does its least, and
        its greatest."""
        want = (side == 0, side == 1)

        def over(log_t: float) -> float:
            found = self.cumulative(float(np.exp(log_t)), row, crit, want)
            if np.isnan(found[side]):
                raise _NotFound
            return found[side] - H

        way = 1.0 if side == 0 else -1.0
        near = float(np.log(t))
        try:
            if way * over(near) >= 0:
                return t
            step = 0.25
            while True:
                far = near + way * step
                if abs(far - np.log(t)) > 60:
                    # (every time up to there: it is never reached)
                    return np.inf if side == 0 else 0.0
                if way * over(far) >= 0:
                    break
                near, step = far, 2 * step
            root = brentq(over, *sorted((near, far)), xtol=1e-11, rtol=1e-14)
            return float(np.exp(root))
        except _NotFound:
            return np.nan

    def density(
        self, t: float, row: npt.NDArray, crit: float, want: tuple[bool, bool]
    ) -> tuple[float, float]:
        """The least and the greatest density ``h exp(-H)`` over the region
        at the time and the covariate row, of the parameters with neither
        negative there.

        It rises with ``h`` and falls with ``H``, and its log is concave in
        the two: the greatest is a convex programme, and the least is on the
        edge of the region towards a low ``h`` and a high ``H``."""
        h, H = self.reads_h([t], row)[0], self.reads_H([t], row)[0]
        also = np.vstack([h, H])

        def value(theta: npt.NDArray) -> float:
            rate = max(float(h @ theta), 0.0)
            return rate * float(np.exp(-max(float(H @ theta), 0.0)))

        low = high = np.nan
        if want[0]:
            low = self._swept(-h, H, lambda theta: -value(theta), crit, also)
            low = 0.0 - low
        if want[1]:
            to_h, to_H = h[self.free], H[self.free]
            held = self.estimate.copy()
            held[self.free] = 0.0
            rest = float(h @ held)

            def log_density(v: npt.NDArray) -> tuple:
                rate = float(to_h @ v) + rest
                if not rate > 0:
                    return -np.inf, to_h, to_h[None]
                by = to_h / rate
                return np.log(rate) - float(to_H @ v), by - to_H, by[None]

            high = self._greatest(log_density, value, crit, also)
        return low, high

    def mean(
        self,
        row: npt.NDArray,
        value: Callable[[npt.NDArray], float],
        crit: float,
        want: tuple[bool, bool],
        until: float = np.inf,
    ) -> tuple[float, float]:
        """The least and the greatest mean life over the region at the
        covariate row, or the mean restricted to ``until``: ``value(theta)``
        at the model's own parameters. Of the parameters whose hazard is
        negative at no time up to ``until`` there: the others have no mean.

        ``int exp(-w G(t) - t b) dt``, ``b = beta'z``, falls with ``w`` and
        with ``b`` and its log is convex in the two: the least is a convex
        programme, and the greatest is on the edge of the region towards a
        low ``w`` and a low ``b``."""
        w = np.eye(1, self.estimate.size)[0]
        b = np.concatenate([[0.0], np.asarray(row, dtype=float).ravel()])
        # (the baseline's hazard rises from 0, so this is its least)
        also = self.reads_h([0.0], row)
        small = [1e-7 * self._unit(a[self.free], crit) for a in (w, also[0])]

        def at(theta: npt.NDArray) -> float:
            if theta[0] <= small[0] and float(also[0] @ theta) <= small[1]:
                # (a unit that never fails)
                return until
            own = theta.copy()
            own[0] = self.baseline.parameter(max(theta[0], 1e-300))
            return min(value(own), until)

        low = high = np.nan
        if want[0]:
            axes = np.vstack([w, b])[:, self.free]
            held = self.estimate.copy()
            held[self.free] = 0.0
            rest = np.array([held[0], float(b @ held)])

            def log_mean(v: npt.NDArray) -> tuple:
                own_w, own_b = axes @ v + rest
                f, slope, root = _log_mean(
                    self.baseline.G, own_w, own_b, until
                )
                return -f, slope @ axes, root @ axes

            low = self._greatest(log_mean, at, crit, also)
        if want[1]:
            high = self._swept(-w, -b, at, crit, also)
        return low, high

    def _greatest(
        self,
        log_value: Callable[[npt.NDArray], tuple],
        value: Callable[[npt.NDArray], float],
        crit: float,
        also: npt.NDArray,
    ) -> float:
        """``value`` where the concave ``log_value`` is greatest over the
        region; ``nan`` where that is not found."""
        if not crit > 0:
            return value(self.estimate)
        _, slope, _ = log_value(self.estimate[self.free])
        unit = max(self._unit(slope, crit), 1e-3)
        found = self._climb(log_value, unit, crit, also)
        if found is None:
            return np.nan
        theta = self.estimate.copy()
        theta[self.free] = found[0]
        return value(theta)

    def _swept(
        self,
        one: npt.NDArray,
        two: npt.NDArray,
        value: Callable[[npt.NDArray], float],
        crit: float,
        also: npt.NDArray,
    ) -> float:
        """The greatest ``value`` on the edge of the region towards great
        ``one'theta`` and ``two'theta``, in which it is convex: at the
        furthest point in some direction between the two. Each is found by
        :meth:`furthest`; the directions are swept, and the best three looked
        about."""
        size = [
            max(self._unit(a[self.free], crit) if crit > 0 else 0.0, 1e-300)
            for a in (one, two)
        ]

        def at(angle: float) -> float:
            a = np.cos(angle) * one / size[0] + np.sin(angle) * two / size[1]
            theta = self.furthest(a, crit, also)
            return np.nan if theta is None else value(theta)

        quarter = np.pi / 2
        # (closer together towards the two ends, where one of them leads)
        angles = quarter * np.sin(np.linspace(0, quarter, _DIRECTIONS)) ** 2
        angles[0], angles[-1] = 1e-7, quarter - 1e-7
        found = np.array([at(angle) for angle in angles])
        if np.any(np.isnan(found)):
            return np.nan
        best = float(np.max(found))
        for k in np.argsort(-found, kind="stable")[:3]:
            lo, hi = angles[max(k - 1, 0)], angles[min(k + 1, len(angles) - 1)]
            if not np.isfinite(best) or hi <= lo:
                break
            res = minimize_scalar(
                lambda a: -at(a),
                bounds=(lo, hi),
                method="bounded",
                options={"xatol": 1e-7},
            )
            best = max(best, -float(res.fun))
        return best


def _key(a: npt.NDArray, crit: float, also: npt.NDArray | None) -> tuple:
    return a.tobytes(), float(crit), b"" if also is None else also.tobytes()


class _NotFound(Exception):
    """An extreme that a search over time needs was not found."""


def baseline_is_constant(baseline: Baseline) -> bool:
    """Whether the baseline's hazard is the same at every time."""
    return baseline is BASELINES["Exponential"]


def _log_mean(
    G: Callable[[npt.NDArray], npt.NDArray], w: float, b: float, until: float
) -> tuple[float, npt.NDArray, npt.NDArray]:
    """The log of ``int_0^until exp(-w G(t) - b t) dt``, less its slope in
    ``w`` and ``b`` (the means of ``G`` and ``t`` under what is integrated)
    and the root of its curvature (their covariance)."""

    def H(t: float) -> float:
        return float(w * G(np.asarray(t)) + b * t)

    end = until
    if not np.isfinite(until) or H(until) > _GONE:
        far = until if np.isfinite(until) else 1.0
        while H(far) < _GONE:
            far *= 2
            if far > 1e300:
                return np.inf, np.zeros(2), np.zeros((2, 2))
        while H(far / 2) > _GONE:
            far /= 2
        end = min(far, until)
    t, weight = _NODES * end, _WEIGHTS * end
    each = np.stack([G(t), t])
    log_s = -(w * each[0] + b * each[1])
    top = float(np.max(log_s))
    share = weight * np.exp(log_s - top)
    total = float(np.sum(share))
    share = share / total
    about = each @ share
    apart = (each - about[:, None]) * np.sqrt(share)
    root = np.linalg.qr(apart.T, mode="r")
    return top + float(np.log(total)), about, root


def _composite_nodes() -> tuple[npt.NDArray, npt.NDArray]:
    """Gauss-Legendre nodes and weights on [0, 1], on panels that halve
    towards 0."""
    x, w = np.polynomial.legendre.leggauss(16)
    edges = np.concatenate([[0.0], 2.0 ** np.arange(-12, 1)])
    a, width = edges[:-1, None], np.diff(edges)[:, None]
    return (a + width * (x + 1) / 2).ravel(), (width * w / 2).ravel()


_NODES, _WEIGHTS = _composite_nodes()


def _newton(value: Any, v: npt.NDArray) -> tuple[npt.NDArray, bool]:
    """The maximum of a concave barrier ``value(v)`` (its value, its slope,
    the rows of its curvature and the room to each of its limits) by Newton's
    method with a line search, and whether it was reached: to where a step
    would raise it by ``_CENTRED``, or by no more than ``_ROUNDING`` with
    rounding in the way. (Each limit adds 1 to the barrier's distance from the
    end, so that much more is nothing.)

    The curvature is never formed: next to a limit it is as the square of
    the distance to it, more than doubles hold beside the rest of it. The
    triangle of its rows has the root of that. Nor does a step take more than
    ``_ROOM`` of the room to a limit: from next to a corner each step only
    doubles the distance."""
    now, slope, bend, room = value(v)
    for _ in range(200):
        root = np.linalg.qr(bend, mode="r")
        try:
            half = np.linalg.solve(root.T, slope)
            step = np.linalg.solve(root, half)
        except np.linalg.LinAlgError:
            return v, False
        rise = float(half @ half)
        if not (np.isfinite(rise) and np.all(np.isfinite(step))):
            return v, False
        if rise < _CENTRED:
            return v, True
        t = 1.0
        while True:
            then = value(v + t * step)
            if then[0] >= now + 0.1 * t * rise and np.all(
                then[3] >= (1 - _ROOM) * room
            ):
                break
            if rise < _ROUNDING:
                return v, True
            t /= 2
            if t * rise < 1e-6:
                return v, False
        v = v + t * step
        now, slope, bend, room = then
    return v, False
