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
from fractions import Fraction
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq, linprog

from surpyval.utils.linalg import finite_pinv

from .._prediction import baseline_kind

#: The bound's error, as a share of the function's standard error (times the
#: square root of the critical value), at which the search stops, and the most
#: it is given with where rounding ends the search first.
_TOLERANCE = 1e-9
_ENOUGH = 1e-6
#: How much steeper each barrier is than the one before it.
_STEEPER = 8.0
_LEAST_STEEPER = 1.3
#: How near each barrier's maximum is found (:func:`_newton`).
_CENTRED = 1e-5
_ROUNDING = 1e-2
#: How near the conditions of a greatest are met by a point taken for one
#: (:meth:`LinearRegion._touching`), the steps to it, and the limits taken up.
_MET = 1e-11
_STEPS = 25
_TAKEN = 4
#: The rise of the log-likelihood that a step promises below which its greatest
#: is reached, and what is added to a curvature that can be 0, as a share.
_STILL = 1e-11
_STRAIGHT = 1e-14
#: How near a limit, in standard errors, an estimate is on it.
_ON = 1e-5
#: The most of the room to a limit that one step takes.
_ROOM = 0.9
#: How far above its least the log-likelihood is, at the estimate, in a region
#: that is taken for a point.
_POINT = 1e-10
#: The directions, between the two functions a bound depends on, from the
#: furthest points in which the edge of the region is climbed.
_DIRECTIONS = 12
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
    #: The time at which ``w G(t)`` is about 1, and about how long it takes
    #: to rise there, for a baseline that can do so at once
    rise: Callable[[float], tuple[float, float]] | None = None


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
    return region_of_fit(
        search.fitted.model, search.surv_data, search.params, search._free()
    )


def region_of_fit(
    fitter: Any,
    data: Any,
    params: npt.ArrayLike,
    free: npt.ArrayLike,
    about: npt.NDArray | None = None,
) -> LinearRegion | None:
    """:func:`linear_region` of an additive hazards ``fitter``'s fit to
    ``data``: its ``params``, of which those at ``free`` are not held. With
    ``about``, for a baseline whose hazard is constant, the same with the
    covariates measured from that point and ``w`` the hazard there."""
    baseline = BASELINES.get(baseline_kind(fitter.dist))
    if baseline is None or not concave(data):
        return None
    params = np.array(params, dtype=float)
    params[0] = baseline.weight(params[0])
    free = np.asarray(free, dtype=int)
    origin = None
    if about is not None:
        from .._fit_skeleton import centred_copy

        data, origin = centred_copy(data, about), -about
        params[0] = _plus(params[0], params[1:], about)
    region = LinearRegion(fitter, data, baseline, params, free, origin)
    return region if region.usable else None


def _plus(w: float, coef: npt.NDArray, z: npt.NDArray) -> float:
    """``w + coef'z``, to the last digit: it can be the small difference of
    two that are not."""
    total = Fraction(float(w))
    for b, value in zip(coef, z):
        total += Fraction(float(b)) * Fraction(float(value))
    return float(total)


def concave(data: Any) -> bool:
    """Whether the likelihood of a hazard linear in its parameters is concave
    on ``data``: none of the lives was seen only if it ended before some
    time."""
    return not np.any(np.isfinite(np.asarray(data.x_tr, dtype=float)))


class LinearRegion:
    """The likelihood region of ``fitter``'s fit to ``data`` over the
    baseline's ``w`` and the coefficients, ``estimate`` at the fit, of which
    those at ``free`` are not held: where the log-likelihood is within half
    the critical value of ``top``, that of the fit."""

    #: The place and the value of a shape held here among the model's own
    #: parameters (``_shape_region``)
    shape: tuple[int, float] | None = None

    def __init__(
        self,
        fitter: Any,
        data: Any,
        baseline: Baseline,
        estimate: npt.NDArray,
        free: npt.NDArray,
        origin: npt.NDArray | None = None,
    ) -> None:
        #: Where the covariates of ``data`` are those at which ``w`` is not
        #: to be below 0, the baseline's own point (0 where not given)
        self.origin = origin
        self.baseline = baseline
        self.estimate = np.array(estimate, dtype=float)
        self.free = free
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
        #: The size of the terms of each row of ``ended``
        self.ended_through = np.vstack(
            [np.abs(H(data.x_l, data.Z_l)), np.abs(over) + 2 * np.abs(before)]
        )[:, self.free]
        entry = np.asarray(data.x_tl, dtype=float)
        entry = np.where(np.isfinite(entry), entry, 0.0)
        total = (
            data.n_o @ H(data.x_o, data.Z_o)
            + data.n_r @ H(data.x_r, data.Z_r)
            + data.n_i @ before
            - data.n_t @ H(entry, data.Z_t)
        )
        self.lived, self.n_lived = total[self.free], float(total @ held)
        #: The size of the terms of ``lived``
        self.lived_through = (
            data.n_o @ np.abs(H(data.x_o, data.Z_o))
            + data.n_r @ np.abs(H(data.x_r, data.Z_r))
            + data.n_i @ np.abs(before)
            + data.n_t @ np.abs(H(entry, data.Z_t))
        )[self.free]
        limits = [np.eye(1, held.size)]
        about = np.zeros(held.size - 1) if origin is None else -origin
        limits[0][0, 1:] = -about
        alone = [np.array([True])]
        for x, Z, observed in fitter._observed_points(data):
            for reads in (H, h)[: 1 + observed]:
                limits.append(reads(x, Z))
                alone.append(np.all(np.asarray(Z) + about == 0, axis=1))
        every = np.vstack(limits)
        # (a baseline hazard that is infinite at 0 is no limit there)
        finite = np.all(np.isfinite(every), axis=1)
        rows, offsets = split(every[finite])
        length = np.linalg.norm(rows, axis=1)
        some = length > 0
        rows = np.column_stack([rows, offsets])[some] / length[some, None]
        rows, which = np.unique(rows, axis=0, return_inverse=True)
        self.limits = rows[:, :-1], rows[:, -1]
        #: Which of them say no more than that the baseline is not below 0
        self.of_baseline = np.zeros(len(rows), dtype=bool)
        at = np.concatenate(alone)[finite][some]
        self.of_baseline[np.ravel(which)[at]] = True
        self.start = self._inside_support() if self.free.size else None
        self.usable = self.start is not None
        self.top = self.log_likelihood(self.estimate[self.free])[0]
        self._found: dict[tuple, npt.NDArray | None] = {}
        self._none: set[tuple] = set()

    def own(self, theta: npt.NDArray) -> npt.NDArray:
        """The model's own parameters."""
        w = float(theta[0])
        if self.origin is not None:
            w = _plus(w, theta[1:], self.origin)
        own = np.r_[self.baseline.parameter(w), theta[1:]]
        return own if self.shape is None else np.insert(own, *self.shape)

    @property
    def about(self) -> LinearRegion:
        """The region about the estimate, over ``w`` and the coefficients."""
        return self

    def along(
        self,
        reads: Callable[[LinearRegion], npt.NDArray | None],
        i: int,
        crit: float,
        want: tuple[bool, bool],
    ) -> tuple[float, float]:
        """The least and the greatest of the ``i``-th of some functions of
        which ``reads(region)`` has what each reads of the parameters."""
        rows = reads(self)
        if rows is None:
            return np.nan, np.nan
        return self.ends(rows[i], crit, want)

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
        """The log-likelihood at ``v``, its slope, and rows whose products
        with themselves add up to its curvature, less the sign; ``-inf``
        outside its range."""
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
            - self.n_lived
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

    def _above(self, v: npt.NDArray) -> tuple[float, npt.NDArray, npt.NDArray]:
        """:meth:`log_likelihood`, but how far the log-likelihood at ``v`` is
        above the estimate's in place of itself, from the differences of its
        terms: the rounding of its whole is as great as what is left of it
        near the edge of a region."""
        about = self.estimate[self.free]
        step = v - about
        rows, offset = self.failed
        h0 = rows @ about + offset
        over = rows @ step / h0
        rise, slope, bend = -float(self.lived @ step), -self.lived, []
        if h0.size:
            if not over.min() > -1:
                return -np.inf, self.lived, rows
            each = self.n_failed / (h0 * (1 + over))
            rise += float(self.n_failed @ np.log1p(over))
            slope = slope + each @ rows
            bend.append(rows * (each / np.sqrt(self.n_failed))[:, None])
        ended, offset = self.ended
        if offset.size:
            u0, more = ended @ about + offset, ended @ step
            if not np.min(u0 + more) > 0:
                return -np.inf, self.lived, rows
            left = 1.0 / np.expm1(u0 + more)
            each = self.n_ended * left
            # (a change that is not small is as well read from the two, and
            # one that is great would be infinite)
            rise += float(
                self.n_ended
                @ np.where(
                    np.abs(more) < 1,
                    np.log1p(-np.expm1(-more) / np.expm1(u0)),
                    np.log(-np.expm1(-u0 - more)) - np.log(-np.expm1(-u0)),
                )
            )
            slope = slope + each @ ended
            bend.append(ended * np.sqrt(each * (1 + left))[:, None])
        if not np.isfinite(rise):
            return -np.inf, self.lived, rows
        return rise, slope, np.concatenate(bend) if bend else rows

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

    def drop(self, crit: float) -> float:
        """How far the log-likelihood at the estimate is above the least of
        the region at the critical value ``crit``."""
        here = self.log_likelihood(self.estimate[self.free])[0]
        return float(here - self.top + 0.5 * crit)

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

    def _begin(
        self, crit: float, also: npt.NDArray | None
    ) -> npt.NDArray | None:
        """A point inside the region at ``crit`` with ``also'theta`` above 0,
        or ``None`` where none was found."""
        v = self._inside_region(self.top - 0.5 * crit, self.drop(crit))
        if v is None or also is None or not np.any(also[self.free]):
            return v
        theta = self.estimate.copy()
        theta[self.free] = v
        now = float(also @ theta)
        if now > 0:
            return v
        # On the way from there to where it is greatest
        far = self.furthest(also, crit)
        if far is None or not float(also @ far) > 0:
            return None
        most = float(also @ far)
        share = (0.5 * most - now) / (most - now)
        return v + share * (far[self.free] - v)

    def allows(self, crit: float, also: npt.NDArray) -> bool:
        """Whether some parameters of the region have ``also'theta`` above 0
        (as far as is known), or all have it at 0."""
        if not np.any(also[self.free]):
            return bool(also @ self.estimate >= 0)
        return not self.most(also, crit) <= 0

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
        ``unit``; ``None`` where the search does not get near it. ``also`` is
        a row ``a`` for which ``a'theta`` is not to be negative either."""
        drop = self.drop(crit)
        if not (np.isfinite(unit) and unit > 0):
            return None
        rows, offset = self.limits
        if also is not None:
            held = self.estimate.copy()
            held[self.free] = 0.0
            length = np.linalg.norm(also[self.free])
            if length > 0:
                rows = np.vstack([rows, also[self.free] / length])
                offset = np.append(offset, float(also @ held) / length)
        touching = self._touching(value, unit, drop, rows, offset)
        if touching is not None:
            return touching, _TOLERANCE
        v = self._begin(crit, also)
        if v is None:
            return None

        def barrier(v: npt.NDArray, steep: float) -> tuple:
            gap = rows @ v + offset
            if not gap.min(initial=np.inf) > 0:
                return -np.inf, v, rows, gap
            left, slope, bend = self._above(v)
            left += drop
            room = np.append(gap, left)
            if not left > 0:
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

        return _by_barriers(barrier, v, len(rows) + 1)

    def _touching(
        self,
        value: Callable[[npt.NDArray], tuple],
        unit: float,
        drop: float,
        rows: npt.NDArray,
        offset: npt.NDArray,
    ) -> npt.NDArray | None:
        """The point :meth:`_climb` looks for, where the edge of the region
        touches a level of the function, by Newton's method on the conditions
        of a greatest: ``None`` where it does not come to meet them.

        With ``l(v)`` the room the log-likelihood leaves (concave), and
        ``g_i(v) >= 0`` the limits (linear), a point of the region with ``f'
        + m l' + sum n_i g_i' = 0``, no multiplier below 0, and ``m l = n_i
        g_i = 0``, is where the concave ``f`` is greatest: at any other ``u``
        of the region ``f(u) - f(v) <= f'(v)(u - v) = -m l'(v)(u - v) - sum
        n_i g_i'(u - v) <= -m l(u) - sum n_i g_i(u) <= 0``. So nothing rests
        on where the steps began, or how they went. (Of a function that is
        not concave these conditions say nothing: the greatest mean, whose
        log is convex, is looked for by :class:`Edge`, each point of which is
        the furthest in a direction, a linear function's.) What rounding
        leaves of the sum is a slope added to that of ``f``, ``_MET`` of it
        (and ``_TOLERANCE`` where the steps get no nearer).

        The steps are taken in units of the likelihood's curvature at the
        estimate, in which the region is about a ball."""
        about = self.estimate[self.free]
        if not drop > _POINT:
            return None
        with np.errstate(all="ignore"):
            _, _, bend = self._above(about)
            f, a, _ = value(about)
            if not np.all(np.isfinite(bend)) or bend.shape[0] < about.size:
                return None
            root = np.linalg.qr(bend, mode="r")
            try:
                scale = np.linalg.inv(root)
            except np.linalg.LinAlgError:
                return None
            a = a @ scale
            size = float(np.linalg.norm(a))
            if not (np.isfinite(size) and size > 0):
                return None
            # (an estimate on a limit has the likelihood rise past it: the
            # steps begin along those, and leave the ones that hold nothing)
            across = rows @ scale
            wide = np.linalg.norm(across, axis=1)
            across = across / wide[:, None]
            near = (rows @ about + offset) / wide
            on: list[int] = []
            for k in np.argsort(near):
                if not near[k] < _ON:
                    break
                if _new_to(across[on], across[k]):
                    on.append(int(k))
            if len(on) >= about.size:
                return None
            if on:
                q, _ = np.linalg.qr(across[on].T)
                a = a - q @ (q.T @ a)
                if not np.linalg.norm(a) > _ON * size:
                    return None
                size = float(np.linalg.norm(a))
            y = np.sqrt(2 * drop) * a / size
            m, n = np.nan, np.zeros(len(on))
            for _ in range(_TAKEN + len(on)):
                met = self._meet(
                    value, drop, (scale, rows, offset, on), y, m, n
                )
                if met is None:
                    return None
                y, m, n = met
                v = about + scale @ y
                gap = rows @ v + offset
                gap[on] = 0.0
                if gap.min(initial=np.inf) < 0:
                    k = int(np.argmin(gap / wide))
                    if not _new_to(across[on], across[k]):
                        # (next to one that is on: in its place)
                        same = int(np.argmax(across[on] @ across[k]))
                        on, n = [*on], np.delete(n, same)
                        del on[same]
                    on, n = [*on, k], np.append(n, 0.0)
                elif np.all(n >= 0):
                    return v
                else:
                    out = int(np.argmin(n))
                    on = [k for at, k in enumerate(on) if at != out]
                    n = np.delete(n, out)
        return None

    def _meet(
        self,
        value: Callable[[npt.NDArray], tuple],
        drop: float,
        to: tuple[npt.NDArray, npt.NDArray, npt.NDArray, list[int]],
        y: npt.NDArray,
        m: float,
        n: npt.NDArray,
    ) -> tuple[npt.NDArray, float, npt.NDArray] | None:
        """Where the edge touches a level of the function with the limits
        ``on`` met (:meth:`_touching`), and the multipliers there, by steps
        from ``y``, ``m`` and ``n``; ``None`` where they do not settle."""
        scale, rows, offset, on = to
        about = self.estimate[self.free]
        held = rows[on] @ scale
        k, more = y.size, len(on)
        before, last = np.zeros(k), np.inf

        def at(y: npt.NDArray) -> tuple | None:
            v = about + scale @ y
            left, slope, bend = self._above(v)
            if not np.isfinite(left):
                return None
            f, f_slope, f_bend = value(v)
            if not np.isfinite(f):
                return None
            gap = rows[on] @ v + offset[on]
            return (
                left + drop,
                slope @ scale,
                bend @ scale,
                f_slope @ scale,
                f_bend @ scale,
                gap,
            )

        for _ in range(_STEPS):
            now = at(y)
            for _ in range(30):
                if now is not None and now[0] > -4 * drop:
                    break
                y = 0.5 * (before + y)
                now = at(y)
            if now is None:
                return None
            left, slope, bend, a, a_bend, gap = now
            size = float(np.linalg.norm(a))
            if np.isnan(m):
                m = float(np.linalg.norm(a) / np.linalg.norm(slope))
            off = a + m * slope + n @ held
            short = max(
                np.linalg.norm(off) / size,
                abs(left) / drop,
                np.max(np.abs(gap) / np.linalg.norm(held, axis=1), initial=0),
            )
            if short <= _MET or (short <= _TOLERANCE and short > last / 4):
                return (y, m, n) if m > 0 else None
            last = short
            full = np.zeros((k + 1 + more, k + 1 + more))
            full[:k, :k] = -(a_bend.T @ a_bend) - m * (bend.T @ bend)
            full[:k, k] = full[k, :k] = slope
            full[:k, k + 1 :] = held.T
            full[k + 1 :, :k] = held
            try:
                step = np.linalg.solve(full, -np.r_[off, left, gap])
            except np.linalg.LinAlgError:
                return None
            if not np.all(np.isfinite(step)):
                return None
            before, y = y, y + step[:k]
            m, n = max(m + step[k], 0.1 * m), n + step[k + 1 :]
        return None

    def _along_limits(self, start: npt.NDArray) -> npt.NDArray | None:
        """Where the log-likelihood is greatest inside the support, from
        ``start`` inside it: by Newton's steps, each cut short at the first
        limit it meets, which is then kept to until the likelihood would rise
        away from it. ``None`` where they do not settle. It is concave, and
        the limits linear: where its slope is a sum of those of the limits it
        is at, less their sign, none of its shares below 0, there is no
        higher.

        How near that is, is read from the slope: by how much it says that a
        step along the limits would raise the likelihood. The length of a
        step says nothing where the likelihood is all but straight."""
        rows, offset = self.limits
        own = np.vstack([self.failed[0], self.ended[0]])
        own_offset = np.r_[self.failed[1], self.ended[1]]
        on: list[int] = []
        v, (now, slope, bend) = start, self.log_likelihood(start)
        worst = now
        with np.errstate(all="ignore"):
            for _ in range(2 * _STEPS):
                # (in units in which each moves the likelihood by about 1: by
                # its curvature, or by its slope where that is next to none)
                size = 1.0 / np.maximum(
                    np.linalg.norm(bend, axis=0), np.abs(slope)
                )
                if not np.all(np.isfinite(size)):
                    return None
                held, uphill = rows[on] * size, slope * size
                wide = np.linalg.norm(held, axis=1)
                q, r = np.linalg.qr((held / wide[:, None]).T, mode="complete")
                free = q[:, len(on) :]
                # Only along the limits that it is at: it stays on them
                over = bend * size @ free
                curved = over.T @ over + _STRAIGHT * np.eye(free.shape[1])
                along = np.linalg.solve(curved, free.T @ uphill)
                rise = float(along @ (free.T @ uphill))
                step = free @ along * size
                if not (np.isfinite(rise) and np.all(np.isfinite(step))):
                    return None
                if rise < _STILL:
                    shares = np.linalg.solve(
                        r[: len(on)], -(q[:, : len(on)].T @ uphill)
                    )
                    least = -1e-12 * np.linalg.norm(uphill)
                    if on and shares.min() < least:
                        del on[int(np.argmin(shares))]
                        continue
                    # (just inside those that it is at, at a loss of no more
                    # than that share of what it is above the start)
                    inside = min(1e-12, 1e-11 / max(now - worst, 1e-300))
                    end = v + inside * (start - v)
                    if np.any(rows @ end + offset < 0):
                        return None
                    # (and that is all: no place inside is higher than the end
                    # by more than the shares times the room left to each)
                    left = float(
                        shares @ ((rows[on] @ end + offset[on]) / wide)
                    )
                    level = self.log_likelihood(end)[0]
                    near = left <= _TOLERANCE and level >= now - _TOLERANCE
                    return end if near else None
                falls, room = rows @ step, rows @ v + offset
                falls[on] = 0.0
                to = np.where(falls < 0, np.maximum(room, 0) / -falls, np.inf)
                first = int(np.argmin(to)) if to.size else 0
                t = min(1.0, float(to[first])) if to.size else 1.0
                if t < 1 and _new_to(rows[on], rows[first]):
                    then = self.log_likelihood(v + t * step)
                    # (not at a failure's own: the likelihood is 0 there)
                    clear = np.all(
                        own @ (v + t * step) + own_offset
                        > (1 - _ROOM) ** 2 * (own @ v + own_offset)
                    )
                    if clear and then[0] >= now:
                        v, on = v + t * step, [*on, first]
                        now, slope, bend = then
                        continue
                t *= 1.0 if t == 1 else _ROOM
                then = self.log_likelihood(v + t * step)
                while not then[0] >= now:
                    t /= 2
                    if t < 1e-6:
                        return None
                    then = self.log_likelihood(v + t * step)
                v = v + t * step
                now, slope, bend = then
        return None

    def settle(self, quick: bool = False) -> bool:
        """Put the estimate where the likelihood is greatest over the free
        parameters inside the support, and whether that was found. ``quick``
        tries :meth:`_along_limits` first: only the slices of a search ask
        for it, so that no fit changes with it."""
        rows, offset = self.limits

        def barrier(v: npt.NDArray, steep: float) -> tuple:
            gap = rows @ v + offset
            level, slope, bend = self.log_likelihood(v)
            if not (np.all(gap > 0) and np.isfinite(level)):
                return -np.inf, slope, bend, gap
            scaled = rows / gap[:, None]
            return (
                steep * level + float(np.sum(np.log(gap))),
                steep * slope + np.sum(scaled, axis=0),
                np.vstack([np.sqrt(steep) * bend, scaled]),
                gap,
            )

        if self.start is None:
            return False
        if quick:
            v = self._along_limits(self.start)
            if v is not None:
                self.estimate[self.free] = v
                return True
        found = _by_barriers(barrier, self.start, len(rows))
        if found is None:
            return False
        self.estimate[self.free] = found[0]
        return True

    def _unit(self, to: npt.NDArray, crit: float) -> float:
        """About how far the linear function ``to @ v`` moves over the region:
        as far as it would were the likelihood quadratic, or, along what it
        falls from the estimate on a limit of the support, a line."""
        _, slope, bend = self.log_likelihood(self.estimate[self.free])
        drop = 2 * max(self.drop(crit), 0.0)
        steep = np.max(np.abs(slope)) > 1e-6 * np.max(np.abs(self.lived))
        if drop > 0 and steep:
            bend = np.vstack([bend, slope / np.sqrt(drop)])
        reach = np.linalg.norm(finite_pinv(bend.T) @ to)
        return float(np.sqrt(drop) * reach)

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
        if not np.any(to) or not self.drop(crit) > _POINT:
            return self.estimate, False
        if not np.all(np.isfinite(to)):
            return None, False
        about, unit = self.estimate[self.free], self._unit(to, crit)
        if unit == 0:
            # (two directions that cancel: it is the same all over the region)
            return self.estimate, False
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
            return min(found[side], 1e6 * H) - H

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
        negative there (``inf`` and ``-inf`` where there are none).

        It rises with ``h`` and falls with ``H``, and its log is concave in
        the two: the greatest is a convex programme, and the least is on the
        edge of the region towards a low ``h`` and a high ``H``."""
        h, H = self.reads_h([t], row)[0], self.reads_H([t], row)[0]
        low = high = np.nan
        if want[0]:
            low = 0.0 - self.low_density(t, row, crit).greatest()
        if want[1]:

            def value(theta: npt.NDArray) -> float:
                rate = max(float(h @ theta), 0.0)
                return rate * float(np.exp(-max(float(H @ theta), 0.0)))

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

            also = self._least_of(h, H, t)
            high = self._greatest(log_density, value, crit, also)
        return low, high

    @staticmethod
    def _least_of(h: npt.NDArray, H: npt.NDArray, t: float) -> npt.NDArray:
        """Which of a hazard and a cumulative hazard at the time ``t``, by
        what each reads, is the first to be negative."""
        return h if h[0] * t <= H[0] else H / t

    def low_density(self, t: float, row: npt.NDArray, crit: float) -> Edge:
        """The density, less its sign, over the edge of the region towards a
        low ``h`` and a high ``H`` at the time and the covariate row."""
        h, H = self.reads_h([t], row)[0], self.reads_H([t], row)[0]

        def value(theta: npt.NDArray) -> tuple[float, tuple[float, float]]:
            rate = max(float(h @ theta), 0.0)
            if rate == 0:
                return 0.0, (1.0, 0.0)
            # (less the log of the density is convex in h and H)
            density = rate * float(np.exp(-max(float(H @ theta), 0.0)))
            return -density, (1.0 / rate, 1.0)

        return Edge(self, -h, H, value, crit, self._least_of(h, H, t))

    def mean(
        self,
        row: npt.NDArray,
        crit: float,
        want: tuple[bool, bool],
        until: float = np.inf,
    ) -> tuple[float, float]:
        """The least and the greatest mean life over the region at the
        covariate row, or the mean restricted to ``until``. Of the parameters
        whose hazard is negative at no time up to ``until`` there: the others
        have no mean.

        ``int exp(-w G(t) - t b) dt``, ``b = beta'z``, falls with ``w`` and
        with ``b`` and its log is convex in the two: the least is a convex
        programme, and the greatest is on the edge of the region towards a
        low ``w`` and a low ``b``."""
        low = high = np.nan
        if want[0]:
            w, b = self._reads_mean(row)
            axes = np.vstack([w, b])[:, self.free]
            held = self.estimate.copy()
            held[self.free] = 0.0
            rest = np.array([held[0], float(b @ held)])
            if not np.any(axes[1]) and rest[1] == 0:
                if _log_mean(self.baseline, 1.0, 0.0, until)[0] == np.inf:
                    # The covariates add nothing there, and the baseline's
                    # hazard comes to an end: some units never fail, whatever
                    # there is of it
                    return np.inf, np.inf

            def log_mean(v: npt.NDArray) -> tuple:
                own_w, own_b = axes @ v + rest
                f, slope, root = _log_mean(self.baseline, own_w, own_b, until)
                return -f, slope @ axes, root @ axes

            also = self._least_h(row, until)
            mean_of = self._mean_of(row, crit, until)
            low = self._greatest(
                log_mean, lambda theta: mean_of(theta)[0], crit, also
            )
            low = np.inf if low == -np.inf else low
        if want[1]:
            high = self.high_mean(row, crit, until).greatest()
        return low, high

    def high_mean(self, row: npt.NDArray, crit: float, until: float) -> Edge:
        """The mean at the covariate row over the edge of the region towards
        a low ``w`` and a low ``b``."""
        w, b = self._reads_mean(row)
        return Edge(
            self,
            -w,
            -b,
            self._mean_of(row, crit, until),
            crit,
            self._least_h(row, until),
        )

    def _reads_mean(self, row: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        w = np.eye(1, self.estimate.size)[0]
        return w, np.r_[0.0, np.asarray(row, dtype=float).ravel()]

    def _least_h(self, row: npt.NDArray, until: float) -> npt.NDArray:
        """What the least hazard at the covariate row up to ``until`` reads:
        a baseline's is at one end or the other."""
        at_0, at_end = self.reads_h([0.0, until], np.vstack([row, row]))
        return at_0 if at_0[0] <= at_end[0] else at_end

    def _mean_of(
        self, row: npt.NDArray, crit: float, until: float
    ) -> Callable[[npt.NDArray], tuple[float, tuple[float, float]]]:
        """The mean at the covariate row, up to ``until``, at parameters, and
        how fast its log falls with ``w`` and with ``b`` there."""
        w, b = self._reads_mean(row)
        least = self._least_h(row, until)
        small = [
            2 * _ENOUGH * self._unit(a[self.free], crit) for a in (w, b, least)
        ]
        at_0, at_end = self.baseline.g(np.array([0.0, until]))

        def at(theta: npt.NDArray) -> tuple[float, tuple[float, float]]:
            # (none of one or the other, to within the search's tolerance: a
            # unit can then have a hazard that comes to an end)
            own_w, own_b = float(theta[0]), float(b @ theta)
            own_w = own_w if own_w > small[0] else 0.0
            own_b = own_b if abs(own_b) > small[1] else 0.0
            if at_0 == at_end and float(least @ theta) <= small[2]:
                # (a constant hazard that the covariates take all of)
                own_w = own_b = 0.0
            log, falls, _ = _log_mean(self.baseline, own_w, own_b, until)
            mean = float(min(np.exp(log), until))
            return mean, (float(falls[0]), float(falls[1]))

        return at

    def _greatest(
        self,
        log_value: Callable[[npt.NDArray], tuple],
        value: Callable[[npt.NDArray], float],
        crit: float,
        also: npt.NDArray,
    ) -> float:
        """``value`` where the concave ``log_value`` is greatest over the
        region; ``-inf`` where ``also`` leaves none of it (:meth:`allows`),
        and ``nan`` where it is not found."""
        if not self.allows(crit, also):
            return -np.inf
        if not self.drop(crit) > _POINT:
            return value(self.estimate)
        _, slope, _ = log_value(self.estimate[self.free])
        unit = max(self._unit(slope, crit), 1e-3)
        found = self._climb(log_value, unit, crit, also)
        if found is None:
            return np.nan
        theta = self.estimate.copy()
        theta[self.free] = found[0]
        return value(theta)


class Edge:
    """A function that a region's ``one'theta`` and ``two'theta`` both raise,
    over the edge of the region between those two directions. Its log (or, of a
    negative one, that of its size, less its sign) is convex in the two, so
    its greatest is on that edge.

    ``value(theta)`` is the function and its slope in the two, to a multiple.
    From any point the furthest the region goes in the direction of the slope
    there is no lower (the function is above its tangent, which rises), so the
    steps from one to the next climb to where they stay. They are taken from
    points all along the edge, as there can be a highest about more than one.
    (That the highest of all is climbed to from one of those points is not
    proven: a convex function can have more tops than are looked about. It is
    tested beside a look all round the edge.)
    ``also`` is as :meth:`LinearRegion.furthest`'s."""

    def __init__(
        self,
        region: LinearRegion,
        one: npt.NDArray,
        two: npt.NDArray,
        value: Callable[[npt.NDArray], tuple[float, tuple[float, float]]],
        crit: float,
        also: npt.NDArray,
    ) -> None:
        self.region, self.one, self.two = region, one, two
        self.value, self.crit, self.also = value, crit, also
        self.empty = not region.allows(crit, also)
        self.size = [
            max(region._unit(a[region.free], crit), 1e-300) for a in (one, two)
        ]

    def at(self, turn: float) -> tuple[float, float]:
        """The value at the furthest point in a direction between the two (at
        0 and 1), and the direction of the slope there; ``-inf`` where
        ``also`` leaves none of the region (:meth:`LinearRegion.allows`), and
        ``nan`` where the point is not found."""
        if self.empty:
            return -np.inf, turn
        angle = 0.5 * np.pi * min(max(turn, 1e-7), 1 - 1e-7)
        theta = self.region.furthest(
            np.cos(angle) * self.one / self.size[0]
            + np.sin(angle) * self.two / self.size[1],
            self.crit,
            self.also,
        )
        if theta is None:
            return np.nan, turn
        value, (first, second) = self.value(theta)
        slope = np.arctan2(second * self.size[1], first * self.size[0])
        return value, float(slope / (0.5 * np.pi))

    def climb(self, value: float, turn: float) -> tuple[float, float]:
        """The value at the top from the point with ``value``, whose slope is
        in the direction ``turn``, and the direction it is furthest in. The
        steps can shorten slowly: one to where they would all lead is tried
        first, and taken where it is higher."""
        if not np.isfinite(value):
            return value, turn
        last = np.nan
        for _ in range(100):
            then, slope = self.at(turn)
            if not np.isfinite(then):
                return then, turn
            if then <= value + 1e-12 * abs(value):
                break
            value, step = then, slope - turn
            share, turn, last = step / last, slope, step
            if 0.1 < share < 1:
                ahead = turn + step * share / (1 - share)
                far, slope = self.at(ahead)
                if far > value:
                    value, turn, last = far, slope, slope - ahead
        return max(value, then), turn

    def sweep(self, n: int) -> list[tuple[float, float]]:
        """:meth:`at` ``n`` directions between the two, closer together
        towards either."""
        turns = np.sin(np.linspace(0, 0.5 * np.pi, n)) ** 2
        return [self.at(float(turn)) for turn in turns]

    def tops(
        self, points: list[tuple[float, float]], most: int
    ) -> list[tuple[float, float]]:
        """The tops climbed to from the highest ``most`` of ``points`` that
        are not the same."""
        out: list[tuple[float, float]] = []
        left = sorted(points, key=lambda at: -finite(at[0]))
        while left and len(out) < most:
            first = left[0]
            left = [at for at in left if abs(at[1] - first[1]) > 1e-9]
            out.append(self.climb(*first))
        return out

    def greatest(self) -> float:
        """The greatest value; ``nan`` where it is not found."""
        points = self.sweep(_DIRECTIONS)
        if np.any(np.isnan([value for value, _ in points])):
            return np.nan
        return float(np.max([value for value, _ in self.tops(points, 4)]))


def finite(value: float) -> float:
    """``value`` for a search that takes no infinite one."""
    return float(np.nan_to_num(value, nan=1e300, posinf=1e300, neginf=-1e300))


def _key(a: npt.NDArray, crit: float, also: npt.NDArray | None) -> tuple:
    return a.tobytes(), float(crit), b"" if also is None else also.tobytes()


def _new_to(rows: npt.NDArray, row: npt.NDArray) -> bool:
    """Whether the ``row``, of length 1, is well off what ``rows`` span."""
    if not len(rows):
        return True
    q, _ = np.linalg.qr(rows.T)
    return bool(np.linalg.norm(row - q @ (q.T @ row)) > 1e-4)


def _by_barriers(
    barrier: Callable[[npt.NDArray, float], tuple],
    v: npt.NDArray,
    limits: int,
) -> tuple[npt.NDArray, float] | None:
    """Where ``barrier(v, steep)``, ``steep`` times a function plus the logs
    of the room to ``limits`` limits, leads as it steepens, from ``v``, and
    how far below the function's greatest it can still be: its own maximum is
    within ``limits / steep`` of it. Rounding can stop the last ones: what the
    one before found stands where it is near enough, and ``None`` where not
    even that is."""
    steep, more, found, within = 1.0, _STEEPER, v, np.inf
    while within > _TOLERANCE:
        then = min(steep, limits / _TOLERANCE)
        v, settled = _newton(lambda v, s=then: barrier(v, s), found)
        if settled:
            found, within, steep = v, limits / then, then * more
        elif more > _LEAST_STEEPER and within < np.inf:
            # (too far at once: it can creep along the edge of the region)
            more = np.sqrt(more)
            steep = more * limits / within
        else:
            break
    return None if within > _ENOUGH else (found, within)


class _NotFound(Exception):
    """An extreme that a search over time needs was not found."""


def baseline_is_constant(baseline: Baseline) -> bool:
    """Whether the baseline's hazard is the same at every time."""
    return baseline is BASELINES["Exponential"]


def _log_mean(
    baseline: Baseline, w: float, b: float, until: float
) -> tuple[float, npt.NDArray, npt.NDArray]:
    """The log of ``int_0^until exp(-w G(t) - b t) dt``, less its slope in
    ``w`` and ``b`` (the means of ``G`` and ``t`` under what is integrated)
    and the root of its curvature (their covariance)."""
    G = baseline.G

    def H(t: float) -> float:
        # (either can be infinite far out, where the other is 0)
        spent = float(w * G(np.asarray(t))) if w > 0 else 0.0
        return spent + (b * t if b != 0 else 0.0)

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
    # Panels that halve towards 0, and about a rise of the baseline
    edges = end * _HALVES
    if baseline.rise is not None:
        middle, width = baseline.rise(w)
        edges = np.unique(np.r_[edges, middle + width * _ABOUT])
        edges = edges[(edges >= 0) & (edges <= end)]
    size = np.diff(edges)[:, None]
    t = (edges[:-1, None] + size * _NODES).ravel()
    each = np.stack([G(t), t])
    log_s = -(w * each[0] + b * each[1])
    top = float(np.max(log_s))
    share = (size * _WEIGHTS).ravel() * np.exp(log_s - top)
    total = float(np.sum(share))
    share = share / total
    about = each @ share
    apart = (each - about[:, None]) * np.sqrt(share)
    root = np.linalg.qr(apart.T, mode="r")
    return top + float(np.log(total)), about, root


#: Gauss-Legendre nodes and weights on [0, 1], the edges of the panels they
#: are used on, and those about a rise, in widths of it.
_NODES, _WEIGHTS = (
    (x + 1) / 2 if i == 0 else x / 2
    for i, x in enumerate(np.polynomial.legendre.leggauss(16))
)
_HALVES = np.r_[0.0, 2.0 ** np.arange(-30, 1)]
_ABOUT = np.r_[-(2.0 ** np.arange(5, -1, -1)), 0.0, 1.0, 2.0, 3.0, 4.0]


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
