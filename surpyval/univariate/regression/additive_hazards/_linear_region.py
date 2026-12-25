"""The likelihood-ratio bounds of an additive hazards model whose hazard is
linear in its parameters.

With an Exponential baseline the hazard at a covariate row,
``h = rate + beta'z``, and its integral, ``H = x h``, are linear in the
parameters. Its log-likelihood, a sum of ``log h`` and ``-H`` (and of
``log(1 - exp(-H))``, for a life known to end before a time or between two),
is then concave, and the limits of its support, ``h >= 0`` and ``H >= 0`` at
the observations, are linear: the likelihood region is convex. The extreme
over it of anything linear in the parameters is a convex programme, with one
answer wherever it is looked for from, and the barrier method that finds it
says how far from it it can still be (Boyd & Vandenberghe 2004, ch. 11).

The searches of the other models walk the region from the estimate. Where
the fit is on the edge of its support, or the region comes up to it, they
could stop at the first limit they met, short of the region's extreme, on
some fits with no warning.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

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


def linear_region(search: Any) -> LinearRegion | None:
    """The :class:`LinearRegion` of a regression model's likelihood-ratio
    ``search``, or ``None`` where its hazard is not linear in the parameters,
    or its likelihood is not concave (lives seen only if they ended before a
    time), or no point is known to be inside its support."""
    if not search.fitted._is_additive():
        return None
    if baseline_kind(search.dist) != "Exponential":
        return None
    if np.any(np.isfinite(search.surv_data.x_tr)):
        return None
    region = LinearRegion(search)
    return region if region.usable else None


class LinearRegion:
    """The likelihood region of ``search`` (its estimate, data and parameters
    held), over the rate and the coefficients."""

    def __init__(self, search: Any) -> None:
        data = search.surv_data
        self.estimate = np.asarray(search.params, dtype=float)
        self.free = np.asarray(search._free(), dtype=int)
        held = self.estimate.copy()
        held[self.free] = 0.0

        def split(rows: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
            # What each row reads of the free parameters, and of the rest
            return rows[:, self.free], rows @ held

        def H(x: npt.NDArray, Z: npt.NDArray) -> npt.NDArray:
            return x[:, None] * _hazard(Z)

        # log h at the failures; log(1 - exp(-u)) of a cumulative hazard, or
        # of one over an interval; and what is linear in the parameters
        self.failed, self.n_failed = split(_hazard(data.Z_o)), data.n_o
        first = np.nan_to_num(np.asarray(data.x_il, dtype=float))
        over = H(np.asarray(data.x_ir, dtype=float) - first, data.Z_i)
        self.ended = split(np.vstack([H(data.x_l, data.Z_l), over]))
        self.n_ended = np.concatenate([data.n_l, data.n_i])
        entry = np.asarray(data.x_tl, dtype=float)
        entry = np.where(np.isfinite(entry), entry, 0.0)
        total = (
            data.n_o @ H(data.x_o, data.Z_o)
            + data.n_r @ H(data.x_r, data.Z_r)
            + data.n_i @ H(first, data.Z_i)
            - data.n_t @ H(entry, data.Z_t)
        )
        self.lived = total[self.free]
        limits = [np.eye(1, held.size)]
        for x, Z, observed in search.fitted.model._observed_points(data):
            limits.append(H(np.asarray(x, dtype=float), Z))
            if observed:
                limits.append(_hazard(Z))
        rows, offsets = split(np.vstack(limits))
        length = np.linalg.norm(rows, axis=1)
        some = length > 0
        rows = np.column_stack([rows, offsets])[some] / length[some, None]
        rows = np.unique(rows, axis=0)
        self.limits = rows[:, :-1], rows[:, -1]
        self.start = self._inside_support()
        self.usable = self.start is not None and bool(self.free.size)
        self._found: dict[tuple, float] = {}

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
        """A point with every limit clear: the estimate with its rate raised
        by the failures over the time at risk, or, where the rate is held,
        no effect of the covariates; ``None`` where that is not one."""
        rows, offset = self.limits
        middle = self.estimate[self.free]
        if 0 in self.free:
            raised = float(np.sum(self.n_failed) + np.sum(self.n_ended))
            middle = middle + np.where(self.free == 0, raised, 0.0) / max(
                float(self.lived[0]), np.finfo(float).tiny
            )
        else:
            middle = np.zeros(self.free.size)
        return middle if np.all(rows @ middle + offset > 0) else None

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

    # -- the extreme of a linear function ----------------------------------

    def most(self, a: npt.NDArray, crit: float) -> float:
        """The greatest value over the region at the critical value ``crit``
        of ``a'theta``, ``a`` over every parameter; ``nan`` where the search
        for it does not end. (Kept: every bound at a covariate row is read
        from the same two.)"""
        a = np.asarray(a, dtype=float)
        key = (a.tobytes(), float(crit))
        if key not in self._found:
            self._found[key] = self._most(a, crit)
        return self._found[key]

    def _most(self, a: npt.NDArray, crit: float) -> float:
        at_estimate = float(a @ self.estimate)
        to = a[self.free]
        if not np.any(to) or not crit > 0:
            return at_estimate
        about = self.estimate[self.free]
        top, _, bend = self.log_likelihood(about)
        floor = top - 0.5 * crit
        v = self._inside_region(floor, 0.5 * crit)
        if v is None:
            return np.nan
        rows, offset = self.limits
        # The unit: how far the function moves over the region, were the
        # likelihood quadratic
        unit = float(
            np.sqrt(crit) * np.linalg.norm(np.linalg.pinv(bend.T) @ to)
        )
        if not (np.isfinite(unit) and unit > 0):
            return np.nan

        def barrier(v: npt.NDArray, steep: float) -> tuple:
            gap = rows @ v + offset
            value, slope, bend = self.log_likelihood(v)
            left = value - floor
            room = np.append(gap, left)
            if not np.all(room > 0):
                return -np.inf, slope, bend, room
            slope, scaled = slope / left, rows / gap[:, None]
            return (
                steep * (to @ (v - about)) / unit
                + np.log(left)
                + float(np.sum(np.log(gap))),
                steep * to / unit + slope + np.sum(scaled, axis=0),
                np.vstack([bend / np.sqrt(left), slope, scaled]),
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
        if within > _ENOUGH:
            return np.nan
        value = at_estimate + float(to @ (found - about))
        # (a limit of the support is met to within the tolerance)
        return value if abs(value) > 10 * within * unit else 0.0

    def ends(
        self, a: npt.NDArray, crit: float, want: tuple[bool, bool]
    ) -> tuple[float, float]:
        """The least and the greatest value of ``a'theta`` over the region
        (``nan`` for one not asked for)."""
        return (
            0.0 - self.most(-a, crit) if want[0] else np.nan,
            self.most(a, crit) if want[1] else np.nan,
        )

    def hazard(
        self, row: npt.NDArray, crit: float, want: tuple[bool, bool]
    ) -> tuple[float, float]:
        """The least and the greatest hazard over the region at the (centred)
        covariate row, as :meth:`ends`. A negative one is outside the
        model's support."""
        return self.ends(_hazard(np.reshape(row, (1, -1)))[0], crit, want)

    def time(
        self,
        H: float,
        row: npt.NDArray,
        crit: float,
        want: tuple[bool, bool],
    ) -> tuple[float, float]:
        """The least and the greatest time over the region at which the
        cumulative hazard at the covariate row reaches ``H``: ``inf`` where
        the region holds a hazard of 0 there (the mean life is that of
        ``H = 1``)."""
        low, high = self.hazard(row, crit, want[::-1])
        low, high = (
            np.nan if np.isnan(h) else H / h if h > 0 else np.inf
            for h in (high, low)
        )
        return (0.0, 0.0) if H == 0 else (low, high)


def _hazard(Z: npt.ArrayLike) -> npt.NDArray:
    """What the hazard at each covariate row reads of each parameter."""
    Z = np.asarray(Z, dtype=float)
    return np.column_stack([np.ones(len(Z)), Z])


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
