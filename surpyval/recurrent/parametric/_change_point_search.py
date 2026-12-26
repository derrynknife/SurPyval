"""The best time of an unknown change: the search behind ``ChangePoint``
with ``tau`` left out.

A failure at ``tau`` itself counts before the change (``ChangePoint``'s
convention). So the log-likelihood, at its greatest over the model's
parameters, is a smooth function of ``tau`` between two failures, and jumps
as ``tau`` passes one, which then moves from the later rate to the earlier.
The stretch from one failure to the next has two ends of its own: a change
just *after* the first failure (``tau`` is its time) and one just *before*
the second (``tau`` is the last number below its time). Either can be the
best time of all: a rate that rises is best said to rise just before the
first of the quicker failures, one that falls to fall just after the last of
them.

For every curve of the package one of the two ends is the best time of its
stretch, on a system watched without a break. The curve is ``a G(b u)``, or a
power of ``u``, on the clock ``u(x) = x`` up to ``tau`` and ``tau + ratio (x -
tau)`` after it. The logarithm of its rate ``g`` has a slope ``h(u)`` that
does not rise with ``u``, or is below 0 throughout. At a peak inside a stretch
(but for a ``ratio`` of 1, no change, which is as good at any time) the slopes
of the log-likelihood in ``tau``, ``log(ratio)`` and ``log(b)`` are all 0:

.. code-block:: text

    late failures:  sum h(u_i)                    = a g(u(T))
    late failures:  sum (1 + (u_i - tau) h(u_i))  = a g(u(T)) (u(T) - tau)
    all failures:   sum (1 + u_i h(u_i))          = a g(u(T)) u(T)

(less ``a g(s) s`` in the last for a system watched from ``s``). ``tau`` times
the first and the second make the late failures' part of the third its whole
right side, which leaves ``sum (1 + x_i h(x_i)) <= 0`` over the early
failures. But by the first line ``h`` is above 0 at one late failure at
least, and so at every early one, whose ``u`` is less: each term is above 1.
There is no such peak. Nor is there one at the edge of the family, where the
likelihood is highest in a limit of its curves (a constant rate or a power of
``u``, a ``CoxLewis`` for an ``InflectionS`` with ``psi`` to infinity): each
limit is a curve of the same kind, and what is said of the slopes holds for it.
(The time watched has no break: where it has one ``tau`` is not estimated.) A
curve of the user's own need not be of this kind, and is searched inside the
stretches too.

This is said of peaks. Where the likelihood has no highest point
(``_NO_HIGHEST_POINT``), a time inside a stretch can have a higher likelihood
than either end at a ratio below 1,000 (by up to 8.9 in one history), on the
way up as the ratio goes on to infinity. That is no peak, and is not what the
fit reports.

For a constant rate the likelihood at each end is in closed form: with
``n_1`` failures over the time ``E_1`` watched before the change and ``n_2``
over ``E_2`` after it, ``n_1 log(n_1 / E_1) + n_2 log(n_2 / E_2) - n``. So the
best change is found exactly.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.ndimage import maximum_filter
from scipy.optimize import brentq, minimize

from surpyval.recurrent._bounded import unconstraining_maps
from surpyval.utils.no_maximum import NoFiniteMaximumError

from ._change_point_region import (
    _AMPLITUDE,
    _MOVED,
    _RESOLVED,
    _kind,
    _shapes,
)
from .crow_amsaa import CrowAMSAA

#: The fewest failures (at different times) on each side of the change.
MIN_SIDE = 3
#: The most stretches between failures whose best curves are all searched
#: for from the start. Where there are more, some are, ``_STRIDE`` apart
#: (:meth:`ChangeTimes._spread`), and the others are read at the curves in
#: between: a value that the stretch's own best curve is at least as high as.
#: The ones that come within ``_WITHIN`` of the highest are then climbed too.
MAX_STRETCHES = 200
_STRIDE = 0.1
_WITHIN = 2.0
#: The most groups of failures that the grid is read at.
_GROUPS = 250
#: How many stretches are looked at more closely.
PEAKS = 3
#: The most numbers that one table of a reading holds (times by failures).
_TABLE = 2_000_000
#: The ratios of the grid, in logarithms, and how many times steeper than
#: the grid of a fit with ``tau`` given (``_shapes``) its curves can be.
_LOG_RATIOS = np.linspace(-6.0, 6.0, 21)
_STEEPER = (3.0, 10.0)
#: Two starts further apart than this in a coordinate can lead to two peaks.
_APART = 0.6
#: The base models whose likelihood with an unknown change has no highest
#: point (a ``Duane`` is a ``CrowAMSAA``). As ``ratio`` goes to infinity their
#: curve starts afresh at ``tau`` with an infinite rate there, ``1 / (x -
#: tau)`` or a power of it. So a failure just after ``tau`` adds
#: ``log(ratio)``, and the rest take less: ``n log(log(ratio))`` for
#: ``MusaOkumoto``, ``beta (n_1 + 1) log(ratio)`` for the power law, which is
#: less for a small ``beta``. The first gains only past a ``ratio`` of about
#: ``e**n``, over 1,000 for 7 failures, the fewest there can be: the usual
#: estimate is the best peak with a ratio below that.
#: ``InflectionS`` tends to the rate ``1 / (kappa + u)**2``, as ``psi`` goes to
#: -1 and ``b`` to 0. With it each failure just after ``tau`` adds
#: ``log(ratio)`` and each later one takes it away: it has no highest point
#: either where more failures are tied at an allowed time than come after it.
_NO_HIGHEST_POINT = ("MusaOkumoto", "CrowAMSAA")
_MOST = float(np.log(1000.0))
#: The step of the central differences of a climb, the rounds it has at
#: most, and the gain in log-likelihood at which it is over.
_WIDTH = 1e-3
_ROUNDS = 80
_SETTLED = 1e-11


def failures(data: Any) -> npt.NDArray:
    """The different failure times of one system, refused where ``tau``
    cannot be estimated from the data."""
    if np.ndim(data.x) != 1 or np.any((data.c != 0) & (data.c != 1)):
        raise ValueError(
            "Estimating tau needs each failure's time: the data are "
            "counts in periods. Give tau (ChangePoint(model, tau=...)), "
            "at the boundary of two periods."
        )
    if np.unique(data.i).size != 1:
        raise ValueError(
            "Estimating tau is for one system's failures, watched without a "
            "break; the data have {} systems, or windows of one. Give tau, "
            "or fit each system.".format(np.unique(data.i).size)
        )
    events = np.unique(np.asarray(data.x, dtype=float)[data.c == 0])
    if events.size < 2 * MIN_SIDE + 1:
        raise ValueError(
            "Estimating tau needs at least {} failures at different "
            "times ({} on each side of the change); the data have "
            "{}.".format(2 * MIN_SIDE + 1, MIN_SIDE, events.size)
        )
    return events


class ChangeTimes:
    """The log-likelihood of a base model with a change at ``tau``, at its
    greatest over the other parameters, as a function of ``tau``, on one
    system's failure times.

    ``start`` is where the search over the parameters starts for a base model
    with no closed form for its amplitude (one of the user's own), and
    ``init`` one more start for any (the base model's parameters and
    ``ratio``).
    """

    def __init__(
        self, base: Any, data: Any, start: Any = None, init: Any = None
    ) -> None:
        self.base = base
        self.kind = _kind(base)
        # The curve that is searched: a Duane one as the power law it is,
        # whose scale is a time. (Its own, about 1 / T**alpha, can be too
        # small a number in the data's unit of time.)
        self._curve = base
        self._duane = self.kind == "Duane"
        if self._duane:
            self._curve, self.kind = CrowAMSAA, "CrowAMSAA"
            if init is not None:
                alpha, _, ratio = np.asarray(init, dtype=float)
                init = (1.0, alpha, ratio)
        events = failures(data)
        s = data.split_for_nhpp_likelihood()
        if np.size(s["sel_to"]) or np.size(s["gap_to"]):
            raise ValueError(
                "Estimating tau is not available with right truncation "
                "(tr): give tau (ChangePoint(model, tau=...))."
            )
        self.x = np.sort(np.asarray(s["x_o"], dtype=float))
        # The failures, and groups of neighbours at their mean time, which
        # is near enough to find the peaks of the grid by
        groups = np.array_split(self.x, min(_GROUPS, self.x.size))
        self._times = (
            np.array([np.mean(group) for group in groups]),
            np.array([group.size for group in groups], dtype=float),
        )
        # The edges of the time watched, 1 where it starts and -1 where it
        # ends (one failure's end is the next one's start): the expected
        # failures are minus the sum of sign * Lambda(edge).
        begins = np.concatenate([s["x_o_prev"], s["x_right_prev"]])
        ends = np.concatenate([s["x_o"], s["x_right"]])
        times, at = np.unique(
            np.concatenate([begins, ends]), return_inverse=True
        )
        net = np.bincount(at[: begins.size], minlength=times.size)
        net = net - np.bincount(at[begins.size :], minlength=times.size)
        self.edges = times[net != 0]
        self.signs = net[net != 0].astype(float)
        self.last = float(times[-1])
        first = np.arange(MIN_SIDE - 1, events.size - MIN_SIDE)
        #: Each stretch's two ends: a change just after a failure, and just
        #: before the next one.
        self.stretches = np.column_stack(
            [events[first], np.nextafter(events[first + 1], 0.0)]
        )
        self._closed = self.kind == "HPP"
        self.no_highest_point = self.kind in _NO_HIGHEST_POINT
        if self.kind == "InflectionS":
            at = events[first + 1]
            tied = np.searchsorted(self.x, at, "right") - np.searchsorted(
                self.x, at
            )
            later = self.x.size - np.searchsorted(self.x, at, "right")
            self.no_highest_point = bool(np.any(tied > later))
        self._known = self.kind in _AMPLITUDE
        self._start = start
        if self._known and not self._closed:
            k = _AMPLITUDE[self.kind][0]
            shapes = _shapes(self.kind, self.last)
            self._unit = shapes[0][k]
            if self.kind == "CrowAMSAA":
                self._unit = self.last
            self._shape_at = [j for j in range(len(shapes[0])) if j != k]
            if self.kind in ("CoxLewis", "InflectionS"):
                # (their rates can rise more steeply still)
                most = max(shape[1] for shape in shapes)
                shapes += [
                    (shape[0], shape[1] * k, *shape[2:])
                    for shape in shapes
                    for k in _STEEPER
                    if abs(shape[1]) == most
                ]
            #: The grid: a row of coordinates to a place, and its shape as an
            #: array over the coordinates, each in order.
            self._grid = np.array(
                [
                    self._coordinates(np.array([*shape, np.exp(r)]))
                    for shape in shapes
                    for r in _LOG_RATIOS
                ]
            )
            self._grid = self._grid[np.lexsort(self._grid.T[::-1])]
            self._sides = [
                np.unique(np.round(column, 9)).size for column in self._grid.T
            ]
        elif not self._known:
            bounds = [*base.bounds, (0, None)]
            self._natural, self._search = unconstraining_maps(bounds)
        self._init = (
            None
            if init is None or self._closed
            else self._coordinates(np.asarray(init, dtype=float))
        )

    # -- the likelihood ----------------------------------------------------
    def _steps(self, taus: npt.NDArray) -> npt.NDArray:
        """The closed form of a constant rate that changes, at ``taus``."""
        n = self.x.size
        early = np.searchsorted(self.x, taus, side="right")
        watched = -np.minimum(self.edges, taus[:, None]) @ self.signs
        rest = -(self.edges @ self.signs) - watched
        with np.errstate(all="ignore"):
            value = (
                early * np.log(early / watched)
                + (n - early) * np.log((n - early) / rest)
                - n
            )
        return np.where(np.isfinite(value), value, -np.inf)

    def _coordinates(self, params: npt.NDArray) -> npt.NDArray:
        """Where ``params`` (the base model's, and ``ratio``) are in the
        search: the shape of the base curve and the ratio, without its
        amplitude."""
        if not self._known:
            return self._search(params)
        out = [np.log(params[-1])]
        for j in self._shape_at[::-1]:
            value = params[j]
            if self.kind == "CoxLewis":
                out.append(value * self.last)
            elif self.kind == "InflectionS" and j == 2:
                out.append(np.log1p(value))
            elif self.kind == "MusaOkumoto":
                out.append(np.log(value * params[1]))
            else:
                out.append(np.log(value))
        return np.array(out[::-1], dtype=float)

    def _shape(self, zs: npt.NDArray) -> list:
        """The base model's parameters at each row of ``zs``, as columns, at
        the grid's amplitude."""
        theta = [np.full((len(zs), 1), self._unit)] * (len(self._shape_at) + 1)
        for k, j in enumerate(self._shape_at):
            value = zs[:, k : k + 1]
            if self.kind == "CoxLewis":
                theta[j] = value / self.last
            elif self.kind == "InflectionS" and j == 2:
                theta[j] = np.expm1(value)
            else:
                theta[j] = np.exp(value)
        return theta

    def _over(
        self, taus: npt.NDArray, zs: npt.NDArray, grouped: bool = False
    ) -> tuple:
        """The log-likelihood at each of ``taus``, at the coordinates in its
        row of ``zs`` (or at one row for all) and its greatest over the
        amplitude, and how many times the grid's that amplitude is; roughly,
        with the failures ``grouped``."""
        x, count = self._times if grouped else (self.x, None)
        zs = np.atleast_2d(zs)
        theta, ratio = self._shape(zs), np.exp(zs[:, -1:])
        tau = np.asarray(taus, dtype=float)[:, None]
        late = x > tau
        n = self.x.size
        with np.errstate(all="ignore"):
            log_rate = self._curve.log_iif(
                np.where(late, tau + ratio * (x - tau), x), *theta
            )
            if count is not None:
                log_rate, late = log_rate * count, late * count
            edge = np.where(
                self.edges > tau, tau + ratio * (self.edges - tau), self.edges
            )
            upto = self._curve.cif(edge, *theta)
            expected = -upto @ self.signs
            value = (
                np.sum(log_rate, axis=1)
                + np.sum(late, axis=1) * zs[:, -1]
                + n * np.log(n / expected)
                - n
            )
            # (a curve that is level over the observation, or has no digits
            # left to say that it is not)
            sound = np.isfinite(value) & (
                expected > _MOVED * np.max(upto, axis=1)
            )
            if self.kind == "InflectionS":
                sound &= np.exp(zs[:, 1]) > _RESOLVED
            if self.no_highest_point:
                sound &= zs[:, -1] <= _MOST
            return np.where(sound, value, -np.inf), n / expected

    def _plain(self, tau: float, z: npt.NDArray) -> float:
        """The log-likelihood at ``tau`` of a base model with no closed form
        for its amplitude."""
        params = self._natural(z)
        with np.errstate(all="ignore"):
            late = self.x > tau
            u = np.where(late, tau + params[-1] * (self.x - tau), self.x)
            edge = np.where(
                self.edges > tau,
                tau + params[-1] * (self.edges - tau),
                self.edges,
            )
            value = (
                np.sum(self.base.log_iif(u, *params[:-1]))
                + np.sum(late) * np.log(params[-1])
                + self.signs @ self.base.cif(edge, *params[:-1])
            )
        return float(value) if np.isfinite(value) else -np.inf

    # -- its greatest value at given times ---------------------------------
    def _climb(self, value: Any, zs: npt.NDArray) -> tuple:
        """The peaks reached from the rows of ``zs``, all at once: Newton's
        steps from central differences, each row damped by whether its last
        step went up. ``value(zs, rows)`` gives the log-likelihoods of the
        problems ``rows``, one to a row of ``zs``."""
        zs = np.array(zs, dtype=float)
        size = zs.shape[1]
        top = value(zs, np.arange(len(zs)))
        damping = np.full(len(zs), 1e-3)
        live = np.flatnonzero(np.isfinite(top))
        pairs = [(j, k) for j in range(size) for k in range(j)]
        moves = [_WIDTH * e for e in np.eye(size)]
        moves += [moves[j] + moves[k] for j, k in pairs]
        for _ in range(_ROUNDS):
            if not live.size:
                break
            here = zs[live]
            up = np.array([value(here + m, live) for m in moves])
            down = np.array([value(here - m, live) for m in moves])
            slope = (up[:size] - down[:size]).T / (2 * _WIDTH)
            bend = (up + down - 2 * top[live]) / _WIDTH**2
            hessian = np.empty((live.size, size, size))
            for j in range(size):
                hessian[:, j, j] = bend[j]
            for m, (j, k) in enumerate(pairs, start=size):
                cross = (bend[m] - bend[j] - bend[k]) / 2
                hessian[:, j, k] = hessian[:, k, j] = cross
            # (at an edge of what can be worked out: no further)
            inside = np.all(np.isfinite(bend) & np.isfinite(up), axis=0)
            live, here = live[inside], here[inside]
            slope, hessian = slope[inside], hessian[inside]
            if not live.size:
                break
            eig, vec = np.linalg.eigh(hessian)
            size_of = np.abs(eig)
            size_of += (damping[live] * (1 + size_of.max(axis=1)))[:, None]
            along = np.einsum("rji,rj->ri", vec, slope) / size_of
            step = np.einsum("rij,rj->ri", vec, along)
            # (no further than 1, or half as far out again)
            most = np.maximum(1.0, 0.5 * np.abs(here))
            step /= np.maximum(np.max(np.abs(step) / most, axis=1), 1.0)[
                :, None
            ]
            gain = value(here + step, live) - top[live]
            better = gain > 0
            zs[live[better]] += step[better]
            top[live[better]] += gain[better]
            damping[live] *= np.where(better, 0.2, 8.0)
            settled = better & (gain < _SETTLED)
            live = live[~settled & (damping[live] < 1e8)]
        return top, zs

    def _peaks(self, top: npt.NDArray, log_ratio: npt.NDArray) -> Any:
        """``top`` with no value where the climb went on rising with the
        ratio, for the models that do (``_NO_HIGHEST_POINT``)."""
        if not self.no_highest_point:
            return top
        return np.where(log_ratio > _MOST - 0.05, -np.inf, top)

    def _simplex(self, value: Any, starts: list) -> tuple:
        """The greatest ``value(z)`` that a simplex search reaches from any
        of ``starts``."""
        best = (-np.inf, starts[0])
        for z in starts:
            begin = value(z)
            if begin > best[0]:
                best = (begin, z)
            if not np.isfinite(begin):
                continue
            res = minimize(
                lambda z: min(-value(z), 1e300),
                z,
                method="Nelder-Mead",
                options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 2000},
            )
            if -res.fun > best[0]:
                best = (-float(res.fun), res.x)
        return best

    def at(self, taus: npt.NDArray) -> tuple:
        """The greatest log-likelihood at each of ``taus`` (in order), and
        the coordinates it is at (``None`` in closed form)."""
        taus = np.asarray(taus, dtype=float)
        if self._closed:
            return self._steps(taus), None
        if not self._known:
            return self._at_by_simplex(taus)

        def value(zs: npt.NDArray, rows: npt.NDArray) -> npt.NDArray:
            return self._over(taus[rows], zs)[0]

        # The likelihood can have several peaks (where the curve speeds up and
        # where it slows down, for one): each time is climbed from every place
        # of the grid that is as high as those around it.
        grid = np.array([self._over(taus, z, True)[0] for z in self._grid])
        cube = grid.reshape(*self._sides, taus.size)
        around = maximum_filter(
            cube, size=(*[3] * len(self._sides), 1), mode="nearest"
        )
        high = (cube == around) & np.isfinite(cube)
        node, rows = np.nonzero(high.reshape(grid.shape))
        places = self._grid[node]
        if self._init is not None:
            places = np.vstack([places, np.tile(self._init, (taus.size, 1))])
            rows = np.concatenate([rows, np.arange(taus.size)])
        best = np.full(taus.size, -np.inf)
        zs = np.tile(self._grid[0], (taus.size, 1))
        found = []

        def climb_from(places: npt.NDArray, rows: npt.NDArray) -> None:
            tops, there = self._climb(
                lambda z, which: self._over(taus[rows[which]], z)[0], places
            )
            tops = self._peaks(tops, there[:, -1])
            found.append((rows, tops, there))
            # (the highest of a time's peaks comes last, and is kept)
            order = np.argsort(tops)
            order = order[tops[order] > best[rows[order]]]
            best[rows[order]], zs[rows[order]] = tops[order], there[order]

        if self._times[0].size < self.x.size:
            # (most of the way with the failures in groups)
            tops, there = self._climb(
                lambda z, which: self._over(taus[rows[which]], z, True)[0],
                places,
            )
            tops = self._peaks(tops, there[:, -1])
            places, rows = self._distinct(rows, tops, there)
        climb_from(places, rows)
        # The peak of a time next to it, where that is another one
        for shift in (1, -1):
            beside = np.roll(zs, shift, axis=0)
            apart = np.flatnonzero(
                np.max(np.abs(beside - zs), axis=1) > _APART
            )
            if apart.size:
                climb_from(beside[apart], apart)
        self._found = found
        return best, zs

    @staticmethod
    def _distinct(
        rows: npt.NDArray, tops: npt.NDArray, there: npt.NDArray
    ) -> tuple:
        """``(places, rows)``: of the peaks ``there``, with the values
        ``tops``, of the times ``rows``, the ``PEAKS`` highest different
        ones of each time, the highest first."""
        order = np.lexsort((-tops, rows))
        kept: dict[int, list] = {}
        for k in order:
            mine = kept.setdefault(int(rows[k]), [])
            if len(mine) < PEAKS and all(
                np.max(np.abs(there[k] - z)) > 0.01 for z in mine
            ):
                mine.append(there[k])
        return (
            np.array([z for mine in kept.values() for z in mine]),
            np.array([row for row, mine in kept.items() for _ in mine]),
        )

    def _peaks_found(self, size: int) -> npt.NDArray:
        """The highest peaks (:meth:`_distinct`) that the last :meth:`at`
        found at each of its ``size`` times: a table of coordinates, a
        time's best peak repeated where it has fewer than ``PEAKS``."""
        rows, tops, there = (np.concatenate(v) for v in zip(*self._found))
        places, rows = self._distinct(rows, tops, there)
        out = np.tile(self._grid[0], (size, PEAKS, 1))
        first = np.searchsorted(rows, np.arange(size))
        for k in range(PEAKS):
            at = np.minimum(first + k, rows.size - 1)
            same = rows[at] == np.arange(size)
            out[same, k:] = places[at[same], None]
        return out

    def _at_by_simplex(self, taus: npt.NDArray) -> tuple:
        plain = np.asarray(self._start, dtype=float)
        first = [
            self._search(np.append(plain, np.exp(r)))
            for r in (0.0, -1.5, 1.5, -3.0, 3.0)
        ]
        before = self._init
        values, zs = [], []
        for tau in taus:

            def value(z: npt.NDArray, tau: float = tau) -> float:
                return self._plain(tau, z)

            # The two likeliest ratios, and the peak of the time before
            starts = sorted(first, key=value)[-2:]
            if before is not None:
                starts.append(before)
            top, before = self._simplex(value, starts)
            values.append(top)
            zs.append(before)
        return np.array(values), np.array(zs)

    def params(self, tau: float, z: npt.NDArray | None) -> npt.NDArray:
        """The base model's parameters and ``ratio`` at the coordinates
        ``z``, or in closed form."""
        if z is None:
            n = self.x.size
            early = int(np.sum(self.x <= tau))
            watched = float(-np.minimum(self.edges, tau) @ self.signs)
            rest = float(-(self.edges @ self.signs)) - watched
            rate = early / watched
            return np.array([rate, (n - early) / rest / rate])
        if not self._known:
            return np.asarray(self._natural(z), dtype=float)
        times = float(self._over(np.array([tau]), z)[1][0])
        shape = [float(v[0, 0]) for v in self._shape(np.atleast_2d(z))]
        whole = np.array([*shape, float(np.exp(z[-1]))])
        params = np.array(_AMPLITUDE[self.kind][1](whole, times), dtype=float)
        if self._duane:
            scale, alpha, ratio = params
            return np.array([alpha, np.exp(-alpha * np.log(scale)), ratio])
        return params

    # -- the best time -----------------------------------------------------
    def best(self) -> tuple:
        """``(tau, parameters, log-likelihood, times, their
        log-likelihoods)``: the best time of all, and both ends of each of
        the stretches looked at, in order."""
        count = len(self.stretches)
        if count > MAX_STRETCHES and not self._closed:
            values, zs = self._thinned()
        else:
            values, zs = self._ends(np.arange(count))
        if self.no_highest_point and not np.any(np.isfinite(values)):
            raise NoFiniteMaximumError(
                "No finite maximum: the likelihood of a change in the {} "
                "model keeps rising with its ratio at every candidate time. "
                "Give the time of the change (ChangePoint(model, tau=...)), "
                "or look for one in another model (ChangePoint(HPP), a "
                "constant rate that changes, always has a best "
                "time).".format(self.base.name)
            )
        if not np.any(np.isfinite(values)):
            raise ValueError(
                "No change point could be fitted: the {} model has no "
                "finite likelihood at any candidate time. Fit the model "
                "without a change point to see why.".format(self.base.name)
            )
        taus = self.stretches
        k, end = np.unravel_index(int(np.argmax(values)), values.shape)
        tau, top = float(taus[k, end]), float(values[k, end])
        z = None if self._closed else zs[k, end]
        if not self._known and not self._closed:
            inner = self._inside(taus, values, zs)
            if inner[2] > top:
                tau, z, top = inner
        params = self.params(tau, z)
        if self._duane and params[1] < np.finfo(float).tiny:
            raise ValueError(
                "The best Duane curve with a change has the shape alpha = "
                "{:.4g}, and its scale b, about n / T**alpha, is too small a "
                "number for a computer in this unit of time. Give the times "
                "in a larger unit (divide them by {:g}), or fit "
                "ChangePoint(CrowAMSAA), the same curve with a time for its "
                "scale.".format(
                    params[0], 10.0 ** np.floor(np.log10(self.last))
                )
            )
        return tau, params, top, taus.ravel(), values.ravel()

    def _thinned(self) -> tuple:
        """``_ends`` of every stretch where there are too many to search
        each from the start (``MAX_STRETCHES``). One that is not climbed
        has the value it was read at, more than ``_WITHIN`` below the
        highest: its own best is higher by less than that (0.6 at most, over
        328 fits to 230 to 700 failures)."""
        count = len(self.stretches)
        way = self._spread()
        looked = np.unique(
            np.append(np.flatnonzero(np.diff(way // 1, prepend=-1)), count - 1)
        )
        found, there = self._ends(looked)
        size = there.shape[-1]
        values = np.full((count, 2), -np.inf)
        zs = np.zeros((count, 2, size))
        values[looked], zs[looked] = found, there
        rest = np.setdiff1d(np.arange(count), looked)
        if not rest.size:
            return values, zs
        after = np.searchsorted(looked, rest)
        # Each of the others at the peaks beside it: every one, as the
        # highest there can be another than the highest here
        peaks = (
            self._peaks_found(2 * looked.size)
            if self._known
            else there.reshape(-1, 1, size)
        ).reshape(looked.size, 2, -1, size)
        # and between the best ones, where those are one peak that has moved
        share = (way[rest] - way[looked[after - 1]]) / (
            way[looked[after]] - way[looked[after - 1]]
        )
        for end in (0, 1):
            taus = self.stretches[rest, end]
            before, behind = there[after - 1, end], there[after, end]
            between = before + share[:, None] * (behind - before)
            starts = np.concatenate(
                [
                    between[:, None],
                    peaks[after - 1, end],
                    peaks[after, end],
                ],
                axis=1,
            )
            read = np.column_stack(
                [
                    self._read(taus, starts[:, k])
                    for k in range(starts.shape[1])
                ]
            )
            best = np.argmax(read, axis=1)
            values[rest, end] = np.max(read, axis=1)
            zs[rest, end] = starts[np.arange(rest.size), best]
        climbed = np.zeros(count, dtype=bool)
        climbed[looked] = True
        for full in (False, True):
            order = np.argsort(np.max(values, axis=1))[::-1]
            if full:
                # (and the few highest searched from the start)
                near = np.sort(order[:PEAKS])
                found, there = self._ends(near)
            else:
                top = np.max(values[order[0]])
                near = np.flatnonzero(
                    (np.max(values, axis=1) > top - _WITHIN) & ~climbed
                )
                if not near.size:
                    continue
                found, there = self._from(self.stretches[near], zs[near])
            better = found > values[near]
            values[near] = np.where(better, found, values[near])
            zs[near] = np.where(better[..., None], there, zs[near])
        return values, zs

    def _spread(self) -> npt.NDArray:
        """How far along each stretch is, in strides: the best curve moves
        with the logarithms of the time before the change, of the time after
        it, and of the number of failures on either side, so it can change
        much from a stretch to the next near the start and the end of the
        time watched, and little between."""
        taus = self.stretches[:, 0]
        n = MIN_SIDE + np.arange(taus.size)
        logs = [taus - self.edges[0], self.last - taus, n, n[::-1]]
        steps = np.max([np.abs(np.diff(np.log(v))) for v in logs], axis=0)
        return np.append(0.0, np.cumsum(steps)) / _STRIDE

    def _read(self, taus: npt.NDArray, zs: npt.NDArray) -> npt.NDArray:
        """The log-likelihoods at ``taus``, at the curves ``zs``, worked out
        in tables of ``_TABLE`` numbers at most."""
        if not self._known:
            return np.array([self._plain(t, z) for t, z in zip(taus, zs)])
        rows = max(1, _TABLE // self.x.size)
        return np.concatenate(
            [
                self._over(taus[k : k + rows], zs[k : k + rows])[0]
                for k in range(0, taus.size, rows)
            ]
        )

    def _from(self, taus: npt.NDArray, zs: npt.NDArray) -> tuple:
        """The peaks reached at each of ``taus``, from the curve of its row
        of ``zs`` alone."""
        size = zs.shape[-1]
        flat, starts = taus.ravel(), zs.reshape(-1, size)
        if not self._known:
            pairs = [
                self._simplex(lambda z, t=t: self._plain(t, z), [z])
                for t, z in zip(flat, starts)
            ]
            tops = np.array([top for top, _ in pairs])
            there = np.array([z for _, z in pairs])
        else:
            some_tops, some_there = [], []
            rows = max(1, _TABLE // self.x.size)
            for k in range(0, flat.size, rows):
                some = flat[k : k + rows]
                top, z = self._climb(
                    lambda v, which, some=some: self._over(some[which], v)[0],
                    starts[k : k + rows],
                )
                some_tops.append(self._peaks(top, z[:, -1]))
                some_there.append(z)
            tops = np.concatenate(some_tops)
            there = np.concatenate(some_there)
        return tops.reshape(taus.shape), there.reshape(*taus.shape, size)

    def _ends(self, which: npt.NDArray) -> tuple:
        """The greatest log-likelihood at the two ends of each of the
        stretches ``which``, and the coordinates it is at."""
        values, zs = self.at(self.stretches[which].ravel())
        if zs is None:
            zs = np.zeros((values.size, 0))
        shape = (which.size, 2)
        return values.reshape(shape), zs.reshape(*shape, -1)

    def _inside(
        self, taus: npt.NDArray, values: npt.NDArray, zs: npt.NDArray
    ) -> tuple:
        """The best time inside one of the ``PEAKS`` stretches with the
        likeliest ends, where it can be (the module's docstring), as
        ``(tau, coordinates, log-likelihood)``."""
        best: tuple = (np.nan, None, -np.inf)
        for k in np.argsort(np.max(values, axis=1))[::-1][:PEAKS]:
            low, high = taus[k]

            def when(z: npt.NDArray) -> float:
                return float(low + np.sin(z[-1]) ** 2 * (high - low))

            def value(z: npt.NDArray) -> float:
                if self._known:
                    return float(self._over(np.array([when(z)]), z[:-1])[0][0])
                return self._plain(when(z), z[:-1])

            top, z = self._simplex(
                value, [np.append(end, np.pi / 4) for end in zs[k]]
            )
            if self.no_highest_point and z[-2] > _MOST - 0.05:
                continue
            if top > best[2]:
                best = (when(z), z[:-1], top)
        return best

    def exact_near(
        self, level: float, taus: npt.NDArray, values: npt.NDArray
    ) -> npt.NDArray:
        """The log-likelihoods ``values`` at ``taus`` that :meth:`best`
        gave, those close below ``level`` searched for: of many stretches,
        the ones far below the highest were only read (:meth:`_thinned`)."""
        if self._closed or len(self.stretches) <= MAX_STRETCHES:
            return values
        near = np.flatnonzero((values < level) & (values > level - _WITHIN))
        out = np.array(values, dtype=float)
        if near.size:
            out[near] = np.maximum(out[near], self.at(taus[near])[0])
        return out

    def crossing(self, below: float, above: float, level: float) -> float:
        """The time between two of one stretch at which the log-likelihood
        is ``level``: it is lower at ``below``, and higher at ``above``."""

        def over(tau: float) -> float:
            value = self.at(np.array([tau]))[0][0] - level
            return float(max(value, -1e300))

        close = max(1e-6 * abs(above - below), 1e-12 * self.last)
        return float(brentq(over, below, above, xtol=close))
