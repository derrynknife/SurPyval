r"""The law that a GeneralizedF tends to as P runs to infinity, fitted.

The log of the time is then asymmetric Laplace about ``mu``: its density
rises as :math:`e^{a (y - \mu)}` up to it and falls as :math:`e^{-b (y -
\mu)}` after it, so the chance of a failure by ``mu`` is ``b / (a + b)``.
Its log-likelihood has a corner, and often a peak, at every failure, and a
search from one place finds the nearest: on 10 of 40 samples of 10 to 30
lives, up to 0.75 below the highest. The likelihood is in closed form, so
that every failure can be looked at.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize, minimize_scalar

from surpyval.univariate.parametric.fitters._truncated_maximum import (
    Rows,
    rows_of,
)

#: The most places that ``mu`` is looked for at, and how many of the best are
#: searched from.
_PLACES, _SEARCHED = 60, 6

#: The multiples of a first guess at the two rates that are tried at each.
_ABOUT = (0.1, 0.3, 0.6, 1.0, 1.7, 3.0, 10.0)

#: The largest rate, over the inverse of the spread of the logs of the times:
#: beyond it a law is cut off at ``mu`` to every digit.
_MOST = 1e9

#: The least rate, over the same: below it a law is level on that side to
#: every digit, and the products of a rate next to 0 underflow.
_LEAST = 1e-20


def _log1mexp(d: npt.NDArray) -> npt.NDArray:
    """``log(1 - exp(-d))`` for ``d`` at or above 0."""
    return np.where(d < 0.7, np.log(-np.expm1(-d)), np.log1p(-np.exp(-d)))


def _chance(
    low: npt.NDArray, high: npt.NDArray, a: npt.NDArray, b: npt.NDArray
) -> npt.NDArray:
    """The log of the chance of a failure between two distances from ``mu``
    on the log of the time, ``low`` below ``high``."""
    share = np.log(b / (a + b)), np.log(a / (a + b))
    # The part below mu, and the part above it
    under = np.minimum(high, 0.0)
    below = share[0] + a * under + _log1mexp(a * (under - low))
    over = np.maximum(low, 0.0)
    above = share[1] - b * over + _log1mexp(b * (high - over))
    return np.logaddexp(
        np.where(low < 0, below, -np.inf), np.where(high > 0, above, -np.inf)
    )


def laplace_log_likelihood(
    rows: Rows, mu: npt.ArrayLike, a: npt.ArrayLike, b: npt.ArrayLike
) -> npt.NDArray:
    """The log-likelihood of ``rows`` (on the logs of the times) under the
    laws ``mu``, ``a``, ``b``, each a number or an array of them."""
    mu, a, b = (np.atleast_1d(v)[:, None] for v in (mu, a, b))
    start, end, tl, tr = (v[None, :] - mu for v in rows[:4])
    with np.errstate(all="ignore"):
        exactly = np.log(a * b / (a + b)) + np.where(
            start < 0, a * start, -b * start
        )
        between = _chance(start, end, a, b)
        terms = np.where(rows.exact, exactly, between)
        seen = np.isfinite(rows.tl) | np.isfinite(rows.tr)
        if seen.any():
            terms = terms - np.where(seen, _chance(tl, tr, a, b), 0.0)
        total = np.sum(rows.n * terms, axis=1)
    return np.where(np.isfinite(total), total, -np.inf)


def _rows(data: Any) -> Rows:
    """The rows of ``data`` that say something, on the logs of the times."""
    rows = rows_of(data, (0.0, np.inf))
    with np.errstate(divide="ignore", invalid="ignore"):
        start, end, tl, tr = (
            np.where(np.isinf(v), v, np.log(v)) for v in rows[:4]
        )
    return rows._replace(start=start, end=end, tl=tl, tr=tr)


def laplace_neg_ll(data: Any, law: tuple[float, float, float]) -> float:
    """The negative log-likelihood of ``data`` under the law ``(mu, a, b)``
    of the log of the time, on the times themselves: that of the members
    next to it (at a rate next to 0 theirs loses digits where units have
    windows: it was 0.015 off at a rate of 1e-12)."""
    rows = _rows(data)
    failures = float(np.sum(rows.n[rows.exact] * rows.start[rows.exact]))
    return failures - float(laplace_log_likelihood(rows, *law)[0])


def best_laplace(
    data: Any, symmetric: bool = False
) -> tuple[float, float, float] | None:
    """The ``(mu, a, b)`` of the most likely of these laws on ``data`` that
    was found, ``a`` equal to ``b`` with ``symmetric``; ``None`` where none
    was."""
    rows = _rows(data)
    at = np.where(np.isfinite(rows.end), rows.end, rows.start)
    both = np.isfinite(rows.start) & np.isfinite(rows.end)
    at = np.where(both, (rows.start + rows.end) / 2.0, at)
    if not len(at) or not np.isfinite(at).all():
        return None
    places = np.unique(np.concatenate([at[rows.exact], at]))
    spread = float(np.std(at))
    if not spread > 0:
        return None
    if len(places) > _PLACES:
        places = np.quantile(places, np.linspace(0, 1, _PLACES))
    # At each, the best rates as if every row were a failure where it is
    n = rows.n
    before = np.array([np.sum(n * np.maximum(m - at, 0.0)) for m in places])
    after = np.array([np.sum(n * np.maximum(at - m, 0.0)) for m in places])
    least = np.sum(n) * spread / 1e3
    before, after = np.maximum(before, least), np.maximum(after, least)
    if symmetric:
        a = b = np.sum(n) / (before + after)
    else:
        middle = np.sqrt(before * after)
        a = np.sum(n) / (before + middle)
        b = np.sum(n) / (after + middle)
    log_least, log_most = np.log(_LEAST / spread), np.log(_MOST / spread)

    def law(mu: float, logs: npt.NDArray) -> tuple:
        rates = np.exp(np.clip(logs, log_least, log_most))
        return mu, rates[0], rates[-1]

    def fallen(mu: float, logs: npt.NDArray) -> float:
        value = float(laplace_log_likelihood(rows, *law(mu, logs))[0])
        return -value if np.isfinite(value) else np.inf

    # The best of a grid of rates about them, at each
    steps = np.log(_ABOUT)
    if symmetric:
        steps = np.column_stack([steps, steps])
    else:
        steps = np.array([(i, j) for i in steps for j in steps])
    logs = np.log(np.column_stack([a, b]))[:, None, :] + steps[None]
    seen = laplace_log_likelihood(
        rows,
        np.repeat(places, len(steps)),
        *np.exp(np.minimum(logs, log_most)).reshape(-1, 2).T,
    ).reshape(len(places), -1)
    best = np.argmax(seen, axis=1)
    top = seen[np.arange(len(places)), best]
    first = logs[np.arange(len(places)), best][:, : 1 if symmetric else 2]
    found = []
    options = {"xatol": 1e-6, "fatol": 1e-9, "maxiter": 400}
    for k in np.argsort(-top)[:_SEARCHED]:
        if not np.isfinite(top[k]):
            continue
        # The rates with mu held there, on its corner, and then all of them
        m = float(places[k])
        held = minimize(
            lambda logs, m=m: fallen(m, logs),
            first[k],
            method="Nelder-Mead",
            options=options,
        )
        free = minimize(
            lambda u: fallen(m + spread * u[0], u[1:]),
            np.concatenate([[0.0], held.x]),
            method="Nelder-Mead",
            options=options,
        )
        found.append((float(held.fun), *law(m, held.x)))
        found.append(
            (float(free.fun), *law(m + spread * free.x[0], free.x[1:]))
        )
    found = [v for v in found if np.isfinite(v[0])]
    if not found:
        return None
    _, mu, low, high = min(found)
    return float(mu), float(low), float(high)


#: The values of ``mu`` across the region that its edge is followed at, the
#: failures taken with them, and the directions of the two rates at each, of
#: which one in ``_SOME`` is looked at first, and then all of them next
#: to the ``_PEAKS`` best values of ``mu``.
_ACROSS, _FAILURES, _AROUND, _SOME, _PEAKS = 17, 16, 24, 3, 3

#: The most pieces of the region that are followed, and the failures next to
#: an extreme that are looked at for a better.
_PIECES, _CORNERS = 5, 4

#: How far from the inverse of the spread of the logs of the times the log of
#: a rate goes: past it the law is cut off at ``mu``, or level, to five digits.
_FAR = 12.0


def _peaks(seen: npt.NDArray) -> npt.NDArray:
    """The rows of ``seen`` whose greatest value is above their neighbours',
    the ``_PEAKS`` highest of them."""
    top = np.max(np.where(np.isfinite(seen), seen, -np.inf), axis=1)
    beside = np.concatenate([[-np.inf], top, [-np.inf]])
    peaks = np.flatnonzero((top >= beside[:-2]) & (top >= beside[2:]))
    return peaks[np.argsort(-top[peaks], kind="stable")][:_PEAKS]


class LaplaceRegion:
    """The laws of the limit whose log-likelihood on ``data`` is within
    ``drop`` of that of ``best``, a ``(mu, a, b)``, and the extremes of a
    function over them.

    A function of the law that moves with ``mu`` has no extreme inside the
    region, so its edge is followed: at each of a number of values of ``mu``,
    the rates go from the best ones there in every direction until the
    likelihood has fallen by ``drop``. The values of ``mu`` are those joined
    to that of ``inside``, a law of it (``best`` by default): there can be
    others (``laplace_regions``). ``member(mu, a, b)`` is the parameters of a
    GeneralizedF next to a law."""

    def __init__(
        self,
        data: Any,
        best: tuple[float, float, float],
        drop: float,
        member: Callable[[float, float, float], npt.NDArray],
        inside: tuple[float, npt.NDArray] | None = None,
    ) -> None:
        self.member = member
        self.rows = _rows(data)
        at = self.rows.end[np.isfinite(self.rows.end)]
        self._scale = float(np.std(at if len(at) > 1 else self.rows.start))
        self._middle = -np.log(self._scale)
        self._slack = 0.02 * drop
        self._mu = best[0] if inside is None else inside[0]
        logs = np.log(best[1:]) if inside is None else inside[1]
        self._logs = self._held(logs)
        self._floor = float(self._at(*best)[0]) - drop
        #: The least and the greatest ``mu`` in it
        self.ends_of_mu = self._end_of_mu(-1.0), self._end_of_mu(1.0)
        ends = self.ends_of_mu
        self.ranges_of_mu = [ends]
        failures = np.unique(self.rows.end[self.rows.exact])
        failures = failures[(failures > ends[0]) & (failures < ends[1])]
        self.failures = failures
        if len(failures) > _FAILURES:
            failures = failures[
                np.linspace(0, len(failures) - 1, _FAILURES).astype(int)
            ]
        across = np.linspace(ends[0], ends[1], _ACROSS)
        self.mu = np.unique(np.concatenate([across, failures, [self._mu]]))
        centres = [self._rates(mu)[1] for mu in self.mu]
        self.centre = np.array(centres)
        self.reach = self._reaches(self.mu, self.centre)
        self.turn = np.linspace(0, 2 * np.pi, _AROUND, endpoint=False)
        self.edge = np.array(
            [self._edge_at(k, self.turn) for k in range(len(self.mu))]
        )

    def holds(self, mu: float) -> tuple[float, npt.NDArray] | None:
        """``mu`` and the logs of the best rates there, or ``None`` where
        the best law there is less likely than those of the region."""
        top, logs = self._rates(mu)
        return (mu, logs) if top >= self._floor else None

    def _held(self, logs: npt.NDArray) -> npt.NDArray:
        """The logs of rates, held within ``_FAR``."""
        return np.clip(logs, self._middle - _FAR, self._middle + _FAR)

    def _at(self, mu: Any, a: Any, b: Any) -> npt.NDArray:
        return laplace_log_likelihood(self.rows, mu, a, b)

    def _rates(
        self, mu: float, start: npt.NDArray | None = None
    ) -> tuple[float, npt.NDArray]:
        """The highest log-likelihood with ``mu`` held, and the logs of two
        rates that have it, or next to it."""
        if start is None:
            start = self._logs

        def fallen(logs: npt.NDArray) -> float:
            held = self._held(logs)
            past = float(np.sum(np.abs(logs - held)))
            return past - float(self._at(mu, *np.exp(held))[0])

        found = minimize(
            fallen,
            start,
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-8, "maxiter": 400},
        )
        logs = self._held(found.x)
        top = float(self._at(mu, *np.exp(logs))[0])
        # Where the likelihood is level in a rate from some way on, the best
        # one is anywhere there: the first of them
        for j in (0, 1):
            low, high = 0.0, logs[j] - self._middle + _FAR
            for _ in range(12):
                back = logs.copy()
                back[j] -= (low + high) / 2.0
                if float(self._at(mu, *np.exp(back))[0]) > top - self._slack:
                    low = (low + high) / 2.0
                else:
                    high = (low + high) / 2.0
            if low > 1.0:
                logs[j] -= low
        return top, logs

    def _end_of_mu(self, side: float) -> float:
        """Where the region ends on one ``side`` of the best ``mu``."""
        inside, step, logs = self._mu, 0.01 * self._scale, None
        outside = None
        for _ in range(60):
            mu = inside + side * step
            top, at = self._rates(mu, logs)
            if top < self._floor:
                outside = mu
                break
            inside, logs, step = mu, at, 1.5 * step
        if outside is None:
            return inside
        for _ in range(12):
            mu = (inside + outside) / 2.0
            top, at = self._rates(mu, logs)
            if top < self._floor:
                outside = mu
            else:
                inside, logs = mu, at
        return inside

    def _crossings(
        self, mu: npt.NDArray, centre: npt.NDArray, way: npt.NDArray
    ) -> npt.NDArray:
        """How many times ``way`` the logs of the rates go from ``centre``
        to the edge, 0 where ``centre`` is outside; a row for each."""
        # (to where a rate is as far as it goes)
        end = self._middle + _FAR * np.sign(way)
        with np.errstate(divide="ignore", invalid="ignore"):
            most = np.nanmin(
                np.where(way != 0, (end - centre) / way, np.inf), 1
            )
        low, high = np.zeros(len(way)), most

        def inside(k: npt.NDArray) -> npt.NDArray:
            logs = centre + k[:, None] * way
            return self._at(mu, *np.exp(logs).T) >= self._floor

        gone = inside(high)
        for _ in range(45):
            middle = (low + high) / 2.0
            held = inside(middle)
            low = np.where(held, middle, low)
            high = np.where(held, high, middle)
        return np.where(gone, most, low)

    def _reaches(self, mu: npt.NDArray, centre: npt.NDArray) -> npt.NDArray:
        """The distance to the edge from each ``centre``, down and up in the
        log of each rate: ``[mu, rate, side]``."""
        ways = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])
        found = self._crossings(
            np.repeat(mu, 4),
            np.repeat(centre, 4, axis=0),
            np.tile(ways, (len(mu), 1)),
        )
        return np.maximum(found, 1e-8).reshape(len(mu), 2, 2)

    def _way(self, reach: npt.NDArray, turn: npt.NDArray) -> npt.NDArray:
        c, s = np.cos(turn), np.sin(turn)
        return np.column_stack(
            [
                c * np.where(c < 0, reach[0, 0], reach[0, 1]),
                s * np.where(s < 0, reach[1, 0], reach[1, 1]),
            ]
        )

    def _edge_at(self, k: int, turn: npt.NDArray) -> npt.NDArray:
        """The laws ``(mu, log a, log b)`` on the edge at the ``k``-th
        ``mu``, in the directions ``turn``."""
        way = self._way(self.reach[k], turn)
        mu = np.full(len(turn), self.mu[k])
        centre = np.repeat(self.centre[k][None], len(turn), axis=0)
        logs = centre + self._crossings(mu, centre, way)[:, None] * way
        return np.column_stack([mu, logs])

    def _between(self, mu: float, turn: float) -> npt.NDArray | None:
        """The law on the edge at any ``mu`` within the region."""
        if not self.mu[0] <= mu <= self.mu[-1]:
            return None
        centre = np.array(
            [np.interp(mu, self.mu, self.centre[:, j]) for j in (0, 1)]
        )
        reach = np.array(
            [
                [np.interp(mu, self.mu, self.reach[:, j, s]) for s in (0, 1)]
                for j in (0, 1)
            ]
        )
        way = self._way(reach, np.array([turn]))
        k = self._crossings(np.array([mu]), centre[None], way)[0]
        return np.array([mu, *(centre + k * way[0])]) if k > 0 else None

    def ranges(
        self, psi: Callable[[npt.NDArray], float]
    ) -> list[tuple[float, float]]:
        """The range of ``psi(theta)`` over the region, of the parameters of
        the members next to its laws."""
        return [self.extremes(lambda *law: psi(self.member(*law)))]

    def ranges_of(self, j: int) -> list[tuple[float, float]]:
        """The ranges in it of ``mu`` (``j`` 0) and ``sigma`` (1). None of
        ``Q``, which at a given law is as far off as ``P`` is."""
        if j == 0:
            return self.ranges_of_mu
        return self.ranges(lambda theta: float(theta[1])) if j == 1 else []

    def extremes(
        self, psi: Callable[[float, float, float], float]
    ) -> tuple[float, float]:
        """The least and the greatest of ``psi(mu, a, b)`` over the region."""

        def value(law: npt.NDArray | None) -> float:
            if law is None:
                return np.nan
            return float(psi(law[0], *np.exp(law[1:])))

        # (some of the directions, and all of them next to the best: a
        # quantile takes 5 to 20 ms)
        seen = np.full(self.edge.shape[:2], np.nan)

        def look(rows: Iterable[int], turns: Iterable[int]) -> None:
            for k, j in itertools.product(rows, turns):
                if k < len(seen) and np.isnan(seen[k, j]):
                    seen[k, j] = value(self.edge[k, j])

        look(range(len(self.mu)), range(0, _AROUND, _SOME))
        found = seen[np.isfinite(seen)]
        spread = float(np.ptp(found)) if len(found) else 0.0
        out = []
        for side in (-1.0, 1.0):
            for k in _peaks(side * seen):
                look(range(max(k - 1, 0), k + 2), range(_AROUND))
            ranked = np.where(np.isfinite(seen), side * seen, -np.inf)
            k, j = np.unravel_index(np.argmax(ranked), seen.shape)
            most = side * seen[k, j]
            if not np.isfinite(most):
                out.append(np.nan)
                continue

            def short(u: npt.NDArray, side: float = side) -> float:
                got = side * value(self._between(float(u[0]), float(u[1])))
                return -got if np.isfinite(got) else np.inf

            step = 2 * np.pi / _AROUND

            def with_mu(
                mu: float, turn: float, short: Callable = short
            ) -> tuple[float, npt.NDArray]:
                found = minimize_scalar(
                    lambda t: short(np.array([mu, t])),
                    bounds=(turn - step, turn + step),
                    method="bounded",
                    options={"xatol": 1e-4},
                )
                return -found.fun, np.array([mu, found.x])

            # With mu held there, with it free, and held at the failures next
            # to where that ends: the edge has a corner at each
            at = np.array([self.mu[k], self.turn[j]])
            value_at, there = with_mu(*at)
            if value_at > most:
                most, at = value_at, there
            near = np.min(np.diff(self.mu)[max(k - 1, 0) : k + 1])
            first = at + np.array([[0, 0], [near / 2, 0], [0, step / 4]])
            free = minimize(
                short,
                at,
                method="Nelder-Mead",
                options={
                    "initial_simplex": first,
                    "xatol": 1e-5 * self._scale,
                    "fatol": 1e-7 * spread,
                    "maxiter": 120,
                },
            )
            if -free.fun > most:
                most, at = -free.fun, free.x
            by_distance = np.argsort(np.abs(self.failures - at[0]))
            for mu in self.failures[by_distance[:_CORNERS]].tolist():
                most = max(most, with_mu(mu, float(at[1]))[0])
            out.append(side * most)
        return out[0], out[1]


def laplace_regions(
    data: Any,
    best: tuple[float, float, float],
    drop: float,
    member: Callable[[float, float, float], npt.NDArray],
) -> list[LaplaceRegion]:
    """The pieces of the region of the laws within ``drop`` of ``best``
    (:class:`LaplaceRegion`), ``best``'s first: the likelihood can have a peak
    at every failure, and those between them can be less likely."""
    found = [LaplaceRegion(data, best, drop, member)]
    rows = found[0].rows
    places = np.unique(np.concatenate([rows.end, rows.start]))
    places = places[np.isfinite(places)]
    if len(places) > _PLACES:
        places = np.quantile(places, np.linspace(0, 1, _PLACES))
    for mu in places.tolist():
        if len(found) == _PIECES:
            break
        if any(p.ends_of_mu[0] <= mu <= p.ends_of_mu[1] for p in found):
            continue
        inside = found[0].holds(mu)
        if inside is not None:
            found.append(LaplaceRegion(data, best, drop, member, inside))
    return found
