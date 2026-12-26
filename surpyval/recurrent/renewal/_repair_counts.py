"""
The expected number of events of the imperfect-repair models, calculated
rather than simulated.

Four solvers, one for each way a model can remember its past:

- :class:`LastFailureCount`, where the next gap depends only on the time of
  the last failure (Kijima I, ARA and ARI with memory 1, and an ordinary
  renewal process);
- :class:`VirtualAgeCount`, where it depends only on the virtual age
  (Kijima II, ARA with full memory);
- :class:`ReductionCount`, where it depends on the time and the intensity
  reduction in force (ARI with full memory);
- ``_memory_counts.MemoryCount``, where it depends on the last ``m`` failure
  times (ARA and ARI with a finite memory of two or more), to the wider
  tolerance :func:`tolerance` gives.

Each is asked for the count at the times ``x`` at a ``level`` of
refinement, and :func:`settle` raises the level until the answer stops
moving. :func:`corrected_simulation` makes a simulated count less noisy
instead.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any

import numpy as np
import scipy.linalg
import scipy.sparse as sparse
from numpy.polynomial import legendre
from scipy.sparse.linalg import splu
from scipy.stats import poisson

from surpyval.recurrent.renewal import _memory_counts
from surpyval.recurrent.renewal._aged import AgedHazard
from surpyval.recurrent.renewal._g1_counts import TOL, _apart
from surpyval.recurrent.renewal._settling import NotResolved, settle


class NoDirectCount(ValueError):
    """The model's expected count has no direct calculation here."""


# -- polynomials on [0, 1] ---------------------------------------------------


@lru_cache(maxsize=None)
def _gauss(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre points and weights on [0, 1]."""
    x, w = legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


@lru_cache(maxsize=None)
def _radau(n: int) -> np.ndarray:
    """The ``n`` Radau IIA points on (0, 1], the last of them 1."""
    series = np.r_[np.zeros(n - 1), -1.0, 1.0]
    roots = np.sort(np.real(legendre.legroots(series)))
    roots[-1] = 1.0
    return 0.5 * (roots + 1.0)


@lru_cache(maxsize=None)
def _lobatto(n: int) -> np.ndarray:
    """The ``n`` Gauss-Lobatto points on [0, 1], both ends included."""
    inner = legendre.legroots(legendre.legder(np.r_[np.zeros(n - 1), 1.0]))
    return 0.5 * (np.r_[-1.0, np.sort(np.real(inner)), 1.0] + 1.0)


def _lagrange(nodes: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The values at ``x`` of the polynomials that are 1 at one of
    ``nodes`` and 0 at the others: the shape of ``x`` with the nodes
    last."""
    gap = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(gap, 1.0)
    weight = 1.0 / np.prod(gap, axis=1)
    d = np.asarray(x, dtype=float)[..., None] - nodes
    hit = d == 0
    terms = weight / np.where(hit, 1.0, d)
    values = terms / terms.sum(axis=-1, keepdims=True)
    return np.where(hit.any(axis=-1, keepdims=True), hit, values)


def _differentiation(nodes: np.ndarray) -> np.ndarray:
    """The matrix taking a polynomial's values at ``nodes`` to its
    derivative's."""
    gap = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(gap, 1.0)
    weight = 1.0 / np.prod(gap, axis=1)
    D = weight[None, :] / weight[:, None] / gap
    np.fill_diagonal(D, 0.0)
    np.fill_diagonal(D, -D.sum(axis=1))
    return D


# -- the last failure time is the whole state --------------------------------

#: Points per panel.
_P = 8
#: Points of the rule that integrates towards the end of a panel.
_G = 20


@lru_cache(maxsize=None)
def _panel_rule() -> dict[str, np.ndarray]:
    c = _radau(_P)
    to_series = np.linalg.inv(legendre.legvander(2.0 * c - 1.0, _P - 1))
    # A gap's survival can be as sharp as a power of the gap at 0 (a
    # Weibull hazard that is infinite there): points crowded towards the
    # end of the panel, s = end - length * z**5, make it smooth in z.
    z, wz = _gauss(_G)
    back = z**5
    weight = 5.0 * z**4 * wz
    own = c[:, None] * (1.0 - back)
    return {
        "c": c,
        "w": to_series[0],
        "to_series": to_series,
        "own": own,
        "own_basis": _lagrange(c, own),
        "own_weight": c[:, None] * weight,
        "last": 1.0 - back,
        "last_basis": _lagrange(c, 1.0 - back),
        "last_weight": weight,
        "running": _running(c),
    }


def _running(x: np.ndarray) -> np.ndarray:
    """The integrals from 0 to ``x`` of the panel's polynomials."""
    z, wz = _gauss(_P)
    values = _lagrange(_radau(_P), x[..., None] * z)
    return np.einsum("...,g,...gk->...k", x, wz, values)


class LastFailureCount:
    """
    The expected count, and the chance of each count, of a process whose
    next gap depends only on the time ``s`` of its last failure.

    ``survive(s, t)`` is the chance of no failure over ``(s, t]`` after a
    failure at ``s``, and ``first(t)`` the chance of a first failure by
    ``t``. The expected count ``M`` solves ::

        int_0^t survive(s, t) dM(s) = first(t)

    (both sides are the chance of at least one failure by ``t``: the left
    side splits it by when the last one was). This is the renewal equation
    ``M(t) = K(0, t) + int K(s, t) dM(s)``, ``K = 1 - survive``, put in a
    form that needs no density and has a kernel of 1 at ``s = t``, so it is
    well conditioned. ``corners(t)`` gives the ``s`` at which
    ``survive(s, t)`` has a corner, if it has any (a lifetime with a bounded
    support), so that no integral runs across one.

    It is solved panel by panel for the rate ``M'``, a polynomial on each
    panel that satisfies the equation at the panel's Radau points. The
    panels start where a first failure has a chance of about 1e-12 and grow
    while the rate is smooth, so a rate that is infinite at 0 costs panels
    there and nothing elsewhere.
    """

    #: Most panels before the process is reported as not resolved.
    max_panels = 1500

    def __init__(
        self,
        survive: Callable[[np.ndarray, np.ndarray], np.ndarray],
        first: Callable[[np.ndarray], np.ndarray],
        horizon: float,
        corners: "Callable[[float], np.ndarray] | None" = None,
    ) -> None:
        self.survive = survive
        self.first = first
        self.horizon = float(horizon)
        self.corners = corners
        start = self.horizon
        while self._first_at(start) > 1e-12 and start > 1e-290:
            start /= 4.0
        self.start = start

    def _first_at(self, t: float) -> float:
        return float(self.first(np.array([t]))[0])

    def _weights(
        self, edges: np.ndarray, a: float, h: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """At the Radau points ``t`` of the panel ``(a, a + h]``, the
        weights of ``int survive(s, t) r(s) ds`` on the values of ``r``:
        ``(point, past, own)``, for a unit mass before the first of
        ``edges``, for the points of the panels between ``edges``, and for
        those of this panel."""
        rule = _panel_rule()
        c, w = rule["c"], rule["w"]
        t = (a + c * h)[:, None]
        n = edges.size - 1
        point = self.survive(np.full((1, 1), 0.5 * edges[0]), t)[:, 0]
        past = np.zeros((_P, n * _P))
        width = np.diff(edges)
        if n > 1:
            s = (edges[: n - 1, None] + c * width[: n - 1, None]).ravel()
            mass = (w * width[: n - 1, None]).ravel()
            past[:, : (n - 1) * _P] = self.survive(s[None, :], t) * mass
        if n:
            s = edges[n - 1] + rule["last"] * width[-1]
            past[:, (n - 1) * _P :] = (
                self.survive(s[None, :], t) * rule["last_weight"] * width[-1]
            ) @ rule["last_basis"]
        reach = self.survive(a + rule["own"] * h, t)
        own = np.einsum(
            "ig,igk->ik", reach * rule["own_weight"] * h, rule["own_basis"]
        )
        if self.corners is not None:
            self._cut(edges, a, h, past, own)
        return point, past, own

    def _cut(
        self,
        edges: np.ndarray,
        a: float,
        h: float,
        past: np.ndarray,
        own: np.ndarray,
    ) -> None:
        """Redo, in place, the integrals over the panels in which
        ``survive(s, t)`` has a corner in ``s``, in pieces that meet
        there."""
        rule = _panel_rule()
        z, wz = _gauss(_P)
        for i, ci in enumerate(rule["c"]):
            t = a + ci * h
            cuts = np.sort(np.asarray(self.corners(t)))  # type: ignore
            for low, size, row in self._cut_panels(edges, a, h, t, cuts):
                block = own[i] if row < 0 else past[i, row : row + _P]
                top = t if row < 0 else low + size
                inside = cuts[(cuts > low) & (cuts < top)]
                block[:] = 0.0
                ends = np.r_[low, inside, top]
                for lo, hi in zip(ends, ends[1:]):
                    if hi == top:
                        s = lo + rule["last"] * (hi - lo)
                        weight = rule["last_weight"] * (hi - lo)
                    else:
                        s = lo + z * (hi - lo)
                        weight = wz * (hi - lo)
                    kernel = self.survive(s[None, :], np.array([[t]]))[0]
                    basis = _lagrange(rule["c"], (s - low) / size)
                    block += (kernel * weight) @ basis

    @staticmethod
    def _cut_panels(
        edges: np.ndarray, a: float, h: float, t: float, cuts: np.ndarray
    ) -> list[tuple[float, float, int]]:
        """``(start, length, first column)`` of the panels holding one of
        ``cuts``; the column is -1 for the panel ``(a, a + h]`` itself."""
        found = []
        if np.any((cuts > a) & (cuts < t)):
            found.append((a, h, -1))
        early = cuts[(cuts > edges[0]) & (cuts < edges[-1])]
        for k in np.unique(np.searchsorted(edges, early) - 1):
            found.append((edges[k], edges[k + 1] - edges[k], int(k) * _P))
        return found

    def solve(
        self, tol: float, most_events: float = np.inf
    ) -> LastFailureCount:
        """March to the horizon with panels whose rate is resolved to
        ``tol``, and with at most ``most_events`` expected in each."""
        rule = _panel_rule()
        c, w = rule["c"], rule["w"]
        end = self.horizon
        a = h = self.start
        early = total = self._first_at(a)
        edges = np.full(self.max_panels + 1, a)
        rates = np.empty((self.max_panels, _P))
        totals = [total]
        n = 0
        while a < end:
            if n >= self.max_panels:
                raise NotResolved
            left = end - a
            if h >= left * (1.0 - 1e-12):
                h = left
            elif h > 0.7 * left:
                h = 0.5 * left
            point, past, own = self._weights(edges[: n + 1], a, h)
            known = point * early + past @ rates[:n].ravel()
            try:
                rate = np.linalg.solve(own, self.first(a + c * h) - known)
            except np.linalg.LinAlgError:
                raise NotResolved from None
            gained = h * float(w @ rate)
            if not np.isfinite(gained):
                raise NotResolved
            tail = np.abs(rule["to_series"] @ rate)[-2:].sum() * h / _P
            # (a count below 1e-5 is resolved to a share of 1e-5)
            allowed = tol * max(total + abs(gained), 1e-5)
            grow = 0.85 * (allowed / max(tail, 1e-300)) ** (1.0 / (_P - 1))
            if tail > allowed and h > 1e-10 * a:
                h *= min(max(grow, 0.2), 0.7)
                continue
            if gained > most_events:
                h *= 0.9 * most_events / gained
                continue
            rates[n] = rate
            total += gained
            width = h
            a = end if h == left else a + h
            n += 1
            edges[n] = a
            totals.append(total)
            h *= min(max(grow, 0.5), 2.0)
            if gained > 0:
                h = min(h, width * 0.95 * most_events / gained)
        self.edges = edges[: n + 1].copy()
        self.rates = rates[:n].copy()
        self.totals = np.array(totals)
        return self

    def _locate(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each ``x``'s panel, and its place in it as a share of it."""
        k = np.searchsorted(self.edges, x, side="left") - 1
        k = np.clip(k, 0, len(self.rates) - 1)
        return k, (x - self.edges[k]) / np.diff(self.edges)[k]

    def count(self, x: np.ndarray) -> np.ndarray:
        """The expected count at ``x`` (positive, up to the horizon)."""
        out = np.asarray(self.first(x), dtype=float).copy()
        late = np.flatnonzero(x > self.edges[0])
        if late.size:
            k, place = self._locate(x[late])
            gained = np.einsum("ik,ik->i", _running(place), self.rates[k])
            out[late] = self.totals[k] + np.diff(self.edges)[k] * gained
        return out

    def probabilities(self, x: np.ndarray, most: int) -> np.ndarray:
        """``(len(x), most + 1)``: the chance of exactly ``0, ..., most``
        failures by each ``x``, on the panels ``solve`` chose (with few
        enough events in each: the time of one failure is a narrower thing
        than the rate of them all, which can be constant).

        With ``f_n`` the density of the ``n``-th failure's time, exactly
        ``n`` by ``t`` has the chance ``int_0^t survive(s, t) f_n(s) ds``,
        and taking it from ``P(N >= n)`` leaves ``P(N >= n + 1)``, whose
        density is ``f_{n+1}``."""
        rule = _panel_rule()
        c = rule["c"]
        n_panels = len(self.rates)
        at_end = np.zeros(most)
        early = np.zeros(most)
        early[:1] = at_end[:1] = self._first_at(self.edges[0])
        density = np.zeros((n_panels, _P, most))
        exactly = np.zeros((n_panels, _P, most + 1))
        to_density = np.linalg.inv(rule["running"])
        for j in range(n_panels):
            a, h = self.edges[j], self.edges[j + 1] - self.edges[j]
            point, past, own = self._weights(self.edges[: j + 1], a, h)
            known = point[:, None] * early
            known += past @ density[:j].reshape(-1, most)
            at_least = self.first(a + c * h)
            exactly[j, :, 0] = 1.0 - at_least
            for n in range(most):
                if at_least[-1] < 1e-18:
                    # (nor can there have been any more)
                    break
                density[j, :, n] = to_density @ (at_least - at_end[n]) / h
                exactly[j, :, n + 1] = known[:, n] + own @ density[j, :, n]
                at_end[n] = at_least[-1]
                at_least = at_least - exactly[j, :, n + 1]
        out = np.zeros((x.size, most + 1))
        out[:, 0] = 1.0 - self.first(x)
        if most:
            out[:, 1] = self.first(x)
        late = np.flatnonzero(x > self.edges[0])
        if late.size and n_panels:
            k, place = self._locate(x[late])
            values = np.einsum("ik,ikn->in", _lagrange(c, place), exactly[k])
            out[late, 1:] = values[:, 1:]
        return np.clip(out, 0.0, 1.0)


# -- the virtual age is the whole state --------------------------------------


class VirtualAgeCount:
    """
    The expected count of a process whose state is its virtual age ``v``:
    it ages at rate 1, fails with the lifetime's hazard at that age, and a
    failure at age ``v`` leaves it at age ``keep * v``.

    Followed backward: ``U(t, v)``, the expected number of failures in the
    next ``t`` from age ``v``, obeys, over a step ``h``, ::

        U(t + h, v) = S_v(h) U(t, v + h)
                      + int_0^h [1 + U(t + h - y, keep (v + y))] dF_v(y)

    with ``F_v = 1 - S_v`` the residual life's distribution at age ``v``,
    and the count at ``t`` from new is ``U(t, 0)``, for every ``t`` from one
    march. ``U`` is smooth where the distribution of the age has jumps and
    a lump at the systems yet to fail, so it takes high-order polynomials:
    in age on panels, crowded at 0, and in time through three Radau points
    of each step, the first steps growing from very small ones. The
    integral against ``F_v`` is done by parts, so it needs no density.

    Parameters
    ----------
    hazard : callable
        The lifetime's cumulative hazard, on arrays.
    keep : float
        The share of the age a repair leaves (Kijima's ``q``, ``1 - rho``).
    horizon : float
        The latest time.
    start : array_like, optional
        The ages :meth:`count_from` starts from, 0 if not given.
    aged : AgedHazard, optional
        The lifetime's hazard at ages of any size: needed where repairs age
        a unit (``keep > 1``), to ages at which the cumulative hazards of a
        step's two ends no longer differ in the digits they are held to.
    """

    #: Most values (age points times steps) of one march.
    max_size = 60_000_000
    _points = 7
    _stages = 3
    #: Points in the time to failure, for the integral against ``F_v``.
    _inner = 6

    def __init__(
        self,
        hazard: Callable[[np.ndarray], np.ndarray],
        keep: float,
        horizon: float,
        start: Any = 0.0,
        aged: AgedHazard | None = None,
    ) -> None:
        self.hazard = hazard
        self.aged = aged if keep > 1.0 else None
        if keep > 1.0:
            # The age a repair leaves spans as many powers of ten, over the
            # points in the time to a failure soon after the last.
            self._inner = min(6 + 2 * int(np.log10(keep)), 14)
        self.keep = float(keep)
        self.horizon = float(horizon)
        self.start = np.atleast_1d(np.asarray(start, dtype=float))
        #: The failures that take a unit past the oldest age, where that
        #: would matter.
        self.reached_by = np.inf
        self.passed = False
        #: The oldest a unit can be by the horizon if repairs age none.
        self.reach = self.horizon + float(self.start.max())
        self.oldest = self._oldest_age()
        self.width = self._step_scale()
        #: The age up to which the panels are as even as the steps.
        self.near = min(self.oldest, self.reach)
        if self.keep > 1.0 and self.near > 1000.0 * self.width:
            self.near = min(self.near, self.horizon)

    def _first(self, t: Any, age: float = 0.0) -> np.ndarray:
        """The chance of a failure within ``t`` from ``age``."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        return -np.expm1(-self._gained(age + 0.0 * t, t))

    def _gained(self, age: np.ndarray, t: np.ndarray) -> np.ndarray:
        """The cumulative hazard from ``age`` to ``age + t``."""
        if self.aged is not None:
            return self.aged.gained(age, t)
        with np.errstate(over="ignore", invalid="ignore"):
            return self.hazard(age + t) - self.hazard(age)

    def _oldest_age(self) -> float:
        """An age no system passes before the horizon, or passes with a
        chance below ``e**-40``: from a repair at or below ``keep * v`` it
        would have to survive to ``v``, as it would from the age it starts
        at. The march stops the age there, so
        where no such age comes first it is set past the horizon: the
        corner it makes stays clear of the ages that matter."""
        if self.keep > 1.0:
            return self._settled_age()
        far = self.horizon + self.reach
        ages = far * np.linspace(0.0, 1.0, 4001)[1:]
        with np.errstate(over="ignore", invalid="ignore"):
            last = np.maximum(self.keep * ages, self.start.max())
            gained = self.hazard(ages) - self.hazard(last)
        past = np.flatnonzero((ages > last) & ~(gained < 40.0))
        return float(ages[past[0]]) if past.size else far

    def _settled_age(self) -> float:
        """Where repairs age a unit, each to ``keep`` times its age: the age
        past which the hazard changes too little to matter by the horizon.
        (It no longer rises there, or the count is infinite.) It can fall as
        slowly as any power of the age, so this can be any number of powers
        of ten past the horizon."""
        if self.aged is None:
            return self.reach * 1e8
        ages = np.geomspace(
            self.reach, max(_memory_counts._FARTHEST, self.reach), 4001
        )
        rate = self.aged.any_rate(ages)
        # (as far as the lifetime can be evaluated)
        bad = np.flatnonzero(~np.isfinite(rate))
        size = max(int(bad[0]) if bad.size else ages.size, 1)
        ages, rate = ages[:size], np.nan_to_num(rate[:size])
        most = np.maximum.accumulate(rate[::-1])[::-1]
        least = np.minimum.accumulate(rate[::-1])[::-1]
        near = np.flatnonzero((most - least) * self.horizon <= 1e-10)
        oldest = float(ages[near[0]]) if near.size else float(ages[-1])
        #: The failures it takes to get there, if the hazard still changes.
        ends = near.size == 0 or near[0] == ages.size - 1
        if ends and rate[-1] * self.horizon > 1e-10:
            self.reached_by = np.log(oldest / self.reach) / np.log(self.keep)
        return max(oldest, 2.0 * self.reach)

    def _step_scale(self) -> float:
        """The first level's step: half the time in which the first
        failure's chance goes from 0.1 to 0.9, or in which the oldest
        systems pick up a cumulative hazard of 1, and at most an eighth
        of the horizon."""
        far = self.horizon
        ages = np.linspace(0.0, min(self.oldest, self.reach), 4001)
        chance = self._first(ages)
        lo, hi = np.interp([0.1, 0.9], chance, ages)
        scale = min(far / 8.0, self.oldest / 4.0)
        return min(scale, 0.5 * (hi - lo)) if hi > lo else scale

    def _graded(self, first: float, ratio: float = 2.0) -> list[float]:
        """``first`` divided by ``ratio`` again and again, down to a time in
        which a first failure has a chance below 1e-7, smallest first."""
        out: list[float] = []
        while self._first(first)[0] > 1e-7 and len(out) < 200:
            first /= ratio
            out.append(first)
        return out[::-1]

    def march(self, level: int) -> VirtualAgeCount:
        """Solve with the first level's steps halved ``level`` times."""
        if self.passed:
            raise NotResolved
        size = self.width / 2.0**level
        top = self.near
        n_ages = int(np.ceil(top / size))
        n_steps = int(np.ceil(self.horizon / size))
        if n_ages * self._points * n_steps > self.max_size:
            raise NotResolved
        edges = np.linspace(0.0, top, n_ages + 1)
        far: list[float] = []
        # (even in the logarithm of the age, near 0 and past the horizon)
        ratio = 1.0 + 2.0 ** (-0.5 * level) if self.keep > 1.0 else 2.0
        while top < self.oldest:
            wide = size * 2.0 ** min(len(far), 900)
            top = min(top + wide, top * ratio, self.oldest)
            far.append(top)
        near = self._graded(edges[1], ratio)
        self.edges = np.r_[0.0, near, edges[1:], far]
        places = _lobatto(self._points)
        inside = self.edges[:-1, None] + np.diff(self.edges)[:, None] * places
        self.ages = np.r_[inside[:, :-1].ravel(), self.edges[-1]]
        step = self.horizon / n_steps
        early = self._graded(step)
        steps = np.full(n_steps, step)
        if early:
            # small, small, 2 small, 4 small, ..., step / 2: one step. Each
            # is as long as the time before it, however small the rest, so
            # as the level rises they are divided too, and with them the
            # first whole steps, to at most a share of the time before.
            share = 1 + level // 2
            lengths = np.r_[early[0], early, steps[1:]]
            before = np.cumsum(lengths) - lengths
            before[0] = early[0]
            parts = np.ceil(share * lengths / before - 1e-9).astype(int)
            parts = np.maximum(parts, 1)
            steps = np.repeat(lengths / parts, parts)
        built = np.nan  # (steps as long as one another follow each other)
        now = np.zeros(self.ages.size)
        which, weight = self._at_ages(self.start)
        times, values = [0.0], []
        for h in steps:
            h = float(h)
            if h != built:
                solve, carried, constant = self._step(h)
                built = h
            stages = solve(carried @ now + constant)
            stages = stages.reshape(self._stages, -1)
            both = np.vstack([now, stages])
            values.append(np.einsum("sak,ak->sa", both[:, which], weight))
            now = stages[-1]
            times.append(times[-1] + h)
        if not np.all(np.isfinite(now)):
            raise NotResolved
        most = float(now.max())
        if self.reached_by < most + 7.0 * np.sqrt(most) + 5.0:
            # Units pass the oldest age the lifetime can be evaluated at, as
            # they do on any finer grid.
            self.passed = True
            raise NotResolved
        self.times = np.array(times)
        self.values = np.array(values)
        return self

    def _at_ages(self, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The age points and weights that interpolate at the ages ``v``
        (an age past the oldest is taken as it)."""
        v = np.minimum(v, self.edges[-1])
        k = np.searchsorted(self.edges, v, side="right") - 1
        k = np.clip(k, 0, self.edges.size - 2)
        place = (v - self.edges[k]) / (self.edges[k + 1] - self.edges[k])
        which = k[..., None] * (self._points - 1) + np.arange(self._points)
        return which, _lagrange(_lobatto(self._points), place)

    def _step(self, h: float) -> tuple:
        """One step of ``h`` as a linear system for the values at its
        Radau times: its factorisation, the matrix acting on the values at
        the start of the step, and the constant."""
        ages, n = self.ages, self.ages.size
        c = _radau(self._stages)
        in_time = np.r_[0.0, c]
        # The time to failure is y = c h z**3, which smooths a residual
        # life that starts like a power of y.
        z = _lobatto(self._inner)
        zg, wg = _gauss(16)
        slopes = _lagrange(z, zg) @ _differentiation(z)
        if self.aged is not None and np.isinf(self.aged.end):
            # (a cumulative hazard can pass the largest number all the same)
            gone = np.zeros(n, dtype=bool)
        else:
            gone = np.isinf(self.hazard(ages))

        def fails(y: np.ndarray) -> np.ndarray:
            gained = self._gained(ages[:, None], y)
            chance = -np.expm1(-np.maximum(gained, 0.0))
            # past the end of a bounded support: it fails at once
            return np.where(gone[:, None], 1.0, chance)

        constant = np.empty(self._stages * n)
        before: list[tuple] = []
        within: list[tuple] = []
        for i, ci in enumerate(c):
            span = ci * h
            rows = i * n + np.arange(n)
            by_end = fails(np.array([span]))
            constant[rows] = by_end[:, 0]
            # int g dF = g F | - int g' F, for g each polynomial in z
            weight = -(fails(span * zg**3) * wg) @ slopes
            weight[:, -1] += by_end[:, 0]
            which, value = self._at_ages(ages + span)
            before.append((rows[:, None], which, value * (1.0 - by_end)))
            wait = span * z**3
            which, value = self._at_ages(self.keep * (ages[:, None] + wait))
            time = _lagrange(in_time, (span - wait) / h)
            for stage in range(self._stages + 1):
                part = (weight * time[:, stage])[:, :, None] * value
                if stage == 0:
                    before.append((rows[:, None, None], which, part))
                else:
                    shifted = which + (stage - 1) * n
                    within.append((rows[:, None, None], shifted, part))

        def assemble(parts: list, columns: int) -> Any:
            r = [np.broadcast_to(a, v.shape).ravel() for a, _, v in parts]
            k = [b.ravel() for _, b, _ in parts]
            v = [v.ravel() for _, _, v in parts]
            index = (np.concatenate(r), np.concatenate(k))
            shape = (self._stages * n, columns)
            return sparse.csc_matrix((np.concatenate(v), index), shape=shape)

        system = sparse.identity(self._stages * n, format="csc")
        system = system - assemble(within, self._stages * n)
        carried = assemble(before, n).tocsr()
        if self.keep <= 1.0:
            return splu(system).solve, carried, constant
        # Where a unit only grows older, the value at an age depends on those
        # at older ones: from the oldest down, the system is all but
        # triangular, and its factors have next to nothing it has not.
        by_age = np.arange(self._stages * n).reshape(self._stages, n)
        order = by_age[:, ::-1].T.ravel()
        factors = splu(
            system[order][:, order].tocsc(),
            permc_spec="NATURAL",
            diag_pivot_thresh=0.0,
        )

        def solve(right: np.ndarray) -> np.ndarray:
            out = np.empty(right.shape)
            out[order] = factors.solve(right[order])
            return out

        return solve, carried, constant

    def count(self, x: np.ndarray) -> np.ndarray:
        """The expected count at ``x`` (positive, up to the horizon), from
        the first of the ages in ``start``."""
        return self.count_from(x)[0]

    def count_from(self, x: np.ndarray) -> np.ndarray:
        """``(ages, times)``: the expected count at ``x`` (positive, up to
        the horizon) from each age in ``start``.

        Between the steps' own times it is read off a polynomial through
        the step's Radau points and the ends of the two steps next to it:
        not of the count, whose start can be as sharp as the lifetime's,
        but of what it exceeds the chance of a first failure by, which
        starts later and smoother."""
        return np.array(
            [
                self._read(x, self.values[:, :, j], float(age))
                for j, age in enumerate(self.start)
            ]
        )

    def _read(self, x: np.ndarray, found: np.ndarray, age: float) -> Any:
        """The count at ``x`` from its values at the steps' points."""
        steps = len(found)
        k = np.searchsorted(self.times, x, side="left") - 1
        k = np.clip(k, 0, steps - 1)
        width = np.diff(self.times)[k]
        nodes = (
            self.times[k, None]
            + width[:, None] * np.r_[0.0, _radau(self._stages)]
        )
        values = found[k]
        ends = np.r_[0.0, found[:, -1]]
        for shift in (-1, 2):
            # (the horizon has no step after it, and 0 none before)
            other = np.where(
                (k + shift >= 0) & (k + shift <= steps), k + shift, -1
            )
            if np.any(other < 0):
                fallback = np.where(shift < 0, k + 3, k - 2)
                other = np.where(other < 0, fallback, other)
            other = np.clip(other, 0, steps)
            fresh = ~np.any(self.times[other, None] == nodes, axis=1)
            if not np.all(fresh):
                break
            nodes = np.c_[nodes, self.times[other]]
            values = np.c_[values, ends[other]]
        known = self._first(nodes.ravel(), age).reshape(nodes.shape)
        # (as shares of the step, against the smallest first times)
        places = (nodes - self.times[k, None]) / width[:, None]
        at = (x - self.times[k]) / width
        later = [
            _lagrange(place, one) @ row
            for place, one, row in zip(places, at, values - known)
        ]
        return self._first(x, age) + np.array(later)


# -- the time and the intensity reduction are the state ----------------------


class ReductionCount:
    """
    The expected count under ARI with full memory: at time ``t`` the
    intensity is the baseline's ``rate(t)`` less the reduction ``c`` in
    force (0 where that is negative), and a failure takes ``c`` to ``c +
    rho (rate(t) - c)``.

    The state followed is the share ``y = c / rate(t)`` of the intensity
    that is removed, and the clock the baseline's own cumulative intensity
    ``L``. On it the intensity is ``1 - y``, between 0 and 1 even where the
    baseline's is infinite at 0; a failure takes ``y`` to ``y + rho (1 -
    y)``, always in [0, 1]; and between failures ``y`` changes only as
    ``1 / rate``. Where the baseline falls ``y`` rises to 1 and the system
    never fails again, the rule the intensity's floor of 0 gives.

    The expected count to come is a smooth function of ``y``, so the
    distribution of ``y`` is carried by its action on polynomials: weights
    at ``n`` points, moved over each step by one matrix exponential. The
    exponent holds the exact changes in ``L`` and ``log rate`` over the
    step, and its error is in even powers of the step, which
    :func:`expected_count` extrapolates.

    ``start`` is the share removed at time 0 (0 for a new unit).
    """

    #: Most steps of one march.
    max_steps = 40_000

    def __init__(
        self,
        cif: Callable,
        rate: Callable,
        horizon: float,
        start: float = 0.0,
    ) -> None:
        self.cif = cif
        self.rate = rate
        self.horizon = float(horizon)
        self.start = float(start)

    def _times_at(self, level: np.ndarray) -> np.ndarray:
        """The times at which the cumulative intensity is ``level``, by
        bisection on ``log t``."""
        lo = np.full(level.shape, np.log(self.horizon) - 700.0)
        hi = np.full(level.shape, np.log(self.horizon))
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            short = self.cif(np.exp(mid)) < level
            lo, hi = np.where(short, mid, lo), np.where(short, hi, mid)
        return np.exp(hi)

    def _fall(self) -> float:
        """How far ``log rate`` falls to the horizon from the time by which
        a first failure has a chance of 1e-5, if it falls from the very
        start (a power law, infinite at 0); 0 for any other."""
        total = float(self.cif(np.array([self.horizon]))[0])
        early = self._times_at(np.array([1e-5, 1e-2]) * min(total, 1.0))
        with np.errstate(divide="ignore"):
            start, soon, end = np.log(self.rate(np.r_[early, self.horizon]))
        if not start - soon > 1.0:
            return 0.0
        return float(np.clip(start - end, 0.0, 18.0))

    def _scale(self, u: np.ndarray) -> tuple:
        """``y`` at the points ``u`` of [0, 1], its derivative, and the way
        back from ``y`` to ``u``.

        Under a baseline that is infinite at 0 the systems that go dormant
        about the horizon have, early on, a ``y`` as small as the ratio of
        the intensity at the horizon to that then: the points are spread
        evenly in ``log y`` over that range. Under any other they are
        crowded at both ends of [0, 1] alone."""
        fall = self._fall()
        if fall == 0.0:
            return u, np.ones(u.size), lambda y: y
        top = np.expm1(fall)
        y = np.expm1(fall * u) / top
        y[-1] = 1.0
        per_u = fall * np.exp(fall * u) / top
        return y, per_u, lambda y: np.log1p(y * top) / fall

    def base_grid(self, h: float) -> np.ndarray:
        """Steps of about ``h`` in ``log L`` up to ``L = 1`` and in ``2
        sqrt(L)`` past it (a later step moves ``y`` less), none of them
        changing ``log rate`` by more than ``2 h``."""
        total = float(self.cif(np.array([self.horizon]))[0])
        knee = np.log(min(total, 1.0))
        low = np.log(1e-12)
        n = max(int(np.ceil((knee - low) / h)), 1)
        levels = np.exp(np.linspace(low, knee, n + 1))
        if total > 1.0:
            root = np.sqrt(total)
            n = int(np.ceil(2.0 * (root - 1.0) / h)) + 1
            levels = np.r_[levels, np.linspace(1.0, root, n + 1)[1:] ** 2]
        times = np.r_[self._times_at(levels[:-1]), self.horizon]
        times = times[np.r_[True, np.diff(times) > 0]]
        for _ in range(40):
            with np.errstate(divide="ignore"):
                jump = np.abs(np.diff(np.log(self.rate(times))))
            wide = np.flatnonzero(jump > 2.0 * h)
            if not wide.size or times.size + wide.size > self.max_steps:
                break
            middle = 0.5 * (times[wide] + times[wide + 1])
            times = np.insert(times, wide + 1, middle)
        return times

    def march(
        self, times: np.ndarray, rho: float, n: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """At each of ``times``: the cumulative baseline intensity, the
        expected count, and the count's rate per unit of the former."""
        if times.size > self.max_steps:
            raise NotResolved
        u = 0.5 * (1.0 - np.cos(np.pi * np.arange(n) / (n - 1)))
        y, per_u, to_u = self._scale(u)
        after = np.clip(to_u(y + rho * (1.0 - y)), 0.0, 1.0)
        jump = (1.0 - y)[:, None] * (_lagrange(u, after) - np.eye(n))
        drift = (y / per_u)[:, None] * _differentiation(u)
        cif = self.cif(times)
        with np.errstate(divide="ignore"):
            log_rate = np.log(self.rate(times))
        weights = np.zeros(n + 1)
        weights[:n] = _lagrange(u, to_u(np.array([self.start])))[0]
        count = np.empty(times.size)
        slope = np.empty(times.size)
        count[0] = cif[0] * (1.0 - self.start)
        slope[0] = 1.0 - self.start
        exponent = np.zeros((n + 1, n + 1))
        for k in range(times.size - 1):
            dL, dr = cif[k + 1] - cif[k], log_rate[k + 1] - log_rate[k]
            if not np.isfinite(dr):
                # the baseline has fallen to 0: nothing more can fail
                count[k + 1 :], slope[k + 1 :] = count[k], 0.0
                break
            exponent[:n, :n] = dL * jump - dr * drift
            exponent[:n, n] = dL * (1.0 - y)
            if dr < 0:
                # y = 1 has no failure to come, now or later
                exponent[n - 1] = 0.0
                exponent[:, n - 1] = 0.0
                weights[n - 1] = 0.0
            weights[n] = 0.0
            weights = weights @ scipy.linalg.expm(exponent)
            count[k + 1] = count[k] + weights[n]
            slope[k + 1] = weights[:n] @ (1.0 - y)
        if not np.all(np.isfinite(count)):
            raise NotResolved
        return cif, count, slope

    def count(self, x: np.ndarray, rho: float, level: int) -> np.ndarray:
        """The expected count at ``x``: three marches, each with the last
        one's steps halved, extrapolated to a step of 0."""
        # A falling baseline needs the points more than the steps: which
        # systems go dormant before the horizon leaves a corner in y.
        times = self.base_grid(0.3 / 1.4**level)
        n = int(24 * 1.5**level)
        found = []
        for _ in range(3):
            cif, count, slope = self.march(times, rho, n)
            found.append(self._between(x, times, cif, count, slope))
            middle = 0.5 * (times[1:] + times[:-1])
            times = np.insert(times, np.arange(1, times.size), middle)
        once = [b + (b - a) / 3.0 for a, b in zip(found, found[1:])]
        return once[1] + (once[1] - once[0]) / 15.0

    def _between(
        self,
        x: np.ndarray,
        times: np.ndarray,
        cif: np.ndarray,
        count: np.ndarray,
        slope: np.ndarray,
    ) -> np.ndarray:
        """The count at ``x``: a cubic in ``L`` on each step."""
        at = self.cif(x)
        k = np.clip(np.searchsorted(times, x) - 1, 0, times.size - 2)
        width = cif[k + 1] - cif[k]
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(width > 0, (at - cif[k]) / width, 0.0)
        s = np.clip(s, 0.0, 1.0)
        value = (
            (1.0 + 2.0 * s) * (1.0 - s) ** 2 * count[k]
            + s * (1.0 - s) ** 2 * width * slope[k]
            + s**2 * (3.0 - 2.0 * s) * count[k + 1]
            - s**2 * (1.0 - s) * width * slope[k + 1]
        )
        return np.where(x <= times[0], at * (1.0 - self.start), value)


# -- which solver a model takes ----------------------------------------------


def _virtual_age_functions(
    model: Any,
) -> tuple[Callable[[np.ndarray], np.ndarray], float]:
    """The lifetime's cumulative hazard and the end of its support."""
    from .renewal_model import _lifetime_functions

    hazard, _, both = _lifetime_functions(model.model)
    if both is None:
        raise NoDirectCount(
            "the expected count is calculated for continuous lifetimes, "
            "and this one's cumulative hazard is a step function"
        )

    def on_arrays(t: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            return np.asarray(hazard(np.asarray(t, dtype=float)), dtype=float)

    support = getattr(model.model, "support", None)
    end = np.inf if support is None else float(np.asarray(support)[1])
    return on_arrays, end


def _baseline_functions(model: Any) -> tuple[Callable, Callable]:
    """An ARI model's cumulative baseline intensity and its intensity."""
    dist = model.model.dist
    params = np.asarray(model.model.params, dtype=float)

    def evaluate(function: Callable) -> Callable[[np.ndarray], np.ndarray]:
        def on_arrays(t: np.ndarray) -> np.ndarray:
            t = np.asarray(t, dtype=float)
            with np.errstate(all="ignore"):
                value = np.asarray(function(t, *params), dtype=float)
            return np.broadcast_to(value, t.shape)

        return on_arrays

    return evaluate(dist.cif), evaluate(dist.iif)


def last_active(
    rate: Callable,
    start: np.ndarray,
    end: np.ndarray,
    level: np.ndarray,
    halvings: int = 60,
) -> np.ndarray:
    """The last time in each ``(start, end)`` at which ``rate`` is at
    ``level`` or above, for one that has fallen below it by ``end``
    (``start`` if it is below from there on), after ``halvings`` halvings
    of the interval (of its logarithm while its ends are far apart: an
    ``end`` can be ``inf``). The area up to it changes with the square of
    its error, so 30 are enough for that."""
    lo, hi = start, np.minimum(end, 1e300)
    for _ in range(halvings):
        # (the square root of each, as their product can overflow)
        middle = np.sqrt(np.maximum(lo, 1e-300)) * np.sqrt(hi)
        middle = np.where(hi > 4.0 * lo, middle, 0.5 * (lo + hi))
        above = rate(middle) >= level
        lo, hi = np.where(above, middle, lo), np.where(above, hi, middle)
    return lo


def reduced_exposure(
    cif: Callable,
    rate: Callable,
    start: np.ndarray,
    end: np.ndarray,
    reduction: np.ndarray,
) -> np.ndarray:
    """The integral over ``(start, end]`` of the baseline intensity less
    ``reduction``, and 0 where that is negative.

    A falling baseline can drop below the reduction in force, after which
    the system does not fail again: the integral stops growing there. This
    is right for a baseline that does not rise again after it has fallen;
    one that can (on a clock) is refused by ``validate_ari_baseline``."""
    start, end, reduction = np.broadcast_arrays(start, end, reduction)
    stop = end
    below = np.flatnonzero(rate(end).ravel() < reduction.ravel())
    if below.size:
        flat = np.array(end, dtype=float).ravel()
        flat[below] = last_active(
            rate,
            start.ravel()[below],
            end.ravel()[below],
            reduction.ravel()[below],
        )
        stop = flat.reshape(end.shape)
    grown = cif(stop) - cif(start) - reduction * (stop - start)
    return np.maximum(grown, 0.0)


def can_stop(model: Any, events: int) -> bool:
    """Whether a system under an ARI model can stop failing for good before
    its ``events + 1``-th failure: its baseline's total is finite, or the
    baseline falls below what a repair can have taken off by then."""
    cif, rate = _baseline_functions(model)
    if np.isfinite(cif(np.array([np.inf]))[0]):
        return True
    rho = float(model.rho)
    if events < 1 or rho == 0.0:
        return False
    times = 2.0 ** np.arange(-1000.0, 1000.0)
    value = rate(times)
    value = value[np.isfinite(value)]
    # After n failures at about the same time the last m of them have
    # taken off this share of the intensity then.
    share = 1.0 - (1.0 - rho) ** min(model.m, events)
    highest = share * np.maximum.accumulate(value)
    if rho == 1.0:
        # (all of it: a baseline that never rises again leaves nothing)
        return bool(np.any(value[1:] <= highest[:-1]))
    return bool(np.any(value < highest * (1.0 - 1e-9)))


def _explodes(hazard: Callable, end: float) -> bool:
    """Whether a virtual age multiplied by a ``q > 1`` at each repair
    (Kijima II) can bring infinitely many failures in a finite time.

    After ``n`` repairs the age is at least of order ``q**n``, and the next
    failure takes about ``1 / h(age)``. The times add up to a finite total
    exactly where ``sum 1 / h(q**n)`` converges: where the hazard
    rises like a power of the age (or faster) or the support is bounded,
    and not where it falls or levels off. The power is read from the
    hazard over ages far past the lifetime's own scale: it holds as the age
    grows for the one and dies away for the other."""
    if np.isfinite(end):
        return True
    scale = 1.0
    while hazard(np.array([scale]))[0] < 1.0 and scale < 1e100:
        scale *= 2.0
    while hazard(np.array([scale]))[0] > 1.0 and scale > 1e-100:
        scale /= 2.0
    ages = scale * 10.0 ** np.array([3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    H = hazard(ages)
    if not np.all(np.isfinite(H)):
        return True
    # What H gains over a decade of age grows 10-fold from one decade to
    # the next for a constant hazard, and 10**(1 + power) for a rising one.
    gained = np.diff(H)
    if not np.all(gained > 0):
        return False
    power = np.log10(gained[[1, 4]] / gained[[0, 3]]) - 1.0
    return bool(power[1] > 1e-6 and power[1] > 0.5 * power[0])


def infinite_from(model: Any) -> float:
    """The time from which the expected count is infinite: ``inf`` if it is
    finite at every time.

    A repair that leaves the virtual age at ``keep`` times the time since
    new (Kijima I; ARA with memory ``m``, for which ``keep = (1 - rho)**m``
    once ``m`` failures have followed closely) brings a lifetime with a
    bounded support to the end of it at ``end / keep``: the failures pile
    up towards that time. Kijima II with ``q > 1`` can run away at once."""
    family = model._family()
    if family == "GeneralizedOneRenewal":
        raise NoDirectCount("G1 has its own calculation")
    if family == "ARI":
        return np.inf
    hazard, end = _virtual_age_functions(model)
    if family == "ARA":
        rho = float(model.rho)
        keep = 1.0 - rho
        if keep == 1.0:
            return end
        if np.isinf(model.m):
            return np.inf
        left = keep ** int(model.m)
        return end / left if left > 0 else np.inf
    keep = float(model.q)
    if keep == 1.0:
        return end
    if model.kijima_type == "i":
        return end / keep if keep > 0 else np.inf
    if keep > 1.0 and _explodes(hazard, end):
        # As soon as a first failure is possible.
        support = getattr(model.model, "support", (0.0, np.inf))
        earliest = max(float(np.asarray(support)[0]), 0.0)
        return float(np.nextafter(earliest, np.inf))
    return np.inf


def _last_failure_solver(
    model: Any, horizon: float
) -> "LastFailureCount | None":
    """The solver of a model whose next gap depends on the last failure's
    time alone, or ``None`` for any other."""
    family = model._family()
    if family == "ARI":
        rho = float(model.rho)
        if not (model.m == 1 or rho == 1.0):
            return None
        cif, rate = _baseline_functions(model)

        def survive(s: np.ndarray, t: np.ndarray) -> np.ndarray:
            return np.exp(-reduced_exposure(cif, rate, s, t, rho * rate(s)))

        return LastFailureCount(survive, lambda t: -np.expm1(-cif(t)), horizon)
    if family == "ARA":
        keep = 1.0 - float(model.rho)
        if not (model.m == 1 or keep == 0.0):
            return None
    else:
        keep = float(model.q)
        if not (model.kijima_type == "i" or keep == 0.0):
            return None
    hazard, _ = _virtual_age_functions(model)
    ends = np.asarray(getattr(model.model, "support", (0.0, np.inf)))
    ends = ends[np.isfinite(ends) & (ends > 0)].astype(float)

    def corners(t: float) -> np.ndarray:
        # The failure times s from which the age t - s + keep s at t is
        # an end of the lifetime's support.
        return (t - ends) / (1.0 - keep)

    def outlive(s: np.ndarray, t: np.ndarray) -> np.ndarray:
        age = keep * s
        with np.errstate(all="ignore"):
            gained = hazard(t - s + age) - hazard(age)
        return np.exp(-np.maximum(gained, 0.0))

    def first(t: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            return -np.expm1(-(hazard(t) - hazard(0.0 * t)))

    cut = corners if ends.size and keep != 1.0 else None
    return LastFailureCount(outlive, first, horizon, cut)


#: The panel tolerances of the levels of ``LastFailureCount``.
_PANEL_TOL = (1e-4, 1e-5, 1e-6, 1e-7, 1e-9)


def refusal(model: Any) -> str:
    """Why the model's expected count has no direct calculation, or an
    empty string if it has one."""
    family = model._family()
    if family != "ARI":
        try:
            _virtual_age_functions(model)
        except NoDirectCount as error:
            return str(error)
    return ""


def _by_memory(model: Any) -> bool:
    """Whether the next gap depends on the last ``m >= 2`` failure times. (Not
    where the repair is perfect or minimal, or where a failure has no weight
    to speak of by the time it is forgotten: that is full memory.)"""
    if model._family() not in ("ARA", "ARI") or not 1 < model.m < np.inf:
        return False
    rho = float(model.rho)
    return 0.0 < rho < 1.0 and (1.0 - rho) ** model.m > 1e-9


def tolerance(model: Any, chances: bool = False) -> float:
    """The change of the last refinement at which the model's expected count
    has settled, or the ``chances`` of each number."""
    if chances:
        if certain_from(model) > infinite_from(model):
            return _memory_counts.AWAY_TOL
        one = _is_minimal(model) or _last_failure_solver(model, 1.0)
        return TOL if one else _memory_counts.TOL
    return _memory_counts.TOL if _by_memory(model) else TOL


def _lifetime(model: Any) -> tuple[Callable, Callable, tuple[float, float]]:
    """The lifetime's cumulative hazard, its hazard rate and its support."""
    from .renewal_model import _lifetime_functions

    hazard, _ = _virtual_age_functions(model)
    both = _lifetime_functions(model.model)[2]

    def hazard_rate(t: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            return np.asarray(both(t)[1], dtype=float)  # type: ignore

    ends = np.asarray(getattr(model.model, "support", (0.0, np.inf)))
    return hazard, hazard_rate, (max(float(ends[0]), 0.0), float(ends[1]))


def _aged_hazard(model: Any) -> AgedHazard:
    """The lifetime's hazard at ages of any size."""
    from .renewal_model import _lifetime_functions

    hazard, _, both = _lifetime_functions(model.model)
    return AgedHazard(model.model, hazard, both)


def memory_solver(model: Any, horizon: float) -> "_memory_counts.MemoryCount":
    """The solver of a model whose next gap depends on the last ``m``
    failure times, or on all of them through one number (``m = inf``).
    Kijima's repairs are ARA's with ``rho = 1 - q``: type I with a memory of
    1 and type II with full memory."""
    if model._family() == "GeneralizedRenewal":
        rho = 1.0 - float(model.q)
        m = 1 if model.kijima_type == "i" else np.inf
    else:
        rho, m = float(model.rho), model.m
        # (where a failure has next to no weight by the time it is forgotten)
        if (1.0 - rho) ** m <= 1e-9:
            m = np.inf
    if model._family() == "ARI":
        cif, rate = _baseline_functions(model)
        at = rate(np.r_[horizon * np.logspace(-12, 0, 200), 0.0][:-1])
        falls = bool(np.any(np.diff(at) < -1e-12 * np.abs(at[1:])))
        return _memory_counts.MemoryCount(
            cif, rate, rho, m, ari=True, falls=falls
        )
    hazard, hazard_rate, ends = _lifetime(model)
    return _memory_counts.MemoryCount(
        hazard,
        hazard_rate,
        rho,
        m,
        ends=ends,
        away=np.isinf(m) and rho < 0.0 and _explodes(hazard, ends[1]),
        aged=_aged_hazard(model),
    )


def _expected_count(
    model: Any, x: np.ndarray, tol: float = TOL
) -> tuple[np.ndarray, float]:
    """
    The expected number of events by each time ``x`` (a 1-D array of
    positive, finite times) of an ARA, ARI or ``GeneralizedRenewal`` model,
    and the relative change of the last refinement: at most ``tol``, or
    more where the calculation did not settle.

    Raises :class:`NoDirectCount` for a lifetime whose cumulative hazard
    jumps, and :class:`NotResolved` where no refinement gave an answer.
    """
    reason = refusal(model)
    if reason:
        raise NoDirectCount(reason)
    x = np.asarray(x, dtype=float)
    out = np.full(x.shape, np.inf)
    finite = x < infinite_from(model)
    if not finite.any():
        return out, 0.0
    at = x[finite]
    horizon = float(at.max())
    family = model._family()
    restoration = float(model.restoration)
    if family == "ARI" and restoration == 0.0:
        out[finite] = _baseline_functions(model)[0](at)
        return out, 0.0
    if family != "ARI" and restoration == (0.0 if family == "ARA" else 1.0):
        hazard, _ = _virtual_age_functions(model)
        out[finite] = hazard(at) - hazard(0.0 * at)
        return out, 0.0
    if family != "ARI":
        hazard, _ = _virtual_age_functions(model)
        if hazard(np.array([horizon]))[0] <= hazard(np.zeros(1))[0]:
            # No first failure is possible yet.
            out[finite] = 0.0
            return out, 0.0
    by_last = _last_failure_solver(model, horizon)
    if by_last is not None:
        solver = by_last
        out[finite], change = settle(
            lambda level: solver.solve(_PANEL_TOL[level]).count(at),
            len(_PANEL_TOL),
            tol,
        )
        return out, change
    if _by_memory(model):
        memory = memory_solver(model, horizon)
        out[finite], change = _memory_counts.settled(
            lambda level: memory.counts(at, level), tol
        )
        return out, change
    if family == "ARI":
        cif, rate = _baseline_functions(model)
        reductions = ReductionCount(cif, rate, horizon)
        out[finite], change = settle(
            lambda level: reductions.count(at, restoration, level), 5, tol
        )
        return out, change
    keep = 1.0 - restoration if family == "ARA" else restoration
    hazard, _ = _virtual_age_functions(model)
    ages = VirtualAgeCount(hazard, keep, horizon, aged=_aged_hazard(model))
    out[finite], change = settle(
        lambda level: ages.march(level).count(at), 9, tol
    )
    return out, change


def expected_count(
    model: Any, x: np.ndarray, tol: float = TOL
) -> tuple[np.ndarray, float]:
    """:func:`_expected_count`, never falling: two times read off
    different polynomials can differ by less than the tolerance the wrong
    way round."""
    at, back = np.unique(np.asarray(x, dtype=float), return_inverse=True)
    value, change = _expected_count(model, at, tol)
    return np.maximum.accumulate(np.maximum(value, 0.0))[back], change


def _is_minimal(model: Any) -> bool:
    """Whether a repair leaves the system as it was (a Poisson process)."""
    same = 1.0 if model._family() == "GeneralizedRenewal" else 0.0
    return float(model.restoration) == same


def certain_from(model: Any) -> float:
    """The time from which infinitely many events are certain: ``inf`` if
    they never are. From :func:`infinite_from` on, except under Kijima II
    with ``q > 1``, where they only have a chance: until the end of the
    lifetime's support, which the virtual age is past by then."""
    if model._family() == "GeneralizedRenewal" and (
        model.kijima_type == "ii" and float(model.q) > 1.0
    ):
        return _virtual_age_functions(model)[1]
    return infinite_from(model)


def at_least(
    model: Any, x: float, tol: float = TOL
) -> tuple[np.ndarray, float]:
    """
    The chance of at least 0, 1, 2, ... events by ``x`` (positive and
    finite), and the change of the last refinement, for a model that
    :func:`refusal` does not refuse. The last entry is the chance of
    infinitely many: 0 except under Kijima II with ``q > 1``, or 1 from the
    time they are certain on (:func:`certain_from`).
    """
    if x >= certain_from(model):
        return np.ones(2), 0.0
    at = np.array([x])
    if _is_minimal(model):
        found, change = expected_count(model, at)
        mean = float(found[0])
        top = int(mean + 10.0 * np.sqrt(mean)) + 40
        if top > 10_000_000:
            raise NotResolved
        return np.r_[poisson.sf(np.arange(-1, top), mean), 0.0], change
    solver = _last_failure_solver(model, x)
    if solver is None:
        return _at_least_by_memory(model, at, tol)
    expected = np.zeros(1)

    def solve(level: int) -> np.ndarray:
        solver.solve(_PANEL_TOL[level], 1.0 / 2.0**level)
        expected[:] = solver.count(at)
        return solver.probabilities(at, top)[0]

    # As many numbers of events as have any chance: a guess from the mean,
    # and twice as many until those left out have none.
    likely = float(solver.solve(_PANEL_TOL[0]).count(at)[0])
    top = int(likely + 8.0 * np.sqrt(likely)) + 20
    while True:
        if top > 4096:
            raise NotResolved
        exactly, change = settle(solve, len(_PANEL_TOL), tol)
        if abs(1.0 - exactly.sum()) < 1e-9:
            break
        top *= 2
    # Two refinements can agree and be wrong; the mean is a check.
    mean_found = np.array([exactly @ np.arange(top + 1)])
    # (np.maximum: a mean that is not a number is no check, and max drops it)
    change = float(np.maximum(change, _apart(mean_found, expected)))
    more = np.minimum(np.cumsum(exactly[::-1])[::-1], 1.0)
    more[0] = 1.0
    return np.r_[more, 0.0], change


def _at_least_by_memory(
    model: Any, at: np.ndarray, tol: float
) -> tuple[np.ndarray, float]:
    """:func:`at_least` where the next gap depends on more than the last
    failure's time."""
    solver = memory_solver(model, float(at[0]))
    most = 4096

    def solve(level: int) -> np.ndarray:
        found = solver.march(at, level, by_number=True)[0]
        if found.size > most:
            raise NotResolved
        # (the chance of any number past those followed: of infinitely many)
        away = solver.lost[0]
        return np.r_[found, np.full(most - found.size, away)]

    found, change = _memory_counts.settled(solve, tol)
    away = found[-1]
    found = found[: int(np.flatnonzero(np.r_[1.0, found] != away)[-1])]
    found = np.clip(np.minimum.accumulate(np.r_[1.0, found, away]), 0, 1)
    return found, change


# -- less noise from the same simulation -------------------------------------


def _gap_states(model: Any, x: np.ndarray, item: np.ndarray) -> tuple:
    """For simulated rows ``x`` (events and ends of observation, grouped by
    ``item``): the time each row's gap starts, and ``exposure(rows, t)``,
    the cumulative intensity picked up from there to the times ``t``."""
    from .generalized_renewal import KijimaIIVirtualAges, _previous_in_item

    before = _previous_in_item(x, item)
    family = model._family()
    if family == "ARI":
        from .ari import _Reductions
        from .renewal_model import event_positions

        cif, rate = _baseline_functions(model)
        position = event_positions(item)
        reductions = _Reductions(position, model.m)(rate(x), float(model.rho))
        in_force = np.where(position > 0, np.r_[0.0, reductions[:-1]], 0.0)

        def exposure(rows: np.ndarray, t: np.ndarray) -> np.ndarray:
            return reduced_exposure(cif, rate, before[rows], t, in_force[rows])

        return before, exposure
    if family == "ARA":
        from .ara import ARAVirtualAges

        ages = ARAVirtualAges(x, item, model.m)(float(model.rho))
    elif family != "GeneralizedRenewal":
        raise NoDirectCount("G1 has its own calculation")
    elif model.kijima_type == "i":
        ages = float(model.q) * before
    else:
        gaps = _previous_in_item(x - before, item)
        with np.errstate(over="ignore"):  # (past the largest number: inf)
            ages = KijimaIIVirtualAges(gaps, item)(float(model.q))
    _virtual_age_functions(model)  # (refuses a step function)
    from .renewal_model import hazard_gained

    def grown(rows: np.ndarray, t: np.ndarray) -> np.ndarray:
        return hazard_gained(model.model, ages[rows], t - before[rows])

    return before, grown


def corrected_counts(
    model: Any,
    x: np.ndarray,
    times: np.ndarray,
    item: np.ndarray,
    event: np.ndarray,
    items: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    ``(items, len(x))`` arrays of each simulated system's number of events
    ``N`` by the sorted times ``x``, and of the cumulative intensity ``L``
    it has been exposed to by then, from the simulated rows: their
    ``times``, grouped by ``item`` (0, 1, ...) in time order, and whether
    each is an ``event`` or the end of the system's observation.
    """
    # The rows of an item: its events in time order, then its end.
    starts = np.searchsorted(item, np.arange(items))
    ends = np.searchsorted(item, np.arange(items), side="right")
    _, exposure = _gap_states(model, times, item)
    rows = np.arange(times.size)
    gained = exposure(rows, times)
    used = np.r_[0.0, np.cumsum(gained)]
    # Which of the times x each event counts towards first.
    column = np.searchsorted(x, times, side="left")
    counts = np.zeros((items, x.size + 1))
    np.add.at(counts, (item[event], column[event]), 1.0)
    counts = np.cumsum(counts, axis=1)[:, :-1]
    exposed = np.empty_like(counts)
    for j in range(x.size):
        row = starts + counts[:, j].astype(int)
        done = used[np.minimum(row, ends)] - used[starts]
        # The gap under way at x[j]; a sequence ended early has none.
        going = row < ends
        partial = np.zeros(items)
        partial[going] = exposure(row[going], np.full(int(going.sum()), x[j]))
        exposed[:, j] = done + partial
    return counts, exposed


def combine(
    counts: np.ndarray, exposed: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    The corrected estimate of the expected count at each time, and its
    standard error, from :func:`corrected_counts`.

    ``N - L`` has mean 0 for any of these processes, so ``N - b (N - L)``
    has the mean of ``N`` whatever ``b``; ``b = cov(N, N - L) / var(N -
    L)`` gives it the smallest variance. Estimating ``b`` from the same
    systems adds a bias of order 1 / items. Where no system has failed yet
    ``b`` is 1: the mean of ``L``, not 0.
    """
    items = counts.shape[0]
    excess = counts - exposed
    mean_n, mean_e = counts.mean(axis=0), excess.mean(axis=0)
    dn, de = counts - mean_n, excess - mean_e
    spread = np.sum(de**2, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        b = np.where(spread > 0, np.sum(dn * de, axis=0) / spread, 0.0)
    b = np.where(mean_n == 0, 1.0, b)
    left = np.sum((dn - b * de) ** 2, axis=0)
    error = np.sqrt(left / max(items - 2, 1) / items)
    return mean_n - b * mean_e, error


def corrected_simulation(
    model: Any,
    x: np.ndarray,
    items: int,
    random_state: Any,
    max_events: int = 10_000,
) -> tuple[np.ndarray, np.ndarray, Any]:
    """
    The expected number of events by each of ``x`` (a 1-D array of
    positive, finite times) from ``items`` simulated systems, each count
    corrected with the cumulative intensity its system used up
    (:func:`combine`), the standard error of each, and the simulated
    sequences (for their warnings).

    The systems are those a plain simulation to ``max(x)`` draws for the
    same seed.
    """
    from surpyval.recurrent.simulation import (
        simulate_sequences,
        warn_ended_early,
    )
    from surpyval.utils.rng import as_generator
    from surpyval.utils.warnings import caller_stacklevel

    at, back = np.unique(np.asarray(x, dtype=float), return_inverse=True)
    run = simulate_sequences(
        model._new_batch_sampler(items),
        items,
        as_generator(random_state),
        close=np.full(items, float(at[-1])),
        max_events=max_events,
    )
    warn_ended_early(run, caller_stacklevel())
    counts, exposed = corrected_counts(
        model, at, run.x, run.i, run.c == 0, items
    )
    count, error = combine(counts, exposed)
    unknown = at > run.lost_from
    count[unknown] = error[unknown] = np.nan
    # Each time has its own b, so the estimates can cross by a fraction of
    # their error: an expected count does not fall.
    return np.maximum.accumulate(count)[back], error[back], run
