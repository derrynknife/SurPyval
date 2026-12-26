r"""Proof that a ``ChangePoint`` fit of ``YamadaDelayedS`` or
``RayleighDefects`` is the most likely there is, at every time of the change
that is allowed and for every other parameter (docs/proofs/growth.rst, Theorems
15a and 15b).

One system is watched from ``s`` to ``T``. Up to the change at ``tau`` the
model's clock ``v`` runs at the pace ``b``, and after it at ``c = b ratio``.
The rate on that clock is ``v exp(-v**k / k)``, ``k`` 1 for Yamada and 2 for
Rayleigh. Put ``b = rho (1 - p) / tau`` and ``c = rho p / (T - tau)``, so that
the clock ends at ``rho``, and let ``z = v / rho``, from 0 to 1. A failure is
at

.. math::
    z_i = (1 - p) \frac{x_i}{\tau} \;\text{ or }\;
    z_i = 1 - p + p \, \frac{x_i - \tau}{T - \tau}

before the change and after it. With the scale at its best and ``r = rho**k /
k`` the log-likelihood is, but for a constant,

.. math::
    P(r, p) = 2 n_1 \log(1 - p) + n_2 \log p + \sum_{late} \log z_i
    - r \sum_i z_i^k - N \log \int_{\sigma}^1 z e^{-r z^k} dz, \qquad
    \sigma = (1 - p) s / \tau .

**In r it is concave**, for every ``p``: a line less the log of an integral of
exponentials. ``r = 0`` is the limit in which no parameters are.

**In p**, at a fixed ``r``, it is a concave function plus a convex one: the
logs and ``-z**k`` are concave, and the integral is that of a log-concave
function up to 1 from an end that is linear in ``p``, whose log is concave.

**A cell** is a range of ``p``, with all ``r``. With ``r_m`` the best ``r`` at
the middle, ``P(r_m, p)`` is below the tangent of its concave part plus the
chord of the other. The slope in ``r`` at ``r_m`` is between two numbers for
all the ``p`` of the cell. Where at ``r_h > r_m`` it is below 0 for all of
them, every best ``r`` is below ``r_h``, and what is gained from ``r_m`` on is
at most the slope times ``r_h - r_m``; and so downwards. Both factors are of
the order of the cell's width: the ceiling is close to the second order.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from surpyval.utils.maximum_proof import PROVEN_WITHIN

from ._shape_cover import _ROUNDING, _moments, gap_of, watch_of

#: The most cells looked at, and the most numbers in a table of them.
_CELLS = 200_000
_TABLE = 2_000_000
_POWER = {"YamadaDelayedS": 1, "RayleighDefects": 2}


def rises_first(base: Any) -> bool:
    """Whether ``base`` is one of the two models that this proof is of."""
    from ._change_point_region import _kind

    return (_kind(base) or "") in _POWER


class History(NamedTuple):
    """One system's failures ``x``, watched from ``start`` to ``end``, and the
    power ``k`` of the model's clock."""

    x: NDArray
    start: float
    end: float
    k: int


class Cells(NamedTuple):
    """Ranges of ``p`` from ``a`` to ``b``, each at a ``tau`` and with
    ``early`` failures before the change."""

    tau: NDArray
    early: NDArray
    a: NDArray
    b: NDArray


def _integral(
    r: NDArray, sigma: NDArray, k: int
) -> tuple[NDArray, NDArray, NDArray]:
    """The log of the integral of ``z exp(-r z**k)`` from ``sigma`` to 1, and
    the mean and the variance of ``z**k`` under it."""
    low = sigma**k
    w = 1.0 - low
    m = _moments(r * w, 2)
    cut = [part * w ** (j + 1) for j, part in enumerate(m)]
    if k == 2:
        # (in u = z**2)
        mean = cut[1] / cut[0]
        var = np.maximum(cut[2] / cut[0] - mean**2, 0.0)
        return np.log(0.5 * cut[0]) - r * low, low + mean, var
    whole = low * cut[0] + cut[1]
    second = low * low * cut[0] + 2.0 * low * cut[1] + cut[2]
    mean = second / whole
    # (the variance only says where to look)
    return np.log(whole) - r * low, mean, np.maximum(w * w / 12.0, 1e-300)


class _Rows:
    """What the cells need of the failures: each one's ``z`` is ``z0 + p
    z1``."""

    def __init__(self, of: History, cells: Cells) -> None:
        x, tau = of.x, cells.tau[:, None]
        self.of, self.n = of, float(x.size)
        self.late = np.arange(x.size) >= cells.early[:, None]
        after = (x - tau) / (of.end - tau)
        self.z0 = np.where(self.late, 1.0, x / tau)
        self.z1 = np.where(self.late, after - 1.0, -x / tau)
        self.n1 = cells.early.astype(float)
        self.n2 = self.n - self.n1
        self.sigma = of.start / cells.tau
        # What does not depend on r and p
        with np.errstate(divide="ignore"):
            logs = np.where(self.late, 0.0, np.log(x))
        self.fixed = (
            np.sum(logs, axis=1)
            - 2.0 * self.n1 * np.log(cells.tau)
            - self.n2 * np.log(of.end - cells.tau)
        )

    def squares(self, p: NDArray) -> tuple[NDArray, NDArray]:
        """The sum of the ``z**k``, and its slope in ``p``."""
        z = self.z0 + p[:, None] * self.z1
        if self.of.k == 1:
            return np.sum(z, axis=1), np.sum(self.z1, axis=1)
        return np.sum(z * z, axis=1), 2.0 * np.sum(z * self.z1, axis=1)

    def concave(self, r: NDArray, p: NDArray) -> tuple[NDArray, ...]:
        """The concave part at ``p``, its slope, and the size of its terms."""
        z = np.where(self.late, self.z0 + p[:, None] * self.z1, 1.0)
        logs = np.sum(np.log(z), axis=1)
        q, dq = self.squares(p)
        parts = (2.0 * self.n1 * np.log1p(-p), self.n2 * np.log(p), logs)
        value = parts[0] + parts[1] + parts[2] - r * q + self.fixed
        slope = self.n2 / p - 2.0 * self.n1 / (1.0 - p) - r * dq
        slope = slope + np.sum(np.where(self.late, self.z1 / z, 0.0), axis=1)
        size = np.sum(np.abs(parts), axis=0) + r * q + np.abs(self.fixed)
        return value, slope, size + self.n

    def convex(self, r: NDArray, p: NDArray) -> NDArray:
        return -self.n * _integral(r, (1.0 - p) * self.sigma, self.of.k)[0]

    def slope(self, r: NDArray, p: NDArray) -> tuple[NDArray, NDArray]:
        """That of ``P`` in ``r``, and about how fast it falls."""
        _, mean, var = _integral(r, (1.0 - p) * self.sigma, self.of.k)
        return self.n * mean - self.squares(p)[0], self.n * var

    def spans(self, cells: Cells) -> tuple[NDArray, NDArray]:
        """The least and the greatest sum of the ``z**k`` over each cell."""
        a, b = cells.a, cells.b
        ends = self.squares(a)[0], self.squares(b)[0]
        most, least = np.maximum(*ends), np.minimum(*ends)
        if self.of.k == 2:
            curve = np.sum(self.z1**2, axis=1)
            at = -np.sum(self.z0 * self.z1, axis=1) / curve
            least = self.squares(np.clip(at, a, b))[0]
        return least, most

    def slopes(
        self, r: NDArray, cells: Cells, spans: tuple[NDArray, NDArray]
    ) -> tuple[NDArray, NDArray]:
        """The least and the greatest slope in ``r`` that any ``p`` of a cell
        has."""
        low = _integral(r, (1.0 - cells.b) * self.sigma, self.of.k)[1]
        high = _integral(r, (1.0 - cells.a) * self.sigma, self.of.k)[1]
        slack = _ROUNDING * self.n * 4.0
        return (
            self.n * low - spans[1] - slack,
            self.n * high - spans[0] + slack,
        )

    def best(self, p: NDArray) -> NDArray:
        """The best ``r`` at each ``p``, about: to a part in 1e6 or so."""
        q, sigma = self.squares(p)[0], (1.0 - p) * self.sigma

        def slope(r: NDArray) -> NDArray:
            return self.n * _integral(r, sigma, self.of.k)[1] - q

        low, high = np.zeros(p.size), np.ones(p.size)
        at_low, at_high = slope(low), slope(high)
        none = at_low <= 0
        for _ in range(60):
            rises = (at_high > 0) & ~none
            if not rises.any():
                break
            low = np.where(rises, high, low)
            at_low = np.where(rises, at_high, at_low)
            high = np.where(rises, 4.0 * high, high)
            at_high = np.where(rises, slope(high), at_high)
        for _ in range(12):
            # (the chord's zero, the end that stays being halved)
            mid = low + (high - low) * at_low / (at_low - at_high)
            here = slope(mid)
            rises = here > 0
            at_high = np.where(rises, 0.5 * at_high, here)
            high = np.where(rises, high, mid)
            at_low = np.where(rises, here, 0.5 * at_low)
            low = np.where(rises, mid, low)
            if np.all(none | (np.abs(here) < 1e-7 * self.n)):
                break
        return np.where(none, 0.0, mid)


def _ceilings(of: History, cells: Cells) -> tuple[NDArray, ...]:
    """A ceiling of ``P`` over each cell, whether ``r = 0`` can be the best
    somewhere in it, whether it is all over it, and the middle's value and
    ``r``."""
    rows = _Rows(of, cells)
    m, half = 0.5 * (cells.a + cells.b), 0.5 * (cells.b - cells.a)
    r = rows.best(m)
    value, slope, size = rows.concave(r, m)
    left, right = rows.convex(r, cells.a), rows.convex(r, cells.b)
    top = value + np.maximum(left - slope * half, right + slope * half)
    size = size + np.maximum(np.abs(left), np.abs(right))
    size = size + np.abs(slope) * half
    middle = value + rows.convex(r, m)
    spans = rows.spans(cells)
    falls, rises = rows.slopes(r, cells, spans)
    _, bend = rows.slope(r, m)
    # Up to where every best r is, and down to where
    gain = np.zeros(m.size)
    step = 1.5 * np.maximum(rises, 0.0) / bend + 1e-12
    todo = rises > 0
    for _ in range(80):
        if not todo.any():
            break
        shut = rows.slopes(r + step, cells, spans)[1] < 0
        gain = np.where(todo & shut, rises * step, gain)
        todo = todo & ~shut
        step = np.where(todo, 2.0 * step, step)
    gain = np.where(todo, np.inf, gain)
    step = np.minimum(1.5 * np.maximum(-falls, 0.0) / bend + 1e-12, r)
    todo, down = falls < 0, np.zeros(m.size)
    for _ in range(80):
        if not todo.any():
            break
        shut = (step >= r) | (rows.slopes(r - step, cells, spans)[0] > 0)
        down = np.where(todo & shut, -falls * step, down)
        todo = todo & ~shut
        step = np.where(todo, np.minimum(2.0 * step, r), step)
    down = np.where(todo, -falls * r, down)
    ceiling = top + np.maximum(gain, down) + _ROUNDING * size
    none = np.zeros(m.size)
    least, most = rows.slopes(none, cells, spans)
    ceiling = np.where(np.isnan(ceiling), np.inf, ceiling)
    return ceiling, least <= 0, most <= 0, middle, r


def _values(of: History, cells: Cells, p: NDArray) -> tuple[NDArray, NDArray]:
    """``P`` at ``p``, one for each cell, and the ``r`` that is best."""
    rows = _Rows(of, cells)
    r = rows.best(p)
    return rows.concave(r, p)[0] + rows.convex(r, p), r


def _first_cells(tau: NDArray, early: NDArray) -> Cells:
    share = np.array([0.0, 0.05, 0.12, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    share = np.append(share, [0.88, 0.95, 1.0])
    k = share.size - 1
    return Cells(
        np.repeat(tau, k),
        np.repeat(early, k),
        np.tile(share[:-1], tau.size),
        np.tile(share[1:], tau.size),
    )


def cover(
    of: History, cells: Cells, value: float, margin: float, limit: bool
) -> tuple[float | None, tuple[int, float, float] | None, Cells]:
    """A ceiling of ``P`` over all the cells, at most ``value + margin``, and
    below ``value`` where the best is at ``r = 0``; or a cell, a ``p`` and an
    ``r`` with a value above ``value + margin``; or neither. With ``limit``,
    cells all over which ``r = 0`` is the best are passed over: what is shown
    is that every curve is below ``value`` or below its own limit."""
    top, seen, slack = -np.inf, 0, 2.0 * _ROUNDING * (1.0 + abs(value))
    most = max(1, _TABLE // max(of.x.size, 1) // 8)
    while cells.a.size:
        seen += cells.a.size
        if seen > _CELLS:
            return None, None, cells
        parts = [
            _ceilings(of, Cells(*(v[i : i + most] for v in cells)))
            for i in range(0, cells.a.size, most)
        ]
        ceiling, some, every, middle, r = (
            np.concatenate(part) for part in zip(*parts)
        )
        best = int(np.nanargmax(np.where(r > 0, middle, -np.inf)))
        if r[best] > 0 and middle[best] > value + margin:
            p = 0.5 * float(cells.a[best] + cells.b[best])
            return None, (best, p, float(r[best])), cells
        done = ceiling <= np.where(some, value - slack, value + margin)
        top = max(top, float(np.max(ceiling[done], initial=-np.inf)))
        if limit:
            done = done | every
        cells = Cells(*(v[~done] for v in cells))
        mid = 0.5 * (cells.a + cells.b)
        if np.any((mid <= cells.a) | (mid >= cells.b)):
            return None, None, cells
        cells = Cells(
            np.append(cells.tau, cells.tau),
            np.append(cells.early, cells.early),
            np.append(cells.a, mid),
            np.append(mid, cells.b),
        )
    return top, None, cells


def _problem(
    base: Any, data: Any, ends: NDArray | None, tau: float | None
) -> tuple[History, NDArray, NDArray] | None:
    """The history, the times of the change that are looked at and the failures
    up to each; ``None`` for a model or data that are not judged."""
    from ._change_point_region import _kind

    k = _POWER.get(_kind(base) or "")
    ours = type(base).__module__.startswith("surpyval.recurrent.parametric.")
    if not ours or k is None:
        return None
    watch = watch_of(data.split_for_nhpp_likelihood())
    if watch is None or watch.counts.size or watch.start.size != 1:
        return None
    if watch.times[0] != 1 or np.any(watch.x == 0) or watch.start[0] < 0:
        return None
    # (divided by a power of 2, and so given back as they were)
    x = np.sort(watch.x) * watch.last
    start, end = (float(v[0]) * watch.last for v in (watch.start, watch.end))
    if ends is None:
        times = np.array([tau], dtype=float)
        early = np.searchsorted(x, times, "right")
    else:
        times = np.ravel(ends)
        early = np.column_stack(
            [
                np.searchsorted(x, ends[:, 0], "right"),
                np.searchsorted(x, ends[:, 1], "left"),
            ]
        ).ravel()
    if not (np.all(times > start) and np.all(times < end)):
        return None
    if np.any(early < 1) or np.any(early >= x.size):
        return None
    if np.any(x[early] <= times) and ends is None:
        return None
    if x[-1] <= start or np.any(times <= 0):
        return None
    return History(x, start, end, k), times, early


def _constant(of: History) -> float:
    """What the log-likelihood is more than ``P``."""
    n = float(of.x.size)
    return n * (float(np.log(n)) - 1.0)


def no_best_rising_change(
    base: Any, data: Any, ends: NDArray | None = None, tau: float | None = None
) -> bool:
    """Whether it is proven that no change in ``base`` is the most likely:
    each is less likely than the best with ``r = 0``, a rate in proportion to
    time that changes its pace, or than the one with its own ``p``."""
    problem = _problem(base, data, ends, tau)
    if problem is None:
        return False
    of, times, early = problem
    with np.errstate(all="ignore"):
        value = -np.inf
        p = np.linspace(0.0, 1.0, 33)[1:-1]
        for when, n1 in zip(times, early):
            a, b = 0.0, 1.0
            for _ in range(8):
                p = np.linspace(a, b, 35)[1:-1]
                row = Cells(np.full(p.size, when), np.full(p.size, n1), p, p)
                rows, none = _Rows(of, row), np.zeros(p.size)
                here = rows.concave(none, p)[0] + rows.convex(none, p)
                k = int(np.argmax(here))
                step = p[1] - p[0]
                a, b = max(p[k] - step, 0.0), min(p[k] + step, 1.0)
            value = max(value, float(here[k]))
        slack = 4.0 * _ROUNDING * (1.0 + abs(value))
        top, _, _ = cover(of, _first_cells(times, early), value, -slack, True)
    return top is not None


def prove_rising_change(
    base: Any,
    data: Any,
    log_likelihood: float,
    ends: NDArray | None = None,
    tau: float | None = None,
    fit: tuple[float, Any] | None = None,
) -> tuple[float | None, tuple[float, NDArray] | None] | None:
    """As ``_change_point_proof.prove_change``, for ``YamadaDelayedS`` and
    ``RayleighDefects``.

    Examples
    --------
    >>> from surpyval.recurrent import ChangePoint, YamadaDelayedS
    >>> from surpyval.recurrent.parametric._rising_change_proof import (
    ...     prove_rising_change,
    ... )
    >>> from surpyval.utils.recurrent_utils import handle_xicn
    >>> x, c = [2, 5, 7, 8, 9, 12, 13, 15, 30], [0] * 8 + [1]
    >>> data = handle_xicn(x, c=c, as_recurrent_data=True)
    >>> model = ChangePoint(YamadaDelayedS, tau=8.0).fit(x, c=c)
    >>> gap, better = prove_rising_change(
    ...     YamadaDelayedS, data, -model.neg_ll(), tau=8.0
    ... )
    >>> 0 <= gap < 1e-6, better is None
    (True, True)
    """
    problem = _problem(base, data, ends, tau)
    if problem is None:
        return None
    if not np.isfinite(log_likelihood):
        return None, None
    of, times, early = problem
    more = _constant(of)
    with np.errstate(all="ignore"):
        if fit is not None:
            here = _at_the_fit(of, times, early, *fit)
            if not here + more > log_likelihood - PROVEN_WITHIN:
                return None, None
        first = _first_cells(times, early)
        value = log_likelihood - more
        top, better, cells = cover(of, first, value, PROVEN_WITHIN, False)
        if top is not None:
            size = 4.0 * of.x.size + abs(log_likelihood) + abs(more)
            return gap_of(top + more, log_likelihood, size), None
        if better is None:
            return None, None
        k, p, r = better
        when = float(cells.tau[k])
        params = _params_at(of, when, p, r)
    return None, (when, params)


def _params_at(of: History, tau: float, p: float, r: float) -> NDArray:
    """The model's parameters at a place, the scale at its best."""
    rho = (of.k * r) ** (1.0 / of.k)
    b, c = rho * (1.0 - p) / tau, rho * p / (of.end - tau)
    # The events expected are a times the integral of v exp(-v**k / k)
    sigma = np.array([(1.0 - p) * of.start / tau])
    log_whole = _integral(np.array([r]), sigma, of.k)[0][0]
    a = of.x.size / (rho**2 * float(np.exp(log_whole)))
    return np.array([a, b if of.k == 1 else 1.0 / b, c / b])


def likelier_change(
    base: Any, data: Any, log_likelihood: float, tau: float
) -> NDArray | None:
    """The parameters of a change at ``tau`` that is more likely than
    ``log_likelihood`` by over 1e-6, the best of a grid of ``p`` with the best
    ``r`` for each; ``None`` where the grid has none. (A search can stop at a
    lower peak in ``p``; in ``r`` there is one.)"""
    problem = _problem(base, data, None, tau)
    if problem is None or not np.isfinite(log_likelihood):
        return None
    of, times, early = problem
    p = np.linspace(0.0, 1.0, 66)[1:-1]
    rows = Cells(np.full(p.size, times[0]), np.full(p.size, early[0]), p, p)
    with np.errstate(all="ignore"):
        value, r = _values(of, rows, p)
        value = np.where((r > 0) & np.isfinite(value), value, -np.inf)
        k = int(np.argmax(value))
        if not value[k] + _constant(of) > log_likelihood + PROVEN_WITHIN:
            return None
        return _params_at(of, float(tau), float(p[k]), float(r[k]))


def _at_the_fit(
    of: History, times: NDArray, early: NDArray, tau: float, params: Any
) -> float:
    """``P`` at a change's ``tau`` and ``p``, the ``r`` at its best; ``nan``
    where ``tau`` is none of the times."""
    _, shape, ratio = (float(v) for v in params)
    at = np.flatnonzero(times == tau)
    if not at.size:
        return float("nan")
    after = ratio * (of.end - tau)
    p = np.full(at.size, after / (tau + after))
    rows = Cells(times[at], early[at], p, p)
    return float(np.max(_values(of, rows, p)[0]))
