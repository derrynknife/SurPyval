r"""The mean life of an item under a schedule of services,
:math:`\int S(v(t))\,dt`, for :mod:`service_ageing
<surpyval.univariate.service_ageing>`.

The survival is smooth between two services, so the integral is taken by
Gauss-Legendre rules on pieces that end at each service, and where the life
passes given probabilities. A regular schedule has as many services as the
life is long. After ``_DIRECT`` of them the rest is summed by the
Euler-Maclaurin formula: with :math:`R` what an interval :math:`\tau` adds
to the effective age, :math:`g(w) = \int_0^\tau S(w + R(u))\,du` and
:math:`w = J R` where the pieces stopped,

.. math::
    \sum_{j \ge J} g(jR) = \frac{1}{R}\int_w^\infty g + \frac{g(w)}{2}
    - \frac{R\,g'(w)}{12} + O(R^3 g'''(w)),

where :math:`\int_w^\infty g = \int_0^\tau M(w + R(u))\,du` with
:math:`M(w) = \int_w^\infty S`, the distribution's own."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.univariate._service_rate import Schedule, aged
from surpyval.utils.aliases import canonical_name

#: Services taken one by one before the rest is summed by formula.
_DIRECT = 64

_X, _W = np.polynomial.legendre.leggauss(16)

#: Probabilities of failure at which a piece ends: graded towards 0, where
#: a survival function can start with an infinite slope.
_AT = np.concatenate(
    [
        10.0 ** np.arange(-15, -1),
        [0.03, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.97],
        1.0 - 10.0 ** np.arange(-2.0, -16.0, -1.0),
    ]
)


def _rule(edges: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
    """The nodes and weights of a Gauss-Legendre rule on each piece."""
    half = np.diff(edges)[:, None] / 2.0
    nodes = edges[:-1, None] + half + half * _X
    return nodes.ravel(), (half * _W).ravel()


def mean_life(
    base: Any,
    shape: str,
    core: tuple,
    ref: float,
    schedule: Schedule,
    tau: float | None = None,
) -> float:
    """The mean life under ``schedule``, or with ``tau`` its mean up to
    that age; ``base`` is the distribution of the effective age."""
    end = np.inf if tau is None else float(tau)
    if end == 0:
        return 0.0
    if core[0] == 0:  # a constant rate, in either shape
        return float(base.mean() if tau is None else base.mean(tau=end))

    def alive(t: npt.NDArray) -> npt.NDArray:
        v = schedule.effective(shape, t, core, ref)
        return np.asarray(base.sf(np.asarray(v, dtype=float)), dtype=float)

    with np.errstate(all="ignore"):
        marks = np.asarray(base.qf(_AT), dtype=float)
        marks = np.unique(marks[np.isfinite(marks) & (marks > 0)])
        passed = schedule.age_at(shape, marks, core, ref)
        passed = passed[np.isfinite(passed)]
        interval = np.inf
        if schedule.interval is not None:
            interval = float(np.ravel(schedule.interval)[0])
        if np.isfinite(interval):
            upto = min(end, _DIRECT * interval)
            services = np.arange(1, _DIRECT) * interval
        else:
            upto = min(end, np.max(passed, initial=0.0))
            services = np.zeros(0)
            if schedule.times is not None:
                services = schedule.times
                last = np.max(services, initial=0.0)
                upto = min(end, max(upto, last))
            if upto == 0:
                upto = ref
        edges = np.concatenate([[0.0, upto], services, passed])
        nodes, weight = _rule(np.unique(edges[edges <= upto]))
        area = float(np.sum(weight * alive(nodes)))
        if upto >= end or alive(np.array([upto]))[0] == 0:
            return area
        if np.isfinite(interval):
            return area + _regular(base, shape, core, ref, interval, end)
        return area + _tail(base, shape, core, alive, upto, end, area)


def _regular(
    base: Any,
    shape: str,
    core: tuple,
    ref: float,
    interval: float,
    end: float,
) -> float:
    """The survival's integral from the ``_DIRECT``-th service, one every
    ``interval``, to ``end``."""
    each = float(aged(shape, np.array([interval]), core, ref)[0])
    # a cycle in a few pieces: a rate can shoot up at its end
    u, weight = _rule(interval * np.array([0.0, 0.5, 0.8, 0.95, 1.0]))
    ages = np.asarray(aged(shape, u, core, ref), dtype=float)

    def cycle(f: Any) -> float:
        return float(np.sum(weight * np.asarray(f, dtype=float)))

    def ends(w: float) -> float:
        slope = -cycle(base.df(w + ages))
        return cycle(base.sf(w + ages)) / 2.0 - each * slope / 12.0

    def before(w: float) -> npt.NDArray:
        # The survival's integral to w, and from there to each age by a
        # rule of its own: a cycle is short beside w
        v = w + ages[:, None] * (_X + 1.0) / 2.0
        more = np.asarray(base.sf(v.ravel()), dtype=float).reshape(v.shape)
        return float(base.mean(tau=w)) + ages * (more @ _W) / 2.0

    first = _DIRECT * each
    if np.isinf(end):
        whole = float(base.mean())
        if np.isinf(whole):
            return np.inf
        return cycle(whole - before(first)) / each + ends(first)
    count = np.ceil(end / interval) - 1.0
    last = count * each
    u_end, w_end = _rule(np.linspace(0.0, end - count * interval, 5))
    v_end = last + np.asarray(aged(shape, u_end, core, ref), dtype=float)
    return (
        cycle(before(last) - before(first)) / each
        + ends(first)
        - ends(last)
        + float(np.sum(w_end * np.asarray(base.sf(v_end), dtype=float)))
    )


def _tail(
    base: Any,
    shape: str,
    core: tuple,
    alive: Any,
    start: float,
    end: float,
    so_far: float,
) -> float:
    """The survival's integral past ``start``, with no more services."""
    if np.isinf(end):
        if shape == "exponential" and core[0] < 0:
            return np.inf  # the item stops ageing short of some lives
        if shape == "power" and canonical_name(base.dist) == "LogLogistic":
            # S falls as v^-beta, and v rises as t^(p + 1)
            if (core[1] + 1.0) * float(base.params[1]) <= 1.0:
                return np.inf
    total = 0.0
    y = (_X + 1.0) / 2.0
    # t = start exp(y), y in steps of 1
    for k in range(2000):
        t = start * np.exp(k + y)
        if t[-1] >= end:
            nodes, weight = _rule(np.linspace(start * np.exp(k), end, 9))
            return total + float(np.sum(weight * alive(nodes)))
        # (past the largest number a double holds, nothing is left)
        sf = np.where(np.isfinite(t), alive(t), 0.0)
        add = float(np.sum(_W / 2.0 * np.where(sf > 0, t * sf, 0.0)))
        total += add
        if not add > 1e-15 * (so_far + total):
            break
    return total
