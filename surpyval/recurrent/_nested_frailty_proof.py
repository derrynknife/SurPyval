r"""Whether a nested-frailty fit is the maximum over both of its variances.

An item's intensity is multiplied by a gamma factor of its cluster, of
variance :math:`\theta_c`, and by one of its own, of variance
:math:`\theta_i`. With the variances held the log-likelihood is concave in
the intensity, and has a best value :math:`P(\theta_c, \theta_i)`, with a
ceiling just above it from tangent planes
(:mod:`surpyval.utils.maximum_proof`). Two facts carry these ceilings from a
few pairs of variances to all of them.

**Between.** The log density of the log of a gamma factor is :math:`c(a) + a
s`, with :math:`a = 1 / \theta`, :math:`s = y - e^y` and :math:`c(a) = a \log a
- \log\Gamma(a)`. So by Hölder's inequality the log-likelihood less :math:`c`
for each factor is convex in the two ``a``, and so is the best of it over the
intensity. In a cell of the two ``a``, ``P`` is then at most its highest value
at the four corners plus, for each factor, what the concave ``c`` rises above
its chord: at most :math:`(a_2 - a_1)^2 / 8` times
:math:`\psi'(a_1) - 1 / a_1`.

**Next to 0.** A gamma factor of variance :math:`\delta` is one of a smaller
variance times an independent one of mean 1. In the log of a cumulative
intensity, a cluster's term has a second derivative no lower than minus its
slope's size, so by Jensen's inequality

.. math:: P(\theta) \le P(\delta) + n (\log a - \psi(a)), \qquad a = 1 / \delta

for every :math:`\theta \le \delta`, ``n`` the number of events, in either of
the variances or both.

Large variances have the bounds of :mod:`surpyval.recurrent._frailty_proof`.
Where the best variance is 0 the second bound does not close, and nothing is
said.

It takes some hundreds of fits at held variances, so it is made on request.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.special import digamma, gammaln, polygamma

from surpyval.recurrent._frailty_proof import edge_of, shared_histories
from surpyval.utils.frailty_proof import (
    Gamma,
    Histories,
    Points,
    Verdict,
    best_points,
    level_planes,
    own_rates_ceiling,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN

#: The most pairs of variances to take, and at once
_MOST = 6000
_ROWS = 32
#: What the integrand falls by (in logs) before it is cut off, and the most
#: nodes over a cluster
_FALLEN = 42.0
_NODES = 6000
#: The most between two nodes, on the log of a cluster's factor. The rule's
#: error on ``exp(k y - e^y)`` is ``2 |Gamma(k + 2 pi i / step)| / Gamma(k)``,
#: near enough: 4e-13 at the worst ``k``, and 1.8e-9 with twice this
_STEP = 0.15


def _height(a: Any) -> Any:
    """``c(a) - a``: the log of the highest density of the log of a gamma
    factor. (By Stirling's series where the terms would cancel.)"""
    a = np.asarray(a, dtype=float)
    part = 1.0 / a**2
    series = (1.0 / 12.0 - part * (1.0 / 360.0 - part / 1260.0)) / a
    with np.errstate(all="ignore"):
        whole = a * np.log(a) - a - gammaln(a)
    return np.where(a > 100.0, 0.5 * np.log(a / (2.0 * np.pi)) - series, whole)


def _above_chord(low: float, high: float) -> float:
    """The most that ``c`` is above its chord from ``low`` to ``high``."""
    if low > 1e3:
        bend = 0.5 / low**2 + 1.0 / (6.0 * low**3)
    else:
        bend = float(polygamma(1, low)) - 1.0 / low
    return 0.125 * (high - low) ** 2 * bend


def _next_to_0(theta: float) -> float:
    """``log a - digamma(a)`` at ``a = 1 / theta``, or just above it."""
    if theta < 1e-3:
        return 0.5 * theta + theta**2 / 12.0
    return float(-np.log(theta) - digamma(1.0 / theta))


class _Posterior(NamedTuple):
    """What the integrals over the clusters' factors give."""

    value: NDArray
    #: The mean of each item's factor times its cumulative intensity, given
    #: the data
    mean: NDArray
    #: And of ``x / (1 + theta_i v A)``, ``x`` that mean given ``v``
    own: NDArray
    #: The weight of each node, and each ``x`` there
    weight: NDArray
    given: NDArray


class Nested:
    """The terms of a nested gamma frailty, for the items of ``h``."""

    def __init__(self, h: Histories, of_cluster: NDArray) -> None:
        self.h = h
        order = np.argsort(of_cluster, kind="stable")
        self.order = order
        _, self.first = np.unique(of_cluster[order], return_index=True)
        self.C = self.first.size
        self.size = np.diff(np.r_[self.first, order.size])
        self.of = np.repeat(np.arange(self.C), self.size)
        self.n = h.n[order]
        self.N = np.add.reduceat(self.n, self.first)

    def _sum(self, values: NDArray) -> NDArray:
        return np.add.reduceat(values, self.first, axis=1)

    def _log(
        self, y: NDArray, A: NDArray, a: NDArray, t: NDArray
    ) -> "tuple[NDArray, NDArray]":
        """The log of the integrand at ``y`` (rows, clusters, nodes), but for
        its constants, and ``theta_i v A`` of each item."""
        z = (t * A)[:, :, None] * np.exp(y[:, self.of, :])
        each = (self.n + 1.0 / t)[:, :, None] * np.log1p(z)
        # (with ``a`` added: the factor's own part is 0 at its highest)
        own = a[:, :, None] * (np.expm1(y) - y)
        return self.N[:, None] * y - own - self._sum(each), z

    def posterior(self, A: NDArray, of: NDArray) -> "_Posterior | None":
        """At the exposures ``A`` and the variances in the rows of ``of``."""
        A = A[:, self.order]
        a, t = 1.0 / of[:, :1], of[:, 1:]
        most = self.n + 1.0 / t
        whole = self._sum(A) + a
        # The mode, by Newton's method held within bounds
        largest = self._sum(t * A * most) + a
        low = np.log((self.N + a) / largest) - 1e-6
        high = np.log1p(self.N / a) + 1.0
        # (the slope at ``low`` is above 0 and at ``high`` below)
        y = 0.5 * (low + high)
        for _ in range(100):
            v = np.exp(y)
            z = t * A * v[:, self.of]
            slope = self.N + a - a * v - self._sum(most * z / (1.0 + z))
            bend = a * v + self._sum(most * z / (1.0 + z) ** 2)
            low, high = np.where(slope > 0, y, low), np.where(
                slope > 0, high, y
            )
            new = y + slope / bend
            new = np.where((new > low) & (new < high), new, 0.5 * (low + high))
            done = np.all(np.abs(new - y) < 1e-9)
            y = new
            if done:
                break
        spread = 1.0 / np.sqrt(bend)
        top = self._log(y[:, :, None], A, a, t)[0][:, :, 0]
        ends = []
        for side in (-1.0, 1.0):
            reach = 4.0 * spread
            for _ in range(60):
                at = y + side * reach
                fell = top - self._log(at[:, :, None], A, a, t)[0][:, :, 0]
                far = fell > _FALLEN
                if side < 0:
                    # (or where the integrand is an exponential, no more)
                    far |= np.exp(at) * whole * (1.0 + self.N) < 1e-16
                if far.all():
                    break
                reach = np.where(far, reach, 1.4 * reach)
            else:
                return None
            ends.append(at)
        step = np.minimum(_STEP, 0.5 * spread)
        count = int(np.ceil(np.max((ends[1] - ends[0]) / step))) + 1
        if not count <= _NODES:
            return None
        step = (ends[1] - ends[0]) / (count - 1)
        nodes = ends[0][:, :, None] + step[:, :, None] * np.arange(count)
        log, z = self._log(nodes, A, a, t)
        weight = np.exp(log - top[:, :, None])
        # The rest of the rule to the left, a geometric series
        weight[:, :, 0] /= -np.expm1(-(self.N + a) * step)
        total = weight.sum(axis=2)
        value = top + np.log(total * step) + _height(a)
        weight /= total[:, :, None]
        given = most[:, :, None] * z / (1.0 + z)
        at = weight[:, self.of, :]
        return _Posterior(
            value.sum(axis=1),
            np.sum(at * given, axis=2),
            np.sum(at * given / (1.0 + z), axis=2),
            weight,
            given,
        )

    # -- as :func:`best_points` and :func:`level_planes` read them ----------
    def value(self, points: Points, of: NDArray) -> NDArray:
        found = self.posterior(points.A, of)
        if found is None:
            return np.full(len(of), -np.inf)
        steps = np.log1p(of[:, 1:] * self.h.k)
        table = np.cumsum(np.c_[np.zeros(len(of)), steps], axis=1)
        return (
            self.h.events(points.phi)
            + found.value
            + table[:, self.h.whole].sum(axis=1)
        )

    def slopes(self, points: Points, of: NDArray) -> "tuple[NDArray, NDArray]":
        K, d = points.phi.shape
        found = self.posterior(points.A, of)
        if found is None:
            none = np.full((K, d), np.nan)
            return none, np.full((K, d, d), np.nan)
        back = np.argsort(self.order)
        mean, own = found.mean[:, back], found.own[:, back]
        each = points.B / points.A[:, :, None]
        slope = self.h.events_slope(points.phi) - np.einsum(
            "kj,kjp->kp", mean, each
        )
        minus = self.h.second(points, mean / points.A)
        minus = minus + np.einsum("kjp,kj,kjq->kpq", each, own - mean, each)
        # Less what the clusters' factors add between their items
        parts = np.einsum("kjn,kjp->kjnp", found.given, each[:, self.order])
        parts = np.add.reduceat(parts, self.first, axis=1)
        middle = np.einsum("kcn,kcnp->kcp", found.weight, parts)
        minus -= np.einsum("kcn,kcnp,kcnq->kpq", found.weight, parts, parts)
        minus += np.einsum("kcp,kcq->kpq", middle, middle)
        return slope, minus + self.h.events_curve(points.phi)

    def ceilings(
        self, phi: NDArray, of: NDArray
    ) -> "tuple[NDArray, NDArray, NDArray] | None":
        """The best points for the pairs of variances in the rows of ``of``,
        their values, and how far a ceiling is above each."""
        found = best_points(self.h, self.value, self.slopes, phi, of)
        if found is None:
            return None
        phi, value, g, S = found

        def slope(near: NDArray, at: NDArray) -> "tuple[NDArray, NDArray]":
            return self.slopes(self.h.at(near), at)[0], np.zeros((len(at), 1))

        planes = level_planes(slope, phi, of, g, S)
        return None if planes is None else (phi, value, planes[0])

    def largest(self, phi: NDArray, start: float) -> "NDArray | None":
        """Variances past which the log-likelihood is below ``start``,
        whatever the other is."""
        own = own_rates_ceiling(self.h, phi)
        if own is None:
            return None
        some, n = self.h.n > 0, self.n
        alone = np.where(n > 0, n * np.log(np.maximum(n, 1.0)) - n, 0.0)
        gain = np.where(n > 0, gammaln(np.maximum(n, 1.0)) - alone, np.inf)
        with_one = self.N > 0
        rest = own + alone.sum()
        rest += np.minimum.reduceat(gain, self.first)[with_one].sum()
        count = self.h.n[some]
        by_item = own + float(count @ np.log(count))
        grid = 0.1 * 1.25 ** np.arange(160)
        falls = [
            rest + with_one.sum() * _height(1.0 / grid) < start,
            by_item + Gamma(self.h).far(grid) < start,
        ]
        if not (falls[0].any() and falls[1].any()):
            return None
        return np.array([grid[np.argmax(f)] for f in falls])


def prove_nested(
    h: Histories, of_cluster: NDArray, phi: NDArray, theta: NDArray
) -> Verdict:
    """Whether the log-likelihood is nowhere more than
    :data:`PROVEN_WITHIN` above its value at ``phi`` and the variances
    ``theta``, of the clusters' and the items' factors. ``better`` has both
    variances in the place of the one."""
    with np.errstate(all="ignore"):
        return _prove(Nested(h, of_cluster), phi, np.asarray(theta, float))


def _prove(family: Nested, phi: NDArray, theta: NDArray) -> Verdict:
    if not np.all(theta > 0):
        return Verdict(None, None, "a variance of 0")
    h = family.h
    start = float(family.value(h.at(phi[None]), theta[None])[0])
    lost = 1e-14 * (abs(start) + Gamma(h).scale(start)) + 1e-11 * family.C
    if not lost <= 0.1 * PROVEN_WITHIN:
        return Verdict(None, None, "the rounding of so large a likelihood")
    target = start + PROVEN_WITHIN - lost
    ends = family.largest(phi, start)
    if ends is None:
        return Verdict(None, None, "no ceiling for a variance that runs off")
    ends = np.maximum(ends, 2.0 * theta)
    factors, events = (family.C, h.G), float(h.n.sum())
    seen: dict = {}

    def above(low: float, high: float, side: int) -> float:
        if low == 0:
            return events * _next_to_0(high)
        return factors[side] * _above_chord(1.0 / high, 1.0 / low)

    # Cells of the two variances, each split where its bound is too high
    first = [np.r_[0.0, 0.1 * t, t * 3.0 ** np.arange(-1, 60)] for t in theta]
    edges = [np.r_[f[f < e], e] for f, e in zip(first, ends)]
    cells = [
        (a, b, c, d)
        for a, b in zip(edges[0], edges[0][1:])
        for c, d in zip(edges[1], edges[1][1:])
    ]
    gap = 0.0
    while cells:
        corners = {
            (x, y)
            for a, b, c, d in cells
            for x in ((a, b) if a > 0 else (b,))
            for y in ((c, d) if c > 0 else (d,))
        }
        new = np.array(sorted(corners - seen.keys())).reshape(-1, 2)
        if len(seen) + len(new) > _MOST:
            return Verdict(None, None, "too many ceilings", len(seen))
        for at in range(0, len(new), _ROWS):
            some = new[at : at + _ROWS]
            if seen:
                known = np.array(list(seen))
                far = np.abs(np.log(some[:, None]) - np.log(known)[None]).sum(
                    axis=2
                )
                near = [seen[tuple(known[k])][1] for k in far.argmin(axis=1)]
            else:
                near = [phi] * len(some)
            found = family.ceilings(np.array(near), some)
            if found is None:
                return Verdict(
                    None, None, "no ceiling at a pair of variances", len(seen)
                )
            for pair, p, value, short in zip(some, *found):
                if value > target:
                    return Verdict(
                        None, (p, tuple(pair)), "a better fit", len(seen)
                    )
                seen[tuple(pair)] = (float(value + short), p)
        left = []
        for a, b, c, d in cells:
            highest = max(
                seen[x, y][0]
                for x in ((a, b) if a > 0 else (b,))
                for y in ((c, d) if c > 0 else (d,))
            )
            more = above(a, b, 0), above(c, d, 1)
            if highest + sum(more) <= target:
                gap = max(gap, highest + sum(more) - start)
            elif more[0] >= more[1]:
                middle = np.sqrt(a * b) if a > 0 else 0.25 * b
                left += [(a, middle, c, d), (middle, b, c, d)]
            else:
                middle = np.sqrt(c * d) if c > 0 else 0.25 * d
                left += [(a, b, c, middle), (a, b, middle, d)]
        cells = left
    return Verdict(gap + lost, None, "", len(seen))


def check_nested(model: Any) -> Verdict:
    """:func:`prove_nested` of a fitted ``NestedFrailtyModel``. ``better``,
    if there is any, is ``(params, (theta_cluster, theta_item))``."""
    lik = getattr(model, "_lik", None)
    if lik is None or not hasattr(lik, "of_cluster"):
        return Verdict(None, None, "the model was restored without its data")
    k = lik.k
    params = np.asarray(model.params, dtype=float)
    kept = np.flatnonzero(~np.isnan(params[k + 2 :]))
    sd = lik.Z[:, kept].std(axis=0) if kept.size else np.ones(0)
    with np.errstate(all="ignore"):
        found = shared_histories(lik.dist, lik.layout, lik.Z[:, kept] / sd)
    if found is None:
        return Verdict(None, None, "the log intensity is not a line")
    h, line = found
    if h.rises is not None or h.G != lik.of_cluster.size:
        return Verdict(None, None, "not a likelihood of this form")
    if edge_of(lik.dist, h, 1):
        return Verdict(None, None, "nothing was watched from age 0")
    phi = np.r_[line.to(params[:k]), params[k + 2 :][kept] * sd]
    told = prove_nested(h, lik.of_cluster, phi, params[k : k + 2])
    if told.better is None:
        return told
    at, theta = told.better
    better = params.copy()
    better[:k] = line.back(at[:2])
    better[k : k + 2] = theta
    better[k + 2 + kept] = at[2:] / sd
    return told._replace(better=(better, theta))
