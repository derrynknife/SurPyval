r"""Whether the population of sources that ``pooled_rate`` fits by maximum
likelihood is proven to be the best one, whatever the spread.

**Rates.** A source with ``x`` events in the time ``T`` is a cluster of
:mod:`surpyval.utils.frailty_proof` under a gamma frailty, of the constant
intensity ``m`` (the mean rate) over ``T``, and the variance is one over the
gamma's shape. The likelihood with a rate for each source is bounded, so there
is a maximum wherever there is an event: the spread cannot run off.

**Probabilities.** With the mean :math:`\mu` and :math:`\theta = 1 / (a + b)`
a source with ``x`` events in ``n`` trials adds

.. math::
    \sum_{k<x} \log(\mu + k\theta) + \sum_{k<n-x} \log(1 - \mu + k\theta)
    - \sum_{k<n} \log(1 + k\theta).

At any :math:`\theta` the likelihood :math:`L` is concave in :math:`\mu`, and
minus it is self-concordant, as a sum of minus logs of linear functions with
weights of 1 or more. So (Nesterov and Nemirovskii 1994) from any mean
:math:`\mu_i`, with :math:`\lambda^2 = L_\mu^2 / (-L_{\mu\mu})` there, below
1,

.. math::
    \max_\mu L(\mu, \theta) \le L(\mu_i, \theta)
    - \lambda - \log(1 - \lambda).

That is a ceiling for every :math:`\theta`, which touches the best likelihood
where :math:`\mu_i` is the best mean. The derivative of :math:`L(\mu_i,
\theta)` in :math:`\theta`, and both parts of :math:`\lambda`, are sums of
terms that fall with :math:`\theta` and of terms that rise, so over a range
they lie between numbers known from its ends. No spread is :math:`\theta =
0`, an ordinary point.

*A spread that runs off.* As :math:`(\mu + k\theta) / (1 + k\theta) \le 1`, and
the same for :math:`1 - \mu`, the likelihood is at most

.. math::
    N_1 \log \mu + N_0 \log(1 - \mu)
    + \sum \Big[\sum_{0<k<x} \log(1 + k\theta)
    + \sum_{0<k<n-x} \log(1 + k\theta) - \sum_{0<k<n} \log(1 + k\theta)\Big],

with :math:`N_1` sources that had an event and :math:`N_0` that had a trial
without one. The bracket is 0 for a source that had only events, or none, and
falls to minus infinity for any other. So one source with both is enough for a
maximum. Without one, every factor :math:`(\mu + k\theta) / (1 + k\theta)` with
``k`` of 1 or more rises with :math:`\theta`: where some source of each kind
had two trials or more, or either had, the likelihood rises for ever, and there
is no maximum.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from surpyval.utils.frailty_proof import (
    Ceilings,
    Family,
    Gamma,
    Histories,
    Verdict,
    Windows,
    best_points,
    highest_between,
    prove,
)

#: The most trials of one source: the sums have a term to each.
_TRIALS = 100_000
#: How many numbers an array may hold.
_AT_ONCE = 2_000_000


class _Counts:
    """How many sources have more than ``k`` events, trials without one, and
    trials, for each ``k``. The points are the values of the mean."""

    def __init__(self, x: NDArray, n: NDArray) -> None:
        most = int(n.max())
        self.k = np.arange(most, dtype=float)

        def more(count: NDArray) -> NDArray:
            of = np.bincount(count.astype(int), minlength=most + 1)
            return (count.size - np.cumsum(of)[:most]).astype(float)

        self.events, self.none, self.trials = more(x), more(n - x), more(n)
        #: What is left of the trials where each event, and each trial
        #: without one, has taken a factor ``1 + k theta`` of its own.
        self.net = self.events + self.none - self.trials
        self.size, self.most = float(n.sum()), float(most)

    @staticmethod
    def at(phi: NDArray) -> NDArray:
        return phi


class BetaBinomial(Family):
    """The beta-binomial likelihood, by the mean and ``1 / (a + b)``. A
    ceiling keeps the mean."""

    def scale(self, value: float) -> float:
        # (the logs of 1 + k theta cancel within each term)
        return abs(value) + self.h.trials[0] * (1.0 + np.log1p(self.h.size))

    def value(self, points: NDArray, of: NDArray) -> NDArray:
        h, t = self.h, of[:, :1] * self.h.k
        out = (
            np.log((points + t) / (1.0 + t)) @ h.events
            + np.log1p(-points / (1.0 + t)) @ h.none
            + np.log1p(t) @ h.net
        )
        inside = (points[:, 0] > 0) & (points[:, 0] < 1)
        return np.where(inside & np.isfinite(out), out, -np.inf)

    def slopes(self, points: NDArray, of: NDArray) -> "tuple":
        h, t = self.h, of[:, :1] * self.h.k
        up, down = 1.0 / (points + t), 1.0 / (1.0 - points + t)
        slope = up @ h.events - down @ h.none
        minus = up**2 @ h.events + down**2 @ h.none
        return slope[:, None], minus[:, None, None]

    def ceilings(self, phi: NDArray, theta: NDArray) -> "Ceilings | None":
        of = theta[:, None]
        out = []
        step = max(1, _AT_ONCE // self.h.k.size)
        for a in range(0, theta.size, step):
            rows = slice(a, a + step)
            found = best_points(
                self.h, self.value, self.slopes, phi[rows], of[rows]
            )
            if found is None:
                return None
            best, value, g, S = found
            short = self._over(np.abs(g[:, 0] * S[:, 0, 0]))
            out.append(Ceilings(theta[rows], best, value, short, best))
        return Ceilings(*(np.concatenate(part) for part in zip(*out)))

    @staticmethod
    def _over(size: NDArray) -> NDArray:
        """How far the best is above the likelihood at a mean with a Newton
        step of this ``size``."""
        with np.errstate(divide="ignore", invalid="ignore"):
            out = -size - np.log1p(-size)
        return np.where(size < 1.0, np.maximum(out, 0.0), np.inf)

    def above(self, c: Ceilings, at: NDArray) -> NDArray:
        # (finer where there are many events to a source: the parts of the
        # derivative are as large as their number)
        h, Q = self.h, at.shape[1] - 1
        fine = 1 + int(np.sqrt(np.abs(h.net).sum() / (40.0 * h.trials[0])))
        share = np.arange(fine) / fine
        step = max(1, _AT_ONCE // h.k.size)
        out = np.empty((len(at), Q))
        for row, (theta, mean) in enumerate(zip(c.theta, c.mixed[:, 0])):
            inner = at[row, :-1, None] + np.diff(at[row])[:, None] * share
            grid = np.r_[theta, inner.ravel(), at[row, -1]]
            parts = [
                self._along(mean, grid[a : a + step, None])
                for a in range(0, grid.size, step)
            ]
            value, rising, falling, less, more, curve = np.concatenate(
                parts, axis=1
            )
            line = highest_between(
                grid[1:], value[1:] - value[0], rising[1:], falling[1:]
            )
            # The slope in the mean, ``more - less``: both fall, as does
            # what it is over
            most = np.maximum(more[1:-1] - less[2:], less[1:-1] - more[2:])
            over = self._over(np.maximum(most, 0.0) / np.sqrt(curve[2:]))
            both = np.where(np.isnan(line + over), np.inf, line + over)
            out[row] = both.reshape(Q, fine).max(axis=1) - c.short[row]
        return out

    def _along(self, mean: float, theta: NDArray) -> NDArray:
        """At one mean and each of ``theta``: the likelihood, the parts of
        its derivative in ``theta`` that rise and that fall, those of its
        derivative in the mean, of which the first is taken away, and minus
        its second."""
        h, k = self.h, self.h.k
        t = theta * k
        up, down, whole = 1.0 / (mean + t), 1.0 / (1.0 - mean + t), 1 / (1 + t)
        falling = (
            (1.0 - mean) * ((up * whole) @ (h.events * k))
            + mean * ((down * whole) @ (h.none * k))
            + whole @ (np.maximum(h.net, 0.0) * k)
        )
        return np.stack(
            [
                self.value(np.full((len(theta), 1), mean), theta),
                whole @ (np.minimum(h.net, 0.0) * k),
                falling,
                down @ h.none,
                up @ h.events,
                up**2 @ h.events + down**2 @ h.none,
            ]
        )

    def bend(self, c: Ceilings) -> NDArray:
        # (it bends down, as the best likelihood does: what is asked is how
        # wide that is)
        h, k = self.h, self.h.k
        t = c.theta[:, None] * k
        up, down = 1.0 / (c.mixed + t), 1.0 / (1.0 - c.mixed + t)
        along = (
            (1.0 / (1.0 + t)) ** 2 @ (h.trials * k**2)
            - up**2 @ (h.events * k**2)
            - down**2 @ (h.none * k**2)
        )
        return np.abs(along)

    def runs_off(self, phi: NDArray) -> "float | None":
        h = self.h
        up, down = h.events[0], h.none[0]
        both = up + down
        return float(sum(m * np.log(m / both) for m in (up, down) if m > 0))

    def far(self, theta: NDArray) -> NDArray:
        h = self.h
        return np.log1p(theta[:, None] * h.k[1:]) @ h.net[1:]


def prove_population(
    kind: str, x: NDArray, T: NDArray, mean: float, spread: float
) -> Verdict:
    """What is proven of a population of rates or probabilities (``kind``)
    with this ``mean`` and ``spread``, one over the gamma's shape or over the
    beta's ``a + b``."""
    if not (np.all(x == np.round(x)) and 0 < mean and np.isfinite(mean)):
        return Verdict(None, None, "not whole counts")
    family: Any
    if kind == "rate":
        G = x.size
        windows = Windows(
            np.zeros(G),
            np.asarray(T, dtype=float) / T.max(),
            np.ones((G, 1)),
            np.full(G, -1),
            np.arange(G),
        )
        family = Gamma(Histories(np.array([x.sum()]), x, windows))
        at = np.array([np.log(mean * T.max())])
    else:
        if T.max() > _TRIALS or not mean < 1:
            return Verdict(None, None, "too many trials")
        if 2 * x.sum() > T.sum():
            # (a small mean keeps its digits)
            x, mean = T - x, 1.0 - mean
        family, at = BetaBinomial(_Counts(x, T)), np.array([mean])
    return prove(family, at, spread)


def spread_runs_off(x: NDArray, n: NDArray) -> bool:
    """Whether the beta-binomial likelihood has no maximum: every source had
    only events or none, there are both, and one had two trials or more."""
    alike = (x == 0) | (x == n)
    return bool(
        np.all(alike) and 0 < np.count_nonzero(x) < x.size and np.any(n >= 2)
    )
