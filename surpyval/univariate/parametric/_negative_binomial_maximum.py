r"""Proof that a NegativeBinomial fit is the maximum, over every ``r`` and
``p``, for counts seen exactly or censored in any way, without windows.

Write :math:`y = k - 1` for a count ``k``, :math:`\theta = 1 / r`,
:math:`m = r (1 - p) / p` for the mean of ``y`` and :math:`s = \log m`. Then

.. math::
    \log f(y) = \sum_{j < y} \log(1 + j\theta) - \log y! + y s
    - (y + 1/\theta) \log(1 + m\theta),

which at :math:`\theta = 0` is a Poisson's. Each row says that ``y`` is in a
set ``A`` of consecutive counts, from ``a`` to ``b`` (infinite for a unit
still running).

**1. One size at a time.** At a given ``r`` the log-likelihood is concave in
``s``. A NegativeBinomial is a Poisson count of mean :math:`\lambda G`, with
``G`` a gamma variable of shape ``r`` and :math:`\lambda = (1 - p) / p`. With
:math:`E_a < E_{b + 1}` the times of the ``a``-th and the ``(b + 1)``-th event
of a Poisson process of rate 1, ``y`` is in ``A`` exactly when :math:`E_a \le
\lambda G < E_{b + 1}`: when

.. math:: \log E_a - \log G \le \log \lambda < \log E_{b + 1} - \log G,

a convex set of :math:`(\log\lambda, \log G, \log E_a, \log E_{b + 1})`. The
logs of ``G`` and of the two times have a log-concave density (that of the
two is :math:`a x + z + (b - a) \log(e^z - e^x) - e^z` and a constant, with
:math:`\log(e^z - e^x) = z + \log(1 - e^{x - z})` concave). So the
probability of ``A`` is log-concave in :math:`\log\lambda` (Prekopa 1973),
which at a given ``r`` is ``s`` and a constant. The best ``s`` is found by
Newton's method, and two tangents with slopes of opposite signs bound what is
left (:meth:`_Rows.profile`). ``r`` ``fixed`` leaves this alone.

**2. Every size.** The profile :math:`P(r) = \sup_s L` is not concave. It is
bounded by :mod:`._chord_ceiling`, which asks how fast ``L`` can bend down in
one parameter with the other held. For a row, the second derivative of the log
of a sum of probabilities is the mean over ``A`` of the second derivative of
:math:`\log f` plus the variance there of the first, so it is at least that
mean.

- *From the Poisson to* ``r = 1``, in :math:`\theta` at a given ``m``:

  .. math::
      \partial^2 \log f / \partial\theta^2 = -\sum_{j < y}
      \Big(\frac{j}{1 + j\theta}\Big)^2 + y \Big(\frac{m}{1 + m\theta}\Big)^2
      - \int_0^m \frac{2 u^2 \, du}{(1 + u\theta)^3}.

  The first sum is no more than at the earliest :math:`\theta` of the range
  and the last count of ``A``. For a unit still running it goes beyond ``a``:
  where ``r`` is at least 1 the mass is log-concave, so what is left after
  ``a`` is no longer (in the usual order) than a new ``y``, whose moments are
  known. ``m`` need only be where the best one can be. The slope in ``s`` is a
  positive multiple of :math:`\sum n (E[y \mid A] - m)`, so the best ``m`` is
  at least the mean of the ``a``, and with :math:`E[y \mid y \ge a] \le a +
  m` at most the sum of the last counts known over the number of units that
  have one. (Over a short range less is known to be enough:
  :meth:`_Rows._means_over`.) The range that starts at :math:`\theta = 0` takes
  in every larger ``r``, however large.
- *Below* ``r = 1``, in ``r`` at a given ``p``:

  .. math::
      \partial^2 \log f / \partial r^2 = -\sum_{j < y} \frac{1}{(r + j)^2}
      \ge -\psi'(r),

  whatever ``p`` is.
- *Near* ``r = 0`` a count from ``a >= 1`` to ``b`` has a probability of at
  most :math:`r (b - a + 1)` (as :math:`(r)_y / y! \le r` for ``r`` up to 1).
  The other rows say that ``y`` is at most ``b`` or at least ``a``: with ``w``
  the chance of ``y >= 1`` these have at most :math:`1 - w + r b` and ``w``,
  and the highest that such a likelihood can be has a closed form. The product
  of all of it rises with ``r``, and is too low up to some ``r``.

There is a maximum, as the likelihood there and at the Poisson is below the
fit's.

**What is not proven.** Windows: a unit that entered late divides by a
probability, and the log-likelihood is then not concave in ``s`` at every
``r``. They have a proof of their own (``_negative_binomial_windows``), which
holds here too but takes longer. Counts past :data:`_LONGEST`, where the sums
over them take too long. And that there is *no* maximum, but for the data that
``_maximum_exists`` refuses: the ceiling can only say that nothing is more
than 1e-6 above the Poisson. Some censored data stay unproven all the same, as
the ranges run out: a single failure among units still running after many
trials, for which the best ``m`` is hardly bounded from above. And so do data
whose weights add up to millions, where rounding alone can take more than 1e-6
from the log-likelihood.

*Rounding.* Sums of positive numbers from the mass function, with the size of
each log's terms kept; the chance of ``y >= a`` is 1 less such a sum where
that is above 0.1 and scipy's incomplete beta function where it is not
(within 6 units of the last place of the terms in 110,000 cases against 40
digits). :data:`_ULPS` of them are allowed for.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import special

from surpyval.utils.maximum_proof import PROVEN_WITHIN

from . import _chord_ceiling

_Array = npt.NDArray

#: The longest count that is looked at: every one below it is a term of a sum
#: at every size.
_LONGEST = 3000
#: The rounding allowed for, in units of the last place of a row's terms.
_ULPS = 32.0
#: Newton steps for the best mean at a size
_STEPS = 40
#: The log of the least chance of a set that is told from 0
_LOG_LEAST = -650.0
#: How many sizes to give up at
_MOST_SIZES = 3000


def _spread_term(m: _Array, theta: _Array) -> _Array:
    r"""The integral of :math:`2 u^2 / (1 + u\theta)^3` over (0, ``m``)."""
    z = m * theta
    small = z < 0.05
    v = np.where(small, 1.0, z)
    ended = (
        2.0
        * (np.log1p(v) - v * (2.0 + 3.0 * v) / (2.0 * (1.0 + v) ** 2))
        / v**3
    )
    # 2 / 3 - 3 z / 2 + 12 z^2 / 5 - ..., an alternating series: above it
    # where it ends on a term added
    series = 2.0 / 3.0 - 1.5 * z + 2.4 * z * z
    return m**3 * np.where(small, series, ended)


class _Rows:
    """Rows of counts, each a set of consecutive ``y`` with its weight."""

    def __init__(self, first: _Array, last: _Array, n: _Array) -> None:
        rows = np.column_stack([first, last])
        rows, of = np.unique(rows, axis=0, return_inverse=True)
        n = np.bincount(np.asarray(of).reshape(-1), weights=n)
        a, b = rows[:, 0], rows[:, 1]
        ends = np.isfinite(b)
        single, several = a == b, ends & (a != b)
        self.n = float(np.sum(n))
        self.y, self.n_y = a[single].astype(int), n[single]
        self.a, self.b = a[several].astype(int), b[several].astype(int)
        self.n_ab = n[several]
        self.from_, self.n_from = a[~ends].astype(int), n[~ends]
        self.known = float(np.sum(n[ends]))
        self.longest = int(np.max(np.where(ends, b, a)))
        self.j = np.arange(self.longest + 2, dtype=float)
        self.log_factorial = special.gammaln(self.j + 1.0)
        #: Which counts each set holds
        self.inside = (self.j[:, None] >= self.a) & (self.j[:, None] <= self.b)
        #: The units whose last (or, still running, first) count is past j
        ended = np.where(ends, b, a)
        self.past = np.array([np.sum(n[ended > j]) for j in self.j])
        self.past_known = np.array([np.sum(n[ends & (b > j)]) for j in self.j])
        #: Where the best mean is, whatever the size from r = 1 up
        self.least = float(np.sum(n * a)) / self.n
        self.greatest = float(np.sum(n * ended))
        self.greatest /= self.known if self.known else np.nan
        #: Minus the log of the share that may have failed at the first
        #: trial, kept off its ends
        first_trial = np.clip(
            np.sum(n[a == 0]) / self.n, 0.5 / self.n, 1.0 - 0.5 / self.n
        )
        self.log_first = -float(np.log(first_trial))
        #: The best mean found at each theta
        self.found: "dict[float, float]" = {}

    @property
    def exact(self) -> bool:
        """Every count is known."""
        return not (self.a.size or self.from_.size)

    # -- at given sizes and means ------------------------------------------

    def _table(self, theta: _Array) -> _Array:
        """The part of the log mass with no mean in it, a row a size."""
        steps = np.log1p(self.j[:-1] * theta[:, None])
        table = np.zeros((theta.size, self.j.size))
        table[:, 1:] = np.cumsum(steps, axis=1)
        return table - self.log_factorial

    def _log_mass(self, table: _Array, theta: _Array, s: _Array) -> tuple:
        """The log mass of each count at each size and log mean, and the
        size of its terms."""
        with np.errstate(all="ignore"):
            # -log(p), and that times r
            shrunk = np.logaddexp(0.0, s + np.log(theta))
            whole = np.where(theta > 0, shrunk / theta, np.exp(s))
        low = shrunk[:, None] * self.j + whole[:, None]
        up = self.j * s[:, None]
        size = 1.0 + np.abs(table) + self.log_factorial + np.abs(up) + low
        return table + up - low, size

    def at(
        self, table: _Array, theta: _Array, s: _Array
    ) -> tuple[_Array, _Array, _Array, _Array]:
        """The log-likelihood at each size and log mean, its slope and second
        derivative in the log mean, and what rounding can take from it."""
        log_f, size = self._log_mass(table, theta, s)
        # p, and r (1 - p), without the mean, which is past the largest
        # double where r is small
        with np.errstate(all="ignore"):
            odds = s + np.log(theta)
            p = special.expit(-odds)
            mp = np.where(theta > 0, special.expit(odds) / theta, np.exp(s))
        y = self.y
        value = log_f[:, y] @ self.n_y
        slope = (y * p[:, None] - mp[:, None]) @ self.n_y
        second = -((1.0 + y * theta[:, None]) @ self.n_y) * mp * p
        off = size[:, y] @ self.n_y
        for rows in (self._between(log_f), self._running(log_f, theta, s)):
            if rows is None:
                continue
            log_p, n, first, after = rows
            value = value + log_p @ n
            u, bend = np.zeros((2, *log_p.shape))
            for at, sign in ((first, 1.0), (after, -1.0)):
                if at is None:
                    continue
                part = sign * at * np.exp(log_f[:, at] - log_p)
                u += part
                bend += part * (at * p[:, None] - mp[:, None])
            slope = slope + u @ n
            second = second + (bend - u * u) @ n
            last = first if after is None else after
            off = off + size[:, last] @ n
            # (a chance too small for a double is counted as larger than it
            # is, and its slope says nothing)
            off = np.where(np.min(log_p, axis=1) > _LOG_LEAST, off, np.inf)
        return value, slope, second, _ULPS * np.finfo(float).eps * off

    def _between(self, log_f: _Array) -> "tuple | None":
        """The log chances of the sets that end, their weights, and their
        first count and the one after their last."""
        if not self.a.size:
            return None
        chance = np.exp(log_f) @ self.inside
        log_p = np.log(np.maximum(chance, np.exp(_LOG_LEAST)))
        return log_p, self.n_ab, self.a, self.b + 1

    def _running(
        self, log_f: _Array, theta: _Array, s: _Array
    ) -> "tuple | None":
        """The same for the units still running."""
        a = self.from_
        if not a.size:
            return None
        below = np.zeros_like(log_f)
        below[:, 1:] = np.cumsum(np.exp(log_f), axis=1)[:, :-1]
        rest = 1.0 - below[:, a]
        few = rest < 0.1
        if np.any(few):
            i, k = np.nonzero(few)
            t, log_m, at = theta[i], s[i], a[k].astype(float)
            with np.errstate(all="ignore"):
                odds = log_m + np.log(t)
                r = 1.0 / np.where(t > 0, t, 1.0)
                # (from the smaller of p and 1 - p, which has its digits)
                far = np.where(
                    odds > 0,
                    special.betaincc(r, at, special.expit(-odds)),
                    special.betainc(at, r, special.expit(odds)),
                )
                far = np.where(t > 0, far, special.gammainc(at, np.exp(log_m)))
            rest[few] = np.where(np.isfinite(far), far, 1.0)
        log_p = np.log(np.maximum(rest, np.exp(_LOG_LEAST)))
        return log_p, self.n_from, a, None

    # -- the profile -------------------------------------------------------

    def profile(self, theta: _Array) -> _Array:
        """The highest log-likelihood at each size ``1 / theta``, from
        above."""
        theta = np.asarray(theta, dtype=float)
        table = self._table(theta)
        if self.exact:
            # The best mean is the counts' own
            s = np.full(theta.size, np.log(self.least))
            value, _, _, off = self.at(table, theta, s)
            return value + off
        s = self._start(theta, table)
        live = np.ones(theta.size, dtype=bool)
        slope, second = np.zeros((2, theta.size))
        for _ in range(_STEPS):
            _, g, h, _ = self.at(table[live], theta[live], s[live])
            slope[live], second[live] = g, h
            with np.errstate(all="ignore"):
                step = np.where(h < 0, -g / h, np.sign(g))
            far = 1.0 + 0.5 * np.abs(s[live])
            step = np.clip(np.nan_to_num(step), -far, far)
            s[live] += step
            live[live] = np.abs(step) > 1e-7 * far
            if not np.any(live):
                break
        value, slope, second, off = self.at(table, theta, s)
        # A second tangent, on the other side of the top: the function is
        # nowhere above the first between the two, nor above it beyond
        with np.errstate(all="ignore"):
            aside = 2.0 * np.abs(slope / second) + 1e-5 / np.sqrt(-second)
        other = s + np.where(slope >= 0, aside, -aside)
        _, across, _, off_across = self.at(table, theta, other)
        proven = np.isfinite(off_across)
        proven &= across * np.where(slope >= 0, 1.0, -1.0) <= 0
        for t, best in zip(theta.tolist(), s.tolist()):
            self.found[t] = best
        top = value + off + np.abs(slope) * aside
        return np.where(proven & np.isfinite(top), top, np.inf)

    def _start(self, theta: _Array, table: _Array) -> _Array:
        """Where to look for the best log means: between those found, or, if
        it is better there, where the units fail at the first trial in the
        share that did, as they do or never where ``r`` is small."""
        if self.found:
            at = np.array(sorted(self.found))
            near = np.interp(theta, at, [self.found[t] for t in at.tolist()])
        else:
            near = np.full(theta.size, np.log(max(self.least, 1e-3)) + 0.1)
        with np.errstate(all="ignore"):
            # (r log(1 + m / r) is minus the log of that share)
            log_odds = theta * self.log_first
            log_odds = log_odds + np.log(-np.expm1(-log_odds))
            split = log_odds - np.log(theta)
        split = np.where(np.isfinite(split), split, near)
        better = (
            self.at(table, theta, split)[0] > self.at(table, theta, near)[0]
        )
        return np.where(better, split, near)

    # -- how fast it can bend -----------------------------------------------

    def _means_over(self, t0: _Array, t1: _Array) -> tuple[_Array, _Array]:
        """The least and the greatest best mean at any ``theta`` between
        ``t0`` and ``t1``, at most 1.

        ``E[y | A]`` rises with ``r`` at a given ``p``, and with ``(1 - p) /
        p`` at a given ``r`` (each ratio of two masses rises with the
        count). So at the mean ``M`` it is, all over the range, at most what
        it is at ``r = 1 / t0`` and ``(1 - p) / p = M t1``. Where even then
        the counts are below ``M`` on average, the slope is below 0 at ``M``
        all over the range, and every best mean is less."""
        low = np.full(t0.size, self.least)
        high = np.full(t0.size, self.greatest)
        if self.exact:
            return low, high
        some = t0 > 0
        if not np.any(some):
            return low, high
        t0, t1 = t0[some], t1[some]
        ends = np.array(
            [[self.found[t] for t in v.tolist()] for v in (t0, t1)]
        )
        apart = 1.5 * np.log(t1 / t0) * self.n / self.known + 1e-6
        for side, at_theta, odds_theta, out in (
            (1.0, t0, t1, high),
            (-1.0, t1, t0, low),
        ):
            best = np.max(side * ends, axis=0) * side
            s = best + side * apart
            # (the mean that has those odds at that size)
            there = s + np.log(odds_theta / at_theta)
            m = np.exp(there)
            _, slope, _, off = self.at(self._table(at_theta), at_theta, there)
            # the slope is the sum of E[y | A] - m, over 1 + m theta
            total = slope * (1.0 + m * at_theta) + self.n * m
            gap = side * (self.n * np.exp(s) - total)
            sure = gap > off + 1e-9 * total
            limit = np.minimum if side > 0 else np.maximum
            out[some] = np.where(sure, limit(out[some], np.exp(s)), out[some])
        return low, high

    def bend_in_theta(self, t0: _Array, t1: _Array) -> _Array:
        """``K`` over ranges of ``theta`` from ``t0`` to ``t1``, at most 1,
        at a given mean."""
        low, high = self._means_over(t0, t1)
        at_t0 = (self.j / (1.0 + self.j * t0[:, None])) ** 2
        K = at_t0 @ self.past + self.n * _spread_term(high, t0)
        counted = float(self.y @ self.n_y + self.a @ self.n_ab)
        counted += float(self.from_ @ self.n_from)
        K -= counted * (low / (1.0 + low * t1)) ** 2
        if self.from_.size:
            # What the units still running add beyond their count: the sum of
            # (a + i)^2 over i below a new y, or its number over theta^2
            a = self.from_[None, :].astype(float)
            m, t = high[:, None], t1[:, None]
            two = m * m * (1.0 + t)
            three = two * m * (1.0 + 2.0 * t)
            beyond = a * a * m + a * two + three / 3.0 + 0.5 * two
            with np.errstate(divide="ignore"):
                beyond = np.minimum(beyond, m / t0[:, None] ** 2)
            K += beyond @ self.n_from
        return K * (1.0 + 1e-9)

    def bend_in_r(self, r0: _Array, r1: _Array) -> _Array:
        """``K`` over ranges of ``r`` from ``r0``, at a given ``p``."""
        K = (1.0 / (r0[:, None] + self.j) ** 2) @ self.past_known
        K += float(np.sum(self.n_from)) * special.polygamma(1, r0)
        return K * (1.0 + 1e-9)

    # -- the smallest sizes -------------------------------------------------

    def least_r(self, level: float) -> "float | None":
        """An ``r``, at most 1, up to which no log-likelihood reaches
        ``level``; ``None`` where none is found."""
        between = self.a > 0
        late = self.y > 0
        wide = np.append(self.b[between] - self.a[between] + 1.0, 1.0)
        n_wide = np.append(self.n_ab[between], np.sum(self.n_y[late]))
        early = float(np.sum(self.n_y[~late]) + np.sum(self.n_ab[~between]))
        after = float(np.sum(self.n_from))
        most = float(np.max(self.b[~between], initial=0))
        level -= 1e-9 * (1.0 + abs(level))

        def top(r: float) -> float:
            # each count from 1 on has at most r, and with w the chance of
            # them all the rest have w^after (1 - w + r b)^early at its best
            out = float(n_wide @ np.log(np.minimum(r * wide, 1.0)))
            whole = 1.0 + r * most
            if early:
                w = min(1.0, whole * after / (after + early))
                out += early * float(np.log(whole - w))
                out += float(special.xlogy(after, w))
            return out

        # (it rises with r)
        low = 1.0
        while not top(low) < level:
            low *= 0.5
            if low < 1e-300:
                return None
        high = min(1.0, 2.0 * low)
        for _ in range(20):
            middle = float(np.sqrt(low * high))
            if top(middle) < level:
                low = middle
            else:
                high = middle
        return low


def _rows(surv_data: Any) -> "_Rows | None":
    """The rows of a ``SurpyvalData``; ``None`` where some have windows, or
    are not covered."""
    from ._maximum_exists import failure_ranges
    from .distributions.negative_binomial import NegativeBinomial

    if np.any(np.asarray(surv_data.tl, dtype=float) > 0) or np.any(
        np.isfinite(np.asarray(surv_data.tr, dtype=float))
    ):
        return None
    rows = failure_ranges(NegativeBinomial, surv_data)
    if not rows.start.size:
        return None
    # (a range (k - 1, k] is y = k - 1)
    first = np.where(np.isneginf(rows.start), 0.0, rows.start)
    last = rows.end - 1.0
    long = np.max(np.where(np.isfinite(last), last, first))
    if long > _LONGEST or not np.any(np.isfinite(last)) or not np.any(first):
        return None
    return _Rows(first, last, rows.weight)


def shortfall(surv_data: Any, params: npt.ArrayLike) -> "float | None":
    """How far the log-likelihood at ``params``, ``r`` and ``p``, is below
    the highest at any values of them, at most; ``None`` where that is not
    shown to be within ``PROVEN_WITHIN``.

    Examples
    --------
    >>> from surpyval import NegativeBinomial, SurpyvalData
    >>> from surpyval.univariate.parametric._negative_binomial_maximum import (
    ...     shortfall,
    ... )
    >>> data = SurpyvalData([1, 2, 2, 5, 9, 14], c=[0, 0, 0, 0, 0, 1])
    >>> model = NegativeBinomial.fit(data)
    >>> shortfall(data, model.params) < 1e-6
    True
    >>> print(shortfall(data, [1.0, 0.3]))
    None
    """
    r, p = np.asarray(params, dtype=float)
    if not (np.isfinite(r) and r > 0 and 0 < p < 1):
        return None
    rows = _rows(surv_data)
    if rows is None:
        return None
    theta, s = np.array([1.0 / r]), np.log(r) + np.log1p(-p) - np.log(p)
    with np.errstate(all="ignore"):
        value, _, _, off = rows.at(rows._table(theta), theta, np.array([s]))
        fit = float(value[0] - off[0])
        if not np.isfinite(fit):
            return None
        level = fit + 0.9 * PROVEN_WITHIN
        rows.found[float(theta[0])] = float(s)
        # (there is a maximum where the fit is above the laws at both ends)
        least = rows.least_r(fit)
        if least is None or not rows.profile(np.zeros(1))[0] < fit:
            return None
        found = _over_every_size(rows, level, least, float(theta[0]))
    return None if found is None else max(found - fit, 0.0)


def _over_every_size(
    rows: _Rows, level: float, least: float, theta: float
) -> "float | None":
    """A ceiling on the log-likelihood over every size and mean, where it is
    at most ``level``, below which it is known to be up to ``r = least``."""
    from_poisson = _chord_ceiling.ceiling(
        rows.profile,
        rows.bend_in_theta,
        _chord_ceiling.points_about(theta, 0.0, 1.0),
        level,
        _MOST_SIZES,
    )
    if from_poisson is None or least >= 1.0:
        return from_poisson
    below = _chord_ceiling.ceiling(
        lambda r: rows.profile(1.0 / r),
        rows.bend_in_r,
        _chord_ceiling.points_about(1.0 / theta, least, 1.0),
        level,
        _MOST_SIZES,
    )
    return None if below is None else max(from_poisson, below)
