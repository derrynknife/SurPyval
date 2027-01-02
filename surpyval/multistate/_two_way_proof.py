r"""Two states, each left for the other at a constant intensity, seen at
visits any time apart: a ceiling on the likelihood over every pair of
intensities.

With :math:`s = \lambda + \mu` the two intensities together,
:math:`\pi = \lambda / s` the share of the time spent in the second state in
the long run, and :math:`F = 1 - e^{-s t}`, a unit is seen, a time
:math:`t` after it was in the first state, in the second with the chance
:math:`\pi F`; and in the first after the second with :math:`(1 - \pi) F`.

**At a given** :math:`s` every row is the log of a linear function of
:math:`\pi`, so the log-likelihood is concave in it.

**Over a range** :math:`s_0 \le s \le s_1`, at a given :math:`\pi`, the log
of :math:`F` is concave in :math:`s`, so it lies below its tangent at the
middle of the range. The log of :math:`1 - \pi F = (1 - \pi) + \pi e^{-s t}`
is convex, as is that of any mix of exponentials, so it lies below its chord.
With these in their places the log-likelihood is linear in :math:`s`, and so
highest at an end of the range, where the chord is the function itself. So

.. math::
    \max_{e = 0, 1} \; \max_\pi \; \Big\{ N_{12} \log \pi + N_{21} \log(1 -
    \pi) + \sum \text{tangents at } s_e + \sum_{11} \log(1 - \pi F_e) +
    \sum_{22} \log(1 - (1 - \pi) F_e) \Big\}

is a ceiling over the range, two maxima of a concave function of one number,
each bounded by the tangents on both sides of it. It is above the highest
value on the range by a multiple of the square of the range's width, so that
the ranges can grow in proportion to their distance from the fit, and some
tens or hundreds cover :math:`[0, \infty]`. (Beyond the last,
:math:`F \le 1` where a unit was seen to move and :math:`F \ge F_0` where
not.)

If no range has a ceiling more than 1e-6 above the fit's log-likelihood, the
fit is proven. There is a maximum if the ceilings of the ranges without end
are below the fit: the others are closed, and the likelihood is continuous
on them.

**A quick answer** (:func:`_agreement`). As :math:`s` grows without end
every visit says nothing of the next, and the log-likelihood is :math:`B +
e^{-s t_0} c(\hat\pi)` and what is less than that by any factor, :math:`B` its
limit (below), :math:`t_0` the shortest gap and :math:`c` the sum below for
it. Where :math:`c(\hat\pi) > 0`, that is where after the shortest gap the
units found where they were, each counted with the odds of being found in the
other state, outnumber those that had moved, some intensities do better than
:math:`B`, and there is a maximum. With gaps of one length that is all there is
to it. And where every gap ends in the same state, a move among them,
:math:`B = 0`, a chance of 1, which no finite intensities give: there is none.

**No maximum.** As :math:`s` grows without end every visit says nothing of
the next, and the log-likelihood tends to that of :math:`N` visits that are
each in the second state with the chance :math:`\pi`, which is highest,
:math:`B`, at their share :math:`\hat\pi`. A pair of intensities with a
log-likelihood above :math:`B` shows that there is a maximum, by the last
paragraph. If there is none, that is shown so (:func:`has_maximum`). With
:math:`q_t = e^{-s t}` and :math:`\log(1 + x) \le x` the log-likelihood is at
most

.. math::
    G(\pi) + \sum_t q_t c_t(\pi), \qquad c_t(\pi) = n_{11} \frac{\pi}{1 -
    \pi} - n_{12} - n_{21} + n_{22} \frac{1 - \pi}{\pi},

:math:`G \le B` the limit. Let :math:`t_0` be the shortest gap and :math:`s
\ge S`. For :math:`\pi` within :math:`\delta` of :math:`\hat\pi` the sum is
at most :math:`q_{t_0}` times :math:`c_{t_0} + \sum_{t > t_0} e^{-S (t -
t_0)} \max(c_t, 0)`, each :math:`c_t` convex in :math:`\pi` and so highest at
an end; if that is below 0, the log-likelihood is below :math:`B` there. For
the other :math:`\pi` it is at most the ceiling over :math:`s \ge S`, concave
in :math:`\pi`, which falls away from the two ends if it is below :math:`B`
at both and not at :math:`\hat\pi`. And below :math:`S` the ceilings above
are asked to be below :math:`B`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.maximum_proof import PROVEN_WITHIN

#: The most rounds of halving the ranges, and the most ranges in one.
_ROUNDS, _MOST = 60, 20_000
#: The most numbers in an array: with visits at measured times every gap can be
#: of a length of its own, and what is worked out for each is worked out for
#: some of them at a time.
_AT_ONCE = 1_000_000


def _log1mexp(y: npt.NDArray) -> npt.NDArray:
    """``log(1 - exp(-y))``."""
    with np.errstate(divide="ignore"):
        return np.where(y < 0.7, np.log(-np.expm1(-y)), np.log1p(-np.exp(-y)))


class TwoWay:
    """The gaps between visits, by length: how many units went ``(0 to 0, 0
    to 1, 1 to 0, 1 to 1)`` over each."""

    def __init__(self, t: npt.NDArray, seen: npt.NDArray) -> None:
        self.t = np.asarray(t, dtype=float)
        self.seen = np.asarray(seen, dtype=float)
        self.moves = self.seen[:, 1] + self.seen[:, 2]
        self.n12, self.n21 = self.seen[:, 1].sum(), self.seen[:, 2].sum()

    def log_likelihood(self, lam: float, mu: float) -> float:
        s = lam + mu
        if not s > 0:
            return 0.0 if self.moves.sum() == 0 else -np.inf
        pi = lam / s
        F = -np.expm1(-s * self.t)
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = self.seen * np.log(
                np.column_stack(
                    [1 - pi * F, pi * F, (1 - pi) * F, 1 - (1 - pi) * F]
                )
            )
        return float(np.sum(np.where(self.seen > 0, terms, 0.0)))

    def _over_shares(self, level: npt.NDArray, F: npt.NDArray) -> npt.NDArray:
        """No less than the highest over ``pi`` of ``level + n12 log pi +
        n21 log(1 - pi) + sum n11 log(1 - pi F) + sum n22 log(1 - (1 - pi)
        F)``, for each row of ``F`` (ranges, lengths): where the tangents at
        two values of ``pi`` with the maximum between them meet."""
        n11, n22 = self.seen[:, 0], self.seen[:, 3]

        def read(pi: npt.NDArray) -> tuple:
            stay, back = 1 - pi[:, None] * F, 1 - (1 - pi[:, None]) * F
            with np.errstate(divide="ignore", invalid="ignore"):
                value = (
                    level
                    + self.n12 * np.log(pi)
                    + self.n21 * np.log1p(-pi)
                    + np.log(stay) @ n11
                    + np.log(back) @ n22
                )
                slope = (
                    self.n12 / pi
                    - self.n21 / (1 - pi)
                    - (F / stay) @ n11
                    + (F / back) @ n22
                )
            return value, slope

        tiny = 1e-12
        low = np.full(len(F), tiny)
        high = np.full(len(F), 1 - tiny)
        for _ in range(60):
            middle = 0.5 * (low + high)
            _, slope = read(middle)
            up = slope > 0
            low, high = np.where(up, middle, low), np.where(up, high, middle)
            if np.all(high - low < 2e-6):
                break
        (f0, g0), (f1, g1) = read(low), read(high)
        gap = high - low
        # (at the end of the range of pi the ceiling is the tangent there,
        # drawn to 0 or 1)
        at_0, at_1 = low <= tiny, high >= 1 - tiny
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.clip((f1 - f0 - g1 * gap) / (g0 - g1), 0.0, gap)
            meet = np.where(g0 - g1 > 0, f0 + g0 * x, np.maximum(f0, f1))
        top = np.maximum(np.maximum(f0, f1), meet)
        top = np.where(at_0, np.maximum(top, f0 + np.abs(g0) * tiny), top)
        return np.where(at_1, np.maximum(top, f1 + np.abs(g1) * tiny), top)

    def ceilings(self, s0: npt.NDArray, s1: npt.NDArray) -> npt.NDArray:
        """A ceiling on the log-likelihood over ``s0 <= s <= s1``, for
        each pair; ``s1`` may be infinite."""
        some = max(1, _AT_ONCE // self.t.size)
        if s0.size <= some:
            return self._ceilings(s0, s1)
        return np.concatenate(
            [
                self._ceilings(s0[k : k + some], s1[k : k + some])
                for k in range(0, s0.size, some)
            ]
        )

    def _ceilings(self, s0: npt.NDArray, s1: npt.NDArray) -> npt.NDArray:
        t = self.t[None, :]
        out = np.empty(s0.size)
        ended = np.isfinite(s1) & (s0 > 0)
        if np.any(ended):
            a, b = s0[ended, None], s1[ended, None]
            middle = 0.5 * (a + b)
            y = middle * t
            # (t / (e^y - 1), which e^y can be too large for)
            f, slope = _log1mexp(y), t * np.exp(-y) / -np.expm1(-y)
            tops = []
            for end in (a, b):
                level = (f + slope * (end - middle)) @ self.moves
                tops.append(self._over_shares(level, -np.expm1(-end * t)))
            out[ended] = np.maximum(*tops)
        if np.any(~ended):
            a, b = s0[~ended, None], s1[~ended, None]
            level = np.where(
                np.isfinite(b),
                _log1mexp(np.where(np.isfinite(b), b, 1.0) * t),
                0.0,
            )
            level = np.where(self.moves > 0, level, 0.0) @ self.moves
            out[~ended] = self._over_shares(level, -np.expm1(-a * t))
        return out


def shortfall(data: TwoWay, lam: float, mu: float) -> "float | None":
    """The most that the log-likelihood can be above its value at the
    intensities ``lam`` and ``mu``, whatever they are; ``None`` where that
    is not proven to be within 1e-6 (``PROVEN_WITHIN``)."""
    level = data.log_likelihood(lam, mu)
    if not np.isfinite(level):
        return None
    if level == 0:
        return 0.0  # (no chance is above 1)
    size = 1.0 + float(data.seen.sum()) + abs(level)
    rounding = 1e2 * np.finfo(float).eps * size
    room = PROVEN_WITHIN - rounding
    fit = lam + mu
    far = np.exp(np.linspace(0.0, 1.0, 9)[1:] * 12.0)
    edges = fit * np.concatenate(
        [[0.0], 1.0 / far[::-1], [1.0], far, [np.inf]]
    )
    s0, s1 = edges[:-1], edges[1:]
    worst = 0.0
    for _ in range(_ROUNDS):
        above = data.ceilings(s0, s1) - level
        # (what is without end has to be below the fit, for a maximum)
        fine = above <= np.where(np.isinf(s1), -rounding, room)
        worst = max(worst, float(np.max(above[fine], initial=0.0)))
        s0, s1 = s0[~fine], s1[~fine]
        if not s0.size:
            return max(worst, 0.0) + rounding
        if s0.size > _MOST or np.any(s1 - s0 < 1e-12 * fit):
            return None
        middle = np.where(
            np.isinf(s1), 4.0 * s0, np.where(s0 > 0, 0.5 * (s0 + s1), s1 / 16)
        )
        if np.any(np.isinf(s1) & (s0 > 1e9 * fit)) or np.any(
            (s0 == 0) & (s1 < 1e-9 * fit)
        ):
            return None
        s0, s1 = np.concatenate([s0, middle]), np.concatenate([middle, s1])
    return None


def gaps_of(data: Any) -> "TwoWay | None":
    """The gaps between visits (``panel._PanelData``) of two states, each
    left for the other, by length; ``None`` where they are of another
    kind."""
    from surpyval.multistate._constant_rates import _single, lengths_of

    ends = data.intervals()
    if (
        data.tm.n_states != 2
        or data.tm.n_transitions != 2
        or not _single(data)
        or np.any(data.kind[ends] != 0)
    ):
        return None
    state = np.argmax(data.obs, axis=1)
    found = lengths_of(data)
    if found is None:
        return None
    t, which = found
    seen = np.zeros((t.size, 4))
    cell = 2 * state[ends - 1] + state[ends]
    np.add.at(seen, (np.ravel(which), cell), 1.0)
    return TwoWay(t, seen)


def has_maximum(data: TwoWay) -> "bool | None":
    """Whether the likelihood has a highest value that some finite
    intensities reach (0 among them), or it is not known."""
    n = data.seen.sum()
    share = float(data.seen[:, [1, 3]].sum() / n)
    if share in (0.0, 1.0):
        # (every gap ends in one state: a chance of 1 as the intensity into
        # it runs off, and only then if a unit was seen to move)
        return bool(data.moves.sum() == 0)
    if _agreement(data):
        return True
    limit = n * float(share * np.log(share) + (1 - share) * np.log1p(-share))
    margin = 1e2 * np.finfo(float).eps * (1.0 + n + abs(limit))
    level, *_ = highest_seen(data)
    if level > limit + margin:
        return True
    order = np.argsort(data.t)
    t, seen = data.t[order], data.seen[order]
    n11, moves, n22 = seen[:, 0], seen[:, 1] + seen[:, 2], seen[:, 3]
    F_at = lambda s: -np.expm1(-s * data.t)  # noqa: E731
    for delta in (0.2, 0.1, 0.05, 0.02, 0.01):
        ends = np.array([share - delta, share + delta])
        if ends[0] <= 0 or ends[1] >= 1:
            continue
        odds = ends / (1 - ends)
        c = np.outer(n11, odds) - moves[:, None] + np.outer(n22, 1 / odds)
        c = c.max(axis=1)
        for S in np.array([2.0, 4.0, 8.0, 16.0]) / t[0]:
            late = np.exp(-S * (t[1:] - t[0])) @ np.maximum(c[1:], 0.0)
            off = 1e2 * np.finfo(float).eps
            sizes = np.outer(n11, odds) + np.outer(n22, 1 / odds)
            off *= float(sizes.max() + moves.sum()) + late
            if not c[0] + late < -off:
                continue
            F = F_at(S)
            beyond = [
                data.n12 * np.log(pi)
                + data.n21 * np.log1p(-pi)
                + data.seen[:, 0] @ np.log1p(-pi * F)
                + data.seen[:, 3] @ np.log1p(-(1 - pi) * F)
                for pi in ends
            ]
            if max(beyond) >= limit - margin:
                continue
            if _all_below(data, S, limit - margin):
                return False
    return None


def _agreement(data: TwoWay) -> bool:
    """Whether after the shortest gap the units found where they were, each
    counted with the odds of being found in the other state, outnumber those
    that had moved: with ``N1`` and
    ``N2`` the gaps of any length that end in each state, ``n11 N2 / N1 + n22
    N1 / N2 > n12 + n21``, in whole numbers. Or, with gaps of one length that
    all start in one state, as much: an intensity of 0 back is then one of
    many that reach the best."""
    k = int(np.argmin(data.t))
    n11, n12, n21, n22 = (int(v) for v in data.seen[k])
    to_1 = int(data.seen[:, [0, 2]].sum())
    to_2 = int(data.seen[:, [1, 3]].sum())
    more = n11 * to_2**2 + n22 * to_1**2 - (n12 + n21) * to_1 * to_2
    one_start = n11 + n12 == 0 or n21 + n22 == 0
    return more > 0 or (more == 0 and data.t.size == 1 and one_start)


def _all_below(data: TwoWay, S: float, level: float) -> bool:
    """Whether the log-likelihood is proven to be below ``level`` at every
    pair of intensities of no more than ``S`` together."""
    edges = np.concatenate([[0.0], S * np.exp(np.linspace(-12.0, 0.0, 9))])
    s0, s1 = edges[:-1], edges[1:]
    for _ in range(40):
        left = ~(data.ceilings(s0, s1) < level)
        s0, s1 = s0[left], s1[left]
        if not s0.size:
            return True
        if s0.size > 2000 or np.any((s0 == 0) & (s1 < 1e-12 * S)):
            return False
        middle = np.where(s0 > 0, 0.5 * (s0 + s1), s1 / 16)
        s0, s1 = np.concatenate([s0, middle]), np.concatenate([middle, s1])
    return False


def highest_seen(data: TwoWay) -> "tuple[float, float, float]":
    """The highest log-likelihood on a grid of the two intensities, and the
    intensities ``(lambda, mu)`` there: at 60 values of both together, from
    a hundredth of what the longest gap can tell from 0 to where the
    shortest says nothing, and 40 of the share. A likelihood of visits at
    unequal gaps can have several peaks along the first."""
    s = np.exp(
        np.linspace(
            np.log(0.01 / data.t.max()), np.log(30.0 / data.t.min()), 60
        )
    )
    pi = (np.arange(40) + 0.5) / 40.0
    value = np.zeros((s.size, pi.size))
    value += data.n12 * np.log(pi) + data.n21 * np.log1p(-pi)
    some = max(1, _AT_ONCE // (s.size * pi.size))
    for k in range(0, data.t.size, some):
        seen = data.seen[k : k + some]
        F = -np.expm1(-s[:, None] * data.t[k : k + some])
        value += (np.log(F) @ data.moves[k : k + some])[:, None]
        for n, share in ((seen[:, 0], pi), (seen[:, 3], 1 - pi)):
            value += np.tensordot(
                np.log1p(-F[:, :, None] * share), n, axes=(1, 0)
            )
    i, j = np.unravel_index(np.argmax(value), value.shape)
    return float(value[i, j]), float(s[i] * pi[j]), float(s[i] * (1 - pi[j]))


def gap_of(data: Any, rates: npt.ArrayLike, log_lik: float) -> "float | None":
    """The most that the log-likelihood of visits of two states, each left
    for the other, can be above its value at the intensities ``rates``, one
    for each transition; ``None`` where that is not proven, or the visits are
    of another kind."""
    from surpyval.multistate._constant_rates import agree

    gaps = None if len(data.cuts) else gaps_of(data)
    if gaps is None:
        return None
    by_state = np.empty(2)
    by_state[data.tm.from_index()] = np.ravel(rates)
    lam, mu = float(by_state[0]), float(by_state[1])
    own = gaps.log_likelihood(lam, mu)
    if not agree(own, log_lik):
        return None
    gap = shortfall(gaps, lam, mu)
    return None if gap is None else gap + abs(own - log_lik)
