"""
The cumulative hazard over a gap that is short beside the age it starts from.

``H(v + x) - H(v)`` is the difference of two numbers of size ``H(v)``, and
loses about as many digits as ``v / x`` has. A repair that multiplies the
virtual age (Kijima II with ``q > 1``) brings an age of 1e16 gaps within a few
dozen failures, where ``v + x`` is ``v`` and every gap drawn was 0. Here the
hazard rate is integrated over the gap instead, as the likelihood does
(``generalized_renewal.virtual_age_log_likelihood``).

An age past the largest number is ``inf``. The rate there is the one the
lifetime tends to: a constant one stays as it is, one that falls stays at
what it has fallen to, and under one that rises with the age the next failure
is immediate, the limit of ever shorter gaps.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

#: Below this ratio of a gap to the age it starts from, the hazard over it is
#: integrated from the rate, by Simpson's rule (to a relative ``(x / v)**4``).
AGED = 1e-3

#: Below this one, or where it adds less than this fraction to ``H``, a gap is
#: found that way too. Any other is found by inverting ``H``, which costs less
#: and still has 9 of its digits here.
AGED_GAP = 1e-6

#: The most the rate may change over a gap for that: at 1% Simpson's rule is
#: good to about 1e-11. Near the end of a bounded support it changes faster,
#: over a gap that is short beside the age all the same.
_STEADY = 1e-2

#: Ages past any time scale of a lifetime, whose squares are still numbers
#: (some distributions square them on the way to their rate): the rate at an
#: age that has none of its own is read from these two.
_FAR = np.array([1e100, 1e150])

#: A rate that follows a power of the age above this one rises without end. A
#: smaller power needs more than 10,000 failures, where a simulated history
#: is ended, to shorten the gaps by much.
_RISES = 1e-4

#: A step function's ``H`` past this, or an age past the next, does not hold
#: a gap: it is then read from the mean rate.
_COARSE_HAZARD, _COARSE_AGE = 1e9, 1e15

_LARGEST = float(np.finfo(float).max)


class AgedHazard:
    """``lifetime``'s cumulative hazard over short gaps from large ages, from
    its ``hazard`` and ``both`` (``renewal_model._lifetime_functions``)."""

    def __init__(
        self, lifetime: Any, hazard: Callable, both: "Callable | None"
    ) -> None:
        self.hazard = hazard
        self.both = both
        dist = getattr(lifetime, "dist", None)
        self.discrete = bool(getattr(dist, "discrete", False))
        support = getattr(lifetime, "support", None)
        self.end = np.inf if support is None else float(np.asarray(support)[1])

    def rate(self, v: np.ndarray) -> np.ndarray:
        """The hazard rate at the finite ages ``v``; where the lifetime gives
        none, the mean rate over the ages within 0.1% of it."""
        with np.errstate(all="ignore"):
            if self.both is None:
                h = np.full(v.shape, np.nan)
            else:
                h = np.array(
                    np.broadcast_to(self.both(v)[1], v.shape), dtype=float
                )
            unknown = np.isnan(h)
            if unknown.any():
                at = v[unknown]
                width = 1e-3 * at
                h[unknown] = (
                    self.hazard(at + width) - self.hazard(at - width)
                ) / (2.0 * width)
        return h

    def far_rate(self, v: np.ndarray) -> np.ndarray:
        """The rate at ages where the lifetime gives none: past the largest
        number (``inf``), or where it overflows on the way. It is the power
        of the age that the rate follows between two ages far out, carried on
        to ``v`` or to the largest number; ``inf`` where it rises with the
        age; ``nan`` where it is not known there either."""
        near, far = (float(h) for h in self.rate(_FAR))
        if np.isnan(near) or np.isnan(far):
            return np.full(v.shape, np.nan)
        if far == 0.0:
            return np.zeros(v.shape)
        if near == 0.0 or np.isinf(near) or np.isinf(far):
            return np.full(v.shape, np.inf)
        ages = np.log(_FAR)
        power = np.log(far / near) / (ages[1] - ages[0])
        if power > _RISES:
            return np.full(v.shape, np.inf)
        past = np.log(np.minimum(v, _LARGEST)) - ages[1]
        return np.asarray(far * np.exp(power * past), dtype=float)

    def any_rate(self, v: np.ndarray) -> np.ndarray:
        """The rate at ages of any size: :meth:`rate`, or :meth:`far_rate`
        where that has none."""
        h = np.full(v.shape, np.nan)
        finite = np.isfinite(v)
        h[finite] = self.rate(v[finite])
        lost = ~np.isfinite(h)
        if lost.any():
            h[lost] = self.far_rate(v[lost])
        return h

    def _over(
        self, v: np.ndarray, x: np.ndarray, start: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The mean rate from each age ``v``, where it is ``start``, to ``v
        + x``, and the rate there."""
        rates = self.rate(np.concatenate([v + 0.5 * x, v + x]))
        middle, last = rates[: v.size], rates[v.size :]
        return (start + 4.0 * middle + last) / 6.0, last

    def gained(self, v: Any, x: Any) -> np.ndarray:
        """``H(v + x) - H(v)``, for ages and gaps of any size."""
        v, x = np.broadcast_arrays(
            np.asarray(v, dtype=float), np.asarray(x, dtype=float)
        )
        shape = v.shape
        v, x = v.ravel(), x.ravel()
        with np.errstate(all="ignore"):
            out = np.array(self.hazard(v + x) - self.hazard(v))
            out[(x == 0) & np.isposinf(v)] = 0.0
            ever = np.isposinf(x) & np.isposinf(v)
            if ever.any():
                # (all time from there on: 0 only where the rate is)
                rate = self.far_rate(v[ever])
                out[ever] = np.where(rate == 0.0, 0.0, rate * np.inf)
            inside = (v < self.end) | np.isposinf(v)
            rows = np.flatnonzero((x > 0) & (x < AGED * v) & inside)
            if self.both is None:
                rows = rows[self._coarse(v[rows], self.hazard(v[rows]))]
            if not rows.size:
                return out.reshape(shape)
            at, gap = v[rows], x[rows]
            finite = np.flatnonzero(np.isfinite(at))
            value = np.full(at.shape, np.nan)
            if finite.size:
                start = self.rate(at[finite])
                mean, last = self._over(at[finite], gap[finite], start)
                steady = np.abs(last / start - 1.0) <= _STEADY
                value[finite] = np.where(steady, gap[finite] * mean, np.nan)
            value = np.where(np.isnan(value), out[rows], value)
            lost = np.flatnonzero(~np.isfinite(value))
            if lost.size:
                value[lost] = gap[lost] * self.far_rate(at[lost])
            out[rows] = value
        return out.reshape(shape)

    def _coarse(self, v: np.ndarray, H: np.ndarray) -> np.ndarray:
        """Which rows of a step function are past its ``H``'s digits."""
        large = (v > _COARSE_AGE) | (H > _COARSE_HAZARD) | np.isinf(H)
        return np.isinf(v) | (large & self.discrete)

    def gaps(
        self, v: np.ndarray, energy: np.ndarray, H_v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        The gap from each age ``v`` over which the hazard adds ``energy`` to
        ``H_v``, its value at ``v``, and which rows it is found for: those
        whose gap is short beside their age, or whose hazard is past the
        largest number. The others invert ``H`` as it is. A gap is ``nan``
        where the hazard at its age cannot be had.
        """
        out = np.full(v.shape, np.nan)
        found = np.zeros(v.shape, dtype=bool)
        with np.errstate(all="ignore"):
            # (a gap that short adds little to H, unless H rises like a
            # power of 10 or more)
            look = (energy < 10.0 * AGED_GAP * H_v) | np.isinf(H_v)
            if self.both is None:
                look &= self._coarse(v, H_v)
            look = (look & (v > 0) & (v < self.end)) | np.isposinf(v)
            rows = np.flatnonzero(look)
            if not rows.size:
                return out, found
            at, target = v[rows], energy[rows]
            finite = np.isfinite(at)
            rate = np.full(at.shape, np.nan)
            rate[finite] = self.rate(at[finite])
            known = np.isfinite(rate) & (rate > 0)
            past = np.isinf(H_v[rows])
            far = ~finite | (past & ~known)
            if far.any():
                rate[far] = self.far_rate(at[far])
            gap = np.where(np.isinf(rate), 0.0, target / rate)
            gap[target == 0] = 0.0
            lost = (gap < AGED_GAP * at) | (target < AGED_GAP * H_v[rows])
            short = np.flatnonzero(known & lost & (gap < AGED * at))
            steady = np.zeros(at.shape, dtype=bool)
            if short.size and self.both is not None:
                solved, level = self._solve(
                    at[short], target[short], rate[short], gap[short]
                )
                gap[short] = np.where(level, solved, gap[short])
                steady[short] = level
            elif short.size:
                steady[short] = True
            if self.discrete:
                gap = np.ceil(gap)
            use = far | past | steady
            out[rows[use]] = gap[use]
            found[rows[use]] = True
        return out, found

    def _solve(
        self,
        v: np.ndarray,
        energy: np.ndarray,
        start: np.ndarray,
        gap: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Newton's steps to the gap whose mean rate times itself is
        ``energy``, from ``energy / start``, and whether the rate is steady
        over it."""
        last = start
        for _ in range(6):
            mean, last = self._over(v, gap, start)
            step = (gap * mean - energy) / last
            gap = gap - step
            if not np.any(np.abs(step) > 1e-14 * gap):
                break
        return gap, (np.abs(last / start - 1.0) <= _STEADY) & (gap >= 0)
