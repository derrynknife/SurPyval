r"""Proof of the maximum for a Weibull life on two clocks with late entry,
of failures and units still running.

A unit that came under observation at an age adds the cumulative hazard up to
there, which bends the wrong way for the ceilings of
:mod:`~surpyval.univariate._profile_proof`. But the scale has a closed form.
With ``y_i(q)`` the log ages at the ends, ``l_j(q)`` those at entry, ``R``
failures and the shape ``s``, the log-likelihood at the best scale is

.. math::
    P(q, s) = R \log s + s \sum_{\text{failed}} n_i y_i + C(q) - R \log W +
    R \log R - R, \qquad
    W = \sum_i n_i e^{s y_i} - \sum_j n_j e^{s l_j} .

**A ceiling on a rectangle.** ``q`` is the share ``k / (1 + k)``, in which a
log age bends down: it is below its tangent at the middle and above its
chord. So on a rectangle of ``q`` and ``s``

- ``R log s`` is below its tangent, and ``s sum n y`` below ``s`` times a
  straight line in ``q``;
- ``exp(s y_i)`` is above its tangent in ``s y_i``, and ``s y_i`` above ``s``
  times a chord;
- ``exp(s l_j)`` is below ``exp(s t(q))``, ``t`` the tangent, which bends up in
  ``q`` and in ``s`` alone, and so is below the surface through its four
  corners that is straight in each.

That puts ``P`` below ``N - R log B``, ``N`` and ``B`` straight in ``q`` and in
``s`` alone, which bends up in each alone: it is highest at a corner. Four
numbers settle a rectangle, and one that they do not settle is cut in four.

**Shapes near 0 and far out.** Below ``s_1`` and above ``s_2`` every ``q`` is
settled at once, a strip of ``q`` at a time. Above, ``W`` is at least what the
unit with the largest age adds, ``n_j e^{s y_j} (1 - e^{-s_2 d_j})``, ``d_j``
the log of its age over that at entry; ``P`` then falls in ``s`` from ``R /
g``, ``g`` the least of ``R y_j - sum n y``. Below, ``W`` is at least that of
the units seen from new, ``sum n e^{-s_1 |y|}``. Where there are none it is at
least ``s sum n_i (y_i - l_i) e^{-s_1 |l_i|}``, whose ``s`` cancels that of
``R log s``."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate._profile_proof import _ROUNDING, SLACK
from surpyval.utils.maximum_proof import PROVEN_WITHIN, not_below_rounding

_Array = npt.NDArray

#: The most rectangles that are looked at, times points.
MOST_WORK = 60_000_000

#: The most rectangles times points at once.
_AT_ONCE = 60_000


class LateEntry:
    """The rows: the ends' readings of the two clocks (the failures' first),
    their counts, those at entry (0 and 0 for a unit seen from new) and, for a
    power rate of ageing, the failures' ``w`` (``TwoClocks``)."""

    def __init__(
        self,
        ends: _Array,
        entries: _Array,
        n: _Array,
        failed: int,
        w: _Array | None = None,
    ) -> None:
        self.h, self.s = ends.T
        self.late = np.flatnonzero(np.any(entries > 0, axis=1))
        self.hl, self.sl = entries[self.late].T
        self.n, self.nl = n, n[self.late]
        self.failed, self.w = failed, w
        self.nf = n[:failed]
        self.R = float(np.sum(self.nf))

    def at_the_end(self) -> float:
        """The best where the second clock alone counts: a Weibull's fit to
        one sample with late entry, which has one peak in the shape (it is
        concave in the log of the hazard's two coefficients)."""
        s = np.geomspace(1e-3, 1e3, 61)
        for _ in range(12):
            value = self.value(np.ones(s.size), s)
            k = int(np.argmax(np.where(np.isfinite(value), value, -np.inf)))
            s = np.linspace(s[max(k - 1, 0)], s[min(k + 1, s.size - 1)], 21)
        return float(value[k])

    def usable(self) -> bool:
        """Whether every age is above 0 at both ends of the share."""
        return bool(
            np.all(self.h > 0)
            and np.all(self.s > 0)
            and np.all(self.hl > 0)
            and np.all(self.sl > 0)
        )

    @staticmethod
    def _at(h: _Array, s: _Array, q: _Array) -> tuple[_Array, _Array]:
        """The log ages at the shares ``q``, and their slopes."""
        age = (1.0 - q)[:, None] * h + q[:, None] * s
        return np.log(age), (s - h) / age

    def _known(self, q: _Array, y: _Array) -> _Array:
        """``C``."""
        if self.w is None:
            return np.zeros(q.size)
        rate = (1.0 - q)[:, None] + q[:, None] * self.w
        return (np.log(rate) - y[:, : self.failed]) @ self.nf

    def value(self, q: _Array, s: _Array) -> _Array:
        """The log-likelihood at the best scale."""
        y, _ = self._at(self.h, self.s, q)
        late, _ = self._at(self.hl, self.sl, q)
        middle = np.max(y, axis=1)
        W = np.exp(s[:, None] * (y - middle[:, None])) @ self.n
        W -= np.exp(s[:, None] * (late - middle[:, None])) @ self.nl
        R = self.R
        ages = (y[:, : self.failed] - middle[:, None]) @ self.nf
        out = R * np.log(s) + s * ages - R * np.log(W / R) - R
        return out + self._known(q, y)

    def ceilings(self, box: _Array) -> _Array:
        """The highest that it can be on each rectangle ``q0, q1, s0, s1``."""
        q0, q1, s0, s1 = box.T
        qc, sc = 0.5 * (q0 + q1), 0.5 * (s0 + s1)
        R, f = self.R, self.failed
        y, slope = self._at(self.h, self.s, qc)
        middle = np.max(y, axis=1)[:, None]
        y -= middle
        late, late_slope = self._at(self.hl, self.sl, qc)
        late -= middle
        half = 0.5 * (q1 - q0)[:, None]
        weight = np.exp(sc[:, None] * y) * self.n
        rest = np.sum(weight * (1.0 - sc[:, None] * y), axis=1)
        top = np.full(len(box), -np.inf)
        # what each sum's rounding can come to
        size = np.sum(weight * (1.0 + np.abs(sc[:, None] * y)), axis=1)
        size += np.exp(sc[:, None] * late) @ self.nl
        moved = slope[:, :f] @ self.nf
        for q, sign in ((q0, -1.0), (q1, 1.0)):
            at, _ = self._at(self.h, self.s, q)
            at -= middle
            line = np.sum(weight * at, axis=1)
            ages = y[:, :f] @ self.nf + sign * half[:, 0] * moved
            over = late + sign * half * late_slope
            known = np.zeros(qc.size)
            if self.w is not None:
                rate = (1.0 - qc)[:, None] + qc[:, None] * self.w
                rise = np.log(rate) + sign * half * (self.w - 1.0) / rate
                known = (rise - at[:, :f] - middle) @ self.nf
            for s in (s0, s1):
                B = rest + s * line
                B -= np.exp(s[:, None] * over) @ self.nl
                B -= _ROUNDING * (size + np.abs(s * line))
                N = R * (np.log(sc) + (s - sc) / sc) + s * ages + known
                corner = N - R * np.log(np.maximum(B, 0.0) / R) - R
                corner += _ROUNDING * (
                    R * (12.0 + np.abs(np.log(sc)) + np.abs(np.log(B / R)))
                    + s * (np.abs(y[:, :f]) @ self.nf)
                    + np.abs(known)
                )
                top = np.maximum(top, np.where(B > 0, corner, np.inf))
        return top

    def past(self, q0: _Array, q1: _Array, s: float) -> _Array:
        """The highest on each strip of ``q`` for shapes above ``s``."""
        R, f = self.R, self.failed
        qc = 0.5 * (q0 + q1)
        y, slope = self._at(self.h, self.s, qc)
        j = np.argmax(y, axis=1)
        one = np.arange(qc.size)
        entered = np.zeros((self.h.size, 2))
        entered[self.late] = np.column_stack([self.hl, self.sl])
        out = np.full(qc.size, -np.inf)
        g = np.full(qc.size, np.inf)
        d = np.full(qc.size, np.inf)
        known = np.full(qc.size, -np.inf)
        for q, sign in ((q0, -1.0), (q1, 1.0)):
            at, _ = self._at(self.h, self.s, q)
            step = sign * 0.5 * (q1 - q0)
            ages = (y[:, :f] + step[:, None] * slope[:, :f]) @ self.nf
            g = np.minimum(g, R * at[one, j] - ages)
            with np.errstate(divide="ignore"):
                h_l, s_l = entered[j].T
                l_c = np.log((1.0 - qc) * h_l + qc * s_l)
                l_up = l_c + step * np.nan_to_num(
                    (s_l - h_l) / ((1.0 - qc) * h_l + qc * s_l)
                )
            d = np.minimum(d, at[one, j] - l_up)
            if self.w is None:
                known = np.zeros(qc.size)
            else:
                rate = (1.0 - qc)[:, None] + qc[:, None] * self.w
                rise = np.log(rate) + step[:, None] * (self.w - 1.0) / rate
                known = np.maximum(known, (rise - at[:, :f]) @ self.nf)
        fine = (g > 0) & (d > 0) & (s * g >= R)
        least = self.n[j] * -np.expm1(-s * np.where(fine, d, 1.0))
        out = R * np.log(s) - s * g - R * np.log(least / R) - R + known
        return np.where(fine, out, np.inf)

    def before(self, s: float) -> float:
        """The highest for shapes below ``s``, at any share."""
        q = np.array([0.0, 1.0])
        R = self.R
        y, _ = self._at(self.h, self.s, q)
        most = np.max(np.abs(y), axis=0)
        new = np.ones(self.h.size, dtype=bool)
        new[self.late] = False
        out = s * float(self.nf @ most[: self.failed])
        if self.w is not None:
            rate = np.maximum(1.0, self.w)
            low = np.min(y[:, : self.failed], axis=0)
            out += float(self.nf @ (np.log(rate) - low))
        if new.any():
            least = float(self.n[new] @ np.exp(-s * most[new]))
            return out + R * np.log(s) - R * np.log(least / R) - R
        late, _ = self._at(self.hl, self.sl, q)
        # (an age over that at entry goes one way in the share)
        apart = np.min(y - late, axis=0)
        if not np.all(apart > 0):
            return np.inf
        far = np.max(np.abs(late), axis=0)
        least = float(self.n @ (apart * np.exp(-s * far)))
        return out - R * np.log(least / R) - R


class Found(NamedTuple):
    """What :func:`highest` came to."""

    #: The highest ceiling, where all of them are low enough
    top: float | None
    #: A share and a shape that do better than the value asked about
    better: tuple[float, float] | None = None


def highest(rows: LateEntry, value: float, most: float = MOST_WORK) -> Found:
    """The highest ceiling over every share and shape, where all of it is no
    more than :data:`SLACK` above ``value``."""
    target = value + SLACK
    low, high = 0.5, 2.0
    while rows.before(low) > target:
        low *= 0.5
        if low < 1e-9:
            return Found(None)
    settled = rows.before(low)
    edges = np.linspace(0.0, 1.0, 33)
    while True:
        strips = rows.past(edges[:-1], edges[1:], high)
        if np.all(strips <= target):
            break
        high *= 1.5
        if high > 1e5:
            return Found(None)
        if np.isinf(strips).any() and edges.size < 4000:
            edges = np.linspace(0.0, 1.0, 2 * edges.size - 1)
    settled = max(settled, float(np.max(strips)))
    q, cuts = np.linspace(0.0, 1.0, 9), np.geomspace(low, high, 9)
    a, b = (each.ravel() for each in np.meshgrid(np.arange(8), np.arange(8)))
    boxes = np.column_stack([q[a], q[a + 1], cuts[b], cuts[b + 1]])
    points = rows.h.size + rows.late.size
    block, work = max(1, _AT_ONCE // points), 0.0
    while len(boxes):
        work += len(boxes) * points
        if work > most:
            return Found(None)
        parts = range(0, len(boxes), block)
        tops = np.concatenate(
            [rows.ceilings(boxes[i : i + block]) for i in parts]
        )
        good = tops <= target
        settled = max(settled, float(np.max(tops[good], initial=settled)))
        q0, q1, s0, s1 = boxes[~good].T
        if not q0.size:
            break
        qc, sc = 0.5 * (q0 + q1), 0.5 * (s0 + s1)
        if not np.all((q0 < qc) & (qc < q1) & (s0 < sc) & (sc < s1)):
            return Found(None)
        there = np.concatenate(
            [
                rows.value(qc[i : i + block], sc[i : i + block])
                for i in range(0, qc.size, block)
            ]
        )
        k = int(np.argmax(np.where(np.isfinite(there), there, -np.inf)))
        if there[k] > value + PROVEN_WITHIN:
            return Found(None, (float(qc[k]), float(sc[k])))
        boxes = np.concatenate(
            [
                np.column_stack(part)
                for part in (
                    (q0, qc, s0, sc),
                    (q0, qc, sc, s1),
                    (qc, q1, s0, sc),
                    (qc, q1, sc, s1),
                )
            ]
        )
    return Found(settled)


def judge(
    rows: LateEntry, q: float, s: float, short: float
) -> tuple[float | None, tuple[float, float] | None]:
    """What a fit at the share ``q`` and the shape ``s`` can be short of the
    maximum by, or a share and a shape that do better; ``short`` is what its
    scale leaves it short of the best scale there."""
    none = None, None
    if not rows.usable():
        return none
    with np.errstate(all="ignore"):
        best = float(rows.value(np.array([q]), np.array([s]))[0])
        if not (np.isfinite(best) and 0.0 <= short < np.inf):
            return none
        found = highest(rows, best)
        if found.top is None:
            return None, found.better
        # The end where the second clock alone counts is not in the model:
        # it has to be lower, and by more than its search can be short
        if not rows.at_the_end() < best - 1e-7:
            return none
    gap = max(found.top - best, 0.0) + short
    if gap > PROVEN_WITHIN:
        return none
    return not_below_rounding(gap, best), None


def scale_short(hazard: float, R: float) -> float:
    """How far a scale is short of the best one, by the cumulative hazard of
    all the rows at it, which the best makes ``R``."""
    x = hazard / R
    return R * float(x - 1.0 - np.log(x))
