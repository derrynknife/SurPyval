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
``R log s``.

**A reading of 0 on one clock.** At that clock's end the unit's age goes to 0,
and there :meth:`LateEntry.last_strip` settles every shape."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate._profile_proof import _ROUNDING, SLACK
from surpyval.utils.maximum_proof import PROVEN_WITHIN, not_below_rounding

_Array = npt.NDArray

#: The most rectangles that are looked at, times points; and as many as a
#: proof made at every fit takes, a fifth of a fit's time.
MOST_WORK = 1_000_000_000
AT_A_FIT = 4_000_000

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
        """A ceiling where the second clock alone counts: a Weibull's fit to
        one sample with late entry.

        At its best scale that is concave in the shape: the log of the hazard
        is linear in ``(log scale and shape, shape)``, so the log-likelihood
        is concave in the two. Between two shapes ``s_0 < s_1 < s_2`` of
        which the middle one does best, a concave function is under the lines
        through ``s_0, s_1`` and ``s_1, s_2``, drawn on past ``s_1``, and
        outside them it is lower than at ``s_1``."""
        s = np.geomspace(1e-3, 1e3, 61)
        top = np.inf
        for turn in range(7):
            value = self.value(np.ones(s.size), s)
            if turn == 0 and np.all(np.isneginf(value)):
                # (a failure has an age of 0 there)
                return -np.inf
            k = int(np.argmax(np.where(np.isfinite(value), value, -np.inf)))
            if not 0 < k < s.size - 1:
                # Its peak is not among the shapes looked at, or is so flat
                # that rounding hides it
                break
            down, up = value[k] - value[k - 1], value[k] - value[k + 1]
            before, after = s[k] - s[k - 1], s[k + 1] - s[k]
            rise = max(down * after / before, up * before / after)
            if np.isfinite(rise):
                top = min(top, float(value[k]) + float(rise))
            s = np.linspace(s[k - 1], s[k + 1], 21)
        return top

    def whole(self, end: int) -> bool:
        """Whether every age is above 0 at the share 0, or 1."""
        ages = (self.s, self.sl) if end else (self.h, self.hl)
        return all(bool(np.all(each > 0)) for each in ages)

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
        # (each age goes one way in the share, so its ends hold it)
        y, _ = self._at(self.h, self.s, q)
        most = np.maximum(np.max(y, axis=0), 0.0)
        least = np.exp(s * np.minimum(np.min(y, axis=0), 0.0))
        new = np.ones(self.h.size, dtype=bool)
        new[self.late] = False
        out = s * float(self.nf @ most[: self.failed])
        if self.w is not None:
            rate = np.maximum(1.0, self.w)
            low = np.min(y[:, : self.failed], axis=0)
            out += float(self.nf @ (np.log(rate) - low))
        if new.any() and self.n[new] @ least[new] > 0:
            total = float(self.n[new] @ least[new])
            return out + R * np.log(s) - R * np.log(total / R) - R
        if new.any():
            return np.inf
        late, _ = self._at(self.hl, self.sl, q)
        # (an age over that at entry goes one way in the share too; where
        # both go to 0 it is the other clock's)
        with np.errstate(all="ignore"):
            apart = y - late
            apart[0] = np.where(
                (self.h == 0) & (self.hl == 0),
                np.log(self.s / self.sl),
                apart[0],
            )
            apart[1] = np.where(
                (self.s == 0) & (self.sl == 0),
                np.log(self.h / self.hl),
                apart[1],
            )
        near = np.min(apart, axis=0)
        if not np.all(near >= 0):
            return np.inf
        far = np.exp(s * np.minimum(np.min(late, axis=0), 0.0))
        near = np.where(np.isfinite(near), near, 0.0)
        total = float(self.n @ (near * far))
        if not total > 0:
            return np.inf
        return out - R * np.log(total / R) - R

    def swapped(self) -> LateEntry:
        """The rows with the clocks the other way round."""
        entries = np.zeros((self.h.size, 2))
        entries[self.late] = np.column_stack([self.sl, self.hl])
        ends = np.column_stack([self.s, self.h])
        return LateEntry(ends, entries, self.n, self.failed)

    def last_strip(self, rest: float, target: float) -> float | None:
        """The highest at any share from ``1 - rest`` to 1, where some ages
        go to 0, and any shape above that of ``before``; ``None`` where it is
        not settled.

        The units whose age goes to 0 are left out of ``W``, to which each
        adds something above 0, and a failure among them has at most the age
        it has at ``1 - rest``. Every other age goes one way, so its ends hold
        it, and what is left is a function of the shape alone."""
        kept = self.s > 0
        q = np.array([1.0 - rest, 1.0])
        y, _ = self._at(self.h, self.s, q)
        late, _ = self._at(self.hl, self.sl, q)
        f, R = self.failed, self.R
        if not kept.any() or self.w is not None:
            return None
        low, high = np.min(y, axis=0), np.max(y, axis=0)
        middle = float(np.max(high[kept]))
        # (n of the failures, each with the most its log age can be)
        ages = float(self.nf @ (np.where(kept, high, y[0])[:f] - middle))
        low, n = low[kept] - middle, self.n[kept]
        in_w = kept[self.late]
        late = np.max(late, axis=0)[in_w] - middle
        nl = self.nl[in_w]

        def tops(s0: _Array, s1: _Array) -> _Array:
            sc = 0.5 * (s0 + s1)
            weight = np.exp(sc[:, None] * low) * n
            fixed = np.sum(weight * (1.0 - sc[:, None] * low), axis=1)
            line = weight @ low
            size = np.sum(weight * (1.0 + np.abs(sc[:, None] * low)), axis=1)
            out = np.full(sc.size, -np.inf)
            for s in (s0, s1):
                gone = np.exp(s[:, None] * late) @ nl
                B = fixed + s * line - gone
                B -= _ROUNDING * (size + gone + np.abs(s * line))
                N = R * (np.log(sc) + (s - sc) / sc) + s * ages
                top = N - R * np.log(np.maximum(B, 0.0) / R) - R
                sizes = 12.0 + np.abs(np.log(B / R)) + np.abs(np.log(sc))
                top += _ROUNDING * (R * (sizes + s / sc) + np.abs(s * ages))
                out = np.maximum(out, np.where(B > 0, top, np.inf))
            return out

        # Past a shape from which it falls: one unit's part of W is enough
        j = int(np.argmax(low))
        entered = np.full(self.h.size, -np.inf)
        entered[self.late] = np.max(self._at(self.hl, self.sl, q)[0], axis=0)
        d = float(low[j] + middle - entered[kept][j])
        g = float(R * low[j] - ages)
        if not (g > 0 and d > 0):
            return None
        end = max(R / g, 1e-3)
        while True:
            least = n[j] * -np.expm1(-end * d)
            past = R * np.log(end) - end * g - R * np.log(least / R) - R
            if past <= target:
                break
            end *= 1.5
            if end > 1e6:
                return None
        start = 0.5
        while self.before(start) > target:
            start *= 0.5
            if start < 1e-9:
                return None
        highest = float(past)
        if end <= start:
            return highest
        cuts = np.geomspace(start, end, 33)
        s0, s1 = cuts[:-1], cuts[1:]
        for _ in range(30):
            top = tops(s0, s1)
            good = top <= target
            highest = max(highest, float(np.max(top[good], initial=-np.inf)))
            s0, s1 = s0[~good], s1[~good]
            if not s0.size:
                return highest
            if s0.size > 5000:
                return None
            sc = 0.5 * (s0 + s1)
            s0, s1 = np.concatenate([s0, sc]), np.concatenate([sc, s1])
        return None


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
    # The strips next to an end at which some age goes to 0
    start, stop = 0.0, 1.0
    for end in (0, 1):
        if rows.whole(end):
            continue
        for rest in (1e-6, 1e-9, 1e-12):
            top = (rows if end else rows.swapped()).last_strip(rest, target)
            if top is not None:
                break
        else:
            return Found(None)
        settled = max(settled, top)
        if end:
            stop = 1.0 - rest
        else:
            start = rest
    edges = np.linspace(start, stop, 33)
    while True:
        strips = rows.past(edges[:-1], edges[1:], high)
        if np.all(strips <= target):
            break
        high *= 1.5
        if high > 1e5:
            return Found(None)
        if np.isinf(strips).any() and edges.size < 4000:
            edges = np.linspace(start, stop, 2 * edges.size - 1)
    settled = max(settled, float(np.max(strips)))
    q, cuts = np.linspace(start, stop, 9), np.geomspace(low, high, 9)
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
    rows: LateEntry, q: float, s: float, short: float, full: bool = False
) -> tuple[float | None, tuple[float, float] | None]:
    """What a fit at the share ``q`` and the shape ``s`` can be short of the
    maximum by, or a share and a shape that do better; ``short`` is what its
    scale leaves it short of the best scale there. ``full`` takes as long as
    it needs."""
    none = None, None
    if rows.w is not None and not (rows.whole(0) and rows.whole(1)):
        return none
    with np.errstate(all="ignore"):
        best = float(rows.value(np.array([q]), np.array([s]))[0])
        if not (np.isfinite(best) and 0.0 <= short < np.inf):
            return none
        found = highest(rows, best, MOST_WORK if full else AT_A_FIT)
        if found.top is None:
            return None, found.better
        # The end where the second clock alone counts is not in the model:
        # it has to be lower, and by more than rounding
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
