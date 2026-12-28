r"""Proof that a BetaGeometric fit is the maximum, over every ``a`` and
``b``, for counts seen through windows (units that entered late, or that are
known only as they failed by some count), censored in any way. (The theorems
and their proofs are in ``docs/proofs/counts.rst``, Theorems 26 to 29.)

**Two convex functions.** Write :math:`y = k - 1` for a count ``k``. A unit
that has passed the trials before ``j`` passes that one with the chance
:math:`(b + j) / (a + b + j)`. A row says that ``y`` is in ``s..t``, and that
it could be seen only in its window ``e..d`` (``t`` and ``d`` may be
infinite). The chance of ``s..t`` from the trial ``s`` on is

.. math::
    1 - \prod_{j = s}^{t} \frac{b + j}{a + b + j}
    = \frac{a \, M(s, t)}{\prod_{j = s}^{t} (a + b + j)}, \qquad
    M(s, t) = \sum_{y = s}^{t} \prod_{j = s}^{y - 1} (b + j)
    \prod_{j = y + 1}^{t} (a + b + j),

and that of the window the same with ``e..d``. So the likelihood of a row is
a product of ``a``, some :math:`b + j`, some :math:`a + b + j` and an ``M``
over another. Each is a polynomial in ``a`` and ``b`` with no negative
coefficient, whose log is convex in the logs of ``a`` and ``b`` together. So
the log-likelihood is ``C - W``, both convex.

Little should cancel between the two, as a ceiling is as far off as they bend.
So where the chance ``R`` of passing all of ``s..t`` is small, and for each
trial passed, other forms are used. With ``k`` at least :math:`a / (a + b +
j)` all over a box, :math:`\Psi_j = \log(a + b + j) - (1 - k) \log(b + j)` is
convex on it, and with ``K`` at least ``R / (1 - R)`` so is :math:`-\log(1 - R)
+ K \sum \Psi_j` (:class:`_Most`, :meth:`_Square._convex`).

**The whole plane.** As many factors are above as below, so ``a``, ``b`` and 1
can be divided by the largest of the three. That gives three squares, in each
of which two numbers go from 0 to 1 (:class:`_Square`) and in whose logs ``C``
and ``W`` are convex and rise. The sides at 0 are the edges of the family:

- 1 / a and 1 / b both 0: a Geometric;
- ``a = 0``: masses in proportion to :math:`1 / (b + y)` in a window
  that ends, and no failure in one that does not;
- ``b = 0``: every unit seen from the start fails on its first trial;
- ``a`` and ``b`` both 0: of the units seen from the start for good, any share
  fails on the first trial and the others never. There ``W`` runs off, and
  those rows are taken by themselves, by their share (:meth:`_Square.corner`).

Each square is cut into boxes, and a box halved until its ceiling
(``C`` at a corner less a tangent plane of ``W``) is at most the fit's
log-likelihood plus ``PROVEN_WITHIN``, and in a box on an edge at most the
fit's itself. Where this ends there is a maximum, and the fit is within that
of it.

**No maximum.** Where every row allows the first count of its window; where
every row is one of a unit still running, or of one seen from the start, only
as it failed, that may have failed on its first trial; and where every unit
seen from the start may have failed on its first trial, and every one that
entered later is still running (:func:`gathers`).

**What is not proven.** Counts past :data:`_LONGEST`; fits so near an edge that
the boxes run out (:data:`_MOST_BOXES`); and that there is *no* maximum where
the search runs to an edge.

*Rounding.* Every number is a sum of terms above 0. The size of each log's
terms is kept, and ``ULPS`` units of their last place allowed for, a log near
0 counted as 1, and half a unit of a running sum at each of its steps.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy import special

from surpyval.utils.maximum_check import MaximumCheck
from surpyval.utils.maximum_proof import PROVEN_WITHIN

_Array = npt.NDArray

_LONGEST = 3000
#: The rounding allowed for, in units of the last place of the terms
ULPS = 32.0
#: The log of a number that stands for 0
NONE = -200.0
nan = np.nan
_EPS = float(np.finfo(float).eps)
_MOST_BOXES = 20000
#: The most boxes times trials looked at in a fit: 0.7 s, for a fit so near an
#: edge that they run out; most take a tenth of it
_MOST_TRIALS = 700_000
_AT_ONCE = 512
#: The log of the least ratio that a search looks at
_FAR = -18.0
#: The sides of the first boxes
_SIDES = np.array([-np.inf, -6.0, -3.0, -1.5, -0.7, 0.0])


class _Rows:
    """The rows as sums over the trials: ``first`` to ``last`` in the window
    ``low`` to ``high``."""

    def __init__(
        self, first: _Array, last: _Array, low: _Array, high: _Array, n: _Array
    ) -> None:
        # (a row that is all of its window says nothing)
        says = (n > 0) & ((first > low) | (last < high))
        first, last, low, high, n = (
            v[says] for v in (first, last, low, high, n)
        )
        ends, shut = np.isfinite(last), np.isfinite(high)
        far = [v[np.isfinite(v)] for v in (first, last, high)]
        self.top = int(np.max(np.concatenate([*far, [0.0]]))) + 1
        self.j = np.arange(self.top, dtype=float)
        self.size = float(np.sum(n))
        #: The weight of the units that passed each trial
        up = np.bincount(low.astype(int), n, self.top + 1)
        down = np.bincount(first.astype(int), n, self.top + 1)
        self.passed = np.cumsum(up - down)[: self.top].astype(float)
        # The sets of trials that a failure is known to be on, less those of
        # the windows, by the first trial: the last ones, and the weights
        some = np.concatenate([first[ends], low[shut]]).astype(int)
        until = np.concatenate([last[ends], high[shut]]).astype(int)
        weight = np.concatenate([n[ends], -n[shut]])
        pairs, of = np.unique(
            np.column_stack([some, until]), axis=0, return_inverse=True
        )
        weight = np.bincount(
            np.asarray(of).reshape(-1), weight, len(pairs)
        ).astype(float)
        pairs, weight = pairs[weight != 0], weight[weight != 0]
        # A set of one trial has an M of 1
        one = pairs[:, 0] == pairs[:, 1]
        self.on = np.bincount(pairs[one, 0], weight[one], self.top)
        pairs, weight = pairs[~one], weight[~one]
        self.sets = [
            (int(s), pairs[on, 1], weight[on])
            for s in np.unique(pairs[:, 0])
            for on in (pairs[:, 0] == s,)
        ]
        # The units seen from the start for good: those that may have failed
        # on the first trial, and those that passed it. These are the share
        # that did times a unit that entered after it
        good = (low == 0) & ~shut
        early, late = good & (first == 0), good & (first > 0)
        self.early, self.late = float(np.sum(n[early])), float(np.sum(n[late]))
        self.latest = int(np.max(last[early], initial=0.0))
        self.rest: "_Rows | None" = None
        if np.any(good):
            entered = np.where(late, 1.0, low)
            self.rest = _Rows(
                *(v[~early] for v in (first, last, entered, high, n))
            )

    def value(self, a: _Array, b: _Array) -> tuple[_Array, _Array]:
        """The log-likelihood at columns of ``a`` and ``b``, and the most that
        rounding can have done to it."""
        rest = b + self.j
        # the logs of the chances to pass each trial, and to fail on it
        passes = -np.log1p(a / rest)
        fails = -np.log1p(rest / a)
        value = passes @ self.passed + fails @ self.on
        size = -(passes @ self.passed) - fails @ np.abs(self.on)
        # (a sum of many terms, not in pairs)
        size *= 1.0 + self.top / (16.0 * ULPS)
        for s, t, n in self.sets:
            all_ = np.cumsum(passes[:, s : t[-1] + 1], axis=1)[:, t - s]
            logs = np.log(-np.expm1(all_))
            value += logs @ n
            # (each step of a running sum adds half a unit of what it has)
            size += (1.0 - logs + (t - s + 1) / (2.0 * ULPS)) @ np.abs(n)
        return value, ULPS * _EPS * size


class _Side(NamedTuple):
    """``C`` or ``W`` at some points: its value, its slopes in ``u`` and
    ``v``, and the size of its terms."""

    value: _Array
    slopes: _Array
    size: _Array


class _Most(NamedTuple):
    """The most that some chances can be in each box, which say how much has
    to be added on both sides for the two functions to be convex."""

    #: For each first trial, that of the odds ``R / (1 - R)`` of passing every
    #: trial of each set; nan where it is above 1 / 2 and in a box with ``a``
    #: at 0, whose sets are written with ``M``
    odds: list
    #: That of ``a / (a + b + j)``, to fail on each trial
    fails: _Array

    def of(self, some: _Array) -> "_Most":
        """Those of some of the boxes."""
        return _Most([odds[some] for odds in self.odds], self.fails[some])


class _Square:
    """``a``, ``b`` and 1 in terms of the largest of them: the numbers of the
    other two are ``exp(u)`` and ``exp(v)``. ``largest`` is 0 for 1 (then
    ``u`` and ``v`` are of ``a`` and ``b``), 1 for ``a`` (of ``b`` and 1) and
    2 for ``b`` (of ``a`` and 1)."""

    def __init__(self, rows: _Rows, largest: int) -> None:
        self.rows, self.largest = rows, largest
        self.rest = None
        if rows.rest is not None and largest == 0:
            self.rest = _Square(rows.rest, 0)

    def _logs(self, u: _Array, v: _Array) -> tuple[_Array, ...]:
        """The logs of ``a``, of each ``b + j`` and of each ``a + b + j``, and
        the slopes of the last two in ``u`` and ``v``."""
        one, x, y = (np.exp(w)[:, None] for w in (np.zeros(u.size), u, v))
        a, b, per = {0: (x, y, one), 1: (one, x, y), 2: (x, one, y)}[
            self.largest
        ]
        trials = per * self.rows.j
        passed = b + trials
        whole = a + passed
        # what u and v move in each
        by_u = b if self.largest == 1 else a
        by_v = b if self.largest == 0 else trials
        none = np.zeros((1, 1))
        in_passed = b if self.largest == 1 else none
        return (
            np.log(a[:, 0]),
            np.log(passed),
            np.log(whole),
            np.stack([in_passed / passed, by_v / passed]),
            np.stack([by_u / whole, by_v / whole]),
        )

    def _low(self, c: _Array) -> "_Most":
        """How each box is written: see :class:`_Most`."""
        # (R rises with b, with 1 over the largest, and falls with a)
        u = c[:, 1] if self.largest == 1 else np.maximum(c[:, 0], NONE)
        _, passed, whole, _, _ = self._logs(u, c[:, 3])
        out = []
        for s, t, _ in self.rows.sets:
            log_r = np.cumsum((passed - whole)[:, s : t[-1] + 1], axis=1)
            r = np.exp(log_r[:, t - s])
            odds = np.where(r < 1.0 / 3.0, r / (1.0 - np.minimum(r, 0.5)), nan)
            if self.largest != 1:
                odds[np.isinf(c[:, 0])] = nan
            out.append(odds * (1.0 + 1e-9))
        # (a / (a + b + j) rises with a, and falls with the others)
        near = np.maximum(c[:, [0, 2]], NONE)
        u = near[:, 0] if self.largest == 1 else c[:, 1]
        log_a, _, whole, _, _ = self._logs(u, near[:, 1])
        fails = np.exp(log_a[:, None] - whole) * (1.0 + 1e-9)
        return _Most(out, np.minimum(fails, 1.0))

    def _convex(self, sign: int, u: _Array, v: _Array, most: _Most) -> _Side:
        """``C`` (``sign`` 1) or ``W`` (-1)."""
        rows = self.rows
        log_a, passed, whole, d_passed, d_whole = self._logs(u, v)
        value, size = np.zeros((2, u.size))
        slopes = np.zeros((2, u.size))
        # the weights of the log of a, and of each a + b + j
        of_a = np.full(u.size, float(np.sum(rows.on)))
        steps = np.zeros((u.size, rows.top + 1))
        # and of each log(a + b + j) - (1 - fails) log(b + j): convex, as
        # fails is at least a / (a + b + j)
        parts = np.zeros((u.size, rows.top + 1))
        less = 1.0 - most.fails
        each_part = whole - less * passed
        d_each_part = d_whole - less * d_passed
        for (s, t, n), odds in zip(rows.sets, most.odds):
            at = t - s
            near = ~np.isnan(odds)
            of_a += np.sum(np.where(near, 0.0, n), axis=1)
            for into, net in (
                (steps, np.where(near, 0.0, -n)),
                (parts, np.where(near, n * odds, 0.0)),
            ):
                into[:, s] += np.sum(net, axis=1)
                into[:, t + 1] -= net
            for form, on in ((0, ~near & (sign * n > 0)), (1, near)):
                on = on & ((sign * n > 0) if form == 0 else (sign * n < 0))
                if not np.any(on):
                    continue
                weight = np.where(on, np.abs(n), 0.0)
                cut = slice(s, t[-1] + 1)
                logs, d = whole[:, cut], d_whole[:, :, cut]
                up, d_up = passed[:, cut], d_passed[:, :, cut]
                d_up = np.broadcast_to(d_up, d.shape)
                if form == 1:
                    log_r = np.cumsum(up - logs, axis=1)[:, at]
                    d_r = np.cumsum(d_up - d, axis=2)[:, :, at]
                    logs, d = each_part[:, cut], d_each_part[:, :, cut]
                sums, d_sums = np.cumsum(logs, axis=1), np.cumsum(d, axis=2)
                # (a log near 0 is of a number rounded to a unit of 1, and
                # running sums, here and of up - logs, add half a unit of
                # what they have at each step)
                run = np.abs(sums) + np.abs(np.cumsum(up - whole[:, cut], 1))
                sizes = 2.0 + np.abs(whole[:, cut]) + np.abs(up)
                sizes = np.cumsum(sizes + run / (2.0 * ULPS), axis=1)
                if form == 0:
                    # The log of M: its terms in units of the first, which is
                    # the largest, and the slope of each
                    w = np.zeros(logs.shape)
                    np.cumsum((up - logs)[:, :-1], axis=1, out=w[:, 1:])
                    w = np.exp(w + logs[:, :1] - logs)
                    each = -d_sums
                    each[:, :, 1:] += np.cumsum(d_up, axis=2)[:, :, :-1]
                    total = np.cumsum(w, axis=1)[:, at]
                    part = np.log(total) + sums[:, at] - logs[:, :1]
                    d_part = np.cumsum(w * each, axis=2)[:, :, at] / total
                    d_part += d_sums[:, :, at]
                else:
                    # - log(1 - R) + odds times the sum of the parts
                    k = np.where(on, odds, 0.0)
                    r = np.where(on, np.exp(log_r), 0.0)
                    part = k * sums[:, at] - np.log1p(-r)
                    d_part = d_r * (r / (1.0 - r)) + k * d_sums[:, :, at]
                value += np.sum(part * weight, axis=1)
                slopes += np.sum(d_part * weight, axis=2)
                scale = 1.0 if form == 0 else k
                size += np.sum((1.0 + scale * sizes[:, at]) * weight, axis=1)
        steps = np.cumsum(steps, axis=1)[:, :-1]
        steps -= rows.on + rows.passed
        # (what the sums of weights leave of 0 is no weight)
        steps[np.abs(steps) < 1e-12 * rows.size] = 0.0
        # The units that passed a trial, as far as the windows leave the log
        # of a + b + j: written as that part and what it leaves of log(b + j)
        left = np.minimum(rows.passed, np.maximum(-steps, 0.0))
        parts = np.cumsum(parts, axis=1)[:, :-1] - left
        parts = np.maximum(sign * parts, 0.0)
        steps = np.maximum(sign * (steps + left), 0.0)
        if sign > 0:
            ups = rows.passed - left * less
            value += np.sum(ups * passed, axis=1)
            size += np.sum(np.abs(ups) * (1.0 + np.abs(passed)), axis=1)
            slopes += np.sum(ups * d_passed, axis=2)
        value += np.sum(parts * each_part, axis=1)
        off = 2.0 + np.abs(whole) + np.abs(passed)
        size += np.sum(parts * off, axis=1)
        slopes += np.sum(parts * d_each_part, axis=2)
        of_a = np.maximum(sign * of_a, 0.0)
        of_a[of_a < 1e-12 * rows.size] = 0.0
        value += np.sum(steps * whole, axis=1) + of_a * log_a
        size += np.sum(steps * (1.0 + np.abs(whole)), axis=1)
        size += of_a * (1.0 + np.abs(log_a))
        slopes += np.sum(steps * d_whole, axis=2)
        if self.largest != 1:
            slopes[0] += of_a
        return _Side(value, slopes, size)

    def at(self, u: _Array, v: _Array) -> tuple[_Array, _Array]:
        """The log-likelihood, and the most that rounding can have done."""
        a, b = _member(self.largest, u, v)
        return self.rows.value(a[:, None], b[:, None])

    # -- ceilings over boxes ------------------------------------------------

    def ceilings(self, c: _Array) -> tuple[_Array, _Array]:
        """The best ceiling over each box, and how much of it comes from each
        of its sides, about."""
        top, bends = self._whole(c)
        if self.rest is None:
            return top, bends
        # Next to a = b = 0 the log of a + b in W runs off
        on = np.all(np.isinf(c[:, [0, 2]]), axis=1)
        if np.any(on):
            top[on], bends[on] = self.corner(c[on])
        return top, bends

    def _whole(self, c: _Array) -> tuple[_Array, _Array]:
        low = self._low(c)
        m = len(c)
        u0, u1, v0, v1 = c.T
        edge_u, edge_v = np.isinf(u0), np.isinf(v0)
        # C at the corners (on an edge, those of the far side)
        u = np.where(edge_u, u1, u0), u1
        v = np.where(edge_v, v1, v0), v1
        corners = [(i, k) for i in (0, 1) for k in (0, 1)]
        up = self._convex(
            1,
            np.concatenate([u[i] for i, _ in corners]),
            np.concatenate([v[k] for _, k in corners]),
            low.of(np.tile(np.arange(m), 4)),
        )
        value = (up.value + ULPS * _EPS * up.size).reshape(4, m)
        # W at the middle, on an edge on the edge itself
        um = np.where(edge_u, NONE, 0.5 * (u[0] + u1))
        vm = np.where(edge_v, NONE, 0.5 * (v[0] + v1))
        down = self._convex(-1, um, vm, low)
        top = np.full(m, -np.inf)
        for at, (i, k) in zip(value, corners):
            du = np.where(edge_u, 0.0, u[i] - um)
            dv = np.where(edge_v, 0.0, v[k] - vm)
            plane = down.value + down.slopes[0] * du + down.slopes[1] * dv
            size = down.size * (1.0 + np.abs(du) + np.abs(dv))
            plane -= ULPS * _EPS * size
            top = np.maximum(top, at - plane)
        slopes = up.slopes.reshape(2, 4, m)
        bends = np.column_stack(
            [
                np.sum(slopes[0, 2:] - slopes[0, :2], axis=0) * (u1 - u[0]),
                np.sum(slopes[1, 1::2] - slopes[1, ::2], axis=0) * (v1 - v[0]),
            ]
        )
        # C and W both rise: from two corners
        near = self._convex(
            -1, np.maximum(u0, NONE), np.maximum(v0, NONE), low
        )
        # (W leaves its tangent plane by its own bends)
        w = np.column_stack([u1 - u[0], v1 - v[0]])
        bends += 2.0 * (down.slopes - near.slopes).T * w
        rough = value[3] - near.value + ULPS * _EPS * near.size
        # (on an edge, what lies between the edge and the far side)
        for i, on in enumerate((edge_u, edge_v)):
            if np.any(on):
                to = [np.where(edge_u, u1, um), np.where(edge_v, v1, vm)]
                some = low.of(on)
                far = self._convex(1, to[0][on], to[1][on], some)
                to[i] = np.full(m, NONE)
                off = self._convex(1, to[0][on], to[1][on], some)
                bends[on, i] = 8.0 * (far.value - off.value)
        return np.fmin(top, rough), bends

    def corner(self, c: _Array) -> tuple[_Array, _Array]:
        """From the share ``w`` that is past the first trial, for the units
        seen from the start for good, and the other rows by themselves."""
        assert self.rest is not None
        rows = self.rows
        top, bends = self.rest.ceilings(c)
        # The most that a failure on trials 1 to the latest adds to 1 - w
        j = np.arange(1.0, rows.latest + 1.0)
        a = np.exp(c[:, 1])[:, None]
        whole = 1.0 - np.expm1(-np.sum(np.log1p(a / j), axis=1))
        whole *= 1.0 + 1e-12
        w = np.minimum(1.0, whole * rows.late / (rows.late + rows.early))
        top += special.xlogy(rows.early, whole - w)
        top += special.xlogy(rows.late, w)
        return top + 1e-13 * (rows.early + rows.late), bends


def _boxes() -> _Array:
    i, j = np.meshgrid(*[np.arange(_SIDES.size - 1)] * 2)
    i, j = i.ravel(), j.ravel()
    return np.column_stack(
        [_SIDES[i], _SIDES[i + 1], _SIDES[j], _SIDES[j + 1]]
    )


def _halves(c: _Array, side: int) -> _Array:
    """Each box in two along ``u`` (``side`` 0) or ``v`` (1)."""
    low, high = c[:, 2 * side], c[:, 2 * side + 1]
    at = np.where(np.isinf(low), high - 3.0, 0.5 * (low + high))
    lower, upper = c.copy(), c.copy()
    lower[:, 2 * side + 1] = upper[:, 2 * side] = at
    return np.concatenate([lower, upper])


def _split(c: _Array, bends: _Array) -> _Array:
    """Each box in two or four: a side that adds little is left."""
    # (two that rounding has below 0 are level)
    with np.errstate(invalid="ignore"):
        bends = np.maximum(bends, 0.0)
        u, v = (~(4.0 * bends[:, i] < bends[:, 1 - i]) for i in (0, 1))
    c = np.concatenate([_halves(c[u], 0), c[~u]])
    v = np.concatenate([v[u], v[u], v[~u]])
    return np.concatenate([_halves(c[v], 1), c[~v]])


def _over_every_law(
    rows: _Rows, fit: float, most: int = _MOST_BOXES
) -> "float | None":
    """A ceiling on the log-likelihood of every member, where that is at most
    ``PROVEN_WITHIN`` above ``fit``, and that of every law at an edge at most
    ``fit``; else ``None``."""
    looked, found = 0, -np.inf
    squares = [(_Square(rows, k), _boxes()) for k in range(3)]
    while squares:
        looked += sum(len(boxes) for _, boxes in squares)
        if looked > most:
            return None
        left = []
        for square, boxes in squares:
            open_, bent = [], []
            for i in range(0, len(boxes), _AT_ONCE):
                c = boxes[i : i + _AT_ONCE]
                inside = np.all(np.isfinite(c), axis=1)
                level = fit + np.where(inside, 0.9 * PROVEN_WITHIN, 0.0)
                top, bends = square.ceilings(c)
                top = np.where(np.isnan(top), np.inf, top)
                done = top <= level
                found = max(found, float(np.max(top[done], initial=-np.inf)))
                open_.append(c[~done])
                bent.append(bends[~done])
            c = np.concatenate(open_)
            if len(c):
                left.append((square, _split(c, np.concatenate(bent))))
        squares = left
    return found


def _place(a: float, b: float) -> "tuple[int, _Array, _Array]":
    """The square of a member, and its place there."""
    logs = np.array([0.0, np.log(a), np.log(b)])
    k = int(np.argmax(logs))
    u, v = np.delete(logs[[1, 2, 0]] - logs[k], [2, 0, 1][k])
    return k, np.array([u]), np.array([v])


# -- the data -----------------------------------------------------------------


def windowed(surv_data: Any) -> "_Rows | None":
    """The rows of a ``SurpyvalData``, or ``None`` where they are not
    covered."""
    from ._negative_binomial_windows import _sets

    sets = _sets(surv_data)
    if sets is None or gathers(surv_data):
        return None
    far = np.concatenate([v[np.isfinite(v)] for v in sets[:4]])
    if np.max(far) > _LONGEST:
        return None
    return _Rows(*sets)


def gathers(surv_data: Any) -> str:
    """The law at an edge that makes every row certain, or ``""``: units fail
    on the ``"first"`` trial of their windows; or on their own first trial if
    the window ends, and ``"never"`` if not; or, of those seen from the start,
    all ``"at once"`` on their first trial, and the others never."""
    from ._negative_binomial_windows import _sets

    sets = _sets(surv_data)
    if sets is None:
        return ""
    first, last, low, high, n = sets
    says = (n > 0) & ((first > low) | (last < high))
    if np.all((first == low)[says]):
        return "first"
    # (a row whose window does not end, or whose window does)
    good, at_once = np.isinf(high), first == 0
    never = np.isinf(last)
    if np.all(np.where(good, never, at_once)[says]):
        return "never"
    later = good & (low > 0)
    return "at once" if np.all(np.where(later, never, at_once)[says]) else ""


class Edge(NamedTuple):
    """The best law on an edge of the family."""

    log_likelihood: float
    #: ``"geometric"``, ``"a = 0"``, ``"b = 0"`` or ``"first or never"``
    kind: str
    #: Its ``p``, its ``b``, its ``a``, or the share that never fails
    value: float


def edges(rows: _Rows) -> "list[Edge]":
    """The best law on each edge of the family that a search finds: a search
    only, that words a warning and saves a proof that can't succeed."""
    squares = [_Square(rows, k) for k in range(3)]
    none = np.full(1, NONE)
    found = []
    # (each edge has two sides, one in each of two squares)
    for kind, sides in (
        ("geometric", ((1, True), (2, True))),
        ("a = 0", ((0, False), (2, False))),
        ("b = 0", ((0, True), (1, False))),
    ):
        best, value = -np.inf, 0.0
        for k, first in sides:
            at = np.linspace(-30.0, 0.0, 61)
            for _ in range(6):
                off = np.repeat(none, at.size)
                put = (at, off) if first else (off, at)
                there = squares[k].at(*put)[0]
                there = np.where(np.isnan(there), -np.inf, there)
                i = int(np.argmax(there))
                if there[i] > best:
                    ratio = float(np.exp(at[i]))
                    best = float(there[i])
                    value = {
                        "geometric": (
                            1.0 / (1.0 + ratio)
                            if k == 1
                            else ratio / (1.0 + ratio)
                        )
                    }.get(kind, ratio if k == 0 else 1.0 / ratio)
                at = np.linspace(
                    at[max(i - 1, 0)], at[min(i + 1, at.size - 1)], 21
                )
        found.append(Edge(best, kind, value))
    rest = squares[0].rest
    if rest is not None:
        w = rows.late / (rows.late + rows.early)
        split = special.xlogy(rows.late, w) + special.xlogy(rows.early, 1 - w)
        there = rest.at(none, none)[0][0]
        found.append(Edge(float(split + there), "first or never", w))
    return found


def _member(largest: int, u: _Array, v: _Array) -> _Array:
    """``a`` and ``b`` at places in a square: :func:`_place` undone."""
    if largest == 0:
        return np.exp([u, v])
    return np.exp([-v, u - v] if largest == 1 else [u - v, -v])


def highest(rows: _Rows) -> "tuple[float, _Array, bool]":
    """The highest log-likelihood that a look over a grid and a climb from
    its best places finds, the ``a`` and ``b`` there, and whether these are at
    an edge of the family. A search only: it proves nothing."""
    side = np.linspace(_FAR, 0.0, 37)
    u, v = (z.ravel() for z in np.meshgrid(side, side))
    steps = np.array([(i, j) for i in range(-2, 3) for j in range(-2, 3)])
    top, best, edge = -np.inf, np.ones(2), True
    for k in range(3):
        square = _Square(rows, k)

        def value(at: _Array, square: _Square = square) -> _Array:
            found = square.at(at[:, 0], at[:, 1])[0]
            return np.where(np.isnan(found), -np.inf, found)

        at = np.column_stack([u, v])
        values = value(at)
        for start in np.argsort(values)[::-1][:2]:
            here, high, width = at[start], values[start], 0.25
            for _ in range(80):
                near = np.clip(here + width * steps, _FAR, 0.0)
                found = value(near)
                i = int(np.argmax(found))
                rises = found[i] > high
                if rises:
                    here, high = near[i], found[i]
                if not rises or np.max(np.abs(steps[i])) < 2:
                    width *= 0.5
                if width < 1e-7:
                    break
            if high > top:
                top, best = float(high), _member(k, *here)
                edge = bool(np.min(here) < _FAR + 0.5)
    return top, best, edge


def member_above(surv_data: Any, log_likelihood: float) -> "_Array | None":
    """A member, ``a`` and ``b``, more likely than ``log_likelihood``, where
    :func:`highest` finds one that is at no edge."""
    rows = windowed(surv_data)
    if rows is None:
        return None
    top, best, on_edge = highest(rows)
    if on_edge or not top > log_likelihood + 1e-9 * max(
        1.0, abs(log_likelihood)
    ):
        return None
    # (one that an edge law beats is on the way there)
    limit = max(edge.log_likelihood for edge in edges(rows))
    return best if top > limit else None


def shortfall(
    surv_data: Any, params: npt.ArrayLike, quick: bool = True
) -> "float | None":
    """How far the log-likelihood at ``params``, ``a`` and ``b``, is below
    the highest at any values of them, at most; ``None`` where that is not
    shown to be within ``PROVEN_WITHIN``. ``quick`` gives up where long
    counts would take longer than a fit.

    Examples
    --------
    >>> from surpyval import BetaGeometric, SurpyvalData
    >>> from surpyval.univariate.parametric._beta_geometric_windows import (
    ...     shortfall,
    ... )
    >>> data = SurpyvalData([1, 1, 1, 1, 2, 2, 3, 5, 9, 14], tr=15)
    >>> model = BetaGeometric.fit(data)
    >>> shortfall(data, model.params) < 1e-6
    True
    >>> print(shortfall(data, [1.0, 0.3]))
    None
    """
    a, b = np.asarray(params, dtype=float)
    if not (0 < a < np.inf and 0 < b < np.inf):
        return None
    rows = windowed(surv_data)
    if rows is None:
        return None
    k, u, v = _place(a, b)
    value, off = _Square(rows, k).at(u, v)
    fit = float(value[0] - off[0])
    if not np.isfinite(fit):
        return None
    # (there is a maximum only where the fit is above the laws at the edges)
    if max(edge.log_likelihood for edge in edges(rows)) >= fit:
        return None
    most = min(_MOST_BOXES, _MOST_TRIALS // rows.top) if quick else _MOST_BOXES
    found = _over_every_law(rows, fit, most)
    return None if found is None else max(found - fit, 0.0)


def check(model: Any) -> MaximumCheck:
    """``model.maximum_check()`` of a BetaGeometric of counts in windows,
    with ``a`` and ``b`` both fitted and no option: the proof that the fit
    tried, with as many boxes as it takes."""
    from ._bootstrap import _fixed
    from .distributions.beta_geometric import BetaGeometric_

    none = MaximumCheck.not_known(
        "SurPyval has no slower proof for this model and data"
    )
    plain = not (model.offset or model.lfp or model.zi or _fixed(model))
    if type(model.dist) is not BetaGeometric_ or not plain:
        return none
    model._ensure_surv_data()
    data = model.surv_data
    windows = np.any(data.tl > 0) or np.any(np.isfinite(data.tr))
    if model.hr != 1 or not windows:
        return none
    gap = shortfall(data, model.params, quick=False)
    if gap is None:
        return MaximumCheck.not_known(_why_not(data, model.params))
    return MaximumCheck.proven(
        gap,
        "a ceiling over every a and b, and every law at an edge of the "
        "family is below the fit",
    )


def _why_not(surv_data: Any, params: npt.ArrayLike) -> str:
    """What is in the way of a proof, where :func:`shortfall` has none."""
    rows = windowed(surv_data)
    if rows is None:
        return f"the counts go past {_LONGEST}, beyond which none are added up"
    a, b = np.asarray(params, dtype=float)
    value, off = rows.value(np.array([[a]]), np.array([[b]]))
    best = max(edges(rows), key=lambda edge: edge.log_likelihood)
    if not value[0] - off[0] > best.log_likelihood:
        return (
            "the fit is no higher than the best law found at an edge of the "
            f"family ({best.kind}), which no member reaches"
        )
    return (
        "the ceiling over every a and b was not down to the fit within "
        f"{_MOST_BOXES:,} boxes, as where the likelihood is nearly level or "
        "the fit is very near an edge of the family"
    )
