r"""Proof that a NegativeBinomial fit is the maximum, over every ``r`` and
``p``, for counts seen through windows (units that entered late, or that are
known only as they failed by some count), censored in any way.

**Coordinates.** Write :math:`y = k - 1` for a count ``k``, :math:`q = 1 - p`
and :math:`a = r q`. Then

.. math:: f(y + 1) / f(y) = (a + q y) / (y + 1).

A row says that ``y`` is in the set ``s..b`` and that it could be seen only in
its window ``e..d`` (``b`` and ``d`` may be infinite). With the masses
measured from that of the entry ``e``, its likelihood is

.. math::
    \frac{\sum_{y = s}^{b} w_e(y)}{\sum_{y = e}^{d} w_e(y)}, \qquad
    w_e(y) = \prod_{j = e}^{y - 1} \frac{a + q j}{j + 1}.

**1. A difference of two convex functions.** Each sum is a polynomial (or a
power series) in ``a`` and ``q`` with no negative coefficient, so its log is a
log of a sum of exponentials of linear functions of :math:`u = \log a` and
:math:`v = \log q`: convex in ``(u, v)`` together. So the log-likelihood is
:math:`C(u, v) - W(u, v)`, both convex, whatever the censoring and the
windows. Nothing is asked of its own shape: with late entry it is not concave
in the odds at a given ``r`` below 1, as it is without windows
(``_negative_binomial_maximum``).

**2. Over a cell** :math:`[u_0, u_1] \times [v_0, v_1]`:

- ``W`` is at least its tangent plane at the middle, and ``C`` less a plane is
  convex, so highest at one of the four corners (:meth:`_Rows.fine`). The
  slopes of ``W`` are each known to be between two of its chords, one to each
  side, and the worse of the two is taken.
- ``C`` and ``W`` both rise with ``a`` and with ``q``. So ``C`` at the far
  corner less ``W`` at the near one is a ceiling too (:meth:`_Rows.rough`),
  and so is the same for some of the rows, a chance being at most 1.
- The ratio of two masses in a row rises with the count, by more the larger
  ``a`` and ``q`` are. So the chance in a window of a ``y`` of at most ``b``
  falls in both, and is highest at the near corner.

**3. The edges.** The laws of the family have ``a > 0`` and ``0 < q < 1``. The
cells take in ``a = 0`` (as ``r`` falls to 0: from an entry after the first
trial, the log-series law, with masses in proportion to :math:`q^y / y`),
``q = 0`` (as ``r`` grows: a Poisson), ``q = 1`` and an infinite ``a``. In a
cell on an edge the first ceiling is used with the tangent on the edge itself,
as ``W`` is no lower inside. There is one more way out, for ``a = 0`` and ``q
= 1`` together: of the units seen from the start for good, any share can fail
at the first trial and the others never. There the chances of those that may
have failed at the first trial and of those running after it are at most
:math:`1 - w + \delta` and ``w`` for one ``w``, with :math:`\delta` the chance
of a failure later on that a left censored row allows, and the other rows are
held to their own ceiling (:meth:`_Rows.corner`).

A cell is halved until its ceiling is at most the fit's log-likelihood plus
``PROVEN_WITHIN``, and in a cell on an edge at most the fit's log-likelihood
itself. So where this ends, the fit is within that of the highest, and there
*is* a maximum: the laws at the edges are all below the fit, and what is left
is a closed and bounded set of members.

**4. When there is one** follows: exactly when some member is at least as
likely as the best law at each edge (:func:`edges`), seen through the same
windows: the Poisson and the log-series law and, where they give the data any
chance, the law with ``q = 1`` and that of a share that never fails. There is
surely none where every row allows the first count of its window, or every row
the last: all of the mass goes there (:func:`gathers`).

**What is not proven.** Counts past :data:`_LONGEST`, and fits so close to an
edge that the cells run out (:data:`_MOST_CELLS`). And that there is *no*
maximum where the search runs to an edge: the cells can only say that nothing
is more than 1e-6 above the law there.

*Rounding.* The sum from ``k`` to infinity comes from the chance of ``k`` or
more: 1 less a sum of masses where that is above 1 / 4, the terms themselves
added up where they fall fast, and else scipy's incomplete beta function
(gamma, near ``q = 0``). The sums from the other counts follow by the recursion
:math:`t_j = 1 + t_{j + 1} (a + q j) / (j + 1)`, whose terms are all positive.
The size of each log's terms is kept, and :data:`_ULPS` units of their last
place allowed for. A log near 0 is counted as 1, as that is what its number is
rounded to, and a running sum of logs adds half a unit of itself at every step.
``a`` and ``q`` stand at ``exp(-200)`` for 0, where ``W`` is higher than on the
edge by far less than the allowance. That scipy's function keeps to that is
measured, and not proven: a proof rests on it.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import autograd.numpy as agnp
import numpy as np
import numpy.typing as npt
from scipy import special

from surpyval.utils.maximum_check import MaximumCheck
from surpyval.utils.maximum_proof import PROVEN_WITHIN

_Array = npt.NDArray

_LONGEST = 3000
_ULPS = 32.0
#: The least chance that is worked out as one
_LEAST = 1e-250
_EPS = float(np.finfo(float).eps)
_MOST_CELLS = 20000
_AT_ONCE = 512
#: The width in ``u`` of a cell for which convexity is enough
_SMALL = 0.5
#: How near the best law at an edge a fit is looked at again
_NEXT_TO = 0.01
#: The step of the slopes' brackets
_STEP = 1e-4
#: The log of an ``a`` that stands for 0
_NONE = -200.0

_NO_STEPS = np.empty((0, 0))

_U = np.array([-np.inf, -6, -3, -1.5, 0, 1.5, 3, 5, 8, np.inf])
_V = np.array(
    [-np.inf, -6, -3, -1.5, -0.7, -0.3, -0.1, -0.03, -0.01, -1e-3, -1e-4, 0]
)


class _Sums:
    """Weighted log sums of the masses from a set's first count on: of the
    sets from ``first`` to ``last`` (which may be infinite)."""

    def __init__(self, first: _Array, last: _Array, n: _Array) -> None:
        # (a set of one count has a sum of 1)
        keep = (first != last) & (n > 0)
        rows, of = np.unique(
            np.column_stack([first, last])[keep], axis=0, return_inverse=True
        )
        n = np.bincount(np.asarray(of).reshape(-1), n[keep], len(rows))
        ends = np.isfinite(rows[:, 1])
        a, b = rows[ends].astype(int).T
        #: For each first count, the last ones and the weights
        self.sets = [
            (int(i), b[a == i], n[ends][a == i]) for i in np.unique(a)
        ]
        self.from_, self.n_from = rows[~ends, 0].astype(int), n[~ends]


class _Rows:
    def __init__(
        self, first: _Array, last: _Array, low: _Array, high: _Array, n: _Array
    ) -> None:
        # (a row that is all of its window says nothing)
        says = (first > low) | (last < high)
        first, last, low, high, n = (
            v[says] for v in (first, last, low, high, n)
        )
        ends = np.isfinite(last)
        far = np.isfinite(high)
        self.n = float(np.sum(n))
        self.top = int(
            np.max(np.concatenate([[1], first, last[ends], low, high[far]]))
        )
        self.j = np.arange(self.top, dtype=float)
        starts = np.bincount(low.astype(int), n, self.top + 1)
        gone = np.bincount(first.astype(int), n, self.top + 1)
        #: The weight of the rows whose first count is past j, seen from j on
        self.past = np.cumsum(starts - gone)[:-1]
        self.uses = np.flatnonzero(self.past > 0)
        self.constant = -float(self.past @ np.log(self.j + 1.0))
        self.sets = _Sums(first, last, n)
        self.windows = _Sums(low, high, n)
        # the rows that end, with their first count and the count that they
        # are up to
        self.ending = ends
        self.past_ending = np.cumsum(
            np.bincount(low[ends].astype(int), n[ends], self.top + 1)
            - np.bincount(first[ends].astype(int), n[ends], self.top + 1)
        )[:-1]
        self.uses_ending = np.flatnonzero(self.past_ending > 0)
        self.constant_ending = -float(self.past_ending @ np.log(self.j + 1.0))
        self.sets_ending = _Sums(first[ends], last[ends], n[ends])
        self.windows_ending = _Sums(low[ends], high[ends], n[ends])
        self.up_to = _Sums(low[ends], last[ends], n[ends])
        #: Every window ends
        self.all_far = bool(np.all(far))
        #: The rows that end, by themselves, where every one of theirs does
        self.ended: "_Rows | None" = None
        if not self.all_far and np.any(ends) and np.all(far[ends]):
            self.ended = _Rows(*(v[ends] for v in (first, last, low, high, n)))
        # The units seen from the start, for good, that may have failed at
        # the first trial, those running after it, and the other rows that end
        start = (low == 0) & ~far
        early = start & ends & (first == 0)
        late = start & ~ends & (first > 0)
        self.early, self.late = float(np.sum(n[early])), float(np.sum(n[late]))
        self.latest = int(np.max(last[early], initial=0))
        self.others: "_Rows | None" = None
        if self.early and np.any(ends & ~early):
            self.others = _Rows(
                *(v[ends & ~early] for v in (first, last, low, high, n))
            )

    # each of these is at points (u, v) = (log a, log q)

    def steps(self, u: _Array, v: _Array) -> _Array:
        a, q = np.exp(u)[:, None], np.exp(v)[:, None]
        with np.errstate(divide="ignore"):
            return np.log(a + q * self.j)

    def sums(
        self, sums: _Sums, u: _Array, v: _Array, steps: _Array
    ) -> tuple[_Array, _Array]:
        """The weighted sum of the logs, and the size of its terms."""
        total, size = np.zeros((2, u.size))
        for a, b, n in sums.sets:
            logs = steps[:, a : b[-1]] - np.log(self.j[a : b[-1]] + 1.0)
            # (rows are sorted: the last is the furthest)
            w = np.zeros((u.size, logs.shape[1] + 1))
            np.cumsum(logs, axis=1, out=w[:, 1:])
            size += (np.cumsum(np.abs(w), axis=1)[:, b - a] / (2 * _ULPS)) @ n
            top = np.maximum(np.max(w, axis=1, keepdims=True), 0.0)
            part = np.log(np.cumsum(np.exp(w - top), axis=1)[:, b - a]) + top
            far = top[:, 0] > 600.0
            if np.any(far):
                # (the first terms have no digits next to the largest)
                part[far] = np.logaddexp.accumulate(w[far], axis=1)[:, b - a]
            total += part @ n
            each = np.abs(steps[:, a : b[-1]]) + np.log(
                self.j[a : b[-1]] + 1.0
            )
            size += (1.0 + np.cumsum(1.0 + each, axis=1)[:, b - a - 1]) @ n
        if sums.from_.size:
            t, terms = self.tails(sums.from_, u, v)
            total += t @ sums.n_from
            size += (1.0 + np.abs(t) + terms[:, None]) @ sums.n_from
        return total, size

    def tails(self, k: _Array, u: _Array, v: _Array) -> tuple[_Array, _Array]:
        """log of 1 + rho_k + rho_k rho_(k + 1) + ..., at each of ``k``, and
        at each point the size of the logs that it was worked out from."""
        a, q = np.exp(u), np.exp(v)
        low, last = int(k[0]), int(k[-1])
        log_t, size = self._tail(last, a, v)
        if low == last:
            return log_t[:, None], size
        j = np.arange(low, last, dtype=float)
        rho = (a[:, None] + q[:, None] * j) / (j + 1.0)
        log_w = np.zeros((u.size, last - low + 1))
        np.cumsum(np.log(rho), axis=1, out=log_w[:, 1:])
        size = size + np.sum(1.0 + np.abs(np.log(rho)), axis=1)
        size = size + np.sum(np.abs(log_w), axis=1) / (2.0 * _ULPS)
        # the masses from the first count on, each in terms of the largest,
        # and their sums from the end
        log_w[:, -1] += log_t
        top = np.max(log_w, axis=1, keepdims=True)
        w = np.exp(log_w - top)
        sums = np.cumsum(w[:, ::-1], axis=1)[:, ::-1]
        log_w[:, -1] -= log_t
        at = k - low
        with np.errstate(divide="ignore"):
            out = np.log(sums[:, at]) + top - log_w[:, at]
        # (a sum of masses too small to have digits: one after another)
        lost = np.flatnonzero(~(np.min(sums[:, at], axis=1) > 1e-280))
        if lost.size:
            log_t = log_t[lost]
            out[lost, -1] = log_t
            log_rho = np.log(rho[lost])
            for m in range(last - 1, low - 1, -1):
                log_t = np.logaddexp(0.0, log_rho[:, m - low] + log_t)
                out[np.ix_(lost, at == m - low)] = log_t[:, None]
        return out, size

    def _tail(self, k: int, a: _Array, v: _Array) -> tuple[_Array, _Array]:
        """The last of them, from the chance of ``k`` or more, and the size of
        its terms."""
        q, p = np.exp(v), -np.expm1(v)
        low = q < 0.5
        with np.errstate(all="ignore"):
            log_p = np.where(low, np.log1p(-q), np.log(p))
            small = q < 1e-15
            whole = -a * log_p / q
            if k == 0:
                return whole, np.abs(whole)
            # Where each term is less than half the one before they are added
            # up, as they are where the chance is too small to have digits
            most = np.maximum((a + q * k) / (k + 1.0), q)
            few = most < 0.5
            r = a / q
            j = np.arange(k, dtype=float)
            before = np.log((a[:, None] + q[:, None] * j) / (j + 1.0))
            each = np.sum(1.0 + np.abs(before), axis=1)
            before = np.cumsum(before, axis=1)
            each += np.sum(np.abs(before), axis=1) / (2.0 * _ULPS)
            # The chance is 1 less those of the counts before, where that
            # leaves its digits
            under = np.exp(-whole) + np.sum(
                np.exp(before[:, :-1] - whole[:, None]), axis=1
            )
            chance = 1.0 - under
            left = ~few & ~(chance > 0.25)
            chance[few] = np.nan
            for some, tail in (
                (left & small, lambda i: special.gammainc(k, a[i])),
                (
                    left & low & ~small,
                    lambda i: special.betainc(k, r[i], q[i]),
                ),
                (left & ~low, lambda i: special.betaincc(r[i], k, p[i])),
            ):
                if np.any(some):
                    chance[some] = tail(some)
            log_t = whole + np.log(chance) - before[:, -1]
        deep = ~few & ~(chance > _LEAST) & (most < 0.9)
        for some, terms in ((few, 60), (deep, 400)):
            if np.any(some):
                term = total = np.ones(int(np.sum(some)))
                for y in range(k, k + terms):
                    term = term * ((a[some] + q[some] * y) / (y + 1.0))
                    total = total + term
                log_t[some] = np.log(total)
        few |= deep
        # (nan where it is not known: no ceiling is taken from it)
        lost = ~few & ~(chance > _LEAST)
        # (terms added one by one have the size of their sum)
        with np.errstate(all="ignore"):
            logs = np.abs(whole) + np.abs(np.log(chance)) + each
        size = np.where(few, 0.0, logs)
        return np.where(lost, np.nan, np.maximum(log_t, 0.0)), size

    def seen(self, u: _Array, v: _Array) -> tuple[_Array, _Array]:
        steps = self.steps(u, v)
        total, size = self.sums(self.sets, u, v, steps)
        used, weight = steps[:, self.uses], self.past[self.uses]
        return (
            total + used @ weight + self.constant,
            size + np.abs(used) @ weight - self.constant,
        )

    def looked(self, u: _Array, v: _Array) -> tuple[_Array, _Array]:
        # (the steps are for the windows that end)
        steps = self.steps(u, v) if self.windows.sets else _NO_STEPS
        return self.sums(self.windows, u, v, steps)

    def at(self, u: _Array, v: _Array) -> tuple[_Array, _Array]:
        (up, one), (down, two) = self.seen(u, v), self.looked(u, v)
        return up - down, _ULPS * _EPS * (one + two)

    # -- ceilings over cells ------------------------------------------------

    def rough(self, c: _Array) -> _Array:
        """From the two corners of each cell."""
        u0, u1, v0, v1 = c.T
        lo = np.maximum(u0, _NONE), np.maximum(v0, _NONE)
        steps0 = self.steps(*lo)
        down, two = self.sums(self.windows_ending, *lo, steps0)
        up, one = self.sums(self.up_to, *lo, steps0)
        off = _ULPS * _EPS * (one + two)
        out = np.minimum(up - down + off, 0.0)
        f = np.flatnonzero(np.isfinite(u1))
        if f.size:
            hi = u1[f], v1[f]
            steps1 = self.steps(*hi)
            up, one = self.sums(self.sets_ending, *hi, steps1)
            used = steps1[:, self.uses_ending]
            weight = self.past_ending[self.uses_ending]
            up += used @ weight + self.constant_ending
            one += np.abs(used) @ weight - self.constant_ending
            out[f] = np.minimum(
                out[f], up - down[f] + _ULPS * _EPS * (one + two[f])
            )
        return out

    def corner(self, c: _Array) -> _Array:
        """From the share ``w`` that is past the first trial, for the units
        seen from the start, and from the other rows by themselves."""
        hi = c[:, 1], c[:, 3]
        top = self._share(*hi, self.steps(*hi))
        if self.others is not None:
            rest = self.others.rough(c)
            f = self.others.all_far | (c[:, 3] < 0)
            if np.any(f):
                rest[f] = np.fmin(rest[f], self.others.fine(c[f])[0])
            top += rest
        return top

    def _share(self, u: _Array, v: _Array, steps: _Array) -> _Array:
        whole = np.ones(u.size)
        if self.latest:
            one = _Sums(*np.array([[0.0], [self.latest], [1.0]]))
            total, size = self.sums(one, u, v, steps)
            whole = np.exp(total + _ULPS * _EPS * size) * (1.0 + 1e-15)
        w = np.minimum(1.0, whole * self.late / (self.late + self.early))
        with np.errstate(divide="ignore"):
            top = self.early * np.log(whole - w)
        top += special.xlogy(self.late, w)
        return top + 1e-13 * (self.early + self.late)

    def fine(self, c: _Array) -> tuple[_Array, _Array]:
        """From convexity; and how much of what it leaves comes from the
        cell's width in ``u`` and in ``v``, about."""
        u0, u1, v0, v1 = c.T
        edge_u, edge_v = np.isinf(u0), np.isinf(v0)
        a0, b0 = np.where(edge_u, u1, u0), np.where(edge_v, v1, v0)
        points = np.column_stack(
            [np.concatenate([a0, a0, u1, u1]), np.concatenate([b0, v1] * 2)]
        )
        some, of = np.unique(points, axis=0, return_inverse=True)
        up, one = self.seen(*some.T)
        of = np.asarray(of).reshape(4, -1)
        um = np.where(edge_u, _NONE, 0.5 * (a0 + u1))
        vm = np.where(edge_v, _NONE, 0.5 * (b0 + v1))
        hu = np.full(um.size, _STEP)
        hv = _STEP * np.minimum(1.0, np.abs(vm))
        k = um.size
        at_u = np.concatenate([um, um - hu, um + hu, um, um])
        at_v = np.concatenate([vm, vm, vm, vm - hv, vm + hv])
        down, two = self.looked(at_u, at_v)
        mid, ul, ur, vl, vr = down.reshape(5, k)
        err = _ULPS * _EPS * np.max(two.reshape(5, k), axis=0)
        top = np.full(k, -np.inf)
        for i in range(4):
            x, y = points[i * k : (i + 1) * k].T
            low = mid - err
            for d, h, left, right in (
                (np.where(edge_u, 0.0, x - um), hu, ul, ur),
                (np.where(edge_v, 0.0, y - vm), hv, vl, vr),
            ):
                slope = np.where(d > 0, mid - left, right - mid)
                low += (d * slope - 2.0 * err * np.abs(d)) / h
            top = np.maximum(top, up[of[i]] + _ULPS * _EPS * one[of[i]] - low)
        bends = np.column_stack(
            [
                (ul + ur - 2.0 * mid) * ((u1 - a0) / hu) ** 2,
                (vl + vr - 2.0 * mid) * ((v1 - b0) / hv) ** 2,
            ]
        )
        # (on an edge, what lies between the edge and the far side)
        for i, on in enumerate((edge_u, edge_v)):
            if np.any(on):
                near = np.where(edge_u, _NONE, um), np.where(edge_v, _NONE, vm)
                far = np.where(edge_u, u1, um), np.where(edge_v, v1, vm)
                near[1 - i][on] = far[1 - i][on]
                apart = self.seen(*far)[0] - self.seen(*near)[0]
                bends[on, i] = 8.0 * apart[on]
        return top, bends


def _cells() -> _Array:
    u, v = np.meshgrid(np.arange(_U.size - 1), np.arange(_V.size - 1))
    i, j = u.ravel(), v.ravel()
    return np.column_stack([_U[i], _U[i + 1], _V[j], _V[j + 1]])


def _halves(c: _Array, side: int) -> _Array:
    """Each cell in two along ``u`` (``side`` 0) or ``v`` (1)."""
    low, high = c[:, 2 * side], c[:, 2 * side + 1]
    with np.errstate(all="ignore"):
        at = 0.5 * (low + high)
        if side:
            at = np.where(low / high > 1.5, -np.sqrt(low * high), at)
            at = np.where(high == 0, low / 20.0, at)
        at = np.where(np.isinf(low), high - 3.0, at)
        at = np.where(np.isinf(high), low + 2.0, at)
    lower, upper = c.copy(), c.copy()
    lower[:, 2 * side + 1] = upper[:, 2 * side] = at
    return np.concatenate([lower, upper])


def _split(c: _Array, bends: _Array) -> _Array:
    """Each cell in two or four: a side that adds little is left."""
    # (two that rounding has below 0 are level)
    with np.errstate(invalid="ignore"):
        bends = np.maximum(bends, 0.0)
        u, v = (~(4.0 * bends[:, i] < bends[:, 1 - i]) for i in (0, 1))
    c = np.concatenate([_halves(c[u], 0), c[~u]])
    v = np.concatenate([v[u], v[u], v[~u]])
    return np.concatenate([_halves(c[v], 1), c[~v]])


def _over_every_law(rows: _Rows, fit: float) -> "float | None":
    """A ceiling on the log-likelihood of every member, where that is at most
    ``PROVEN_WITHIN`` above ``fit``, and that of every law at an edge below
    ``fit``; else ``None``."""
    cells = _cells()
    seen, found = 0, -np.inf
    while len(cells):
        seen += len(cells)
        if seen > _MOST_CELLS:
            return None
        left, bent = [], []
        for i in range(0, len(cells), _AT_ONCE):
            c = cells[i : i + _AT_ONCE]
            inside = np.all(np.isfinite(c), axis=1) & (c[:, 3] < 0)
            level = fit + np.where(inside, 0.9 * PROVEN_WITHIN, 0.0)
            top = np.full(len(c), np.inf)
            bends = np.full((len(c), 2), np.nan)
            open_ = np.isfinite(c[:, 1])
            some = open_ & (rows.all_far | (c[:, 3] < 0))
            # (the rough one is slower, and of no use to a small cell)
            small = some & (c[:, 1] - c[:, 0] < _SMALL)
            wide = ~small
            if np.any(wide):
                top[wide] = rows.rough(c[wide])
            for some, of in ((some, rows), (open_, rows.ended)):
                some = some & (top > level)
                if of is None or not np.any(some):
                    continue
                fine, bent_by = of.fine(c[some])
                better = fine < top[some]
                bends[some] = np.where(better[:, None], bent_by, bends[some])
                top[some] = np.where(better, fine, top[some])
            some = open_ & (top > level)
            if rows.early and np.any(some):
                top[some] = np.fmin(top[some], rows.corner(c[some]))
            top = np.where(np.isnan(top), np.inf, top)
            done = top <= level
            found = max(found, float(np.max(top[done], initial=-np.inf)))
            left.append(c[~done])
            bent.append(bends[~done])
        cells = _split(np.concatenate(left), np.concatenate(bent))
    return found


# -- the data -----------------------------------------------------------------


def windowed(surv_data: Any) -> "_Rows | None":
    """The rows of a ``SurpyvalData``, or ``None`` where they are not
    covered."""
    sets = _sets(surv_data)
    if sets is None:
        return None
    first, last, low, high, n = sets
    says = (first > low) | (last < high)
    ends = says & np.isfinite(last)
    if not np.any(ends) or gathers(surv_data):
        return None
    far = np.concatenate([v[np.isfinite(v)] for v in sets[:4]])
    if np.max(far) > _LONGEST:
        return None
    return _Rows(first, last, low, high, n)


def _sets(surv_data: Any) -> "tuple[_Array, ...] | None":
    """The first and last ``y`` of each row and of its window, and its
    weight."""
    from ._maximum_exists import failure_ranges
    from .distributions.negative_binomial import NegativeBinomial

    # (every row is kept: one that allows any count says nothing)
    rows = failure_ranges(NegativeBinomial, surv_data, every=True)
    tl = np.asarray(surv_data.tl, dtype=float)
    tr = np.asarray(surv_data.tr, dtype=float)
    # (a range (k - 1, k] is y = k - 1)
    low, high = np.maximum(tl, 0.0), tr - 1.0
    first = np.maximum(rows.start, low)
    last = np.minimum(rows.end - 1.0, high)
    if not np.all((first <= last) & (rows.weight >= 0)):
        return None
    return first, last, low, high, rows.weight


def gathers(surv_data: Any) -> int:
    """-1 where every row allows the first count of its window, 1 where every
    row allows the last, and else 0."""
    sets = _sets(surv_data)
    if sets is None:
        return 0
    first, last, low, high, _ = sets
    return -1 if np.all(first == low) else int(np.all(last == high))


class Edge(NamedTuple):
    """The best law on an edge of the family."""

    log_likelihood: float
    #: ``"poisson"``, ``"log-series"``, ``"p = 0"`` or ``"first or never"``
    kind: str
    #: Its mean ``a``, its ``q``, its ``r``, or the share that never fails
    value: float


def edges(rows: _Rows) -> "list[Edge]":
    """The best law on each edge of the family that a search finds. It can be
    short of the best there is, so a fit above it does not prove that there is
    a maximum: :func:`shortfall` does, whose cells cover the edges."""
    grid = np.linspace(-30.0, 14.0, 89)
    odds = -np.exp(np.linspace(-36.0, 3.0, 79))
    lines: list = [
        ("poisson", lambda t: (t, np.full(t.size, _NONE)), grid, rows)
    ]
    if not rows.past[0] > 0:
        # (else a unit from the start passed its first trial, which it can't
        # with r at 0)
        lines.append(
            ("log-series", lambda t: (np.full(t.size, _NONE), t), odds, rows)
        )
    last = rows if rows.all_far else rows.ended
    if last is not None:
        lines.append(("p = 0", lambda t: (t, np.zeros(t.size)), grid, last))
    found = []
    for kind, line, at, of in lines:
        for _ in range(7):
            value = of.at(*line(at))[0]
            i = int(np.argmax(np.where(np.isnan(value), -np.inf, value)))
            best = Edge(float(value[i]), kind, float(np.exp(at[i])))
            at = np.linspace(
                at[max(i - 1, 0)], at[min(i + 1, at.size - 1)], 21
            )
        found.append(best)
    rest = rows.others
    possible = rest is None or (rest.all_far and not rest.past[0] > 0)
    if rows.early and possible:
        w = rows.late / (rows.late + rows.early)
        split = special.xlogy(rows.late, w) + rows.early * np.log1p(-w)
        if rest is not None:
            split += rest.at(np.array([_NONE]), np.zeros(1))[0][0]
        found.append(Edge(float(split), "first or never", w))
    return found


def _along_the_ridge(value: Any, u: float) -> tuple[_Array, float]:
    """The highest place, and the value there, among the best ``a`` at each
    of some ``q`` near 0: next to the Poisson with the mean ``exp(u)`` the
    likelihood is nearly level along a line that a climb does not follow."""
    v = np.linspace(0.0, 3.2, 33)
    centre, width = np.full(v.size, u), 1.5
    for _ in range(9):
        across = centre[:, None] + width * np.linspace(-1.0, 1.0, 13)
        places = np.column_stack([across.ravel(), np.repeat(v, 13)])
        found = value(places).reshape(across.shape)
        i = np.argmax(found, axis=1)
        centre = across[np.arange(v.size), i]
        width /= 6.0
    k = int(np.argmax(np.max(found, axis=1)))
    return np.array([centre[k], v[k]]), float(np.max(found[k]))


def member_above(
    surv_data: Any, log_likelihood: float
) -> "npt.NDArray | None":
    """A member, ``r`` and ``p``, more likely than ``log_likelihood``, where a
    look over a grid of them and a climb from its best finds one: a search can
    run to an edge past a maximum that is hardly higher than it. (Only for a
    fit next to the best law at an edge: the look takes half a fit's time.)"""
    rows = windowed(surv_data)
    if rows is None:
        return None
    laws = edges(rows)
    best_edge = max(edge.log_likelihood for edge in laws)
    if log_likelihood > best_edge + _NEXT_TO:
        return None
    u, v = np.meshgrid(
        np.linspace(-12.0, 9.0, 43), -np.exp(np.linspace(-9.0, 2.5, 47))
    )
    at = np.column_stack([u.ravel(), np.log(-v.ravel())])

    def value(points: _Array) -> _Array:
        with np.errstate(all="ignore"):
            out = rows.at(points[:, 0], -np.exp(points[:, 1]))[0]
        return np.where(np.isnan(out), -np.inf, out)

    values = value(at)
    starts = np.argsort(values)[::-1][:3]
    ridge = _along_the_ridge(value, np.log(laws[0].value))
    best, top = None, -np.inf
    steps = np.array([(i, j) for i in range(-2, 3) for j in range(-2, 3)])
    for here, high in [*zip(at[starts], values[starts]), ridge]:
        width = 0.25
        for _ in range(60):
            near = here + width * steps
            found = value(near)
            i = int(np.argmax(found))
            if found[i] > high:
                here, high = near[i], found[i]
            if np.max(np.abs(steps[i])) < 2:
                width *= 0.5
            if width < 1e-7:
                break
        if high > top:
            best, top = here, high
    # (one that an edge law beats is on the way there)
    margin = 1e-9 * max(1.0, abs(log_likelihood))
    if best is None or not top > max(log_likelihood, best_edge) + margin:
        return None
    log_q = -np.exp(best[1])
    return np.array([np.exp(best[0] - log_q), -np.expm1(log_q)])


def next_to_an_edge(surv_data: Any, params: npt.ArrayLike) -> bool:
    """Whether the member ``params`` is hardly more likely than the best law
    found at an edge: the likelihood is then nearly level for a long way, and
    the checks of where a search stopped say little."""
    rows = windowed(surv_data)
    if rows is None:
        return False
    r, p = np.asarray(params, dtype=float)
    v = np.array([np.log1p(-p)])
    with np.errstate(all="ignore"):
        value = rows.at(np.log(r) + v, v)[0][0]
    return bool(
        value <= max(edge.log_likelihood for edge in edges(rows)) + _NEXT_TO
    )


def to_the_top(dist: Any, surv_data: Any, params: _Array) -> _Array:
    """``params``, taken by Newton's method in ``log r`` and the log of the
    odds of ``p`` to where the slope is 0: on a level ridge a climb by values
    stops some per cent from it, where depends on their last digits. As they
    are where a step is long or cannot be taken, or the end is lower. The end
    is a place to start from, no lower than ``params``: it is not checked to
    be a peak, and no proof rests on it."""
    from autograd import hessian, value_and_grad

    def negative(t: Any) -> Any:
        r, p = agnp.exp(t[0]), 1.0 / (1.0 + agnp.exp(-t[1]))
        return dist._neg_ll_func(surv_data, r, p, 0.0, 0.0, 1.0)

    slope, bend = value_and_grad(negative), hessian(negative)
    r, p = params
    t = np.array([np.log(r), np.log(p) - np.log1p(-p)])
    with np.errstate(all="ignore"):
        before = float(negative(t))
        for _ in range(20):
            try:
                step = np.linalg.solve(bend(t), slope(t)[1])
            except np.linalg.LinAlgError:
                return params
            if not np.max(np.abs(step)) < 1.0:
                return params
            t = t - step
            if np.max(np.abs(step)) < 1e-9:
                break
        after = float(negative(t))
    if not after <= before + 1e-12 * max(abs(before), 1.0):
        return params
    return np.array([np.exp(t[0]), 1.0 / (1.0 + np.exp(-t[1]))])


def shortfall(surv_data: Any, params: npt.ArrayLike) -> "float | None":
    """How far the log-likelihood at ``params``, ``r`` and ``p``, is below
    the highest at any values of them, at most; ``None`` where that is not
    shown to be within ``PROVEN_WITHIN``.

    Examples
    --------
    >>> from surpyval import NegativeBinomial, SurpyvalData
    >>> from surpyval.univariate.parametric._negative_binomial_windows import (
    ...     shortfall,
    ... )
    >>> data = SurpyvalData([2, 3, 3, 6, 10, 15], tl=[1, 1, 0, 0, 1, 4])
    >>> model = NegativeBinomial.fit(data)
    >>> model.maximum, model.maximum_check().status
    ('not proven', 'proven')
    >>> shortfall(data, model.params) < 1e-6
    True
    >>> print(shortfall(data, [1.0, 0.3]))
    None
    """
    r, p = np.asarray(params, dtype=float)
    if not (np.isfinite(r) and r > 0 and 0 < p < 1):
        return None
    rows = windowed(surv_data)
    if rows is None:
        return None
    v = np.array([np.log1p(-p)])
    value, off = rows.at(np.log(r) + v, v)
    fit = float(value[0] - off[0])
    if not np.isfinite(fit):
        return None
    # (there is a maximum where the fit is above the laws at the edges)
    if max(edge.log_likelihood for edge in edges(rows)) >= fit:
        return None
    found = _over_every_law(rows, fit)
    return None if found is None else max(found - fit, 0.0)


def _why_not(surv_data: Any, params: npt.ArrayLike) -> str:
    """What is in the way of a proof, where :func:`shortfall` has none."""
    rows = windowed(surv_data)
    if rows is None:
        return f"the counts go past {_LONGEST}, beyond which none are added up"
    r, p = np.asarray(params, dtype=float)
    v = np.array([np.log1p(-p)])
    with np.errstate(all="ignore"):
        value, off = rows.at(np.log(r) + v, v)
    best = max(edges(rows), key=lambda edge: edge.log_likelihood)
    if not value[0] - off[0] > best.log_likelihood:
        return (
            "the fit is no higher than the best law found at an edge of the "
            f"family ({best.kind}), which no member reaches"
        )
    if off[0] > 0.1 * PROVEN_WITHIN:
        return (
            "with weights that add up to this much the rounding of the "
            f"log-likelihood alone can be {off[0]:.1g}"
        )
    return (
        f"the ceiling over every r and p was not down to the fit within "
        f"{_MOST_CELLS:,} boxes, as where the likelihood is nearly level or "
        "the fit is very near an edge of the family"
    )


def check(model: Any) -> MaximumCheck:
    """``model.maximum_check()`` of a NegativeBinomial of counts in windows,
    with ``r`` and ``p`` both fitted and no option; and of a BetaGeometric
    (``_beta_geometric_windows``).

    It takes 20 to 50 ms, about as long as the fit: too long for each one."""
    from ._bootstrap import _fixed
    from .distributions.beta_geometric import BetaGeometric_
    from .distributions.negative_binomial import NegativeBinomial_

    if type(model.dist) is BetaGeometric_:
        from ._beta_geometric_windows import check

        return check(model)
    if type(model.dist) is not NegativeBinomial_:
        # (of any other family there is nothing to say)
        return MaximumCheck.not_known("")
    if model.offset or model.lfp or model.zi or _fixed(model):
        return MaximumCheck.not_known(
            "SurPyval has no slower proof for this model and data"
        )
    model._ensure_surv_data()
    data = model.surv_data
    windows = np.any(data.tl > 0) or np.any(np.isfinite(data.tr))
    if model.hr != 1 or not windows:
        return MaximumCheck.not_known(
            "SurPyval has no slower proof for this model and data"
        )
    gap = shortfall(data, model.params)
    if gap is None:
        return MaximumCheck.not_known(_why_not(data, model.params))
    return MaximumCheck.proven(
        gap,
        "a ceiling over every r and p, and every law at an edge of the "
        "family is below the fit",
    )
