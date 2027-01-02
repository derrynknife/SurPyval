r"""How far the most likely curves of truncated data lie apart.

Truncated data can have many Turnbull curves that are all equally the most
likely (``_other_bests``). This module works out, at each age, the lowest and
the highest survival among all of them: ``Turnbull.fit(..., solve=True)``. The
theorems are in ``docs/proofs/nonparametric.rst`` (44 to 46). They are worked
out there, and Lean has not checked them.

*What decides nothing is left out first* (:func:`_split`, Theorem 46). A row
whose support is its window has the chance 1 under every curve. A piece that
some window holds and no support does has no mass at a best curve. What is left
falls into groups that no window joins, and pieces that no window holds are
groups of their own. The share of the probability that each group has is free.

*A group whose windows all run to its last piece* (:class:`Steps`,
Theorem 44).
Its best curves are the steps :math:`u \ge 0` of the cumulative hazard with
:math:`M u = M u^*`. So the range of the cumulative hazard at the start of a
piece is two linear programs. Each is solved for a curve that attains the end,
and the multipliers of its dual program give a number that no best curve is
beyond (:meth:`Steps.furthest`). :math:`M u^*` is known from a fit that is a
rounding away from the maximum. How far it can be off is worked out from the
slopes at the fit (:func:`_how_far_off`, Theorem 45) and is part of that
number.

*A group whose windows all start at its first piece* is the mirror image.

*A group of failures at known ages, with any windows,* has one best curve
(Theorem 11).

*Any other group* is refused: only some of its best curves are known.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.linalg import finite_lstsq, finite_svd

from ._npmle_proof import Rows, Runs, _polish_few, blocks, distinct, prove

_Array = npt.NDArray
_EPS = float(np.finfo(float).eps)
#: Two ends of pieces whose cumulative hazards are tied to each other by the
#: data as closely as this have one range, and need no programs of their own
_TIED = 1e-7
#: The most supports times pieces of a group that are looked at
MOST_CELLS = 4e6
#: A fit is near enough to the maximum if what the likelihood depends on is
#: known to this share
_NEAR = 1e-4
#: The tolerance of the linear programs (the least that HiGHS takes)
_LP = {
    "primal_feasibility_tolerance": 1e-10,
    "dual_feasibility_tolerance": 1e-10,
}


class NoRange(ValueError):
    """The range of the best curves is not known; the message says why."""


class Ends(NamedTuple):
    """The range of the survival after each piece."""

    lower: _Array
    upper: _Array
    #: How far beyond the two a best curve can be, by the dual programs (nan
    #: where that was not worked out)
    within: _Array
    #: Whether a best curve is at the end, or they only come near to it
    lower_reached: npt.NDArray[np.bool_]
    upper_reached: npt.NDArray[np.bool_]


class _Off(NamedTuple):
    """Theorem 45, at a fit: how far what the likelihood depends on can be
    from that of a best curve."""

    #: The sums of the steps over the supports
    sums: _Array
    #: The sum of the steps with the numbers ``c``
    total: float
    #: The most that each step of a best curve can be (infinite where nothing
    #: speaks of it)
    most: _Array
    #: The same for a step above what it is at the fit, by its slope alone
    rise: _Array


def _how_far_off(
    lo: _Array, hi: _Array, n: _Array, c: _Array, u: _Array
) -> "_Off | None":
    """:class:`_Off` at the steps ``u``, for the supports ``[lo, hi]`` with
    the counts ``n``; ``None`` where the fit is not near enough to tell."""
    runs, at = Runs(lo, hi, len(u)), np.arange(len(u))
    s = runs.sums(u)
    if not np.all(s > 0) or np.any((runs.cover(n) > 0) & ~(c > 0)):
        return None
    with np.errstate(all="ignore"):
        pull = runs.cover(n / np.expm1(s))
    slope = pull - c
    slip = 64.0 * _EPS * (pull + c)
    M = ((lo[:, None] <= at) & (at <= hi[:, None])).astype(float)
    bend = np.sqrt(n) / (2.0 * np.sinh(s / 2.0))
    units = max(float(c.max(initial=0.0)), 1.0)
    scale = np.append(bend, 1.0 / np.sqrt(units))
    scaled = scale[:, None] * np.vstack([M, c])
    # (the slope of a step that nothing speaks of is 0 as it is)
    on = ((u > 0) | (slope > -1e-9 * units)) & (c > 0)
    e, moved = np.zeros(len(s) + 1), np.zeros(len(u))
    while on.any():
        # The multipliers that make every slope ``on`` 0 differ from the
        # fit's by no more than ``e``
        size = finite_svd(scaled[:, on], compute_uv=False)
        size = size[size > 1e-9 * size.max(initial=0.0)]
        if not len(size):
            return None
        wrong = float(np.linalg.norm(np.abs(slope[on]) + slip[on]))
        e = scale * (1.0 + 1e-9) * wrong / float(size.min())
        moved = np.abs(M).T @ e[:-1] + c * e[-1]
        more = ~on & (c > 0) & (slope + slip + moved > 0)
        if not more.any():
            break
        on = on | more
    if not e[-1] < 0.5:
        return None
    off = np.zeros(len(s))
    for _ in range(60):
        h = np.sqrt(n) / (2.0 * np.sinh((s + off) / 2.0))
        low = s - off
        if not np.all(low > 0):
            return None
        each = (n / np.expm1(low) + e[:-1]) / (1.0 - e[-1])
        new = float(np.linalg.norm((e[:-1] + e[-1] * each) / h)) / h
        if np.all((new < off) | (new == 0.0)):
            break
        off = 1.01 * np.maximum(new, off)
    else:
        return None
    if not np.all(off <= _NEAR * s):
        return None
    total = float(each @ off)
    gain = float(e[:-1] @ off) + float(e[-1]) * total
    with np.errstate(all="ignore"):
        most = np.where(c > 0, (c @ u + total) / c, np.inf)
        down = -(slope + slip + moved)
        rise = np.where(~on & (down > 0), gain / down, np.inf)
    for i in range(len(s)):
        part = slice(lo[i], hi[i] + 1)
        most[part] = np.minimum(most[part], s[i] + off[i])
    most = most * (1.0 + 64.0 * _EPS)
    return _Off(off, total, most, np.minimum(most, rise))


class Steps:
    """The best curves of rows whose windows all run to the last piece, as the
    steps ``u`` of the cumulative hazard in the pieces before the ``last``:
    all ``u >= 0`` with ``M u = b`` (Theorem 44).

    Examples
    --------
    One unit found failed by the end of the second piece, one last seen
    running at the end of the first, and one first watched there and still
    running at the end of the second. The survival at the end of the first is
    free from a half to 1:

    >>> import numpy as np
    >>> from surpyval.univariate.nonparametric._best_range import Steps
    >>> from surpyval.univariate.nonparametric._npmle_proof import Rows
    >>> lo, hi = np.array([0, 1, 2]), np.array([1, 2, 2])
    >>> wl, wh = np.array([0, 0, 1]), np.array([2, 2, 2])
    >>> rows = Rows(lo, hi, wl, wh, np.ones(3), 3)
    >>> steps = Steps(rows, np.array([0.25, 0.25, 0.5]))
    >>> low, high, within = steps.ranges()
    >>> np.exp(-high).round(4).tolist(), np.exp(-low).round(4).tolist()
    ([1.0, 0.5, 0.5], [1.0, 1.0, 0.5])
    """

    def __init__(self, rows: Rows, p: _Array) -> None:
        rows = distinct(rows)
        self.last = last = int(rows.lo.max())
        ended = rows.hi < last
        self.c = Runs(rows.wl, rows.lo - 1, rows.K).cover(rows.n)[:last]
        self.lo, self.hi = rows.lo[ended], rows.hi[ended]
        self.n = rows.n[ended]
        if float(len(self.n) + 1) * last > MOST_CELLS:
            raise NoRange(
                "the sample has too many different ages for the search: ages "
                "on a coarser grid make them fewer"
            )
        p = np.maximum(p, 1e-9 * p.sum() / rows.K)
        with np.errstate(all="ignore"):
            p = _polish_few(rows, p)
            after = np.cumsum(p[::-1])[::-1]
            self.u = np.log(after[:last] / after[1 : last + 1])
            self.u = np.maximum(self._level(self.u), 0.0)
        found = None
        if np.all(np.isfinite(self.u)):
            found = _how_far_off(self.lo, self.hi, self.n, self.c, self.u)
        if found is None:
            raise NoRange(
                "there is a best curve, but the search for it did not come "
                "near enough to work out what the others share with it"
            )
        self.most, self.rise = found.most, found.rise
        # (the last row in the size of the others)
        self.size = float(self.c.max(initial=0.0)) or 1.0
        at = np.arange(last)
        supports = (self.lo[:, None] <= at) & (at <= self.hi[:, None])
        self.M = np.vstack([supports.astype(float), self.c / self.size])
        self.b = self.M @ self.u
        self.off = np.append(found.sums, found.total / self.size)
        #: The steps that nothing in the data speaks of: free from 0 on
        self.free = ~np.isfinite(self.most)

    def _level(self, u: _Array) -> _Array:
        """``u`` with its slopes brought to 0 as near as rounding lets them,
        by Newton's method on the steps above 0."""
        runs = Runs(self.lo, self.hi, self.last)

        def slope(v: _Array) -> _Array:
            return runs.cover(self.n / np.expm1(runs.sums(v))) - self.c

        if not len(self.n):
            # (every failure would only cost)
            return np.where(self.c > 0, 0.0, u)
        on = np.flatnonzero(u > 1e-7 * np.max(u, initial=0.0))
        if not len(on):
            return u
        at = np.arange(self.last)
        S = ((self.lo[:, None] <= at) & (at <= self.hi[:, None]))[:, on]
        best = u.copy()
        best[np.setdiff1d(at, on)] = 0.0
        short = float(np.abs(slope(best)[on]).max())
        if not np.isfinite(short):
            return u
        for _ in range(5):
            s = runs.sums(best)
            root = np.sqrt(self.n) / (2.0 * np.sinh(s / 2.0))
            A = root[:, None] * S
            step = finite_lstsq(A.T @ A, slope(best)[on], rcond=1e-12)[0]
            new = best.copy()
            new[on] = new[on] + step
            there = float(np.abs(slope(new)[on]).max())
            if np.any(new[on] < 0) or not there < short:
                break
            best, short = new, there
        # (a step that was left out can be wanted after all)
        return best if slope(best).max() <= max(slope(u).max(), short) else u

    def furthest(self, goal: _Array) -> "tuple[float, float, _Array]":
        """The highest ``goal @ u`` among the best curves: that of a curve, a
        number that it is above for none, and the curve (Theorem 44 (c))."""
        from scipy.optimize import linprog

        if np.any(goal[self.free] > 0):
            u = np.where(self.free & (goal > 0), np.inf, self.u)
            return np.inf, np.inf, u
        found = linprog(
            -goal,
            A_eq=self.M,
            b_eq=self.b,
            bounds=(0, None),
            method="highs",
            options=_LP,
        )
        if found.status != 0:
            raise NoRange(
                "the linear program for the range of the best curves was not "
                f"solved ({found.message})"
            )
        u = np.maximum(found.x, 0.0)
        y = -found.eqlin.marginals
        return float(goal @ u), self.beyond(goal, y), u

    def beyond(self, goal: _Array, y: _Array) -> float:
        """A number that ``goal @ u`` is above for no best curve, by any
        multipliers ``y``: weak duality, with the rounding counted."""
        left = goal - self.M.T @ y
        size = np.abs(goal) + np.abs(self.M).T @ np.abs(y)
        left = np.maximum(left + 32.0 * _EPS * size, 0.0)
        bound = float(self.b @ y) + float(self.off @ np.abs(y))
        bound += float(left[~self.free] @ self.most[~self.free])
        return bound + 64.0 * _EPS * float(self.b @ np.abs(y))

    def _ties(self) -> "tuple[_Array, _Array]":
        """How much further than at the fit the cumulative hazard can rise
        from one end of the pieces to another, by what ties them along a way
        through the supports and the single steps: the graph, up to the ends
        and back from them."""
        from scipy.sparse import csr_matrix

        k = np.arange(self.last)
        rise = np.maximum(self.rise - self.u, 0.0) + 4.0 * _EPS * self.u
        ends = self.last + 1
        graph = np.full((ends, ends), np.inf)
        graph[k, k + 1] = rise
        graph[k + 1, k] = self.u
        each = self.off[:-1]
        for a, b, off in zip(self.lo, self.hi + 1, each):
            graph[a, b] = min(graph[a, b], off)
            graph[b, a] = min(graph[b, a], off)
        some = np.isfinite(graph)
        a, b = np.nonzero(some)
        # (a weight of 0 would be no arrow)
        weight = np.maximum(graph[a, b], 1e-300)
        forth = csr_matrix((weight, (a, b)), shape=(ends, ends))
        return forth, forth.T.tocsr()

    def ranges(self) -> "tuple[_Array, _Array, _Array]":
        """The lowest and the highest cumulative hazard at each end of the
        pieces, ``0`` to ``last``, and how far beyond a best curve can be.
        The steps that are free are not in the last."""
        from scipy.sparse.csgraph import dijkstra

        H = np.append(0.0, np.cumsum(self.u))
        low, high, within = H.copy(), H.copy(), np.zeros(len(H))
        self.curves: dict[int, tuple[_Array, _Array]] = {}
        #: For each end, the one whose programs speak for it
        self.by = np.full(len(H), -1)
        if not self.last:
            return low, high, within
        forth, back = self._ties()

        def apart(k: int) -> _Array:
            return np.maximum(
                dijkstra(forth, indices=k), dijkstra(back, indices=k)
            )

        tied = apart(0)
        left = tied > _TIED
        within[~left] = tied[~left]
        for k in range(1, len(H)):
            if not left[k]:
                continue
            goal = (np.arange(self.last) < k).astype(float)
            top, above, u = self.furthest(goal)
            low_, below, v = self.furthest(-goal)
            self.curves[k] = (v, u)
            beyond = max(above - top if top < np.inf else 0.0, below - low_)
            near = apart(k)
            same = left & (near <= _TIED)
            same[k] = True
            by = H - H[k]
            low[same] = -low_ + by[same]
            high[same] = top + by[same]
            within[same] = (
                max(beyond, 0.0)
                + np.where(np.arange(len(H)) == k, 0.0, near)[same]
            )
            self.by[same] = k
            left &= ~same
        return np.maximum(low, 0.0), high, within


class _Group(NamedTuple):
    """Pieces that the windows join, or one that no window holds."""

    #: The first of the (reduced) pieces in each of its own pieces
    starts: _Array
    #: Its rows on its own pieces; ``None`` for a piece that no window holds
    rows: "Rows | None"
    #: ``"free"``, ``"left"``, ``"right"`` or ``"exact"``
    kind: str


class _Split(NamedTuple):
    #: The pieces given that are left, and which rows say something
    pieces: _Array
    tells: npt.NDArray[np.bool_]
    groups: "list[_Group]"


def _split(rows: Rows) -> _Split:
    """Theorem 46: the ``rows``, with what decides nothing left out, in groups
    that no window joins."""
    pieces = np.flatnonzero(Runs(rows.lo, rows.hi, rows.K).cover(rows.n) > 0)
    rows = rows.among(np.isin(np.arange(rows.K), pieces))
    while True:
        if np.any(rows.lo > rows.hi):
            raise NoRange(
                "some units are known to have failed in a range in which "
                "the best curve of the others has no failures"
            )
        tells = (rows.lo > rows.wl) | (rows.hi < rows.wh)
        some = rows.take(tells)
        seen = Runs(some.wl, some.wh, rows.K).cover(some.n) > 0
        held = Runs(some.lo, some.hi, rows.K).cover(some.n) > 0
        keep = held | ~seen
        if keep.all():
            break
        pieces, rows = pieces[keep], rows.among(keep)
    groups: list[tuple[int, _Group]] = []
    # Pieces that no window holds, those that the same rows hold as one
    new = np.ones(rows.K + 1, dtype=bool)
    free = np.flatnonzero(~seen)
    if len(free):
        new[:] = False
        for at in (rows.lo, rows.hi + 1):
            new[at] = True
        for k in free:
            if k == 0 or seen[k - 1] or new[k]:
                at = np.array([k])
                groups.append((int(k), _Group(at, None, "free")))
    if len(some.lo):
        b = blocks(some)
        for g, (first, end) in enumerate(zip(b.start, b.end)):
            own = some.take(b.of == g).between(
                int(first), int(end - first + 1)
            )
            cut = np.zeros(own.K + 1, dtype=bool)
            cut[0] = True
            for at in (own.lo, own.hi + 1, own.wl, own.wh + 1):
                cut[at] = True
            starts = np.flatnonzero(cut[: own.K])
            own = distinct(own.among(cut[: own.K]))
            kind = "left" if b.left[g] else "right" if b.right[g] else ""
            kind = kind or ("exact" if b.exact[g] else "")
            if not kind:
                raise NoRange(
                    "some units could not have been seen before one age nor "
                    "after another, and others beside them are known by a "
                    "range or were last seen running. For such data only "
                    "some of the best curves are known, and not how far all "
                    "of them reach"
                )
            groups.append((int(first), _Group(first + starts, own, kind)))
    groups.sort(key=lambda one: one[0])
    return _Split(pieces, tells, [group for _, group in groups])


def mirrored(rows: Rows) -> Rows:
    """The ``rows`` read from the last piece to the first."""
    lo, hi, wl, wh, n, K = rows
    back = K - 1
    return Rows(back - hi, back - lo, back - wh, back - wl, n, K)


class BestCurves:
    """All the most likely curves of truncated ``rows``, near one of which the
    masses ``p`` on the pieces are, for data that have one.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.nonparametric._best_range import BestCurves
    >>> from surpyval.univariate.nonparametric._npmle_proof import Rows
    >>> lo, hi = np.array([1, 0]), np.array([2, 0])
    >>> wl, wh = np.array([1, 0]), np.array([2, 0])
    >>> rows = Rows(lo, hi, wl, wh, np.array([3.0, 4.0]), 3)
    >>> ends = BestCurves(rows, np.ones(3) / 3).ends
    >>> ends.lower.tolist(), ends.upper.tolist()
    ([0.0, 0.0, 0.0], [1.0, 1.0, 0.0])
    """

    def __init__(self, rows: Rows, p: _Array) -> None:
        p = np.asarray(p, dtype=float)
        self.rows = rows = rows.take(rows.n > 0)
        self.split = _split(rows)
        self.own: list[tuple[_Array, _Array, _Array]] = []
        self.steps: "list[Steps | None]" = []
        #: The masses of one best curve in each group, of sum 1
        self.one: list[_Array] = []
        for group in self.split.groups:
            self._work_out(group, p)
        self.ends = self._ends()

    def _work_out(self, group: _Group, p: _Array) -> None:
        """The lowest and the highest survival at each end of the pieces of a
        ``group``, of those that fail in it, and how far beyond."""
        steps = None
        if group.rows is None:
            low = high = np.array([1.0, 0.0])
            within, one = np.zeros(2), np.ones(1)
        else:
            rows = group.rows
            mass = self._masses(group, p)
            if group.kind == "exact":
                one = np.maximum(prove(*rows[:5], mass).p, 0.0)
                one = one / one.sum()
                low = high = np.append(
                    1.0 - np.append(0, np.cumsum(one))[:-1], 0
                )
                within = np.full(rows.K + 1, np.nan)
                within[[0, -1]] = 0.0
            else:
                back = group.kind == "right"
                if back:
                    rows, mass = mirrored(rows), mass[::-1]
                steps = Steps(rows, mass)
                less, more, off = steps.ranges()
                low, high = np.zeros((2, rows.K + 1))
                within = np.zeros(rows.K + 1)
                k = np.arange(steps.last + 1)
                low[k], high[k] = np.exp(-more), np.exp(-less)
                # (the slope of exp(-H) is at most exp(-H) itself)
                within[k] = -np.expm1(-off) * low[k]
                within[k] = np.maximum(within[k], np.expm1(off) * high[k])
                one = self._of_steps(steps.u, rows.K)
                if back:
                    low, high = 1.0 - high[::-1], 1.0 - low[::-1]
                    within, one = within[::-1], one[::-1]
        self.own.append((low, high, within))
        self.steps.append(steps)
        self.one.append(one)

    def _masses(self, group: _Group, p: _Array) -> _Array:
        """Those of ``p`` in the pieces of a ``group``, each with some."""
        assert group.rows is not None
        runs = np.append(group.starts, 0)
        cuts = self.split.pieces
        out = np.empty(len(group.starts))
        for k, first in enumerate(group.starts):
            end = (
                runs[k + 1] if k + 1 < len(group.starts) else self._end(group)
            )
            out[k] = p[cuts[first:end]].sum()
        if not out.sum() > 0:
            out[:] = 1.0
        return np.maximum(out, 1e-9 * out.sum())

    def _end(self, group: _Group) -> int:
        """The first of the pieces that are left beyond the ``group``."""
        groups = self.split.groups
        at = next(k for k, one in enumerate(groups) if one is group)
        if at + 1 < len(groups):
            return int(groups[at + 1].starts[0])
        return len(self.split.pieces)

    @staticmethod
    def _of_steps(u: _Array, K: int) -> _Array:
        """The masses on ``K`` pieces of a curve with the steps ``u`` of the
        cumulative hazard, which ends in the next."""
        S = np.exp(-np.append(0.0, np.cumsum(u)))
        out = np.zeros(K)
        out[: len(S)] = S - np.append(S[1:], 0.0)
        return out

    def _ends(self) -> Ends:
        """:class:`Ends` over the pieces given (Theorem 46 (c))."""
        K, groups = self.rows.K, self.split.groups
        lower, upper = np.ones(K), np.ones(K)
        within = np.zeros(K)
        at_low = np.ones(K, dtype=bool)
        at_high = np.ones(K, dtype=bool)
        #: For each piece given, the group and the end that its own end is
        self.at: "list[tuple[int, int] | None]" = [None] * K
        for g, group in enumerate(groups):
            low, high, off = self.own[g]
            before, after = g > 0, g + 1 < len(groups)
            stops = np.append(group.starts[1:], self._end(group))
            for k, stop in enumerate(stops, 1):
                # The failures of a piece are counted at its end, and the
                # curve is level from there to the end of the next
                first = self.split.pieces[stop - 1]
                lower[first:] = 0.0 if before else low[k]
                upper[first:] = 1.0 if after else high[k]
                within[first:] = 0.0 if before and after else off[k]
                self.at[first] = (g, k)
                at_low[first:] = self._is_reached(g, k, False)
                at_high[first:] = self._is_reached(g, k, True)
        return Ends(lower, upper, within, at_low, at_high)

    def curve(self, piece: int, high: bool, near: float = 0.0) -> _Array:
        """The masses on the pieces given of a best curve whose survival after
        ``piece`` is the highest or the lowest. Where none is at that end, the
        groups whose share would have to be 0 have ``near`` of it."""
        K, groups = self.rows.K, self.split.groups
        while piece >= 0 and self.at[piece] is None:
            piece -= 1
        own = [one.copy() for one in self.one]
        share = np.ones(len(groups))
        if piece >= 0:
            found = self.at[piece]
            assert found is not None
            g, k = found
            own[g] = self._own_curve(g, k, high, near)
            others = np.arange(len(groups))
            favoured = others > g if high else others < g
            if favoured.any():
                share = np.where(favoured, 1.0, near)
            else:
                share = np.where(others == g, 1.0, near)
        share = share / share.sum()
        out = np.zeros(K)
        for g, group in enumerate(groups):
            # (all of a piece's mass in the last of those it is made of)
            stops = np.append(group.starts[1:], self._end(group))
            out[self.split.pieces[stops - 1]] = share[g] * own[g]
        return out

    def _own_curve(self, g: int, k: int, high: bool, near: float) -> _Array:
        """The masses of a best curve in group ``g`` whose survival at the end
        ``k`` of its pieces is the highest or the lowest."""
        steps, K = self.steps[g], len(self.groups_starts(g))
        if steps is None:
            return self.one[g]
        back = self.split.groups[g].kind == "right"
        if back:
            # (the survival is what has not failed: in the mirror, what has)
            k, high = K - k, not high
        u = steps.u
        if k <= steps.last and steps.by[k] >= 0:
            least, most = steps.curves[int(steps.by[k])]
            u = least if high else most
        if near > 0:
            u = np.where(np.isfinite(u), u, -np.log(near))
        one = self._of_steps(u, K)
        return one[::-1] if back else one

    def groups_starts(self, g: int) -> _Array:
        """The pieces of group ``g``."""
        return self.split.groups[g].starts

    def _is_reached(self, g: int, k: int, high: bool) -> bool:
        """Whether a best curve is at the end, which takes some mass in every
        row's window and, for one that says something, in its support."""
        found = self.split.pieces[
            np.append(
                self.groups_starts(g)[1:], self._end(self.split.groups[g])
            )[k - 1]
            - 1
        ]
        with np.errstate(all="ignore"):
            q = np.nan_to_num(self.curve(int(found), high))
        rows = self.rows
        return bool(np.all(Runs(rows.lo, rows.hi, rows.K).sums(q) > 0))

    @property
    def many(self) -> bool:
        """Whether some best curve is another than the rest, by more than
        rounding."""
        return bool(np.max(self.ends.upper - self.ends.lower) > 1e-6)
