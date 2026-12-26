r"""How high can the likelihood be, for censored rows in windows closed on both
sides?

The one kind of data for which no ceiling is worked out at every fit
(``_npmle_proof``): there can be more than one peak. For a few different
windows a slower search settles it, asked for by ``model.maximum_check()``. The
statements and their proofs are Theorems 29 to 31 of
``docs/proofs/nonparametric.rst``.

The likelihood is :math:`\ell(p) = \sum_i n_i \log p(S_i) - \sum_j N_j \log
p(V_j)`, with :math:`V_1, \dots, V_d` the windows that are not the whole and
:math:`N_j` their counts. Only the second sum is not concave, and it depends on
:math:`d` numbers. So the space of those is cut into boxes. In a box
:math:`-\log p(V_j)` is at most the chord of the function over it, and the
concave rest has a ceiling in closed form for any multipliers. A linear program
finds good ones; nothing rests on its being exact. A box in which some
:math:`p(V_j)` can be 0 is bounded too, by letting the rows of that window go:
they have at most their own best, as if they were not truncated. A box is done
with when its ceiling is as low as the fit, or when :math:`\ell` is shown to be
concave in it. Else it is cut in two.
"""

import heapq
from functools import cached_property
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.optimize import linprog

from surpyval.utils.linalg import finite_svd
from surpyval.utils.maximum_proof import PROVEN_WITHIN

from ._npmle_proof import Rows

_EPS = float(np.finfo(float).eps)

#: The most windows that are tried
MOST_WINDOWS = 6
#: The most work, counted and not timed, so that the answer is the same on any
#: computer: the numbers other than 0 in the linear programs, and 2,000 for
#: each program; and as much for the steps of the EMs as takes the same time.
#: (Some 600,000 a second, so about half a minute.)
MOST_WORK = 20_000_000
#: Where the tangents about the fit are, as logs of a support's chance there
_NEAR = (0.0, 0.1, -0.1, 0.5, -0.5, -2.0)
#: How far above the best known a box may be left
_LEFT = 0.5 * PROVEN_WITHIN


class Ceiling(NamedTuple):
    """What the search found."""

    #: No masses are more likely than this; ``None`` where not shown
    top: "float | None"
    #: Whether some masses are the best is shown
    exists: bool
    #: The best masses that were met
    p: npt.NDArray
    #: The boxes that were looked at
    boxes: int
    #: Why ``top`` is not shown: more ``"windows"`` than are tried, a sample
    #: of a ``"size"`` that would take too much work, the ``"limit"`` of it
    #: reached, or a box where a window is all but ``"empty"``, whose ceiling
    #: stays too high; ``""`` where it is
    stopped: str = ""
    #: The different windows
    windows: int = 0
    #: Whether ``p`` is on the same slope as the masses given: the EM goes from
    #: them there, or the likelihood never falls on the straight line between
    short: bool = True
    #: The work done
    work: float = 0.0


def _held(lo: npt.NDArray, hi: npt.NDArray, K: int) -> npt.NDArray:
    k = np.arange(K)
    return ((lo[:, None] <= k) & (k <= hi[:, None])).astype(float)


def _highest(f: npt.NDArray, A: npt.NDArray, b: npt.NDArray) -> float:
    """At least the most of ``f p`` over the masses ``p`` (sum 1) with ``A p
    <= b``: for any ``y >= 0`` it is at most ``y b + max(f - y A)``."""
    plain = float(f.max())
    found = linprog(-f, A_ub=A, b_ub=b, A_eq=np.ones((1, len(f))), b_eq=[1.0])
    if found.status != 0:
        return plain
    y = np.maximum(-found.ineqlin.marginals, 0.0)
    most = float(y @ b + np.max(f - y @ A))
    size = float(y @ np.abs(b) + np.max(np.abs(f) + y @ np.abs(A)))
    return min(plain, most + (len(b) + 64.0) * _EPS * size)


class Windows:
    """The likelihood of the ``rows`` of one block, and its ceilings."""

    def __init__(self, rows: Rows) -> None:
        K = rows.K
        runs, at = np.unique(
            np.column_stack([rows.lo, rows.hi]), axis=0, return_inverse=True
        )
        of = np.ravel(at)
        self.S = _held(runs[:, 0], runs[:, 1], K)
        self.n = np.bincount(of, rows.n)
        runs, at = np.unique(
            np.column_stack([rows.wl, rows.wh]), axis=0, return_inverse=True
        )
        part = (runs[:, 0] > 0) | (runs[:, 1] < K - 1)
        which = np.ravel(at)
        self.V = _held(runs[part, 0], runs[part, 1], K)
        #: The counts of each window's rows, by support
        self.own = np.array(
            [
                np.bincount(of, rows.n * (which == j), len(self.n))
                for j in np.flatnonzero(part)
            ]
        ).reshape(-1, len(self.n))
        self.N = self.own.sum(axis=1)
        self.K, self.units = K, float(rows.n.sum())
        #: The work done so far, and the most of it
        self.work, self.most_work = 0.0, float(MOST_WORK)

    @cached_property
    def alone(self) -> npt.NDArray:
        """The most that each window's rows can add, whatever the masses
        (not worked out before it is asked for: there can be a window for
        each unit, and then nothing needs it)."""
        return np.array([self._alone(c, v) for c, v in zip(self.own, self.V)])

    @property
    def spent(self) -> bool:
        return self.work > self.most_work

    def _step(self, size: int) -> float:
        """The work of a step of an EM with matrices of ``size`` numbers."""
        return 6.0 + size / 2000.0

    def _alone(
        self, c: npt.NDArray, v: npt.NDArray, steps: int = 2000
    ) -> float:
        """At least the most of ``sum c log(p(S) / p(V))``: the ceiling of
        masses that are not truncated (Theorem 3), after ``steps`` of the EM
        (it is true after any number)."""
        some = c > 0
        c, S, units = c[some], self.S[some], float(c.sum())
        p = v / v.sum()
        self.work += steps * self._step(S.size)
        for _ in range(steps):
            slope = (c / (S @ p)) @ S
            p = p * slope / units
            p /= p.sum()
        chance = S @ p
        slope = (c / chance) @ S
        most = float(c @ np.log(chance)) + max(float(slope.max()) - units, 0)
        rounding = c @ (1.0 + np.abs(np.log(chance))) + float(slope.max())
        return min(most + (self.K + 64.0) * _EPS * float(rounding), 0.0)

    def value(self, p: npt.NDArray) -> float:
        """The log-likelihood of the masses ``p``."""
        p = p / p.sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            found = self.n @ np.log(self.S @ p) - self.N @ np.log(self.V @ p)
        return float(found) if np.isfinite(found) else -np.inf

    def slopes(self, p: npt.NDArray) -> npt.NDArray:
        """The ``D_k`` of the page, for ``p`` with the sum 1."""
        return (
            (self.n / (self.S @ p)) @ self.S
            - (self.N / (self.V @ p)) @ self.V
            - (self.units - self.N.sum())
        )

    def climb(self, p: npt.NDArray, steps: int) -> npt.NDArray:
        """``p`` after ``steps`` of the EM, or once it is level; fewer
        ``steps`` where they would take a quarter of the most work."""
        p = np.maximum(p, 1e-12)
        p = p / p.sum()
        each = self._step(self.S.size + self.V.size)
        for step in range(min(steps, int(0.25 * self.most_work / each))):
            self.work += each
            D = self.slopes(p)
            M = (
                self.units
                - self.N.sum()
                + float(np.sum(self.N / (self.V @ p)))
            )
            if not np.all(np.isfinite(D)):
                break
            if step % 50 == 0 and D.max() < 0.02 * PROVEN_WITHIN:
                break
            p = np.maximum(p * (1.0 + D / M), 1e-300)
            p = p / p.sum()
        return p

    def for_one_box(self) -> float:
        """About the least work that :func:`_about` needs."""
        aims = len(self.S) + self.K
        return aims * (len(_NEAR) * (self.S.sum() + len(self.S)) + 2000.0)

    def settled(self, p: npt.NDArray) -> npt.NDArray:
        """``p`` with nothing on the pieces that it leaves."""
        less = np.where((p < 1e-9) & (self.slopes(p) < 0), 0.0, p)
        less = less / less.sum()
        return less if self.value(less) >= self.value(p) - 1e-9 else p

    def smallest(self, floor: float) -> npt.NDArray:
        """The least mass that each window can have, for masses with a
        log-likelihood of ``floor`` or more: of what the rows with a support
        in a window can lose, no more than what is left of their most."""
        rows, right = [], []
        spare = float(self.alone.sum()) - floor
        for j, (c, v) in enumerate(zip(self.own, self.V)):
            for i in np.flatnonzero(c > 0):
                rest = c.copy()
                rest[i] = 0.0
                other = self._alone(rest, v, 100) if rest.any() else 0.0
                # c_i log(p(S_i) / p(V_j)) >= floor - all the others
                least = (-spare + self.alone[j] - other) / c[i]
                rows.append(np.exp(min(least, 0.0)) * v - self.S[i])
                right.append(0.0)
        A, b = np.array(rows), np.array(right)
        whole = self.n - self.own.sum(axis=0)
        most = float(self.alone.sum())
        for i in np.flatnonzero(whole > 0):
            rows.append(-self.S[i])
            right.append(-np.exp((floor - most) / whole[i]))
        A, b = np.array(rows), np.array(right)
        out = [-_highest(-v, A, b) for v in self.V]
        return np.maximum(np.array(out) * (1.0 - 1e-9) - 1e-15, 0.0)

    def _rows(
        self,
        tangents: "list[npt.NDArray]",
        sides: npt.NDArray,
        slack: "npt.NDArray | None" = None,
        last: "npt.NDArray | None" = None,
    ) -> Any:
        """The rows of a program in the masses, the logs of the supports'
        chances and, with ``slack``, one number more: the ``tangents`` above
        the logs, the ``sides`` of the box, and ``last``."""
        m, more = len(self.n), 0 if slack is None else 1
        S, one = sparse.csr_array(self.S), sparse.eye_array(m, format="csr")
        blocks = [
            sparse.hstack(
                [S * (-1.0 / s)[:, None], one, sparse.csr_array((m, more))]
            )
            for s in tangents
        ]
        empty = np.zeros((len(sides), m))
        box = [sides, empty] + ([] if slack is None else [slack])
        blocks.append(sparse.csr_array(np.hstack(box)))
        if last is not None:
            blocks.append(sparse.csr_array(last))
        return sparse.vstack(blocks, format="csr")

    def _solved(self, aim: npt.NDArray, A: Any, right: npt.NDArray) -> Any:
        """The program that maximises ``aim`` over masses (and logs at most
        0, and what is left 0 or more) with ``A`` of them at most ``right``."""
        m, size = len(self.n), len(aim)
        self.work += int(A.nnz) + 2000
        return linprog(
            -aim,
            A_ub=A,
            b_ub=right,
            A_eq=np.r_[np.ones(self.K), np.zeros(size - self.K)][None],
            b_eq=[1.0],
            bounds=[(0, None)] * self.K
            + [(None, 0)] * m
            + [(0, None)] * (size - self.K - m),
        )

    def _smooth(
        self, n: npt.NDArray, push: npt.NDArray, p: npt.NDArray
    ) -> npt.NDArray:
        """Masses near the best of ``sum n log(S p) + push p``, by the EM
        from ``p``."""
        p = np.maximum(p, 1e-9)
        p = p / p.sum()
        # (a number added to every ``push`` changes nothing but the steps)
        push = push - push.min()
        self.work += 150 * self._step(self.S.size)
        for _ in range(150):
            slope = (n / np.maximum(self.S @ p, 1e-300)) @ self.S + push
            step = p * slope
            total = float(step.sum())
            if not total > 0:
                # (no row is left, and the pushes are all the same)
                break
            p = step / total
        return p

    def ceiling(
        self, l: npt.NDArray, u: npt.NDArray, p: npt.NDArray, floor: float
    ) -> "tuple[float, npt.NDArray]":
        """The most that the log-likelihood can be where the windows have
        masses from ``l`` to ``u`` (Theorem 29), and masses near which it may
        be; tangents at the masses ``p`` to begin with."""
        go = l <= 0
        low = np.where(go, 0.5 * u, l)
        b = np.where(go, 0.0, -np.log(u / low) / (u - low))
        a = np.where(go, 0.0, -np.log(low) - b * low)
        n = self.n - self.own[go].sum(axis=0)
        n = np.where(n > 1e-9 * self.n, n, 0.0)
        const = float(self.N @ a) + float(self.alone[go].sum())
        line = (self.N * b) @ self.V
        m, d = len(n), len(u)
        sides = np.vstack([self.V / u[:, None], -self.V[~go] / u[~go, None]])
        ends = np.concatenate([np.ones(d), -(l / u)[~go]])
        # (a box that no masses are in costs this much for each unit of it)
        price = 1e3 * self.units
        # (the solver's tolerances are absolute: the same for any counts)
        even = 30.0 / self.units
        # (and some for chances that are smaller, where the logarithm bends)
        first = np.maximum(self.S @ p, 1e-6)
        tangents = [first, *(np.full(m, np.exp(-2.0 * k)) for k in range(5))]
        best, where, near = np.inf, p, p
        still = 0
        for _ in range(40):
            right = np.concatenate(
                [np.log(s) - 1.0 for s in tangents] + [ends]
            )
            found = self._solved(
                np.concatenate([line, n, [-price]]) * even,
                self._rows(tangents, sides, -np.ones((len(ends), 1))),
                right,
            )
            if found.status != 0:
                break
            y = np.maximum(-found.ineqlin.marginals, 0.0) / even
            v = y[m * len(tangents) :]
            y = y[: m * len(tangents)].reshape(-1, m)
            total = y.sum(axis=0)
            share = np.where(
                total > 0, y / np.where(total > 0, total, 1), 1 / len(y)
            )
            mixed = 1.0 / np.sum(share / np.array(tangents), axis=0)
            at = np.maximum(found.x[: self.K], 0.0)
            # The masses that are the best for these sides, which the program
            # knows by its tangents alone: the next of those is there
            push = line - v @ sides
            smooth = self._smooth(n, push, 0.5 * (at + near))
            near = smooth
            before = best
            for s in (mixed, np.maximum(self.S @ smooth, 1e-12)):
                terms = n * (np.log(s) - 1.0)
                g = push + (n / s) @ self.S
                most = const + float(np.sum(terms)) + float(v @ ends) + g.max()
                size = (
                    float(self.N @ (np.abs(a) + np.abs(b) * u + 1.0))
                    + float(np.sum(n * (np.abs(np.log(s)) + 1.0)))
                    + float(v @ np.abs(ends))
                    + float(np.max((n / s) @ self.S + v @ np.abs(sides)))
                )
                most += (self.K + m + 64.0) * _EPS * size
                if most < best:
                    best, where = most, smooth
            still = 0 if before - best > 0.02 * (before - floor) else still + 1
            if best <= floor or still == 6:
                break
            low_ = float(line @ smooth) + float(n @ np.log(s))
            held = np.all(sides @ smooth <= ends + 1e-9)
            if held and best - const - low_ < max(
                0.1 * (best - floor), 0.2 * _LEFT
            ):
                break
            kept = [c for c, used in zip(tangents, y) if used.any()]
            tangents = [*kept, np.maximum(self.S @ at, 0.03 * mixed), s]
        return float(best), where

    def rise(
        self,
        l: npt.NDArray,
        u: npt.NDArray,
        p: npt.NDArray,
        floor: float,
    ) -> "float | None":
        """The most that the log-likelihood can be above that of the masses
        ``p``, in the box ``l`` to ``u`` (all above 0) that holds them, by
        the second order (Theorem 30); ``None`` where that does not tell.
        ``floor`` is at most the log-likelihood of ``p``."""
        D = self.slopes(p)
        off = (p <= 0) & (D < 0)
        b = -np.log(u / l) / (u - l)
        a = -np.log(l) - b * l
        line = (self.N * b) @ self.V
        const = float(self.N @ a)
        sides = np.vstack([self.V / u[:, None], -self.V / u[:, None]])
        ends = np.concatenate([np.ones(len(u)), -l / u])
        # (about p, on both sides of each support's chance there)
        near = np.maximum(self.S @ p, 1e-9)
        tangents = [near * np.exp(at) for at in _NEAR]
        # Among the masses in the box whose chance there can be as high: the
        # most that each support has, and each piece without mass
        spare = floor - const - 1e-12 * self.units * (1.0 + abs(floor))
        aims = np.vstack([self.S, np.eye(self.K)[off]])
        most = np.empty(len(aims))
        for i, aim in enumerate(aims):
            if self.spent:
                return None
            most[i] = self._most(aim, line, spare, sides, ends, tangents)
        m, e = most[: len(self.S)], most[len(self.S) :]
        if not (np.all(m > 0) and np.all(np.isfinite(most))):
            return None
        H = (self.V.T * (self.N / l**2)) @ self.V
        G = (self.S.T * (self.n / m**2)) @ self.S
        G[off, off] += 2.0 * -D[off] / np.maximum(e, 1e-6)
        # In the directions that change some support or window (in the others
        # both are 0), of sum 0
        M = np.vstack([self.S, self.V, np.eye(self.K)[off]])
        M = M - M.mean(axis=1, keepdims=True)
        _, size, across = finite_svd(M)
        across = across[: int(np.sum(size > 1e-9 * max(size[0], 1.0)))]
        if len(across):
            # (each in its own units, or the great hide the small)
            size = np.diag(across @ (H + G) @ across.T)
            if not (np.all(np.isfinite(size)) and np.all(size > 0)):
                return None
            unit = 1.0 / np.sqrt(size)
            Q = across @ (H - G) @ across.T * unit[:, None] * unit
            lost = _EPS * float(np.abs(H).max() + np.abs(G).max())
            many = self.K + len(self.S) + len(self.V)
            lost *= 8.0 * self.K**2 * many * float(unit.max()) ** 2
            if not np.linalg.eigvalsh(Q)[-1] < -1e-10 * self.K - lost:
                return None
        return max(float(D[~off].max()), 0.0)

    def _most(
        self,
        aim: npt.NDArray,
        line: npt.NDArray,
        spare: float,
        sides: npt.NDArray,
        ends: npt.NDArray,
        tangents: "list[npt.NDArray]",
    ) -> float:
        """At least the most of ``aim p``, over the masses in the box with
        ``line p + sum n log(S p) >= spare``, by tangents to the logs, at
        first the ``tangents``."""
        m, best = len(self.n), float(aim.max())
        tangents = list(tangents)
        for _ in range(6):
            T = len(tangents)
            right = np.concatenate(
                [np.log(s) - 1.0 for s in tangents]
                + [ends, [-spare / self.units]]
            )
            high_enough = -np.concatenate([line, self.n])[None] / self.units
            found = self._solved(
                np.concatenate([aim, np.zeros(m)]),
                self._rows(tangents, sides, last=high_enough),
                right,
            )
            if found.status != 0:
                break
            y = np.maximum(-found.ineqlin.marginals, 0.0)
            by = float(y[-1]) / self.units
            v, y = y[m * T : -1], y[: m * T].reshape(T, m)
            total = y.sum(axis=0)
            share = np.where(
                total > 0, y / np.where(total > 0, total, 1), 1.0 / T
            )
            s = 1.0 / np.sum(share / np.array(tangents), axis=0)
            n = by * self.n
            g = aim + by * line + (n / s) @ self.S - v @ sides
            terms = n * (np.log(s) - 1.0)
            high = float(terms.sum() + v @ ends - by * spare + g.max())
            size = float(
                np.sum(np.abs(terms))
                + v @ np.abs(ends)
                + by * abs(spare)
                + np.max(aim + by * np.abs(line) + (n / s) @ self.S)
                + np.max(v @ np.abs(sides))
            )
            high += (self.K + m + 64.0) * _EPS * size
            before, best = best, min(best, high)
            if best > 0.98 * before:
                break
            tangents = [
                *(c for c, used in zip(tangents, y) if used.any()),
                np.maximum(self.S @ found.x[: self.K], 0.03 * s),
                s,
            ]
        return best


class _About(NamedTuple):
    """A box about the best known in which nothing is higher than ``rise``."""

    l: npt.NDArray
    u: npt.NDArray
    rise: "float | None"


def _about(problem: Windows, p: npt.NDArray, floor: float) -> _About:
    """The largest box about the masses ``p`` that the second order settles,
    of some tried from large to small."""
    w = problem.V @ p
    # (an estimate: of the likelihood, and of the slopes)
    rounding = 1e3 * _EPS * problem.units * (1.0 + abs(floor) + 1.0 / w.min())
    for k in range(8):
        half = 0.5 * 0.4**k
        l, u = w * np.exp(-half), np.minimum(w * np.exp(half), 1.0)
        rise = problem.rise(l, u, p, floor)
        if rise is not None:
            return _About(l, u, floor + rise + rounding)
    return _About(w, w, None)


def window_ceiling(
    rows: Rows, p: npt.NDArray, most: "float | None" = None
) -> Ceiling:
    """The ceiling of the likelihood of the ``rows`` of one block, whose
    fitted masses are ``p`` (Theorem 31), with at most the work ``most``
    (:data:`MOST_WORK`).

    Examples
    --------
    19 units with two peaks (Theorem 16). The search begins at the lower:

    >>> import numpy as np
    >>> from surpyval.univariate.nonparametric._npmle_proof import Rows
    >>> from surpyval.univariate.nonparametric._window_ceiling import (
    ...     Windows, window_ceiling,
    ... )
    >>> rows = Rows(
    ...     np.array([3, 2, 1, 0]), np.array([3, 3, 2, 1]),
    ...     np.array([1, 1, 0, 0]), np.array([3, 3, 3, 2]),
    ...     np.array([6.0, 7, 4, 2]), 4,
    ... )
    >>> p = np.array([0.25, 0, 0.25, 0.5])
    >>> found = window_ceiling(rows, p)
    >>> found.exists, found.p.round(4)
    (True, array([0.    , 0.2222, 0.0278, 0.75  ]))
    >>> print(f"{Windows(rows).value(p):.4f} {found.top:.4f}")
    -9.3643 -9.2660
    """
    problem = Windows(rows)
    problem.most_work = most = MOST_WORK if most is None else most
    best = problem.settled(problem.climb(p, 20000))
    floor = climbed = problem.value(best)
    d = len(problem.N)
    if not np.isfinite(floor):
        return Ceiling(None, False, p, 0, "limit", d, True, problem.work)
    if d > MOST_WINDOWS:
        return Ceiling(None, False, best, 0, "windows", d, True, problem.work)
    if problem.for_one_box() > most:
        return Ceiling(None, False, best, 0, "size", d, True, problem.work)
    lowest = problem.smallest(floor)
    l, u = lowest, np.ones(d)
    boxes = [(-problem.ceiling(l, u, best, floor)[0], 0, l, u, best)]
    seen, about, stopped = 1, None, "limit"
    #: The highest ceiling of the boxes that are done with
    done = -np.inf
    while boxes:
        high, _, l, u, near = heapq.heappop(boxes)
        high = -high
        zero = bool(np.any(l <= 0))
        if high <= (floor if zero else floor + _LEFT):
            done = max(done, high)
            continue
        if problem.spent:
            boxes.append((-high, seen, l, u, near))
            break
        other = problem.climb(near, 100)
        if problem.value(other) > floor + 0.01 * PROVEN_WITHIN:
            other = problem.settled(problem.climb(other, 20000))
            if problem.value(other) > floor:
                best, floor, about = other, problem.value(other), None
        if about is None:
            about = _about(problem, best, floor)
        inner, outer = np.maximum(l, about.l), np.minimum(u, about.u)
        if about.rise is not None and np.all(inner < outer):
            # A box that meets the one about the best known is cut at its
            # sides, till it is inside
            sides = [
                (j, at)
                for j in range(d)
                for at in (about.l[j], about.u[j])
                if l[j] < at < u[j]
            ]
            if not sides:
                done = max(done, about.rise)
                continue
            j, cut = max(sides, key=lambda side: problem.N[side[0]])
        else:
            wide = np.log(u / np.where(l > 0, l, u / 20.0))
            j = int(np.argmax(problem.N * wide**2))
            cut = float(np.sqrt(l[j] * u[j]) if l[j] > 0 else 0.25 * u[j])
        if u[j] < 1e-12 or not l[j] < cut < u[j]:
            boxes.append((-high, seen, l, u, near))
            stopped = "empty"
            break
        for a, b in ((l[j], cut), (cut, u[j])):
            l2, u2 = l.copy(), u.copy()
            l2[j], u2[j] = a, b
            high2, near2 = problem.ceiling(l2, u2, best, floor)
            seen += 1
            heapq.heappush(boxes, (-min(high2, high), seen, l2, u2, near2))
    left = [-box[0] for box in boxes]
    top = max([done, floor, *left])
    exists = all(-box[0] <= floor or not np.any(box[2] <= 0) for box in boxes)
    found = top <= floor + PROVEN_WITHIN
    return Ceiling(
        top if found else None,
        exists,
        best,
        seen,
        "" if found else stopped,
        d,
        climbed >= floor - 1e-7 or not _falls(problem, p, best),
        problem.work,
    )


def _falls(problem: Windows, p: npt.NDArray, best: npt.NDArray) -> bool:
    """Whether the likelihood falls below that of ``p`` on the straight line
    to ``best``, as it must where ``p`` is at a peak of its own."""
    p, start = p / p.sum(), problem.value(p)
    parts = np.concatenate([0.5 ** np.arange(7, 20), np.arange(1, 100) / 100])
    least = min(problem.value(p + part * (best - p)) for part in parts)
    return least < start - 1e-9 * (1.0 + abs(start))
