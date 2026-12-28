"""Which groups' hazards can grow without bound in a gamma frailty model of
competing risks whose groups were entered late.

A group divided by its survival to entry has a likelihood that tends to a
limit, not to 0, as its hazards grow without bound: ``(1 + theta A)^{1/theta}``
grows as fast as the rest falls. With a covariate that is the same for all of
a group, the hazards of some groups can grow so while the others keep theirs,
a coefficient and the baselines' scales growing together, and each such set of
groups has a limit of its own.

Say that the log hazard of cause ``k`` grows as ``s (a_k + d_k'Z)``, ``s``
without bound, and let ``G_j`` be the fastest growth in group ``j``. The
likelihood falls to 0 unless every failure of the group has that growth, and
with ``G_j > 0`` unless a row that entered late has it too, of some cause;
with ``G_j < 0`` its failures have no hazard. So the ways are the solutions
of linear equations and inequalities in ``a``, ``d`` and ``G``, a cone.

A way is a sum of ways that each have a smallest set of growing groups, and
its limit is one of theirs, taken further: the lowest limits, and every
covariate at which a hazard can grow, are theirs. They are all found by
holding groups: any other smallest set leaves out one of the groups of the one
that was found.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import linprog

#: What counts as no growth, beside a growth of 1
_NONE = 1e-7

#: The most linear programs, of some 3 ms each
_MOST = 2000


class Growth(NamedTuple):
    """A way for the hazards to grow: each cause's rate at covariates of 0,
    ``level``, and by each covariate, ``slope`` (one row per cause)."""

    level: npt.NDArray
    slope: npt.NDArray

    def at(self, rows: npt.NDArray) -> npt.NDArray:
        """The rate of each cause (rows) at each of the covariate ``rows``
        (columns)."""
        return self.level[:, None] + self.slope @ rows.T


class _Cone:
    """The equations and inequalities above in ``(a_1, d_1, a_2, ..., G)``,
    ``G`` with one entry for the groups that ask the same."""

    def __init__(self, lik: Any) -> None:
        p, self.causes = lik.Z.shape[1], len(lik.parts)
        self.n = n = self.causes * (1 + p)
        rows = np.zeros((self.causes, len(lik.x), n))
        for k, part in enumerate(lik.parts):
            at = k * (1 + p)
            rows[k, :, at] = 1.0
            rows[k][:, at + 1 + part.kept] = lik.Z[:, part.kept]
        entered = np.zeros(len(lik.x), dtype=bool)
        entered[lik.entry] = True

        self.failed: list[npt.NDArray] = []
        self.rows: list[npt.NDArray] = []
        self.entries: list[npt.NDArray] = []
        #: Of each group, which entry of ``G`` is its
        self.of = np.zeros(lik.n_groups, dtype=int)
        places: dict = {}
        for j in range(lik.n_groups):
            its = np.flatnonzero(lik.inv == j)
            dead = its[lik.cause[its] >= 0]
            parts = (
                np.unique(rows[lik.cause[dead], dead], axis=0),
                np.unique(rows[:, its[lik.x[its] > 0]].reshape(-1, n), axis=0),
                np.unique(rows[:, its[entered[its]]].reshape(-1, n), axis=0),
            )
            key = tuple(part.tobytes() for part in parts)
            if key not in places:
                places[key] = len(places)
                for kept, part in zip(
                    (self.failed, self.rows, self.entries), parts
                ):
                    kept.append(part)
            self.of[j] = places[key]
        self.size = len(places)
        self.asked = 0
        equal = [self._less(j, self.failed[j]) for j in range(self.size)]
        below = [self._less(j, self.rows[j]) for j in range(self.size)]
        # (an aliased coefficient is held)
        used = np.abs(np.vstack(self.rows)).max(axis=0) > 0
        self.bounds = [(None, None) if u else (0.0, 0.0) for u in used]
        self.A_eq, self.A_ub = np.vstack(equal), np.vstack(below)

    def _less(self, j: int, rows: npt.NDArray) -> npt.NDArray:
        """``rows`` with ``-G_j``."""
        G = np.zeros((len(rows), self.size))
        G[:, j] = -1.0
        return np.hstack([rows, G])

    def way(
        self, held: frozenset, shared: frozenset
    ) -> tuple[npt.NDArray, npt.NDArray] | None:
        """``(rates, G)`` of a way with none of the groups ``held`` growing,
        and with the ``shared`` entries (``(j, i)``, the ``i``-th of group
        ``j``) as fast as their group; ``None`` where there is none."""
        self.asked += 1
        A_eq = np.vstack(
            [
                self.A_eq,
                *(self._less(j, self.entries[j][[i]]) for j, i in shared),
            ]
        )
        found = linprog(
            np.r_[np.zeros(self.n), -np.ones(self.size)],
            self.A_ub,
            np.zeros(len(self.A_ub)),
            A_eq,
            np.zeros(len(A_eq)),
            bounds=self.bounds
            + [(0.0, 0.0 if j in held else 1.0) for j in range(self.size)],
            method="highs",
        )
        if found.status != 0:
            return None
        rates, G = found.x[: self.n], found.x[self.n :]
        # (a group with no failure can say more than its rows do)
        G = np.array([(rows @ rates).max(initial=0.0) for rows in self.rows])
        return (rates, G) if G.max() > _NONE else None


def ways_to_grow(lik: Any) -> tuple[list[Growth], bool]:
    """The ways for the hazards of some of the groups of ``lik`` (a
    ``Likelihood``) to grow without bound while those of the others do not,
    one for each smallest set of growing groups, and whether these are all
    of them (``_MOST`` linear programs find no more). None where all grow
    together or none can."""
    if lik.by_unit or not lik.entry.size:
        return [], True
    cone = _Cone(lik)
    everyone = frozenset(range(cone.size))
    never = frozenset(j for j in everyone if not len(cone.entries[j]))
    #: The smallest sets found, with the entries they were found with
    known: list[tuple[frozenset, frozenset]] = []
    out: dict[frozenset, Growth] = {}
    todo: list[tuple[frozenset, frozenset]] = [(never, frozenset())]
    seen = set(todo)
    while todo:
        if cone.asked > _MOST or len(seen) > 100 * _MOST:
            return list(out.values()), False
        held, shared = todo.pop()
        there = min(
            (g for g, by in known if by == shared and not g & held),
            key=len,
            default=None,
        )
        if there is not None:
            steps = [(held | {j}, shared) for j in there]
            todo += [step for step in steps if step not in seen]
            seen.update(steps)
            continue
        way = cone.way(held, shared)
        if way is None:
            continue
        # Fewer groups, as long as that can be
        growing = frozenset(np.flatnonzero(way[1] > _NONE).tolist())
        for j in sorted(growing):
            if j not in growing:
                continue
            fewer = cone.way(everyone - growing | {j}, shared)
            if fewer is not None:
                way = fewer
                growing = frozenset(np.flatnonzero(way[1] > _NONE).tolist())
        rates, G = way
        lagging = next(
            (
                j
                for j in sorted(growing)
                if (cone.entries[j] @ rates).max(initial=0.0)
                < G[j] * (1.0 - _NONE)
            ),
            None,
        )
        known.append((growing, shared))
        further = [(held | {j}, shared) for j in growing]
        if lagging is not None:
            # (its survival to entry falls behind the rest)
            further += [
                (held, shared | {(lagging, i)})
                for i in range(len(cone.entries[lagging]))
            ]
        elif len(growing) < cone.size:
            rates = rates.reshape(cone.causes, -1) / G[sorted(growing)].min()
            out.setdefault(growing, Growth(rates[:, 0], rates[:, 1:]))
        for step in further:
            if step not in seen:
                seen.add(step)
                todo.append(step)
    return list(out.values()), True
