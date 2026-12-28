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
with ``G_j > 0`` unless the group has a row that entered late; with ``G_j < 0``
its failures have no hazard. So the ways are the solutions of linear
equations and inequalities in ``a``, ``d`` and ``G``.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import linprog

#: What counts as no growth, beside a growth of 1
_NONE = 1e-7


class Growth(NamedTuple):
    """A way for the hazards to grow: each cause's rate at covariates of 0,
    ``level``, and by each covariate, ``slope`` (one row per cause)."""

    level: npt.NDArray
    slope: npt.NDArray

    def at(self, rows: npt.NDArray) -> npt.NDArray:
        """The rate of each cause (rows) at each of the covariate ``rows``
        (columns)."""
        return self.level[:, None] + self.slope @ rows.T


def _program(lik: Any) -> tuple:
    """``(A_eq, b_eq, A_ub, b_ub, n)``: the equations and inequalities above
    in ``(a_1, d_1, a_2, ..., G)``, the ``n`` first of them the causes'."""
    p, causes = lik.Z.shape[1], len(lik.parts)
    n = causes * (1 + p)
    late = np.zeros(lik.n_groups, dtype=bool)
    late[lik.inv[lik.entry]] = True
    equal, below = [], []
    for k, part in enumerate(lik.parts):
        rows = np.zeros((len(lik.x), n + lik.n_groups))
        at = k * (1 + p)
        rows[:, at] = 1.0
        rows[:, at + 1 + part.kept] = lik.Z[:, part.kept]
        rows[np.arange(len(lik.x)), n + lik.inv] = -1.0
        equal.append(np.unique(rows[lik.cause == k], axis=0))
        below.append(np.unique(rows[lik.x > 0], axis=0))
    still = np.zeros((int((~late).sum()), n + lik.n_groups))
    still[np.arange(len(still)), n + np.flatnonzero(~late)] = 1.0
    # (an aliased coefficient is held)
    held = np.array(
        [
            k * (1 + p) + 1 + j
            for k, part in enumerate(lik.parts)
            for j in np.setdiff1d(np.arange(p), part.kept)
        ],
        dtype=int,
    )
    none = np.zeros((held.size, n + lik.n_groups))
    none[np.arange(held.size), held] = 1.0
    A_eq, A_ub = np.vstack([*equal, still, none]), np.vstack(below)
    return A_eq, np.zeros(len(A_eq)), A_ub, np.zeros(len(A_ub)), n


def ways_to_grow(lik: Any) -> list[Growth]:
    """The ways for the hazards of some of the groups of ``lik`` (a
    ``Likelihood``) to grow without bound while those of the others do not:
    for each group one in which it grows and the others grow least. Empty
    where all grow together or none can, which two linear programs show."""
    if lik.by_unit or not lik.entry.size:
        return []
    A_eq, b_eq, A_ub, b_ub, n = _program(lik)
    groups = lik.n_groups
    free: list[tuple] = [(None, None)] * n

    def least(cost: npt.NDArray, grows: list) -> npt.NDArray | None:
        found = linprog(
            np.r_[np.zeros(n), cost],
            A_ub,
            b_ub,
            A_eq,
            b_eq,
            bounds=free + grows,
            method="highs",
        )
        return found.x if found.status == 0 else None

    # (weights that add up to 0: nothing where all grow alike)
    weights = np.cos(np.arange(groups) + 1.0)
    weights = weights - weights.mean()
    apart = False
    for cost in (weights, -weights):
        x = least(cost, [(0.0, 1.0)] * groups)
        apart = apart or (x is not None and cost @ x[n:] < -_NONE)
    if not apart:
        return []

    out, seen = [], set()
    for j in range(groups):
        grows: list[tuple] = [(0.0, None)] * groups
        grows[j] = (1.0, 1.0)
        x = least(np.ones(groups), grows)
        if x is None:
            continue
        rates = x[:n].reshape(len(lik.parts), -1)
        way = Growth(rates[:, 0], rates[:, 1:])
        # (as the groups' rows have it: a group with no failure does not say)
        G = np.full(groups, -np.inf)
        np.maximum.at(G, lik.inv, way.at(lik.Z).max(axis=0))
        grown = G > _NONE
        which = tuple(np.flatnonzero(grown))
        if not which or len(which) == groups or which in seen:
            continue
        seen.add(which)
        out.append(Growth(*(part / G[grown].min() for part in way)))
    return out
