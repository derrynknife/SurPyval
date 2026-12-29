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
likelihood falls to 0 unless every failure of the group has that growth and
``G_j >= 0``, and with ``G_j > 0`` unless a row that entered late has it too,
of some cause. For the groups with a failure these ways ``(a, d)`` are a cone:
of the equations that a group's failures grow alike, and of the inequalities
that no row of the group grows faster and that ``G_j >= 0``. The limit on a
sum of ways is, but for the groups with no failure, no likelier than that on
each of them, and a hazard that grows on a sum grows on one of them: it is
enough to look at the cone's extreme rays (docs/proofs/frailty.rst, Theorem
23).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.linalg import finite_svd

#: What counts as no growth, beside a fastest growth of 1
_NONE = 1e-8

#: How fast one way is taken beside another that comes before it
_SLOWER = 1e-3

#: The most rays that are kept
_MOST = 2000


class Growth(NamedTuple):
    """A way for the hazards to grow: each cause's rate at covariates of
    ``middle``, ``level``, and by each covariate, ``slope`` (one row per
    cause)."""

    level: npt.NDArray
    slope: npt.NDArray
    middle: npt.NDArray

    def at(self, rows: npt.NDArray) -> npt.NDArray:
        """The rate of each cause (rows) at each of the covariate ``rows``
        (columns), 0 where it is that but for rounding."""
        out = self.level[:, None] + self.slope @ (rows - self.middle).T
        return np.where(np.abs(out) < _NONE * (1 + np.abs(out).max()), 0, out)

    def then(self, other: Growth) -> Growth:
        """This way, and ``other`` much more slowly."""
        return Growth(
            self.level + _SLOWER * other.level,
            self.slope + _SLOWER * other.slope,
            self.middle,
        )


def extreme_rays(M: npt.NDArray) -> tuple[npt.NDArray, bool]:
    """The extreme rays of the cone ``M y >= 0``, one a row, and whether
    these are all (no more than ``_MOST`` are kept at a time): by the double
    description method, one inequality after another. ``M`` has as many
    independent rows as columns, so that the cone holds no line.

    >>> import numpy as np
    >>> rays, every = extreme_rays(np.array([[1.0, 0], [0, 1], [1, 1]]))
    >>> sorted(rays.tolist()), every
    ([[0.0, 1.0], [1.0, 0.0]], True)
    """
    q = M.shape[1]
    M = M / np.linalg.norm(M, axis=1, keepdims=True)
    first: list[int] = []
    for i in range(len(M)):
        if np.linalg.matrix_rank(M[[*first, i]], tol=1e-9) > len(first):
            first.append(i)
        if len(first) == q:
            break
    rays = np.linalg.inv(M[first]).T
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    done = list(first)
    for i in np.setdiff1d(np.arange(len(M)), first):
        side = rays @ M[i]
        above, below = side > 1e-9, side < -1e-9
        if below.any():
            # A new ray between two neighbours, one on each side: ones whose
            # common equalities no other ray has
            on = np.abs(rays @ M[done].T) < 1e-9
            made = []
            for u in np.flatnonzero(above):
                both = on[u] & on[below]
                enough = both.sum(axis=1) >= q - 2
                for v, common in zip(
                    np.flatnonzero(below)[enough], both[enough]
                ):
                    if on[:, common].all(axis=1).sum() == 2:
                        made.append(side[u] * rays[v] - side[v] * rays[u])
            rays = np.vstack([rays[~below], *made]) if made else rays[~below]
            if not len(rays):
                break
            rays /= np.linalg.norm(rays, axis=1, keepdims=True)
            if len(rays) > _MOST:
                return rays, False
        done.append(i)
    rays[np.abs(rays) < 1e-12] = 0.0
    return rays, True


def _distinct(rows: npt.NDArray) -> npt.NDArray:
    """The distinct ``rows``, those of zeros left out."""
    rows = rows[np.abs(rows).max(axis=1, initial=0.0) > 1e-9]
    _, at = np.unique(np.round(rows, 9), axis=0, return_index=True)
    return rows[at]


def _no_change(rows: npt.NDArray, n: int) -> npt.NDArray:
    """An orthonormal basis (columns) of the ``y`` of size ``n`` with ``rows
    y = 0``."""
    if not len(rows):
        return np.eye(n)
    _, sizes, V = finite_svd(rows)
    return V[int((sizes > 1e-9 * max(sizes[0], 1.0)).sum()) :].T


def ways_to_grow(lik: Any) -> tuple[list[Growth], bool]:
    """The ways for hazards of ``lik`` (a ``Likelihood``) to grow without
    bound while others do not or grow more slowly: the extreme rays of the
    cone above (and the lines in it, both ways), and whether these are all of
    them. None where every hazard grows alike or none can."""
    if lik.by_unit or not lik.entry.size:
        return [], True
    causes, p = len(lik.parts), lik.Z.shape[1]
    middle = lik.Z.mean(axis=0)
    size = np.maximum(np.abs(lik.Z - middle).max(axis=0, initial=0), 1e-300)
    Z, n = (lik.Z - middle) / size, causes * (1 + p)
    # Each cause's and row's rate, in ``(a_1, d_1, a_2, ...)``
    rate = np.zeros((causes, len(lik.x), n))
    used = np.zeros(n, dtype=bool)
    for k, part in enumerate(lik.parts):
        at = k * (1 + p)
        rate[k, :, at] = 1.0
        rate[k][:, at + 1 + part.kept] = Z[:, part.kept]
        used[np.r_[at, at + 1 + part.kept]] = True
    entered = np.zeros(len(lik.x), dtype=bool)
    entered[lik.entry] = True

    alike, least = [np.eye(n)[~used]], []
    for j in range(lik.n_groups):
        its = np.flatnonzero(lik.inv == j)
        rows = rate[:, its[lik.x[its] > 0]].reshape(-1, n)
        dead = its[lik.cause[its] >= 0]
        if dead.size:
            fastest = rate[lik.cause[dead], dead]
            alike.append(fastest[1:] - fastest[0])
            least.append(fastest[0] - rows)
            (least if entered[its].any() else alike).append(fastest[:1])
        elif not entered[its].any():
            least.append(-rows)
    # The solutions of the equations, less the part that the inequalities
    # say nothing of (hazards that only groups with no failure have)
    basis = _no_change(_distinct(np.vstack(alike)), n)
    M = _distinct(np.vstack([*least, np.zeros((1, n))]) @ basis)
    lines = _no_change(M, basis.shape[1])
    across = _no_change(lines.T, basis.shape[1])
    rays, every = [*lines.T, *-lines.T], True
    if len(M):
        found, every = extreme_rays(M @ across)
        rays = [*rays, *(found @ across.T)]

    out = []
    for ray in rays:
        y = basis @ ray
        rates = (y / max(np.abs(rate @ y).max(), 1e-300)).reshape(causes, -1)
        way = Growth(rates[:, 0], rates[:, 1:] / size, middle)
        G = fastest_growth(lik, way)
        together = np.ptp(way.at(lik.Z)) < 1e-7
        if (G > 0).any() and not together and keeps_up(lik, way, G):
            out.append(way)
    return out, every


def fastest_growth(lik: Any, way: Growth) -> npt.NDArray:
    """``G`` of each group, 0 where every hazard of it falls."""
    G, at_risk = np.zeros(lik.n_groups), lik.x > 0
    np.maximum.at(
        G, lik.inv[at_risk], way.at(lik.Z[at_risk]).max(axis=0, initial=0.0)
    )
    return G


def keeps_up(lik: Any, way: Growth, G: npt.NDArray) -> bool:
    """Whether every group with a failure that grows has a row that entered
    late growing as fast, so that the survival to its entry keeps up with the
    rest."""
    late = np.zeros(lik.n_groups)
    np.maximum.at(
        late, lik.inv[lik.entry], way.at(lik.Z[lik.entry]).max(axis=0)
    )
    grown = (G > 0) & (lik.D > 0)
    return bool((late[grown] >= G[grown] - 1e-7).all())
