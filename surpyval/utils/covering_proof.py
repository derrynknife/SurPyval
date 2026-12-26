r"""Proof that a fit to units seen through windows is the maximum of its
likelihood, by a cover of every parameter value there is.

With truncation a log-likelihood need not be concave. It can have two peaks,
and a value that it only comes near as the parameters run off to infinity. So
the parameter space is cut into cells, and each is settled by a ceiling: a
plane that is above the log-likelihood on the whole cell and nowhere above
the fit's. A cell that is not settled is cut in two. If all are settled:

1. *There is a maximum.* On every cell that reaches the edge of the parameter
   space, at infinity or where the law spreads out for ever, the
   log-likelihood stays below the fit's by more than rounding. What is left is
   closed and bounded and inside the parameter space, so the log-likelihood,
   which is continuous, has a highest point there.
2. *The fit is it,* to within :data:`TOLERANCE`: nowhere is the
   log-likelihood more than that above the fit's.

If a point turns up on the way that is higher than the fit, the search goes on
from there, and what is proven is of the higher peak. If the work runs out,
nothing is said.

The cells
---------
The coordinates are ``k``, a coefficient for the constant and each covariate,
and ``b >= 0`` for the law's spread (:mod:`~surpyval.utils.covering_laws`). A
cell has one corner more than there are coordinates, and is the set of all

.. math::
    \sum_{\text{points}} w_i p_i + \sum_{\text{directions}} w_j d_j,
    \qquad w \ge 0, \quad \sum_{\text{points}} w_i = 1,

a simplex, some of whose corners may be at infinity. The first cells are a box
around the fit that stands on ``b = 0``, cut into simplices, and beyond each of
its sides the simplices with the rays from its middle through the corners. They
cover the half space ``b >= 0`` once. A cell is cut at a point of one of its
edges, and both halves together are the cell; an edge between two directions
is cut at the sum of the two with some weights above 0. So the cells cover the
half space at every step. (A new corner is off its edge by its rounding, and so
is each unit's predictor there, by a last place or so of its size. The ceilings
allow for a thousand.)

A plane is above the log-likelihood on a cell where it is above each term of it
at the finite corners, and rises along no direction of the cell faster than the
term does. Its highest value on the cell is then that at a corner, if it falls
or stays level along each direction; if it rises along one it is no ceiling.

*The best plane.* What the planes of a cell leave above the log-likelihood is
the concave terms and the chords of the convex ones, a concave function on the
cell. Its highest value there is the lowest that a tangent plane can have. It
is found by Newton's method with a barrier (the log of each weight), and if
the function is at any point above the fit no plane will do: the cell is cut,
at the edge whose chords are furthest off at that point. That search only
chooses planes. Each is checked by itself.

*Along a direction for ever.* There a plane has to be level or fall *exactly*,
which a tangent misses by a hair. So other planes are tried there, whose slopes
are sums of whole numbers times ``x'd``, none above 0
(:mod:`~surpyval.utils.covering_laws`). ``x'd`` is worked out in fractions, and
a cell with two directions on which ``x'd`` differs in sign is cut where it is
exactly 0.

*Next to the fit* the cells would become very small. The second derivative is
bounded over an ellipsoid around the fit instead. Where it is below 0 all
over, the log-likelihood is concave there, and tangent planes at a few points
close to the fit cap it (:func:`~surpyval.utils.maximum_proof.ceiling`).

What is not said
----------------
That the search ends without an answer says nothing: the work may have run out
because two peaks are as high as each other, or because the log-likelihood
comes as near to the fit's value on its way to infinity.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations, permutations, product
from math import frexp
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize

from .covering_laws import Law
from .maximum_proof import PROVEN_WITHIN, ceiling

Array = npt.NDArray

#: The most that the log-likelihood is allowed to be above the fit's.
TOLERANCE = PROVEN_WITHIN
#: Newton steps for a cell's plane, and how many of them a cell is given that
#: no plane can settle, to learn where it is best cut.
_STEPS, _MORE = 12, 3
#: The half width of the first box, in standard errors.
_BOX = 4.0
#: One cut in so many goes to a cell's longest edge, so that none stays long
#: and thin.
_EVERY = 10
#: The least weight a corner counts with in choosing the edge to cut.
_LEAST = 0.05
#: How many cells are looked at together: no more than these, and no more
#: than leave this many rows of cells (larger arrays leave the cache).
_TOGETHER, _ROWS = 512, 8_000
#: What a cell that reaches the edge has to be below the fit by.
_BELOW = 1e-9


class Cover(NamedTuple):
    """What :func:`cover` found."""

    #: Whether it is proven that there is a maximum and that ``at`` is it, to
    #: within ``gap``. (``False`` says nothing.)
    proven: bool
    #: The best point known, its log-likelihood, and the most that any point's
    #: can be above that.
    at: Array
    value: float
    gap: "float | None"
    #: Whether it is another point than the one given, and higher.
    higher: bool
    #: How many cells were looked at.
    cells: int


def _climb(law: Law, at: Array, spread: bool) -> tuple[Array, float]:
    """The top of the hill that ``at`` is on, ``b`` by its log."""

    def back(p: Array) -> Array:
        return np.r_[p[:-1], np.exp(p[-1])] if spread else np.r_[p, 0.0]

    def fun(p: Array) -> tuple[float, Array]:
        t = back(p)
        value, slope = float(law.value(t)[0]), law.gradient(t)
        if not (np.isfinite(value) and np.all(np.isfinite(slope))):
            return 1e300, np.zeros(p.size)
        slope[-1] *= t[-1]
        return -value, -slope[: p.size]

    start = np.r_[at[:-1], np.log(at[-1])] if spread else at[:-1]
    found = minimize(
        fun, start, jac=True, method="BFGS", options={"gtol": 1e-9}
    )
    at, value = back(found.x), -float(found.fun)
    size = at.size if spread else at.size - 1
    for _ in range(20):
        slope = law.gradient(at)[:size]
        try:
            step = np.linalg.solve(law.bend(at)[:size, :size], -slope)
        except np.linalg.LinAlgError:
            break
        new = at + np.r_[step, np.zeros(at.size - size)]
        if spread and not new[-1] > 0:
            break
        there = float(law.value(new)[0])
        if not there >= value - 1e-13 * (1 + abs(value)):
            break
        at, value = new, there
        if np.max(np.abs(step)) <= 1e-14 * (1 + np.max(np.abs(at))):
            break
    return at, value


class _Fit(NamedTuple):
    """A point, and the ellipsoid ``at + S w``, ``|w| <= R``, around it in
    which the log-likelihood is concave and at most ``top``."""

    at: Array
    #: The value, less what rounding can have added to it.
    value: float
    S: "Array | None"
    R: float
    top: float


def _around(law: Law, at: Array, value: float, spread: bool) -> _Fit:
    """``at`` with its ellipsoid (``R`` is 0 where none is proven)."""
    size = at.size if spread else at.size - 1
    value -= float(law.noise(at)[0])
    try:
        root = np.linalg.cholesky(-law.bend(at)[:size, :size])
        S = np.vstack(
            [np.linalg.inv(root).T, np.zeros((at.size - size, size))]
        )
    except np.linalg.LinAlgError:
        return _Fit(at, value, None, 0.0, value)
    inverse = np.linalg.inv(S[:size])
    R = 8.0
    for _ in range(80):
        worst = law.above(at, S, R)
        if worst is not None and np.all(np.isfinite(worst)):
            if np.linalg.eigvalsh(S.T @ worst @ S).max() < -1e-3:
                break
        R *= 0.85
    else:
        return _Fit(at, value, S, 0.0, value)

    def full(t: Array) -> Array:
        return np.r_[t, np.zeros(at.size - size)]

    gap = ceiling(
        lambda t: law.gradient(full(t))[:size],
        at[:size],
        S[:size],
        lambda t: bool(np.linalg.norm(inverse @ (t - at[:size])) <= R),
    )
    if gap is None or gap > TOLERANCE / 2:
        return _Fit(at, value, S, 0.0, value)
    return _Fit(at, value, S, R, value + gap)


class _Cells:
    """The corners of the cells, and what is known at each."""

    def __init__(self, law: Law, G: "Array | None") -> None:
        self.law, self.d = law, law.X.shape[1] + 1
        # the covariates as fractions, for directions
        rows = law.G if G is None else G
        self.exact = [[Fraction(x) for x in row] for row in rows.tolist()]
        self.at = np.zeros((1024, self.d))
        self.mu = np.zeros((1024, len(law.G)))
        self.fin = np.zeros(1024, dtype=bool)
        self.used = 0
        self.ways: dict[int, tuple[Fraction, ...]] = {}
        self.known: dict[tuple[Fraction, ...], int] = {}

    def _add(self, at: Array, mu: Array, fin: bool) -> int:
        if self.used == len(self.at):
            self.at = np.vstack([self.at, np.zeros_like(self.at)])
            self.mu = np.vstack([self.mu, np.zeros_like(self.mu)])
            self.fin = np.r_[self.fin, np.zeros_like(self.fin)]
        i = self.used
        self.at[i], self.mu[i], self.fin[i] = at, mu, fin
        self.used += 1
        return i

    def point(self, at: Array) -> int:
        """A corner at a point."""
        return self._add(at, self.law.G @ at[:-1], True)

    def way(self, exact: tuple[Fraction, ...]) -> int:
        """A corner at infinity, in the direction ``exact``: its size does not
        matter, and is brought near 1 by a power of 2."""
        most = float(max(abs(x) for x in exact))
        scale = Fraction(2) ** (1 - frexp(most)[1])
        exact = tuple(x * scale for x in exact)
        if exact not in self.known:
            mu = [
                float(sum((a * x for a, x in zip(exact, row)), Fraction(0)))
                for row in self.exact
            ]
            at = np.array([float(x) for x in exact])
            i = self._add(at, np.array(mu), False)
            self.ways[i], self.known[exact] = exact, i
        return self.known[exact]

    def between(self, i: int, j: int) -> int:
        """A direction between two: where the predictor of a group, that which
        differs most in sign, is exactly 0; half way if none does (or if ``b``
        moves along them, when nothing needs to be exact)."""
        a, b = self.ways[i], self.ways[j]
        x, y = self.mu[i], self.mu[j]
        split = np.where(x * y < 0, np.minimum(np.abs(x), np.abs(y)), 0.0)
        k = int(np.argmax(split))
        p = q = Fraction(1)
        if split[k] > 0 and a[-1] == b[-1] == 0:
            row = self.exact[k]
            p = abs(sum((v * w for v, w in zip(b, row)), Fraction(0)))
            q = abs(sum((v * w for v, w in zip(a, row)), Fraction(0)))
        return self.way(tuple(p * v + q * w for v, w in zip(a, b)))


class _Search:
    """The cover of :func:`cover`."""

    def __init__(
        self,
        law: Law,
        at: Array,
        spread: bool,
        most: int,
        G: "Array | None",
    ) -> None:
        self.law, self.spread, self.most = law, spread, most
        self.cells = _Cells(law, G)
        self.size = self.cells.d if spread else self.cells.d - 1
        self.higher = False
        self.fit = _around(law, at, float(law.value(at)[0]), spread)
        self.tops = [self.fit.top]
        self.turn = 0
        self.together = max(16, min(_TOGETHER, _ROWS // law.n.size))

    # -- the first cells ------------------------------------------------------

    def start(self) -> Array:
        """A box around the fit, in simplices, and what is beyond its sides."""
        f, p, cells = self.fit.at, self.cells.d - 1, self.cells
        D, across = np.eye(p), float(f[-1])
        if self.fit.S is not None:
            S = self.fit.S
            inside = np.linalg.inv(S[: self.size] @ S[: self.size].T)
            D = np.linalg.inv(np.linalg.cholesky(inside[:p, :p])).T
            across = float(np.linalg.norm(S[-1]))

        def short(x: float) -> Fraction:
            return Fraction(round(x * 64), 64)

        # the axes of the fit's spread at its b, in short fractions; whatever
        # they are, the box is one as long as they are independent
        wide = np.max(np.abs(D), axis=0)
        axes = [[short(x) for x in D[:, j] / wide[j]] for j in range(p)]
        if np.linalg.matrix_rank(np.array(axes, dtype=float)) < p:
            axes = [
                [Fraction(int(i == j)) for i in range(p)] for j in range(p)
            ]
        sizes = [Fraction(float(_BOX * w)) for w in wide]
        # (a little off the middle, so that the fit is on no side of a cell)
        off = [Fraction(31 * (-1) ** j, 100 * (1 + j)) for j in range(p)]
        middle = [Fraction(0)] * p
        ridge = [Fraction(0)] * p
        high = Fraction(0)
        if self.spread:
            high = Fraction(f[-1] + min(_BOX * across, 3 * f[-1]))
            ridge = [Fraction(x / f[-1]) for x in f[:-1].tolist()]
        else:
            middle = [Fraction(x) for x in f[:-1].tolist()]
        points, ways = {}, {}
        for u in product((0, 1), repeat=self.size):
            up = u[-1] * high if self.spread else Fraction(0)
            side = [
                sum(
                    ((2 * u[j] - 1) * sizes[j] * axes[j][i] for j in range(p)),
                    Fraction(0),
                )
                for i in range(p)
            ]
            shift = [
                sum(
                    (off[j] * sizes[j] * axes[j][i] for j in range(p)),
                    Fraction(0),
                )
                for i in range(p)
            ]
            out = [side[i] + up * ridge[i] for i in range(p)]
            at = [out[i] + shift[i] + middle[i] for i in range(p)]
            points[u] = cells.point(np.array([float(x) for x in [*at, up]]))
            ways[u] = cells.way((*out, up))
        found = []
        for order in permutations(range(self.size)):
            step = [0] * self.size
            path = [tuple(step)]
            for j in order:
                step[j] = 1
                path.append(tuple(step))
            found.append([points[v] for v in path])
            # two of its sides are the box's: all corners but the first, or but
            # the last (which is on b = 0 where the last step is in b)
            sides = [path[1:]]
            if not (self.spread and order[-1] == self.size - 1):
                sides.append(path[:-1])
            for side_of in sides:
                for i in range(self.size):
                    near = [points[v] for v in side_of[: i + 1]]
                    found.append(near + [ways[v] for v in side_of[i:]])
        return np.array(found)

    # -- the ceiling of a cell ------------------------------------------------

    @staticmethod
    def _highest(plane: Array, fin: Array) -> Array:
        """The highest value of a plane on its cell."""
        slope = np.where(fin, -np.inf, plane).max(1)
        value = np.where(fin, plane, -np.inf).max(1)
        return np.where((slope <= 0) & ~np.isnan(value), value, np.inf)

    def settle(self, cells: Array) -> tuple[Array, "_Look"]:
        """The lowest ceiling found of each cell, and where it was looked."""
        law, store = self.law, self.cells
        T, fin, mg = store.at[cells], store.fin[cells], store.mu[cells]
        look = _Look(cells, T, fin, mg, mg[..., law.g], T[..., -1])
        mu, b = look.mu, look.b
        reach = np.max(np.abs(mg), -1) + b
        far = np.maximum(1.0, 0.5 * np.where(fin, reach, 0).max(1))
        way = np.where(fin, 0, reach).max(1)
        far = far / np.where(way > 0, way, 1.0)
        look.far = far
        many = np.maximum((~fin).sum(1), 1)
        weight = np.where(
            fin, 1 / fin.sum(1)[:, None], (0.4 * far / many)[:, None]
        )
        look.weight = weight
        self._see(np.einsum("cv,cvd->cd", weight, T))
        best = np.full(len(cells), np.inf)
        last = np.zeros(fin.shape)
        goal = self.fit.value - _BELOW
        live = np.arange(len(cells))
        for turn in range(_STEPS):
            m, bb, f, w = mu[live], b[live], fin[live], weight[live]
            planes = law.ceilings(m, bb, f, w)
            found = np.min([self._highest(x, f) for x in planes], axis=0)
            plane = planes[0]
            for part in (0.3, 0.7) if turn else ():
                # (a mix of two planes is one as well)
                mixed = part * plane + (1 - part) * last[live]
                found = np.minimum(found, self._highest(mixed, f))
            best[live] = np.minimum(best[live], found)
            last[live] = plane
            here = np.sum(w * plane, 1)
            on = (best[live] >= goal) & ((here < goal) | (turn < _MORE))
            if turn == _STEPS - 1 or not on.any():
                break
            live = live[on]
            weight[live] = self._step(
                m[on], bb[on], f[on], w[on], plane[on], here[on]
            )
        return best, look

    def _step(
        self,
        mu: Array,
        b: Array,
        fin: Array,
        weight: Array,
        plane: Array,
        here: Array,
    ) -> Array:
        """The weights after a Newton step towards the highest point of what
        the planes cap, with a barrier at each weight's 0."""
        law, V = self.law, fin.shape[1]
        gap = np.max(np.where(fin, plane, -np.inf), 1) - here
        gap = np.clip(gap, 0.0, 1e6)
        room = self.fit.value - _BELOW - here
        room = np.maximum(np.maximum(room, 0.1 * gap), 1e-9)
        keep = np.clip(0.2 * gap / V, 0.02 * room, 0.3 * room)[:, None]
        mu0, b0 = law._middle(mu, b, weight)
        A = np.zeros((len(mu), V + 1, V + 1))
        A[:, :V, :V] = law.curve(mu, b, mu0, b0)
        k = np.arange(V)
        A[:, k, k] -= keep / weight**2
        A[:, :V, V] = A[:, V, :V] = np.where(fin, 1.0, 0.0)
        right = np.zeros((len(mu), V + 1))
        slope = plane - np.where(fin, here[:, None], 0.0)
        right[:, :V] = -(slope + keep / weight)
        unit = np.ones((len(mu), V + 1))
        unit[:, :V] = np.sqrt(np.maximum(np.abs(A[:, k, k]), 1e-300))
        A = A / unit[:, :, None] / unit[:, None, :]
        # (a cell without a step keeps its weights: it does not stop others)
        sound = np.isfinite(A).all((1, 2)) & np.isfinite(right).all(1)
        A[~sound] = np.eye(V + 1)
        right[~sound] = 0.0
        sound &= np.abs(np.linalg.det(A)) > 1e-300
        A[~sound] = np.eye(V + 1)
        right[~sound] = 0.0
        step = np.linalg.solve(A, (right / unit)[..., None])[..., 0]
        step = (step / unit)[:, :V]
        step = np.where(np.isfinite(step), step, 0.0)
        down = np.max(-step / weight, 1)
        up = np.max(np.where(fin, 0, step / weight), 1)
        size = np.minimum(1.0, 0.9 / np.maximum(down, 1e-300))
        size = np.minimum(size, 9 / np.maximum(up, 1e-300))
        new = np.maximum(weight + size[:, None] * step, 1e-14)
        return new / np.where(fin, new, 0).sum(1)[:, None]

    def _see(self, points: Array) -> None:
        """Go on from the best of ``points`` if it is above the fit."""
        value = self.law.value(points) - self.law.noise(points)
        value = np.where(np.isfinite(value), value, -np.inf)
        i = int(np.argmax(value))
        if not value[i] > self.fit.value + TOLERANCE / 10:
            return
        if self.spread and not points[i, -1] > 0:
            return
        at, there = _climb(self.law, points[i], self.spread)
        if there - float(self.law.noise(at)[0]) > self.fit.value:
            self.fit = _around(self.law, at, there, self.spread)
            self.tops.append(self.fit.top)
            self.higher = True

    # -- cutting --------------------------------------------------------------

    def cut(self, look: "_Look", best: Array) -> Array:
        """The cells of ``look`` in two halves each."""
        fin, V, C = look.fin, look.fin.shape[1], len(look.fin)
        edges = list(combinations(range(V), 2))
        one, two = (np.array(x) for x in zip(*edges))
        weight = np.maximum(
            look.weight, _LEAST * np.where(fin, 1, look.far[:, None])
        )
        score = self._errors(look, weight, edges)
        pick = np.argmax(score, 1)
        # where no chord is off, and now and then, the longest edge
        lost = 1e-13 * (1 + abs(self.fit.value))
        even = score.max(1) <= lost
        if self.turn % _EVERY == _EVERY - 1:
            even[:] = True
        apart = np.max(np.abs(look.mg[:, one] - look.mg[:, two]), -1)
        apart = apart + np.abs(look.b[:, one] - look.b[:, two])
        both, mixed = fin[:, one] & fin[:, two], fin[:, one] ^ fin[:, two]
        near = np.where(fin[:, one], weight[:, one], weight[:, two])
        length = np.where(
            fin.all(1)[:, None],
            np.where(both, apart, 0.0),
            np.where(mixed, 1 + near, 0.0),
        )
        pick = np.where(even, np.argmax(length, 1), pick)
        self._disagree(look, best, edges, pick)
        store = self.cells
        out = np.empty((2 * C, V), dtype=int)
        new: dict[tuple[int, int], int] = {}
        for c in range(C):
            i, j = edges[pick[c]]
            a, z = int(look.cells[c, i]), int(look.cells[c, j])
            key = (min(a, z), max(a, z))
            if fin[c, i] and fin[c, j]:
                if key not in new:
                    new[key] = store.point((store.at[a] + store.at[z]) / 2)
                middle = new[key]
            elif not (fin[c, i] or fin[c, j]):
                if key not in new:
                    new[key] = store.between(a, z)
                middle = new[key]
            else:
                if not fin[c, i]:
                    a, z, i, j = z, a, j, i
                far = look.far[c]
                go = weight[c, j] / weight[c, i]
                go = min(max(go, far / 4), 8 * far)
                middle = store.point(store.at[a] + go * store.at[z])
                i, j = edges[pick[c]]
            out[2 * c] = out[2 * c + 1] = look.cells[c]
            out[2 * c, i] = out[2 * c + 1, j] = middle
        return out

    def _errors(
        self, look: "_Look", weight: Array, edges: list[tuple[int, int]]
    ) -> Array:
        """How far the chords along each edge are off, at the point of it that
        has the weights of its ends."""
        fin, mu, b = look.fin, look.mu, look.b
        at = np.arange(len(fin))
        mu0, b0 = self.law._middle(mu, b, look.weight)
        value, slope = self.law.chords(mu0, b0)
        ends = np.stack(
            [
                np.where(
                    fin[:, v, None],
                    value(mu[:, v], b[:, v]),
                    slope(mu[:, v], b[:, v]),
                )
                for v in range(fin.shape[1])
            ],
            1,
        )
        out = np.zeros((len(fin), len(edges)))
        for k, (i, j) in enumerate(edges):
            both, none = fin[:, i] & fin[:, j], ~fin[:, i] & ~fin[:, j]
            p, q = np.where(fin[:, i], i, j), np.where(fin[:, i], j, i)
            x, y = weight[at, p], weight[at, q]
            whole = np.where(both, x + y, np.where(none, 1.0, x))
            m = x[:, None] * mu[at, p] + y[:, None] * mu[at, q]
            m, s = m / whole[:, None], (x * b[at, p] + y * b[at, q]) / whole
            there = np.where(none[:, None], slope(m, s), value(m, s))
            off = x[:, None] * ends[at, p] + y[:, None] * ends[at, q]
            off = off - whole[:, None] * there
            off = np.where(np.isfinite(off), np.maximum(off, 0.0), 0.0)
            out[:, k] = off.sum(-1)
        return out

    def _disagree(
        self,
        look: "_Look",
        best: Array,
        edges: list[tuple[int, int]],
        pick: Array,
    ) -> None:
        """Where a cell has no ceiling and two of its directions, ``b`` held,
        do not agree on the sign of a group's predictor: that edge."""
        for c in np.flatnonzero(np.isinf(best)):
            most = 0.0
            for k, (i, j) in enumerate(edges):
                if look.fin[c, i] or look.fin[c, j]:
                    continue
                if look.b[c, i] or look.b[c, j]:
                    continue
                x, y = look.mg[c, i], look.mg[c, j]
                split = np.minimum(np.abs(x), np.abs(y))
                gain = float(np.max(np.where(x * y < 0, split, 0.0)))
                if gain > most:
                    most, pick[c] = gain, k

    # -- the cover ------------------------------------------------------------

    def run(self) -> tuple[bool, int]:
        """Whether every cell is settled, and how many there were."""
        front, seen = self.start(), 0
        while len(front):
            if seen + len(front) > self.most:
                return False, seen
            seen += len(front)
            out = (~self.cells.fin[front]).any(1)
            left = []
            for group in (front[out], front[~out]):
                for a in range(0, len(group), self.together):
                    best, look = self.settle(group[a : a + self.together])
                    done = self._done(best, look)
                    self.tops.append(
                        float(np.max(best[done], initial=-np.inf))
                    )
                    done |= self._beside(look)
                    if not done.all():
                        left.append(self.cut(look.kept(~done), best[~done]))
            front = np.concatenate(left) if left else front[:0]
            self.turn += 1
        return True, seen

    def _done(self, best: Array, look: "_Look") -> Array:
        """The cells whose ceiling settles them. One that reaches the edge of
        the parameter space has to be below the fit."""
        edge = (~look.fin).any(1)
        if self.spread:
            edge |= (look.b == 0).any(1)
        low = self.fit.value - _BELOW
        return best < np.where(edge, low, self.fit.value + TOLERANCE / 2)

    def _beside(self, look: "_Look") -> Array:
        """The cells inside the ellipsoid around the fit."""
        if not (self.fit.R > 0 and self.fit.S is not None):
            return np.zeros(len(look.fin), dtype=bool)
        size = self.size
        inverse = np.linalg.inv(self.fit.S[:size])
        w = (look.at[..., :size] - self.fit.at[:size]) @ inverse.T
        inside = np.linalg.norm(w, axis=2) <= self.fit.R * (1 - 1e-9)
        return np.asarray((inside & look.fin).all(1))


class _Look:
    """Some cells and their corners: the points or directions ``at``, the
    predictors ``mg`` of the groups and ``mu`` of the rows, and ``b``."""

    far: Array
    weight: Array

    def __init__(
        self,
        cells: Array,
        at: Array,
        fin: Array,
        mg: Array,
        mu: Array,
        b: Array,
    ) -> None:
        self.cells, self.at, self.fin = cells, at, fin
        self.mg, self.mu, self.b = mg, mu, b

    def kept(self, keep: Array) -> "_Look":
        """These without those not in ``keep``."""
        out = _Look(
            *(
                x[keep]
                for x in (
                    self.cells,
                    self.at,
                    self.fin,
                    self.mg,
                    self.mu,
                    self.b,
                )
            )
        )
        out.far, out.weight = self.far[keep], self.weight[keep]
        return out


def cover(
    law: Law,
    at: npt.ArrayLike,
    spread: bool = True,
    most: int = 100_000,
    exact: "Array | None" = None,
) -> Cover:
    """Whether the log-likelihood of ``law`` has a maximum and ``at`` is it.

    Parameters
    ----------
    law : Law
        The rows of the data, their ages on [0, 1].
    at : array like
        The fit, in the law's coordinates: ``k``, and ``b`` last.
    spread : bool, optional
        Whether ``b`` was fitted. Otherwise it is held at 0 (an Exponential
        with ``v`` the age), and each unit has to have an age at which it was
        first watched.
    most : int, optional
        The most cells to look at.
    exact : ndarray, optional
        The rows of ``law.G`` as fractions, where they are not what is there.

    Examples
    --------
    Three units watched from 0.1, 0 and 0.2 on that failed at 0.5, 0.8 and 1,
    and a logistic law:

    >>> import numpy as np
    >>> from surpyval.utils.covering_laws import Logistic
    >>> from surpyval.utils.covering_proof import cover
    >>> y = np.array([0.5, 0.8, 1.0])
    >>> law = Logistic(
    ...     np.ones((3, 1)),
    ...     np.array([0.1, 0.0, 0.2]), y, y, np.full(3, np.inf), np.ones(3),
    ... )
    >>> found = cover(law, [-6.0, 8.0])
    >>> found.proven, found.gap < 1e-6
    (True, True)
    """
    at = np.array(at, dtype=float)
    with np.errstate(all="ignore"):
        first = float(law.value(at)[0])
        climbed, value = _climb(law, at, spread)
        if value > first:
            at = climbed
        else:
            value = first
        if not (np.all(np.isfinite(at)) and np.isfinite(value)):
            return Cover(False, at, value, None, False, 0)
        search = _Search(law, at, spread, most, exact)
        done, cells = search.run()
    fit = search.fit
    gap = max(0.0, max(search.tops) - fit.value) if done else None
    proven = gap is not None and gap <= TOLERANCE
    value = float(law.value(fit.at)[0])
    higher = value > first + TOLERANCE
    return Cover(proven, fit.at, value, gap, higher, cells)
