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

No maximum
----------
Where a search runs off, the question is another: is there a maximum at all?
Take a point ``p`` far out, about as high as the log-likelihood gets on its
way. A maximum would be at least as high, and the slope there would be 0
whichever way one goes. So there is none if on every cell

- a plane shows that the log-likelihood is below that at ``p``; or
- along some direction its slope is nowhere 0: each row's slopes in its
  predictor and in ``b`` are between two bounds on the cell, and so is their
  sum; or
- it rises on the way to infinity. There a group's part of the slope goes as
  the exponential of minus the size of its predictor, and what multiplies that
  is between two bounds as well (``Law.tails``, :func:`_zones`).

What is not said
----------------
That the search ends without an answer says nothing: the work may have run out
because the data are many or the log-likelihood is nearly level far out. And
where it comes within the tolerance of the fit's value on its way to infinity,
it is told that it is nowhere more than that above the fit, but not that there
is a maximum.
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
from .linalg import finite_lstsq
from .maximum_proof import PROVEN_WITHIN, ceiling

Array = npt.NDArray

#: The most that the log-likelihood is allowed to be above the fit's.
TOLERANCE = PROVEN_WITHIN
#: Newton steps for a cell's plane, and how many of them a cell is given that
#: no plane can settle, to learn where it is best cut.
_STEPS, _MORE = 20, 3
#: The half width of the first box, in standard errors.
_BOX = 4.0
#: One cut in so many goes to a cell's longest edge, so that none stays long
#: and thin.
_EVERY = 5
#: The least weight a corner counts with in choosing the edge to cut.
_LEAST = 0.05
#: How many cells are looked at together: no more than these, and no more
#: than leave this many rows of cells (larger arrays leave the cache).
_TOGETHER, _ROWS = 512, 8_000
#: What a cell that reaches the edge has to be below the fit by.
_BELOW = 1e-9
#: What a slope has to be above 0 by, as a share of its terms; and how many
#: directions it is tried along.
_SURE, _WAYS = 1e-9, 4
#: How small a group's part of a direction that is a sum of rounded numbers
#: may be, as a share of the largest, and be taken to have its sign.
_CLEAR = 1e-5
#: The rounding of ``x'd``, as a share of the sizes of its terms.
_ROUNDED = 1e-14


class Cover(NamedTuple):
    """What :func:`cover` found."""

    #: Whether it is proven that there is a maximum and that ``at`` is it, to
    #: within ``gap``. (``False`` says nothing.)
    proven: bool
    #: Whether it is proven that there is no maximum: ``at`` is then a point
    #: far out, near the value that the log-likelihood tends to.
    none: bool
    #: The best point known, its log-likelihood, and the most that any point's
    #: can be above that, where that is known. (Without a proof that there is a
    #: maximum the log-likelihood may be so near only far out.)
    at: Array
    value: float
    gap: "float | None"
    #: Whether it is another point than the one given, and higher.
    higher: bool
    #: How many cells were looked at.
    cells: int


def _climb(law: Law, at: Array, spread: bool) -> tuple[Array, float]:
    """The top of the hill that ``at`` is on, ``b`` by its log. No step is
    taken to where rounding could hide what the value is: so far out it can
    seem as high as one likes."""
    most = max(TOLERANCE / 10, 10 * float(law.noise(at)[0]))

    def told(t: Array) -> bool:
        return bool(law.noise(t)[0] <= most)

    def back(p: Array) -> Array:
        return np.r_[p[:-1], np.exp(p[-1])] if spread else np.r_[p, 0.0]

    def fun(p: Array) -> tuple[float, Array]:
        t = back(p)
        if not told(t):
            return 1e300, np.zeros(p.size)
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
        if not (there >= value - 1e-13 * (1 + abs(value)) and told(new)):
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


def _falls(bend: Array) -> bool:
    """Whether every eigenvalue of ``bend`` is clearly below 0. (Not where
    they cannot be worked out.)"""
    if not np.all(np.isfinite(bend)):
        return False
    try:
        return bool(np.linalg.eigvalsh(bend).max() < -1e-3)
    except np.linalg.LinAlgError:
        return False


def _around(law: Law, at: Array, value: float, spread: bool) -> _Fit:
    """``at`` with its ellipsoid (``R`` is 0 where none is proven)."""
    size = at.size if spread else at.size - 1
    lost = float(law.noise(at)[0])
    value -= lost
    try:
        root = np.linalg.cholesky(-law.bend(at)[:size, :size])
        S = np.vstack(
            [np.linalg.inv(root).T, np.zeros((at.size - size, size))]
        )
        inverse = np.linalg.inv(S[:size])
    except np.linalg.LinAlgError:
        return _Fit(at, value, None, 0.0, value)
    R = 8.0
    for _ in range(80):
        worst = law.above(at, S, R)
        if worst is not None and _falls(S.T @ worst @ S):
            break
        R *= 0.85
    else:
        return _Fit(at, value, S, 0.0, value)

    def full(t: Array) -> Array:
        return np.r_[t, np.zeros(at.size - size)]

    try:
        gap = ceiling(
            lambda t: law.gradient(full(t))[:size],
            at[:size],
            S[:size],
            lambda t: bool(np.linalg.norm(inverse @ (t - at[:size])) <= R),
        )
    except np.linalg.LinAlgError:
        gap = None
    if gap is None or gap > TOLERANCE / 2:
        return _Fit(at, value, S, 0.0, value)
    # (above what rounding can have taken from the value, too)
    return _Fit(at, value, S, R, value + 2 * lost + gap)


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


class _Zone(NamedTuple):
    """A region far out all over which the log-likelihood rises along one
    direction (:func:`_zones`)."""

    #: The sign with which each group's predictor runs off, 0 for one that
    #: does not move; from what size of it on; and for which ``b``.
    side: Array
    far: float
    b0: float
    b1: float

    def holds(self, look: "_Look", b0: Array, b1: Array) -> Array:
        """The cells that lie in it."""
        moves = self.side != 0
        out = (look.mg * self.side)[..., moves]
        least = np.where(look.fin[..., None], self.far, 0.0)
        far = (out >= least).all((1, 2))
        return np.asarray(far & (b0 >= self.b0) & (b1 <= self.b1))


def _positive(c: Array, x: Array) -> bool:
    """Whether :math:`\\sum_g c_g e^{x_g'a}` is above 0 for every ``a``.

    With one column: a term with ``c`` above 0 is convex in ``a``, so it is
    above its tangent, and the others are above their chords. So on a stretch
    of ``a`` the sum is above a line; the stretches are halved until that is
    above 0 or they are too short. Beyond the first of them the group at that
    end leads: over its exponential the others only fall. With more columns:
    where no group has ``c`` below 0."""
    if np.all(c > 0) or x.shape[1] == 0:
        return bool(c.sum() > 0 and (x.shape[1] == 0 or np.all(c > 0)))
    if x.shape[1] > 1:
        return False
    v = x[:, 0]
    edge = 1.0
    low, high = int(np.argmin(v)), int(np.argmax(v))
    if not (c[low] > 0 and c[high] > 0):
        return False
    while True:
        # (each term over that of the group at the end)
        falls = [
            np.sum(np.minimum(c, 0) * np.exp(-np.abs(v - v[k]) * edge))
            for k in (low, high)
        ]
        if all(
            c[k] + x > _SURE * (c[k] - x) for k, x in zip((low, high), falls)
        ):
            break
        edge *= 2
        if edge * np.ptp(v) > 500:
            return False
    left = [(-edge, edge)]
    for _ in range(2000):
        if not left:
            return True
        a0, a1 = left.pop()
        a = (a0 + a1) / 2
        # (over the exponential at the middle age)
        w = v - np.sum(np.abs(c) * v) / np.sum(np.abs(c))
        ends = np.exp(w * a0), np.exp(w * a1)
        at = np.exp(w * a)
        line = [
            np.where(c > 0, c * at * (1 + w * (e - a)), c * y)
            for e, y in zip((a0, a1), ends)
        ]
        spare = 1e-9 * np.sum(np.abs(c) * np.maximum(*ends))
        if min(float(x.sum()) for x in line) > spare:
            continue
        if a1 - a0 < 1e-6 * edge:
            return False
        left += [(a0, a), (a, a1)]
    return False


def _zones(law: Law, at: Array, G: "Array | None") -> list[_Zone]:
    """Regions far out in which there is no maximum, the point ``at`` being
    far out in one of them.

    Along a direction ``d`` that leaves ``b`` alone the slope of the
    log-likelihood is :math:`\\sum_g |x_g'd|\\, e^{-|\\mu_g|} c_g`
    (``Law.tails``). For the groups that run off to one side :math:`-|\\mu_g|`
    is linear in the covariates, so what they add has the sign of a sum
    :math:`\\sum_g |x_g'd|\\, c_g e^{x_g'a}` for some ``a``. If that is above 0
    for every ``a``, with the least that each :math:`c_g` can be for ``b`` in
    some range, the slope is above 0 wherever the predictors have the signs of
    ``d``, are far enough out, and ``b`` is in the range."""

    rows = law.G if G is None else G.astype(float)
    exact = [[Fraction(x) for x in row] for row in (law.G if G is None else G)]
    k = [Fraction(x) for x in at[:-1].tolist()]

    def times(row: list[Fraction], d: list[Fraction]) -> Fraction:
        return sum((x * y for x, y in zip(row, d)), Fraction(0))

    # the directions in fractions: which groups stand still is exact
    side_of = -1 if np.sum(rows @ at[:-1]) < 0 else 1
    ways = [[Fraction(side_of)] + [Fraction(0)] * (len(k) - 1), k]
    for row in exact:
        share = times(row, k) / times(row, row)
        ways.append([x - share * y for x, y in zip(k, row)])
    zones: list[_Zone] = []
    seen: set[tuple[float, ...]] = set()
    b = float(at[-1])
    for d in ways:
        moved = [times(row, d) for row in exact]
        longest = max(abs(x) for x in moved)
        if longest == 0:
            continue
        way = np.array([float(x / longest) for x in moved])
        side = np.array([float((x > 0) - (x < 0)) for x in moved])
        key = tuple(np.round(way, 9))
        if key in seen:
            continue
        seen.add(key)

        def rises(far: float, b0: float, b1: float) -> bool:
            low = law.tails(
                side[None],
                np.full((1, len(way)), -far),
                np.array([b0]),
                np.array([b1]),
            )[0][0]
            if not np.all(np.isfinite(low)):
                return False
            have = np.where(low > 0, np.abs(way) * low, 0.0)
            take = np.where(low < 0, -np.abs(way) * low, 0.0)
            if not have.any():
                return False
            for s in (1.0, -1.0):
                at = (side == s) & (have + take > 0)
                if at.any() and not _positive(
                    (have - take)[at], rows[at][:, 1:]
                ):
                    return False
            return True

        for far in (3.0, 6.0, 12.0):
            for part in (0.3, 0.1, 0.03, 0.01, 0.003, 1e-3):
                if rises(far, b * (1 - part), b * (1 + part)):
                    zones.append(
                        _Zone(side, far, b * (1 - part), b * (1 + part))
                    )
                    break
    return zones


class _Search:
    """The cover of :func:`cover`."""

    def __init__(
        self,
        law: Law,
        at: Array,
        spread: bool,
        most: int,
        G: "Array | None",
        none: bool = False,
    ) -> None:
        self.law, self.spread, self.most = law, spread, most
        self.cells = _Cells(law, G)
        self.size = self.cells.d if spread else self.cells.d - 1
        self.higher = False
        self.fit = _around(law, at, float(law.value(at)[0]), spread)
        self.tops = [self.fit.top]
        self.turn = 0
        #: Whether what is looked for is a proof that there is no maximum.
        self.none = none
        self.zones: list[_Zone] = []
        if none:
            self.zones = _zones(law, self.fit.at, G)
        self.together = max(16, min(_TOGETHER, _ROWS // law.n.size))

    # -- the first cells ------------------------------------------------------

    def start(self) -> Array:
        """A box around the fit, in simplices, and what is beyond its sides."""
        f, p, cells = self.fit.at, self.cells.d - 1, self.cells
        if self.none:
            f = _nearer(self.law, f, self.spread)
        D, across = np.eye(p), float(f[-1])
        if self.fit.S is not None and not self.none:
            S = self.fit.S
            try:
                inside = np.linalg.inv(S[: self.size] @ S[: self.size].T)
                D = np.linalg.inv(np.linalg.cholesky(inside[:p, :p])).T
                across = float(np.linalg.norm(S[-1]))
            except np.linalg.LinAlgError:
                # (any box will do)
                pass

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
        """Whether every cell is settled, and how many there were. Those that
        reach the edge and are only known not to be above the fit by more than
        the tolerance are kept (``near``)."""
        self.near: list[Array] = []
        done, seen = self._cover(self.start(), self.most, False)
        return done, seen

    def below(self, most: int) -> tuple[bool, int]:
        """Whether what is left at the edge is below the fit."""
        if not self.near:
            return True, 0
        return self._cover(np.concatenate(self.near), most, True)

    def _cover(self, front: Array, most: int, below: bool) -> tuple[bool, int]:
        """Cut the cells ``front`` until all are settled."""
        seen = 0
        while len(front):
            if seen + len(front) > most:
                return False, seen
            seen += len(front)
            out = (~self.cells.fin[front]).any(1)
            left = []
            for group in (front[out], front[~out]):
                for a in range(0, len(group), self.together):
                    best, look = self.settle(group[a : a + self.together])
                    done, near = self._done(best, look)
                    if below:
                        done &= ~near
                    elif near.any():
                        self.near.append(look.cells[near])
                    self.tops.append(
                        float(np.max(best[done], initial=-np.inf))
                    )
                    done |= self._level(look, ~done)
                    done |= self._beside(look)
                    if not done.all():
                        left.append(self.cut(look.kept(~done), best[~done]))
            front = np.concatenate(left) if left else front[:0]
            self.turn += 1
        return True, seen

    def _done(self, best: Array, look: "_Look") -> tuple[Array, Array]:
        """The cells whose ceiling settles them; and which of those reach the
        edge of the parameter space and are not known to be below the fit."""
        edge = (~look.fin).any(1)
        if self.spread:
            edge |= (look.b == 0).any(1)
        low = best < self.fit.value - _BELOW
        if self.none:
            return low, np.zeros(len(low), dtype=bool)
        done = low | (best < self.fit.value + TOLERANCE / 2)
        return done, done & edge & ~low

    # -- no maximum -----------------------------------------------------------

    def _level(self, look: "_Look", left: Array) -> Array:
        """The cells, of those ``left``, on which the log-likelihood rises all
        over along one direction, where that is what is looked for: as ``b``
        falls, or along a direction to infinity that leaves ``b`` alone."""
        out = np.zeros(len(look.fin), dtype=bool)
        at = np.flatnonzero(left)
        if not self.none or not at.size:
            return out
        some = look.kept(left)
        fin, b = some.fin, some.b
        inside = ~((~fin & (b > 0)).any(1))
        b0 = np.where(fin, b, np.inf).min(1)
        b1 = np.where(inside, np.where(fin, b, 0.0).max(1), np.inf)
        low = np.where(fin[..., None], some.mu, np.inf).min(1)
        high = np.where(fin[..., None], some.mu, -np.inf).max(1)
        ways = np.where(fin[..., None], 0.0, some.mu)
        low = np.where((ways < 0).any(1), -np.inf, low)
        high = np.where((ways > 0).any(1), np.inf, high)
        done = self._sloping(some, low, high, b0, b1)
        for zone in self.zones:
            done |= inside & zone.holds(some, b0, b1)
        # along the cell's own directions together, the way its middle lies,
        # and the directions known to come nearest to that of the point far out
        far = self.cells.law.G @ self.fit.at[:-1]
        known = [i for i, way in self.cells.ways.items() if way[-1] == 0]
        ways = self.cells.mu[known]
        turn = ways @ far / np.linalg.norm(ways, axis=1)
        own = np.where(fin[..., None], 0.0, some.mg).sum(1)
        out_there = np.where(fin[..., None], some.mg, 0.0).sum(1)
        tried = [own, out_there]
        tried += [
            np.broadcast_to(ways[k], own.shape)
            for k in np.argsort(-turn)[:_WAYS]
        ]
        for i, way in enumerate(tried):
            rest = ~done & inside
            if i < 2:
                # sums of rounded numbers: only where no group's part of the
                # direction is lost in the rounding
                size = np.abs(way)
                # (a direction's own part is right to the last digit, and 0
                # only where it is; a point's is not)
                still = (fin[..., None] | (some.mg == 0)).all(1) & (i == 0)
                terms = np.where(fin[..., None] == (i == 1), some.mg, 0.0)
                least = np.maximum(
                    _CLEAR * size.max(1, keepdims=True),
                    # (what is left where the terms all but cancel)
                    _SURE * np.abs(terms).max((1, 2))[:, None],
                )
                rest &= (still | (size > least)).all(1)
            if not rest.any():
                break
            done[rest] |= self._runs(
                some.kept(rest), way[rest], b0[rest], b1[rest]
            )
        out[at] = done
        return out

    def _sloping(
        self, look: "_Look", low: Array, high: Array, b0: Array, b1: Array
    ) -> Array:
        """Whether the slope along some direction is nowhere 0 on each cell:
        along ``b``, along the steepest way at its middle that leaves ``b``
        alone, and along both. The slope along ``(w, c)`` is a sum over the
        rows of :math:`x'w` times their slope in ``mu``, and ``c`` times that
        in ``b``, each between its least and its most."""
        law, n = self.law, self.law.n
        ranges = law.slope_ranges(low, high, b0, b1)
        mu0, at = law._middle(look.mu, look.b, look.weight)
        by_k, by_b = law._slopes_at(mu0, np.maximum(at, 1e-12))
        by_k = np.where(np.isfinite(by_k), by_k, 0.0)
        inner = (law.X.T * n) @ law.X
        try:
            way = finite_lstsq(inner, by_k.T, rcond=None)[0].T
        except np.linalg.LinAlgError:
            # (no way to try but along ``b``: the cells are cut on)
            way = np.zeros(by_k.shape)
        way = way / np.maximum(np.max(np.abs(way), 1), 1e-300)[:, None]
        up = np.where(by_b < 0, -1.0, 1.0)
        done = np.zeros(len(b0), dtype=bool)
        for w, c in (
            (0 * way, up),
            (way, 0 * up),
            (way, up / 4),
            (way / 4, up),
        ):
            if not self.spread:
                c = 0 * up
            m = w @ law.X.T
            # (what rounding can hide in it: a slope without a bound counts
            # even against that)
            lost = _ROUNDED * (np.abs(w) @ np.abs(law.X.T))
            ends = [
                np.where(x == 0, 0.0, x * r)
                for x in (m - lost, m + lost)
                for r in ranges[:2]
            ]
            least = np.minimum.reduce(ends)
            side = c[:, None]
            part = np.where(side > 0, side * ranges[2], side * ranges[3])
            part = np.where(side == 0, 0.0, part)
            whole = (np.abs(least) + np.abs(part)) @ n
            out = (least + part) @ n
            done |= np.isfinite(whole) & (out > _SURE * whole)
        return done

    def _runs(self, look: "_Look", way: Array, b0: Array, b1: Array) -> Array:
        """Whether the log-likelihood rises along the direction on which the
        groups' predictors move by ``way``, all over each cell. Its slope is
        :math:`\\sum_g |w_g|\\, e^{-|\\mu_g|} c_g` (``Law.tails``), and no
        predictor may have the sign that it does not run off to. Over
        :math:`e^{-|\\mu_j|}` of one group ``j`` each term is between bounds,
        as the difference of two predictors is linear on a cell."""
        side = np.sign(way)
        fin = look.fin[..., None]
        # -|mu| at the corners, and its slope along the cell's directions
        minus = -look.mg * side[:, None, :]
        highest = np.where(fin, minus, -np.inf).max(1)
        fits = (np.where(fin, -np.inf, minus).max(1) <= 0) | (side == 0)
        fits = (fits & ((highest <= 0) | (side == 0))).all(1)
        low, top = self.law.tails(side, np.minimum(highest, 0.0), b0, b1)
        fits &= (np.isfinite(low) & np.isfinite(top)).all(1)
        done = np.zeros(len(fits), dtype=bool)
        size = np.abs(way)
        for j in np.flatnonzero(side.any(0)):
            apart = minus - minus[..., j : j + 1]
            slope = np.where(fin, -np.inf, apart).max(1)
            most = np.where(fin, apart, -np.inf).max(1)
            least = np.where(fin, apart, np.inf).min(1)
            out_there = np.where(fin, 0, apart).min(1) < 0
            least = np.where(out_there, -np.inf, least)
            most = np.where(slope > 0, np.inf, most)
            term = np.where(low < 0, low * np.exp(most), low * np.exp(least))
            term = np.where(side == 0, 0.0, term)
            part = size * term
            whole = np.sum(np.abs(part), 1)
            done |= fits & (np.sum(part, 1) > _SURE * whole)
        return done

    def _beside(self, look: "_Look") -> Array:
        """The cells inside the ellipsoid around the fit."""
        if self.none or not (self.fit.R > 0 and self.fit.S is not None):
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
            return _found(law, at, first, None, 0)
        cells = 0
        gap: "float | None" = None
        if not _far(law, at, spread):
            search = _Search(law, at, spread, most, exact)
            settled, cells = search.run()
            at = search.fit.at
            if settled:
                gap = max(0.0, max(search.tops) - search.fit.value)
                below, more = search.below(most)
                cells += more
                if below:
                    return _found(law, at, first, gap, cells, True)
        if _far(law, at, spread):
            # it ran off: is there a maximum at all?
            begun = _out_of_rounding(law, _further(law, at, spread))
            if begun is None:
                return _found(law, at, first, None, cells)
            at = begun
            search = _Search(law, at, spread, most, exact, True)
            none, more = search.run()
            cells += more
            if none:
                at = search.fit.at
                return _found(law, at, first, None, cells, none=True)
    return _found(law, at, first, gap, cells)


def _found(
    law: Law,
    at: Array,
    first: float,
    gap: "float | None",
    cells: int,
    below: bool = False,
    none: bool = False,
) -> Cover:
    """What is said of the point ``at``."""
    with np.errstate(all="ignore"):
        value = float(law.value(at)[0])
        lost = float(law.noise(at)[0])
    proven = below and gap is not None and gap <= TOLERANCE
    # (by more than rounding can have added)
    higher = value - lost > first + TOLERANCE
    return Cover(proven, none, at, value, gap, higher, cells)


def _far(law: Law, at: Array, spread: bool) -> bool:
    """Whether a search seems to have run off. (It only decides what is looked
    for: a proof that there is a maximum, or that there is none.)"""
    if spread and at[-1] < 1e-2:
        return True
    size = at.size if spread else at.size - 1
    bend = -law.bend(at)[:size, :size]
    unit = np.sqrt(np.abs(np.diag(bend)))
    if not (np.all(np.isfinite(bend)) and np.all(unit > 0)):
        return True
    least = np.linalg.eigvalsh(bend / np.outer(unit, unit))[0]
    return bool(least < 1e-7 or np.min(unit) < 1e-4)


def _nearer(law: Law, at: Array, spread: bool) -> Array:
    """A point near the data, on the way to ``at`` far out: where the
    predictor that is least of those that run off is 2."""
    mu = law.G @ at[:-1]
    i = int(np.argmin(np.abs(mu)))
    row = law.G[i]
    way = at[:-1] - row * (row @ at[:-1]) / (row @ row)
    turn = np.abs(law.G @ way)
    turn = turn[turn > 1e-9 * max(float(np.max(turn)), 1e-300)]
    out = np.array(at)
    if turn.size and np.min(turn) > 2:
        out[:-1] = at[:-1] - way * (1 - 2 / np.min(turn))
    if spread:
        out[-1] = max(float(at[-1]), 1.0)
    return out


#: What rounding may add where a search begins that asks whether there is a
#: maximum at all. (With 1e-7 the same proof took ten times the cells that it
#: takes with 1e-8, and with 1e-6 more than there are.)
_SEEN = 1e-2 * TOLERANCE
#: The most steps back in, each to a tenth of the way: from the largest double
#: to 1 there are 308
_STEPS_IN = 330


def _out_of_rounding(law: Law, at: Array) -> "Array | None":
    """The point ``at``, or one as high nearer in on its way, where rounding
    adds less (``_SEEN``): from too far out a search cannot see which way the
    likelihood rises. (It is only where the search begins.) ``None`` where
    rounding hides that after ``_STEPS_IN`` steps too: nothing is then
    proven."""
    lost = float(law.noise(at)[0])
    least = float(law.value(at)[0]) - lost
    for _ in range(_STEPS_IN):
        if not lost > _SEEN:
            return at
        new = np.r_[0.1 * at[:-1], at[-1]]
        value = float(law.value(new)[0])
        if not value >= least:
            return at
        at, lost = new, float(law.noise(new)[0])
        # (what is as high is known better the nearer in)
        least = max(least, value - lost)
    return None


def _further(law: Law, at: Array, spread: bool) -> Array:
    """The point ``at``, or a higher one further out the way it ran."""
    best, value = at, float(law.value(at)[0] - law.noise(at)[0])
    ways = [np.r_[at[:-1], 0.0]]
    for i in range(len(law.G)):
        # on the same side of the group whose predictor is nearest 0
        row = law.G[i]
        ways.append(np.r_[at[:-1] - row * (row @ at[:-1]) / (row @ row), 0.0])
    for way in ways:
        for far in (0.5, 1.0, 3.0, 10.0):
            new = at + far * way
            there = float(law.value(new)[0] - law.noise(new)[0])
            if there > value:
                best, value = new, there
    if spread:
        for part in (0.3, 0.1, 0.01, 1e-3):
            new = np.r_[at[:-1], at[-1] * part]
            there = float(law.value(new)[0] - law.noise(new)[0])
            if there > value:
                best, value = new, there
    return best
