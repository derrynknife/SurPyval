r"""Whether a least-squares fit (``how="MSE"``) of a Weibull with an offset has
a best answer, and the proof that a fit is it, on units seen from the start.

The offset is not searched for. With ``m`` the last of the plotted ages and
``E`` the first by which a unit is known to have failed, which the offset has
to be below, every Weibull with an offset is a point of a box
(``docs/proofs/other_measures.rst``, Theorem 40):

.. math::

    s = \frac{m - E}{m - \gamma} , \qquad \lambda = \beta s , \qquad
    b = \beta \log \frac{x_k - \gamma}{\alpha}

for one of the points, the pivot ``k``. An age ``x`` has the place ``u = (m -
x) / (m - E)``: 0 at the last age and 1 at ``E``. The chance of failure by it
is :math:`1 - \exp(-\exp(b - \lambda N(s)))` with

.. math::

    N(s) = \int_{u_k}^{u} \frac{dt}{1 - s t} ,

and 0 where ``s u`` is 1 or more, which is an age that the offset has passed.
So the log of the hazard is a line in ``b`` and in ``lambda``, and the offset
runs over ``s`` from 0, infinitely far down, where the law is a Gumbel, to 1,
at ``E``. The sides of the box are the laws that the family tends to, so the
box is closed, and it is covered by cells. Over a cell each chance lies
between its values at two corners, and the sum of squares is above a parabola
with bounds of its second derivatives (Theorem 41). What no cell holds no
member has (Theorem 42).

Where the best law is on the side ``s = 0`` or ``s = 1`` there is no best
member: one nearer that side is always better.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from .concave import family_of

_Array = npt.NDArray[np.float64]

#: The most work of a look, in cells times points (and :data:`_EACH` more for
#: a cell of itself, and :data:`_A_ROUND` for each round of cuts), as a fit is
#: made and on request; and what of it is done at once
IN_A_FIT, ON_REQUEST = 4_000_000, 40_000_000
_AT_ONCE, _EACH, _A_ROUND = 60_000, 15, 3_000

#: A cell is done when no member in it is better than the best met by more
#: than this share of its sum of squares, or by this much
_SHORT = 1e-6
_NOTHING = 1e-13
#: What a law at a side of the box has to be above the best met by, as a share
#: and at the least, to be told from it
_ABOVE = 1e-9
_APART = 1e-15

#: An offset nearer than this to the age that it has to be below, as a share
#: of the range of the ages, is not told from it
_NEXT_TO = 1e-13

#: Where the search for a ``lambda`` that is too steep for every law beyond it
#: ends
_STEEP = 1e9

#: Other values of ``lambda`` to start from
_SLOW = (0.3, 1.0, 5.0)

#: The sides of the box where the best law can be: an offset that falls
#: without bound, and one at the age that it has to be below
FAR, NEAR = "far", "near"

_Pair = tuple[_Array, _Array]


class Places(NamedTuple):
    """The ages of a fit by their places ``u``, each once: the squares of
    points at one age are those of their mean, as many times, and a part
    ``rest`` that no law changes."""

    u: _Array
    #: The ages themselves, and the ``s`` of an offset at each (the first
    #: number whose product with ``u`` is 1 or more), up to 1
    ages: _Array
    corners: _Array
    #: The plotted chance of failure by each, and how many points it is of
    p: _Array
    n: _Array
    rest: float
    #: The pivot
    k: int
    #: The age that the offset has to be below, and the last of the ages
    first: float
    last: float

    @property
    def wide(self) -> float:
        return self.last - self.first

    def of(self, params: Any) -> _Array:
        """``b``, ``lambda`` and ``s`` of an offset, a scale and a shape."""
        gamma, alpha, beta = (float(v) for v in params)
        s = self.wide / (self.last - gamma)
        # (an age that the offset has come to is at 1 or more, and no other)
        come = self.ages <= gamma
        s = max([s, *self.corners[come & (self.corners <= 1.0)]])
        s = min([s, *np.nextafter(self.corners[~come], 0.0)])
        # (the age of the pivot is ``last - u wide``)
        rise = (self.last - gamma) * (1.0 - s * self.u[self.k])
        return np.array([beta * np.log(rise / alpha), beta * s, s])

    def params(self, at: _Array) -> _Array:
        """The offset, scale and shape of a member."""
        b, lam, s = (float(v) for v in at)
        gamma = self.first - self.wide * (1.0 - s) / s
        # (so near to an age that rounding would take it to the other side)
        come = self.corners <= s
        come &= self.ages < self.first
        gamma = max([gamma, *self.ages[come]])
        ahead = np.append(self.ages[~come], self.first)
        gamma = min(gamma, float(np.nextafter(np.min(ahead), -np.inf)))
        rise = self.wide / s * (1.0 - s * self.u[self.k])
        beta = lam / s
        return np.array([gamma, rise * np.exp(-b / beta), beta])


def places(x: npt.ArrayLike, p: npt.ArrayLike, first: float) -> Places | None:
    """The points ``(x, p)`` for an offset below ``first``; ``None`` where no
    age is after it."""
    ages, chances = np.asarray(x, dtype=float), np.asarray(p, dtype=float)
    last = float(np.max(ages))
    if not (np.isfinite(first) and last > first):
        return None
    each, of = np.unique(ages, return_inverse=True)
    n = np.bincount(of).astype(float)
    mean = np.bincount(of, chances) / n
    rest = float(np.sum((chances - mean[of]) ** 2))
    u = (last - each) / (last - first)
    corners = np.full(u.shape, np.inf)
    corners[u > 0] = 1.0 / u[u > 0]
    with np.errstate(invalid="ignore"):
        # (rounded down; at the last age it is 0 times infinity)
        under = corners * u < 1.0
    corners[under] = np.nextafter(corners[under], np.inf)
    # (the pivot: an age that the offset never reaches, with a chance that is
    # far from 0 and 1, so that the squares hold ``b`` at it)
    far = np.where(u < 1.0, np.abs(mean - 0.6), np.inf)
    k = int(np.argmin(far))
    return Places(u, each, corners, mean, n, rest, k, float(first), last)


# -- the chances over a cell --------------------------------------------------


def _chance(z: _Array) -> _Array:
    return -np.expm1(-np.exp(z))


def _log_hazard(p: Any) -> _Array:
    with np.errstate(divide="ignore"):
        return np.log(-np.log1p(-np.asarray(p, dtype=float)))


def _lengths(points: Places, s: _Array) -> "tuple[_Array, _Array, _Array]":
    r"""``N`` of each point for each ``s``, and its first two slopes in ``s``:
    :math:`\int j! \, t^j (1 - s t)^{-j-1} dt` from the pivot's place to the
    point's. Infinite where the offset has passed the point."""
    s = s[:, None]
    u, v = points.u[None, :], points.u[points.k]
    with np.errstate(all="ignore"):
        at_u, at_v = 1.0 / (1.0 - s * u), 1.0 / (1.0 - s * v)
        n = np.log(at_u / at_v) / s
        n1 = (u * at_u - v * at_v - n) / s
        n2 = ((u * at_u) ** 2 - (v * at_v) ** 2 - 2.0 * n1) / s
    near = s * np.max(points.u) < 0.1
    if np.any(near):
        # (by the powers of s, where the differences lose their digits)
        j = np.arange(20)[:, None, None]
        part = (u[None] ** (j + 1) - v ** (j + 1)) / (j + 1)
        power = s[None] ** j
        sums = [(part * power).sum(axis=0)]
        sums.append((part[1:] * j[1:] * power[:-1]).sum(axis=0))
        by = part[2:] * j[2:] * (j[2:] - 1)
        sums.append((by * power[:-2]).sum(axis=0))
        n, n1, n2 = (np.where(near, a, b) for a, b in zip(sums, (n, n1, n2)))
    gone = s * u >= 1.0
    n, n1, n2 = (np.where(gone, np.inf, a) for a in (n, n1, n2))
    return n, n1, n2


def _heights(points: Places, b: _Array, lam: _Array, n: _Array) -> _Array:
    """``b - lambda N``; the pivot's is ``b`` whatever ``lambda`` is."""
    with np.errstate(invalid="ignore"):
        down = lam[:, None] * n
    # (0 times infinity, at a side: both ends of what it can be are others'
    # corners)
    down = np.where(np.isnan(down), 0.0, down)
    return b[:, None] - np.where(points.u == points.u[points.k], 0.0, down)


def _squares(points: Places, at: _Array) -> _Array:
    """The sum of squares of each row of ``at``."""
    n = _lengths(points, at[:, 2])[0]
    chance = _chance(_heights(points, at[:, 0], at[:, 1], n))
    chance = np.where(np.isinf(n), 0.0, chance)
    return points.rest + ((chance - points.p) ** 2) @ points.n


def squares_at(
    x: npt.ArrayLike, p: npt.ArrayLike, gamma: float, params: Any
) -> float:
    """The sum of squares of a Weibull with an offset, by the definition.

    Examples
    --------
    >>> from surpyval.univariate.parametric.fitters import offset_squares
    >>> round(offset_squares.squares_at([3, 5], [0.5, 1], 3, [1, 1]), 4)
    0.2683
    """
    x, p = np.asarray(x, dtype=float), np.asarray(p, dtype=float)
    alpha, beta = (float(v) for v in params)
    age = np.maximum(x - float(gamma), 0.0)
    return float(np.sum((-np.expm1(-((age / alpha) ** beta)) - p) ** 2))


def _times(a: _Pair, b: _Pair) -> _Pair:
    """A range that the products of two numbers lie in."""
    each = np.stack([a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]])
    return each.min(axis=0), each.max(axis=0)


def _plus(a: _Pair, b: _Pair) -> _Pair:
    return a[0] + b[0], a[1] + b[1]


def _minus(a: _Pair) -> _Pair:
    return -a[1], -a[0]


def _between(a: _Array, b: _Array) -> _Pair:
    return np.minimum(a, b), np.maximum(a, b)


class _Cells:
    """Cells, a row each of the two ends of ``b``, ``lambda`` and ``s``, and
    what is known of the sum of squares over each."""

    def __init__(self, points: Places, cells: _Array) -> None:
        self.points, self.cells = points, cells
        u, k, p = points.u, points.k, points.p
        b0, b1, l0, l1, s0, s1 = cells.T
        self.low, self.high = _lengths(points, s0), _lengths(points, s1)
        early = u > u[k]
        z = [
            _heights(points, b0, l1, self.high[0]),
            _heights(points, b0, l0, self.low[0]),
            _heights(points, b1, l0, self.low[0]),
            _heights(points, b1, l1, self.high[0]),
        ]
        self.z = np.where(early, z[0], z[1]), np.where(early, z[2], z[3])
        #: Ages that the offset can reach in the cell, and those that it has
        #: passed in all of it
        self.part = np.isinf(self.high[0])
        gone = np.isinf(self.low[0])
        least = np.where(self.part, 0.0, _chance(self.z[0]))
        most = np.where(gone, 0.0, _chance(self.z[1]))
        out = np.maximum(np.maximum(least - p, p - most), 0.0)
        self.apart = points.n * out**2
        #: How far above that the square of one that the offset can reach is,
        #: at the most
        worst = np.maximum(np.abs(least - p), np.abs(most - p))
        worst = points.n * worst**2
        self.loose = np.where(self.part, worst - self.apart, 0.0).sum(axis=1)
        #: The least that the sum of squares can be, by the ranges (Theorem
        #: 40)
        self.least = points.rest + self.apart.sum(axis=1)

    def some(self, rows: npt.NDArray) -> "_Cells":
        out = object.__new__(_Cells)
        out.points, out.cells = self.points, self.cells[rows]
        (n, n1, n2), (m, m1, m2) = self.low, self.high
        out.low = n[rows], n1[rows], n2[rows]
        out.high = m[rows], m1[rows], m2[rows]
        out.z = self.z[0][rows], self.z[1][rows]
        out.part, out.apart = self.part[rows], self.apart[rows]
        out.least, out.loose = self.least[rows], self.loose[rows]
        return out

    def _bends(self) -> "tuple[_Array, _Array]":
        """Two numbers that each second derivative of the sum of squares, of
        the points that the offset does not reach, lies between."""
        p, count, part = self.points.p, self.points.n, self.part

        def free(a: _Array) -> _Array:
            return np.where(part, 0.0, a)

        lam = self.cells[:, 2:3], self.cells[:, 3:4]
        n, n1, n2 = (
            _between(free(a), free(b)) for a, b in zip(self.low, self.high)
        )
        H = np.exp(free(self.z[0])), np.exp(free(self.z[1]))
        ends = H[0] * np.exp(-H[0]), H[1] * np.exp(-H[1])
        # (the density of the log of the life: highest where H is 1)
        top = (H[0] < 1.0) & (H[1] > 1.0)
        g = (
            np.minimum(*ends),
            np.where(top, np.exp(-1.0), np.maximum(*ends)),
        )
        off = -np.expm1(-H[0]) - p, -np.expm1(-H[1]) - p
        bent = _times(off, _times(g, (1.0 - H[1], 1.0 - H[0])))
        by_slopes = _plus((g[0] ** 2, g[1] ** 2), bent)
        by_bend = _times(off, g)
        one = np.ones_like(H[0])
        slopes = [(one, one), _minus(n), _minus(_times(lam, n1))]
        bends = {(1, 2): _minus(n1), (2, 2): _minus(_times(lam, n2))}
        low = np.zeros((len(part), 3, 3))
        high = np.zeros((len(part), 3, 3))
        for i in range(3):
            for j in range(i, 3):
                both = _times(slopes[i], slopes[j])
                if i == j:
                    both = np.maximum(both[0], 0.0), both[1]
                each = _times(by_slopes, both)
                if (i, j) in bends:
                    each = _plus(each, _times(by_bend, bends[i, j]))
                for out, v in zip((low, high), each):
                    out[:, i, j] = out[:, j, i] = 2.0 * free(v) @ count
        return low, high

    def parabola(self) -> "tuple[_Array, _Array, _Array]":
        """What the sum of squares is above, by a parabola at the middle
        (Theorem 41, 2); what each side has to do with how far below it that
        is; and two numbers that its slope in ``s`` lies between."""
        points, part, cells = self.points, self.part, self.cells
        middle = 0.5 * (cells[:, 0::2] + cells[:, 1::2])
        half = 0.5 * (cells[:, 1::2] - cells[:, 0::2])
        n, n1, _ = (
            np.where(part, 0.0, a) for a in _lengths(points, middle[:, 2])
        )
        lam = middle[:, 1:2]
        H = np.exp(middle[:, 0:1] - lam * n)
        off = np.where(part, 0.0, -np.expm1(-H) - points.p)
        by = np.stack([np.ones_like(n), -n, -lam * n1], axis=-1)
        g = points.n * H * np.exp(-H)
        slope = 2.0 * np.einsum("ij,ijk->ik", off * g, by)
        here = points.rest + off**2 @ points.n
        here = here + np.where(part, self.apart, 0.0).sum(axis=1)

        low, high = self._bends()
        # In halves of the sides
        unit = half[:, :, None] * half[:, None, :]
        M, D = 0.5 * (low + high) * unit, 0.5 * (high - low) * unit
        q, each = slope * half, np.arange(3)
        T = M.copy()
        T[:, each, each] -= D.sum(axis=2)
        known = np.all(np.isfinite(T), axis=(1, 2))
        T[~known] = 0.0
        mu = np.maximum(-np.linalg.eigvalsh(T)[:, 0], 0.0)
        # (and what rounding can have made of the eigenvalue)
        mu = mu + 1e-14 * np.abs(T).sum(axis=(1, 2))
        T[:, each, each] += mu[:, None]
        e = np.zeros_like(q)
        for _ in range(12):
            # (any e gives a bound: this comes near the lowest place)
            for j in range(3):
                rest = q[:, j] + np.einsum("ij,ij->i", T[:, j], e)
                rest = rest - T[:, j, j] * e[:, j]
                flat = ~(T[:, j, j] > 0)
                e[:, j] = np.where(
                    flat,
                    -np.sign(rest),
                    np.clip(-rest / np.where(flat, 1.0, T[:, j, j]), -1, 1),
                )
        Te = np.einsum("ijk,ik->ij", T, e)
        r = q + Te
        least = here + (q * e).sum(axis=1) + 0.5 * (e * Te).sum(axis=1)
        least = least - (np.abs(r) + r * e).sum(axis=1) - 1.5 * mu
        least = np.where(known & np.isfinite(least), least, -np.inf)
        costs = D.sum(axis=2) + np.maximum(-M[:, each, each], 0.0)
        # (the chance at an age that the offset can reach is settled by how
        # near it is, but next to a shape of 0 by the shape)
        by_s = (cells[:, 2] > 0) & (1.0 - cells[:, 4] > _NEXT_TO)
        # (half the way to s = 1 takes this share of it off)
        share = -np.expm1(-np.log(2.0) * cells[:, 2])
        costs[:, 2] += np.where(by_s, share * self.loose, 0.0)
        share = np.where(cells[:, 2] > 0, 0.0, np.minimum(cells[:, 3], 1.0))
        costs[:, 1] += share * self.loose
        costs[~known] = np.nan

        far = np.maximum(np.abs(low[:, 2]), np.abs(high[:, 2])) * half
        off_by = far.sum(axis=1)
        down, up = slope[:, 2] - off_by, slope[:, 2] + off_by
        down = np.where(np.any(part, axis=1), -np.inf, down)
        return least, costs, np.stack([down, up + self._beside()], axis=1)

    def _beside(self) -> _Array:
        """The most that the squares of the points that the offset can reach
        add to the slope in ``s`` (Theorem 42, 4)."""
        points, part = self.points, self.part
        _, b1, l0, l1, s0, _ = self.cells.T
        rising = part & (points.p > 0.0)
        some = np.any(rising, axis=1)
        if not np.any(some):
            return np.zeros(len(part))
        v = points.u[points.k]
        at_first = np.all(~rising | (points.u == 1.0), axis=1)
        with np.errstate(all="ignore"):
            most = l1 * np.exp(b1) * (1.0 - s0) ** (l0 - 1.0)
            most = most / (s0 * (1.0 - v) ** l0)
        most = np.where((l0 >= 1.0) & (s0 > 0.0) & at_first, most, np.inf)
        weight = 2.0 * np.where(rising, points.p, 0.0) @ points.n
        return np.where(some, weight * np.where(some, most, 0.0), 0.0)


# -- the lowest member met ----------------------------------------------------


def _slopes(points: Places, at: _Array) -> "tuple[float, _Array, _Array]":
    """The sum of squares at one law, its slopes and its second derivatives,
    where the offset is at no point."""
    n, n1, n2 = (a[0] for a in _lengths(points, at[2:3]))
    gone = np.isinf(n)
    n, n1, n2 = (np.where(gone, 0.0, a) for a in (n, n1, n2))
    H = np.exp(at[0] - at[1] * n)
    off = np.where(gone, 0.0, -np.expm1(-H)) - points.p
    g = np.where(gone, 0.0, H * np.exp(-H))
    value = points.rest + float(off**2 @ points.n)
    off = points.n * off
    by = np.stack([np.ones_like(n), -n, -at[1] * n1], axis=1)
    slope = 2.0 * (off * g) @ by
    bend = points.n * g**2 + off * g * (1.0 - H)
    bend = 2.0 * (by.T * bend) @ by
    bend[1, 2] -= 2.0 * float(np.sum(off * g * n1))
    bend[2, 1] = bend[1, 2]
    bend[2, 2] -= 2.0 * float(np.sum(off * g * at[1] * n2))
    return value, slope, bend


def _polished(
    points: Places, at: _Array, side: bool = False
) -> "tuple[float, _Array]":
    """The lowest law that steps of Newton reach from ``at``, on its side
    alone if ``side``, and its sum of squares."""
    free = np.arange(2 if side else 3)
    now = np.array(at, dtype=float)
    value = float(_squares(points, now[None, :])[0])
    damping = 1e-6
    for _ in range(200):
        _, slope, bend = _slopes(points, now)
        if not np.all(np.isfinite(bend)):
            break
        q, B = slope[free], bend[np.ix_(free, free)]
        size = np.maximum(np.abs(np.diag(B)), 1e-300)
        unit = 1.0 / np.sqrt(size)
        ev, V = np.linalg.eigh(B * unit[:, None] * unit[None, :])
        step = np.zeros(3)
        lift = np.maximum(np.abs(ev), 1e-14) + damping
        step[free] = -unit * (V @ ((V.T @ (q * unit)) / lift))
        # (inside the box, at most most of the way to its side)
        room = 1.0
        for j, (low, high) in ((1, (0.0, np.inf)), (2, (0.0, 1.0))):
            to = high if step[j] > 0 else low
            if j in free and step[j] != 0 and np.isfinite(to):
                room = min(room, 0.9 * abs((to - now[j]) / step[j]))
        new = now + room * step
        there = float(_squares(points, new[None, :])[0])
        if there < value:
            done = value - there <= 1e-15 * value
            now, value = new, there
            damping = max(0.1 * damping, 1e-12)
            if done:
                break
        elif damping > 1e6:
            break
        else:
            damping *= 10.0
    return value, now


class Look(NamedTuple):
    """What a look over every Weibull with an offset found."""

    #: Whether one has the least sum of squares; ``None`` where not settled
    exists: "bool | None"
    #: The least sum of squares met: that of ``params``, where there are any
    squares: float
    #: The offset, scale and shape that have it; ``None`` where the law that
    #: has it is at a side
    params: "_Array | None"
    #: No member's sum is below that by more than this; ``None`` where that
    #: is not settled
    short_by: "float | None"
    #: The side that the law that has it is at, if it is at one
    side: str = ""
    #: Whether it is not settled because a simpler law, a step or a level one,
    #: is as near the points
    tied: bool = False
    #: Whether it is not settled because the sum of squares of the answer, or
    #: of the fit in hand, did not agree with it when that was worked out a
    #: second time (by the look for points seen through windows)
    unsure: bool = False


def _lowest_met(points: Places, starts: "list[_Array]") -> Any:
    """The lowest law reached from ``starts``, also along the two sides, its
    sum of squares, and the side it is at."""
    found = []
    lifted = np.any(points.p[points.u == 1.0] > 0)
    for at in starts:
        if not np.all(np.isfinite(at)):
            continue
        for side, s in (("", at[2]), (FAR, 0.0), (NEAR, 1.0)):
            if not side and not (at[1] > 0 and 0.0 < s < 1.0):
                continue
            from_ = np.array([at[0], max(at[1], 1e-3), s])
            value, there = _polished(points, from_, bool(side))
            if not (np.isfinite(value) and there[1] > 0):
                continue
            if side == NEAR and there[1] < 1.0 and lifted:
                # (an offset a little before that one is better: Theorem 42,
                # 5; it can be by less than rounding)
                value, there = _a_little_before(points, there)
                side = ""
            found.append((value, side, there))
    if not found:
        return None
    # (with the offset at an age at which nobody had failed the sum can have
    # a corner, as that age's chance leaves 0 there as a power: those next to
    # the lowest)
    _, _, there = min(found, key=_first)
    corners = np.sort(points.corners[points.corners < 1.0])
    j = int(np.searchsorted(corners, there[2]))
    for s in corners[max(j - 1, 0) : j + 2]:
        value, at = _polished(points, np.array([*there[:2], s]), True)
        if np.isfinite(value) and at[1] > 0:
            found.append((value, "", at))
    least = min(value for value, _, _ in found)
    # (a side, where it is as low: a search inside only comes near it)
    close = least + _ABOVE * least + _APART
    near = [one for one in found if one[0] <= close]
    return next((one for one in near if one[1]), min(near, key=_first))


def _a_little_before(points: Places, at: _Array) -> "tuple[float, _Array]":
    """The best of some laws like the one ``at`` the side ``s = 1``, with an
    offset before that."""
    laws = np.repeat(at[None, :], 29, axis=0)
    laws[:, 2] = 1.0 - 10.0 ** np.arange(-15, -0.5, 0.5)
    values = _squares(points, laws)
    j = int(np.argmin(values))
    return _polished(points, laws[j])


def _first(one: Any) -> float:
    return float(one[0])


def _flat_or_steep(points: Places) -> float:
    """The least sum of squares of the laws at the other sides of the box: a
    step, 0 before an age and 1 after it with any chance at it, and one chance
    at each age after some offset."""
    u, p, n = points.u, points.p, points.n

    def level(some: npt.NDArray[np.bool_]) -> float:
        mean = np.average(p[some], weights=n[some])
        return float(n[some] @ (p[some] - mean) ** 2)

    lowest = level(u > -1.0)
    for at in u:
        before = float(n[u > at] @ p[u > at] ** 2)
        after = float(n[u < at] @ (1.0 - p[u < at]) ** 2)
        lowest = min(lowest, before + after)
        if at >= 1.0:
            # (the offset at this age, where the chance is any up to the one
            # after it; or before it, which a later turn of this loop or the
            # first line has)
            lowest = min(lowest, before + level(u < at))
    return points.rest + lowest


def _if_steep(points: Places, lam: float) -> float:
    """A sum of squares that no law with ``lambda`` of ``lam`` or more is
    below (Theorem 41a): between two ages the log of the hazard rises by
    ``lambda`` times the distance of their places or more, so it is far below
    0 before some age and far above 0 after it."""
    u, p = points.u, points.p
    gap = lam * (u[:, None] - u[None, :])
    lowest = np.inf
    for m in range(u.size + 1):
        # (it is 0 or less at the first ``m`` ages, and above 0 at the others)
        low = -gap[:m, m - 1] if m else np.zeros(0)
        high = gap[m, m:] if m < u.size else np.zeros(0)
        half = 0.5 * gap[m - 1, m] if 0 < m < u.size else 0.0
        before, after = points.n[:m], points.n[m:]
        for a, b in ((half, 0.0), (0.0, half)):
            over = np.maximum(p[:m] - _chance(low - a), 0.0)
            under = np.maximum(_chance(high + b) - p[m:], 0.0)
            value = before @ over**2 + after @ under**2
            lowest = min(lowest, float(value))
    return points.rest + lowest


def _box(points: Places, above: float) -> "_Array | None":
    """The ends of ``b``, ``lambda`` and ``s`` that every law not ``above``
    lies between (Theorem 41a); ``None`` where none were found."""
    p = points.p[points.k]
    wide = np.sqrt(above / points.n[points.k]) * (1.0 + 1e-12)
    low, high = _log_hazard(np.clip([p - wide, p + wide], 0.0, 1.0))
    lam = 4.0
    while not _if_steep(points, lam) >= above:
        lam *= 2.0
        if lam > _STEEP:
            return None
    n = _lengths(points, np.ones(1))[0][0]
    # (what each age's chance is at the least for a large b, and at the most
    # for a small one, whatever the offset is: N is furthest from 0 at s = 1)
    for sign in (1.0, -1.0):
        if np.isfinite(high if sign > 0 else low):
            continue
        b = sign * 4.0
        while True:
            with np.errstate(invalid="ignore"):
                away = lam * np.maximum(sign * n, 0.0)
            chance = _chance(b - sign * away)
            off = np.maximum(sign * (chance - points.p), 0.0)
            if points.rest + points.n @ off**2 >= above:
                break
            b *= 2.0
            if abs(b) > _STEEP**2:
                return None
        low, high = (low, b) if sign > 0 else (b, high)
    return np.array([low, high, 0.0, lam, 0.0, 1.0])


def _halved(cells: _Array, costs: _Array) -> _Array:
    """The cells cut in two, each across the side that costs the most, or the
    widest where that is not known."""
    low, high = cells[:, 0::2], cells[:, 1::2]
    wide = (high - low) / np.maximum(1.0, np.abs(low) + np.abs(high))
    known = np.all(np.isfinite(costs), axis=1)
    k = np.argmax(np.where(known[:, None], costs, wide), axis=1)
    i = np.arange(len(cells))
    middle = 0.5 * (low[i, k] + high[i, k])
    lower, upper = cells.copy(), cells.copy()
    lower[i, 2 * k + 1] = middle
    upper[i, 2 * k] = middle
    return np.concatenate([lower, upper])


def _cover(
    points: Places, best: Any, most: float
) -> "tuple[bool, _Array | None, float]":
    """Whether the box is covered by cells none of which holds a member that
    is better than ``best``, or else a better law that was met; and the work
    that it took."""
    squares, side, _ = best
    goal = squares - _SHORT * squares - _NOTHING
    above = squares + _ABOVE * squares + _APART
    box = _box(points, above)
    if box is None:
        return False, None, 0.0
    # (cut where the offset comes to an age, where the sum has its corners)
    cuts = np.unique([0.0, *points.corners[points.corners < 1.0], 1.0])
    left = np.repeat(box[None, :], cuts.size - 1, axis=0)
    left[:, 4], left[:, 5] = cuts[:-1], cuts[1:]
    lifted = bool(np.any(points.p[points.u == 1.0] > 0))
    each = points.u.size + _EACH
    work, at_once = 0.0, max(1, _AT_ONCE // points.u.size)
    while len(left):
        now, left = left[-at_once:], left[:-at_once]
        work += now.shape[0] * each + _A_ROUND
        if work > most:
            return False, None, work
        cells = _Cells(points, now)
        # (at s = 1 with a shape below 1 there is no best: Theorem 42, 5)
        last = (now[:, 5] == 1) & ~(lifted & (now[:, 3] < 1.0))
        at_side = (now[:, 2] == 0) | (now[:, 4] == 0) | last
        need = np.where(at_side | bool(side), above, goal)
        open_ = ~(cells.least >= need)
        costs = np.full((len(now), 3), np.nan)
        rows = np.flatnonzero(open_)
        if rows.size:
            least, costs[rows], slope = cells.some(rows).parabola()
            done = least >= need[rows]
            if side:
                # (a member with another offset is better than each in it)
                done |= (slope[:, 0] > 0) | (slope[:, 1] < 0)
            open_[rows[done]] = False
            there = _lower_in(points, now[rows[~done]], squares)
            if there is not None:
                return False, there, work
        if np.any(open_):
            cut = _halved(now[open_], costs[open_])
            left = np.concatenate([left, cut])
    return True, None, work


def _lower_in(
    points: Places, cells: _Array, squares: float
) -> "_Array | None":
    """A law in the middle of a cell, or of its end at a side or at an offset
    that is one of the ages, that is lower than ``squares``."""
    if not len(cells):
        return None
    middle = 0.5 * (cells[:, 0::2] + cells[:, 1::2])
    at = [middle]
    for column, s in ((4, 0.0), (5, 1.0)):
        ends = middle[cells[:, column] == s]
        ends[:, 2] = s
        at.append(ends)
    ends = middle[np.isin(cells[:, 4], points.corners)]
    ends[:, 2] = cells[np.isin(cells[:, 4], points.corners), 4]
    at.append(ends)
    laws = np.concatenate(at)
    values = _squares(points, laws)
    j = int(np.argmin(values))
    if values[j] < squares - 0.1 * (_SHORT * squares + _NOTHING):
        return laws[j]
    return None


def look(
    points: Places, params: Any = None, most: float = IN_A_FIT
) -> "Look | None":
    """The least sum of squares of the Weibulls with an offset, from the one
    at ``params`` (the offset first) if there is one; ``None`` where none was
    met. With no work allowed it is the lowest that was met."""
    b = float(_log_hazard(np.clip(points.p[points.k], 0.02, 0.98)))
    starts = [np.array([b, 2.0, 0.5])]
    if params is not None:
        with np.errstate(all="ignore"):
            starts.append(points.of(params))
    best = _lowest_met(points, starts)
    others = _flat_or_steep(points)
    if best is None or _as_low(others, best[0]):
        # (it may be in a poor valley)
        best = _from_elsewhere(points, best, b, others, most)
    if best is None:
        return None
    work = 0.0
    for _ in range(20):
        value, side, at = best
        own = None if side else points.params(at)
        open_ = Look(None, value, own, None, side)
        if most <= 0:
            # (only the lowest was asked for)
            return open_
        if _as_low(others, value):
            # (nothing is shown of these)
            return open_._replace(tied=True)
        covered, lower, more = _cover(points, best, most - work)
        work += more
        if covered:
            short_by = _SHORT * value + _NOTHING
            return Look(not side, value, own, short_by, side)
        if lower is None:
            return open_
        found = _lowest_met(points, [lower])
        if found is None or not found[0] < value:
            return open_
        best = found
    return open_


def _as_low(others: float, value: float) -> bool:
    return others <= value + _ABOVE * value + _APART


def _from_elsewhere(
    points: Places, best: Any, b: float, others: float, most: float
) -> Any:
    """The lowest law met from some more starts than led to ``best``, or, if
    that is no lower than a step or a level law, in the cells that can hold
    one that is; those are given a tenth of the work."""
    starts = [np.array([b, v, s]) for v in _SLOW for s in (0.1, 0.9)]
    found = _lowest_met(points, starts)
    if best is None or found is not None and found[0] < best[0]:
        best = found
    if best is None or most <= 0 or not _as_low(others, best[0]):
        return best
    under = others - 2.0 * (_SHORT * others + _NOTHING)
    if under <= points.rest + _NOTHING:
        return best
    _, lower, _ = _cover(points, (under, "", None), 0.1 * most)
    if lower is None:
        return best
    return _lowest_met(points, [lower]) or best


def towards(side: str, first: float) -> str:
    """What the best Weibulls with an offset below ``first`` come ever nearer
    to, where the best law is at a ``side``, as the end of a sentence.

    Examples
    --------
    >>> from surpyval.univariate.parametric.fitters import offset_squares
    >>> offset_squares.towards("far", 3.0)
    'gamma falls without bound and it is a Gumbel'
    """
    if side == FAR:
        return "gamma falls without bound and it is a Gumbel"
    return (
        f"gamma rises to {first:.6g}, the first age by which a unit is known "
        "to have failed"
    )


def is_taken(dist: Any) -> bool:
    """Whether ``dist`` is a Weibull."""
    return family_of(dist) == "Weibull_"


def best_offset(
    dist: Any,
    x: npt.ArrayLike,
    p: npt.ArrayLike,
    first: float,
    params: Any = None,
    most: float = IN_A_FIT,
) -> "Look | None":
    """The best least-squares fit of ``dist`` with an offset below ``first``
    to the points ``(x, p)``, from ``params`` (the offset first) if there are
    any; ``None`` for a family that this is not known for.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters.offset_squares import (
    ...     best_offset,
    ... )
    >>> x = [3.0, 5.0, 6.0, 8.0, 9.0, 13.0]
    >>> p = [0.15, 0.31, 0.46, 0.62, 0.77, 0.9]
    >>> found = best_offset(sp.Weibull, x, p, 3.0)
    >>> found.exists, found.params.round(3)
    (True, array([0.297, 7.57 , 1.859]))

    The squares here fall for as long as the offset does, towards a Gumbel:

    >>> p = [0.15, 0.2, 0.25, 0.35, 0.45, 0.95]
    >>> found = best_offset(sp.Weibull, x, p, 3.0)
    >>> found.exists, found.side
    (False, 'far')
    """
    if not is_taken(dist):
        return None
    points = places(x, p, first)
    if points is None:
        return None
    with np.errstate(all="ignore"):
        # (ends of cells at which a hazard is 0 or infinite)
        found = look(points, params, most)
    if found is None or found.params is None:
        return found
    # The offset that is best can be nearer to ``first`` than a number can
    # tell: what is said is of the one that is given back
    own = squares_at(x, p, found.params[0], found.params[1:])
    if found.short_by is not None:
        above = max(own - found.squares, 0.0)
        found = found._replace(short_by=found.short_by + above)
    return found._replace(squares=own)
