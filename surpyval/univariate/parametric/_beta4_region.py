r"""The likelihood region of a ``Beta4`` fitted to failures at known ages, as
a set of pairs of ends of the support, and the extreme of a function over it.

*The region over two numbers.* With both ends ``a`` and ``b`` given the
log-likelihood is strictly concave in the two shapes: the shapes that are
within a given level are one convex set, about the best ones, which are the
root of ``E log y = s``, ``E log (1 - y) = t`` (``best_shapes``). So the piece
of the region that holds the estimate stands over the piece of
``{(a, b): P(a, b) >= level}`` that does, ``P`` the log-likelihood with the
best shapes put in, and the extreme of a function over the first is the
extreme over the second of its extreme over a convex set of shapes. (Theorems
1 and 5 of ``docs/proofs/beta4_ends.rst``.)

*What is done.* The piece over the ends is laid out on a grid
(``Region.lay_out``), and the edge of the set of shapes at each pair of ends
in a number of directions. A function that rises in one shape has its extreme
on that edge. From each pair of ends at which it is further out than at the
pairs next to it, the four conditions of an extreme are solved
(``Region.solve``); the furthest that they come to is the bound.

*When it is taken.* Only if the conditions hold there, the second-order one
among them, the place is inside the piece, and no point of the grid goes
further. A part of the piece too thin for that grid is looked for on one 16
times as dense, on which a best member is worked out at every point
(``_thin``). That nothing goes further between the points of that is checked
by the grid and not proven. Where the furthest point of the grid is at an end
of it (a support on its way to infinity, or next to an observation) the
question is left to ``ParametricSearches``.

*Which piece.* The one that the searches take: the ends of the support no
closer to an observation than the ridge before the unbounded likelihood there
(``ParametricSearches._lr_ridges``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.ndimage import label
from scipy.special import betainc, betaincinv, digamma, gammaln

#: Pairs of ends a side of the grid, of which the piece is laid out twice
_GRID = 40
#: The same for the grid that says which pairs of ends are in the piece, on
#: which a part too thin for the other is looked for
_FINE = 160
#: How far the grid goes, in ranges of the data
_FAR = 1e3
#: Directions in which the edge of the shapes is found at a pair of ends
_TURNS = 24
#: Points on each edge of the box of the ends: a part of the piece that runs
#: out to an edge can be thinner than the grid
_ON_EDGE = 400
#: A ridge no higher than this many times the critical value is too near it
#: for a bound on a parameter to be told from the edge
_CLEAR = 1.05
#: The steps of the differences that slopes are taken by, in the logs of the
#: shapes and of the distances of the ends
_BY = 1e-5
_BY_SECOND = 1e-4
#: A point of the grid that is this much further than the solved extreme, as
#: a part of the way from the estimate, says that the extreme is another
_FURTHER = 1e-9
#: How far a point of the grid can be from the furthest near it, as a part of
#: the way from the estimate
_GRID_MISSES = 0.02
_LEAST_FAILURES = 5


def _trigamma(x: Any) -> Any:
    """The slope of ``digamma``, to about 1e-13 of itself: by its series from
    8 on, and to there by its recurrence. (``zeta(2, x)`` takes ten times as
    long, and here it only steers the steps.)"""
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    for _ in range(8):
        small = x < 8.0
        if not small.any():
            break
        out = out + np.where(small, 1.0 / (x * x), 0.0)
        x = np.where(small, x + 1.0, x)
    v = 1.0 / (x * x)
    series = 1 / 6 - v * (
        1 / 30 - v * (1 / 42 - v * (1 / 30 - v * (5 / 66 - v * 691 / 2730)))
    )
    return out + 1.0 / x + 0.5 * v + series * v / x


def best_shapes(
    s: npt.NDArray, t: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    """The shapes of the Beta with the means ``s`` of ``log y`` and ``t`` of
    ``log(1 - y)``, by Newton's steps: the best for a sample with those means.

    Examples
    --------
    >>> from surpyval.univariate.parametric._beta4_region import best_shapes
    >>> from scipy.special import digamma
    >>> s, t = digamma(2.0) - digamma(5.0), digamma(3.0) - digamma(5.0)
    >>> [round(float(v), 9) for v in best_shapes(s, t)]
    [2.0, 3.0]
    """
    low, high = np.exp(s), np.exp(t)
    left = np.maximum(1.0 - low - high, 1e-300)
    a, b = 0.5 + low / (2.0 * left), 0.5 + high / (2.0 * left)
    for _ in range(60):
        both = _trigamma(a + b)
        fa = s - digamma(a) + digamma(a + b)
        fb = t - digamma(b) + digamma(a + b)
        haa, hbb = _trigamma(a) - both, _trigamma(b) - both
        size = haa * hbb - both * both
        da = (hbb * fa + both * fb) / size
        db = (haa * fb + both * fa) / size
        # (no step to 0 or below)
        most = np.maximum(np.maximum(-da / a, -db / b), 1e-9)
        by = np.minimum(1.0, 0.9 / most)
        a, b = a + by * da, b + by * db
        if not np.max(np.abs(da) / a + np.abs(db) / b) > 1e-11:
            break
    return a, b


def _log_beta(a: Any, b: Any) -> Any:
    return gammaln(a) + gammaln(b) - gammaln(a + b)


class Sample:
    """Failures at the ages ``x``, ``n`` at each, and the log-likelihood of
    ``u``: the logs of the shapes and of the distances of the ends from the
    data."""

    def __init__(self, x: npt.NDArray, n: npt.NDArray) -> None:
        self.x, self.n = x, n
        self.total = float(n.sum())
        self.first, self.last = float(x.min()), float(x.max())
        self.spread = self.last - self.first

    def params(self, u: npt.NDArray) -> npt.NDArray:
        """The parameters at ``u``, whose last axis they are along."""
        v = np.exp(u)
        return np.stack(
            [
                v[..., 0],
                v[..., 1],
                self.first - v[..., 2],
                self.last + v[..., 3],
            ],
            axis=-1,
        )

    def of(self, params: npt.NDArray) -> npt.NDArray:
        alpha, beta, a, b = params
        return np.log([alpha, beta, self.first - a, b - self.last])

    def means(self, a: Any, b: Any) -> tuple[Any, Any, Any]:
        """The means of ``log y`` and ``log(1 - y)`` with the ends ``a`` and
        ``b``, and the log of the width."""
        a, b = np.asarray(a), np.asarray(b)
        width = np.log(b - a)
        s = np.log(self.x - a[..., None]) @ self.n / self.total - width
        t = np.log(b[..., None] - self.x) @ self.n / self.total - width
        return s, t, width

    def log_lik(self, alpha: Any, beta: Any, means: Any) -> Any:
        s, t, width = means
        each = (alpha - 1.0) * s + (beta - 1.0) * t - width
        return self.total * (each - _log_beta(alpha, beta))

    def slope(self, u: npt.NDArray) -> tuple[float, npt.NDArray]:
        """The log-likelihood at ``u``, and its slopes there."""
        alpha, beta, a, b = self.params(u)
        s, t, width = self.means(a, b)
        both, w = digamma(alpha + beta), b - a
        each = (alpha + beta - 1.0) / w
        to_a = -(alpha - 1.0) * float(self.n @ (1.0 / (self.x - a))) + (
            self.total * each
        )
        to_b = (beta - 1.0) * float(self.n @ (1.0 / (b - self.x))) - (
            self.total * each
        )
        slopes = [
            self.total * alpha * (s + both - digamma(alpha)),
            self.total * beta * (t + both - digamma(beta)),
            -(self.first - a) * to_a,
            (b - self.last) * to_b,
        ]
        return float(self.log_lik(alpha, beta, (s, t, width))), np.array(
            slopes
        )


def _differences(
    f: Callable[[npt.NDArray], Any], u: npt.NDArray, by: float, free: list[int]
) -> npt.NDArray:
    """The slopes of ``f``, a number or a row of them, in the ``free`` of
    ``u``."""
    out = []
    for i in free:
        up, down = u.copy(), u.copy()
        up[i] += by
        down[i] -= by
        out.append((np.asarray(f(up)) - np.asarray(f(down))) / (2.0 * by))
    return np.array(out)


class Region:
    """The piece of the likelihood region of ``sample`` that holds ``at``
    (the ``u`` of the estimate), at the log-likelihood ``level``.

    ``held`` are the ends of the support that are given (2 for ``a``, 3 for
    ``b``), and ``nearest`` the least distance of each from the data."""

    def __init__(
        self,
        sample: Sample,
        at: npt.NDArray,
        level: float,
        held: set[int],
        nearest: tuple[float, float],
    ) -> None:
        self.sample, self.at, self.level = sample, at, level
        self.free = [i for i in range(4) if i not in held]
        self.held = held
        self.nearest = nearest
        self.spread_of: tuple[Any, Any] = (None, None)
        self.ok = self.lay_out()

    # -- the piece over the ends ------------------------------------------

    def _heights(self, low: npt.NDArray, high: npt.NDArray) -> Any:
        # (a mean for each end, and the width alone is of both)
        x, share = self.sample.x, self.sample.n / self.sample.total
        a = self.sample.first - np.exp(low)
        b = self.sample.last + np.exp(high)
        width = np.log(b - a[:, None])
        s = (np.log(x - a[:, None]) @ share)[:, None] - width
        t = np.log(b[:, None] - x) @ share - width
        means = s, t, width
        alpha, beta = best_shapes(means[0], means[1])
        return means, alpha, beta, self.sample.log_lik(alpha, beta, means)

    def _axis(
        self, which: int, low: float, high: float, size: int
    ) -> npt.NDArray:
        """The points of the grid for one end, the estimate's among them."""
        at = self.at[2 + which]
        if 2 + which in self.held:
            return np.array([at])
        points = np.linspace(low, high, size)
        points[np.argmin(np.abs(points - at))] = at
        return points

    def _taken(self, box: list, size: int) -> tuple | None:
        """The grid of ``size`` pairs of ends a side over ``box``: its axes,
        which of its points are in the piece, and what ``_heights`` gives;
        ``None`` where the region has points there that are not joined to the
        estimate's."""
        axes = [self._axis(k, box[k][0], box[k][1], size) for k in (0, 1)]
        means, alpha, beta, height = self._heights(*axes)
        if not np.all(np.isfinite(height)):
            return None
        i, j = (
            int(np.flatnonzero(axes[k] == self.at[2 + k])[0]) for k in (0, 1)
        )
        inside = height >= self.level
        inside[i, j] = True
        parts, many = label(inside, structure=np.ones((3, 3)))
        if many != 1:
            return None
        return axes, inside, (*means, alpha, beta, height)

    def lay_out(self) -> bool:
        """The grids over the piece: a fine one over all that the ends may
        be, and again over the part that the piece takes, for which pairs of
        ends are in it; and one on which the shapes are gone through.
        ``False`` where the region has another piece beside it, or a grid
        cannot hold it."""
        far = np.log(_FAR * self.sample.spread)
        box = [
            [np.log(max(near, 1e-300)), max(far, self.at[2 + k] + 1.0)]
            for k, near in enumerate(self.nearest)
        ]
        self.box = [tuple(ends) for ends in box]
        for _ in range(3):
            found = self._taken(box, _FINE)
            if found is None:
                return False
            axes, piece, heights = found
            self.fine = self._middles(axes, piece, heights)
            for k, axis in enumerate(axes):
                taken = np.flatnonzero(piece.any(axis=1 - k))
                box[k] = [
                    axis[max(taken[0] - 1, 0)],
                    axis[min(taken[-1] + 1, axis.size - 1)],
                ]
        found = self._taken(box, _GRID)
        if found is None:
            return False
        self.axes, self.piece, heights = found
        axes, piece = self.axes, self.piece
        rows, cols = np.nonzero(piece)
        self.where = rows, cols
        picked = [v[piece] for v in heights]
        self.points = self._edge_of_shapes(
            axes[0][rows], axes[1][cols], *picked
        )
        self.on_edges = self._along_edges()
        every = [self.points] + [points for _, points in self.on_edges]
        return all(bool(np.all(np.isfinite(points))) for points in every)

    def _middles(
        self, axes: list, piece: npt.NDArray, heights: tuple
    ) -> tuple:
        """The best shapes at the points of the fine grid that are in the
        piece, how far the level lets them move, and the points' places."""
        rows, cols = np.nonzero(piece)
        alpha, beta, height = (v[piece] for v in heights[-3:])
        both = _trigamma(alpha + beta)
        haa = self.sample.total * (_trigamma(alpha) - both)
        hbb = self.sample.total * (_trigamma(beta) - both)
        hab = -self.sample.total * both
        u = np.stack(
            [np.log(alpha), np.log(beta), axes[0][rows], axes[1][cols]],
            axis=-1,
        )
        drop = np.maximum(height - self.level, 0.0)
        return u, (alpha, beta), (haa, hbb, hab), drop, (rows, cols, piece)

    def _spread_of(
        self, g: Callable[[npt.NDArray], npt.NDArray]
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
        """``g`` at the best shapes for the points of the fine grid, how much
        more it is at the most within the level by its slopes there, and the
        step of the logs of the shapes that goes there."""
        u, shapes, (haa, hbb, hab), drop, _ = self.fine
        slopes = []
        for i in (0, 1):
            up, down = u.copy(), u.copy()
            up[:, i] += _BY
            down[:, i] -= _BY
            rise = g(self.sample.params(up)) - g(self.sample.params(down))
            slopes.append(rise / (2.0 * _BY * shapes[i]))
        ga, gb = slopes
        size = haa * hbb - hab * hab
        da, db = (hbb * ga - hab * gb) / size, (haa * gb - hab * ga) / size
        length = np.sqrt(np.maximum(ga * da + gb * db, 1e-300))
        most = np.sqrt(2.0 * drop)
        step = np.stack([da / shapes[0], db / shapes[1]], axis=-1)
        step *= (most / length)[:, None]
        values = np.asarray(g(self.sample.params(u)), dtype=float)
        return values, most * length, step

    def _thin(
        self,
        found: tuple[npt.NDArray, npt.NDArray, npt.NDArray],
        sign: float,
        above: float,
    ) -> list[npt.NDArray] | None:
        """Places near the points of the fine grid from which a function may
        come above ``above``: where the shapes within the level are few, as
        in a thin part of the piece, it comes about as far as its slopes at
        the best shapes say (``_spread_of``). The highest of each
        neighbourhood; ``None`` for too many."""
        values, more, step = found
        u, _, _, _, (rows, cols, piece) = self.fine
        far = sign * values + more
        if not np.all(np.isfinite(far)):
            return None
        table = np.full((piece.shape[0] + 2, piece.shape[1] + 2), -np.inf)
        table[rows + 1, cols + 1] = far
        top = far > above
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                top &= far >= table[rows + 1 + i, cols + 1 + j]
        places = np.flatnonzero(top)
        if places.size > 40:
            return None
        starts = u[places].copy()
        starts[:, :2] += np.clip(sign * step[places], -1.0, 1.0)
        return list(starts)

    def _along_edges(self) -> list[tuple[int, npt.NDArray]]:
        """The edge of the shapes within the level, at the pairs of ends
        within it on the edges of the box, close together: a list for each
        edge, with the end that is held there. (All of them, joined to the
        piece or not.)"""
        parts = []
        for k in (0, 1):
            if 2 + k in self.held:
                continue
            other = 3 - k
            along = np.array([self.at[other]])
            if other not in self.held:
                from_, to = self.box[1 - k]
                along = np.linspace(from_, to, _ON_EDGE)
            for end in self.box[k]:
                ends = [np.full(along.size, end), along]
                low, high = ends if k == 0 else ends[::-1]
                means = self.sample.means(
                    self.sample.first - np.exp(low),
                    self.sample.last + np.exp(high),
                )
                alpha, beta = best_shapes(means[0], means[1])
                height = self.sample.log_lik(alpha, beta, means)
                on = ~(height < self.level)
                if on.any():
                    picked = [v[on] for v in (*means, alpha, beta, height)]
                    points = self._edge_of_shapes(low[on], high[on], *picked)
                    parts.append((2 + k, points))
        return parts

    def _edge_of_shapes(
        self,
        low: npt.NDArray,
        high: npt.NDArray,
        s: npt.NDArray,
        t: npt.NDArray,
        width: npt.NDArray,
        alpha: npt.NDArray,
        beta: npt.NDArray,
        height: npt.NDArray,
    ) -> npt.NDArray:
        """The edge of the shapes within the level, at each pair of ends, in
        ``_TURNS`` directions from the best."""
        turn = 2.0 * np.pi * (np.arange(_TURNS) + 0.5) / _TURNS
        both = _trigamma(alpha + beta)
        haa = self.sample.total * (_trigamma(alpha) - both)
        hbb = self.sample.total * (_trigamma(beta) - both)
        hab = -self.sample.total * both
        # directions of the same fall at first: from a square root of the
        # matrix of second slopes
        first = np.sqrt(haa)
        rest = np.sqrt(np.maximum(hbb - (hab / first) ** 2, 1e-300))
        db = np.sin(turn) / rest[:, None]
        da = (np.cos(turn) - (hab / first)[:, None] * db) / first[:, None]
        drop = np.maximum(height - self.level, 0.0)[:, None]
        a0, b0 = alpha[:, None], beta[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            most = 1.0 / np.maximum(np.maximum(-da / a0, -db / b0), 1e-300)
        near = np.zeros(da.shape)
        away = np.minimum(most, 1e300)
        r = np.minimum(np.sqrt(2.0 * drop), 0.9 * away)
        means = s[:, None], t[:, None], width[:, None]
        n = self.sample.total
        for _ in range(40):
            a, b = a0 + r * da, b0 + r * db
            f = self.sample.log_lik(a, b, means) - self.level
            both = digamma(a + b)
            slope = n * (
                da * (means[0] + both - digamma(a))
                + db * (means[1] + both - digamma(b))
            )
            near = np.where(f >= 0, r, near)
            away = np.where(f < 0, r, away)
            with np.errstate(divide="ignore", invalid="ignore"):
                to = r - f / slope
            half = np.where(
                away < 1e299, 0.5 * (near + away), 2.0 * near + 1e-300
            )
            to = np.where((to > near) & (to < away), to, half)
            if np.max(np.abs(to - r) / np.maximum(r, 1e-300)) < 1e-9:
                break
            r = to
        # (just within the level, so that no point is further than it is)
        r = near
        return np.stack(
            [
                a0 + r * da,
                b0 + r * db,
                (self.sample.first - np.exp(low))[:, None] * np.ones(_TURNS),
                (self.sample.last + np.exp(high))[:, None] * np.ones(_TURNS),
            ],
            axis=-1,
        )

    # -- the extreme of a function ----------------------------------------

    def solve(
        self,
        g: Callable[[npt.NDArray], Any],
        u: npt.NDArray,
        free: list[int],
    ) -> npt.NDArray | None:
        """The place near ``u`` at which ``g`` is highest at the level, the
        ``free`` of ``u`` moving, by Newton's steps on the conditions for it;
        ``None`` where the steps do not end at one."""
        sample = self.sample
        u = u.copy()

        def slope_of_g(v: npt.NDArray) -> npt.NDArray:
            return _differences(g, v, _BY, free)

        def slope_of_l(v: npt.NDArray) -> npt.NDArray:
            return sample.slope(v)[1][free]

        lam: float | None = None
        size = len(free)
        for _ in range(40):
            value, slopes = sample.slope(u)
            slopes, up = slopes[free], slope_of_g(u)
            if not np.any(up):
                # (a function of what is held alone)
                return u
            if lam is None:
                lam = max(-float(slopes @ up) / float(up @ up), 1e-12)
            bend = _differences(slope_of_l, u, _BY, free)
            bend = bend + lam * _differences(slope_of_g, u, _BY_SECOND, free)
            bend = 0.5 * (bend + bend.T)
            matrix = np.zeros((size + 1, size + 1))
            matrix[:size, :size] = bend
            matrix[:size, size], matrix[size, :size] = up, slopes
            off = np.append(slopes + lam * up, value - self.level)
            if not np.all(np.isfinite(matrix)):
                return None
            try:
                step = np.linalg.solve(matrix, -off)
            except np.linalg.LinAlgError:
                return None
            most = float(np.max(np.abs(step[:size])))
            if not np.isfinite(most):
                return None
            by = min(1.0, 0.5 / max(most, 1e-300))
            u[free] += by * step[:size]
            lam += by * step[size]
            if most < 1e-8:
                break
        else:
            return None
        value, slopes = sample.slope(u)
        slopes = slopes[free]
        # the highest along the level, and not the lowest or a saddle
        across = np.linalg.svd(slopes[None, :])[2][1:]
        top = np.linalg.eigvalsh(across @ bend @ across.T)
        flat = slopes + lam * slope_of_g(u)
        good = (
            lam > 0
            and top.max(initial=-1.0) < 0
            and abs(value - self.level) < 1e-7
            and float(np.max(np.abs(flat))) < 1e-5 * np.max(np.abs(slopes))
        )
        return u if good else None

    def _within(self, u: npt.NDArray) -> bool:
        """Whether the ends of ``u`` are inside the box of the piece."""
        return all(
            2 + k in self.held or low < u[2 + k] < high
            for k, (low, high) in enumerate(self.box)
        )

    def extreme(
        self, base: Callable[[npt.NDArray], npt.NDArray], sign: float
    ) -> npt.NDArray | None:
        """The place in the piece at which ``sign`` times ``base``, a
        function of the parameters that rises or falls in one of the shapes
        all the way, is highest; ``None`` where that is not settled here."""

        def g(p: npt.NDArray) -> npt.NDArray:
            return sign * base(p)

        values = np.asarray(g(self.points), dtype=float)
        if not np.all(np.isfinite(values)):
            return None
        best = np.argmax(values, axis=1)
        high = values[np.arange(best.size), best]
        shape = self.piece.shape
        table = np.full(shape, -np.inf)
        table[self.where] = high
        around = np.pad(table, 1, constant_values=-np.inf)
        top = np.ones(shape, dtype=bool)
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                near = np.roll(np.roll(around, i, 0), j, 1)[1:-1, 1:-1]
                top &= table >= near
        starts = [
            k
            for k in np.argsort(-high)
            if top[self.where[0][k], self.where[1][k]]
        ][:6]

        def of(u: npt.NDArray) -> Any:
            return g(self.sample.params(u))

        held_at = float(np.abs(high - float(of(self.at))).max())
        found = []
        rivals = []
        for k in starts:
            u = self.sample.of(self.points[k, best[k]])
            edges = self._edges(u)
            solved = self.solve(of, u, self.free)
            if solved is not None and self._within(solved):
                found.append((float(of(solved)), solved))
            if edges:
                # the furthest with the support held at the edge of the box
                free = [i for i in self.free if i not in edges]
                solved = self.solve(of, u, free)
            if solved is None:
                # (not settled: as far as it may be from its grid point)
                rivals.append(high[k] + _GRID_MISSES * held_at)
            elif edges:
                rivals.append(float(of(solved)))
        if not found:
            return None
        rest = [k for k in range(high.size) if k not in starts]
        rivals.append(float(high[rest].max(initial=-np.inf)))
        reached, u = max(found, key=lambda each: each[0])
        close = reached - _GRID_MISSES * abs(reached - float(of(self.at)))
        if self.spread_of[0] is not base:
            self.spread_of = base, self._spread_of(base)
        others = self._thin(self.spread_of[1], sign, close)
        if others is None:
            return None
        for start in others:
            solved = self.solve(of, start, self.free)
            if solved is not None and self._within(solved):
                rivals.append(float(of(solved)))
            elif not self._edges(start):
                # (at an edge the points there decide)
                return None
        for held, points in self.on_edges:
            most = self._most_on_edge(g, of, held, points, reached)
            if most is None:
                return None
            rivals.append(most)
        size = _FURTHER * (held_at + abs(reached))
        return u if max(rivals) <= reached + size else None

    def _most_on_edge(
        self,
        g: Callable[[npt.NDArray], npt.NDArray],
        of: Callable[[npt.NDArray], Any],
        held: int,
        points: npt.NDArray,
        reached: float,
    ) -> float | None:
        """The furthest of ``g`` on the edge of the box whose ``points``
        those are, the end ``held`` there: solved where the points come near
        ``reached``, and ``None`` where that is not settled."""
        values = np.asarray(g(points), dtype=float)
        if not np.all(np.isfinite(values)):
            return None
        best = np.argmax(values, axis=1)
        high = values[np.arange(best.size), best]
        near = reached - _GRID_MISSES * abs(reached - float(of(self.at)))
        beside = np.pad(high, 1, constant_values=-np.inf)
        tops = (high >= beside[:-2]) & (high >= beside[2:]) & (high > near)
        most = float(high.max())
        free = [i for i in self.free if i != held]
        for k in np.flatnonzero(tops)[:20]:
            u = self.sample.of(points[k, best[k]])
            solved = self.solve(of, u, free)
            if solved is None:
                return None
            most = max(most, float(of(solved)))
        return most

    def _edges(self, u: npt.NDArray) -> list[int]:
        """The ends of the support of ``u`` that are at an edge of the box."""
        return [
            2 + k
            for k, ends in enumerate(self.box)
            if 2 + k not in self.held
            and min(abs(u[2 + k] - end) for end in ends) < 1e-9
        ]


# -- the functions ---------------------------------------------------------


def _log_odds(at: float) -> Callable[[npt.NDArray], Any]:
    """The log of the odds to live past the age ``at``."""

    def g(p: npt.NDArray) -> Any:
        alpha, beta, a, b = np.moveaxis(p, -1, 0)
        w = b - a
        with np.errstate(divide="ignore"):
            return np.log(betainc(beta, alpha, (b - at) / w)) - np.log(
                betainc(alpha, beta, (at - a) / w)
            )

    return g


def _quantile(share: float) -> Callable[[npt.NDArray], Any]:
    """The age by which ``share`` have failed."""

    def g(p: npt.NDArray) -> Any:
        alpha, beta, a, b = np.moveaxis(p, -1, 0)
        return a + (b - a) * betaincinv(alpha, beta, share)

    return g


def _parameter(idx: int) -> Callable[[npt.NDArray], Any]:
    if idx < 2:
        return lambda p: np.log(p[..., idx])
    return lambda p: p[..., idx]


#: The functions of the survival, from the log of its odds
_FROM_ODDS: dict[str, Callable[[float], float]] = {
    "sf": lambda z: 1.0 / (1.0 + np.exp(-z)),
    "ff": lambda z: 1.0 / (1.0 + np.exp(z)),
    "Hf": lambda z: float(np.log1p(np.exp(-z))),
}
_FROM_ODDS["R"], _FROM_ODDS["F"] = _FROM_ODDS["sf"], _FROM_ODDS["ff"]
#: The kinds of question that are answered here
KINDS = (*_FROM_ODDS, "qf", "param")


def _made(model: Any, crit: float) -> tuple[Region, Any] | None:
    """The region of ``model`` at the critical value ``crit``, and its
    searches; ``None`` for a model that this module is not for."""
    data = model.surv_data
    searches = model._lr_searches()
    held = searches._user_fixed_idx()
    params = np.asarray(model.params, dtype=float)
    x, n = np.asarray(data.x_o, float), np.asarray(data.n_o, float)
    if (
        not crit > 0
        or model.maximum == "no finite maximum"
        or held - {2, 3}
        or x.size != np.asarray(data.x).shape[0]
        or np.unique(x).size < _LEAST_FAILURES
        or np.any(np.isfinite(data.t))
        or searches._lr_extended() is not None
        or not np.all(n > 0)
    ):
        return None
    # In units of the data's range, from the first of them
    first, spread = float(x.min()), float(np.ptp(x))
    if not (params[2] < first and params[3] > first + spread):
        return None
    below, above = first - params[2], params[3] - float(x.max())
    sample = Sample((x - first) / spread, n)
    # At a peak both shapes are above 1 (Theorem 3), and the slopes are 0
    at = np.log([params[0], params[1], below / spread, above / spread])
    free = [i for i in range(4) if i not in held]
    value, slopes = sample.slope(at)
    units = sample.total * float(np.log(spread))
    value -= units
    if (len(held) == 0 and not np.all(params[:2] > 1.0)) or np.max(
        np.abs(slopes[free])
    ) > 1e-2:
        return None
    nll = searches._lr_reference_nll()
    if searches._lr_reference_deviance() > 0 or abs(value + nll) > 1e-7 * (
        1.0 + abs(nll)
    ):
        return None
    ridges = searches._lr_ridges()
    nearest = [1e-12, 1e-12]
    if 2 in ridges:
        nearest[0] = (first - ridges[2][0]) / spread
    if 3 in ridges:
        nearest[1] = (ridges[3][0] - float(x.max())) / spread
    if not min(nearest) > 0:
        return None
    level = units - nll - 0.5 * crit
    return (
        Region(sample, at, level, held, (nearest[0], nearest[1])),
        searches,
    )


def extremes(
    model: Any, kind: str, at: Any, crit: float, want: tuple[bool, bool]
) -> npt.NDArray:
    """The likelihood-ratio bounds of ``model`` at the critical value
    ``crit`` on what ``kind`` says (``KINDS``), for each of ``at``: times,
    shares failed, or the one position of a parameter. A row for each, of the
    lower and the upper end, ``want`` saying which are asked for. ``nan``
    in the whole row where an end that is asked for is left to the
    searches."""
    at = np.atleast_1d(np.asarray(at, dtype=float)).ravel()
    out = np.full((at.size, 2), np.nan)
    if kind not in KINDS or at.size == 0:
        return out
    data = model.surv_data
    key = (
        np.asarray(model.params, dtype=float).tobytes(),
        id(data),
        float(crit),
    )
    kept = model.__dict__.setdefault("_lr_beta4_regions", {})
    if key not in kept:
        with np.errstate(all="ignore"):
            kept[key] = _made(model, crit)
    if kept[key] is None or not kept[key][0].ok:
        return out
    region = kept[key][0]
    x = np.asarray(data.x_o, dtype=float)
    first, spread = float(x.min()), float(np.ptp(x))
    turned = kind in ("ff", "F", "Hf")
    if kind == "param":
        tops = [top for _, top in kept[key][1]._lr_ridges().values()]
        if min(tops, default=np.inf) < _CLEAR * crit:
            return out
    for k, v in enumerate(at):
        if kind == "param":
            if int(v) not in region.free:
                continue
            g = _parameter(int(v))
        elif kind == "qf":
            if not 0.0 < v < 1.0:
                continue
            g = _quantile(float(v))
        elif first < v < float(x.max()):
            g = _log_odds((float(v) - first) / spread)
        else:
            continue
        ends = [np.nan, np.nan]
        for side, sign in enumerate((-1.0, 1.0)):
            if not want[1 - side if turned else side]:
                continue
            with np.errstate(all="ignore"):
                u = region.extreme(g, sign)
                if u is None:
                    break
                value = float(g(region.sample.params(u)))
            if kind == "param" and v < 2:
                value = float(np.exp(value))
            elif kind in ("param", "qf"):
                value = first + spread * value
            elif kind in _FROM_ODDS:
                value = float(_FROM_ODDS[kind](value))
            ends[1 - side if turned else side] = value
        else:
            out[k] = ends
    return out
