"""The numbers behind a Bayesian fit of a fleet of degradation paths
(:mod:`surpyval.degradation.path_bayes`): the likelihood with the fleet's
mean integrated out, the lattice over the four parameters left, and the
crossing law at many parameter points at once.

A unit's readings are ``y = X theta + e`` with ``theta ~ N(mean, Sigma)``
and ``e ~ N(0, sd_noise^2)``, for a path with two parameters that is linear
in them. All that a unit says is in the triangle of its design ``X = Q R``,
``z = Q'y`` (two numbers) and the sum of squares left over, so every term
is that of a two by two matrix,

    z ~ N(R mean, R Sigma R' + sd_noise^2 I),

written out in closed form at every point of an array. ``mean`` enters
only through a quadratic, and with a normal or a flat prior is integrated
out exactly.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import logsumexp, ndtr, ndtri

from surpyval.utils.linalg import finite_lstsq

from ._linear_passage import _FIRST, _LAST, LinearPassage

_LOG_2PI = float(np.log(2.0 * np.pi))
#: Rows of parameter points taken at a time (few enough to stay in cache).
_BLOCK = 8000
#: How many designs are worked on at once.
_AT_ONCE = 32


class Unit(NamedTuple):
    """What one unit's readings say: ``R`` and ``z`` (a zero row where it
    has one reading), the residual sum of squares, how many readings, and
    the weight its likelihood is raised to."""

    R: npt.NDArray
    z: npt.NDArray
    rss: float
    n: int
    weight: float


def reduce_unit(
    design: npt.NDArray, y: npt.NDArray, weight: float = 1.0
) -> Unit:
    """The :class:`Unit` of the readings ``y`` with the design ``(n, 2)``."""
    Q, R = np.linalg.qr(design)
    z = Q.T @ y
    rss = float(np.sum((y - Q @ z) ** 2)) if len(y) > 2 else 0.0
    if len(y) == 1:
        R, z = np.vstack([R, np.zeros((1, 2))]), np.append(z, 0.0)
    return Unit(R, z, rss, len(y), float(weight))


class Spread(NamedTuple):
    """The variance parameters at an array of points: the two standard
    deviations, the inverse hyperbolic tangent of the correlation (which
    keeps ``1 - corr^2`` where the correlation rounds to 1) and the noise's
    standard deviation."""

    sd_a: npt.NDArray
    sd_b: npt.NDArray
    u: npt.NDArray
    sd_noise: npt.NDArray

    def covariance(self) -> tuple[Any, Any, Any, Any]:
        """``(aa, ab, bb, determinant)`` of ``Sigma``."""
        aa, bb = self.sd_a**2, self.sd_b**2
        ab = self.sd_a * self.sd_b * np.tanh(self.u)
        return aa, ab, bb, aa * bb / np.cosh(self.u) ** 2


class Conditional(NamedTuple):
    """The log-likelihood with the mean integrated out, and the normal of
    the mean given the variance parameters (``mean`` (2, N); ``cov`` its
    ``(aa, ab, bb)``, (3, N))."""

    log_lik: npt.NDArray
    mean: npt.NDArray
    cov: npt.NDArray


class Fleet:
    """The units of a fleet (and of the earlier ones its prior holds), with
    the prior on the mean.

    Parameters
    ----------
    units : list of Unit
    prior_mean, prior_precision : array_like, optional
        Of a normal prior on ``(a, b)``; a zero precision is flat.
    """

    def __init__(
        self,
        units: list[Unit],
        prior_mean: Any = (0.0, 0.0),
        prior_precision: Any = ((0.0, 0.0), (0.0, 0.0)),
    ) -> None:
        self.units = list(units)
        self.prior_mean = np.asarray(prior_mean, dtype=float)
        self.prior_precision = np.asarray(prior_precision, dtype=float)
        # The mean is worked on about its least-squares estimate, so that a
        # degradation far from 0 loses no digits.
        rows = [np.sqrt(k.weight) * k.R for k in self.units]
        ends = [np.sqrt(k.weight) * k.z for k in self.units]
        if np.any(self.prior_precision):
            values, vectors = np.linalg.eigh(self.prior_precision)
            root = (vectors * np.sqrt(np.maximum(values, 0.0))).T
            # (its scale against the readings' does not matter here)
            rows, ends = rows + [root], ends + [root @ self.prior_mean]
        stacked = np.vstack(rows)
        size = np.sqrt(np.sum(stacked**2, axis=0))
        size = np.where(size > 0, size, 1.0)
        found, _, rank, _ = finite_lstsq(
            stacked / size, np.concatenate(ends), rcond=None
        )
        #: Whether the mean has one best value.
        self.identified = bool(rank == 2)
        self.centre = found / size
        self._designs = self._group()
        #: What each design has in ``D``, and what it adds to each sum of
        #: ``1 / D`` that :meth:`_conditional` takes.
        self._in_D = np.array([(r * r, *G) for G, r, *_ in self._designs])
        self._weights = np.array([k[2] for k in self._designs], dtype=float)
        self._sums = np.array(
            [
                (zz, *qq, *(w * v for v in G), w * r * r, *xy, *(r * q))
                for G, r, w, zz, qq, xy, q in self._designs
            ]
        )

    def _group(self) -> list[tuple]:
        """The units by design (units read at the same times need one
        matrix between them): ``(X'X as (aa, ab, bb), the determinant of
        R, weight, sum z'z, sum q q', sum X'y, sum q)``, with ``q =
        adj(R) z``."""
        found: dict = {}
        for unit in self.units:
            R, z = unit.R, unit.z - unit.R @ self.centre
            q = np.array([R[1, 1] * z[0] - R[0, 1] * z[1], R[0, 0] * z[1]])
            new = [
                1.0,
                z @ z,
                np.array([q[0] ** 2, q[0] * q[1], q[1] ** 2]),
                R.T @ z,
                q,
            ]
            entry = found.setdefault(R.tobytes(), [R] + [0.0] * 5)
            for k, v in enumerate(new):
                entry[k + 1] = entry[k + 1] + unit.weight * v
        out = []
        for R, *sums in found.values():
            G = R.T @ R
            out.append(((G[0, 0], G[0, 1], G[1, 1]), R[0, 0] * R[1, 1], *sums))
        return out

    @property
    def n_designs(self) -> int:
        """How many different sets of reading times there are."""
        return len(self._designs)

    def conditional(self, s: Spread) -> Conditional:
        """The marginal likelihood and the mean's normal at the points
        ``s`` (1-D arrays)."""
        parts = [
            self._conditional(Spread(*(v[k : k + _BLOCK] for v in s)))
            for k in range(0, len(s.sd_a), _BLOCK)
        ]
        return Conditional(*(np.concatenate(p, axis=-1) for p in zip(*parts)))

    def _conditional(self, s: Spread) -> Conditional:
        aa, ab, bb, det = s.covariance()
        s2 = s.sd_noise**2
        # P: the precision of the mean, h: its right-hand side. With G =
        # X'X and D = |G| |Sigma| + s2 tr(G Sigma) + s2^2, a unit adds
        #   P: (s2 G + |G| adj Sigma) / D
        #   h: (s2 X'y + |R| adj Sigma q) / D
        #   the quadratic: (s2 z'z + q' adj Sigma q) / D
        # none of which subtracts one large number from another, however
        # large the spreads are beside the noise.
        L = self.prior_precision
        m = self.prior_mean - self.centre
        at = L @ m
        P = [np.full(aa.shape, v) for v in (L[0, 0], L[0, 1], L[1, 1])]
        h = [np.full(aa.shape, v) for v in at]
        total = sum(k.weight * (k.n - 2) for k in self.units) * np.log(s2)
        total = total + sum(k.weight * k.rss for k in self.units) / s2
        total = total + m @ at
        # (only sums of log D and of 1 / D over the designs are needed, so
        # they are matrix products, a few designs at a time)
        terms = np.stack([det, s2 * aa, 2.0 * s2 * ab, s2 * bb])
        sums = np.zeros((self._sums.shape[1], len(aa)))
        for k in range(0, len(self._sums), _AT_ONCE):
            D = self._in_D[k : k + _AT_ONCE] @ terms
            D += s2 * s2
            total = total + self._weights[k : k + _AT_ONCE] @ np.log(D)
            sums += self._sums[k : k + _AT_ONCE].T @ np.reciprocal(D, out=D)
        zz, qa, qab, qb, Ga, Gab, Gb, rr, xa, xb, ra, rb = sums
        total = total + s2 * zz + bb * qa - 2 * ab * qab + aa * qb
        P[0] += s2 * Ga + bb * rr
        P[1] += s2 * Gab - ab * rr
        P[2] += s2 * Gb + aa * rr
        h[0] += s2 * xa + (bb * ra - ab * rb)
        h[1] += s2 * xb + (aa * rb - ab * ra)
        det_P = P[0] * P[2] - P[1] ** 2
        cov = np.stack([P[2], -P[1], P[0]]) / det_P
        mean = np.stack(
            [cov[0] * h[0] + cov[1] * h[1], cov[1] * h[0] + cov[2] * h[1]]
        )
        log_lik = -0.5 * (
            total - mean[0] * h[0] - mean[1] * h[1] + np.log(det_P)
        )
        return Conditional(
            log_lik + self._constant(), self.centre[:, None] + mean, cov
        )

    def _constant(self) -> float:
        """What the log-likelihood leaves out of the terms that do not
        depend on the point: with a proper normal prior on both parameters
        of the mean it makes it the log density of the readings."""
        n = sum(k.weight * k.n for k in self.units)
        values = np.linalg.eigvalsh(self.prior_precision)
        given = values[values > 0]
        return (
            -0.5 * n * _LOG_2PI
            + _LOG_2PI
            + 0.5 * float(np.sum(np.log(given)) - given.size * _LOG_2PI)
        )

    def with_unit(self, unit: Unit) -> Fleet:
        """The fleet with one more unit."""
        return Fleet(
            [*self.units, unit], self.prior_mean, self.prior_precision
        )


def unit_given(
    unit: Unit, s: Spread, given: Conditional
) -> tuple[npt.NDArray, npt.NDArray]:
    """The normal of one unit's own path parameters at every point, its
    readings among those ``given`` was conditioned on: ``(mean (2, N),
    cov (3, N))``. With ``A = (I + Sigma X'X / s2)^-1`` it is
    ``A mean + A Sigma X'y / s2`` with covariance ``A Sigma + A C A'``,
    ``C`` that of the fleet's mean; no inverse of ``Sigma`` is needed, so a
    spread of 0 is a unit at the fleet's value."""
    aa, ab, bb, det = s.covariance()
    G = unit.R.T @ unit.R
    r = unit.R.T @ unit.z
    s2 = s.sd_noise**2
    m11 = 1.0 + (aa * G[0, 0] + ab * G[0, 1]) / s2
    m12 = (aa * G[0, 1] + ab * G[1, 1]) / s2
    m21 = (ab * G[0, 0] + bb * G[0, 1]) / s2
    m22 = 1.0 + (ab * G[0, 1] + bb * G[1, 1]) / s2
    det_R = (unit.R[0, 0] * unit.R[1, 1]) ** 2
    trace = aa * G[0, 0] + 2 * ab * G[0, 1] + bb * G[1, 1]
    D = 1.0 + trace / s2 + det * det_R / s2**2
    A = np.array([[m22, -m12], [-m21, m11]]) / D
    AS = np.array(
        [
            [A[0, 0] * aa + A[0, 1] * ab, A[0, 0] * ab + A[0, 1] * bb],
            [A[1, 0] * aa + A[1, 1] * ab, A[1, 0] * ab + A[1, 1] * bb],
        ]
    )
    m, C = given.mean, given.cov
    mean = np.stack(
        [
            A[k, 0] * m[0]
            + A[k, 1] * m[1]
            + (AS[k, 0] * r[0] + AS[k, 1] * r[1]) / s2
            for k in (0, 1)
        ]
    )

    def carried(i: int, j: int) -> Any:
        return A[i, 0] * (A[j, 0] * C[0] + A[j, 1] * C[1]) + A[i, 1] * (
            A[j, 0] * C[1] + A[j, 1] * C[2]
        )

    cov = np.stack(
        [
            AS[0, 0] + carried(0, 0),
            0.5 * (AS[0, 1] + AS[1, 0]) + carried(0, 1),
            AS[1, 1] + carried(1, 1),
        ]
    )
    return mean, cov


# ---------------------------------------------------------------------------
# The lattice
# ---------------------------------------------------------------------------
#: The log density, below its peak, at which an axis is cut.
DEPTH = 18.0
#: The first lattice's cells along each axis, how much finer an axis is made
#: where it has to be, and the most points (times the different designs) a
#: lattice may have.
CELLS = (12, 12, 16, 10)
FINER = 1.5
MOST = 4e8
#: How near the two lattices' means and standard deviations must be, in
#: standard deviations, and their logged totals.
TOLERANCE = 2e-3
#: The widest each axis is looked at: ``asinh`` of a standard deviation over
#: its own scale, and ``atanh`` of the correlation.
WIDEST_SD = 18.0
WIDEST_U = 9.0
#: The points the posterior is given as, and the least share of them that
#: may count.
POINTS = 2**14
LEAST_SHARE = 0.25
#: The most the log density is taken to rise across a cell.
STEEPEST = 6.0


def _log_tilted(g: npt.NDArray) -> npt.NDArray:
    """The log of the integral of ``exp(g t)`` over ``t`` from -1/2 to
    1/2."""
    half = np.maximum(np.abs(g) / 2.0, 1e-8)
    return np.log(np.sinh(half) / half)


def _tilted(q: npt.NDArray, g: npt.NDArray) -> npt.NDArray:
    """The ``q`` quantiles of the density ``exp(g t)`` on ``t`` from -1/2 to
    1/2."""
    size = np.where(np.abs(g) < 1e-6, 1e-6, g)
    out = np.log1p(q * np.expm1(size)) / size - 0.5
    return np.clip(out, -0.5, 0.5)


class NotSettled(ValueError):
    """The lattice did not settle within its budget."""


_PLAIN = (False,) * 4
_SHIFTED = (True,) * 4


class Lattice:
    """The posterior of ``(v_a, v_b, u, log sd_noise)`` (``sd = scale sinh
    v``, ``corr = tanh u``) on two lattices half a cell apart.

    Seen as a function of ``v`` over the whole line, with ``corr`` changing
    sign with it, the density is smooth through ``v = 0``. So the trapezium
    rule, which holds the end at 0 with half a cell, is as accurate there
    as anywhere: a spread of 0 needs nothing of its own.

    Parameters
    ----------
    log_density : callable
        At four 1-D arrays, the log posterior in these coordinates.
    held : list of float or None
        The coordinates held at a value.
    widest : list of tuple
        The range of each coordinate to look in.
    cost : int
        The designs, which each point's cost grows with.
    """

    def __init__(
        self,
        log_density: Callable[..., npt.NDArray],
        held: list[float | None],
        widest: list[tuple[float, float]],
        cost: int = 1,
    ) -> None:
        self.log_density = log_density
        self.held = held
        self.cost = max(int(cost), 1)
        self.widest = list(widest)
        self.ranges = self._find()
        self.cells, self.apart = self._settle()

    def _axis(
        self, k: int, n: int, shift: bool, ranges: list
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The points and their widths along the axis ``k``."""
        value = self.held[k]
        if value is not None:
            return np.array([value]), np.ones(1)
        lo, hi = ranges[k]
        h = (hi - lo) / n
        if shift:
            return lo + (np.arange(n) + 0.5) * h, np.full(n, h)
        w = np.full(n + 1, h)
        w[[0, -1]] *= 0.5
        at = lo + np.arange(n + 1) * h
        # (inside a prior's own end, which rounding could put it past)
        at[[0, -1]] += np.array([1.0, -1.0]) * 1e-10 * (hi - lo)
        return at, w

    def _values(
        self, cells: tuple, shift: tuple, ranges: list
    ) -> tuple[list, list, npt.NDArray]:
        axes, widths = zip(
            *(self._axis(k, cells[k], shift[k], ranges) for k in range(4))
        )
        shape = tuple(len(a) for a in axes)
        size = int(np.prod(shape))
        out = np.empty(size)
        for start in range(0, size, _BLOCK):
            at = np.unravel_index(
                np.arange(start, min(start + _BLOCK, size)), shape
            )
            out[start : start + _BLOCK] = self.log_density(
                *(a[i] for a, i in zip(axes, at))
            )
        return list(axes), list(widths), out.reshape(shape)

    def _find(self) -> list[tuple[float, float]]:
        """The range of each axis that holds the posterior: where the
        highest density over the others is within ``DEPTH`` of the peak,
        found from the widest, narrowed (or widened) until it stays."""
        ranges = list(self.widest)
        cells = (24, 24, 16, 24)
        for _ in range(40):
            axes, _, lp = self._values(cells, _PLAIN, ranges)
            top = float(np.max(lp))
            if not np.isfinite(top):
                raise ValueError(
                    "The priors give no density to any spread, correlation "
                    "and noise that the readings allow. Check the priors' "
                    "ranges."
                )
            new = []
            for k in range(4):
                if self.held[k] is not None:
                    new.append(ranges[k])
                    continue
                other = tuple(j for j in range(4) if j != k)
                profile = lp.max(axis=other)
                near = np.flatnonzero(profile > top - DEPTH)
                a = axes[k]
                h = a[1] - a[0]
                first, last = near[0], near[-1]
                lo = a[first - 1] if first > 0 else a[0] - 4 * h
                hi = a[last + 1] if last < len(a) - 1 else a[-1] + 4 * h
                new.append(
                    (max(lo, self.widest[k][0]), min(hi, self.widest[k][1]))
                )
            # Where a spread may be 0 its two signs are one point, and the
            # correlations +r and -r are each other's continuation: the
            # axis has to hold both.
            free = [k for k in (0, 1) if self.held[k] is None]
            if self.held[2] is None and any(new[k][0] == 0.0 for k in free):
                far = max(-new[2][0], new[2][1])
                new[2] = (
                    max(-far, self.widest[2][0]),
                    min(far, self.widest[2][1]),
                )
            change = max(
                max(abs(p[0] - q[0]), abs(p[1] - q[1])) / (q[1] - q[0])
                for k, (p, q) in enumerate(zip(new, ranges))
                if self.held[k] is None
            )
            ranges = new
            if change < 0.15:
                return ranges
        return ranges

    def _summary(self, cells: tuple, shift: tuple) -> tuple[npt.NDArray, Any]:
        """``(log total, each axis's mean, each axis's spread)``."""
        axes, widths, lp = self._values(cells, shift, self.ranges)
        total, means, sds = [], [], []
        for k in range(4):
            lp = lp + np.log(widths[k]).reshape(
                [-1 if j == k else 1 for j in range(4)]
            )
        log_z = float(logsumexp(lp))
        w = np.exp(lp - log_z)
        for k in range(4):
            p = w.sum(axis=tuple(j for j in range(4) if j != k))
            means.append(p @ axes[k])
            sds.append(np.sqrt(max(p @ (axes[k] - means[-1]) ** 2, 0.0)))
        total = [log_z]
        return np.array([*total, *means, *sds]), (axes, w)

    @staticmethod
    def _gap(one: npt.NDArray, two: npt.NDArray) -> float:
        """How far apart two lattices' summaries are."""
        sd = np.where(two[5:] > 0, two[5:], 1.0)
        gap = np.abs(one - two)
        return float(max(gap[0], np.max(gap[1:5] / sd), np.max(gap[5:] / sd)))

    def _settle(self) -> tuple[tuple, float]:
        """The cells: each axis made finer until moving the lattice half a
        cell along it changes nothing, then all four at once."""
        cells: tuple[int, ...] = CELLS
        free = [k for k in range(4) if self.held[k] is None]
        rough = set(free)
        while True:
            one, _ = self._summary(cells, _PLAIN)
            for k in sorted(rough):
                along = tuple(j == k for j in range(4))
                if self._gap(one, self._summary(cells, along)[0]) <= (
                    0.5 * TOLERANCE
                ):
                    rough.discard(k)
            apart = np.inf
            if not rough:
                two, self._shifted = self._summary(cells, _SHIFTED)
                apart = self._gap(one, two)
                self.log_z = float(np.logaddexp(one[0], two[0]) - np.log(2.0))
                if apart <= TOLERANCE:
                    return cells, apart
                rough = set(free)
            cells = tuple(
                int(np.ceil(FINER * n)) if k in rough else n
                for k, n in enumerate(cells)
            )
            size = np.prod([cells[k] for k in free])
            if size * self.cost > MOST:
                raise NotSettled(
                    "The posterior did not settle on the finest lattice "
                    "that can be laid. Give the parameters proper priors "
                    "(sd_a and sd_b first), which hold it to a range."
                )

    def points(self) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, float]:
        """``POINTS`` points of the posterior: ``(coordinates (N, 4), log
        weights, two standard normals (N, 2), the share that counts)``.

        They are spread evenly (a Sobol sequence) over the lattice's cells
        by their mass, and inside each cell as the density slopes across it,
        and each is weighted by its own exact density over the one it was
        spread by, so a point is not tied to the lattice."""
        from scipy.stats import qmc

        axes, w = self._shifted
        with np.errstate(divide="ignore"):
            log_mass = np.log(w)
        # how much the log density rises across a cell, along each axis
        slopes = []
        for k in range(4):
            if w.shape[k] < 2:
                slopes.append(np.zeros(w.shape))
                continue
            with np.errstate(invalid="ignore"):
                rise = np.gradient(log_mass, axis=k)
            rise = np.where(np.isfinite(rise), rise, 0.0)
            slopes.append(np.clip(rise, -STEEPEST, STEEPEST))
            log_mass = log_mass + _log_tilted(slopes[-1])
        log_mass = (log_mass - logsumexp(log_mass)).ravel()
        # (a fixed seed: the same data and priors give the same numbers)
        sobol = qmc.Sobol(7, scramble=True, seed=20251225)
        q = sobol.random(POINTS)
        cdf = np.cumsum(np.exp(log_mass))
        cell = np.minimum(
            np.searchsorted(cdf, q[:, 0] * cdf[-1], side="right"),
            w.size - 1,
        )
        index = np.unravel_index(cell, w.shape)
        at = np.empty((POINTS, 4))
        log_spread = log_mass[cell]
        for k in range(4):
            if self.held[k] is not None:
                at[:, k] = self.held[k]
                continue
            h = (self.ranges[k][1] - self.ranges[k][0]) / self.cells[k]
            g = slopes[k].ravel()[cell]
            inside = _tilted(q[:, k + 1], g)
            at[:, k] = axes[k][index[k]] + inside * h
            log_spread = log_spread + g * inside - _log_tilted(g) - np.log(h)
        log_w = self.log_density(*at.T) - log_spread
        log_w = np.where(np.isnan(log_w), -np.inf, log_w)
        log_w = log_w - logsumexp(log_w)
        share = float(np.exp(-logsumexp(2.0 * log_w)) / POINTS)
        if share < LEAST_SHARE:
            raise NotSettled(
                "The posterior is too uneven for the lattice: only "
                f"{share:.0%} of its points count. Give the parameters "
                "proper priors (sd_a and sd_b first)."
            )
        return at, log_w, ndtri(q[:, 5:]), share


# ---------------------------------------------------------------------------
# The crossing law at many points
# ---------------------------------------------------------------------------
class PassageLaws(LinearPassage):
    """:class:`~surpyval.degradation._linear_passage.LinearPassage` at many
    parameter points at once: ``mean`` ``(2, N)`` and ``cov`` ``(aa, ab,
    bb)``, ``(3, N)``."""

    def __init__(  # noqa: D107
        self,
        path: str,
        mean: npt.NDArray,
        cov: npt.NDArray,
        threshold: float,
        side: float,
    ) -> None:
        self.path = path
        self.side = float(side)
        mean = np.stack([mean[0] - threshold, mean[1]])[:, :, None]
        sd = np.sqrt(np.maximum(np.stack([cov[0], cov[2]]), 0.0))[:, :, None]
        self.sd = np.maximum(np.maximum(sd, 1e-9 * np.abs(mean)), 1e-300)
        self.mean = mean / self.sd
        r = np.clip(cov[1][:, None] / (self.sd[0] * self.sd[1]), -1.0, 1.0)
        self._r = r
        self._left = np.maximum(np.sqrt((1.0 - r) * (1.0 + r)), 1e-9)
        self.apex = np.stack(
            [-self.mean[0], -(self.mean[1] - r * self.mean[0]) / self._left]
        )
        self._start = self._line(*self._at_start())
        end = self._line(*self._at_end())
        apart = self._both(self._start, end)
        same = {-1.0: apart, 1.0: 1.0 - self._start[2] - end[2] + apart}
        self._started = np.clip(same[self.side], 0.0, 1.0)
        self._never = np.clip(same[-self.side], 0.0, 1.0)

    def _line(self, on_a: Any, on_b: Any) -> tuple[Any, Any, Any]:
        # (only the weights' ratio and signs matter: a time near the largest
        # float times a spread would pass it)
        size = np.maximum(np.maximum(np.abs(on_a), np.abs(on_b)), 1.0)
        wa = np.atleast_1d(on_a / size) * self.sd[0]
        wb = (on_b / size) * self.sd[1]
        normal = np.stack(
            np.broadcast_arrays(wa + self._r * wb, self._left * wb)
        )
        size = np.hypot(normal[0], normal[1])
        below = -(self.mean[0] * wa + self.mean[1] * wb) / size
        return normal / size, below, ndtr(below)

    @property
    def starts(self) -> npt.NDArray:
        """The chance of having failed by time 0, at each point."""
        return self._started[:, 0]

    @property
    def nevers(self) -> npt.NDArray:
        """The chance of never failing, at each point."""
        return self._never[:, 0]

    def ff(self, t: npt.ArrayLike) -> npt.NDArray:
        """The chance of failure by each ``t`` (m,), at each point:
        ``(N, m)``."""
        t = np.asarray(t, dtype=float)
        n = self._started.shape[0]
        out = np.zeros((n, t.size))
        out[:, np.isnan(t)] = np.nan
        out[:, t == 0] = self._started
        out[:, np.isposinf(t)] = 1.0 - self._never
        inside = np.flatnonzero((t > 0) & np.isfinite(t))
        for k in range(0, inside.size, 32):
            at = inside[k : k + 32]
            out[:, at] = self._between(t[at][None, :])
        return out

    def _between(self, t: npt.NDArray) -> npt.NDArray:
        """At times above 0, one for every point or a row of them."""
        now = self._line(*self._at(t))
        both = self._both(self._start, now)
        crossed = self._start[2] + now[2] - 2.0 * both
        return np.clip(crossed + self._started, 0.0, 1.0)

    def quantile(self, p: float) -> npt.NDArray:
        """The time by which a share ``p`` has failed, at each point."""
        out = np.where(p <= self._started, 0.0, np.inf)
        inside = (p > self._started) & (p < 1.0 - self._never)
        if inside.any():
            lo = np.full(inside.shape, _FIRST)
            hi = np.full(inside.shape, _LAST)
            for _ in range(60):
                middle = 0.5 * (lo + hi)
                short = self._between(np.exp(middle)) < p
                lo = np.where(short, middle, lo)
                hi = np.where(short, hi, middle)
            out = np.where(inside, np.exp(hi), out)
        return out[:, 0]


def averaged_quantile(
    laws: PassageLaws, weights: npt.NDArray, p: npt.NDArray
) -> npt.NDArray:
    """The quantiles ``p`` of the average of the laws."""
    never = float(weights @ laws.nevers)
    started = float(weights @ laws.starts)
    out = np.where(np.isnan(p), np.nan, np.inf)
    out[p <= started] = 0.0
    inside = (p > started) & (p < 1.0 - never)
    at = p[inside]
    if at.size:
        lo, hi = np.full(at.size, _FIRST), np.full(at.size, _LAST)
        for _ in range(60):
            middle = 0.5 * (lo + hi)
            # (a row a quantile, summed on its own, so that a quantile's last
            # digit does not depend on the others asked for with it)
            each = np.ascontiguousarray((laws.ff(np.exp(middle)).T * weights))
            short = each.sum(axis=1) < at
            lo = np.where(short, middle, lo)
            hi = np.where(short, hi, middle)
        out[inside] = np.exp(hi)
    return out
