r"""A Normal (or, on the log age, a LogNormal) whose spread has covariates, on
failures at known ages: whether there is a best answer, and whether a fit is
it, over every parameter value.

With ``mu = X b`` and ``log sigma = g0 + W g``, ``W`` measured from its mean
over the ``N`` units, the log-likelihood is

.. math::
    -N g_0 - \tfrac12 e^{-2 g_0} \sum_i n_i e^{-2 g'w_i} (y_i - x_i'b)^2

(and a constant). At any ``g`` the best ``b`` is a weighted least squares fit
and the best ``g0`` a formula, so with ``Q(c)`` the least of ``sum c_i (y_i -
x_i'b)^2`` over ``b``, and ``c_i = n_i e^{-2 g'w_i}``, the highest value there
is ``P(g) = -(N/2) (log(Q/N) + 1)``. ``P`` can have several peaks.

1. *A ceiling over a box about* ``g``. ``Q`` is the least of functions linear
   in ``c``: it is concave, and rises with each ``c``. Each ``e^{-2 t}`` lies
   above its tangent ``1 - 2 t``. So at ``g + d``, where every ``d'w_i`` is
   below a half, ``Q`` is at least ``Q`` at the weights ``n_i e^{-2 g'w_i} (1 -
   2 d'w_i)``. Those are linear in ``d``, so this is concave in ``d``, and over
   a box least at one of its corners.
2. *Far away.* Let ``S`` be units with ``d'w_i <= -e < 0``, and ``R`` their
   least ``sum n_i (y_i - x_i'b)^2``. At ``g = r d`` their weights are at least
   ``n_i e^{2 r e}``, so ``Q >= e^{2 r e} R``, and ``P`` is at most ``-(N/2)
   (log(R/N) + 1) - N r e``. Where ``R > 0`` this falls without end.
3. *There is a best answer* if every direction ``d`` has such an ``S``: that
   is, if no plane ``X b`` goes through all the units on one side of a plane
   through the middle of ``W``. ``P`` is then continuous and falls to minus
   infinity every way. The directions are covered by pieces of the faces of a
   cube, each with one ``S`` for all of it.

   If instead a plane does go through all those with ``d'w_i < 0`` and all
   with ``d'w_i = 0`` too, the likelihood has no upper limit, as the spread
   falls to 0 at the first (:mod:`._no_ceiling` looks for that).

``Q`` is worked out from the residuals ``e`` of a fit: for any ``b``,
``sum c e^2 - g'A^{-1}g`` is the least exactly, with ``g`` the slope left and
``A`` its matrix, so that what is not quite level costs the square of that. The
rounding of the sums is allowed for. Where ``A`` is nearly singular, as a few
units have nearly all of the weight, the largest weights are lowered until it
is not: that can only lower ``Q``.
"""

from __future__ import annotations

import itertools
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.utils.linalg import finite_lstsq, finite_svd
from surpyval.utils.maximum_proof import PROVEN_WITHIN

from . import _links
from ._concave import _full_rank

_ROUNDING = 64.0 * float(np.finfo(float).eps)
#: The most boxes looked at before giving up, on request and at a fit; and at
#: a time, and the most numbers in an array of them.
_MOST, AT_THE_FIT = 20_000, 600
_AT_ONCE = 256
_LARGEST = 1_000_000
#: The most units for which one covariate's proof is made at the fit.
_QUICK = 1000
#: The most covariates of the spread that are looked at.
_SPREAD = 3
#: How many sets of units on one side are looked at for each way off.
_THRESHOLDS = 24
#: A sum of squares has to be this share of the whole to be above 0.
_CLEAR = 1e-18
#: The least eigenvalue of a weighted fit's matrix, scaled, that it is taken
#: with, and how many times the largest weights are lowered for that.
_SINGULAR, _CAPS = 1e-8, 60


class Verdict(NamedTuple):
    """What is proven of a fit."""

    #: Whether there is a best answer; ``None`` where that is not known.
    exists: "bool | None"
    #: The most that the fit can be below the best, where it is proven to be
    #: within ``PROVEN_WITHIN``.
    gap: "float | None"
    #: What is missing, in words.
    reason: str = ""
    #: Coefficients of the spread at which the likelihood is higher, where
    #: some were met with.
    better: "npt.NDArray | None" = None


class Spread:
    """The data of the module's words, one row to a unit (or ``n``)."""

    def __init__(
        self,
        y: npt.NDArray,
        n: npt.NDArray,
        X: npt.NDArray,
        W: npt.NDArray,
        log: bool = False,
    ) -> None:
        self.n, self.N = n, float(n.sum())
        self.given = X, W
        self.W = W - (n @ W) / self.N
        self.size = np.sqrt((n @ self.W**2) / self.N)
        self.W = self.W / self.size
        # An orthogonal basis for the planes, and the ages less their fit
        root = np.sqrt(n)[:, None]
        X = X / np.max(np.abs(X), axis=0)
        self.loose = float(np.linalg.cond(X * root))
        self.X = np.linalg.qr(X * root)[0] / root
        self.ages = y
        #: What :meth:`alone` said, by the units.
        self.known: dict = {}
        #: The products of the columns, row by row.
        self.products = (self.X[:, :, None] * self.X[:, None, :]).reshape(
            len(y), -1
        )
        #: What ``P`` leaves out of the log-likelihood.
        self.constant = -0.5 * self.N * float(np.log(2.0 * np.pi))
        if log:
            self.constant -= float(n @ y)
        self.y = y - self.X @ (self.X.T @ (n * y))
        self.y = self.y - self.X @ (self.X.T @ (n * self.y))
        self.whole = float(n @ self.y**2)

    @property
    def quick(self) -> bool:
        """Whether a proof takes little beside the fit."""
        return self.W.shape[1] == 1 and self.n.size <= _QUICK

    def least(self, c: npt.NDArray) -> npt.NDArray:
        """No more than ``Q`` at the weights in each row of ``c``."""
        X, y, k = self.X, self.y, self.X.shape[1]
        top = c.max(axis=1, keepdims=True)
        c, todo = c / top, np.arange(len(c))
        A, size = np.empty((len(c), k, k)), np.empty((len(c), k))
        with np.errstate(all="ignore"):
            for _ in range(_CAPS):
                part = (c[todo] @ self.products).reshape(-1, k, k)
                each = np.sqrt(np.einsum("mjj->mj", part))
                part = part / each[:, :, None] / each[:, None, :]
                A[todo], size[todo] = part, each
                part = np.where(np.isfinite(part), part, 0.0)
                poor = np.linalg.eigvalsh(part)[:, 0] < _SINGULAR
                todo = todo[poor]
                if not todo.size:
                    break
                cap = 1e-3 * c[todo].max(axis=1, keepdims=True)
                c[todo] = np.minimum(c[todo], cap)
            else:
                A[todo], size[todo] = np.eye(k), np.nan
            b = np.zeros((len(c), k))
            for _ in range(3):
                g = ((c * (y - b @ X.T)) @ X) / size
                b = b + np.linalg.solve(A, g[:, :, None])[:, :, 0] / size
            e = y - b @ X.T
            g = ((c * e) @ X) / size
            left = np.linalg.solve(A, g[:, :, None])[:, :, 0]
            Q = np.einsum("mi,mi->m", c, e**2)
            total = c.sum(axis=1)
            # What rounding can do to a residual
            off = np.abs(self.ages).max() + np.abs(y).max()
            off = off + np.abs(b) @ np.abs(X).max(axis=0)
            off = _ROUNDING * self.loose * off
            loss = 2.0 * off * np.sqrt(Q * total) + off**2 * total
            loss = loss + 4.0 * np.abs(np.einsum("mj,mj->m", g, left))
        out = (Q * (1.0 - _ROUNDING) - loss) * top[:, 0]
        return np.where(np.isfinite(out), out, 0.0)

    def alone(self, some: npt.NDArray) -> float:
        """The least sum of squares of the units ``some`` alone, or 0 where it
        is not clear that it is above 0."""
        root = np.sqrt(self.n[some])
        U, parts, _ = finite_svd(
            self.X[some] * root[:, None], full_matrices=False
        )
        big = parts > 1e-7 * parts[0]
        if np.any(parts[~big] > 1e-12 * self.loose * parts[0]):
            return 0.0
        e = self.y[some] * root
        for _ in range(2):
            e = e - U[:, big] @ (U[:, big].T @ e)
        R = float(e @ e)
        return 0.99 * R if R > _CLEAR * self.loose**2 * self.whole else 0.0

    def level(self, Q: npt.NDArray) -> npt.NDArray:
        """``P`` from ``Q``, infinite where that can be 0."""
        with np.errstate(all="ignore"):
            out = -0.5 * self.N * (np.log(Q / self.N) + 1.0)
        return np.where(Q > 0, out, np.inf)

    def over(self, middle: npt.NDArray, half: npt.NDArray) -> npt.NDArray:
        """A ceiling on ``P`` over each box ``middle`` (a row) and ``half``."""
        score = -2.0 * middle @ self.W.T
        shift = score.max(axis=1)
        c = self.n * np.exp(score - shift[:, None])
        out = np.full(len(middle), -np.inf)
        for way in itertools.product((-1.0, 1.0), repeat=middle.shape[1]):
            part = 1.0 - 2.0 * (half * np.array(way)) @ self.W.T
            ok = part.min(axis=1) > 0
            top = np.full(len(middle), np.inf)
            if ok.any():
                Q = self.least(c[ok] * part[ok])
                top[ok] = self.level(Q) - 0.5 * self.N * shift[ok]
            out = np.maximum(out, top)
        return out + _ROUNDING * self.N * (1.0 + np.abs(shift))

    def pairs(
        self, most: npt.NDArray, count: int
    ) -> "list[tuple[float, float]]":
        """``(R, e)`` of the module's second step for up to ``count`` sets of
        the units whose ``d'w`` is at most ``most``, below 0."""
        below = np.unique(-most[most < -1e-6])
        if below.size > count:
            shares = np.linspace(0.0, 1.0, count)
            below = np.quantile(below, shares, method="lower")
        found = []
        for e in below:
            far = most <= -e
            key = far.tobytes()
            if key not in self.known:
                self.known[key] = self.alone(far)
            if self.known[key] > 0:
                found.append((self.known[key], float(e)))
        return found

    def beyond(self, middle: npt.NDArray, half: npt.NDArray) -> float:
        """A ceiling on ``P`` over the box ``middle`` and ``half`` by the
        second step: it holds its digits where :meth:`over` loses them."""
        most = self.W @ middle + np.abs(self.W) @ half
        tops = [
            float(self.level(np.array(R))) - self.N * e
            for R, e in self.pairs(most, 8)
        ]
        return min(tops, default=np.inf)

    def away(self) -> "list[list[tuple[float, float]]] | None":
        """The pairs ``(R, e)`` of the module's second step that hold over
        each of some pieces of the faces of the cube of directions, which
        cover them all; ``None`` where some direction has none."""
        q = self.W.shape[1]
        todo = []
        for j in range(q):
            for way in (-1.0, 1.0):
                middle, half = np.zeros(q), np.ones(q)
                middle[j], half[j] = way, 0.0
                todo.append((middle, half))
        out: list = []
        for _ in range(2000):
            if not todo:
                return out
            middle, half = todo.pop()
            most = self.W @ middle + np.abs(self.W) @ half
            found = self.pairs(most, _THRESHOLDS if q == 1 else 5)
            if found:
                out.append(found)
                continue
            if not half.max() > 1e-3:
                return None
            j = int(np.argmax(half))
            step = np.zeros(q)
            step[j] = 0.5 * half[j]
            todo += [
                (middle - step, half - step),
                (middle + step, half - step),
            ]
        return None

    def reach(self, level: float) -> "float | None":
        """How far off (in the largest of the coefficients) ``P`` is proven to
        be below ``level``, from there on."""
        pieces = self.away()
        if pieces is None:
            return None
        tops = [
            min(
                (float(self.level(np.array(R))) - level) / (self.N * e)
                for R, e in found
            )
            for found in pieces
        ]
        return max(1.0, *tops) * (1.0 + 1e-9)


def _covered(f: Spread, floor: float, far: float, most: int) -> bool:
    """Whether ``P`` is proven to be at most ``floor`` in the cube of the half
    width ``far``."""
    q = f.W.shape[1]
    at_once = max(1, min(_AT_ONCE, _LARGEST // f.n.size))
    # (with few units a box more costs less than a round more)
    pieces = 8 if q == 1 and f.n.size < 500 else 4 if q == 1 else 2
    todo = [(np.zeros(q), np.full(q, far))]
    seen = 0
    while todo:
        now, todo = todo[-at_once:], todo[:-at_once]
        seen += len(now)
        if seen > most:
            return False
        middle, half = (np.array(part) for part in zip(*now))
        top = f.over(middle, half)
        for j in np.flatnonzero(~(top <= floor)):
            if f.beyond(middle[j], half[j]) <= floor:
                continue
            i = int(np.argmax(half[j]))
            if not half[j, i] > 1e-9:
                return False
            less = half[j].copy()
            # (a hair wider, so that rounding leaves no gap between two)
            less[i] = half[j, i] / pieces * (1.0 + 1e-9)
            for k in range(pieces):
                place = middle[j].copy()
                place[i] += half[j, i] * ((2 * k + 1) / pieces - 1.0)
                todo.append((place, less))
    return True


def spread_of(bound: Any, data: Any, held: dict) -> "Spread | None":
    """The data of a fit of ``bound``, where it is one of those covered."""
    family = family_of(bound.dist)
    if family not in ("Normal_", "LogNormal_") or any(
        name in bound.parameter_names or value != 0
        for name, value in held.items()
    ):
        return None
    if any(
        name != _links.default_link(bounds)
        for name, bounds in zip(bound.links, bound.bounds)
    ):
        return None
    if np.any(np.asarray(data.c) != 0) or np.any(
        np.isfinite(np.asarray(data.t, dtype=float))
        & (np.asarray(data.t, dtype=float) != bound.dist.support[0])
    ):
        return None
    coefs = bound._coefficient_names(None)
    columns: list = [[], []]
    at = 0
    for i, cols in enumerate(bound._require_positions()):
        for col in cols:
            if coefs[at] not in held:
                columns[i].append(int(col))
            at += 1
    if not 0 < len(columns[1]) <= _SPREAD:
        return None
    n = np.asarray(data._likelihood_counts(), dtype=float)
    kept = n > 0
    if not np.any(kept):
        return None
    Z = np.asarray(data.Z, dtype=float)[kept]
    y = np.asarray(data.x, dtype=float)[kept]
    if family == "LogNormal_":
        if not np.all(y > 0):
            return None
        y = np.log(y)
    X = np.column_stack([np.ones(len(y)), Z[:, columns[0]]])
    W = Z[:, columns[1]]
    if not (_full_rank(X) and _full_rank(np.column_stack([X[:, 0], W]))):
        return None
    return Spread(y, n[kept], X, W, family == "LogNormal_")


def higher(f: Spread, slopes: npt.NDArray) -> "npt.NDArray | None":
    """The slopes of the log of a spread with one covariate at which the
    log-likelihood is higher than at ``slopes``, the best of many; ``None``
    where it is at none of them."""
    if f.W.shape[1] != 1:
        return None
    g = np.asarray(slopes, dtype=float) * f.size
    level = float(f.over(g[None, :], np.zeros((1, 1)))[0])
    far = f.reach(level) if np.isfinite(level) else None
    if far is None:
        return None
    grid = np.linspace(-far, far, 1001)[:, None]
    top = np.concatenate(
        [f.over(part, np.zeros(part.shape)) for part in np.split(grid, [500])]
    )
    best = int(np.argmax(np.where(np.isfinite(top), top, -np.inf)))
    if not top[best] > level + PROVEN_WITHIN:
        return None
    return grid[best] / f.size


def parameters(f: Spread, slopes: npt.NDArray) -> npt.NDArray:
    """The fit with the ``slopes`` of the log of the spread, the rest at
    their best: the location and the spread where the covariates are 0, the
    location's coefficients and the ``slopes``."""
    X, W = f.given
    score = W @ slopes
    middle = float(f.n @ score) / f.N
    root = np.sqrt(f.n) * np.exp(middle - score)
    b = finite_lstsq(X * root[:, None], f.ages * root, rcond=None)[0]
    Q = float(np.sum(((f.ages - X @ b) * root) ** 2))
    spread = np.sqrt(Q / f.N) * np.exp(-middle)
    return np.concatenate([b[:1], [spread], b[1:], slopes])


def check(
    f: Spread,
    slopes: npt.NDArray,
    level: "float | None" = None,
    most: int = _MOST,
) -> Verdict:
    """What is proven of the fit with the coefficients ``slopes`` of the log
    of the spread, of the log-likelihood ``level`` (its other parameters are
    at their best where that is not given). ``most`` is how many boxes are
    looked at before giving up."""
    g = np.asarray(slopes, dtype=float) * f.size
    zero = np.zeros((1, g.size))
    best = float(f.over(g[None, :], zero)[0])
    if not np.isfinite(best):
        return Verdict(None, None, "a plane goes through every age")
    level = best if level is None else level - f.constant
    far = f.reach(level)
    if far is None:
        return Verdict(None, None, _SPIKE)
    if best > level + 0.4 * PROVEN_WITHIN:
        # (short of the best with its own slopes)
        return Verdict(True, None, "the fit is not at a peak", slopes)
    if _covered(f, level + PROVEN_WITHIN, far, most):
        return Verdict(True, PROVEN_WITHIN)
    return Verdict(True, None, _MORE, higher(f, slopes))


_MORE = "a higher peak could not be ruled out"
_SPIKE = (
    "the spread can fall to 0 at units whose ages the covariates explain "
    "exactly"
)
