"""A dependence that follows covariates: whether the coefficients that a fit
found are proven to be the likeliest, the margins held.

Each row has a parameter of its own, ``eta = w' g`` through the family's link,
``w`` its row of the design with the intercept.

*As many different rows of the design as coefficients* (one covariate that
names two groups, say). Then the parameters of the groups are free of each
other, the likelihood is a product of one factor for each, and each has the
proof of a family with one number (:func:`by_group`).

*The Frank and the Gaussian, any covariates* (:func:`prove`), whose links are
linear in the number that ``_curvature`` works in: the parameter itself, and
``atanh(rho)``. That gives, over any box of coefficients, a number ``K_i`` that
the second derivative of row ``i`` in its ``eta`` is nowhere above. So with
``c`` the centre, ``G`` the slope there and ``M = sum K_i w_i w_i'``, the
log-likelihood at ``c + d`` is at most ``L(c) + G d + d' M d / 2``.

1. *Beside the fit* there is a box on which ``M`` is negative definite: there
   the log-likelihood is concave, and at most ``L + G (-M)^-1 G / 2``.
2. *Far out* the rows observed in both series are below ``log 6.5 + log(1 +
   |eta|) - |eta| d`` for the Frank, ``d`` the smaller of ``|u - v|`` and ``|u
   + v - 1|``, and below ``|eta| + (e - eta^2 d) / 4`` for the Gaussian, ``d``
   the smaller and ``e`` half the larger of ``(a - b)^2`` and ``(a + b)^2``, of
   the normal scores; every other row is at most 0. The sum of ``|w_i' g| d_i``
   is a norm of ``g`` where the design of the rows with ``d > 0`` has full
   rank. So outside some box all is below the fit, and a maximum exists.
3. *Between them* boxes are split until the bound on each is below the fit's
   value, or a value above it turns up.

A row known to an interval has no slope at a point here, only a range, so
nothing is said of the fit where there is one.

For the Clayton, the Gumbel and the Joe an ``eta`` far below 0 is
independence, which a row can come near for ever: the likelihood need not have
a highest point at finite coefficients, and nothing is said of them here.
"""

from __future__ import annotations

import functools
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import ndtr, ndtri, owens_t

from surpyval.utils.intervals import widened
from surpyval.utils.maximum_proof import PROVEN_WITHIN

from . import _proof
from ._curvature import (
    FrankCells,
    GaussianCells,
    Points,
    _log_sinhc_bend,
    _tightest,
)

#: The most boxes that a proof may take, and how many are done at a time.
_MOST_BOXES, _AT_ONCE = 40_000, 32
#: Into how many parts the cell of a censored Frank row is cut
_PARTS = 6
#: Half the width of the box beside the fit, in standard errors, tried in turn
_BESIDE = (1.0, 0.5, 0.25, 0.1, 0.04, 0.015)


class Found(NamedTuple):
    """The coefficients (those given, or likelier ones), the most that the
    log-likelihood there can be below its highest value, or ``None``, and
    whether a maximum is proven to exist."""

    entries: npt.NDArray
    short_by: float | None
    exists: bool


def by_group(
    family: Any,
    dims: list,
    weights: Any,
    W: npt.NDArray,
    theta: npt.NDArray,
    within: float = PROVEN_WITHIN,
) -> float | None:
    """The most that the log-likelihood can be below its highest value at the
    parameters ``theta`` (one a row), where the rows of ``W`` are as many
    different ones as it has columns; ``None`` where that is not proven, or
    where the best for some group is no value of the link."""
    if not _proof.covers(family):
        return None
    different, group = np.unique(W, axis=0, return_inverse=True)
    if len(different) != W.shape[1]:
        return None
    if np.linalg.matrix_rank(different) < W.shape[1]:
        return None
    group = np.ravel(group)
    low, high = family.bounds[0]
    total = 0.0
    for g in range(len(different)):
        at = group == g
        own = [_part(d, at) for d in dims]
        here = float(theta[at][0])
        n = np.asarray(weights, dtype=float)[at]
        found = _proof.prove(family, own, n, here, within / len(different))
        if found is None or found.short_by is None:
            return None
        if found.theta != here:
            # (it moved to the top of its peak: what the fit's own is short by)
            zero = [{**d, "logf": np.zeros_like(d["logf"])} for d in own]
            with np.errstate(all="ignore"):
                short = family.neg_ll([here], zero, n) - family.neg_ll(
                    [found.theta], zero, n
                )
            if not short <= within:
                return None
            total += max(float(short), 0.0)
        if here in (low, high):
            return None
        total += found.short_by
    return total if total <= 3 * within else None


def _part(d: dict, at: npt.NDArray) -> dict:
    return {k: v[at] if isinstance(v, np.ndarray) else v for k, v in d.items()}


class _Problem:
    """The log-likelihood in the coefficients."""

    def __init__(
        self, family: Any, dims: list, weights: Any, W: npt.NDArray
    ) -> None:
        n = np.asarray(weights, dtype=float)
        at = n > 0
        self.gaussian = family.name == "Gaussian"
        self.n, self.W = n[at], np.asarray(W, dtype=float)[at]
        self.dims = [_part(d, at) for d in dims]
        for d in self.dims:
            d["logf"] = np.zeros_like(np.asarray(d["logf"], dtype=float))
        from ._regression_engine import Dependence

        self.link = Dependence(family, self.W, ["g"] * self.W.shape[1])
        # The rows by kind, each knowing which it is; and again with the second
        # series turned, for the Frank's negative side
        number = np.arange(1.0, self.n.size + 1.0)
        self.sides = [
            _proof.rows_of(self.dims, number, False, turned)
            for turned in ((False,) if self.gaussian else (False, True))
        ]
        near = np.minimum(*(_proof._to_a_side(d) for d in self.dims))
        self.rounding = (
            _proof._ROUNDING * self.n * (1.0 + _proof._NEAR_A_SIDE / near)
        )
        for d in self.dims:
            self.rounding = self.rounding / _proof._width(d)
        wide = (self.dims[0]["c"] == 2) | (self.dims[1]["c"] == 2)
        self.difference = np.where(
            wide, _proof._DIFFERENCE * self.n * (1.0 - np.log(near)), 0.0
        )

    @property
    def known(self) -> bool:
        return not any(d["has_trunc"] for d in self.dims)

    def value(self, g: npt.NDArray) -> tuple[float, float]:
        """The log-likelihood, and the most that rounding can have changed it
        by (as ``_proof.Problem.value``)."""
        known = np.ones(self.n.size, dtype=bool)
        rows = self.link._rows_loglik(g, self.dims, known)
        if not (known & np.isfinite(rows)).all():
            return -np.inf, np.inf
        eta = np.abs(self.W @ g)
        strain = (
            np.cosh(np.minimum(eta, 300.0)) if self.gaussian else 1 + eta / 30
        )
        error = self.rounding * (1.0 + np.abs(rows)) + self.difference * (
            np.exp(-np.maximum(rows, np.log(_proof._SMALL_DIFFERENCE)))
        )
        return float(self.n @ rows), float(strain @ error)

    # -- the curvature of each row ------------------------------------------
    def curvature(self, lo: npt.NDArray, hi: npt.NDArray) -> tuple:
        """The range of each row's slope and the most its second derivative
        is, for its own ``eta`` between ``lo`` and ``hi`` (a row for each box,
        a
        column for each row of data)."""
        if self.gaussian:
            return self._side(0, lo, hi)
        up = self._side(0, np.maximum(lo, 0.0), np.maximum(hi, 0.0))
        down = self._side(1, np.maximum(-hi, 0.0), np.maximum(-lo, 0.0))
        down = -down[1], -down[0], down[2]
        plus, minus = hi > 0, lo < 0
        only = ~minus, ~plus & minus
        out = []
        for k, join in enumerate((np.minimum, np.maximum, np.maximum)):
            both = join(up[k], down[k])
            out.append(
                np.where(only[0], up[k], np.where(only[1], down[k], both))
            )
        return tuple(out)

    def _side(self, side: int, lo: npt.NDArray, hi: npt.NDArray) -> tuple:
        out = [np.zeros(lo.shape) for _ in range(3)]
        rows = self.sides[side]
        assert rows is not None
        for r in rows:
            at = r.n.astype(int) - 1
            a, b = lo[:, at], hi[:, at]
            # A censored Frank row's ranges narrow slowly: its cells in parts
            parts = 1 if self.gaussian or r.kind == "density" else _PARTS
            found = []
            for m in range(parts):
                w = (b - a) / parts
                last = b if m == parts - 1 else a + (m + 1) * w
                found.append(self._of_kind(r, a + m * w, last))
            ranges = [
                functools.reduce(join, each)
                for join, each in zip(
                    (np.minimum, np.maximum, np.maximum), zip(*found)
                )
            ]
            for k, x in enumerate(ranges):
                bad = np.isnan(x)
                worst = -np.inf if k == 0 else np.inf
                out[k][:, at] = np.where(bad, worst, x)
        return tuple(out)

    def _of_kind(self, r: Any, a: npt.NDArray, b: npt.NDArray) -> tuple:
        """The least and the greatest slope, and the most the second derivative
        is, of rows of one kind."""
        cells = (GaussianCells if self.gaussian else FrankCells)(a, b)
        forms = [cells]
        if not self.gaussian:
            # (one form for parameters near 0, one for the others: both
            # hold, and each row has cells of its own)
            forms = [FrankCells(a, b), FrankCells(a, b)]
            forms[0].near, forms[1].near = True, False
        if self.gaussian:
            u, v = (
                widened(ndtri(p), ndtri(q), 1e-13)
                for p, q in ((r.u0, r.u1), (r.v0, r.v1))
            )
            p = Points(u, u, v, v)
        else:
            u, v = (widened(p, q) for p, q in ((r.u0, r.u1), (r.v0, r.v1)))
            p = Points(
                u,
                widened(1.0 - r.u1, 1.0 - r.u0),
                v,
                widened(1.0 - r.v1, 1.0 - r.v0),
            )
        curve = cells.side(p) if r.kind == "side" else None
        if curve is None and r.kind in _proof._QUADRANTS:
            corner = {
                "low": (r.u0, r.v0, r.u1, r.v1),
                "high": (r.u1, r.v1, r.u0, r.v0),
                "side": (r.u0, r.v1, r.u1, r.v0),
            }[r.kind]
            # (it rises with the parameter, but "side" falls)
            first, last = (b, a) if r.kind == "side" else (a, b)
            least = self._mass(r.kind, corner[0], corner[1], first)
            most = self._mass(r.kind, corner[2], corner[3], last)
            slack = 4e-15 if self.gaussian else 0.0
            mass = widened(least - slack, most + slack, 1e-10)
            sign = _proof._QUADRANTS[r.kind]
            curve = _tightest([f.quadrant(p, sign, mass) for f in forms])
        elif curve is None:
            name = {
                "density": "density",
                "below": "below_given",
                "above": "above_given",
            }[r.kind]
            curve = _tightest([getattr(f, name)(p) for f in forms])
        top = curve.bend.hi
        if not self.gaussian and r.kind == "density" and not r.wide:
            top = np.fmin(top, _frank_density(r, p, a, b))
        if r.wide:
            top = top + 0.25 * (curve.slope.hi - curve.slope.lo) ** 2
        return curve.slope.lo, curve.slope.hi, top

    def _mass(self, kind: str, u: Any, v: Any, t: npt.NDArray) -> Any:
        if self.gaussian:
            a, b, rho = ndtri(u), ndtri(v), np.tanh(t)
            if kind == "high":
                a, b = -a, -b
            elif kind == "side":
                b, rho = -b, -rho
            return _normal_cdf2(*np.broadcast_arrays(a, b, rho))
        if kind == "high":
            u, v = 1.0 - u, 1.0 - v
        s = np.maximum(t, 1e-12)
        with np.errstate(over="ignore"):
            inner = np.expm1(-s * u) * np.expm1(-s * v) / np.expm1(-s)
        return -np.log1p(inner) / s

    # -- far out --------------------------------------------------------------
    def crude(self, lo: npt.NDArray, hi: npt.NDArray) -> npt.NDArray:
        """A number that the log-likelihood is nowhere above for ``eta``
        between ``lo`` and ``hi``, from the rows observed in both series."""
        u, v, n, both = self._both()
        lo, hi = lo[:, both], hi[:, both]
        if self.gaussian:
            a, b = ndtri(u), ndtri(v)
            most = np.maximum(np.abs(lo), np.abs(hi))
            with np.errstate(over="ignore"):
                down = (a - b) ** 2 * np.exp(2 * lo)
                down = down + (a + b) ** 2 * np.exp(-2 * hi)
            each = np.logaddexp(most, -most) - np.log(2.0)
            each = each + 0.25 * (a * a + b * b) - 0.125 * down
        else:
            up, down = np.maximum(lo, 0.0), np.maximum(-hi, 0.0)
            most = np.maximum(np.abs(lo), np.abs(hi))
            each = np.log(6.5) + np.log1p(most)
            each = each - up * np.abs(u - v) - down * np.abs(u + v - 1.0)
        each = each + 1e-9 * (1.0 + np.abs(each))
        return np.asarray(each @ n)

    def _both(self) -> tuple:
        c = [np.asarray(d["c"]) for d in self.dims]
        both = (c[0] == 0) & (c[1] == 0)
        u, v = (np.asarray(d["u"], dtype=float)[both] for d in self.dims)
        return u, v, self.n[both], both

    def reach(self, S: npt.NDArray, level: float) -> float | None:
        """``s`` such that the log-likelihood is below ``level`` at every ``g =
        S h`` with some ``|h_j| > s``; ``None`` where that is not shown."""
        u, v, n, both = self._both()
        X = (self.W @ S)[both]
        if not n.size:
            return None
        N, q = float(n.sum()), np.abs(X).sum(axis=1).max()
        if self.gaussian:
            a, b = ndtri(u), ndtri(v)
            p, r = (a - b) ** 2, (a + b) ** 2
            d, e = np.minimum(p, r), 0.5 * np.maximum(p, r)
            H = (X.T * (n * d)) @ X
            k = 0.25 * float(np.linalg.eigvalsh(H)[0]) * (1.0 - 1e-9)
            rest = 0.25 * float(n @ e)

            def top(s: float) -> tuple[float, float]:
                return N * q * s + rest - k * s * s, N * q - 2 * k * s

        else:
            d = np.minimum(np.abs(u - v), np.abs(u + v - 1.0))
            k = _least_norm(X, n * d) * (1.0 - 1e-9)
            rest = N * float(np.log(6.5))

            def top(s: float) -> tuple[float, float]:
                return (
                    N * np.log1p(q * s) + rest - k * s,
                    N * q / (1.0 + q * s) - k,
                )

        if not k > 0:
            return None
        s = 1.0
        for _ in range(200):
            value, slope = top(s)
            # (concave in s, so from there on it falls)
            if slope < 0 and value < level - 1e-6 * (1.0 + abs(level)):
                return s
            s *= 1.3
        return None


def _normal_cdf2(a: Any, b: Any, rho: Any) -> npt.NDArray:
    """``elliptical._normal_cdf2`` with a correlation for each point."""
    s = np.where(rho < 0, -1.0, 1.0)
    gap = 1.0 - np.abs(rho)
    sigma = np.sqrt(gap * (1.0 + np.abs(rho)))
    d = b - s * a
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        one = (d + s * gap * a) / (a * sigma)
        two = (s * gap * b - s * d) / (b * sigma)
    one = np.where(a == 0, np.where(b < 0, -np.inf, np.inf), one)
    two = np.where(b == 0, np.where(a < 0, -np.inf, np.inf), two)
    out = 0.5 * (ndtr(a) + ndtr(b)) - owens_t(a, one) - owens_t(b, two)
    low, high = np.minimum(a, b), np.maximum(a, b)
    out = out - np.where((low < 0) & (high >= 0), 0.5, 0.0)
    centre = 0.25 + np.arctan2(rho, sigma) / (2.0 * np.pi)
    return np.clip(np.where((a == 0) & (b == 0), centre, out), 0.0, 1.0)


def _frank_density(r: Any, p: Points, lo: Any, hi: Any) -> npt.NDArray:
    """The most that the second derivative of a Frank's log density is between
    ``lo`` and ``hi``, from its value at the middle.

    With ``f = log(sinh(theta/2)/(theta/2))`` the log density is ``f - 2 k``,
    ``k`` the log of an integral of ``e^(theta t)`` over a set of ``t`` of
    length ``R = (1 + |1 - u - v| + |u - v|)/2`` from end to end
    (``research/best_answer/copulas``, section 4). The second derivative of
    ``f`` falls, and the third of ``k`` is a third central moment of a law on
    such a set, at most ``R^3/(6 sqrt(3))`` in size."""
    middle = 0.5 * (lo + hi)
    forms = [FrankCells(middle, middle), FrankCells(middle, middle)]
    forms[0].near, forms[1].near = True, False
    here = _tightest([f.density(p) for f in forms]).bend.hi
    R = 0.5 * (1.0 + np.abs(1.0 - r.u0 - r.v0) + np.abs(r.u0 - r.v0))
    # (each within 1e-7 of its value, from above)
    moved = _log_sinhc_bend(lo) - _log_sinhc_bend(middle) + 1e-7
    return np.asarray(here + moved + 0.1925 * R**3 * 0.5 * (hi - lo))


def _least_norm(X: npt.NDArray, c: npt.NDArray) -> float:
    """The least of ``sum c_i |x_i' h|`` over ``h`` with largest entry 1 in
    size, for one or two columns; for more, a number it is not below."""
    p = X.shape[1]
    if p == 1:
        return float(c @ np.abs(X[:, 0]))
    if p == 2:
        # On each side of the square it is convex and linear between the points
        # where some x_i' h is 0
        best = np.inf
        for j in (0, 1):
            with np.errstate(divide="ignore", invalid="ignore"):
                t = -X[:, j] / X[:, 1 - j]
            t = np.r_[t[np.abs(t) < 1.0], -1.0, 1.0]
            h = np.ones((2, t.size))
            h[1 - j] = t
            best = min(best, float((c @ np.abs(X @ h)).min()))
        return best
    # sum c |x' h| >= sum c (x' h)^2 / max |x' h|
    H = (X.T * c) @ X
    return float(np.linalg.eigvalsh(H)[0] / np.abs(X).sum(axis=1).max())


def prove(
    family: Any,
    dims: list,
    weights: Any,
    W: npt.NDArray,
    entries: npt.ArrayLike,
    within: float = PROVEN_WITHIN,
    most: int = _MOST_BOXES,
) -> Found:
    """What is proven of the coefficients ``entries`` of a dependence of the
    Frank or Gaussian ``family`` that follows the design ``W``."""
    entries = np.asarray(entries, dtype=float)
    if not _proof.covers(family) or family.name not in ("Frank", "Gaussian"):
        return Found(entries, None, False)
    problem = _Problem(family, dims, weights, W)
    if not problem.known or not np.isfinite(entries).all():
        return Found(entries, None, False)
    with np.errstate(all="ignore"):
        return _prove(problem, entries, within, most)


def far_out(
    family: Any,
    dims: list,
    weights: Any,
    W: npt.NDArray,
    entries: npt.NDArray,
) -> bool:
    """Whether the log-likelihood is proven to be below its value at
    ``entries`` everywhere outside some box, so that it has a maximum."""
    if family.name not in ("Frank", "Gaussian") or not _proof.covers(family):
        return False
    if not np.isfinite(entries).all():
        return False
    problem = _Problem(family, dims, weights, W)
    with np.errstate(all="ignore"):
        here, error = problem.value(entries)
        return bool(
            problem.known
            and np.isfinite(here)
            and problem.reach(_units(problem), here - error) is not None
        )


def _units(problem: _Problem) -> npt.NDArray:
    """Coordinates in which the design is square to itself."""
    root = np.linalg.cholesky(problem.W.T @ problem.W)
    return np.asarray(np.linalg.inv(root)).T


def _prove(
    problem: _Problem, at: npt.NDArray, within: float, most: int
) -> Found:
    here, error = problem.value(at)
    if not np.isfinite(here):
        return Found(at, None, False)
    exists = problem.reach(_units(problem), here - error) is not None
    if not exists or any(r.wide for r in problem.sides[0] or []):
        return Found(at, None, exists)
    for _ in range(4):
        # Newton's method to the top of the peak
        here, error = problem.value(at)
        for _ in range(30):
            slope, H = _at_a_point(problem, at)
            most_h = float(np.linalg.eigvalsh(H)[-1])
            shift = (
                0.0 if most_h < 0 else 2.0 * most_h + 1e-3 * problem.n.sum()
            )
            step = np.linalg.solve(shift * np.eye(at.size) - H, slope)
            if slope @ step < 1e-14:
                break
            for _ in range(20):
                there, e = problem.value(at + step)
                if there >= here - 1e-13 * (1.0 + abs(here)):
                    break
                step = 0.25 * step
            else:
                break
            at, here, error = at + step, there, e
        slope, H = _at_a_point(problem, at)
        if not np.linalg.eigvalsh(H)[-1] < 0:
            return Found(at, None, exists)
        S = np.linalg.inv(np.linalg.cholesky(-H)).T
        reach = problem.reach(S, here - error)
        if reach is None or not 4 * error < 0.1 * within:
            return Found(at, None, exists)
        found = _covered(problem, at, S, here, error, reach, within, most)
        if isinstance(found, float):
            return Found(at, found, exists)
        if found is None:
            return Found(at, None, exists)
        at = found  # (a likelier point: again from there)
    return Found(at, None, exists)


def _at_a_point(problem: _Problem, at: npt.NDArray) -> tuple:
    """The slope and about the second derivative at ``at``."""
    eta = (problem.W @ at)[None, :]
    lo, hi, top = problem.curvature(eta, eta)
    slope = problem.W.T @ (problem.n * 0.5 * (lo + hi)[0])
    H = (problem.W.T * (problem.n * top[0])) @ problem.W
    return slope, H


def _covered(
    problem: _Problem,
    at: npt.NDArray,
    S: npt.NDArray,
    here: float,
    error: float,
    reach: float,
    within: float,
    most: int,
) -> Any:
    """The most that the log-likelihood can be above ``here`` anywhere, a
    point with a higher one, or ``None`` where neither is found."""
    p = at.size
    X = problem.W @ S
    spread = np.abs(X)
    level = here + 0.5 * within

    def bounds(c: npt.NDArray, r: npt.NDArray) -> tuple:
        """For boxes in standard errors about ``at`` (centres, half widths):
        the least and the greatest of ``-M``'s and the slope's parts."""
        eta = (problem.W @ at)[None, :] + c @ X.T
        half = r @ spread.T * (1.0 + 1e-12) + 1e-12 * (1.0 + np.abs(eta))
        _, _, K = problem.curvature(eta - half, eta + half)
        near = 1e-12 * (1.0 + np.abs(eta))
        lo, hi, _ = problem.curvature(eta - near, eta + near)
        M = np.einsum("bi,ij,ik->bjk", K * problem.n, X, X)
        middle = (0.5 * (lo + hi) * problem.n) @ X
        off = (0.5 * (hi - lo) * problem.n) @ spread
        return M, middle, off

    # 1. Beside the fit
    for size in _BESIDE:
        r0 = np.full(p, size)
        M, g, off = bounds(np.zeros((1, p)), r0[None, :])
        if not np.isfinite(M).all():
            continue
        steepest = np.linalg.eigvalsh(M[0])[-1]
        if steepest < -1e-3:
            break
    else:
        return None
    size_g = np.abs(g[0]) + off[0]
    gap = 0.5 * float(size_g @ size_g) / -steepest
    if not gap < 0.4 * within:
        return None
    # 2. and 3. The rest, out to where all is below
    far = reach + np.abs(np.linalg.solve(S, at)) * (1.0 + 1e-9)
    low, high = -far, far
    boxes = []
    for j in range(p):
        for a, b in ((low[j], -r0[j]), (r0[j], high[j])):
            lo, hi = np.r_[-r0[:j], low[j:]], np.r_[r0[:j], high[j:]]
            lo[j], hi[j] = a, b
            boxes.append((lo, hi))
    lows = np.array([b[0] for b in boxes])
    highs = np.array([b[1] for b in boxes])
    done = 0
    while len(lows):
        done += min(len(lows), _AT_ONCE)
        if done > most:
            return None
        lo, hi = lows[-_AT_ONCE:], highs[-_AT_ONCE:]
        lows, highs = lows[:-_AT_ONCE], highs[:-_AT_ONCE]
        c, r = 0.5 * (lo + hi), 0.5 * (hi - lo) * (1.0 + 1e-12)
        eta = (problem.W @ at)[None, :] + c @ X.T
        half = r @ spread.T * (1.0 + 1e-12) + 1e-12 * (1.0 + np.abs(eta))
        near = ~(problem.crude(eta - half, eta + half) <= level)
        lo, hi, c, r = lo[near], hi[near], c[near], r[near]
        if not near.any():
            continue
        M, g, off = bounds(c, r)
        values = np.empty(len(c))
        for i, at_c in enumerate(c):
            v, e = problem.value(at + S @ at_c)
            if np.isfinite(v) and v - e > level:
                return at + S @ at_c
            values[i] = v + e
        # (a value too small for a float says nothing, but a smaller box may)
        top = np.where(np.isnan(values) | np.isinf(values), np.inf, values)
        size_g = np.abs(g) + off
        linear = np.sum(size_g * r, axis=1)
        diagonal = np.einsum("bjj->bj", M)
        cross = np.abs(M).sum(axis=2) - np.abs(diagonal)
        curved = 0.5 * np.sum(
            np.maximum(diagonal + cross, 0.0) * r * r, axis=1
        )
        most_there = top + linear + curved
        ok = np.isfinite(M).all(axis=(1, 2))
        # A concave parabola's top is another bound
        for k in np.flatnonzero(ok & ~(most_there <= level)):
            m = np.linalg.eigvalsh(M[k])[-1]
            if m < 0:
                peak = top[k] + 0.5 * float(size_g[k] @ size_g[k]) / -m
                most_there[k] = min(most_there[k], peak)
        # Along one side at a time the slope and the bend work together
        q = diagonal + cross
        with np.errstate(all="ignore"):
            each = np.where(
                (q < 0) & (size_g < -q * r),
                -0.5 * size_g**2 / q,
                size_g * r + 0.5 * q * r * r,
            )
        most_there = np.fmin(most_there, top + each.sum(axis=1))
        open_ = ~(ok & (most_there <= level))
        if not open_.any():
            continue
        lo, hi, cost = lo[open_], hi[open_], (each * 1.0)[open_]
        cost = np.where(np.isfinite(cost), cost, (hi - lo) * 1e6)
        side = np.argmax(np.maximum(cost, 1e-12 * (hi - lo)), axis=1)
        own = np.arange(len(side))
        middle = 0.5 * (lo[own, side] + hi[own, side])
        if (hi[own, side] - lo[own, side] < 1e-6).any():
            return None
        upper, lower = lo.copy(), hi.copy()
        upper[own, side], lower[own, side] = middle, middle
        lows = np.concatenate([lows, lo, upper])
        highs = np.concatenate([highs, lower, hi])
    return max(0.5 * within, gap) + error
