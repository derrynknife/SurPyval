r"""A law of a location and a spread, both on lines in covariates, on failures
at known ages and units still running, or found failed, at an age: whether a
fit is the maximum, over every parameter value.

The laws are those of ``z = b_i (y_i - x_i'm)``, ``y`` the age or its log and
``b_i = b_0 e^{w_i'g}`` one over the spread (a Weibull's shape). With ``u = b_0
y - x'c`` a row adds ``n l(e^{w'g} u)`` to the log-likelihood, and a failure
``n log b_0`` and ``n w'g`` too; ``w`` is measured from its mean over the
failures, so that the last add to nothing. ``l`` is a log density with its mode
at 0, or the log of the chance of being above ``z`` or below it. Each is
concave, so at any ``g`` the log-likelihood is concave in ``(b_0, c)``, and its
highest value ``P(g)`` can be found. Over ``g`` it can have several peaks.

1. *A ceiling at every* ``g``. For any number ``s``, ``l(z) <= s z + psi(s)``,
   ``psi(s)`` the highest ``l(z) - s z``. Take ``s_i`` at ``g``, the slopes at
   the best ``(b_0, c)`` there, and at ``g + d`` the slopes ``s_i e^{-w_i'd}``.
   Then ``s_i z_i`` is the same number at both, ``q_i u_i / n_i`` with ``q_i =
   n_i s_i e^{w_i'g}``. The ``q`` are level in ``c`` (``sum q_i x_i = 0``), and
   with ``K = -sum q_i y_i > 0`` and ``R`` failures

   .. math::
       P(g + d) \le R \log(R / K) - R + \sum_i n_i \psi_i(s_i e^{-w_i'd})

   It touches ``P`` at ``d = 0``. ``psi`` is infinite where no slope of ``l``
   is as steep: a Gumbel's is below 1, and near it at a failure far below the
   rest. So that ``s_i e^{-w_i'd}`` stays short of that, all the ``s`` are
   first made less by one factor, which leaves them level and costs the square
   of it.
2. *Over a box* that is highest at a corner, but for a little. Along ``t =
   w'd``, the second derivative of ``psi(s e^{-t})`` is ``l'(z)^2 / (-l''(z)) -
   z l'(z)``, at the ``z`` where ``l' = s e^{-t}``.

   - For a density ``z l'(z) <= 0``, as its mode is at 0: it is convex.
   - For the log of a chance ``z l'(z) = (z_2 f(z_2) - z_1 f(z_1)) / (F(z_2) -
     F(z_1))``, over the range from ``z_1`` to ``z_2``. That is the derivative
     of ``z f`` over that of ``F`` somewhere in the range (Cauchy), ``1 + z
     f'(z) / f(z) <= 1``. So with ``t^2 / 2`` added it is convex.

   A convex function of ``d`` is highest over a box at one of its corners.
3. *Far away.* A log-concave density with its mode at 0 has ``l(z) <= a - k
   |z|`` for some ``k > 0``. If the failures with ``w'd >= e > 0`` are on no
   plane ``x'm``, the least sum of their distances to one is ``D > 0``. At ``g
   = r d`` the log-likelihood is then at most ``R log b_0 + a R - k b_0 e^{r e}
   D``, the others' logs of chances being at most 0. At its best ``b_0`` that
   is ``R (log(R / (k D)) - 1 + a) - R r e``: it falls without end. This is
   the test of :mod:`._normal_spread`, on the failures alone.
4. *There is a best answer* where 3 holds every way and the failures'
   covariates ``x`` are independent: ``b_0`` and ``c`` cannot run off either
   while ``g`` stays, as ``R log b_0`` falls to minus infinity one way, and the
   failures' distances from a plane take it there every other.

What is missing: rows known only between two ages, units seen through windows
(their part is not concave in ``(b_0, c)``), and a law that is not of a
location and a spread, a Gamma with a shape on covariates.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize
from scipy.special import log_ndtr

from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.utils.maximum_check import MaximumCheck
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import PASSED_CHECKS
from surpyval.utils.surpyval_data import SurpyvalData
from surpyval.utils.weights import as_weighted

from . import _by_groups, _links, _normal_spread
from ._by_groups import Existence
from ._concave import _full_rank
from ._no_ceiling import has_no_ceiling
from ._normal_spread import _SPREAD, AT_THE_FIT, Spread, Verdict  # noqa: F401

_ROUNDING = 64.0 * float(np.finfo(float).eps)
_HALF_LOG_2PI = 0.5 * float(np.log(2.0 * np.pi))
#: The most boxes looked at before giving up, and the most numbers in an array
#: of them.
_MOST = 20_000
_LARGEST = 400_000
#: The most units for which one covariate's proof is made at the fit, and with
#: units whose ``psi`` is a search.
_QUICK, _QUICK_SEARCHED = 250, 60
#: A ``z`` further than this from the middle is no start for a search.
_FAR = 30.0
#: How many times a slope's own share of what is left it can take up.
_EVENLY = 1e7


# -- the laws -----------------------------------------------------------------
#
# Each part: ``l`` with two derivatives, and ``psi`` (infinite where there is
# no highest value), which it is between the two slopes given.

Part = tuple[Callable, Callable, float, float]
_INF = float("inf")


def _x_log_x(m: npt.NDArray) -> npt.NDArray:
    with np.errstate(all="ignore"):
        out = np.where(m > 0, m * np.log(np.where(m > 0, m, 1.0)), 0.0)
    return np.where(m < 0, np.inf, out)


def _turned(part: Part) -> Part:
    """The part of the law of ``-z``."""

    def ell(z: npt.NDArray) -> tuple:
        value, slope, bend = part[0](-z)
        return value, -slope, bend

    return ell, lambda s: part[1](-s), -part[3], -part[2]


def _normal(z: npt.NDArray) -> tuple:
    return -0.5 * z**2 - _HALF_LOG_2PI, -z, np.full_like(z, -1.0)


def _normal_above(z: npt.NDArray) -> tuple:
    value = log_ndtr(-z)
    h = np.exp(-0.5 * z**2 - _HALF_LOG_2PI - value)
    return value, -h, -h * np.maximum(h - z, 0.0)


def _normal_above_psi(s: npt.NDArray) -> npt.NDArray:
    m = -s
    with np.errstate(all="ignore"):
        log_m = np.log(m)
        low = -np.sqrt(np.maximum(-2.0 * (log_m + _HALF_LOG_2PI), 0.0))
        z = np.where(m > 1.0, m - 1.0 / np.maximum(m, 1.0), low)
        for _ in range(40):
            value = log_ndtr(-z)
            log_h = -0.5 * z**2 - _HALF_LOG_2PI - value
            step = (log_m - log_h) / np.maximum(np.exp(log_h) - z, 1e-3)
            z = z + np.clip(step, -2.0, 2.0)
            if np.all(~(np.abs(step) > 1e-13 * (1.0 + np.abs(z)))):
                break
        out = log_ndtr(-z) + m * z + _missed(_normal_above, z, s)
    return np.where(m > 0, out, np.where(m == 0, 0.0, np.inf))


def _missed(ell: Callable, z: npt.NDArray, s: npt.NDArray) -> npt.NDArray:
    """The most that ``l(z) - s z`` at ``z`` can be below its highest: the
    slope there times the way to a point past the top on either side."""
    way = 1e-7 * (1.0 + np.abs(z))
    known = (ell(z - way)[1] >= s) & (ell(z + way)[1] <= s)
    return np.where(known, np.abs(ell(z)[1] - s) * way, np.inf)


def _gumbel(z: npt.NDArray) -> tuple:
    e = np.exp(np.minimum(z, 700.0))
    return z - e, 1.0 - e, -e


def _gumbel_psi(s: npt.NDArray) -> npt.NDArray:
    return _x_log_x(1.0 - s) - (1.0 - s)


def _gumbel_above(z: npt.NDArray) -> tuple:
    e = np.exp(np.minimum(z, 700.0))
    return -e, -e, -e


def _gumbel_above_psi(s: npt.NDArray) -> npt.NDArray:
    return _x_log_x(-s) + s


def _log_less(u: npt.NDArray) -> npt.NDArray:
    """``log(1 - e^{-u})``."""
    with np.errstate(all="ignore"):
        return np.where(u > 0.7, np.log1p(-np.exp(-u)), np.log(-np.expm1(-u)))


def _lev_above(z: npt.NDArray) -> tuple:
    """Above ``z``, of the law of the largest: ``log(1 - exp(-e^{-z}))``."""
    u = np.exp(np.minimum(-z, 700.0))
    few = np.maximum(u, 1e-300)
    h = np.where(few < 700.0, few / np.expm1(np.minimum(few, 700.0)), 0.0)
    # the slope of h in z: -u dh/du = h (h e^u - 1)
    bend = h * (h + few - 1.0)
    return _log_less(few), -h, -np.maximum(bend, 0.0)


def _lev_above_psi(s: npt.NDArray) -> npt.NDArray:
    m = -s
    with np.errstate(all="ignore"):
        k = -np.log(m)
        u = np.where(k < 1.0, 2.0 * k, k + np.log1p(k))
        for _ in range(40):
            small = u < 1e-4
            log_e = np.where(small, 0.5 * u, u + np.log(-np.expm1(-u) / u))
            rise = np.where(small, 0.5, 1.0 / -np.expm1(-u) - 1.0 / u)
            step = (k - log_e) / rise
            u = np.maximum(u + step, 0.1 * u)
            if np.all(~(np.abs(step) > 1e-14 * u)):
                break
        z = -np.log(u)
        out = _log_less(u) + m * z + _missed(_lev_above, z, s)
    return np.where((m > 0) & (m < 1.0), out, np.where(m == 0, 0.0, np.inf))


def _logistic(z: npt.NDArray) -> tuple:
    F = 0.5 * (1.0 + np.tanh(0.5 * z))
    e = np.abs(z)
    return -e - 2.0 * np.log1p(np.exp(-e)), 1.0 - 2.0 * F, -2.0 * F * (1 - F)


def _logistic_psi(s: npt.NDArray) -> npt.NDArray:
    F = 0.5 * (1.0 - s)
    return 2.0 * (_x_log_x(F) + _x_log_x(1.0 - F))


def _logistic_above(z: npt.NDArray) -> tuple:
    F = 0.5 * (1.0 + np.tanh(0.5 * z))
    return -np.logaddexp(0.0, z), -F, -F * (1.0 - F)


def _logistic_above_psi(s: npt.NDArray) -> npt.NDArray:
    return _x_log_x(-s) + _x_log_x(1.0 + s)


_NORMAL_ABOVE = (_normal_above, _normal_above_psi, -_INF, 0.0)
_NORMAL = (
    (_normal, lambda s: 0.5 * s**2 - _HALF_LOG_2PI, -_INF, _INF),
    _NORMAL_ABOVE,
    _turned(_NORMAL_ABOVE),
)
_GUMBEL_ABOVE = (_gumbel_above, _gumbel_above_psi, -_INF, 0.0)
_LEV_ABOVE = (_lev_above, _lev_above_psi, -1.0, 0.0)
_GUMBEL = (
    (_gumbel, _gumbel_psi, -_INF, 1.0),
    _GUMBEL_ABOVE,
    _turned(_LEV_ABOVE),
)
#: (told apart by :attr:`Lines.quick`)
_SEARCHED = {
    _normal_above_psi,
    _lev_above_psi,
    _NORMAL[2][1],
    _GUMBEL[2][1],
}
_LEV = (_turned(_GUMBEL[0]), _LEV_ABOVE, _turned(_GUMBEL_ABOVE))
_LOGISTIC_ABOVE = (_logistic_above, _logistic_above_psi, -1.0, 0.0)
_LOGISTIC = (
    (_logistic, _logistic_psi, -1.0, 1.0),
    _LOGISTIC_ABOVE,
    _turned(_LOGISTIC_ABOVE),
)
#: Each family's law of a failure, a unit running and one found failed;
#: whether ``y`` is the log age; and whether its second parameter is ``b``
#: (else one over it).
FAMILIES = {
    "Weibull_": (_GUMBEL, True, True),
    "LogNormal_": (_NORMAL, True, False),
    "LogLogistic_": (_LOGISTIC, True, True),
    "Normal_": (_NORMAL, False, False),
    "Logistic_": (_LOGISTIC, False, False),
    "Gumbel_": (_GUMBEL, False, False),
    "GumbelLEV_": (_LEV, False, False),
}
#: ``a`` and ``k`` of the module's third step: ``l(z) <= a - k |z|``.
#: (``-z^2 / 2 <= 1 / 2 - |z|``, and ``z - e^z <= 0.1 - |z| / 2``, as ``3 z /
#: 2 - e^z`` is at most ``1.5 (log 1.5 - 1) < 0``.)
_FALLS = {
    id(_NORMAL): (0.5 - _HALF_LOG_2PI, 1.0),
    id(_LOGISTIC): (0.0, 1.0),
}
_FALLS_OTHERWISE = (0.1, 0.5)


class Lines:
    """The data of the module's words."""

    def __init__(
        self,
        law: tuple,
        y: npt.NDArray,
        kind: npt.NDArray,
        n: npt.NDArray,
        X: npt.NDArray,
        W: npt.NDArray,
    ) -> None:
        self.law, self.n = law, n
        failed = kind == 0
        # The failures alone give the middle of ``W``, its size and the ways
        # far off
        self.failures = Spread(y[failed], n[failed], X[failed], W[failed])
        self.size = self.failures.size
        self.middle = n[failed] @ W[failed] / n[failed].sum()
        self.W = (W - self.middle) / self.size
        self.R = float(n[failed].sum())
        self.least_n = float(n[failed].min())
        self.sizes = np.max(np.abs(X), axis=0)
        self.X = X / self.sizes
        #: What ``P`` leaves out of the log-likelihood.
        self.constant = 0.0
        self.shift = float(n[failed] @ y[failed]) / self.R
        self.unit = float(np.max(np.abs(y - self.shift))) or 1.0
        self.y = (y - self.shift) / self.unit
        self.of = [np.flatnonzero(kind == k) for k in (0, 1, -1)]
        #: (b_0, c) to ``u``, a row to a unit
        self.read = np.column_stack([self.y, -self.X])

    @property
    def quick(self) -> bool:
        """Whether a proof takes little beside the fit."""
        searched = any(
            at.size and part[1] in _SEARCHED
            for part, at in zip(self.law, self.of)
        )
        most = _QUICK_SEARCHED if searched else _QUICK
        return self.W.shape[1] == 1 and self.n.size <= most

    def terms(self, z: npt.NDArray) -> tuple:
        """Each row's ``l`` and two derivatives (the last axis the rows)."""
        out = tuple(np.zeros_like(z) for _ in range(3))
        for (ell, *_), at in zip(self.law, self.of):
            if at.size:
                for part, found in zip(out, ell(z[..., at])):
                    part[..., at] = found
        return out

    def begin(self, a: npt.NDArray) -> npt.NDArray:
        """Where the search for each ``(b_0, c)`` starts: the weighted least
        squares fit of the ages, all taken as failures."""
        c = self.n * a**2
        c = c / c.max(axis=1, keepdims=True)
        k = self.X.shape[1]
        A = np.einsum("mi,ij,ik->mjk", c, self.X, self.X, optimize=True)
        A = A + 1e-10 * np.eye(k) * np.einsum("mjj->m", A)[:, None, None]
        m = np.linalg.solve(A, ((c * self.y) @ self.X)[:, :, None])[:, :, 0]
        off = a * np.abs(self.y - m @ self.X.T)
        # (so that the furthest is within reach of the law's middle)
        b = 1.0 / np.maximum(
            np.sqrt((off**2) @ self.n / self.n.sum()), 0.2 * off.max(axis=1)
        )
        return np.column_stack([b, b[:, None] * m])

    def best(
        self, g: npt.NDArray, start: "npt.NDArray | None" = None
    ) -> tuple:
        """The best ``(b_0, c)`` at each row of ``g``, nearly, and the slopes
        ``s`` there made level."""
        a = np.exp(g @ self.W.T)
        M, k = len(g), self.read.shape[1]
        read, n, R = self.read, self.n, self.R
        if start is None:
            theta = self.begin(a)
        else:
            # (a start from a place far off can be out of the law's sight)
            theta = np.array(start)
            off = np.max(np.abs(a * (theta @ read.T)), axis=1) > _FAR
            if off.any():
                theta[off] = self.begin(a[off])
        products = (read[:, :, None] * read[:, None, :]).reshape(len(n), -1)

        def height(theta: npt.NDArray, rows: Any) -> tuple:
            z = a[rows] * (theta @ read.T)
            value, slope, bend = self.terms(z)
            with np.errstate(all="ignore"):
                top = R * np.log(theta[:, 0]) + value @ n
            top = np.where(theta[:, 0] > 0, top, -np.inf)
            return np.where(np.isfinite(top), top, -np.inf), slope, bend

        every = np.arange(M)
        value, slope, bend = height(theta, every)
        step = np.zeros_like(theta)
        for _ in range(60):
            # (all the rest have been left where they ended)
            grad = (n * a * slope) @ read
            grad[:, 0] += R / theta[:, 0]
            curve = -(n * a**2 * bend) @ products
            curve = curve.reshape(M, k, k)
            curve[:, 0, 0] += R / theta[:, 0] ** 2
            size = np.sqrt(np.einsum("mjj->mj", curve))
            size = np.where(size > 0, size, 1.0)
            curve = curve / size[:, :, None] / size[:, None, :]
            curve = curve + 1e-13 * np.eye(k)
            step = np.linalg.solve(curve, (grad / size)[:, :, None])[:, :, 0]
            gain = np.einsum("mj,mj->m", step, grad / size)
            step = step / size
            move = gain > 1e-18 * (1.0 + np.abs(value))
            if not move.any():
                break
            rate = np.ones(M)
            for _ in range(40):
                rows = np.flatnonzero(move)
                if not rows.size:
                    break
                there = theta[rows] + rate[rows, None] * step[rows]
                new, s, h = height(there, rows)
                good = new >= value[rows] + 1e-4 * rate[rows] * gain[rows]
                good |= (gain[rows] < 1e-9 * (1.0 + np.abs(value[rows]))) & (
                    new >= value[rows] - 1e-12 * (1.0 + np.abs(value[rows]))
                )
                done = rows[good]
                theta[done], value[done] = there[good], new[good]
                slope[done], bend[done] = s[good], h[good]
                move[done] = False
                rate[rows[~good]] *= 0.4
        # One step more takes the slopes along their tangents, to where they
        # balance
        z = a * (theta @ read.T)
        s = slope + bend * a * (step @ read.T)
        return a, theta, z, s, bend, value

    def over(
        self,
        middle: npt.NDArray,
        half: npt.NDArray,
        start: "npt.NDArray | None" = None,
    ) -> "tuple[npt.NDArray, npt.NDArray, npt.NDArray]":
        """A ceiling on ``P`` over each box ``middle`` and ``half``; the
        best ``(b_0, c)`` at its middle, searched for from ``start``; and
        ``P`` there, nearly."""
        with np.errstate(all="ignore"):
            a, theta, z, s, bend, value = self.best(middle, start)
            # The slopes made less, to stay inside their law's
            wide = half @ np.abs(self.W).T
            most = np.ones(len(middle))
            for (_, _, low, high), at in zip(self.law, self.of):
                if at.size:
                    # (what that takes from the balance is counted below)
                    s[:, at] = np.clip(s[:, at], low, high)
                    t, each = wide[:, at], s[:, at]
                    end = np.where(each > 0, high, -low)
                    room = (1.0 - 0.5 * np.minimum(t, 1.0)) * end
                    room = np.where(
                        each == 0, 1.0, room * np.exp(-t) / np.abs(each)
                    )
                    most = np.minimum(most, room.min(axis=1))
            s = s * most[:, None]
            q = self.n * s * a
            K = -(q @ self.y)
            slack = _ROUNDING * np.abs(q)
            base = self.R * np.log(self.R / (K - slack @ np.abs(self.y)))
            base = base - self.R
            # What is left of the balance in ``c``, and rounding: taken up by
            # a change of the ``q``, whose cost is counted twice over
            left = np.abs(q @ self.X) + slack @ np.abs(self.X)
            # (shared among the units by how far each slope can move, more
            # evenly than that, but not by so much that one meets its end)
            v = self.n * a**2 * np.maximum(-bend, 0.0)
            v = np.minimum(_EVENLY * v, v.max(axis=1, keepdims=True))
            A = np.einsum("mi,ij,ik->mjk", v, self.X, self.X, optimize=True)
            size = np.sqrt(np.einsum("mjj->mj", A))
            A = A / size[:, :, None] / size[:, None, :]
            A = np.where(np.isfinite(A), A, 0.0)
            sound = np.linalg.eigvalsh(A)[:, 0] > 1e-10
            A[~sound] = np.eye(A.shape[1])
            back = np.abs(np.linalg.inv(A)) / size[:, None, :]
            push = np.einsum("mjk,mk->mj", back, left) / size
            change = v * (push @ np.abs(self.X).T)
            cost = np.einsum(
                "mi,mi->m",
                np.abs(z) / a + np.abs(self.y) * theta[:, :1],
                change,
            )
            out = np.full(len(middle), -np.inf)
            for way in itertools.product((-1.0, 1.0), repeat=middle.shape[1]):
                t = (half * np.array(way)) @ self.W.T
                there = s * np.exp(-t)
                top = np.zeros(len(middle))
                size_of = np.zeros(len(middle))
                for j, ((_, psi, _, _), at) in enumerate(
                    zip(self.law, self.of)
                ):
                    if at.size:
                        each = psi(there[:, at])
                        if j:
                            each = each + 0.5 * t[:, at] ** 2
                        top += each @ self.n[at]
                        size_of += (np.abs(each) + 1.0) @ self.n[at]
                out = np.maximum(out, top + _ROUNDING * size_of)
            far = 1.0 + np.abs(middle).sum(axis=1) + half.sum(axis=1)
            out = out + base + 4.0 * cost + _ROUNDING * self.R * far
        good = np.isfinite(out) & (K > 0) & sound
        return np.where(good, out, np.inf), theta, value

    def _tail(self, squares: float) -> float:
        """The third step's ceiling at ``r = 0``, from the least sum of the
        squares of some failures' distances from a plane."""
        a, k = _FALLS.get(id(self.law), _FALLS_OTHERWISE)
        # (sum n |r| >= sqrt(sum n^2 r^2) >= sqrt(least n * sum n r^2))
        log_D = 0.5 * float(np.log(self.least_n * squares))
        log_R = float(np.log(self.R * self.unit / k))
        return self.R * (log_R - log_D - 1.0 + a)

    def beyond(self, middle: npt.NDArray, half: npt.NDArray) -> float:
        """A ceiling on ``P`` over the box ``middle`` and ``half`` by the third
        step: it holds its digits where :meth:`over` loses them."""
        W = self.failures.W
        least = W @ middle - np.abs(W) @ half
        tops = [
            self._tail(squares) - self.R * e
            for squares, e in self.failures.pairs(-least, 8)
        ]
        return min(tops, default=np.inf)

    def reach(self, level: float) -> "float | None":
        """How far off ``P`` is proven to be below ``level``, from there on."""
        pieces = self.failures.away()
        if pieces is None:
            return None
        far = 1.0
        for found in pieces:
            each = [
                (self._tail(squares) - level) / (self.R * e)
                for squares, e in found
            ]
            far = max(far, min(each))
        return far * (1.0 + 1e-9)


def _covered(
    f: Lines, floor: float, far: float, most: int
) -> "tuple[bool, npt.NDArray | None]":
    """Whether ``P`` is proven to be at most ``floor`` in the cube of the half
    width ``far``, and if not a place where it is higher, if one was met
    with."""
    q = f.W.shape[1]
    at_once = max(1, min(256, _LARGEST // f.n.size))
    pieces = 6 if q == 1 else 2
    # (the first look is at pieces that a law can be much the same over)
    edges = np.linspace(-far, far, 2 * max(2, int(np.ceil(far))) + 1)
    middles = 0.5 * (edges[1:] + edges[:-1])
    if q == 1:
        width = 0.5 * (edges[1] - edges[0]) * (1.0 + 1e-9)
        todo = [(np.array([m]), np.array([width]), None) for m in middles]
    else:
        todo = [(np.zeros(q), np.full(q, far), None)]
    seen = 0
    while todo:
        now, todo = todo[-at_once:], todo[:-at_once]
        seen += len(now)
        if seen > most:
            return False, None
        middle, half = (np.array(part) for part in list(zip(*now))[:2])
        starts = [part[2] for part in now]
        known = None if any(at is None for at in starts) else np.array(starts)
        top, theta, value = f.over(middle, half, known)
        if np.nanmax(value) > floor:
            return False, middle[int(np.nanargmax(value))]
        for j in np.flatnonzero(~(top <= floor)):
            if f.beyond(middle[j], half[j]) <= floor:
                continue
            i = int(np.argmax(half[j]))
            if not half[j, i] > 1e-9:
                return False, None
            less = half[j].copy()
            less[i] = half[j, i] / pieces * (1.0 + 1e-9)
            for m in range(pieces):
                place = middle[j].copy()
                place[i] += half[j, i] * ((2 * m + 1) / pieces - 1.0)
                todo.append((place, less, theta[j]))
    return True, None


def lines_of(bound: Any, data: Any, held: dict) -> "Lines | None":
    """The data of a fit of ``bound``, where it is one of those covered."""
    family = family_of(bound.dist)
    if family not in FAMILIES or any(
        name in bound.parameter_names or value != 0
        for name, value in held.items()
    ):
        return None
    if any(
        name != _links.default_link(bounds)
        for name, bounds in zip(bound.links, bound.bounds)
    ):
        return None
    law, log, _ = FAMILIES[family]
    n = np.asarray(data._likelihood_counts(), dtype=float)
    kept = n > 0
    t = np.asarray(data.t, dtype=float)[kept]
    kind = np.asarray(data.c)[kept]
    failed = kind == 0
    if (
        not np.all(np.isin(kind, (0, 1, -1)))
        or not failed.any()
        or np.any(np.isfinite(t) & (t != bound.dist.support[0]))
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
    Z = np.asarray(data.Z, dtype=float)[kept]
    x = np.asarray(data.x, dtype=float)
    y = (x[:, 0] if x.ndim == 2 else x)[kept]
    if not np.all(np.isfinite(y)) or (log and not np.all(y > 0)):
        return None
    y = np.log(y) if log else y
    X = np.column_stack([np.ones(len(y)), Z[:, columns[0]]])
    W = Z[:, columns[1]]
    for part in (X, np.column_stack([X[:, 0], W])):
        if not _full_rank(part[failed]):
            return None
    out = Lines(law, y, kind, n[kept], X, W)
    # (the change to ages in ``unit``)
    out.constant = -out.R * float(np.log(out.unit))
    if log:
        out.constant -= float(n[kept][failed] @ y[failed])
    return out


def check(
    f: Lines, slopes: npt.NDArray, level: float, most: int = _MOST
) -> Verdict:
    """What is proven of a fit of the log-likelihood ``level`` with the
    coefficients ``slopes`` of ``log b``, from ``most`` boxes at most."""
    g = np.asarray(slopes, dtype=float) * f.size
    level = level - f.constant
    far = f.reach(level)
    if far is None:
        return Verdict(None, None, _SPIKE)
    best = float(f.best(g[None, :])[-1][0])
    if not abs(best - level) <= 0.4 * PROVEN_WITHIN + 1e-12 * abs(level):
        higher = slopes if best > level else None
        return Verdict(True, None, "the fit is not at a peak", higher)
    far = max(far, float(np.abs(g).max()))
    proven, better = _covered(f, level + PROVEN_WITHIN, far, most)
    if proven:
        return Verdict(True, PROVEN_WITHIN)
    if better is not None:
        better = better / f.size
    return Verdict(True, None, _MORE, better)


def parameters(f: Lines, slopes: npt.NDArray) -> npt.NDArray:
    """The fit with the ``slopes`` of ``log b``, the rest at their best: the
    location and ``b`` where the covariates are 0, the location's coefficients
    and the ``slopes``."""
    g = np.asarray(slopes, dtype=float) * f.size
    theta = f.best(g[None, :])[1][0]
    b = float(theta[0] / f.unit * np.exp(-(f.middle @ slopes)))
    line = f.unit * theta[1:] / theta[0] / f.sizes
    return np.concatenate([[line[0] + f.shift, b], line[1:], slopes])


class Form(NamedTuple):
    """A fit as one of those that this module, or :mod:`._normal_spread`,
    proves."""

    data: Any
    check: Callable
    parameters: Callable
    #: Whether a proof takes little beside the fit.
    quick: bool
    #: Whether the first and the second parameters are the exponentials of
    #: the location, and one over the one that ``parameters`` gives.
    logs: "tuple[bool, bool]"
    #: What the fit's coefficients are times those of ``parameters``.
    signs: "tuple[float, float]"

    def slopes(self, at: npt.NDArray) -> npt.NDArray:
        """The spread's coefficients, of a fit's parameters ``at``."""
        q = self.data.W.shape[1]
        return self.signs[1] * at[-q:]

    def level(self, slopes: npt.NDArray) -> float:
        """The log-likelihood of :meth:`fitted`, in the units of ``check``."""
        g = (np.asarray(slopes, dtype=float) * self.data.size)[None, :]
        if isinstance(self.data, Lines):
            return float(self.data.best(g)[-1][0]) + self.data.constant
        best = self.data.over(g, np.zeros_like(g))[0]
        return float(best) + self.data.constant

    def fitted(self, slopes: npt.NDArray) -> npt.NDArray:
        """The parameters of the best fit with the spread's ``slopes``."""
        at = np.array(self.parameters(self.data, slopes))
        q = self.data.W.shape[1]
        if self.logs[0]:
            at[0] = np.exp(at[0])
        if self.logs[1]:
            at[1] = 1.0 / at[1]
        at[2 : at.size - q] *= self.signs[0]
        at[at.size - q :] *= self.signs[1]
        return at


def form_of(bound: Any, data: Any, held: dict) -> "Form | None":
    """The :class:`Form` of a fit of ``bound``, or ``None`` where it is none of
    those covered."""
    spread = _normal_spread.spread_of(bound, data, held)
    first, second = bound.signs[:2] if len(bound.links) == 2 else (1.0, 1.0)
    if spread is not None:
        return Form(
            spread,
            _normal_spread.check,
            _normal_spread.parameters,
            spread.quick,
            (False, False),
            (first, second),
        )
    lines = lines_of(bound, data, held)
    if lines is None:
        return None
    _, log, shape = FAMILIES[family_of(bound.dist)]
    return Form(
        lines,
        check,
        parameters,
        lines.quick,
        (bound.links[0] == "log", not shape),
        (first, second if shape else -second),
    )


def existence(bound: Any, data: Any, held: dict) -> Existence:
    """Whether a distributional fit has a best answer, from the data alone:
    each group's own where it is one regression to a group (``_by_groups``),
    and otherwise by the fourth step of this module, which shows only that
    there is one. That the likelihood has no upper limit is
    ``_no_ceiling.has_no_ceiling``'s to show."""
    found = _by_groups.existence(bound, data, held)
    if found.exists is not None:
        return found
    form = form_of(bound, data, held)
    if form is None:
        return Existence(None, _OTHER)
    # (either form's failures, alone)
    failures = getattr(form.data, "failures", form.data)
    if failures.away() is None:
        return Existence(None, _SPIKE)
    return Existence(True)


def _held_of(model: Any) -> dict:
    """The parameters of a ``model`` that were not searched, with their
    values (0 for a coefficient that the data do not determine)."""
    lost = zip(model.parameter_names, model.params)
    return {**dict(model.fixed), **{k: 0.0 for k, v in lost if np.isnan(v)}}


def maximum_exists(model: Any) -> "tuple[bool | None, str, str] | None":
    """``maximum_exists`` of a distributional ``model``: :func:`existence`, and
    ``_no_ceiling`` for data whose likelihood has no upper limit."""
    bound = model.model
    if hasattr(bound.dist, "latency"):
        return None
    if model.penalty is not None:
        return None, _PENALISED, ""
    held = _held_of(model)
    found = existence(bound, model.data, held)
    if found.exists is None and not held and len(bound.links) == 2:
        on = bound._require_positions()
        slopes = np.asarray(model.params, dtype=float)[-on[1].size :]
        endless = has_no_ceiling(
            bound.dist, bound.links, on, model.data, slopes
        )
        if endless is not None:
            why = (
                "the spread can fall to 0 at one end of a covariate, and the "
                "likelihood rises without limit"
                if endless
                else "no line goes through the failures at either end"
            )
            return not endless, why, ""
    # (a group's own answer rests on arguments that are not written out)
    apart = _by_groups.existence(bound, model.data, held).exists is not None
    theorem = "proofs/additive_distributional: Theorem D2"
    return (
        found.exists,
        found.reason,
        theorem if found.exists and not apart else "",
    )


def _by(form: Form) -> str:
    """The theorems of a proof by ``form``."""
    lines = isinstance(form.data, Lines)
    which = "D2, D4 and D5" if lines else "D2 and D6"
    return f"proofs/additive_distributional: Theorems {which}"


def theorem_of_fit(model: Any) -> str:
    """The theorems that a ``"verified"`` fit is the best by; ``""`` where the
    likelihood is concave, or falls into groups, which is only argued."""
    bound = model.model
    if (
        hasattr(bound.dist, "latency")
        or model.penalty is not None
        or not isinstance(model.data, SurpyvalData)
    ):
        return ""
    held = _held_of(model)
    if bound._concave(model.data, held) is not None:
        return ""
    form = form_of(bound, model.data, held)
    return _by(form) if form is not None and form.quick else ""


def maximum_check(model: Any) -> MaximumCheck:
    """``maximum_check()`` of a distributional ``model``."""
    if hasattr(model.model.dist, "latency"):
        return MaximumCheck.not_known("")
    if model.penalty is not None:
        return MaximumCheck.not_known(_PENALISED)
    found = check_model(model)
    if found.gap is not None:
        answer = MaximumCheck.proven(
            found.gap, "by ceilings over every spread"
        )
        if model.maximum_gap is not None:
            return replace(answer, theorem=theorem_of_fit(model))
        form = form_of(model.model, model.data, _held_of(model))
        assert form is not None
        return replace(answer, theorem=_by(form))
    if found.better is not None:
        form = form_of(model.model, model.data, _held_of(model))
        assert form is not None
        params = np.array(model.params, dtype=float)
        free = [
            j
            for j, name in enumerate(model.parameter_names)
            if name not in _held_of(model)
        ]
        slopes, gap = _on_up(form, found.better)
        params[free] = form.fitted(slopes)
        rise = float(model._neg_ll) - _neg_ll_at(model, params)
        if rise > 0:
            why = "the proof met with a higher point"
            if gap is not None:
                gap = as_weighted(gap, model.data.n, model.data.w)
                why = (
                    "they are the best there are, to within "
                    f"{gap:.3g}, by ceilings over every spread"
                )
            return MaximumCheck.beaten(_as_centred(model, params), rise, why)
    if found.exists:
        return MaximumCheck.exists(found.reason)
    return MaximumCheck.not_known(found.reason)


#: The most looks at the likelihood of a climb to a higher peak, for each
#: coefficient of the spread: where that is next to 0 at some failures the
#: rounding is more than any tolerance, and a search would not end.
_CLIMB = 100


def _on_up(
    form: Form, slopes: npt.NDArray
) -> "tuple[npt.NDArray, float | None]":
    """The coefficients of the spread at the top of the peak that a search
    from ``slopes`` finds, or of a higher one met with on the way; and how far
    it can be from the best there is, where that is proven."""

    def level(at: npt.NDArray) -> float:
        with np.errstate(all="ignore"):
            value = float(form.level(at))
        return value if np.isfinite(value) else -np.inf

    for _ in range(4):
        size = np.maximum(np.abs(slopes), 1e-3)
        found = minimize(
            lambda u: -level(u * size),
            slopes / size,
            method="Nelder-Mead",
            options={
                "xatol": 1e-8,
                "fatol": 1e-9,
                "maxfev": _CLIMB * slopes.size,
            },
        )
        slopes = found.x * size
        seen = form.check(form.data, slopes, level(slopes))
        if seen.better is None or not level(seen.better) > level(slopes):
            return slopes, seen.gap
        slopes = seen.better
    return slopes, None


def _as_centred(model: Any, params: npt.NDArray) -> npt.NDArray:
    """``params`` of the covariates as given, as ``model`` has its own: with
    the covariates measured from their means where it was fitted so."""
    center = np.asarray(model.center, dtype=float)
    if not np.any(center):
        return params
    bound, out, at = model.model, np.array(params), len(model.model.links)
    parts = zip(bound.links, bound.signs, bound._require_positions())
    for k, (link, sign, on) in enumerate(parts):
        coefs = np.nan_to_num(params[at : at + on.size])
        moved = sign * float(center[on] @ coefs)
        out[k] = float(_links.move(link, out[k], moved))
        at += on.size
    return out


def _neg_ll_at(model: Any, params: npt.NDArray) -> float:
    at = np.where(np.isnan(params), 0.0, params)
    value = float(model.model.neg_ll(model.data, *at))
    return as_weighted(value, model.data.n, model.data.w)


def check_model(model: Any) -> Verdict:
    """What is proven of a fitted distributional ``model``: more than at its
    fit, for which this can take many times as long."""
    if model.maximum_gap is not None:
        return Verdict(True, model.maximum_gap)
    if model.maximum not in (*PASSED_CHECKS, "local maximum"):
        return Verdict(None, None, "the search did not end at a maximum")
    names = list(model.parameter_names)
    held = _held_of(model)
    if not isinstance(model.data, SurpyvalData):
        return Verdict(None, None, "the model has not kept its data")
    form = form_of(model.model, model.data, held)
    if form is None:
        return Verdict(None, None, _OTHER)
    free = np.array([name not in held for name in names])
    slopes = form.slopes(np.asarray(model.params, dtype=float)[free])
    # (the model's numbers have the weights as given, and the data's a mean
    # of 1: ``utils.weights.as_weighted``)
    scale = as_weighted(1.0, model.data.n, model.data.w)
    found = form.check(form.data, slopes, -model._neg_ll / scale)
    gap = as_weighted(found.gap, model.data.n, model.data.w)
    return found._replace(gap=gap)


_PENALISED = (
    "the fit has a penalty, and what is known is of the likelihood without one"
)
_OTHER = (
    "for this law, these links, or rows such as these (known only between two "
    "ages, or seen through windows) no ceiling is known"
)
_MORE = "a higher peak could not be ruled out"
_SPIKE = (
    "the spread can fall to 0 at failures whose ages the covariates explain "
    "exactly"
)
