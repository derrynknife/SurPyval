r"""Two competing causes with a shape each, some failures known only to a
window: a ceiling on the likelihood over every parameter value.

Write each cause's standardised log life as :math:`z_k = a_k + b_k y`, with
:math:`y` the log of the age (or the age, for a law on the whole line): the
intercept :math:`a_k` may hang on covariates, linearly. Its density in
:math:`y` is :math:`b_k \varphi_k(z_k)` and its survival :math:`S_k(z_k)`,
with :math:`\log \varphi` and :math:`\log S` concave, and :math:`S` falling.

Every row but a window's is concave in :math:`\theta = (a_1, b_1, a_2,
b_2)`: :math:`\log b_k + \log \varphi_k(z_k)` for a failure at a known age
and :math:`\log S_j(z_j)` for a cause outlived. A failure from cause
:math:`k` in :math:`(y_1, y_2]` adds the log of

.. math::
    \int_{z_k(y_1)}^{z_k(y_2)} \varphi_k(z) \,
    S_j\{a_j + b_j (z - a_k) / b_k\} \, dz ,

which is not, as :math:`b_j / b_k` turns the other cause's axis.

**The ratio held.** Where :math:`b_j / b_k = r` is held, :math:`a_j + r (z -
a_k)` is linear in :math:`(\theta, z)` together, the ends of the integral
are linear in :math:`\theta`, and the log of the integral is concave in
:math:`\theta` [Prekopa1973]_. Two causes both of a shape that is given (an
Exponential) are such a case: their likelihood is concave.

**A range of ratios.** Let :math:`r_0 \le b_j / b_k \le r_1`. For :math:`y`
in the window

.. math::
    z_j(y) &\ge a_j + (b_j - r_0 b_k) y_1 + r_0 b_k y , \\
    z_j(y) &\ge a_j + (b_j - r_1 b_k) y_2 + r_1 b_k y ,

the first as :math:`(b_j - r_0 b_k)(y - y_1) \ge 0`, the second as
:math:`(r_1 b_k - b_j)(y_2 - y) \ge 0`. The right sides are linear in
:math:`(\theta, y)` once :math:`b_k y = z - a_k` is put in, and :math:`S_j`
falls. So the integral with either in place of :math:`z_j` is no smaller,
and its log is concave: the log-likelihood lies below a concave function
:math:`U`, whose highest value over the range is found and bounded by
planes, as that of any concave function (``maximum_proof``). The condition
:math:`r_0 b_1 \le b_2 \le r_1 b_1` is taken in by a multiplier: adding
:math:`\nu (b_2 - r_0 b_1)` with :math:`\nu \ge 0` lowers :math:`U` nowhere
in the range and leaves it concave.

**Every ratio.** The ranges cover :math:`[0, \infty]`. (For :math:`r_0 = 0`
the first bound needs nothing of :math:`r_1`, and for :math:`r_1 = \infty`
nothing is lost by taking the first, or :math:`S_j \le 1`.) If :math:`U` is
below the fit's log-likelihood on all of them, but for a box about the fit in
which the likelihood itself is concave, planes in the box prove the fit. Far
from the fit a wide range is enough; close to it
:math:`U` is above the likelihood by some multiple of the width of the
range and the likelihood below its maximum by a multiple of the square of
the distance, so that the ranges have to be narrow only next to the fit.
There is a maximum then, as whatever is as good as the fit is in the box.

**The integrals** are taken by Gauss-Legendre quadrature on panels set by
both causes' scales, over the width that the ages give a window (not the
difference of the logs of its ends), and are taken to be right to 1e-10 of
themselves: an estimate, added to the gap for each window.

Left out, and *not proven*: a window whose cause is not known, a late entry
with a window (neither is concave with the ratio held), three causes or
more (the ranges are then of two ratios or more, and too many next to the
fit), and causes of which one is on the log of the age and the other on the
age.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import log_ndtr

from surpyval.utils.aliases import own_name
from surpyval.utils.linalg import finite_lstsq, finite_pinv, finite_svd
from surpyval.utils.maximum_proof import (
    PROVEN_WITHIN,
    ceiling,
    inverse_root,
)

#: Gauss-Legendre nodes and weights on (0, 1), a panel's.
_X, _W = np.polynomial.legendre.leggauss(12)
_X, _W = 0.5 * (_X + 1.0), 0.5 * _W
#: The panels between the ends of a window, and those about the place where
#: the other cause's survival turns, in units of its own scale.
_TURN = np.array([-20, -8, -4, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 4, 8.0])
#: What a window's log probability can be off by.
_QUADRATURE = 1e-10
#: The most ranges of the ratio looked at before the proof is given up.
_RANGES = 400
#: The most points at which windows are read before it is given up, some 20 to
#: 30 seconds, and how many of them one look at the likelihood is counted as
#: besides: with few rows nearly all of the time goes into the looks.
_READ, _LOOK = 380_000_000, 20_000


class RanOut(Exception):
    """The proof was given up for the work that it takes. Nothing was found
    against the fit."""


class Law(NamedTuple):
    """A standardised law: the log of its density and of its survival, each
    with its first two derivatives, and the ends beyond which a window
    ``(z1, z2)`` holds less than about ``exp(-d)`` of its chance."""

    log_pdf: Callable
    log_sf: Callable
    ends: Callable


def _sev_pdf(z: npt.NDArray) -> tuple:
    e = np.exp(z)
    return z - e, 1.0 - e, -e


def _sev_sf(z: npt.NDArray) -> tuple:
    e = np.exp(z)
    return -e, -e, -e


def _normal_pdf(z: npt.NDArray) -> tuple:
    return (
        -0.5 * z**2 - 0.5 * np.log(2 * np.pi),
        -z,
        np.full(z.shape, -1.0),
    )


def _normal_sf(z: npt.NDArray) -> tuple:
    value = log_ndtr(-z)
    mills = np.exp(-0.5 * z**2 - 0.5 * np.log(2 * np.pi) - value)
    return value, -mills, -mills * (mills - z)


def _logistic_sf(z: npt.NDArray) -> tuple:
    p = 0.5 * (1.0 + np.tanh(0.5 * z))
    return -np.logaddexp(0.0, z), -p, -p * (0.5 - 0.5 * np.tanh(0.5 * z))


def _logistic_pdf(z: npt.NDArray) -> tuple:
    value, first, second = _logistic_sf(z)
    return z + 2.0 * value, 1.0 + 2.0 * first, 2.0 * second


def _sev_ends(z1: npt.NDArray, z2: npt.NDArray, d: float) -> tuple:
    low = np.minimum(z2, 0.0) - d
    high = np.log(np.exp(np.minimum(np.maximum(z1, 0.0), 700.0)) + d)
    return np.maximum(z1, low), np.minimum(z2, high)


def _logistic_ends(z1: npt.NDArray, z2: npt.NDArray, d: float) -> tuple:
    return (
        np.maximum(z1, np.minimum(z2, 0.0) - d),
        np.minimum(z2, np.maximum(z1, 0.0) + d),
    )


def _normal_ends(z1: npt.NDArray, z2: npt.NDArray, d: float) -> tuple:
    return (
        np.maximum(z1, -np.sqrt(np.minimum(z2, 0.0) ** 2 + 2.2 * d)),
        np.minimum(z2, np.sqrt(np.maximum(z1, 0.0) ** 2 + 2.2 * d)),
    )


SEV = Law(_sev_pdf, _sev_sf, _sev_ends)
NORMAL = Law(_normal_pdf, _normal_sf, _normal_ends)
LOGISTIC = Law(_logistic_pdf, _logistic_sf, _logistic_ends)


class Side(NamedTuple):
    """One of the two causes: its law, and its share of ``theta``: ``a`` for
    a row is ``D[row] @ theta[at]`` (and ``D0[row]``), and ``b`` is
    ``theta[slope]``, or the number ``given`` where it is not free."""

    law: Law
    D: npt.NDArray
    D0: npt.NDArray
    at: npt.NDArray
    slope: int
    given: "float | None" = None


class Rows(NamedTuple):
    """The rows: the times ``low`` and ``high`` (minus infinity where a
    window opens at the start), and ``cause``, 0 or 1; -1 for a unit still
    running at ``low``. A failure at a known age has them equal."""

    low: npt.NDArray
    high: npt.NDArray
    cause: npt.NDArray
    n: npt.NDArray
    #: ``high - low``, from the ages themselves: the difference of the logs
    #: of the ends of a narrow window has none of its digits
    width: npt.NDArray


#: In place of a range of ratios: the ratio of ``theta`` itself.
ITSELF = (float("nan"), float("nan"))


def _over(r: float) -> float:
    return 1.0 / r if r else np.inf


class Likelihood:
    """The log-likelihood, and the concave functions above it over ranges of
    the ratio :math:`b_2 / b_1` (the module docstring)."""

    def __init__(self, rows: Rows, sides: list[Side], size: int) -> None:
        self.sides, self.size = sides, size
        n, y = rows.n, rows.low
        window = (rows.cause >= 0) & (rows.low < rows.high)
        # What each cause's own law is read at: (rows, whether density)
        self.known = []
        for k in (0, 1):
            exact = np.flatnonzero((rows.cause == k) & ~window)
            outlived = np.flatnonzero((rows.cause != k) & ~window)
            self.known.append((exact, outlived))
        self.n, self.y = n, y
        self.windows = [
            np.flatnonzero(window & (rows.cause == k)) for k in (0, 1)
        ]
        self.low, self.high, self.width = rows.low, rows.high, rows.width
        #: The points at which windows were read, with :data:`_LOOK` for each
        #: look: a measure of the work done
        self.read = 0
        self.rounding = _QUADRATURE * float(n[window].sum())

    def slopes(self, theta: npt.NDArray) -> list[float]:
        return [
            float(theta[s.slope]) if s.given is None else s.given
            for s in self.sides
        ]

    def _linear(
        self, k: int, rows: npt.NDArray, by_b: npt.NDArray
    ) -> npt.NDArray:
        """The derivatives by ``theta`` of ``a_k + b_k by_b`` for rows."""
        side = self.sides[k]
        out = np.zeros((rows.size, self.size))
        out[:, side.at] = side.D[rows]
        if side.given is None:
            out[:, side.slope] = by_b
        return out

    def _a(self, k: int, theta: npt.NDArray, rows: npt.NDArray) -> Any:
        side = self.sides[k]
        return side.D[rows] @ theta[side.at] + side.D0[rows]

    def __call__(
        self, theta: npt.NDArray, r0: float, r1: float
    ) -> tuple[float, npt.NDArray, npt.NDArray]:
        """The concave function that is no lower than the log-likelihood
        where ``r0 <= b_2 / b_1 <= r1``, or the log-likelihood itself
        (:data:`ITSELF` for the two), with its gradient and minus its second
        derivative."""
        self.read += _LOOK
        b = self.slopes(theta)
        value = 0.0
        g, H = np.zeros(self.size), np.zeros((self.size, self.size))
        for k, (exact, outlived) in enumerate(self.known):
            side = self.sides[k]
            for rows, read in (
                (exact, side.law.log_pdf),
                (outlived, side.law.log_sf),
            ):
                if not rows.size:
                    continue
                y, n = self.y[rows], self.n[rows]
                f, d1, d2 = read(self._a(k, theta, rows) + b[k] * y)
                dz = self._linear(k, rows, y)
                value += float(n @ f)
                g += dz.T @ (n * d1)
                H -= (dz.T * (n * d2)) @ dz
            known = float(self.n[exact].sum())
            value += known * np.log(b[k])
            if side.given is None:
                g[side.slope] += known / b[k]
                H[side.slope, side.slope] += known / b[k] ** 2
        for k, r_low, r_high in (
            (0, r0, r1),
            (1, _over(r1), _over(r0)),
        ):
            if self.windows[k].size:
                f, dg, dH = self._in_windows(k, theta, b, r_low, r_high)
                value, g, H = value + f, g + dg, H + dH
        return value, g, H

    def _in_windows(
        self, k: int, theta: npt.NDArray, b: list, r0: float, r1: float
    ) -> tuple[float, npt.NDArray, npt.NDArray]:
        """The windows of cause ``k``, with the other cause ``j`` in one of
        its two bounds for ``r0 <= b_j / b_k <= r1``: the sharper one where
        it is looked at."""
        rows = self.windows[k]
        found = []
        if np.isnan(r0):
            every = np.ones(rows.size, dtype=bool)
            found = [self._bounded(k, theta, b, None, 0.0 * rows, every)]
        for r, pivot in (
            ((r0, self.low[rows]), (r1, self.high[rows])) if not found else ()
        ):
            # (S <= 1 where the ratio, or the pivot, is infinite)
            use = (
                np.isfinite(pivot)
                if np.isfinite(r)
                else np.zeros(rows.size, bool)
            )
            found.append(
                self._bounded(
                    k,
                    theta,
                    b,
                    r if np.isfinite(r) else 0.0,
                    np.where(use, pivot, 0.0),
                    use,
                )
            )
            if r0 == r1 and use.all():
                break
        if len(found) == 1:
            f, g, H = found[0]
        else:
            first = self._sharper(k, rows, found)
            f, g, H = (
                np.where(first.reshape((-1,) + (1,) * (u.ndim - 1)), u, v)
                for u, v in zip(*found)
            )
        n = self.n[rows]
        return (
            float(n @ f),
            np.einsum("n,np->p", n, g),
            np.einsum("n,npq->pq", n, H),
        )

    def _sharper(self, k: int, rows: npt.NDArray, found: list) -> Any:
        """Whether the first bound of each window is used: chosen once for
        a range, so that what is maximised is one concave function."""
        if self.chosen[k] is None:
            self.chosen[k] = found[0][0] <= found[1][0]
        return self.chosen[k]

    #: The bound taken for each window of each cause (:meth:`_sharper`).
    chosen: list = [None, None]

    def nodes(
        self,
        k: int,
        theta: npt.NDArray,
        b: list,
        r: float,
        pivot: npt.NDArray,
        reach: float = 45.0,
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
        """The quadrature of the windows of cause ``k``: the points ``z``,
        their weights, and the ``shift`` with which the other cause is read
        at ``shift + r z``."""
        rows, j = self.windows[k], 1 - k
        a_k, a_j = self._a(k, theta, rows), self._a(j, theta, rows)
        with np.errstate(invalid="ignore"):
            z1 = np.where(
                np.isfinite(self.low[rows]),
                a_k + b[k] * self.low[rows],
                -np.inf,
            )
        z2 = a_k + b[k] * self.high[rows]
        lo, hi = self.sides[k].law.ends(z1, z2, reach)
        shift = a_j + (b[j] - r * b[k]) * pivot - r * a_k
        # Panels by how far they are from ``lo``, so that a narrow window
        # has the width it has
        whole = np.where(
            (lo == z1) & (hi == z2), b[k] * self.width[rows], hi - lo
        )
        wide = float(np.max(whole, initial=0.0))
        even = np.linspace(
            0.0, 1.0, 2 + int(np.ceil(min(wide, 2 * reach) / 2.5))
        )
        cuts = [whole[:, None] * even]
        if r * wide > 1.0:
            turn = (_TURN[None, :] - shift[:, None]) / r - lo[:, None]
            cuts.append(np.clip(turn, 0.0, whole[:, None]))
        edges = np.sort(np.concatenate(cuts, axis=1), axis=1)
        width = np.diff(edges, axis=1)
        z = lo[:, None, None] + (edges[:, :-1, None] + width[:, :, None] * _X)
        w = width[:, :, None] * _W
        self.read += z.size
        return z.reshape(rows.size, -1), w.reshape(rows.size, -1), shift

    def _bounded(
        self,
        k: int,
        theta: npt.NDArray,
        b: list,
        ratio: "float | None",
        pivot: npt.NDArray,
        use: npt.NDArray,
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
        """The log of each window's integral with the other cause's ``z`` at
        ``a_j + (b_j - r b_k) pivot + r (z - a_k)``, ``r`` the ``ratio``
        (its survival taken as 1 where not ``use``), or as it is without a
        ``ratio``; with its gradient and minus its second derivative."""
        rows, j = self.windows[k], 1 - k
        r = b[j] / b[k] if ratio is None else ratio
        own, other = self.sides[k].law, self.sides[j].law
        a_k = self._a(k, theta, rows)
        z, w, shift = self.nodes(k, theta, b, r, pivot)
        f, f1, f2 = own.log_pdf(z)
        # (a survival of 0 either way, and its derivatives still numbers)
        s, s1, s2 = other.log_sf(np.minimum(shift[:, None] + r * z, 300.0))
        on = use[:, None]
        s, s1, s2 = (np.where(on, u, 0.0) for u in (s, s1, s2))
        with np.errstate(divide="ignore"):
            log_f = f + s + np.log(w)
        top = log_f.max(axis=1, keepdims=True)
        p = np.exp(log_f - top)
        total = p.sum(axis=1, keepdims=True)
        value = np.ravel(top + np.log(total))
        p = p / total
        # In y, whose range does not move: z_k = a_k + b_k y; and z_j is
        # a_j + b_j pivot + r b_k (y - pivot), or a_j + b_j y where it is
        # the likelihood itself; the density has a factor b_k.
        y = (z - a_k[:, None]) / b[k]
        zero = 0.0 * a_k
        free = self.sides[k].given is None
        slope = self.sides[k].slope
        D_k = self._linear(k, rows, zero)
        turn_k = self._linear(k, rows, zero + 1.0) - D_k
        if ratio is None:
            D_j = self._linear(j, rows, zero)
            turn_j, by = self._linear(j, rows, zero + 1.0) - D_j, y
        else:
            D_j = self._linear(j, rows, pivot)
            turn_j, by = turn_k, r * (y - pivot[:, None])
        # g' = f1 (D_k + y turn_k) + s1 (D_j + by turn_j) + e_slope / b_k
        parts = np.stack([f1, f1 * y, s1, s1 * by], axis=0)
        base = np.stack([D_k, turn_k, D_j, turn_j], axis=0)
        mean = np.sum(p * parts, axis=2)
        # (products of matrices, a window at a time: ``einsum`` would plan its
        # order anew at every look, which took half of the time)
        each = parts.transpose(1, 0, 2)
        second = ((p[:, None, :] * each) @ each.transpose(0, 2, 1)).transpose(
            1, 2, 0
        )
        second -= np.einsum("ar,br->abr", mean, mean)
        for i, curve, at in ((0, f2, y), (2, s2, by)):
            second[i, i] += np.sum(p * curve, axis=1)
            second[i, i + 1] += np.sum(p * curve * at, axis=1)
            second[i + 1, i + 1] += np.sum(p * curve * at**2, axis=1)
            second[i + 1, i] = second[i, i + 1]
        g = np.einsum("ar,arp->rp", mean, base)
        by_row = base.transpose(1, 0, 2)
        H = -(by_row.transpose(0, 2, 1) @ (second.transpose(2, 0, 1) @ by_row))
        if free:
            # The density in y has a factor b_k; the integral by z has not,
            # and is the same number
            g[:, slope] += 1.0 / b[k]
            H[:, slope, slope] += 1.0 / b[k] ** 2
        return value, g, H


def _inside(lik: Likelihood) -> Callable:
    """Whether a point has slopes above 0."""
    slopes = [s.slope for s in lik.sides if s.given is None]
    return lambda t: bool(np.all(t[slopes] > 0))


def _across(lik: Likelihood, ratio: float) -> tuple[npt.NDArray, float]:
    """``(v, c)`` with ``b_2 - ratio b_1 = v @ theta + c``."""
    one, two = lik.sides
    v, c = np.zeros(lik.size), 0.0
    if two.given is None:
        v[two.slope] = 1.0
    else:
        c += two.given
    if one.given is None:
        v[one.slope] = -ratio
    else:
        c -= ratio * one.given
    return v, c


def _highest(
    lik: Likelihood,
    theta: npt.NDArray,
    r0: float,
    r1: float,
    beyond: "tuple[npt.NDArray, float] | None" = None,
    enough: float = -np.inf,
) -> "tuple[float, npt.NDArray] | None":
    """No less than the highest that the log-likelihood can be where ``r0 <=
    b_2 / b_1 <= r1``, and ``v @ theta >= c`` with ``beyond = (v, c)``; and
    where that bound is highest. ``None`` where none was found. ``theta`` is
    where the search for it starts. A bound below ``enough`` is not
    sharpened.

    A concave function over a range cut out by ``v_i @ theta >= c_i`` is no
    higher than its sum with the ``nu_i (v_i @ theta - c_i)``, ``nu_i >= 0``,
    anywhere: with the multipliers of its highest point in the range the sum
    is highest there, and planes bound that."""
    walls = []
    for ratio, sign in ((r0, 1.0), (r1, -1.0)):
        if 0.0 < ratio < np.inf:
            v, c = _across(lik, ratio)
            walls.append((sign * v, -sign * c))
    walls = [w for w in walls if np.any(w[0])]
    if beyond is not None:
        walls.append(beyond)
    lik.chosen = [None, None]
    inside, size = _inside(lik), lik.size
    active: list[int] = [] if beyond is None else [len(walls) - 1]
    at = theta
    for _ in range(2 * len(walls) + 2):
        found = _on_walls(lik, at, r0, r1, [walls[i] for i in active], inside)
        if found is None:
            return None
        point, value, g, H, nu = found
        if active and min(nu) < 0:
            # (the bound is higher off that wall, inside the range)
            active.pop(int(np.argmin(nu)))
            at = point
            continue
        out = [
            (v @ point - c) / (np.abs(v) @ np.abs(point) + abs(c))
            for v, c in walls
        ]
        out = [0.0 if i in active else o for i, o in enumerate(out)]
        # (short of its other walls it is a bound all the same)
        if value >= enough and out and min(out) < -1e-13:
            active.append(int(np.argmin(out)))
            if _apart([walls[i] for i in active]):
                return -np.inf, theta  # (there are no such parameters)
            at = point
            continue
        more = np.zeros(size)
        for i, m in zip(active, nu):
            more += m * walls[i][0]
        S = inverse_root(H)
        if S is None:
            return None
        above = ceiling(
            lambda t: lik(t, r0, r1)[1] + more, point, S, inside, g + more
        )
        # What the multipliers add at the point itself, which is on its
        # walls but for rounding
        for i, m in zip(active, nu):
            value += abs(m * (walls[i][0] @ point - walls[i][1]))
        return None if above is None else (value + above, point)
    return None


def _apart(walls: list) -> bool:
    """Whether no point has ``v @ theta >= c`` for every one of the
    ``walls``: some mix of them, with weights that are not negative, is ``0
    @ theta >= c`` with ``c`` above 0 (Farkas' lemma). Looked for where the
    last is a mix of the others."""
    V = np.array([v for v, _ in walls])
    c = np.array([c for _, c in walls])
    unit = np.linalg.norm(V, axis=1)
    V, c = V / unit[:, None], c / unit
    weights = finite_svd(V.T)[2][-1]
    weights = weights * np.sign(weights[np.argmax(np.abs(weights))])
    return bool(
        np.linalg.norm(weights @ V) < 1e-10
        and weights.min() > -1e-10
        and weights @ c > 1e-10 * (1.0 + np.abs(c).max())
    )


def _on_walls(
    lik: Likelihood,
    start: npt.NDArray,
    r0: float,
    r1: float,
    walls: list,
    inside: Callable,
) -> "tuple | None":
    """The highest point of the bound with ``v @ theta = c`` for each of the
    ``walls``, by Newton's method: ``(point, value, gradient, information,
    multipliers)``."""
    size = lik.size
    if walls:
        V = np.array([v for v, _ in walls])
        c = np.array([c for _, c in walls])
        unit = np.linalg.norm(V, axis=1)
        V, c = V / unit[:, None], c / unit
        if np.linalg.matrix_rank(V) < len(V):
            return None
        at = start + finite_pinv(V) @ (c - V @ start)
        N = finite_svd(V)[2][len(V) :].T
        if not inside(at):
            return None
    else:
        at, N = np.array(start), np.eye(size)
    value, g, H = lik(at, r0, r1)
    for _ in range(40):
        S = inverse_root(N.T @ H @ N) if N.size else np.zeros((0, 0))
        if S is None or not np.isfinite(value):
            return None
        along = S.T @ (N.T @ g)
        # (a Newton step this short leaves 1e-12 above the point)
        if not N.size or np.linalg.norm(along) < 1e-6:
            break
        step, share = N @ (S @ along), 1.0
        for _ in range(25):
            new = at + share * step
            if inside(new):
                there = lik(new, r0, r1)
                if there[0] >= value + 0.1 * share * (along @ along) - (
                    1e-12 * abs(value)
                ):
                    break
            share *= 0.5
        else:
            return None
        at, (value, g, H) = new, there
    else:
        return None
    nu: list = []
    if walls:
        # g + sum nu v = 0
        nu = list(-finite_lstsq(V.T, g, rcond=None)[0] / unit)
    return at, value, g, H, nu


# -- next to the fit -------------------------------------------------------


def _least_information(
    lik: Likelihood, theta: npt.NDArray, S: npt.NDArray, R: float
) -> tuple[npt.NDArray, float]:
    """A matrix that minus the second derivative of the log-likelihood is
    nowhere below in the box of the ``theta + S u`` with every ``|u| <= R``.

    With ``y`` held, every ``z`` is linear in ``theta``, and changes in the
    box by no more than ``d(y)``, a sum over the columns of ``S``. The log of
    a failure or of a survival has a second derivative that is least, in
    size, at one end of ``z -+ d``. A window's log chance is that of an
    integral of ``exp g(y)``, and minus its second derivative is ``E(-g'') -
    Cov(g')`` for ``y`` with that density. In the box ``g`` changes by at
    most ``M(y)``, but for a number, so that an integral with it lies between
    those with ``exp(g -+ M)`` in its place; and ``(v @ (g' - c))^2``, for
    any ``c``, is at most ``(1 + s)`` times what it is at the fit and ``(1 +
    1/s)`` times the square of what it changes by.

    And a bound on its rounding, ``S' E S`` for the error ``E``: the sum of
    the sizes of everything added up, times 1e4 units in the last place (each
    sum has fewer terms than that).

    The integrals are taken between ends beyond which less than ``exp(-40)``
    of them is left at any parameters in the box; where that is not sure the
    matrix is ``nan``. Beyond an end the log of a density or a survival falls
    at least as fast as ``|z|``, and it changes by ``d``, which grows by at
    most a fifth of ``|z|`` as the slopes change by at most a fifth; of
    ``exp(z)``, which it can fall by, the change is less than the whole where
    ``d`` is at most a half, asked at the window's own end."""
    size = lik.size
    b = lik.slopes(theta)
    out = np.zeros((size, size))
    absolute = np.zeros((size, size))

    def least(read: Callable, z: npt.NDArray, d: npt.NDArray) -> npt.NDArray:
        return np.minimum(-read(z - d)[2], -read(z + d)[2])

    for k, (exact, outlived) in enumerate(lik.known):
        side = lik.sides[k]
        for rows, read in (
            (exact, side.law.log_pdf),
            (outlived, side.law.log_sf),
        ):
            y, n = lik.y[rows], lik.n[rows]
            dz = lik._linear(k, rows, y)
            d = R * np.abs(dz @ S).sum(axis=1)
            z = lik._a(k, theta, rows) + b[k] * y
            part = n * least(read, z, d)
            out += (dz.T * part) @ dz
            absolute += (np.abs(dz).T * part) @ np.abs(dz)
        if side.given is None:
            most = b[k] + R * np.abs(S[side.slope]).sum()
            deaths = float(lik.n[exact].sum() + lik.n[lik.windows[k]].sum())
            out[side.slope, side.slope] += deaths / most**2
    for k in (0, 1):
        rows, j = lik.windows[k], 1 - k
        own, other = lik.sides[k].law, lik.sides[j].law
        if not rows.size:
            continue
        ratio = b[j] / b[k]
        z, w, shift = lik.nodes(
            k, theta, b, ratio, 0.0 * lik.high[rows], reach=120.0
        )
        a_k = lik._a(k, theta, rows)
        y = (z - a_k[:, None]) / b[k]
        z_j = shift[:, None] + ratio * z
        zero = 0.0 * a_k
        change, bases = [], []
        for side_of in (k, j):
            level = lik._linear(side_of, rows, zero)
            turn = lik._linear(side_of, rows, zero + 1.0) - level
            each = np.abs(
                (level @ S)[:, None] + y[:, :, None] * (turn @ S)[:, None]
            )
            change.append(R * each.sum(axis=2))
            bases.append((level, turn))
        f, f1, _ = own.log_pdf(z)
        s, s1, _ = other.log_sf(np.minimum(z_j, 300.0))
        M = np.zeros(z.shape)
        moved, curves = [], []
        for read, at, d, first, value in (
            (own.log_pdf, z, change[0], f1, f),
            (other.log_sf, np.minimum(z_j, 300.0), change[1], s1, s),
        ):
            below, above = read(at - d), read(np.minimum(at + d, 600.0))
            M += np.maximum(
                np.abs(first) * d, value - np.minimum(below[0], above[0])
            )
            moved.append(
                np.maximum(np.abs(below[1] - first), np.abs(above[1] - first))
            )
            curves.append(np.minimum(-below[2], -above[2]))
        log_f = f + s + np.log(w)
        top = log_f.max(axis=1, keepdims=True)
        p = np.exp(log_f - top)
        small = np.exp(log_f - top - M)
        large = np.exp(log_f - top + M)
        low, high = small.sum(axis=1), large.sum(axis=1)
        if not _all_inside(lik, k, theta, S, R, b, z, large / low[:, None]):
            return np.full((size, size), np.nan), np.nan
        p = p / p.sum(axis=1, keepdims=True)
        # E(-g'') at least, with exp(g - M) above and exp(g + M) below
        n = lik.n[rows]
        for curve, (level, turn) in zip(curves, bases):
            weigh = small * curve / high[:, None]
            for q, (u, v) in zip(
                (weigh, weigh * y, weigh * y**2),
                ((level, level), (level, turn), (turn, turn)),
            ):
                part = np.einsum("r,rp,rq->pq", n * q.sum(axis=1), u, v)
                out += part if u is v else part + part.T
                sizes = n * np.abs(q).sum(axis=1)
                part = np.einsum("r,rp,rq->pq", sizes, abs(u), abs(v))
                absolute += part + part.T
        # Cov(g') at most, about its mean at the fit
        g1 = [f1, f1 * y, s1, s1 * y]
        base = [*bases[0], *bases[1]]
        mean = [np.sum(p * u, axis=1, keepdims=True) for u in g1]
        weigh = large / low[:, None]
        share = 0.6 * R
        for i in range(4):
            for m in range(4):
                q = weigh * (g1[i] - mean[i]) * (g1[m] - mean[m])
                out -= (1.0 + share) * np.einsum(
                    "r,rp,rq->pq", n * q.sum(axis=1), base[i], base[m]
                )
                q = weigh * (abs(g1[i]) + abs(mean[i]))
                q = q * (abs(g1[m]) + abs(mean[m]))
                absolute += 2.0 * np.einsum(
                    "r,rp,rq->pq",
                    n * q.sum(axis=1),
                    abs(base[i]),
                    abs(base[m]),
                )
        for d, (level, turn) in zip(moved, bases):
            for q, (u, v) in zip(
                (d**2, d**2 * y, d**2 * y**2),
                ((level, level), (level, turn), (turn, turn)),
            ):
                part = np.einsum(
                    "r,rp,rq->pq", n * np.sum(weigh * q, axis=1), u, v
                )
                part = part if u is v else part + part.T
                out -= 2.0 * (1.0 + 1.0 / share) * part
                part = np.einsum(
                    "r,rp,rq->pq",
                    n * np.sum(weigh * abs(q), axis=1),
                    abs(u),
                    abs(v),
                )
                absolute += 2.0 * (1.0 + 1.0 / share) * (part + part.T)
    rounding = 1e4 * np.finfo(float).eps
    return out, rounding * float(np.trace(abs(S).T @ absolute @ abs(S)))


def _all_inside(
    lik: Likelihood,
    k: int,
    theta: npt.NDArray,
    S: npt.NDArray,
    R: float,
    b: list,
    z: npt.NDArray,
    share: npt.NDArray,
) -> bool:
    """Whether what a window of cause ``k`` has beyond the nodes ``z``, where
    they stop short of its ends, is next to nothing at any parameters in the
    box (:func:`_least_information`); ``share`` is the most that each node can
    be of the whole."""
    rows = lik.windows[k]
    a_k = lik._a(k, theta, rows)
    with np.errstate(invalid="ignore"):
        z1 = np.where(
            np.isfinite(lik.low[rows]), a_k + b[k] * lik.low[rows], -np.inf
        )
    z2 = a_k + b[k] * lik.high[rows]
    # (the first and the last node are within a panel of the ends)
    short = z[:, 0] - z1 > 1.0, z2 - z[:, -1] > 1.0
    if not (short[0].any() or short[1].any()):
        return True
    for side, slope in zip(lik.sides, b):
        if side.given is None:
            if R * np.abs(S[side.slope]).sum() > 0.2 * slope:
                return False
    for j in (0, 1):
        if lik.sides[j].law is SEV and short[1].any():
            d = R * np.abs(lik._linear(j, rows, lik.high[rows]) @ S).sum(1)
            if np.any(d[short[1]] > 0.5):
                return False
    least = np.exp(-40.0)
    return bool(
        np.all(share[short[0], 0] < least)
        and np.all(share[short[1], -1] < least)
    )


def _concave_box(
    lik: Likelihood, theta: npt.NDArray, S: npt.NDArray
) -> "float | None":
    """The largest ``R`` tried for which the log-likelihood is proven to be
    concave where every ``|u| <= R``, ``theta + S u``."""
    inside = _inside(lik)
    slopes = [s.slope for s in lik.sides if s.given is None]
    for R in (3.0, 2.0, 1.5, 1.0, 0.7, 0.5, 0.35, 0.25, 0.15, 0.1, 0.05, 0.02):
        reach = R * np.abs(S[slopes]).sum(axis=1)
        if not inside(theta) or np.any(theta[slopes] <= 1.05 * reach):
            continue
        found, rounding = _least_information(lik, theta, S, R)
        least = S.T @ found @ S
        if np.all(np.isfinite(least)) and (
            np.linalg.eigvalsh(least).min() > 1e-6 + rounding
        ):
            return R
    return None


def shortfall(lik: Likelihood, theta: npt.NDArray) -> "float | None":
    """The most that the log-likelihood can be above its value at ``theta``,
    a fit's, whatever the parameters; ``None`` where that is not proven to
    be within 1e-6 (``PROVEN_WITHIN``)."""
    theta = np.asarray(theta, dtype=float)
    with np.errstate(all="ignore"):
        b1, b2 = lik.slopes(theta)
        ratio = b2 / b1
        level = lik(theta, *ITSELF)[0]
        room = PROVEN_WITHIN - 2.0 * lik.rounding
        if not (np.isfinite(level) and room > 0):
            return None
        if all(s.given is not None for s in lik.sides):
            found = _highest(lik, theta, ratio, ratio)
            top = None if found is None else found[0] - level
        else:
            top = _over_every_ratio(lik, theta, ratio, level, room)
    if top is None or not top <= room:
        return None
    return max(top, 0.0) + 2.0 * lik.rounding


def _over_every_ratio(
    lik: Likelihood,
    theta: npt.NDArray,
    ratio: float,
    level: float,
    room: float,
) -> "float | None":
    """The most that the log-likelihood can be above ``level``, at any ratio,
    or ``None`` where that is not proven to be at most ``room``: in the box
    about ``theta`` where it is concave by planes, and outside of it from
    ``ratio`` outwards, each range as wide as the one before allows. Outside of
    the box every bound is asked to be below ``level``: so what is as good as
    the fit is in the box, which is closed, and there is a maximum."""
    _, g, H = lik(theta, *ITSELF)
    S = inverse_root(H)
    R = None if S is None else _concave_box(lik, theta, S)
    if S is None or R is None:
        return None
    into = np.linalg.inv(S)

    def in_box(t: npt.NDArray) -> bool:
        return bool(np.all(np.abs(into @ (t - theta)) <= R))

    worst = ceiling(lambda t: lik(t, *ITSELF)[1], theta, S, in_box, g)
    if worst is None or worst > room:
        return None

    below = -2.0 * lik.rounding - 1e2 * np.finfo(float).eps * (
        1.0 + abs(level)
    )

    def is_below(start: npt.NDArray, r0: float, r1: float) -> tuple:
        """Whether the log-likelihood is below ``level`` over a range,
        outside of the box; and where the search of the next one starts."""
        found = _highest(lik, start, r0, r1, None, level)
        if found is None:
            return False, start
        at = found[1]
        if found[0] - level <= below:
            return True, at
        if not in_box(at):
            return False, at
        for i in range(lik.size):
            for sign in (1.0, -1.0):
                v = sign * into[i]
                wall = (v, float(v @ theta) + R)
                found = _highest(lik, at, r0, r1, wall, level)
                if found is None or found[0] - level > below:
                    return False, at
        return True, at

    used = 0
    for up in (True, False):
        # On the log of the ratio. From some way off, the rest at once if it
        # can be; else the next range, and then the rest again.
        edge, start, width, rest = 0.0, theta, 0.02, False
        halved = False
        while True:
            used += 1
            if used > _RANGES or lik.read > _READ:
                raise RanOut
            if width < 1e-5 or edge > 30.0:
                return None
            far = np.inf if rest else edge + width
            r0, r1 = (
                (ratio * np.exp(edge), ratio * np.exp(far))
                if up
                else (ratio * np.exp(-far), ratio * np.exp(-edge))
            )
            fine, at = is_below(start, r0, r1)
            if fine:
                start = at
                if rest:
                    break
                # (wider by less where this one was at first too wide)
                edge, width = far, width * (1.15 if halved else 1.6)
                rest, halved = far > 1.5, False
            elif rest:
                rest = False
            else:
                width, halved = width * 0.5, True
    return worst


# -- the fits it is asked of ----------------------------------------------

#: Each family's law, whether it is on the log of the age, and its slope
#: where that is given; and the intercept and the slope of its parameters.
_FAMILIES: dict = {
    "Weibull": (SEV, True, None),
    "Exponential": (SEV, True, 1.0),
    "Rayleigh": (SEV, True, 2.0),
    "LogNormal": (NORMAL, True, None),
    "LogLogistic": (LOGISTIC, True, None),
    "Normal": (NORMAL, False, None),
    "Logistic": (LOGISTIC, False, None),
    "Gumbel": (SEV, False, None),
}


def _slope(name: str, p: Any) -> float:
    """The slope of a family's ``z`` at its parameters ``p``."""
    given = _FAMILIES[name][2]
    if given is not None:
        return float(given)
    if name in ("Weibull", "LogLogistic"):
        return float(p[1])
    return 1.0 / float(p[1])


def _z_of(law: Law, H: npt.NDArray) -> npt.NDArray:
    """The ``z`` at which the cumulative hazard is ``H``."""
    from scipy.special import ndtri_exp

    # (a hazard of 0 is at minus infinity, which gives up the proof)
    with np.errstate(divide="ignore"):
        if law is SEV:
            return np.log(H)
        if law is LOGISTIC:
            return np.log(np.expm1(H))
    return -np.asarray(ndtri_exp(-H))


def _rows(
    causes: list,
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    e: npt.NDArray,
    tl: "npt.NDArray | None",
    log: bool,
) -> "tuple[Rows, npt.NDArray, float] | None":
    """The rows on the axis of the two causes, which of the data they are,
    and what the log-likelihood in the age has more than in ``y``; ``None``
    for data that the proof does not take."""
    from surpyval.univariate.competing_risks.labels import label_mask

    x = np.asarray(x, dtype=float)
    xl, xr = (x, x) if x.ndim == 1 else (x[:, 0], x[:, 1])
    c, start = np.asarray(c), 0.0 if log else -np.inf
    if tl is not None and np.any(np.asarray(tl) > start):
        return None
    cause = np.full(c.shape, -1)
    for i, label in enumerate(causes):
        cause[label_mask(e, label) & (c != 1)] = i
    if np.any((c != 1) & (cause < 0)):
        return None
    low = np.where(c == -1, -np.inf, xl)
    x_low, x_high = low, xr
    # (a unit running at the start of the support says nothing)
    says = (c != 1) | (low > start)
    jacobian = 0.0
    if log:
        exact = c == 0
        jacobian = -float(np.sum(np.asarray(n)[exact] * np.log(xl[exact])))
        with np.errstate(divide="ignore"):
            low, xr = np.log(np.maximum(low, 0.0)), np.log(xr)
    high = np.where(c == 1, low, xr)
    # (from the ages, whose difference is exact where they are close)
    width = np.where(c == 1, 0.0, x_high - x_low)
    if log:
        with np.errstate(divide="ignore", invalid="ignore"):
            width = np.where(x_low > 0, np.log1p(width / x_low), np.inf)
    width = np.where(c == 1, 0.0, width)
    rows = Rows(low, high, cause, np.asarray(n, dtype=float), width)
    return Rows(*(u[says] for u in rows)), np.flatnonzero(says), jacobian


def _merged(rows: Rows, Z: npt.NDArray) -> tuple[Rows, npt.NDArray]:
    """The rows, with their covariates, those alike as one."""
    key = np.column_stack([rows.low, rows.high, rows.cause, rows.width, Z])
    key, which = np.unique(key, axis=0, return_inverse=True)
    n = np.bincount(np.ravel(which), rows.n)
    low, high, cause, width = key[:, :4].T
    return Rows(low, high, cause.astype(int), n, width), key[:, 4:]


def _centred(rows: Rows) -> tuple[Rows, float]:
    """The rows about the middle of their axis, for the digits of the
    intercepts."""
    ends = np.concatenate([rows.low, rows.high])
    middle = float(np.mean(ends[np.isfinite(ends)]))
    return rows._replace(low=rows.low - middle, high=rows.high - middle), (
        middle
    )


def _checked(
    lik: Likelihood, theta: npt.NDArray, jacobian: float, neg_ll: float
) -> "float | None":
    """:func:`shortfall`, where the likelihood here is the fit's own."""
    with np.errstate(all="ignore"):
        own = lik(theta, *ITSELF)[0] + jacobian
    if not abs(own + neg_ll) <= 1e-8 * (1.0 + abs(neg_ll)):
        return None
    return shortfall(lik, theta)


def gap_of(
    causes: list,
    dists: list,
    params: list,
    data: tuple,
    neg_ll: float,
) -> "float | None":
    """The most that the log-likelihood of a competing-risks fit of two
    causes together, ``dists`` with ``params``, can be above the fit's;
    ``None`` where it is not proven. ``data`` is ``(x, c, n, e, tl)``."""
    names = [own_name(dist) for dist in dists]
    if len(names) != 2 or any(name not in _FAMILIES for name in names):
        return None
    if _FAMILIES[names[0]][1] != _FAMILIES[names[1]][1]:
        return None
    x, c, n, e, tl = data
    found = _rows(causes, x, c, n, e, tl, _FAMILIES[names[0]][1])
    if found is None:
        return None
    rows, middle = _centred(found[0])
    rows, _ = _merged(rows, np.zeros((rows.n.size, 0)))
    size, sides, theta = 0, [], []
    ones = np.ones((rows.n.size, 1))
    for name, dist, p in zip(names, dists, params):
        law, log, given = _FAMILIES[name]
        b = _slope(name, p)
        at = float(np.exp(middle)) if log else middle
        a = float(_z_of(law, np.ravel(dist.Hf(np.array([at]), *p)))[0])
        sides.append(
            Side(
                law, ones, 0.0 * ones[:, 0], np.array([size]), size + 1, given
            )
        )
        theta += [a] if given is not None else [a, b]
        size = len(theta)
    lik = Likelihood(rows, sides, size)
    return _checked(lik, np.array(theta), found[2], neg_ll)


def regression_gap(
    causes: list, params: list, data: tuple, Z: npt.NDArray, neg_ll: float
) -> "float | None":
    """:func:`gap_of` for two regressions (``_interval_likelihood.Cause``)
    fitted together, whose ``z`` is linear in the covariates: proportional
    hazards of a Weibull or a Gumbel (or an Exponential), accelerated
    failure times of a law on the log of the age, and proportional odds of a
    LogLogistic or a Logistic."""
    from surpyval.univariate.competing_risks._constant_rates import (
        links_linearly,
    )
    from surpyval.univariate.regression.kinds import (
        ACCELERATED_FAILURE_TIME,
        PROPORTIONAL_HAZARD,
        PROPORTIONAL_ODDS,
    )

    if len(causes) != 2:
        return None
    names = [own_name(cause.model.distribution) for cause in causes]
    if any(name not in _FAMILIES for name in names):
        return None
    if _FAMILIES[names[0]][1] != _FAMILIES[names[1]][1]:
        return None
    for name, cause in zip(names, causes):
        law, log, _ = _FAMILIES[name]
        linear = {
            PROPORTIONAL_HAZARD: law is SEV,
            ACCELERATED_FAILURE_TIME: log,
            PROPORTIONAL_ODDS: law is LOGISTIC,
        }.get(cause.model.kind, False)
        if not (linear and links_linearly(cause.fitter)):
            return None
    x, c, n, e, tl = data
    found = _rows(
        [cause.label for cause in causes],
        x,
        c,
        n,
        e,
        tl,
        _FAMILIES[names[0]][1],
    )
    if found is None:
        return None
    rows, middle = _centred(found[0])
    rows, Z = _merged(rows, np.asarray(Z, dtype=float)[found[1]])
    sides: list[Side] = []
    theta: list[float] = []
    for name, cause, p in zip(names, causes, params):
        law, log, given = _FAMILIES[name]
        k_dist, own = cause.model.k_dist, cause.rows(Z)
        if len(cause.names) - k_dist != Z.shape[1]:
            return None
        if any(j not in cause.free for j in range(k_dist)):
            return None
        far = np.abs(own).max(axis=0, initial=0.0)
        far = np.where(far > 0, far, 1.0)
        at = np.vstack([np.zeros(Z.shape[1]), np.diag(far)])
        time = float(np.exp(middle)) if log else middle
        with np.errstate(all="ignore"):
            H = np.asarray(cause.Hf(np.full(len(at), time), at, p), float)
            z = _z_of(law, np.ravel(H))
        effects = (z[1:] - z[0]) / far
        free = [j - k_dist for j in cause.free if j >= k_dist]
        held = np.setdiff1d(np.arange(Z.shape[1]), free)
        first = len(theta)
        theta += [z[0], *effects[free]]
        slope = len(theta)
        if given is None:
            theta.append(_slope(name, p))
        sides.append(
            Side(
                law,
                np.column_stack([np.ones(len(own)), own[:, free]]),
                own[:, held] @ effects[held],
                np.arange(first, slope),
                slope,
                given,
            )
        )
    if not np.all(np.isfinite(theta)):
        return None
    lik = Likelihood(rows, sides, len(theta))
    return _checked(lik, np.array(theta), found[2], neg_ll)


def of_fit(model: Any) -> "float | None":
    """The ``maximum_gap`` that a ``ParametricCompetingRisks``, or its
    regression, fitted to windows can be shown to have, by this proof (which
    takes up to half a minute); ``None`` where it is not proven, or the model
    does not hold its data. :class:`RanOut` where it is given up for the work
    that it takes."""
    from surpyval.utils.maximum_proof import not_below_rounding

    if model._joint is None or getattr(model, "_fit_rows", None) is None:
        return None
    neg_ll = float(model.neg_ll())
    rows = model._fit_rows["rows"]
    likelihood = getattr(model, "_joint_likelihood", None)
    if likelihood is not None:
        x, Z, e, c, n, tl = rows
        params = likelihood.split(likelihood.estimate)
        gap = regression_gap(
            likelihood.causes, params, (x, c, n, e, tl), Z, neg_ll
        )
    else:
        x, c, n, e, t = rows
        fits = [model.models[k] for k in model.causes]
        gap = gap_of(
            model.causes,
            [m.dist for m in fits],
            [m.params for m in fits],
            (x, c, n, e, t[:, 0]),
            neg_ll,
        )
    return None if gap is None else not_below_rounding(gap, neg_ll)
