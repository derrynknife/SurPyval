"""Likelihood-ratio bounds solved directly, for the laws whose log-likelihood
is concave in one over the scale and the location over the scale: Weibull,
Gumbel, GumbelLEV, Normal, LogNormal, Logistic and LogLogistic, their
accelerated regressions and those with covariates on the location alone, the
proportional hazards of the Weibull and the Gumbel, and the proportional odds
of the LogLogistic and the Logistic; and for the same with parameters held,
which the regressions of the Exponential and the Rayleigh are by their law.

The members that a likelihood-ratio bound allows are then a convex set, and
each bound is the end of it in one direction: Newton's steps on the condition
for that end go there in three or four looks at the data, and one line of
arithmetic afterwards says how far beyond the end can be
(``docs/proofs/direct_lr_bounds.rst``, whose names are used here). The set is
found once for each level, and all the times asked for are looked at together.

It is a second way beside the searches (``surpyval._likelihood_ratio``), taken
only where the page applies (:func:`for_model`, :func:`for_regression`) and
where the bound was proven to be within :data:`_SURE` of its distance from the
estimate. Everything else is left to them.
"""

from __future__ import annotations

from collections.abc import Callable
from math import comb
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.linalg import LinAlgError, solve_triangular
from scipy.special import erfcx, expit, log_ndtr, logit, ndtri

from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.utils.linalg import finite_pinv
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.newton_down import descend, half_of

Array = npt.NDArray

#: How far beyond a bound the true one may be, over its distance from the
#: estimate: what the steps are stopped at, and what they must have shown.
_NEAR, _SURE = 1e-11, 1e-7
#: Looks at the data for a bound, and tries of a size for the planes.
_LOOKS, _STEPS = 80, 60
#: Columns nearer to one another than this are not told apart.
_DISTINCT = 1e-9
#: The most numbers in one table of a look: about what a processor keeps near
#: (with 2,000,000 a look at 100,000 rows took twice as long).
_TABLE = 100_000
#: From how many rows of data the steps are led by the sums of
#: :class:`_NearTop`, up to which power, and how many rows are taken at a time.
_MANY, _POWERS, _BLOCK = 10_000, 8, 8_192
_NODES, _WEIGHTS = (
    v / 2 for v in np.polynomial.legendre.leggauss(14)  # on (0, 1)
)
_NODES = _NODES + 0.5

# -- the laws -----------------------------------------------------------------
# Each of a law's three functions gives, at the standard value z, a log
# (of the density, of the chance to be above z, or below it), its slope, and
# minus its second slope.


# A fourth, ``series``, has for each of the three the numbers of the powers of
# ``t`` in its slope at ``z + t``, up to the power ``_POWERS - 1``.


class _Law(NamedTuple):
    known: Callable[[Array], tuple]
    above: Callable[[Array], tuple]
    below: Callable[[Array], tuple]
    #: The value with the share ``p`` below it
    at_share: Callable[[Array], Array]
    series: tuple[Callable[[Array], list], ...]


def _sev_known(z: Array) -> tuple:
    w = np.exp(z)
    return z - w, 1.0 - w, w


def _sev_above(z: Array) -> tuple:
    w = np.exp(z)
    return -w, -w, w


def _sev_below(z: Array) -> tuple:
    w = np.exp(np.minimum(z, 700.0))
    most = np.minimum(w, 700.0)
    r = np.where(w < 1e-300, 1.0, most / np.expm1(most))
    small = np.where(w < 0.03, w, 0.0)
    series = small / 2 + small**2 / 12 - small**4 / 720
    bend = r * np.where(w < 0.03, series, w + r - 1.0)
    log = np.where(w < 0.7, np.log(-np.expm1(-w)), np.log1p(-np.exp(-w)))
    log = np.where(w < 1e-300, z, log)
    return log, r, bend


def _mirrored(of: Callable[[Array], tuple]) -> Callable[[Array], tuple]:
    def mirror(z: Array) -> tuple:
        log, slope, bend = of(-z)
        return log, -slope, bend

    return mirror


def _normal_known(z: Array) -> tuple:
    log = -0.5 * z * z - 0.5 * np.log(2.0 * np.pi)
    return log, -z, np.ones_like(z)


def _normal_above(z: Array) -> tuple:
    h = np.sqrt(2.0 / np.pi) / erfcx(z / np.sqrt(2.0))
    far = np.maximum(z, 100.0)
    bend = np.where(z > 100.0, 1.0 - 1.0 / far**2, h * (h - z))
    return log_ndtr(-z), -h, bend


def _logistic_known(z: Array) -> tuple:
    F, S = expit(z), expit(-z)
    return -np.logaddexp(0, z) - np.logaddexp(0, -z), S - F, 2.0 * F * S


def _logistic_above(z: Array) -> tuple:
    F = expit(z)
    return -np.logaddexp(0, z), -F, F * expit(-z)


_logistic_below = _mirrored(_logistic_above)


def _powers_of(first: Array, after: Callable[[list, int], Array]) -> list:
    """The numbers of the powers of ``t`` in a function that is ``first`` at
    ``t = 0`` and whose slope has ``after(numbers so far, m)`` at the power
    ``m``."""
    out = [first]
    for m in range(_POWERS - 1):
        out.append(after(out, m) / (m + 1))
    return out


def _squared(numbers: list, m: int) -> Array:
    """The number of the power ``m`` in the square."""
    out: Array = sum(numbers[i] * numbers[m - i] for i in range(m + 1))
    return out


def _sev_above_series(z: Array) -> list:
    return _powers_of(-np.exp(z), lambda w, m: w[m])


def _sev_known_series(z: Array) -> list:
    first, *others = _sev_above_series(z)
    return [1.0 + first, *others]


def _sev_below_series(z: Array) -> list:
    # (r = w / (e^w - 1) with w = e^z has the slope r (1 - w - r))
    w = [-each for each in _sev_above_series(np.minimum(z, 6.0))]

    def after(r: list, m: int) -> Array:
        with_w = sum(r[i] * w[m - i] for i in range(m + 1))
        return r[m] - with_w - _squared(r, m)

    return _powers_of(_sev_below(np.minimum(z, 6.0))[1], after)


def _normal_known_series(z: Array) -> list:
    return [-z, -np.ones_like(z)]


def _normal_above_series(z: Array) -> list:
    # (the hazard h has the slope h (h - z))
    def after(h: list, m: int) -> Array:
        return _squared(h, m) - z * h[m] - (h[m - 1] if m else 0.0)

    return [-each for each in _powers_of(-_normal_above(z)[1], after)]


def _logistic_above_series(z: Array) -> list:
    # (F has the slope F (1 - F))
    F = _powers_of(expit(z), lambda F, m: F[m] - _squared(F, m))
    return [-each for each in F]


def _logistic_known_series(z: Array) -> list:
    first, *others = (2.0 * each for each in _logistic_above_series(z))
    return [1.0 + first, *others]


def _mirrored_series(of: Callable[[Array], list]) -> Callable[[Array], list]:
    def mirror(z: Array) -> list:
        return [each if m % 2 else -each for m, each in enumerate(of(-z))]

    return mirror


_SEV = _Law(
    _sev_known,
    _sev_above,
    _sev_below,
    lambda p: np.log(-np.log1p(-p)),
    (_sev_known_series, _sev_above_series, _sev_below_series),
)
_LEV = _Law(
    _mirrored(_sev_known),
    _mirrored(_sev_below),
    _mirrored(_sev_above),
    lambda p: -np.log(-np.log(p)),
    (
        _mirrored_series(_sev_known_series),
        _mirrored_series(_sev_below_series),
        _mirrored_series(_sev_above_series),
    ),
)
_NORMAL = _Law(
    _normal_known,
    _normal_above,
    _mirrored(_normal_above),
    ndtri,
    (
        _normal_known_series,
        _normal_above_series,
        _mirrored_series(_normal_above_series),
    ),
)
_LOGISTIC = _Law(
    _logistic_known,
    _logistic_above,
    _logistic_below,
    logit,
    (
        _logistic_known_series,
        _logistic_above_series,
        _mirrored_series(_logistic_above_series),
    ),
)


def _between(law: _Law, z: Array, width: Array) -> tuple:
    """The log of the chance of a value between ``z`` and ``z + width``; its
    slopes in the two; and minus its three second slopes: in ``z``, in both,
    and in ``width``."""
    (log_1, u_1, _), (log_2, u_2, _) = law.known(z), law.known(z + width)
    out = np.empty((6, *z.shape))
    # Close together the density is averaged, at 14 places: the difference of
    # two chances has lost the digits
    level = np.maximum(np.abs(u_1), np.abs(u_2)) * width <= 1.0
    near = (width <= 1.0) & level
    if near.any():
        d, s = width[near], _NODES
        log, u, bend = law.known(z[near][:, None] + s * d[:, None])
        top = np.max(log, axis=-1)
        share = _WEIGHTS * np.exp(log - top[:, None])
        whole = np.sum(share, axis=-1)
        share = share / whole[:, None]
        second = share * (u * u - bend)
        in_z, in_d = np.sum(share * u, axis=-1), np.sum(share * s * u, axis=-1)
        out[:, near] = (
            np.log(d) + top + np.log(whole),
            in_z,
            1.0 / d + in_d,
            in_z**2 - np.sum(second, axis=-1),
            in_z * in_d - np.sum(s * second, axis=-1),
            1.0 / d**2 + in_d**2 - np.sum(s * s * second, axis=-1),
        )
    far = ~near
    if far.any():
        # (from the side on which the chances are not near 1)
        a, b = z[far], z[far] + width[far]
        up, low = law.above(a)[0], law.below(b)[0]
        chance = np.where(
            a < 0,
            low + np.log(-np.expm1(law.below(a)[0] - low)),
            up + np.log(-np.expm1(law.above(b)[0] - up)),
        )
        f_1, f_2 = np.exp(log_1[far] - chance), np.exp(log_2[far] - chance)
        k_1 = f_1 * np.where(f_1 > 0, u_1[far], 0.0)
        k_2 = f_2 * np.where(f_2 > 0, u_2[far], 0.0)
        in_z = f_2 - f_1
        out[:, far] = (
            chance,
            in_z,
            f_2,
            in_z**2 - (k_2 - k_1),
            in_z * f_2 - k_2,
            f_2**2 - k_2,
        )
    return tuple(out)


def _times_rows(M: Array, rows: Array) -> Array:
    """``M`` times each of ``rows``, every sum taken alone and in the same
    order: a bound is to be the same to the last bit whatever is asked for
    beside it."""
    out: Array = np.sum(rows[:, None, :] * M[None, :, :], axis=-1)
    return out


# -- the data -----------------------------------------------------------------


class Units(NamedTuple):
    """Units of one kind: their times on the scale on which the law is one of
    location and scale, their rows of covariates, and how many of each."""

    y: Array
    Z: Array
    n: Array


class Shares(NamedTuple):
    """The units of a share that failed at once: the rows of its log odds in
    the unknowns after ``(b, a)``, and how many there were at each that did and
    that did not."""

    rows: Array
    did: Array
    did_not: Array


class _Space(NamedTuple):
    """The members whose bounds these are, where some parameters are held:
    ``(b, a, g) = start + turn . (those of them that are free)``."""

    start: Array
    turn: Array
    free: Array


class _Set(NamedTuple):
    """The planes round the members within ``depth`` of the top:
    ``slopes . x <= ends`` for each of them (Lemma 2 of the page), with the
    weights that add the slopes to 0, and what the sides of a direction are
    found with."""

    depth: float
    slopes: Array
    ends: Array
    weights: Array
    inverse: Array
    #: Where the planes touch the log-likelihood
    places: Array
    #: No member is further from the top
    radius: float


class _Down(NamedTuple):
    """Minus the log-likelihood at a place, its slope and second slopes."""

    value: float
    slope: Array
    second: Array


class _Ends(NamedTuple):
    """The greatest values of what was asked for, how far beyond them the true
    ones can be, and the values at the estimate."""

    value: Array
    beyond: Array
    at_top: Array


class Region:
    """The log-likelihood of units with the standard value ``z = b y + a +
    g'Z`` under ``law``, in unknowns ``x`` that are 0 at its top and in which
    it falls from there as ``-x'x / 2``; and its bounds."""

    def __init__(
        self,
        law: _Law,
        known: Units,
        above: Units,
        below: Units,
        between: Units,
        width: Array,
        shares: Shares | None = None,
        space: _Space | None = None,
    ) -> None:
        self.law, self.width = law, width
        kinds = (known, above, below, between)
        y = np.concatenate([each.y for each in kinds])
        Z = np.concatenate([each.Z for each in kinds])
        self.n = np.concatenate([each.n for each in kinds]).astype(float)
        self.cuts = np.cumsum([0, *(len(each.y) for each in kinds)])
        self.failed = float(np.sum(known.n))
        middle = y.copy()
        middle[self.cuts[3] :] += 0.5 * width
        self.shares = shares is not None
        self.y_mid = float(np.average(middle, weights=self.n))
        self.Z_mid = np.average(Z, axis=0, weights=self.n)
        self.rows = np.column_stack(
            [y - self.y_mid, np.ones(len(y)), Z - self.Z_mid]
        )
        if shares is not None:
            # (their log odds have no time in them, and no middle of it)
            each = np.pad(shares.rows, ((0, 0), (2, 0)))
            self.rows = np.vstack([self.rows, each, each])
            self.n = np.concatenate([self.n, shares.did, shares.did_not])
        more = 0 if shares is None else len(shares.rows)
        end = self.cuts[4]
        self.cuts = np.append(self.cuts, [end + more, end + 2 * more])
        self.full = self.rows.shape[1]
        self.space = space = space or _Space(
            np.zeros(self.full), np.eye(self.full), np.arange(self.full)
        )
        self.p = len(space.free)
        # (the same of the ``a`` of the middle; where that is free, whatever
        # goes with another unknown is taken up by it)
        self.start, self.turn = space.start.copy(), space.turn.copy()
        if 1 in space.free:
            self.start[1], self.turn[1] = 0.0, 1.0 * (space.free == 1)
        else:
            to_middle = np.array([self.y_mid, 1.0, *self.Z_mid])
            self.start[1] = to_middle @ space.start
            self.turn[1] = to_middle @ space.turn
        self.looks = 0
        self._near: list[_NearTop | None] = []
        self._kept: dict[float, _Set | None] = {}
        self._least: dict[float, float] = {}

    # -- the unknowns -------------------------------------------------------
    def settle(self, theta: Array) -> bool:
        """The top, by Newton's steps from ``theta = (b, a, g)``, and the
        unknowns ``x`` about it; ``False`` where it was not reached."""
        rows = self.rows @ self.turn
        size = np.sqrt(np.mean(rows**2, axis=0))
        size[size == 0] = 1.0
        if not 0 < self.p <= len(rows):
            return False
        # (from the last column on, so that the first unknown is ``b`` times
        # a number)
        Q, R = np.linalg.qr((rows / size)[:, ::-1])
        if not np.min(np.abs(np.diag(R))) > _DISTINCT * np.sqrt(len(Q)):
            return False
        root, sign = np.sqrt(len(Q)), np.sign(np.diag(R))
        Q, R = (Q * sign)[:, ::-1], (R * sign[:, None])[::-1, ::-1]
        self.R = R * size / root
        self.B, eye = Q * root, np.eye(self.p)
        self.in_b = self._back(self.turn[0], turned=True)
        self.base, self.b = self.rows @ self.start, float(self.start[0])
        self.levels, self.log_b = np.zeros(len(Q)), 0.0

        def look(x: Array) -> _Down:
            value, slope, second = self.look(x[None, :])
            return _Down(-float(value[0]), -slope[0], second[0])

        # (that it is the top is not taken from here: the planes show it)
        found = descend(
            look,
            lambda seen, _: seen.slope,
            lambda seen, _: seen.second,
            lambda *_: 0.0,
            self.R @ self._middled(theta)[self.space.free],
            float(np.sum(self.n)),
            anywhere=0 not in self.space.free,
        )
        half = None if found is None else half_of(found.H)
        if found is None or half is None:
            return False
        x, L = found.at, half[1][:, None] * half[0]
        self.at, self.back = x, solve_triangular(L, eye, lower=True).T
        self.base = self.base + self.B @ x
        self.b = self.b + float(self.in_b @ x)
        self.B, self.in_b = self.B @ self.back, self.back.T @ self.in_b
        self.to_x = self.back.T @ self._back(self.turn.T, turned=True)
        self.to_top = self.start + self.turn @ self._back(self.at)
        self.levels, self.log_b = self._levels(), float(np.log(self.b))
        # What the logs of the units' chances are rounded by, a few parts in
        # the last place of each
        self.rounding = 1e-15 * float(self.n @ np.maximum(1, -self.levels))
        return bool(np.all(np.isfinite(self.levels)))

    def _back(self, x: Array, turned: bool = False) -> Array:
        """``R^-1 x``, or its transpose times ``x``."""
        out: Array = solve_triangular(self.R, x, lower=True, trans=int(turned))
        return out

    def _middled(self, theta: Array) -> Array:
        """``(b, a, g)`` with the ``a`` of the middle of the times and of the
        covariates."""
        out = np.array(theta, dtype=float)
        out[1] += out[0] * self.y_mid + out[2:] @ self.Z_mid
        return out

    def x_of(self, theta: Array) -> Array:
        """The unknowns at ``theta = (b, a, g)``."""
        return np.linalg.solve(
            self.back,
            self.R @ self._middled(theta)[self.space.free] - self.at,
        )

    def theta_of(self, x: Array) -> Array:
        """``(b, a, g)`` at the unknowns ``x``."""
        out = self.start + self.turn @ self._back(self.at + self.back @ x)
        out[1] -= out[0] * self.y_mid + out[2:] @ self.Z_mid
        return out

    def along(self, rows: Array) -> tuple[Array, Array]:
        """``rows`` of multipliers of ``(b, a, g)``, ``a`` that of the middle:
        the multipliers of ``x``, and what is added at ``x = 0``."""
        return _times_rows(self.to_x, rows), np.sum(
            rows * self.to_top, axis=-1
        )

    # -- a look at the data ---------------------------------------------------
    def _levels(self) -> Array:
        """The log of each unit's chance at the top."""
        c, z, law = self.cuts, self.base, self.law
        with np.errstate(all="ignore"):
            return np.concatenate(
                [
                    law.known(z[: c[1]])[0],
                    law.above(z[c[1] : c[2]])[0],
                    law.below(z[c[2] : c[3]])[0],
                    _between(law, z[c[3] : c[4]], self.b * self.width)[0],
                    _logistic_below(z[c[4] : c[5]])[0],
                    _logistic_above(z[c[5] :])[0],
                ]
            )

    def look(self, X: Array, bends: bool = True) -> tuple[Array, Array, Array]:
        """At each of the rows of ``X``: the log-likelihood, less that at the
        top; its slope; and minus its second slopes, ``nan`` where the
        ``bends`` are not asked for."""
        many = max(1, _TABLE // max(len(self.base), 1))
        parts = [
            self._look(X[i : i + many], bends) for i in range(0, len(X), many)
        ]
        value, slope, second = (np.concatenate(v) for v in zip(*parts))
        return value, slope, second

    def _look(self, X: Array, bends: bool) -> tuple[Array, Array, Array]:
        self.looks += 1
        c, n, (K, p) = self.cuts, self.n, X.shape
        # (each place by itself, so that its rounding does not hang on the
        # others)
        z = np.stack([self.base + self.B @ x for x in X])
        b = self.b + np.sum(X * self.in_b, axis=-1)
        out = ~(b > 0)
        b = np.where(out, 1.0, b)
        log, first, bend = (np.empty_like(z) for _ in range(3))
        slope, second = np.empty((K, p)), np.empty((K, p, p))
        with np.errstate(all="ignore"):
            for i, of in enumerate(self.law[:3]):
                at = slice(c[i], c[i + 1])
                if c[i + 1] > c[i]:
                    log[:, at], first[:, at], bend[:, at] = of(z[:, at])
            in_width, own = np.zeros(K), np.zeros(K)
            if self.shares:
                for i, of in ((4, _logistic_below), (5, _logistic_above)):
                    at = slice(c[i], c[i + 1])
                    log[:, at], first[:, at], bend[:, at] = of(z[:, at])
            late, ranges = slice(c[3], c[4]), len(self.width) > 0
            if ranges:
                w = self.width
                (
                    log[:, late],
                    first[:, late],
                    in_w,
                    bend[:, late],
                    both,
                    twice,
                ) = _between(self.law, z[:, late], b[:, None] * w)
                in_width = np.sum(n[late] * w * in_w, axis=-1)
                own = np.sum(n[late] * w * w * twice, axis=-1)
            value = np.sum(n * (log - self.levels), axis=-1)
            value = value + self.failed * (np.log(b) - self.log_b)
            in_width = in_width + self.failed / b
            own = own + self.failed / b**2
            for k in range(K):
                slope[k] = self.B.T @ (n * first[k]) + in_width[k] * self.in_b
                if not bends:
                    second[k] = np.nan
                    continue
                each = (self.B * (n * bend[k])[:, None]).T @ self.B
                if ranges:
                    cross = self.B[late].T @ (n[late] * w * both[k])
                    mixed = np.outer(cross, self.in_b)
                    each += mixed + mixed.T
                second[k] = each + own[k] * np.outer(self.in_b, self.in_b)
        lost = out | ~np.isfinite(value)
        return np.where(lost, -np.inf, value), slope, second

    def near_top(self) -> _NearTop | None:
        """The sums that lead the steps, worked out once; ``None`` where the
        rows are too few to gain by them, or have a kind without them. (Not by
        how much is asked for: a bound is to be the same whatever is asked for
        beside it.)"""
        if not self._near:
            fit = len(self.base) >= _MANY and self.p == self.full == 2
            found = None
            if fit and not len(self.width):
                with np.errstate(all="ignore"):
                    found = _NearTop(self)
            good = found is not None and np.all(np.isfinite(found.numbers))
            self._near.append(found if good else None)
        return self._near[0]

    # -- the region -----------------------------------------------------------
    def within(self, depth: float) -> _Set | None:
        """The planes round the members at most ``depth`` below the top, one
        at each corner of a simplex about it; ``None`` where they do not go
        round it."""
        if depth not in self._kept:
            with np.errstate(all="ignore"):
                self._kept[depth] = self._planes(depth)
        return self._kept[depth]

    def _planes(self, depth: float) -> _Set | None:
        p = self.p
        one = np.column_stack([np.ones(p + 1), np.eye(p + 1)[:, :p]])
        corners = np.linalg.qr(one)[0][:, 1:]
        corners = corners / np.linalg.norm(corners, axis=1)[:, None]
        far = np.sqrt(2.0 * depth)
        for _ in range(_STEPS):
            X = far * corners
            value, slope, _ = self.look(X)
            slopes, far = -slope / far, 0.5 * far
            if not (np.all(np.isfinite(value)) and np.all(np.isfinite(slope))):
                continue
            sides = np.vstack([slopes.T, np.ones(p + 1)])
            try:
                weights = np.linalg.solve(sides, np.eye(p + 1)[p])
            except LinAlgError:
                continue
            if np.min(weights) * p > 1e-3:
                ends = (value + depth) / (2.0 * far)
                ends = ends + np.sum(slopes * X, axis=1)
                about = _Set(
                    depth, slopes, ends, weights, finite_pinv(slopes.T), X, 0.0
                )
                return self._with_radius(about)
        return None

    def _with_radius(self, about: _Set) -> _Set | None:
        eye, most, rest = np.eye(self.p), np.zeros(self.p), 0.0
        for way in (eye, -eye):
            found, left = self._sum_of_planes(about, way)
            most = np.maximum(most, found)
            rest = max(rest, float(np.max(left)))
        rest *= np.sqrt(self.p)
        if not (rest <= 0.5 and np.all(np.isfinite(most))):
            return None
        radius = float(np.linalg.norm(most)) / (1.0 - rest)
        return about._replace(radius=radius)

    @staticmethod
    def _sum_of_planes(about: _Set, w: Array) -> tuple[Array, Array]:
        """What the planes say of each of the rows ``w`` times ``x``, and the
        length of what they leave of the row."""
        by = _times_rows(about.inverse, w)
        most = np.max(-by / about.weights, axis=-1)
        by = by + about.weights * np.maximum(most, 0.0)[:, None]
        left = w - _times_rows(about.slopes.T, by)
        return np.sum(by * about.ends, axis=-1), np.sqrt(
            np.sum(left * left, axis=-1)
        )

    def _most(self, about: _Set, w: Array) -> Array:
        """No member has more than this of each of the rows ``w`` times
        ``x``."""
        most, left = self._sum_of_planes(about, w)
        return most + left * about.radius

    def _beyond(
        self,
        about: _Set,
        V: Array,
        X: Array,
        X_in: Array,
        value: Array,
        slope: Array,
    ) -> tuple[Array, Array]:
        """Theorem 2: how far beyond the member ``X_in[k]`` in the direction
        ``V[k]`` any other can be, from the look at the place ``X[k]``; and
        the multiplier it is said with, the one that leaves least."""
        by = -np.sum(slope * V, axis=-1) / np.sum(V * V, axis=-1)
        rest = slope + by[:, None] * V
        gap = value + about.depth + self._most(about, rest)
        gap = gap - np.sum(rest * X, axis=-1)
        gap = gap / by + np.sum(V * (X - X_in), axis=-1)
        gap = np.where(by > 0, np.maximum(gap, 0.0), np.inf)
        return np.where(np.isnan(gap), np.inf, gap), by

    def furthest(self, depth: float, V: Array) -> _Ends | None:
        """The greatest of ``V[k] . x`` over the members at most ``depth``
        below the top, for each ``k``."""
        return self._climb(
            depth, lambda X: np.sum(V * X, axis=-1), lambda X: V
        )

    def furthest_places(
        self, depth: float, V: Array
    ) -> tuple[_Ends, Array] | None:
        """``furthest``, and a member at each end."""
        about = self.within(depth)
        if about is None:
            return None
        with np.errstate(all="ignore"):
            size = np.sqrt(np.sum(V * V, axis=-1))
            ends, X = self._steps(
                about,
                np.sqrt(2.0 * depth) * V / size[:, None],
                np.zeros(len(V)),
                lambda X: np.sum(V * X, axis=-1),
                lambda X: V,
                None,
                self.look,
            )
            value = self.look(X, False)[0]
            back = np.minimum(1.0, depth / np.maximum(-value, 1e-300))
        return ends, X * back[:, None]

    def furthest_time(
        self, depth: float, V: Array, over: Array, way: float
    ) -> _Ends | None:
        """The same of ``way`` times the time ``Y = (over - V . x) / b``,
        ``way`` 1 or -1."""
        least = self._least_b(depth)
        if least is None:
            return None

        def value(X: Array) -> Array:
            return (
                way
                * (over - np.sum(V * X, axis=-1))
                / (self.b + np.sum(X * self.in_b, axis=-1))
            )

        def rows(X: Array) -> Array:
            # (over the least ``b``: what Theorem 2 says along these is then
            # what Theorem 3 does of the time, in the time's own unit)
            return (-way * V - value(X)[:, None] * self.in_b) / least

        return self._climb(depth, value, rows)

    def _least_b(self, depth: float) -> float | None:
        """``b`` is above this at every member."""
        if not self.in_b.any():
            return self.b
        if depth not in self._least:
            # (to a part of what is left of ``b``, which can be next to 0)
            found = self._climb(
                depth,
                lambda X: -np.sum(X * self.in_b, axis=-1),
                lambda X: np.repeat(-self.in_b[None, :], len(X), axis=0),
                lambda best: 1e8 * (self.b - best),
            )
            least = np.nan
            if found is not None:
                least = self.b - float((found.value + found.beyond)[0])
            self._least[depth] = least
        least = self._least[depth]
        return least if least > 0 else None

    def _climb(
        self,
        depth: float,
        value_of: Callable[[Array], Array],
        rows_of: Callable[[Array], Array],
        size_of: Callable[[Array], Array] | None = None,
    ) -> _Ends | None:
        """The steps to the end of the members in the direction of
        ``rows_of(X)``, the rows that ``value_of`` rises along there, and
        what Theorem 2 or 3 says of the end from where they are. How near is
        near enough goes by the distance from the estimate, or ``size_of`` the
        values where that is less."""
        about = self.within(depth)
        if about is None:
            return None
        with np.errstate(all="ignore"):
            V = rows_of(np.zeros((1, self.p)))
            top = value_of(np.zeros(V.shape))
            size = np.sqrt(np.sum(V * V, axis=-1))
            size = np.where(size > 0, size, 1.0)
            X = np.sqrt(2.0 * depth) * V / size[:, None]
            of = value_of, rows_of, size_of
            near = self.near_top()
            if near is None:
                return self._steps(about, X, top, *of, self.look)[0]
            # The sums only lead to a place: what is said of the end is from a
            # look at every row there, and from more steps where it is not near
            led, there = self._steps(about, X, top, *of, near.look)
            good = np.isfinite(led.value) & np.all(np.isfinite(there), axis=1)
            X = np.where(good[:, None], there, X)
            return self._steps(about, X, top, *of, self.look, False)[0]

    def _steps(
        self,
        about: _Set,
        X: Array,
        top: Array,
        value_of: Callable[[Array], Array],
        rows_of: Callable[[Array], Array],
        size_of: Callable[[Array], Array] | None,
        look: Callable[..., tuple[Array, Array, Array]],
        bends: bool = True,
    ) -> tuple[_Ends, Array]:
        """The ends, and the places that they were found from."""
        depth, K = about.depth, len(X)
        best, beyond = top.copy(), np.full(K, np.inf)
        # (from a place that was led to, a step is mostly not needed)
        value, slope, H = look(X, bends)
        share, last = np.ones(K), np.full(K, np.inf)
        move = np.zeros_like(X)
        # The place the last step was taken from, where it is still in doubt
        eye = np.broadcast_to(np.eye(self.p), H.shape)
        here = (np.zeros_like(X), np.zeros(K), np.zeros_like(X), eye)
        rounded = np.zeros(K)
        # What a value can lose by rounding, over its distance
        rounding = 1e-12 + self.rounding / depth
        going = np.ones(K, dtype=bool)

        def inside(X: Array, value: Array) -> Array:
            # (a place within the region on the way back to the top)
            back = np.minimum(1.0, depth / np.maximum(-value, 1e-300))
            return X * back[:, None]

        def pick(which: Array, new: Any, old: Any) -> Any:
            shape = which.reshape((K,) + (1,) * (new.ndim - 1))
            return np.where(shape, new, old)

        for _ in range(_LOOKS):
            X_in = inside(X, value)
            reached = value_of(X_in)
            slack = rounding * np.abs(best - top)
            better = np.isfinite(value) & (reached >= best - slack)
            # A step that gained nothing is taken back, and a shorter one made
            X, value, slope, H = (
                pick(better, new, old)
                for new, old in zip((X, value, slope, H), here)
            )
            share = np.where(better, np.minimum(1.0, 3 * share), share * 0.3)
            X_in = pick(better, X_in, inside(X, value))
            best = np.where(better & going, np.maximum(best, reached), best)
            V = rows_of(X_in)
            gap, by = self._beyond(about, V, X, X_in, value, slope)
            fair = better & going
            stalled = fair & (gap > 0.5 * last)
            closer = fair & (gap < beyond)
            beyond = np.where(closer, gap, beyond)
            rounded = np.where(closer, self.rounding / by, rounded)
            last = np.where(fair, gap, last)
            way = np.abs(best - top)
            if size_of is not None:
                way = np.minimum(way, size_of(best))
            going = going & ~(beyond <= _NEAR * way)
            going = going & ~(stalled & (beyond <= 0.01 * _SURE * way))
            if not going.any():
                break
            # A place outside is first brought in: from inside, the step gains
            short = (~better) & (value < -depth * (1 + 1e-9))
            if short.any():
                X = pick(short, X_in, X)
                at = np.flatnonzero(short)
                value[at], slope[at], H[at] = look(X[at])
                share = np.where(short, 1.0, share)
            on = np.flatnonzero(going)
            lack = on[np.isnan(H[on, 0, 0])]
            if len(lack):
                H[lack] = look(X[lack])[2]
            by_H = self._solve(H[on], np.stack([slope[on], V[on]], axis=-1))
            up, side = by_H[..., 0], by_H[..., 1]
            left = 2.0 * (value[on] + depth) + np.sum(slope[on] * up, axis=-1)
            least = np.maximum(left, 0.0) / np.sum(V[on] * side, axis=-1)
            move[on] = up + np.sqrt(least)[:, None] * side
            here = (X.copy(), value.copy(), slope.copy(), H.copy())
            X = X.copy()
            X[on] += share[on][:, None] * move[on]
            value, slope, H = value.copy(), slope.copy(), H.copy()
            value[on], slope[on], H[on] = look(X[on])
        return _Ends(best, beyond + rounded, top), X

    @staticmethod
    def _solve(H: Array, right: Array) -> Array:
        try:
            return np.linalg.solve(H, right)
        except LinAlgError:
            out = np.full(right.shape, np.nan)
            for i, each in enumerate(H):
                try:
                    out[i] = np.linalg.solve(each, right[i])
                except LinAlgError:
                    pass
            return out


class _NearTop:
    """The log-likelihood of a :class:`Region` without covariates near its
    top, by the powers of how far the standard values are from those at the
    top: once their numbers are summed over the units, a look costs the same
    however many there are."""

    def __init__(self, region: Region) -> None:
        self.region, n, z = region, region.n, region.base
        cuts, kinds = region.cuts, range(3)
        # A standard value moves by ``u v + s``: ``u`` its time about their
        # middle, over their spread, by what each says of the likelihood
        bends = [
            of(z[cuts[i] : cuts[i + 1]])[2]
            for i, of in enumerate(region.law[:3])
        ]
        weight = n * np.concatenate(bends)
        weight = weight / np.sum(weight)
        times = region.rows[:, 0]
        middle = float(weight @ times)
        spread = float(np.sqrt(weight @ (times - middle) ** 2))
        turn = region._back(region.back)
        self.to_place = np.stack(
            [spread * turn[0], turn[1] + middle * turn[0]]
        )
        # ``sums[k, j]``: of ``u^k`` times the number of the power ``j + 1``
        sums = np.zeros((_POWERS + 1, _POWERS))
        for i in kinds:
            for start in range(cuts[i], cuts[i + 1], _BLOCK):
                at = slice(start, min(start + _BLOCK, cuts[i + 1]))
                u = (times[at] - middle) / spread
                by = np.zeros((len(u), _POWERS))
                for j, each in enumerate(region.law.series[i](z[at])):
                    by[:, j] = n[at] * each / (j + 1)
                sums += self._table(u).T @ by
        # ``numbers[k, m]``: of ``v^k s^m``
        self.numbers = np.zeros((_POWERS + 1, _POWERS + 1))
        for j in range(1, _POWERS + 1):
            for k in range(j + 1):
                self.numbers[k, j - k] = comb(j, k) * sums[k, j - 1]

    @staticmethod
    def _table(v: Array, slopes: int = 0) -> Array:
        """The powers of ``v``, or their first or second ``slopes``."""
        out = np.vander(v, _POWERS + 1, increasing=True)
        for _ in range(slopes):
            out = np.column_stack(
                [np.zeros(len(v)), out[:, :-1] * np.arange(1, _POWERS + 1)]
            )
        return out

    def look(self, X: Array, bends: bool = True) -> tuple[Array, Array, Array]:
        """What :meth:`Region.look` gives, from the sums."""
        region, turn = self.region, self.to_place
        v, s = _times_rows(turn, X).T
        in_v = [
            _times_rows(self.numbers.T, self._table(v, k)) for k in range(3)
        ]
        in_s = [self._table(s, k) for k in range(3)]

        def of(k: int, m: int) -> Array:
            """The ``k``-th slope in ``v`` of the ``m``-th in ``s``."""
            out: Array = np.sum(in_v[k] * in_s[m], axis=-1)
            return out

        value, slope = of(0, 0), np.stack([of(1, 0), of(0, 1)], axis=-1)
        slope = _times_rows(turn.T, slope)
        second = np.full((len(X), 2, 2), np.nan)
        if bends:
            both = of(1, 1)
            flat = np.stack([of(2, 0), both, both, of(0, 2)], axis=-1)
            second = np.stack(
                [-turn.T @ each.reshape(2, 2) @ turn for each in flat]
            )
        # (the log of b, of the failures at known times, as it is)
        more = np.sum(X * region.in_b, axis=-1)
        b = region.b + more
        out = ~(b > 0)
        b, more = np.where(out, 1.0, b), np.where(out, 0.0, more)
        value = value + region.failed * np.log1p(more / region.b)
        slope = slope + (region.failed / b)[:, None] * region.in_b
        if bends:
            square = np.outer(region.in_b, region.in_b)
            second = second + (region.failed / b**2)[:, None, None] * square
        lost = out | ~np.isfinite(value)
        return np.where(lost, -np.inf, value), slope, second


# -- the models ---------------------------------------------------------------


class _Parameter(NamedTuple):
    """How a parameter is read from ``(b, a, g)``: ``b`` itself, one over it
    (``"scale"``), or ``-row . (a, g) / b`` (``"time"``); or, where ``row``
    stands alone (``"rate"``), ``row . (a, g)``. The last two are the log of
    the parameter where ``logged``. ``row . (a, g)`` are the log odds of the
    parameter where it is a ``"share"``."""

    kind: str
    row: Array | None = None
    logged: bool = False


class Direct(NamedTuple):
    """A fitted model's region, and how its bounds are read from it."""

    region: Region
    #: Whether the law is that of the log of the time
    logged: bool
    #: The multipliers of ``(a, g)`` at rows of covariates, and what is added
    #: to the time's scale there
    rows_at: Callable[[Array], tuple[Array, Array]]
    parameters: dict[str, _Parameter]
    #: How far the fit is below the top
    below_top: float

    def _depth(self, crit: float) -> float:
        return 0.5 * crit + self.below_top

    def _rows(self, Z: Array) -> tuple[Array, Array]:
        """``rows_at``, quietly: a stress with no log has no bound here."""
        with np.errstate(all="ignore"):
            return self.rows_at(Z)

    def _middled(self, b: Array, rows: Array) -> Array:
        """Multipliers of ``(b, a, g)`` as those with the ``a`` of the
        middle."""
        region = self.region
        out = np.column_stack([b, rows])
        out[:, 0] -= rows[:, 0] * region.y_mid
        out[:, 2:] -= rows[:, :1] * region.Z_mid
        return out

    def _straight(
        self, b: Array, rows: Array, crit: float, want: tuple[bool, bool]
    ) -> tuple[Array, Array] | None:
        """The least and the greatest of ``b[k] b + rows[k] . (a, g)``."""
        V, at = self.region.along(self._middled(b, rows))
        ends = []
        for way, asked in zip((-1.0, 1.0), want):
            if not asked:
                ends.append(np.full(len(b), np.nan))
                continue
            found = self.region.furthest(self._depth(crit), way * V)
            if found is None:
                return None
            ends.append(at + way * _shown(found))
        return ends[0], ends[1]

    def _times(
        self, over: Array, rows: Array, crit: float, want: tuple[bool, bool]
    ) -> tuple[Array, Array] | None:
        """The least and the greatest of ``(over[k] - rows[k] . (a, g)) /
        b``."""
        region = self.region
        middle = rows[:, 0] * region.y_mid
        plain = np.column_stack([np.zeros(len(rows)), rows])
        plain[:, 2:] -= rows[:, :1] * region.Z_mid
        V, at = region.along(plain)
        ends = []
        for way, asked in zip((-1.0, 1.0), want):
            if not asked:
                ends.append(np.full(len(rows), np.nan))
                continue
            found = region.furthest_time(self._depth(crit), V, over - at, way)
            if found is None:
                return None
            ends.append(middle + way * _shown(found))
        return ends[0], ends[1]

    def band(
        self,
        t: Array,
        Z: Array,
        on: str,
        crit: float,
        want: tuple[bool, bool],
    ) -> tuple[Array, Array] | None:
        """The least and the greatest ``on`` (``"sf"``, ``"ff"`` or ``"Hf"``)
        at each time ``t[k]`` and row ``Z[k]``: ``nan`` where one was not
        shown."""
        t = np.asarray(t, dtype=float)
        # Where it is the same for every member
        start = t <= 0 if self.logged else np.isneginf(t)
        settled, inside = start | np.isposinf(t), np.isfinite(t) & ~start
        law = self.region.law
        lower, upper = np.full(len(t), np.nan), np.full(len(t), np.nan)
        falling = on == "sf"
        first = {"sf": 1.0, "ff": 0.0, "Hf": 0.0}[on]
        last = {"sf": 0.0, "ff": 1.0, "Hf": np.inf}[on]
        for out, asked in zip((lower, upper), want):
            if asked:
                out[settled] = np.where(start[settled], first, last)
        if inside.any():
            y = np.log(t[inside]) if self.logged else t[inside]
            rows, add = self._rows(Z[inside])
            found = self._straight(
                y - add, rows, crit, want[::-1] if falling else want
            )
            if found is None:
                return None
            for out, z in zip((lower, upper), found[:: -1 if falling else 1]):
                with np.errstate(all="ignore"):
                    if on == "ff":
                        out[inside] = np.exp(law.below(z)[0])
                    else:
                        log = law.above(z)[0]
                        out[inside] = np.exp(log) if falling else 0.0 - log
        return lower, upper

    def quantiles(
        self, p: Array, Z: Array, crit: float, want: tuple[bool, bool]
    ) -> tuple[Array, Array] | None:
        """The least and the greatest time by which the share ``p[k]`` has
        failed at the row ``Z[k]``."""
        rows, add = self._rows(Z)
        over = self.region.law.at_share(np.asarray(p, dtype=float))
        found = self._times(over, rows, crit, want)
        if found is None:
            return None
        with np.errstate(over="ignore"):
            ends = [add + end for end in found]
            if self.logged:
                # (one past the largest double is left to the searches)
                ends = [np.exp(end) for end in ends]
                ends = [np.where(end == np.inf, np.nan, end) for end in ends]
        return ends[0], ends[1]

    def parameter(
        self, name: str, crit: float, want: tuple[bool, bool]
    ) -> tuple[float, float] | None:
        """The least and the greatest value of the parameter ``name``."""
        how = self.parameters.get(name)
        if how is None:
            return None
        none = np.zeros((1, self.region.full - 1))
        if how.kind == "time":
            assert how.row is not None
            found = self._times(np.zeros(1), how.row[None, :], crit, want)
        elif how.kind in ("rate", "share"):
            assert how.row is not None
            found = self._straight(np.zeros(1), how.row[None], crit, want)
            if found is not None and how.kind == "share":
                found = expit(found[0]), expit(found[1])
        else:
            turned = how.kind == "scale"
            found = self._straight(
                np.ones(1), none, crit, want[::-1] if turned else want
            )
            if found is not None and turned:
                with np.errstate(divide="ignore"):
                    found = 1.0 / found[1], 1.0 / found[0]
        if found is None:
            return None
        low, high = (float(end[0]) for end in found)
        if how.logged:
            with np.errstate(over="ignore"):
                low, high = float(np.exp(low)), float(np.exp(high))
            # (an end past the largest double: the searches say so)
            high = np.nan if high == np.inf else high
        return low, high


def _shown(found: _Ends) -> Array:
    """The ends that were shown to be no further than :data:`_SURE` off, over
    their distance from the estimate; ``nan`` for the others."""
    way = np.abs(found.value - found.at_top)
    sure = np.isfinite(found.value) & (found.beyond <= _SURE * way)
    out: Array = np.where(sure, found.value, np.nan)
    return out


#: The law and whether it is that of the log, by the family's class
_LAWS = {
    "Weibull_": (_SEV, True),
    "Gumbel_": (_SEV, False),
    "GumbelLEV_": (_LEV, False),
    "Normal_": (_NORMAL, False),
    "LogNormal_": (_NORMAL, True),
    "Logistic_": (_LOGISTIC, False),
    "LogLogistic_": (_LOGISTIC, True),
}
#: Weibulls of one shape: it, and what is taken from the log of the time for
#: the law's own parameter to be the scale
_ONE_SHAPE = {
    "Exponential_": (1.0, 0.0),
    "Rayleigh_": (2.0, 0.5 * np.log(2.0)),
}


def _law_of(family: str) -> tuple[_Law, bool]:
    return _LAWS["Weibull_" if family in _ONE_SHAPE else family]


def _unit(k: int, size: int, value: float = 1.0) -> Array:
    out = np.zeros(size)
    out[k] = value
    return out


def _space(
    size: int, held: list[tuple[_Parameter, float]], b: float | None
) -> _Space:
    """The members with the parameters ``held``, each at its value, and with
    this ``b``, or any where it is ``None``. Each ``row`` has one number, 1 or
    -1: a parameter that is a time gives that unknown as a multiple of ``b``,
    one that is a rate gives it."""
    start, turn = np.zeros(size), np.eye(size)
    free = np.ones(size, dtype=bool)
    for how, value in held:
        if how.row is None:
            b = value if how.kind == "shape" else 1.0 / value
            continue
        if how.logged:
            value = float(np.log(value))
        j = 1 + int(np.flatnonzero(how.row)[0])
        free[j] = False
        if how.kind == "time":
            turn[j, 0] = -value * how.row[j - 1]
        else:
            start[j] = value * how.row[j - 1]
    if b is not None:
        free[0] = False
        start = start + b * turn[:, 0]
    return _Space(start, turn[:, free], np.flatnonzero(free))


def _region(
    law: _Law,
    logged: bool,
    data: Any,
    rows_at: Callable[[Array], tuple[Array, Array]],
    shares: Shares | None = None,
    space: _Space | None = None,
) -> Region | None:
    """The region of ``data`` (a ``SurpyvalData``), ``None`` where the page
    says nothing of it: units that are only known to have come late or not at
    all, whose shape can go to 0, or a window on the times."""
    if data.x_tl.size or data.x_tr.size:
        return None

    columns = (
        np.shape(data.Z)[1] if getattr(data, "Z", None) is not None else 0
    )

    def units(x: Any, Z: Any, n: Any) -> tuple[Units, Array]:
        x = np.asarray(x, dtype=float)
        Z = np.zeros((len(x), 0)) if Z is None else np.asarray(Z, dtype=float)
        rows, add = rows_at(Z.reshape(len(x), columns))
        y = np.log(x) if logged else x
        return Units(y - add, rows[:, 1:], np.asarray(n, dtype=float)), x

    with np.errstate(all="ignore"):
        known, x = units(data.x_o, getattr(data, "Z_o", None), data.n_o)
        if logged and np.any(x <= 0):
            return None
        above, x = units(data.x_r, getattr(data, "Z_r", None), data.n_r)
        # (a unit still running at the start says nothing)
        begun = x > 0 if logged else x > -np.inf
        above = Units(*(v[begun] for v in above))
        below, _ = units(data.x_l, getattr(data, "Z_l", None), data.n_l)
        low = np.asarray(data.x_il, dtype=float)
        high = np.asarray(data.x_ir, dtype=float)
        between, _ = units(low, getattr(data, "Z_i", None), data.n_i)
        width = high - low
        if logged:
            close = high < 1.5 * low
            width = np.where(close, np.log1p(width / low), np.log(high / low))
    kinds = (known, above, below, between)
    if not len(known.y) + len(between.y) and (
        space is None or 0 in space.free
    ):
        return None
    finite = all(
        np.all(np.isfinite(v)) for each in kinds for v in each
    ) and np.all(np.isfinite(width))
    counted = all(np.all(each.n > 0) for each in kinds)
    if not (finite and counted and np.all(width > 0)):
        return None
    return Region(law, *kinds, width, shares, space)


def _direct(
    dist: Any,
    data: Any,
    params: Array,
    neg_ll: Callable[[Array], float],
    rows_at: Callable[[Array], tuple[Array, Array]],
    parameters: dict[str, _Parameter],
    theta_of: Callable[[Array], Array],
    params_of: Callable[[Array], Array],
    shares: Shares | None = None,
    space: _Space | None = None,
) -> Direct | None:
    """The bounds of a fit at ``params``, ``theta_of`` them ``(b, a, g)``;
    ``None`` where it is not at the top, or where ``neg_ll``, the model's own
    likelihood, is not the page's."""
    law, logged = _law_of(family_of(dist))
    region = _region(law, logged, data, rows_at, shares, space)
    if region is None:
        return None
    with np.errstate(all="ignore"):
        theta = theta_of(params)
        if not (np.all(np.isfinite(theta)) and region.settle(theta)):
            return None
        # What the page says is of its own likelihood: the model's is asked
        # at the fit and at one place beside it
        x = region.x_of(theta)
        beside = np.full(region.p, 1.0 / np.sqrt(region.p))
        value, _, _ = region.look(np.stack([x, beside]))
        own = [
            float(neg_ll(at))
            for at in (params, params_of(region.theta_of(beside)))
        ]
        size = max(abs(own[0]), float(np.sum(region.n)), 1.0)
        apart = abs((own[0] - own[1]) - (value[1] - value[0]))
    below_top = float(-value[0])
    if not (apart <= 1e-8 * size and below_top <= PROVEN_WITHIN):
        return None
    return Direct(region, logged, rows_at, parameters, max(below_top, 0.0))


def is_in_one_piece(model: Any) -> bool:
    """Whether the members of a fitted ``Parametric`` model's family that a
    likelihood-ratio test keeps are all in one piece at every level (Theorem 1
    of the page), however their ends are found."""
    data = model.surv_data
    changed = model.offset or model.lfp or model.zi
    changed = changed or getattr(model, "hr", 1.0) != 1
    return not (
        family_of(model.dist) not in _LAWS
        or model.method != "MLE"
        or changed
        or model._user_fixed_idx()
        or data.x_tl.size
        or data.x_tr.size
    )


def for_model(model: Any, neg_ll: Callable[[Array], float]) -> Any:
    """The bounds of a fitted ``Parametric`` model (a :class:`Direct`, or for
    one with an offset ``_offset_bounds.OffsetBounds`` and for a Weibull on
    truncated data ``_truncated_bounds.TruncatedBounds``, asked alike), or
    ``None`` where they are the searches'. ``neg_ll`` is its negative
    log-likelihood.

    Examples
    --------
    >>> from surpyval import Weibull
    >>> from surpyval.univariate._direct_lr import for_model
    >>> model = Weibull.fit([3, 4, 5, 6, 8, 9], c=[0, 0, 0, 0, 0, 1])
    >>> found = for_model(model, model._lr_searches()._lr_full_neg_ll)
    >>> low, high = found.parameter("beta", 3.841458820694124, (True, True))
    >>> round(low, 4), round(high, 4)
    (1.0757, 4.7687)
    """
    if family_of(model.dist) not in _LAWS or model.method != "MLE":
        return None
    if model.offset:
        from surpyval.univariate.parametric.fitters._offset_bounds import (
            offset_bounds,
        )

        return offset_bounds(model)
    changed = model.lfp or model.zi
    if changed or getattr(model, "hr", 1.0) != 1 or model._user_fixed_idx():
        return None
    if model.surv_data.x_tl.size or model.surv_data.x_tr.size:
        from surpyval.univariate.parametric.fitters._truncated_bounds import (
            truncated_bounds,
        )

        return truncated_bounds(model, neg_ll)
    shape = family_of(model.dist) in ("Weibull_", "LogLogistic_")

    def theta_of(params: Array) -> Array:
        b = params[1] if shape else 1.0 / params[1]
        return np.array([b, -b * (np.log(params[0]) if shape else params[0])])

    def params_of(theta: Array) -> Array:
        b, at = theta[0], -theta[1] / theta[0]
        return np.array([np.exp(at) if shape else at, b if shape else 1.0 / b])

    names = list(model.dist.parameter_names)
    return _direct(
        model.dist,
        model.surv_data,
        np.asarray(model.params, dtype=float),
        neg_ll,
        lambda Z: (np.ones((len(Z), 1)), np.zeros(len(Z))),
        {
            names[0]: _Parameter("time", np.ones(1), shape),
            names[1]: _Parameter("shape" if shape else "scale"),
        },
        theta_of,
        params_of,
    )


class _Regression(NamedTuple):
    """What the bounds of a fitted regression are read from: the ``model``,
    its law's ``family``, its search's ``params``, the names of those
    ``held``, and the places of the others beside the law's own (``kept``,
    with the held ones that have a part in the likelihood)."""

    model: Any
    family: str
    params: Array
    held: set[str]
    kept: list[int]

    @property
    def names(self) -> list[str]:
        return list(self.model.parameter_names)

    @property
    def one_shape(self) -> tuple[float | None, float]:
        return _ONE_SHAPE.get(self.family, (None, 0.0))

    @property
    def by_shape(self) -> bool:
        """Whether the law's second parameter is ``b``, and not one over it."""
        return self.family in ("Weibull_", "LogLogistic_")

    def b_of(self, params: Array) -> float:
        b = self.one_shape[0]
        if b is not None:
            return b
        return float(params[1] if self.by_shape else 1.0 / params[1])

    def written(self, theta: Array) -> Array:
        """The parameters with the ``b`` of ``theta``."""
        out = self.params.copy()
        if self.one_shape[0] is None:
            out[1] = theta[0] if self.by_shape else 1.0 / theta[0]
        return out


class _Lines(NamedTuple):
    """How a regression is linear in ``(b, a, g)``: what ``_direct`` asks."""

    rows_at: Callable[[Array], tuple[Array, Array]]
    #: Those of the location, by name
    parameters: dict[str, _Parameter]
    theta_of: Callable[[Array], Array]
    params_of: Callable[[Array], Array]


def _regression(search: Any) -> _Regression | None:
    """The regression of ``search``, ``None`` for one with a penalty or a law
    that is not of the page."""
    from surpyval.univariate.regression.kinds import ACCELERATED_LIFE

    model, family = search.fitted, family_of(search.dist)
    known = family in _LAWS or family in _ONE_SHAPE
    if not known or getattr(model, "penalty", None) is not None:
        return None
    names, k = list(model.parameter_names), model.k_dist
    params = np.asarray(search.params, dtype=float)
    held = {names[i] for i in search._user_fixed_idx()}
    # (a coefficient held at 0, as one that the data cannot tell is, has no
    # part in anything)
    idle = {names[i] for i in range(k, len(names)) if params[i] == 0} & held
    if model.kind == ACCELERATED_LIFE:
        idle = {model.life_parameter}
    kept = [i for i in range(k, len(names)) if names[i] not in idle]
    return _Regression(model, family, params, held - idle, kept)


def _life_lines(of: _Regression) -> _Lines | None:
    """Those of an accelerated life, ``None`` for a life model that is not
    linear on the law's scale, or is the user's own."""
    model, names = of.model.model.life_model, of.names
    form, less = model._linear_form(), of.one_shape[1]
    if form is None or form.of_log != _law_of(of.family)[1]:
        return None
    if len(of.kept) != len(names) - of.model.k_dist:
        return None
    if not type(model).__module__.startswith("surpyval."):
        return None
    order = [names.index(name) for name in (form.constant,)] + [
        names.index(name) for name, _ in form.terms
    ]
    if sorted(order) != of.kept:
        return None
    signs = form.signs or (1,) * len(order)
    first = form.constant in getattr(model, "log_scale_parameters", ())
    size = len(order)

    def rows_at(Z: Array) -> tuple[Array, Array]:
        columns = [np.ones(len(Z))]
        for j, (sign, (_, how)) in enumerate(zip(signs[1:], form.terms)):
            z = Z[:, j]
            if how != "as it is":
                z = np.log(z) if how == "log" else 1.0 / z
            columns.append(sign * z)
        add = np.full(len(Z), less)
        if form.power:
            add = add + form.power * np.log(Z[:, 0])
        return np.column_stack(columns), add

    def theta_of(params: Array) -> Array:
        u = params[order]
        u[0] = signs[0] * (np.log(u[0]) if first else u[0])
        return np.concatenate([[1.0], -u]) * of.b_of(params)

    def params_of(theta: Array) -> Array:
        out, u = of.written(theta), -theta[1:] / theta[0]
        u[0] *= signs[0]
        out[order] = np.concatenate([[np.exp(u[0]) if first else u[0]], u[1:]])
        return out

    constant = _Parameter("time", _unit(0, size, float(signs[0])), first)
    parameters = {form.constant: constant}
    for j, (name, _) in enumerate(form.terms, 1):
        parameters[name] = _Parameter("time", _unit(j, size))
    return _Lines(rows_at, parameters, theta_of, params_of)


class _Acts(NamedTuple):
    """How covariates act: on the location (``accelerated``), so that ``g`` is
    ``b`` times the coefficients, or on the standard value, ``sign`` times
    them; and the column of each of the coefficients kept."""

    accelerated: bool
    sign: float
    columns: list[int]


def _acts(of: _Regression) -> _Acts | None:
    """How the covariates of a regression act, ``None`` where the standard
    value is not linear in ``(b, a, g)``."""
    from surpyval.univariate.regression.kinds import (
        ACCELERATED_FAILURE_TIME,
        DISTRIBUTIONAL,
        PROPORTIONAL_HAZARD,
        PROPORTIONAL_ODDS,
    )

    model, family = of.model, of.family
    columns = [i - model.k_dist for i in of.kept]
    logged = _law_of(family)[1]
    if model.kind == ACCELERATED_FAILURE_TIME and logged:
        return _Acts(True, 1.0, columns)
    if model.kind == DISTRIBUTIONAL:
        # (covariates on the place alone: b g is then linear in them)
        at, *others = model.model._require_positions()
        link = "log" if of.by_shape or family in _ONE_SHAPE else "identity"
        if model.model.links[0] != link or any(len(v) for v in others):
            return None
        return _Acts(True, 1.0, [int(at[j]) for j in columns])
    if model.kind == PROPORTIONAL_HAZARD and (
        family in ("Weibull_", "Gumbel_") or family in _ONE_SHAPE
    ):
        return _Acts(False, 1.0, columns)
    # (the log odds of failure are b times the age or its log, and less by the
    # covariates' line, which multiplies the odds of survival)
    if model.kind == PROPORTIONAL_ODDS and family in (
        "LogLogistic_",
        "Logistic_",
    ):
        return _Acts(False, -1.0, columns)
    return None


def _covariate_lines(of: _Regression, center: Any) -> _Lines | None:
    """Those of a regression on covariates, whose search has its own at
    ``center``."""
    names, kept, how = of.names, of.kept, _acts(of)
    if how is None:
        return None
    accelerated, sign, columns = how
    if getattr(of.model.model, "phi_bounds", None) is not None:
        limits = of.model._parameter_bounds()[of.model.k_dist :]
        if any(v is not None for pair in limits for v in pair):
            return None
    # (its value is at covariates of 0, and the search's not)
    if names[0] in of.held and center is not None and np.any(center):
        return None
    size, less = 1 + len(kept), of.one_shape[1]
    # (whether the first parameter is the scale of a law of the log, or one
    # over it)
    rate = of.family == "Exponential_"
    scale = of.by_shape or of.family in _ONE_SHAPE

    def rows_at(Z: Array) -> tuple[Array, Array]:
        return (
            np.column_stack([np.ones(len(Z)), Z[:, columns]]),
            np.full(len(Z), less),
        )

    def theta_of(params: Array) -> Array:
        b = of.b_of(params)
        at = np.log(params[0]) if scale else params[0]
        at = -at if rate else at
        g = params[kept] * (b if accelerated else sign)
        return np.concatenate([[b, -b * at], g])

    def params_of(theta: Array) -> Array:
        out, at = of.written(theta), -theta[1] / theta[0]
        at = -at if rate else at
        out[0] = np.exp(at) if scale else at
        out[kept] = theta[2:] / (theta[0] if accelerated else sign)
        return out

    first = _Parameter("time", _unit(0, size, -1.0 if rate else 1.0), scale)
    parameters = {names[0]: first}
    for j, i in enumerate(kept, 1):
        parameters[names[i]] = (
            _Parameter("time", _unit(j, size, -1.0))
            if accelerated
            else _Parameter("rate", _unit(j, size, sign))
        )
    return _Lines(rows_at, parameters, theta_of, params_of)


def for_regression(search: Any) -> Any:
    """The bounds of a fitted regression, or ``None`` where they are the
    searches'. ``search`` is its ``RegressionLikelihoodRatio``, whose
    parameters, centred covariates and likelihood they are of."""
    from surpyval.univariate.regression.kinds import ACCELERATED_LIFE

    if getattr(search.dist, "latency", None) is not None:
        from surpyval.univariate._direct_zeros import zeros_of_regression

        return zeros_of_regression(search)
    of = _regression(search)
    if of is None:
        return None
    if of.model.kind == ACCELERATED_LIFE:
        lines = _life_lines(of)
    else:
        lines = _covariate_lines(of, search.center)
    if lines is None:
        return None
    names, b, parameters = of.names, of.one_shape[0], dict(lines.parameters)
    if b is None:
        parameters[names[1]] = _Parameter("shape" if of.by_shape else "scale")
    held = [(parameters[v], of.params[names.index(v)]) for v in of.held]
    return _direct(
        search.dist,
        search.surv_data,
        of.params,
        search.neg_ll,
        lines.rows_at,
        parameters,
        lines.theta_of,
        lines.params_of,
        space=_space(1 + len(lines.parameters), held, b),
    )


#: Below this critical value a bound is the estimate, but for its rounding
_LEAST_CRIT = 1e-6


def filled(
    make: Callable[[], Direct | None],
    crit: float,
    want: tuple[bool, bool],
    n: int,
    solved: Callable[[Direct], tuple[Array, Array] | None],
) -> tuple[Array, Array, Array]:
    """The two ends of the ``n`` that ``solved`` gives, and which of them are
    left to the searches: those with a side asked for that was not shown.
    ``make`` gives the model's, or ``None``."""
    direct = make() if n and crit > _LEAST_CRIT else None
    found = None if direct is None else solved(direct)
    if found is None:
        nan = np.full(n, np.nan)
        return nan, nan.copy(), np.ones(n, dtype=bool)
    lower, upper = found
    left = (want[0] & np.isnan(lower)) | (want[1] & np.isnan(upper))
    return lower, upper, left
