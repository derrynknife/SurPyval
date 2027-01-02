r"""Proof that a life on a clock with one unknown number in it is fitted at
the maximum: a ceiling on the log-likelihood over every value of that number
and of the life's own parameters.

The models are :mod:`~surpyval.univariate.equivalence` (the number is ``k``,
what one unit of the second clock is worth) and
:mod:`~surpyval.univariate.service_ageing` (the rate of ageing ``b``). With
the number held at ``q`` each reading ``i`` has one age, whose log is
``y_i(q)``, and the rest is a one-sample fit, or a regression, that has one
peak. The number moves the ``y_i`` and a known term, and nothing else.

**One ceiling, at every q.** Write ``z_i = a + c'Z_i + s y_i(q)``, ``s`` the
shape (one over the scale), ``R`` the number of exact failures. Then

.. math::
    L = R \log s + \sum_i n_i \ell_i(z_i) + C(q) ,

``l_i`` the log of a density or of the probability of a range, concave in
``z_i`` (in its two ends together, for a range), and ``C`` known. Take the
best fit at one value ``q0``, with the slopes ``m_i = l_i'(z_i)`` there. Each
``l_i`` lies below its tangent, so at *any* ``q``, ``a``, ``c`` and ``s``

.. math::
    L \le L_0 + \sum_i n_i m_i (z_i - z_{i0}) + R \log(s/s_0) + C(q) - C(q_0)

As the slopes in ``a`` and ``c`` are 0 at the best fit, ``a`` and ``c`` drop
out of the right side. With ``S(q) = -sum n_i m_i y_i(q)``, and ``S(q0) =
R / s0``, it is ``R log s - s S(q)`` and terms without ``s``, whose top is at
``s = R / S(q)``:

.. math::
    \max_{a, c, s} L(q) \le L_0 + R \log \frac{S(q_0)}{S(q)} + C(q) - C(q_0)

wherever ``S(q) > 0``. An Exponential has ``s = 1``, and the middle term is
``S(q0) - S(q)``. A Gamma with exact failures only has its shape
:math:`\alpha` in the place of ``s``: with ``e_i`` the fitted means' shares
(``sum n e = R``), ``S = sum n (e_i - 1) y_i - sum n e_i log e_i`` and the top
over the shape is ``R G(S(q) / R)``, ``G(d) = max (a log a - a -
log Gamma(a) - a d)``.

**Over a range of q at once.** Every ``y_i`` bends one way in ``q``: up in
``b``, and in ``log k``; down in the share ``k / (1 + k)``. So each term of
``S`` is above its tangent or above its chord, whichever way its sign and
its bend go, and ``S`` is above a straight line from ``q0`` to the end of the
range. ``C`` bends down, and is below its tangent. With straight lines in
the place of both the ceiling is a convex function of ``q``, highest at an
end of the range. So two numbers settle a range, whatever its width; and as
the ceiling is short by the square of the width, the ranges shrink in
proportion to their distance from the fit, and some fifty cover them all.

**With no exact failure** (:func:`fit_pairs`) there is no ``R log s``, and one
tangent leaves the shape free to run off. Two do not: the best fits at a
shape a little below the best, and at one a little above, give two lines in
``s``, ``B_1 - s S_1(q)`` and ``B_2 - s S_2(q)``. The likelihood is below both,
and so below where they cross. That is ``B_1 + t (B_2 - B_1)``, ``t = -S_1 /
(S_2 - S_1)``; with straight lines in the place of the ``S`` a ratio of
straight lines, which goes one way along a range, so that its ends settle it
again. (Such rows have no ``C``.)

**Rounding.** The slopes at a fit found by Newton's method are not quite 0.
With what is left of them, ``r``, there are tangents at points next to it
that are exactly level, and they move the ceiling by no more than ``|a r|``
and twice ``r' H^-1 r``, and ``S`` by no more than the largest ``|y|`` times
``sqrt(sum n w) sqrt(r' H^-1 r)``, ``w`` the second derivatives and ``H``
their matrix (moving the tangent's point of row ``i`` by ``x_i' H^-1 r``
changes its slope by ``w_i x_i' H^-1 r``, and these add up to ``r``). All of
it is added, and :data:`_ROUNDING` for the sums.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy import special

from surpyval.utils.linalg import finite_pinv
from surpyval.utils.maximum_proof import (
    PROVEN_WITHIN,
    not_below_rounding,
    prove,
)

_Array = npt.NDArray

#: The rounding allowed for in a sum, in units of its terms' sizes.
_ROUNDING = 64.0 * float(np.finfo(float).eps)

#: How far above the fit's log-likelihood a ceiling may be for its range to
#: be settled: half of what a proof allows.
SLACK = 0.5 * PROVEN_WITHIN

#: The most values of the number at which the life is fitted for one proof.
MOST_NODES = 1200

#: The narrowest interval, in ``z``, whose probability is worked out here.
_NARROW = 1e-6


# -- the laws of z -----------------------------------------------------------
def _smallest(kind: str, z: _Array) -> tuple[_Array, _Array, _Array]:
    w = np.exp(z)
    if kind == "exact":
        return z - w, 1.0 - w, w
    if kind == "right":
        return -w, -w, w
    # log(1 - exp(-w)), and w / (exp(w) - 1), its slope in z
    small = w < 1e-5
    safe = np.where(small, 1.0, np.minimum(w, 700.0))
    value = np.where(
        small, z - w / 2.0 + w * w / 24.0, np.log(-np.expm1(-safe))
    )
    slope = np.where(
        small, 1.0 - w / 2.0 + w * w / 12.0, safe / np.expm1(safe)
    )
    excess = np.where(w < 1e-3, w / 2.0 + w * w / 12.0, slope - 1.0 + w)
    return value, slope, slope * excess


def _logistic(kind: str, z: _Array) -> tuple[_Array, _Array, _Array]:
    if kind == "right":
        value, slope, curve = _logistic("left", -z)
        return value, -slope, curve
    up, down = special.expit(z), special.expit(-z)
    if kind == "exact":
        size = np.abs(z)
        value = -size - 2.0 * np.log1p(np.exp(-size))
        return value, down - up, 2.0 * up * down
    return special.log_expit(z), down, up * down


def _normal(kind: str, z: _Array) -> tuple[_Array, _Array, _Array]:
    if kind == "right":
        value, slope, curve = _normal("left", -z)
        return value, -slope, curve
    log_g = -0.5 * z * z - 0.5 * np.log(2.0 * np.pi)
    if kind == "exact":
        return log_g, -z, np.ones_like(z)
    value = special.log_ndtr(z)
    slope = np.exp(log_g - value)
    far = z < -50.0
    if np.any(far):
        t = -1.0 / np.where(far, z, -50.0)
        slope = np.where(far, t - 2.0 * t**3 + 10.0 * t**5 - z, slope)
    return value, slope, slope * np.maximum(slope + z, 0.0)


def _log_between(law: Callable, low: _Array, high: _Array) -> _Array:
    """The log of the probability of the ranges from ``low`` to ``high``."""
    if law is _smallest:
        w = np.exp(low)
        return -w + np.log(-np.expm1(-w * np.expm1(high - low)))
    if law is _logistic:
        return (
            special.log_expit(high)
            + special.log_expit(-low)
            + np.log(-np.expm1(low - high))
        )
    flip = low + high > 0
    one, two = np.where(flip, -high, low), np.where(flip, -low, high)
    top = special.log_ndtr(two)
    return top + np.log(-np.expm1(special.log_ndtr(one) - top))


#: Each family's law of ``z``, and what its shape is: ``"free"``, ``"one"``
#: or a Gamma's. (With no exact failure a free one is a ``"pair"``.)
LAWS: dict[str, tuple[Callable, str]] = {
    "Weibull": (_smallest, "free"),
    "LogLogistic": (_logistic, "free"),
    "LogNormal": (_normal, "free"),
    "Exponential": (_smallest, "one"),
    "Gamma": (_smallest, "gamma"),
}


# -- the rows ----------------------------------------------------------------
class Rows(NamedTuple):
    """The rows of a fit, as their *points*: every reading whose age counts,
    in the order exact failures, units still running, units failed before
    they were seen, the upper ends of the intervals and their lower ends."""

    law: Callable
    shape: str
    #: Points of each kind (of intervals, how many)
    exact: int
    right: int
    left: int
    interval: int
    #: Each point's count, and its covariates after a 1
    n: _Array
    X: _Array
    #: What the covariates were centred on, and the units they are in
    centre: _Array
    spread: _Array

    @property
    def failures(self) -> float:
        """How many exact failures there are, ``R``."""
        return float(np.sum(self.n[: self.exact]))

    def without_intervals(self) -> tuple[Rows, _Array]:
        """Rows whose log-likelihood is never below that of these, with no
        intervals: a range is less likely than either of the open ranges it
        is inside, so its log probability is at most half of each one's. And
        the points they are of."""
        at = np.arange(self.n.size)
        ends = self.exact + self.right
        seen = at[ends : ends + self.left]
        kept = np.concatenate([at[:ends], at[self.low], seen, at[self.high]])
        n = self.n.copy()
        n[self.low] *= 0.5
        n[self.high] *= 0.5
        fewer = self._replace(
            right=self.right + self.interval,
            left=self.left + self.interval,
            interval=0,
            n=n[kept],
            X=self.X[kept],
        )
        return fewer, kept

    @property
    def low(self) -> slice:
        """The lower ends of the intervals."""
        return slice(self.n.size - self.interval, None)

    @property
    def high(self) -> slice:
        """The upper ends of the intervals."""
        start = self.n.size - 2 * self.interval
        return slice(start, start + self.interval)


def rows_of(
    family: str,
    kinds: dict[str, _Array],
    n: _Array,
    Z: _Array | None = None,
) -> tuple[Rows, _Array, _Array] | None:
    """The :class:`Rows` of a fit of ``family`` to rows of the ``kinds``
    (positions of the ``"exact"``, ``"right"``, ``"left"`` and
    ``"interval"`` ones), with counts ``n`` and covariates ``Z``; which row
    each point is of, and whether it is an interval's lower end. ``None``
    where the ceiling above does not serve: a Gamma with any row that is not
    an exact failure."""
    if family not in LAWS:
        return None
    law, shape = LAWS[family]
    exact, right, left, interval = (
        int(kinds[k].size) for k in ("exact", "right", "left", "interval")
    )
    if shape == "gamma" and right + left + interval:
        return None
    if shape == "free" and not exact:
        shape = "pair"
    row = np.concatenate(
        [kinds[k] for k in ("exact", "right", "left", "interval", "interval")]
    )
    lower = np.zeros(row.size, dtype=bool)
    lower[row.size - interval :] = True
    if Z is None:
        Z = np.empty((np.size(n), 0))
    # (about their means, in units of their spread)
    centre = np.average(Z, axis=0, weights=n)
    spread = np.maximum(np.std(Z, axis=0), 1e-300)
    X = np.column_stack([np.ones(row.size), ((Z - centre) / spread)[row]])
    counts = np.asarray(n, dtype=float)[row]
    rows = Rows(
        law,
        shape,
        exact,
        right,
        left,
        interval,
        counts,
        X,
        centre,
        spread,
    )
    return rows, row, lower


# -- the life at many values of the number, at once --------------------------
class Nodes(NamedTuple):
    """The life fitted at values of the number: a row for each."""

    #: The log-likelihood without ``C``, and what the ceiling's rounding is
    value: _Array
    slack: _Array
    #: The coefficients (the constant first) and the shape
    theta: _Array
    s: _Array
    #: ``-n m`` of each point, so that ``S`` is their sum times ``y``
    pull: _Array
    #: The part of the ceiling without the shape: ``sum n (l - m z)``, and
    #: of a Gamma ``-sum n e log e``
    base: _Array
    #: The rounding of ``S`` per unit of the largest ``|y|``
    loose: _Array
    #: Whether the fit was found
    found: _Array
    #: Minus the second derivative in the shape, the coefficients free
    curve: _Array


def _terms(
    rows: Rows, z: _Array, gone: _Array | None
) -> tuple[_Array, _Array, _Array, _Array]:
    """Of each point: its term of the log-likelihood (an interval's at its
    upper end), slope and minus second derivative; and the intervals'
    minus cross derivatives."""
    value, slope, curve = np.empty((3, *z.shape))
    at = 0
    for kind, size in (
        ("exact", rows.exact),
        ("right", rows.right),
        ("left", rows.left),
    ):
        if size:
            part = slice(at, at + size)
            value[:, part], slope[:, part], curve[:, part] = rows.law(
                kind, z[:, part]
            )
        at += size
    cross = np.zeros((z.shape[0], rows.interval))
    if rows.interval:
        low, high = z[:, rows.low], z[:, rows.high]
        log_p = _log_between(rows.law, low, high)
        parts = []
        for end in (low, high):
            log_g, rho, _ = rows.law("exact", end)
            parts.append((np.exp(log_g - log_p), rho))
        (g1, rho1), (g2, rho2) = parts
        if gone is not None and np.any(gone[:, rows.low]):
            # (a lower end of 0: the row is one found failed)
            out = gone[:, rows.low]
            v, m, w = rows.law("left", high)
            log_p = np.where(out, v, log_p)
            g1, rho1 = np.where(out, 0.0, g1), np.where(out, 0.0, rho1)
            g2 = np.where(out, m, g2)
        value[:, rows.low], value[:, rows.high] = 0.0, log_p
        slope[:, rows.low], slope[:, rows.high] = -g1, g2
        curve[:, rows.low] = g1 * (g1 + rho1)
        curve[:, rows.high] = g2 * (g2 - rho2)
        cross = -g1 * g2
    if gone is not None:
        for each in (value, slope, curve):
            each[gone] = 0.0
    return value, slope, curve, cross


def _log_shape(s: _Array) -> _Array:
    with np.errstate(all="ignore"):
        return np.log(s)


def gamma_top(d: _Array) -> tuple[_Array, _Array]:
    """``G(d)``, the top over ``a > 0`` of ``a log a - a - log Gamma(a) - a
    d``, and ``a`` there: the root of ``log a - psi(a) = d``; infinite where
    ``d`` is not above 0."""
    d = np.asarray(d, dtype=float)
    good = np.where(d > 0, d, 1.0)
    # (Minka's start, and Newton's steps in 1 / a)
    a = (3.0 - good + np.sqrt((good - 3.0) ** 2 + 24.0 * good)) / (12.0 * good)
    for _ in range(12):
        gap = np.log(a) - special.digamma(a) - good
        a = 1.0 / (
            1.0 / a + gap / (a**2 * (1.0 / a - special.polygamma(1, a)))
        )
    # (a log a - a - log Gamma(a), without the loss of digits at a large a)
    large = a > 1e3
    b = np.where(large, a, 1e3)
    series = 0.5 * np.log(b / (2.0 * np.pi)) - 1.0 / (12.0 * b)
    series = series + 1.0 / (360.0 * b**3)
    plain = a * np.log(a) - a - special.gammaln(a)
    top = np.where(large, series, plain) - a * good
    return np.where(d > 0, top, np.inf), np.where(d > 0, a, np.inf)


def _newton(
    rows: Rows, state: tuple, u: _Array, s: _Array, free: bool, XX: _Array
) -> tuple[_Array, _Array, _Array]:
    """Each row's Newton step in the coefficients (and the shape, where it
    is ``free``), the slope there and minus the second derivative."""
    _, _, m, w, cross = state
    size, p = len(m), rows.X.shape[1]
    d = p + 1 if free else p
    n, X, R = rows.n, rows.X, rows.failures
    H, g = np.zeros((size, d, d)), np.zeros((size, d))
    nm, nw = n * m, n * w
    g[:, :p] = nm @ X
    H[:, :p, :p] = (nw @ XX).reshape(size, p, p)
    if rows.interval:
        lo, hi = rows.low, rows.high
        nc = n[lo] * cross
        H[:, :p, :p] += 2.0 * (nc @ XX[lo]).reshape(size, p, p)
    if free:
        g[:, p] = np.sum(nm * u, axis=1) + R / s
        wu = nw * u
        side = wu @ X
        last = np.sum(wu * u, axis=1) + R / s**2
        if rows.interval:
            side = side + (nc * (u[:, lo] + u[:, hi])) @ X[lo]
            last = last + 2.0 * np.sum(nc * u[:, lo] * u[:, hi], axis=1)
        H[:, :p, p] = H[:, p, :p] = side
        H[:, p, p] = last
    unit = np.sqrt(np.maximum(np.einsum("kii->ki", H), 1e-300))
    scaled = H / (unit[:, :, None] * unit[:, None, :])
    scaled = np.where(np.isfinite(scaled), scaled, 0.0)
    # (a direction that nothing curves in is not moved in, and fails the
    # check of the slopes)
    flat = np.einsum("kii->ki", scaled) < 0.5
    scaled += (1e-14 + flat[:, :, None]) * np.eye(d)
    rhs = np.where(np.isfinite(g / unit), g / unit, 0.0)
    try:
        step = np.linalg.solve(scaled, rhs[:, :, None])[:, :, 0] / unit
    except np.linalg.LinAlgError:
        step = (finite_pinv(scaled) @ rhs[:, :, None])[:, :, 0] / unit
    bad = ~np.all(np.isfinite(g), axis=1)
    step[bad] = np.inf
    return step, g, H


def _alone(H: _Array) -> _Array:
    """The last diagonal entry of each ``H`` with the others' share of it
    taken off."""
    rest, side, last = H[:, :-1, :-1], H[:, :-1, -1], H[:, -1, -1]
    try:
        taken = np.linalg.solve(rest, side[:, :, None])[:, :, 0]
    except np.linalg.LinAlgError:
        taken = (finite_pinv(np.nan_to_num(rest)) @ side[:, :, None])[:, :, 0]
    return last - np.sum(taken * side, axis=1)


def fit_nodes(
    rows: Rows,
    y: _Array,
    start: tuple[_Array, _Array] | None = None,
    gone: _Array | None = None,
    held: _Array | None = None,
) -> Nodes:
    """The life fitted by Newton's method at the log ages ``y``, a row for
    each value of the number and a column for each point. ``start`` holds the
    coefficients and the shape to begin from; ``gone`` marks points at an age
    of 0 that count for nothing (units running, lower ends). ``held`` holds
    the shape at a value for each row."""
    size, points = y.shape
    p = rows.X.shape[1]
    n, X, R = rows.n, rows.X, rows.failures
    free = rows.shape in ("free", "pair") and held is None
    if gone is not None:
        y = np.where(gone, 0.0, y)
    here = np.where(gone, 0.0, n) if gone is not None else n[None, :]
    middle = np.sum(here * y, axis=1) / np.sum(
        np.broadcast_to(here, y.shape), axis=1
    )
    u = y - middle[:, None]
    XX = (X[:, :, None] * X[:, None, :]).reshape(points, p * p)

    def look(theta: _Array, s: _Array, at: Any) -> tuple:
        z = theta @ X.T + s[:, None] * u[at]
        terms = _terms(rows, z, None if gone is None else gone[at])
        total = terms[0] @ n + (R * _log_shape(s) if free and R else 0.0)
        return np.where(np.isfinite(total), total, -np.inf), *terms

    every = slice(None)
    spread = np.sqrt(np.sum(here * u * u, axis=1) / np.sum(n))
    s = 1.0 / np.maximum(spread, 1e-300) if free else np.ones(size)
    if held is not None:
        s = np.array(held, dtype=float)
    theta = np.zeros((size, p))
    if not free and held is None:
        theta[:, 0] = -np.max(u, axis=1)
    if start is not None:
        other, other_s = np.array(start[0]), np.array(start[1])
        if not free:
            # (a Gamma's own shape is not a slope of z, which is 1)
            other_s = s
        other[:, 0] += other_s * middle
        better = look(other, other_s, every)[0] > look(theta, s, every)[0]
        theta = np.where(better[:, None], other, theta)
        s = np.where(better, other_s, s)

    promised, curve = np.full(size, np.inf), np.ones(size)
    # Those still on their way: ``on`` are their rows in the whole
    on = np.arange(size)
    state, ahead = look(theta, s, every), np.full(size, np.inf)
    for _ in range(40):
        step, slope, H = _newton(rows, state, u[on], s[on], free, XX)
        here_total = state[0]
        promises = np.einsum("ki,ki->k", step, slope)
        promises = np.where(np.isfinite(promises), np.abs(promises), np.inf)
        promised[on] = promises
        if free:
            with np.errstate(all="ignore"):
                curve[on] = _alone(H)
        done = promises <= 1e-22 * np.maximum(1.0, np.abs(here_total))
        done |= (promises >= 0.25 * ahead) & (promises < 1e-16)
        done |= ~np.isfinite(promises)
        ahead = promises
        go = ~done
        if not go.any():
            break
        on, step, ahead, promises = on[go], step[go], ahead[go], promises[go]
        total = here_total[go]
        scale = np.ones(on.size)
        level = _ROUNDING * np.maximum(1.0, np.abs(total))
        for _ in range(25):
            new = theta[on] + scale[:, None] * step[:, :p]
            new_s = s[on] + scale * step[:, p] if free else s[on]
            with np.errstate(all="ignore"):
                state = look(new, np.where(new_s > 0, new_s, np.nan), on)
            bad = ~(
                ((new_s > 0) | (not free))
                & (state[0] >= total + 1e-4 * scale * promises - level)
            )
            if not bad.any():
                break
            scale = np.where(bad, 0.4 * scale, scale)
        else:
            # (no way up: these stay where they are)
            good = ~bad
            on, new, new_s, ahead = (
                on[good],
                new[good],
                new_s[good],
                ahead[good],
            )
            state = tuple(each[good] for each in state)
            if not on.size:
                break
        theta[on], s[on] = new, new_s

    total, value, m, w, _ = look(theta, s, every)
    nm = n * m
    r = nm @ X
    # (a third of a power of the slopes' scale: a fit that was not found has
    # slopes that no rounding explains)
    found = np.isfinite(total) & (promised < 1e-12)
    z = theta @ X.T + s[:, None] * u
    if rows.interval:
        width = z[:, rows.high] - z[:, rows.low]
        if gone is not None:
            width = np.where(gone[:, rows.low], 1.0, width)
        found &= np.min(width, axis=1) > _NARROW
    left = 4.0 * promised
    sizes = np.abs(nm * z) @ np.ones(points) + np.abs(value) @ n
    slack = (
        _ROUNDING
        * (sizes + (R * np.abs(_log_shape(s)) if free else 0.0) + 1.0)
        + np.sum(np.abs(theta * r), axis=1)
        + left
    )
    loose = np.sqrt((n * w) @ np.ones(points)) * np.sqrt(left)
    loose = loose + _ROUNDING * (np.abs(nm) @ np.ones(points))
    base = np.sum(n * value - nm * z, axis=1)
    if rows.shape == "gamma":
        base = -np.sum(n * np.exp(z) * z, axis=1)
        top, s = gamma_top((np.sum(-nm * u, axis=1) + base) / R)
        # (an error in the base counts as many times as the shape is large)
        slack = slack + s * _ROUNDING * np.sum(np.abs(n * np.exp(z) * z), 1)
        total = R * top
    # The coefficients of y itself
    theta = theta.copy()
    theta[:, 0] -= middle if rows.shape in ("one", "gamma") else s * middle
    return Nodes(total, slack, theta, s, -nm, base, loose, found, curve)


def fit_pairs(
    rows: Rows,
    y: _Array,
    value: float,
    start: tuple[_Array, _Array] | None = None,
    gone: _Array | None = None,
) -> Nodes:
    """:func:`fit_nodes` for rows with no exact failure, each with the
    tangents at two shapes instead of one: below the best and above it, the
    further apart the lower the fit is below ``value``. (``pull``, ``base``
    and ``loose`` then have a second axis for the two.)"""
    nodes = fit_nodes(rows, y, start, gone)
    drop = np.maximum(value - nodes.value, 0.0)
    apart = np.sqrt(
        (0.5 * drop + 0.4 * SLACK) / np.maximum(nodes.curve, 1e-300)
    )
    two = [
        fit_nodes(rows, y, (nodes.theta, nodes.s), gone, held)
        for held in (
            np.maximum(nodes.s - apart, 0.5 * nodes.s),
            np.minimum(nodes.s + apart, 2.0 * nodes.s),
        )
    ]
    return nodes._replace(
        slack=np.maximum(two[0].slack, two[1].slack),
        pull=np.stack([each.pull for each in two], axis=1),
        base=np.stack([each.base for each in two], axis=1),
        loose=np.stack([each.loose for each in two], axis=1),
        found=nodes.found & two[0].found & two[1].found,
    )


def fitted(
    rows: Rows,
    y: _Array,
    value: float,
    start: tuple[_Array, _Array] | None = None,
    gone: _Array | None = None,
) -> Nodes:
    """The nodes that the ceilings of ``rows`` need."""
    if rows.shape == "pair":
        return fit_pairs(rows, y, value, start, gone)
    return fit_nodes(rows, y, start, gone)


def ceilings(
    rows: Rows, nodes: Nodes, S: _Array, move: _Array, size: _Array
) -> _Array:
    """The ceiling of each node where its ``S`` is ``S`` and ``C`` has moved
    by ``move``; ``size`` is the largest ``|y|`` that went into ``S``."""
    R = rows.failures
    S = S - nodes.loose * size
    if rows.shape == "pair":
        top = _crossing(nodes.base, S) + move + nodes.slack
        return np.where(nodes.found & ~np.isnan(top), top, np.inf)
    with np.errstate(all="ignore"):
        if rows.shape == "gamma":
            top = R * gamma_top((S + nodes.base) / R)[0]
        elif rows.shape == "one":
            top = nodes.base - S
        else:
            top = nodes.base + R * np.log(R / S) - R
            top = np.where(S > 0, top, np.inf)
    out = top + move + nodes.slack
    return np.where(nodes.found & np.isfinite(S) & ~np.isnan(out), out, np.inf)


def at_most(rows: Rows, nodes: Nodes, y: _Array, c: _Array) -> _Array:
    """The most that the log-likelihood is at the nodes' own numbers: the
    ceiling of each fit's own tangents, where the fit's value is a floor."""
    S, size = as_it_is(nodes.pull, y)
    return ceilings(rows, nodes, S, c, size)


def _crossing(base: _Array, S: _Array) -> _Array:
    """The most that the lower of ``base - s S`` can be, of each row's two,
    over the shapes ``s`` above 0. The first is of the smaller shape. Where
    it rises and the second falls that is where they cross; it is never above
    the second's value at a shape of 0, nor below the first's."""
    one, two = base[:, 0], base[:, 1]
    with np.errstate(all="ignore"):
        part = np.maximum(-S[:, 0], 0.0) / (
            np.maximum(-S[:, 0], 0.0) + S[:, 1]
        )
        top = np.where(two > one, one + part * (two - one), two)
    return np.where((S[:, 1] > 0) & np.isfinite(S[:, 0]), top, np.inf)


# -- the cover ---------------------------------------------------------------
class Cover(NamedTuple):
    """What :func:`cover` found."""

    #: The highest ceiling over every value of the number, where all of
    #: them are settled; else infinite.
    top: float
    #: The best of the fits it made on the way: the number, the
    #: log-likelihood, the coefficients and the shape.
    best: tuple[float, float, _Array, float]
    #: How many fits that took
    fits: int
    #: The highest ceiling of the ranges that go to an end of the scale, and
    #: of a fit at an end itself
    far: float = np.inf


class Path:
    """How the log ages move with the number; the two models give one each.

    The number is measured on a scale of the path's own, from ``low`` to
    ``high`` (either can be infinite)."""

    rows: Rows
    #: The best value known: the ranges shrink towards it
    best: float = 0.0
    #: The same with no intervals (:meth:`Rows.without_intervals`), for the
    #: far ranges, where the ends of one can come together: a ceiling for it
    #: is one for these. ``None`` where there are none.
    relaxed: Path | None = None

    def ages(self, q: _Array) -> tuple[_Array, _Array | None, _Array]:
        """At each ``q``: the log ages, which of them count for nothing,
        and ``C``."""
        raise NotImplementedError

    def half(self, nodes: Nodes, y: _Array, q: _Array, to: _Array) -> _Array:
        """The highest ceiling between each node's ``q`` and ``to``."""
        raise NotImplementedError

    def to_end(self, nodes: Nodes, y: _Array, q: _Array, up: bool) -> _Array:
        """The highest ceiling from a node to the end of the scale."""
        raise NotImplementedError

    def between(self, one: _Array, two: _Array) -> _Array:
        """Where the range between two nodes is parted."""
        raise NotImplementedError

    def grid(self, theta: _Array, shape: float) -> _Array:
        """Where the life is fitted first, from its coefficients and shape
        at the fit."""
        raise NotImplementedError

    def further(self, q: float, up: bool) -> float | None:
        """A value nearer the end, where the end is not settled from ``q``;
        ``None`` where there is none."""
        raise NotImplementedError


def lowest(
    pull: _Array, at: _Array, tangent: _Array, chord: _Array
) -> tuple[_Array, _Array]:
    """The least that ``S`` can be at the end of a range, from ``at`` the
    log ages at its start and what each moves by there along its ``tangent``
    and its ``chord``, one of them below what it does and the other above;
    and the largest ``|y|`` in it."""
    size = np.max(np.abs(at), axis=1)
    for each in (tangent, chord):
        most = np.max(np.abs(each), axis=1)
        # (a point that goes to an age of 0 and counts for nothing)
        size = size + np.where(np.isfinite(most), most, 0.0)
    if pull.ndim == 3:
        at, tangent, chord = (
            np.asarray(each)[:, None, :] for each in (at, tangent, chord)
        )
        size = size[:, None]
    with np.errstate(all="ignore"):
        least = np.fmin(pull * tangent, pull * chord)
        return np.sum(pull * at + least, axis=-1), size


def as_it_is(pull: _Array, at: _Array) -> tuple[_Array, _Array]:
    """``S`` and the largest ``|y|`` at the log ages ``at``."""
    size = np.max(np.abs(at), axis=1)
    if pull.ndim == 3:
        return np.sum(pull * at[:, None, :], axis=-1), size[:, None]
    return np.sum(pull * at, axis=-1), size


def _joined(parts: list[Nodes]) -> Nodes:
    return Nodes(*(np.concatenate(each) for each in zip(*parts)))


def _picked(nodes: Nodes, which: Any) -> Nodes:
    return Nodes(*(each[which] for each in nodes))


#: The most points times nodes that are worked on at once.
_AT_ONCE = 32_000


def cover(
    path: Path,
    grid: _Array,
    value: float,
    start: tuple[_Array, float] | None = None,
    slack: float = SLACK,
    most: int = MOST_NODES,
    ends: tuple[bool, bool] = (True, True),
) -> Cover:
    """The highest that the log-likelihood can be, over every value of the
    number and of the life's parameters, from fits at the values ``grid`` and
    as many between them as it takes. It stops where a fit is found that is
    better than ``value`` by more than :data:`PROVEN_WITHIN`: there is then
    nothing to prove, and that fit is the ``best``. ``ends`` says whether the
    ranges below and above the grid are covered too."""
    rows = path.rows
    target = value + slack
    chunk = max(1, _AT_ONCE // max(1, rows.n.size))
    q = np.unique(np.asarray(grid, dtype=float))
    fits = 0

    def fit_at(at: _Array, begin: Any) -> tuple[Nodes, _Array, _Array]:
        parts, ys, cs = [], [], []
        for i in range(0, at.size, chunk):
            these = slice(i, i + chunk)
            y, gone, c = path.ages(at[these])
            first = None
            if begin is not None:
                first = (begin[0][these], begin[1][these])
            parts.append(fitted(rows, y, value, first, gone))
            ys.append(y if gone is None else np.where(gone, 0.0, y))
            cs.append(c)
        return _joined(parts), np.concatenate(ys), np.concatenate(cs)

    def best_of(k: int) -> tuple[float, float, _Array, float]:
        value = float(nodes.value[k]) if nodes.found[k] else -np.inf
        return float(q[k]), value, nodes.theta[k], float(nodes.s[k])

    begin = None
    if start is not None:
        begin = (
            np.repeat(np.asarray(start[0])[None, :], q.size, axis=0),
            np.full(q.size, float(start[1])),
        )
    with np.errstate(all="ignore"):
        nodes, y, c = fit_at(q, begin)
        nodes = nodes._replace(value=nodes.value + c)
        fits += q.size
        # Those next to one another round the best that were found: the ranges
        # past them are for the ends' ceilings
        if not nodes.found.any():
            return Cover(
                np.inf, (float(q[0]), -np.inf, nodes.theta[0], 1.0), fits
            )
        middle = int(np.argmax(np.where(nodes.found, nodes.value, -np.inf)))
        lost = np.flatnonzero(~nodes.found)
        low = lost[lost < middle].max(initial=-1) + 1
        high = lost[lost > middle].min(initial=q.size)
        if (low > 0 and not ends[0]) or (high < q.size and not ends[1]):
            return Cover(np.inf, best_of(middle), fits)
        kept = slice(low, high)
        nodes, y, c, q = _picked(nodes, kept), y[kept], c[kept], q[kept]
        beyond = {up: np.inf if ends[up] else -np.inf for up in (False, True)}
        settled = -np.inf
        # Ranges between neighbours still to be settled, by their lower node
        order = np.argsort(q)
        todo = [(int(i), int(j)) for i, j in zip(order, order[1:])]
        while True:
            values = np.where(nodes.found, nodes.value, -np.inf)
            k = int(np.argmax(values))
            best = best_of(k)
            if best[1] > value + PROVEN_WITHIN:
                return Cover(np.inf, best, fits)
            new: list[float] = []
            near: list[int] = []
            for up in (False, True):
                if beyond[up] <= target:
                    continue
                last = int(np.argmax(q) if up else np.argmin(q))
                one = _picked(nodes, [last])
                beyond[up] = float(
                    path.to_end(one, y[[last]], q[[last]], up)[0]
                    + (0.0 if np.isinf(q[last]) else c[last])
                )
                if beyond[up] > target and path.relaxed is not None:
                    beyond[up] = cover(
                        path.relaxed,
                        q[[last]],
                        value,
                        (nodes.theta[last], nodes.s[last]),
                        slack,
                        100,
                        (not up, up),
                    ).top
                if beyond[up] <= target:
                    settled = max(settled, beyond[up])
                    continue
                next_q = path.further(float(q[last]), up)
                if next_q is None:
                    return Cover(np.inf, best, fits)
                new.append(next_q)
                near.append(last)
                todo.append((last, -1) if up else (-1, last))
            pairs = [(i, j) for i, j in todo if i >= 0 and j >= 0]
            again = [(i, j) for i, j in todo if i < 0 or j < 0]
            if pairs:
                lo = np.array([i for i, _ in pairs])
                hi = np.array([j for _, j in pairs])
                mid = path.between(q[lo], q[hi])
                top = np.empty(lo.size)
                for i in range(0, lo.size, chunk):
                    t = slice(i, i + chunk)
                    a = path.half(
                        _picked(nodes, lo[t]), y[lo[t]], q[lo[t]], mid[t]
                    )
                    b = path.half(
                        _picked(nodes, hi[t]), y[hi[t]], q[hi[t]], mid[t]
                    )
                    top[t] = np.maximum(a + c[lo[t]], b + c[hi[t]])
                good = top <= target
                if good.any():
                    settled = max(settled, float(np.max(top[good])))
                for i, j, m in zip(lo[~good], hi[~good], mid[~good]):
                    if not (q[i] < m < q[j]):
                        return Cover(np.inf, best, fits)
                    at = q.size + len(new)
                    new.append(float(m))
                    near.append(int(i))
                    again += [(int(i), at), (at, int(j))]
            if not new:
                far = max(beyond.values())
                at_end = np.isinf(q)
                if at_end.any():
                    own = at_most(rows, nodes, y, c)
                    far = max(far, float(np.max(own[at_end])))
                return Cover(settled, best, fits, far)
            if fits + len(new) > most:
                return Cover(np.inf, best, fits)
            # the ends' new nodes come first among the new
            fresh = iter(range(q.size, q.size + len(new)))
            todo = [
                (i if i >= 0 else next(fresh), j if j >= 0 else next(fresh))
                for i, j in again
            ]
            q_new = np.array(new)
            extra, y_new, c_new = fit_at(
                q_new, (nodes.theta[near], nodes.s[near])
            )
            extra = extra._replace(value=extra.value + c_new)
            if not extra.found.all():
                return Cover(np.inf, best, fits)
            nodes = _joined([nodes, extra])
            q = np.concatenate([q, q_new])
            y, c = np.concatenate([y, y_new]), np.concatenate([c, c_new])
            fits += q_new.size


def evaluate(
    rows: Rows,
    y: _Array,
    theta: _Array,
    s: float,
    gone: _Array | None = None,
) -> tuple[float, float]:
    """The log-likelihood without ``C`` at the log ages ``y`` (one row), the
    coefficients ``theta`` (of the columns of ``rows.X``) and the shape
    ``s``, and the size of its terms."""
    slope = 1.0 if rows.shape == "gamma" else s
    y = np.where(np.isfinite(y), y, 0.0) if gone is not None else y
    z = (rows.X @ theta + slope * y)[None, :]
    if rows.shape == "gamma":
        # (z is the log of the mean life's share)
        z = z + np.log(s)
        terms = s * z[0] - np.exp(z[0]) - special.gammaln(s)
        return float(rows.n @ terms), float(rows.n @ np.abs(terms))
    value = _terms(rows, z, gone)[0][0]
    more = rows.failures * np.log(s) if rows.shape == "free" else 0.0
    return float(rows.n @ value + more), float(
        rows.n @ np.abs(value) + abs(more)
    )


def slopes(rows: Rows, z: _Array, gone: _Array | None = None) -> _Array:
    """The slope of each point's term in its ``z``."""
    return _terms(rows, z, gone)[1]


class Settled(NamedTuple):
    """What the proof of a fit came to."""

    #: The most the fit's log-likelihood can be below the highest there is;
    #: ``None`` where that is not proven
    gap: float | None
    #: Where a higher one was met: the number, and ``z``'s coefficients and
    #: shape
    better: tuple[float, _Array, float] | None
    #: Whether what was met is higher at an end of the scale than anywhere
    #: else looked at
    at_end: bool = False
    #: The best log-likelihood known, that of the fit or of a better one
    value: float = np.inf


#: The most fits of the life that the proof made at each fit takes, and the
#: most points times fits
_MOST_AT_A_FIT = 300


def settle(
    path: Path,
    q: float,
    theta: _Array,
    s: float,
    held: bool = False,
    full: bool = False,
) -> Settled:
    """The proof that the number ``q`` and the life ``theta``, ``s`` (in the
    coordinates of ``path``) are the maximum; with the number ``held``, that
    the life is, at that number. ``full`` takes as many fits as it needs."""
    rows = path.rows
    none = Settled(None, None)
    with np.errstate(all="ignore"):
        y, gone, c = path.ages(np.array([q]))
        if gone is not None:
            y = np.where(gone, 0.0, y)
        own, size = evaluate(rows, y[0], theta, s, gone)
        own += float(c[0])
        slope = 1.0 if rows.shape == "gamma" else s
        here = fit_nodes(rows, y, (theta[None, :], np.array([slope])), gone)
        if not (here.found[0] and np.isfinite(own)):
            return none
        peak = float(here.value[0] + c[0])
        if peak > own + PROVEN_WITHIN:
            higher = (q, here.theta[0], float(here.s[0]))
            return Settled(None, higher, value=peak)
        if rows.shape == "pair":
            # At a shape of 0 every unit has one chance of having failed,
            # whatever its age: the model does not have that. (An interval
            # then has no chance at all.)
            flat = fit_nodes(rows, y, None, gone, np.zeros(1))
            top = float(flat.value[0] + flat.slack[0])
            if not (rows.interval or (flat.found[0] and top < own - 1e-7)):
                return none
        if held:
            # (the ceiling of the fit's own tangents, at the number itself)
            start = (here.theta, here.s if slope != 1.0 else np.ones(1))
            here = fitted(rows, y, peak, start, gone)
            gap = max(float(at_most(rows, here, y, c)[0]) - own, 0.0)
            if gap <= PROVEN_WITHIN:
                return Settled(not_below_rounding(gap, size), None)
            return none
        value = max(own, peak)
        shape = 1.0 if rows.shape == "gamma" else float(here.s[0])
        found = cover(
            path,
            path.grid(here.theta[0], shape),
            value,
            (here.theta[0], shape),
            most=MOST_NODES if full else _MOST_AT_A_FIT,
        )
    at, best = found.best[0], found.best[1]
    if best > value + PROVEN_WITHIN:
        higher = (at, found.best[2], float(found.best[3]))
        return Settled(None, higher, bool(np.isinf(at)), best)
    gap = max(found.top - own, 0.0)
    if gap <= PROVEN_WITHIN and found.far < own:
        return Settled(not_below_rounding(gap, size), None, value=own)
    return none._replace(value=value)


def to_z(
    name: str, own: _Array, beta: _Array, rows: Rows, shift: float
) -> tuple[_Array, float]:
    """``a`` and the coefficients of ``z`` on a path, and its shape, of a
    distribution's parameters ``own`` and the coefficients ``beta``;
    ``shift`` is what the log ages are above the path's."""
    if name in ("Weibull", "LogLogistic"):
        a, s = -own[1] * np.log(own[0]), own[1]
    elif name == "LogNormal":
        a, s = -own[0] / own[1], 1.0 / own[1]
    elif name == "Exponential":
        a, s = np.log(own[0]), 1.0
    else:
        a, s = np.log(own[1]) - np.log(own[0]), own[0]
    slope = 1.0 if name == "Gamma" else s
    c = slope * np.asarray(beta, dtype=float)
    a = a + slope * shift + float(c @ rows.centre)
    return np.concatenate([[a], c * rows.spread]), float(s)


def from_z(
    name: str, theta: _Array, s: float, rows: Rows, shift: float
) -> tuple[_Array, _Array]:
    """The way back from :func:`to_z`."""
    slope = 1.0 if name == "Gamma" else s
    c = theta[1:] / rows.spread
    a = theta[0] - float(c @ rows.centre) - slope * shift
    if name in ("Weibull", "LogLogistic"):
        own = [np.exp(-a / s), s]
    elif name == "LogNormal":
        own = [-a / s, 1.0 / s]
    elif name == "Exponential":
        own = [np.exp(a)]
    else:
        own = [s, np.exp(a) * s]
    return np.array(own, dtype=float), c / slope


class Verdict(NamedTuple):
    """What is proven of a fit."""

    #: What it can be short of the maximum by, or ``None``
    gap: float | None = None
    #: Parameters with a higher log-likelihood (the distribution's, the
    #: number, the coefficients), where some were met
    better: _Array | None = None
    #: The refusal, where the log-likelihood is proven to rise all the way
    #: as the number goes to infinity
    refusal: str | None = None
    #: With a ``refusal``: whether the fit is at an ordinary peak short of
    #: the limit that does better (``better`` is the highest there is)
    at_peak: bool = False


def same_place(one: float, two: float) -> bool:
    """Whether two values of the number are of one peak: to 5%, or both 0.
    (Far out the likelihood is so flat that a search which ran off passes
    the checks of a peak.)"""
    if one == 0 or two == 0:
        return max(one, two) < 1e-5
    return bool(abs(np.log(one / two)) < 0.05)


def concave_verdict(
    fun: Callable[[_Array], tuple[float, _Array]],
    information: Callable[[_Array], _Array],
    at: _Array,
    inside: Callable[[_Array], bool],
    back: Callable[[_Array], _Array],
) -> Verdict:
    """What tangent planes prove of a fit, where the log-likelihood is
    concave in all its coordinates (``utils.maximum_proof.prove``). ``back``
    leads from them to the parameters."""
    with np.errstate(all="ignore"):
        proof = prove(fun, information, at, inside)
        if not proof.holds:
            return Verdict()
        if proof.moved and fun(proof.at)[0] > fun(at)[0] + PROVEN_WITHIN:
            return Verdict(better=back(proof.at))
        if proof.moved:
            rise = max(float(fun(proof.at)[0] - fun(at)[0]), 0.0)
            gap = rise + float(proof.short_by or 0.0)
            return Verdict(gap=gap if gap <= PROVEN_WITHIN else None)
    return Verdict(gap=proof.short_by)


#: Why nothing is said of a life of the user's own.
OTHER_LIFE = (
    "the proofs are about SurPyval's own distributions, and this one is "
    "another class by the same name"
)


class Existence(NamedTuple):
    """Whether a log-likelihood has a highest value in the model."""

    #: ``None`` where it is not known
    exists: bool | None
    #: Why not, or what is missing
    reason: str = ""


#: The argument in a sentence.
WHY_PROVEN = (
    "ceilings on the log-likelihood cover every value of the parameters"
)
#: Why no path is known through some data.
NO_PATH = (
    "late entry, and a Gamma with rows that are not exact failures, are not "
    "covered"
)


def _peak_near(path: Path, at: _Array) -> tuple[float, _Array, float] | None:
    """The best fit among the values ``at`` and, closer and closer, between
    the best one's neighbours."""
    best = None
    for _ in range(14):
        y, gone, c = path.ages(at)
        nodes = fit_nodes(path.rows, y, None, gone)
        values = np.where(nodes.found, nodes.value + c, -np.inf)
        k = int(np.argmax(values))
        if not np.isfinite(values[k]):
            return None
        best = float(at[k]), nodes.theta[k], float(nodes.s[k])
        low, high = at[max(k - 1, 0)], at[min(k + 1, at.size - 1)]
        if np.isinf(best[0]) or not low < high:
            break
        if np.isinf(high):
            high = 2.0 * at[k] + 1.0
        at = np.unique(np.append(np.linspace(low, high, 14), at[k]))
    return best


def peak_inside(path: Path) -> tuple[float, _Array, float] | None:
    """The highest ordinary peak along ``path`` short of infinity, where
    infinity itself does best: a value of the number with a better fit than
    those on either side of it (0, where the model has it, with a better one
    than those above it), and the life there; ``None`` where a close look
    finds none. (A search, not a proof.)"""
    at = np.geomspace(1e-6, 1e8, 281)
    if path.best > 0 and np.isfinite(path.best):
        at = np.unique(np.append(at, path.best))
    if getattr(path, "at_low", False):
        at = np.append(0.0, at)
    values = []
    with np.errstate(all="ignore"):
        for part in np.array_split(at, 8):
            y, gone, c = path.ages(part)
            nodes = fit_nodes(path.rows, y, None, gone)
            values.append(np.where(nodes.found, nodes.value + c, -np.inf))
        value = np.concatenate(values)
        before = np.append(-np.inf, value[:-1])
        after = np.append(value[1:], np.inf)
        clear = 1e-9 * np.maximum(1.0, np.abs(value))
        is_peak = (value > before + clear) & (value > after + clear)
        if not is_peak.any():
            return None
        k = int(np.argmax(np.where(is_peak, value, -np.inf)))
        return _peak_near(path, at[max(k - 1, 0) : k + 2])


def climbed(path: Path) -> tuple[Settled, float] | None:
    """The proof from the best fit the path itself leads to, with no search
    before it, and the number there; ``None`` where the life could be fitted
    at none."""
    at = np.unique(path.grid(np.zeros(path.rows.X.shape[1]), 1.0))
    with np.errstate(all="ignore"):
        for _ in range(8):
            best = _peak_near(path, at)
            if best is None:
                return None
            q, theta, s = best
            if np.isinf(q):
                y, gone, c = path.ages(np.array([q]))
                value = float(fit_nodes(path.rows, y, None, gone).value[0])
                return Settled(None, None, True, value + float(c[0])), q
            path.best = q
            found = settle(path, q, theta, s)
            if found.better is None:
                return found, q
            path.best = found.better[0]
            if np.isinf(path.best):
                return found, path.best
            at = np.unique(path.grid(found.better[1], found.better[2]))
    return None


def as_array(values: Any) -> _Array:
    """``values`` as an array of numbers."""
    return np.asarray(values, dtype=float)
