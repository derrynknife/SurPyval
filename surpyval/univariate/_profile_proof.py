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

from surpyval.utils.maximum_proof import PROVEN_WITHIN, not_below_rounding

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
#: or a Gamma's.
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
    where the ceiling above does not serve: no exact failure (but for an
    Exponential), or a Gamma with any other row."""
    if family not in LAWS:
        return None
    law, shape = LAWS[family]
    exact, right, left, interval = (
        int(kinds[k].size) for k in ("exact", "right", "left", "interval")
    )
    if shape == "gamma" and right + left + interval:
        return None
    if shape == "free" and not exact:
        return None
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


def fit_nodes(
    rows: Rows,
    y: _Array,
    start: tuple[_Array, _Array] | None = None,
    gone: _Array | None = None,
) -> Nodes:
    """The life fitted by Newton's method at the log ages ``y``, a row for
    each value of the number and a column for each point. ``start`` holds the
    coefficients and the shape to begin from; ``gone`` marks points at an age
    of 0 that count for nothing (units running, lower ends)."""
    size, points = y.shape
    p = rows.X.shape[1]
    n, X, R = rows.n, rows.X, rows.failures
    free = rows.shape == "free"
    if gone is not None:
        y = np.where(gone, 0.0, y)
    here = np.where(gone, 0.0, n) if gone is not None else n[None, :]
    middle = np.sum(here * y, axis=1) / np.sum(
        np.broadcast_to(here, y.shape), axis=1
    )
    u = y - middle[:, None]
    XX = (X[:, :, None] * X[:, None, :]).reshape(points, p * p)

    def z_at(theta: _Array, s: _Array) -> _Array:
        return theta @ X.T + s[:, None] * u

    def look(theta: _Array, s: _Array) -> tuple:
        value, m, w, cross = _terms(rows, z_at(theta, s), gone)
        total = value @ n + (R * _log_shape(s) if free else 0.0)
        return np.where(np.isfinite(total), total, -np.inf), value, m, w, cross

    spread = np.sqrt(np.sum(here * u * u, axis=1) / np.sum(n))
    s = 1.0 / np.maximum(spread, 1e-300) if free else np.ones(size)
    theta = np.zeros((size, p))
    if not free:
        theta[:, 0] = -np.max(u, axis=1)
    state = look(theta, s)
    if start is not None:
        other, other_s = np.array(start[0]), np.array(start[1])
        other[:, 0] += other_s * middle
        tried = look(other, other_s)
        better = tried[0] > state[0]
        theta = np.where(better[:, None], other, theta)
        s = np.where(better, other_s, s)
        state = look(theta, s)

    d = p + 1 if free else p
    active = np.ones(size, dtype=bool)
    H, g = np.zeros((size, d, d)), np.zeros((size, d))
    step, left = np.zeros((size, d)), np.full(size, np.inf)
    for turn in range(60):
        total, value, m, w, cross = state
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
        # check of the slopes below)
        flat = np.einsum("kii->ki", scaled) < 0.5
        scaled += (1e-14 + flat[:, :, None]) * np.eye(d)
        rhs = np.where(np.isfinite(g / unit), g / unit, 0.0)
        try:
            step = np.linalg.solve(scaled, rhs[:, :, None])[:, :, 0] / unit
        except np.linalg.LinAlgError:
            step = (np.linalg.pinv(scaled) @ rhs[:, :, None])[:, :, 0] / unit
        promised = np.einsum("ki,ki->k", step, g)
        done = np.abs(promised) <= 1e-26 * np.maximum(1.0, np.abs(total))
        settled = np.abs(promised) >= 0.25 * left
        active &= ~(done | (settled & (np.abs(promised) < 1e-16)))
        left = np.where(active, np.abs(promised), left)
        if not active.any():
            break
        scale = np.where(active, 1.0, 0.0)
        level = _ROUNDING * np.maximum(1.0, np.abs(total))
        for _ in range(40):
            new = theta + scale[:, None] * step[:, :p]
            new_s = s + scale * step[:, p] if free else s
            with np.errstate(all="ignore"):
                tried = look(new, np.where(new_s > 0, new_s, np.nan))
            bad = active & ~(
                (new_s > 0)
                & (tried[0] >= total + 1e-4 * scale * promised - level)
            )
            if not bad.any():
                break
            scale = np.where(bad, 0.4 * scale, scale)
        else:
            active &= ~bad
            scale = np.where(bad, 0.0, scale)
            new = theta + scale[:, None] * step[:, :p]
            new_s = s + scale * step[:, p] if free else s
            tried = look(new, new_s)
        theta, s, state = new, new_s, tried

    total, value, m, w, cross = state
    nm = n * m
    r = nm @ X
    # (a third of a power of the slopes' scale: a fit that was not found has
    # slopes that no rounding explains)
    found = (
        np.isfinite(total)
        & (np.abs(promised) < 1e-12)
        & np.all(np.isfinite(step), axis=1)
    )
    z = z_at(theta, s)
    if rows.interval:
        width = z[:, rows.high] - z[:, rows.low]
        if gone is not None:
            width = np.where(gone[:, rows.low], 1.0, width)
        found &= np.min(width, axis=1) > _NARROW
    left = 4.0 * np.maximum(
        np.einsum("ki,ki->k", np.abs(step), np.abs(g)), 0.0
    )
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
        total = R * top
    # The coefficients of y itself
    theta = theta.copy()
    theta[:, 0] -= s * middle if free or rows.shape == "gamma" else middle
    return Nodes(total, slack, theta, s, -nm, base, loose, found)


def ceilings(
    rows: Rows, nodes: Nodes, S: _Array, move: _Array, size: _Array
) -> _Array:
    """The ceiling of each node where its ``S`` is ``S`` and ``C`` has moved
    by ``move``; ``size`` is the largest ``|y|`` that went into ``S``."""
    R = rows.failures
    S = S - nodes.loose * size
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
    pull: _Array, at: _Array, tangent: _Array, chord: _Array, up: bool
) -> tuple[_Array, _Array]:
    """The least that ``S`` can be at the end of a range, from ``at`` the
    log ages at its start and what each moves by there, along its ``tangent``
    and its ``chord``, where they bend ``up`` (or down); and the largest
    ``|y|`` in it."""
    under, over = (tangent, chord) if up else (chord, tangent)
    y = at + np.where(pull > 0, under, over)
    # (about their middle: the pulls add up to 0)
    y = np.where(pull == 0, 0.0, y)
    with np.errstate(all="ignore"):
        middle = np.sum(np.abs(pull) * y, axis=1) / np.sum(
            np.abs(pull), axis=1
        )
        y = np.where(pull == 0, 0.0, y - middle[:, None])
        return np.sum(pull * y, axis=1), np.max(np.abs(y), axis=1)


def _joined(parts: list[Nodes]) -> Nodes:
    return Nodes(*(np.concatenate(each) for each in zip(*parts)))


def _picked(nodes: Nodes, which: Any) -> Nodes:
    return Nodes(*(each[which] for each in nodes))


#: The most points times nodes that are worked on at once.
_AT_ONCE = 2_000_000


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

    def fitted(at: _Array, begin: Any) -> tuple[Nodes, _Array, _Array]:
        parts, ys, cs = [], [], []
        for i in range(0, at.size, chunk):
            these = slice(i, i + chunk)
            y, gone, c = path.ages(at[these])
            first = None
            if begin is not None:
                first = (begin[0][these], begin[1][these])
            parts.append(fit_nodes(rows, y, first, gone))
            ys.append(y if gone is None else np.where(gone, 0.0, y))
            cs.append(c)
        return _joined(parts), np.concatenate(ys), np.concatenate(cs)

    begin = None
    if start is not None:
        begin = (
            np.repeat(np.asarray(start[0])[None, :], q.size, axis=0),
            np.full(q.size, float(start[1])),
        )
    with np.errstate(all="ignore"):
        nodes, y, c = fitted(q, begin)
        nodes = nodes._replace(value=nodes.value + c)
        fits += q.size
        beyond = {up: np.inf if ends[up] else -np.inf for up in (False, True)}
        settled = -np.inf
        # Ranges between neighbours still to be settled, by their lower node
        order = np.argsort(q)
        todo = [(int(i), int(j)) for i, j in zip(order, order[1:])]
        while True:
            values = np.where(nodes.found, nodes.value, -np.inf)
            k = int(np.argmax(values))
            best = (float(q[k]), float(values[k]), nodes.theta[k], nodes.s[k])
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
                    far = max(
                        far, float(np.max((values + nodes.slack)[at_end]))
                    )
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
            extra, y_new, c_new = fitted(
                q_new, (nodes.theta[near], nodes.s[near])
            )
            extra = extra._replace(value=extra.value + c_new)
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
    path: Path, q: float, theta: _Array, s: float, held: bool = False
) -> Settled:
    """The proof that the number ``q`` and the life ``theta``, ``s`` (in the
    coordinates of ``path``) are the maximum; with the number ``held``, that
    the life is, at that number."""
    rows = path.rows
    none = Settled(None, None)
    with np.errstate(all="ignore"):
        y, gone, c = path.ages(np.array([q]))
        own, size = evaluate(rows, y[0], theta, s, gone)
        own += float(c[0])
        slope = 1.0 if rows.shape == "gamma" else s
        here = fit_nodes(rows, y, (theta[None, :], np.array([slope])), gone)
        if not (here.found[0] and np.isfinite(own)):
            return none
        peak = float(here.value[0] + c[0])
        if peak > own + PROVEN_WITHIN:
            return Settled(None, (q, here.theta[0], float(here.s[0])))
        if held:
            # (the ceiling of the fit's own tangents, at the number itself)
            pulled = here.pull * np.where(here.pull == 0, 0.0, y)
            top = ceilings(
                rows,
                here,
                np.sum(pulled, axis=1),
                c,
                np.max(np.abs(np.where(here.pull == 0, 0.0, y)), axis=1),
            )
            gap = max(float(top[0]) - own, 0.0)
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
            most=_MOST_AT_A_FIT,
        )
    at, best = found.best[0], found.best[1]
    if best > value + PROVEN_WITHIN:
        higher = (at, found.best[2], float(found.best[3]))
        return Settled(None, higher, bool(np.isinf(at)), best)
    gap = max(found.top - own, 0.0)
    if gap <= PROVEN_WITHIN and found.far < own:
        return Settled(not_below_rounding(gap, size), None)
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
