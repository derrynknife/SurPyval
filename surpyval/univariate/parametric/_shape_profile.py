r"""The best members of a family at each of its shapes, and bounds that hold
between them.

A family whose law, at a fixed shape, is one log-concave density placed and
spread along the log age: ``w = rho y - a`` has the density ``g(w)`` of the
shape (:class:`Law`). A failure at ``y`` adds ``log rho + log g(w)`` to the
log-likelihood, and any other row the log of the chance of its range, which is
log-concave in the range's ends taken together [Prekopa1973]_. So at a fixed
shape the log-likelihood ``F(rho, a)`` is concave, whatever the rows.

**One shape.** In the coordinates in which the second derivative of ``F`` at
the best point found is about ``-1``, take three points at a distance ``r``
from it, 120 degrees apart. If the slope at each is ``-r v`` to a share ``eta
<= 1/2`` of ``r`` (``v`` its direction), every other point lies at 60 degrees
or less from one of the three, below whose tangent plane it is, and so ``F``
is nowhere above the highest of the three values plus ``r^2 (1 + eta)``
(:func:`around`). This holds whatever the search did: one that failed gives no
bound.

**From one shape to another.** Where the log-likelihood of ``N`` units is ``N
c(k)`` plus a function that is concave in the shape ``k``, ``rho`` and ``a``
together, its best value over ``rho`` and ``a`` is ``N c(k)`` plus a concave
function ``Phi(k)`` of one number. Between two shapes ``Phi`` is below the
line through the two before them, and the line through the two after them. With
``c`` convex, ``N c`` plus the lower of two lines is highest at an end or where
the lines cross (:func:`cells`). No derivative in the shape is needed.

**Rounding.** :func:`terms` bounds that of each value and slope: a share
``Law.tail`` of the log of each chance, and the rounding of ``w`` through the
row's slope.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

EPS = float(np.finfo(float).eps)
#: How far the three points of :func:`around` are from the best one, in
#: standard errors, where the tolerance does not ask for less
RADIUS = 3e-4
#: Three directions, 120 degrees apart
_CORNERS = np.array([[1.0, 0.0], [-0.5, 0.75**0.5], [-0.5, -(0.75**0.5)]])


class Law:
    """The density ``g`` of ``w`` at each shape. Every method takes arrays of
    ``w`` and of the shape, of one form."""

    #: Relative error allowed in the log of a chance
    tail = 4e-13
    #: Beside its size, what the log of a chance counts for in that: 1 where
    #: it is only that near for a chance next to 1
    floor = 0.0

    def share(self, shape: npt.NDArray) -> Any:
        """:attr:`tail` at each shape."""
        return self.tail

    def log_g(self, w: npt.NDArray, shape: npt.NDArray) -> npt.NDArray:
        raise NotImplementedError

    def tails(self, w: npt.NDArray, shape: npt.NDArray) -> tuple:
        """The logs of the chances past ``w`` and up to it."""
        raise NotImplementedError

    def slope(self, w: npt.NDArray, shape: npt.NDArray) -> npt.NDArray:
        """That of ``log g``, and :meth:`curve` its second derivative."""
        raise NotImplementedError

    def curve(self, w: npt.NDArray, shape: npt.NDArray) -> npt.NDArray:
        raise NotImplementedError

    def past(self, w: npt.NDArray, shape: npt.NDArray) -> tuple:
        """The log of the chance past ``w``, its slope in ``w`` and its second
        derivative."""
        log_s = self.tails(w, shape)[0]
        h = np.exp(self.log_g(w, shape) - log_s)
        return log_s, -h, -times(h, self.slope(w, shape) + h)

    def up_to(self, w: npt.NDArray, shape: npt.NDArray) -> tuple:
        """The same of the chance up to ``w``."""
        log_f = self.tails(w, shape)[1]
        h = np.exp(self.log_g(w, shape) - log_f)
        return log_f, h, times(h, self.slope(w, shape) - h)

    def between(
        self, w1: npt.NDArray, w2: npt.NDArray, shape: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The log of the chance between ``w1`` and ``w2``, and its
        rounding."""
        return _log_between(self, w1, w2, shape)

    def pace(self, shape: npt.NDArray) -> npt.NDArray:
        """How fast the variable in whose unit the density turns a corner (the
        log of a Gamma variable, say) moves with ``w``."""
        raise NotImplementedError

    def size(self, shape: npt.NDArray) -> npt.NDArray:
        """That of the terms that ``log g`` is a sum of, beside its own."""
        return np.zeros(np.shape(shape))

    def exponents(self, shape: npt.NDArray) -> list[tuple]:
        """The exponents ``e`` of the ``-exp(e)`` in ``log g``, each as
        ``(rate, offset)`` of ``w``, one of each for each shape: they only
        keep the search from overshooting."""
        raise NotImplementedError


class Rows(NamedTuple):
    """The rows on the log ages, centred, and measured in ``scale``."""

    #: Failures at known ages, and their weights
    x: npt.NDArray
    n_x: npt.NDArray
    #: Units still running
    r: npt.NDArray
    n_r: npt.NDArray
    #: Units found failed
    l: npt.NDArray  # noqa: E741
    n_l: npt.NDArray
    #: Intervals
    s: npt.NDArray
    e: npt.NDArray
    n_i: npt.NDArray

    def mirrored(self) -> Rows:
        """The rows for ``-y``."""
        return Rows(
            -self.x,
            self.n_x,
            -self.l,
            self.n_l,
            -self.r,
            self.n_r,
            -self.e,
            -self.s,
            self.n_i,
        )

    @property
    def units(self) -> float:
        return float(
            self.n_x.sum() + self.n_r.sum() + self.n_l.sum() + self.n_i.sum()
        )


class Terms(NamedTuple):
    """The log-likelihood at many ``(shape, rho, a)``, its slope and second
    derivative in ``(rho, a)``, a bound on the rounding of each, and each
    row's slope in ``w``."""

    value: npt.NDArray
    slope: npt.NDArray
    curve: npt.NDArray
    error: npt.NDArray
    slope_error: npt.NDArray
    held: tuple


def times(h: npt.NDArray, v: npt.NDArray) -> npt.NDArray:
    """``h v``, and 0 where ``h`` is: a chance's slope falls as ``e^{-G}``
    does, far faster than the density's own slope ``v`` grows."""
    return np.where(h == 0, 0.0, h * np.where(h == 0, 0.0, v))


_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(24)


def _log_between(
    law: Law, w1: npt.NDArray, w2: npt.NDArray, q: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    """The log of the chance between ``w1`` and ``w2``, and its rounding.
    A narrow range by an integral (24 nodes: exact to rounding where the
    log density changes by no more than about 2, and the density's own
    variable by no more than 3: small slopes at both ends can have a corner
    between them), the others as the difference of the smaller two tails."""
    log_s1, log_f1 = law.tails(w1, q)
    log_s2, log_f2 = law.tails(w2, q)
    by_s = log_s1 < log_f2
    big = np.where(by_s, log_s1, log_f2)
    gone = np.where(by_s, log_s2, log_f1) - big
    share = -np.expm1(np.minimum(gone, 0.0))
    far = big + np.log(share)
    tail = law.share(q)
    # (a chance of 0 has no rounding)
    other = np.where(np.isneginf(gone), 0.0, big + gone)
    error = (
        tail * (np.abs(big) + 1) + tail * (np.abs(other) + 1) * np.exp(gone)
    ) / share
    half = 0.5 * (w2 - w1)
    steep = np.maximum(np.abs(law.slope(w1, q)), np.abs(law.slope(w2, q)))
    narrow = (half * (1 + steep) <= 1) & (2 * half * law.pace(q) <= 3)
    if np.any(narrow):
        a, h, q = w1[narrow], half[narrow], q[narrow]
        mid = a + h
        at = mid[:, None] + h[:, None] * _NODES
        peak = law.log_g(mid, q)
        inside = np.exp(law.log_g(at, q[:, None] + 0 * at) - peak[:, None])
        near = peak + np.log(h * (inside @ _WEIGHTS))
        far[narrow] = near
        # (the range's width loses the digits of its ends)
        error[narrow] = 32 * EPS * (
            1 + np.abs(peak) + law.size(q)
        ) + 4 * EPS * (np.abs(w1[narrow]) + np.abs(w2[narrow])) / (2 * h)
    return far, error


#: The most numbers, shapes times rows, worked on at once: many more do not
#: fit into the processor's own memory, and take up to three times as long
_AT_ONCE = 1 << 16


def terms(
    law: Law,
    rows: Rows,
    Q: npt.NDArray,
    rho: npt.NDArray,
    a: npt.NDArray,
) -> Terms:
    """The log-likelihood (of densities on the scaled log age) at each
    ``(Q, rho, a)``, ``Q`` the shape."""
    each = len(rows.x) + len(rows.r) + len(rows.l) + len(rows.s)
    many = max(_AT_ONCE // max(each, 1), 1)
    if len(Q) <= many:
        return _terms(law, rows, Q, rho, a)
    some = [slice(i, i + many) for i in range(0, len(Q), many)]
    parts = [_terms(law, rows, Q[i], rho[i], a[i]) for i in some]
    held = tuple(np.concatenate(v) for v in zip(*(one.held for one in parts)))
    return Terms(
        np.concatenate([one.value for one in parts]),
        np.concatenate([one.slope for one in parts]),
        np.concatenate([one.curve for one in parts]),
        np.concatenate([one.error for one in parts]),
        np.concatenate([one.slope_error for one in parts]),
        held,
    )


def _terms(
    law: Law,
    rows: Rows,
    Q: npt.NDArray,
    rho: npt.NDArray,
    a: npt.NDArray,
) -> Terms:
    """That of :func:`terms`, at once."""
    m = len(Q)
    value, error = np.zeros(m), np.zeros(m)
    slope, curve = np.zeros((m, 2)), np.zeros((m, 2, 2))
    slope_error = np.zeros((m, 2))
    tail = law.share(Q)
    each = tail if np.ndim(tail) == 0 else tail[:, None]

    def at(y: npt.NDArray) -> tuple:
        w = rho[:, None] * y - a[:, None]
        off = 2 * EPS * (np.abs(rho[:, None] * y) + np.abs(a[:, None]))
        return w, off, np.broadcast_to(Q[:, None], w.shape)

    def add(
        y: npt.NDArray,
        n: npt.NDArray,
        d1: npt.NDArray,
        d2: npt.NDArray,
        off: npt.NDArray,
    ) -> None:
        # w = rho y - a
        slope[:, 0] += (n * d1 * y).sum(1)
        slope[:, 1] -= (n * d1).sum(1)
        curve[:, 0, 0] += (n * d2 * y * y).sum(1)
        curve[:, 0, 1] -= (n * d2 * y).sum(1)
        curve[:, 1, 1] += (n * d2).sum(1)
        own = 4 * each * np.abs(d1) + np.abs(d2) * off
        slope_error[:, 0] += (n * own * np.abs(y)).sum(1)
        slope_error[:, 1] += (n * own).sum(1)
        error[:] += (n * np.abs(d1) * off).sum(1)

    lam_x = m_r = m_l = m_1 = m_2 = np.zeros((m, 0))
    if len(rows.x):
        w, off, q = at(rows.x)
        lg = law.log_g(w, q)
        lam_x = law.slope(w, q)
        value += (rows.n_x * lg).sum(1) + rows.n_x.sum() * np.log(rho)
        size = 1 + np.abs(lg) + law.size(q)
        error += 8 * EPS * (rows.n_x * size).sum(1)
        add(rows.x, rows.n_x, lam_x, law.curve(w, q), off)
        slope[:, 0] += rows.n_x.sum() / rho
        curve[:, 0, 0] -= rows.n_x.sum() / rho**2
    if len(rows.r):
        w, off, q = at(rows.r)
        log_s, m_r, d2 = law.past(w, q)
        value += (rows.n_r * log_s).sum(1)
        error += tail * (rows.n_r * (np.abs(log_s) + law.floor)).sum(1)
        add(rows.r, rows.n_r, m_r, d2, off)
    if len(rows.l):
        w, off, q = at(rows.l)
        log_f, m_l, d2 = law.up_to(w, q)
        value += (rows.n_l * log_f).sum(1)
        error += tail * (rows.n_l * (np.abs(log_f) + law.floor)).sum(1)
        add(rows.l, rows.n_l, m_l, d2, off)
    if len(rows.s):
        w1, off1, q = at(rows.s)
        w2, off2, _ = at(rows.e)
        log_p, own = law.between(w1.ravel(), w2.ravel(), q.ravel())
        log_p, own = log_p.reshape(w1.shape), own.reshape(w1.shape)
        h1 = np.exp(law.log_g(w1, q) - log_p)
        h2 = np.exp(law.log_g(w2, q) - log_p)
        m_1, m_2 = -h1, h2
        n = rows.n_i
        value += (n * log_p).sum(1)
        error += (n * own).sum(1)
        add(rows.e, n, h2, times(h2, law.slope(w2, q) - h2), off2)
        add(rows.s, n, -h1, -times(h1, law.slope(w1, q) + h1), off1)
        both = n * h1 * h2
        curve[:, 0, 0] += (2 * both * rows.s * rows.e).sum(1)
        curve[:, 0, 1] -= (both * (rows.s + rows.e)).sum(1)
        curve[:, 1, 1] += (2 * both).sum(1)
        wide = np.maximum(np.abs(rows.s), np.abs(rows.e))
        slope_error[:, 0] += (n * (h1 + h2) * own * wide).sum(1)
        slope_error[:, 1] += (n * (h1 + h2) * own).sum(1)
    curve[:, 1, 0] = curve[:, 0, 1]
    # (the sums, by pairs: a few eps of their sizes)
    error += 8 * EPS * np.abs(value)
    return Terms(
        value, slope, curve, error, slope_error, (lam_x, m_r, m_l, m_1, m_2)
    )


def _root(curve: npt.NDArray) -> npt.NDArray:
    """``S`` with ``S S'`` the inverse of minus ``curve`` (2 by 2, one for
    each shape), lower triangular; ``nan`` where that is not positive
    definite."""
    a, b, d = -curve[:, 0, 0], -curve[:, 0, 1], -curve[:, 1, 1]
    # Cholesky's factor of the inverse from that of the matrix reversed
    with np.errstate(all="ignore"):
        root_d = np.sqrt(d)
        left = np.sqrt(a - b * b / d)
        S = np.zeros_like(curve)
        S[:, 0, 0] = 1 / left
        S[:, 1, 0] = -b / d / left
        S[:, 1, 1] = 1 / root_d
    S[~np.isfinite(S).all((1, 2))] = np.nan
    return S


class Peak(NamedTuple):
    """The best ``(rho, a)`` found at each shape, its value and rounding, and
    the second derivative there."""

    rho: npt.NDArray
    a: npt.NDArray
    value: npt.NDArray
    error: npt.NDArray
    curve: npt.NDArray


def climb(
    law: Law,
    rows: Rows,
    Q: npt.NDArray,
    rho: npt.NDArray,
    a: npt.NDArray,
    steps: int = 60,
) -> Peak:
    """The best ``(rho, a)`` at each shape from the ones given, by Newton's
    method with its step cut while the value falls."""
    at = terms(law, rows, Q, rho, a)
    rho, a, slope = rho.copy(), a.copy(), at.slope
    value, error, curve = at.value, at.error, at.curve
    value = np.where(np.isfinite(value), value, -np.inf)
    going = np.ones(len(Q), dtype=bool)
    # The ages at which the exponents of the log density are largest: one
    # that rises with w, over those whose term falls with it, and the same
    # the other way
    last = np.max(np.concatenate([rows.x, rows.r, rows.s]), initial=-np.inf)
    first = np.min(np.concatenate([rows.x, rows.l, rows.e]), initial=np.inf)
    guards = []
    for rate, offset in law.exponents(Q):
        edge = np.where(rate > 0, last, first)
        guards.append((rate, offset, np.where(np.isfinite(edge), edge, 0.0)))
    for _ in range(steps):
        i = np.flatnonzero(going)
        if not len(i):
            break
        S = _root(curve[i])
        g = np.einsum("nji,nj->ni", S, slope[i])
        size = np.sqrt((g * g).sum(1))
        d = np.einsum("nij,nj->ni", S, g)
        bad = ~np.isfinite(d).all(1)
        if bad.any():
            # (no Newton step: along the slope, by the parameters' sizes)
            plain = slope[i] * np.c_[rho[i] ** 2, (1 + np.abs(a[i])) ** 2]
            plain /= np.abs(plain).max(1)[:, None]
            d = np.where(bad[:, None], plain, d)
            size = np.where(bad, 1.0, size)
        # (rho stays above 0)
        t = np.minimum(1.0, 0.9 * rho[i] / np.maximum(-d[:, 0], 1e-300))
        # (nor does an exponent grow by more than 1 once it is above 0:
        # Newton's step from below overshoots an exponential)
        for rate, offset, edge in guards:
            now = rate[i] * (rho[i] * edge[i] - a[i]) + offset[i]
            more = rate[i] * (d[:, 0] * edge[i] - d[:, 1])
            room = np.maximum(1 - now, 1.0)
            safe = np.where(more > 0, more, 1.0)
            t = np.where(more * t > room, room / safe, t)
        left = np.arange(len(i))
        before = value[i]
        for _ in range(25):
            if not len(left):
                break
            k = i[left]
            r2 = rho[k] + t[left] * d[left, 0]
            a2 = a[k] + t[left] * d[left, 1]
            new = terms(law, rows, Q[k], r2, a2)
            up = new.value >= value[k] - 1e-13 * np.abs(value[k])
            took = k[up]
            rho[took], a[took] = r2[up], a2[up]
            value[took], error[took] = new.value[up], new.error[up]
            slope[took], curve[took] = new.slope[up], new.curve[up]
            left = left[~up]
            t[left] *= 0.3
        going[i[left]] = False
        # (a step this short is Newton's last: what is left is its square)
        going[i[(size < 1e-4) & ~bad]] = False
        # (nor is anything left where the step gained only rounding)
        going[i[value[i] - before <= 1e-13 * np.abs(before)]] = False
    return Peak(rho, a, value, error, curve)


def around(
    law: Law, rows: Rows, Q: npt.NDArray, best: Peak, r: float
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, Terms]:
    """The three points about each of ``best``, their terms, and what the
    highest value over all ``(rho, a)`` can be above the highest of the
    three (the proof is in the module's docstring): ``inf`` where the
    slopes do not agree with a peak beside them."""
    rho, a = best.rho, best.a
    S = _root(best.curve)
    d = r * np.einsum("nij,cj->nci", S, _CORNERS)
    r3 = (rho[:, None] + d[:, :, 0]).ravel()
    a3 = (a[:, None] + d[:, :, 1]).ravel()
    sound = np.isfinite(r3) & np.isfinite(a3) & (r3 > 0)
    r3, a3 = np.where(sound, r3, 1.0), np.where(sound, a3, 0.0)
    t = terms(law, rows, np.repeat(Q, 3), r3, a3)
    S3 = np.repeat(S, 3, axis=0)
    v = np.tile(_CORNERS, (len(Q), 1))
    # The slopes in standard errors, and their rounding
    g = np.einsum("nji,nj->ni", S3, t.slope)
    off = np.einsum("nji,nj->ni", np.abs(S3), t.slope_error)
    eta = (np.sqrt(((g + r * v) ** 2).sum(1)) + np.sqrt((off**2).sum(1))) / r
    eta = np.where(sound & np.isfinite(eta), eta, np.inf).reshape(-1, 3)
    worst = eta.max(1)
    above = np.where(worst <= 0.5, r * r * (1 + worst), np.inf)
    return r3, a3, above, t


def or_less(v: npt.NDArray) -> npt.NDArray:
    """``v``, and ``-inf`` where it is not a number."""
    return np.where(np.isfinite(v), v, -np.inf)


class Shapes(NamedTuple):
    """The best values found at some shapes: actual members' (``low``, less
    rounding), and what none is above (``high``)."""

    shape: npt.NDArray
    rho: npt.NDArray
    a: npt.NDArray
    low: npt.NDArray
    high: npt.NDArray

    def join(self, other: Shapes, rising: float = 1.0) -> Shapes:
        """Both, by their shapes times ``rising``, in rising order."""
        both = [np.r_[u, v] for u, v in zip(self, other)]
        order = np.argsort(rising * both[0], kind="stable")
        return Shapes(*(v[order] for v in both))


def shapes(
    law: Law,
    rows: Rows,
    Q: npt.NDArray,
    rho: npt.NDArray,
    a: npt.NDArray,
    r: float,
) -> Shapes:
    """The best at the shapes ``Q``, from ``(rho, a)``."""
    best = climb(law, rows, Q, rho, a)
    _, _, above, t = around(law, rows, Q, best, r)
    three = (t.value + t.error).reshape(-1, 3).max(1)
    high = np.where(np.isfinite(three), three + above, np.inf)
    return Shapes(Q, best.rho, best.a, or_less(best.value - best.error), high)


def cells(
    s: Shapes,
    k: npt.NDArray,
    known: Callable[[npt.NDArray], npt.NDArray],
    rounding: npt.NDArray,
) -> npt.NDArray:
    """What no member is above, for the shapes from ``k = 0`` to the first
    of ``s``, and from each to the next but for the last (after which there
    is no pair). ``k``, rising, is the shapes in the coordinate in which the
    log-likelihood of all the units less ``known(k)`` is concave: ``known``
    counts every unit. It is convex, and is 0 at ``k = 0`` (where the first
    cell is of any use). ``rounding`` bounds that of ``known`` at each."""
    c = known(k)
    up = s.high - c + rounding
    down = s.low - c - rounding
    step = np.diff(k)
    # Phi is concave: past a pair of shapes it is below the line through
    # them, highest where the nearer is high and the farther low
    ahead = (up[1:] - down[:-1]) / step  # slope through (j, j + 1), used past
    behind = (down[1:] - up[:-1]) / step  # the same, used before j
    out = np.full(len(k), np.inf)
    # (c is convex, so the highest is at an end)
    out[0] = max(up[0] - behind[0] * k[0], up[0] + c[0])

    j = np.arange(len(k) - 1)
    # Line A, from the pair before (or through this end alone: none)
    slope_a = np.r_[np.inf, ahead[:-1]]
    # Line B, from the pair after
    slope_b = np.r_[behind[1:], -np.inf]
    with np.errstate(all="ignore"):
        # A(k) = up[j] + slope_a (k - k_j), B(k) = up[j+1] - slope_b (k_{j+1}
        # - k); each also bounds the end it starts from
        a_end = np.where(np.isfinite(slope_a), up[j] + slope_a * step, np.inf)
        b_start = np.where(
            np.isfinite(slope_b), up[j + 1] - slope_b * step, np.inf
        )
        first = np.minimum(up[j], b_start) + c[j]
        last = np.minimum(up[j + 1], a_end) + c[j + 1]
        # where they cross, inside the cell
        both = np.isfinite(slope_a) & np.isfinite(slope_b)
        t = (b_start - up[j]) / (slope_a - slope_b)
        cross = both & (t > 0) & (t < step)
        t = np.where(cross, t, 0.0)
        height = up[j] + slope_a * t + known(k[j] + t)
        height = np.where(cross, height, -np.inf)
        # with one line only it is highest at an end too
        one = np.maximum(
            np.where(np.isfinite(slope_a), a_end + c[j + 1], np.inf),
            up[j] + c[j],
        )
        other = np.maximum(
            np.where(np.isfinite(slope_b), b_start + c[j], np.inf),
            up[j + 1] + c[j + 1],
        )
        top = np.where(
            both, np.maximum(np.maximum(first, last), height), np.inf
        )
        top = np.minimum(top, np.minimum(one, other))
    out[1:] = np.where(np.isnan(top), np.inf, top)
    return out + 2 * np.maximum(rounding, np.r_[0.0, rounding[:-1]])


class Scaled(NamedTuple):
    """The rows on the log ages less ``centre``, divided by ``spread``."""

    rows: Rows
    #: The log of the least age, the mean of the logs less that, and the
    #: spread
    least: float
    centre: float
    spread: float

    def on_the_ages(self, value: float) -> float:
        """A log-likelihood of densities on the scaled log ages as one of
        densities on the ages."""
        x, n = self.rows.x, self.rows.n_x
        logs = self.least + self.centre + self.spread * x
        return value - float(np.sum(n * (logs + np.log(self.spread))))


def flat_law(rows: Rows) -> float:
    """The log-likelihood of the best law with the same chance of failure at
    every age; ``-inf`` where a row is a failure at a known age or an
    interval."""
    if len(rows.x) or len(rows.s):
        return -np.inf
    up, down = float(rows.n_l.sum()), float(rows.n_r.sum())
    n = up + down
    return up * float(np.log(up / n)) + down * float(np.log(down / n))


def scaled(start: Any, end: Any, weight: Any) -> Scaled | None:
    """The rows whose ranges of ages are ``start`` to ``end`` (equal for a
    failure; ``-inf`` and ``inf`` for an open side), each range once;
    ``None`` where they have fewer than two different ages."""
    each = np.array([start, end], dtype=float).T
    weight = np.asarray(weight, dtype=float)
    keep = weight > 0
    each, i = np.unique(each[keep], axis=0, return_inverse=True)
    n = np.bincount(np.ravel(i), weights=weight[keep])
    first, last = each.T
    ages = each[np.isfinite(each)]
    if len(ages) < 2 or not ages.min() > 0 or np.ptp(ages) == 0:
        return None
    least = float(ages.min())

    def logs(v: npt.NDArray) -> npt.NDArray:
        # (from the least age, so that ages close together for their size
        # keep their digits)
        open_ = ~np.isfinite(v)
        return np.where(
            open_, v, np.log1p((np.where(open_, least, v) - least) / least)
        )

    first, last = logs(first), logs(last)
    y = np.concatenate([first, last])
    y = y[np.isfinite(y)]
    centre, spread = float(np.mean(y)), float(np.std(y))

    def place(v: npt.NDArray) -> npt.NDArray:
        return (v - centre) / spread

    x = first == last
    r = np.isposinf(last) & ~x
    f = np.isneginf(first) & ~x
    i = ~(x | r | f)
    rows = Rows(
        place(first[x]),
        n[x],
        place(first[r]),
        n[r],
        place(last[f]),
        n[f],
        place(first[i]),
        place(last[i]),
        n[i],
    )
    return Scaled(rows, float(np.log(least)), centre, spread)
