r"""The level points of the one curve of :mod:`._one_curve`, counted by how
often its slope turns round 0 along a ring about a stretch of ``b``
(``docs/proofs/turning_count.rst``).

The slope of the curve is an analytic function of ``b``, and such a function
turns round 0 once for each zero inside a ring as its argument goes round it.
The turning is a whole number, had from a few values on the ring as soon as
the slope is known to stay away from 0 between them. So a ring has as many
level points in it as it says, and where as many changes of sign are seen on
the stretch of the axis inside it none was missed: no grid is made fine enough
to see one.

*The ring* is an ellipse in ``v``, with ``b = log(1 + e^v)``. The log of the
best scale is a polynomial on it, close to the true one; how far off the true
one can be is bounded, and that there is one inside the ring is shown from the
ring alone (Theorem 2).

*Between the values* everything is a disc: a number, how far off it can be by
rounding, and how far the quantity goes from it over an arc
(:class:`_Disc`). Each arc is cut in two until the slope is known not to be 0
on it. Rounding is allowed for operation by operation; that numpy's complex
``exp`` and ``log`` are within :data:`_TRUST` of the exact value is taken on
trust.
"""

from __future__ import annotations

from math import comb
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters._curve_ends import (
    Pieces,
    pieces_of,
)
from surpyval.univariate.parametric.fitters._one_curve import Curve, follow
from surpyval.utils._exact_values import COMPLEX

Array = npt.NDArray

#: What one operation can be off by, as a share of what comes out (a product
#: of complex numbers by less than 2.5 half units), and what a few of them and
#: a function of numpy can be
_ONE, _TRUST = 2.0**-50, 2.0**-43
#: The sizes of the numbers of Bernoulli over the factorials
_SERIES = (
    1 / 12,
    -1 / 720,
    1 / 30240,
    -1 / 1209600,
    1 / 47900160,
    -691 / 1307674368000,
)
#: Below this size the series is used, above it the formula
_SMALL = 0.35
#: ``|D^j E(w)| <= |w| (1/2 + c_j |w|)`` for ``|w| <= 1`` (from ``j = 1`` on),
#: and ``|E(w) - 1|`` the same with the first
_NEAR = (0.0848, 0.1725, 0.357, 0.764, 1.736)
#: Halves of the arcs, at most
_ROUNDS = 9


def trusted() -> bool:
    """Whether numpy's complex ``exp`` and ``log`` are well within what is
    allowed for them (:data:`_TRUST`) at the stored exact values."""
    exp, log = np.array(COMPLEX["exp"]).T, np.array(COMPLEX["log"]).T
    room = _TRUST / 16.0
    exact = exp[2] + 1j * exp[3]
    off = np.abs(np.exp(exp[0] + 1j * exp[1]) - exact)
    near = bool(np.all(off <= room * np.abs(exact)))
    exact = log[2] + 1j * log[3]
    off = np.abs(np.log(log[0] + 1j * log[1]) - exact)
    return near and bool(np.all(off <= room * (1.0 + np.abs(exact))))


class _Disc:
    """Some numbers, one for each arc (and piece): the value ``mid`` at the
    middle of the arc, its ``size``, how far ``off`` it can be there, and how
    ``far`` from it any value on the arc can be."""

    __slots__ = ("mid", "size", "off", "far")

    def __init__(self, mid: Any, off: Any = 0.0, far: Any = None) -> None:
        self.mid: Any = mid
        self.size: Any = np.abs(mid)
        self.off: Any = off
        self.far: Any = off if far is None else far

    @property
    def most(self) -> Any:
        return self.size + self.far

    def over(self, slope: "_Disc", reach: float) -> _Disc:
        """The same over an arc that goes ``reach`` to each side, for a
        quantity with this ``slope`` along it."""
        out = _Disc(self.mid, self.off)
        out.far = self.off + reach * slope.most
        return out

    def __add__(self, other: Any) -> _Disc:
        if not isinstance(other, _Disc):
            other = _Disc(other)
        out = _Disc(self.mid + other.mid)
        lost = _ONE * (self.size + other.size)
        out.off = self.off + other.off + lost
        out.far = self.far + other.far + lost
        return out

    def __mul__(self, other: Any) -> _Disc:
        out = _Disc.__new__(_Disc)
        if not isinstance(other, _Disc):
            size = np.abs(other)
            out.mid = self.mid * other
            out.size = self.size * size
            out.off = self.off * size + _ONE * out.size
            out.far = self.far * size + _ONE * out.size
            return out
        out.mid, out.size = self.mid * other.mid, self.size * other.size
        lost = _ONE * out.size
        out.off = (
            self.size * other.off + self.off * (other.size + other.off) + lost
        )
        out.far = (
            self.size * other.far + self.far * (other.size + other.far) + lost
        )
        return out

    __radd__, __rmul__ = __add__, __mul__

    def inverse(self) -> _Disc:
        """``1 / x``, without a bound where the disc holds 0."""
        left = self.size - self.far
        room = np.where(left > 0, left, np.nan)
        out = _Disc(1.0 / self.mid)
        lost = 4 * _ONE * out.size
        out.off = out.size * self.off / (self.size - self.off) + lost
        out.far = out.size * self.far / room + lost
        return out


# What a piece of a row adds
# --------------------------


def _chain(w: Array, failed: Array, top: int) -> "tuple[list[Array], Array]":
    """``E = w / (e^w - 1)`` and its first ``top`` derivatives in ``log w``,
    and ``E - 1``; for a piece that was run through ``-w`` for each."""
    big = w.real > 200.0
    x = np.where(big | ~failed, 1.0, w)
    small = np.abs(x) < _SMALL
    far = np.where(small, 1.0, x)
    # (E - 1 + w / 2)
    u = np.where(small, x, 0.0)
    square, rest = u * u, np.zeros_like(u)
    for c in reversed(_SERIES):
        rest = square * (c + rest)
    less = np.where(small, rest - 0.5 * u, far / (np.exp(far) - 1.0) - 1.0)
    out = [1.0 + less]
    # D E = E q, with q = 1 - w - E, and D q = - w - D E
    q = [-x - less]
    for j in range(1, top + 1):
        each = [comb(j - 1, i) * out[i] * q[j - 1 - i] for i in range(j)]
        out.append(sum(each[1:], each[0]))
        q.append(-x - out[j])
    out = [np.where(failed, np.where(big, 0.0, one), -w) for one in out]
    return out, np.where(failed, np.where(big, -1.0, less), -w)


def _bounds(low: Array, high: Array, turn: Array, top: int) -> "list[Array]":
    """Bounds of the sizes of ``E`` and its derivatives in ``log w`` where
    ``|w|`` is between ``low`` and ``high`` and ``w`` is turned from the
    positive axis by ``turn`` at most (Lemma 3)."""
    inside = turn < 1.5
    c = np.cos(np.where(inside, turn, 0.0))
    t = np.clip(low * c, 0.0, 700.0)
    near = t < 1e-8
    v = np.where(near, 1.0, t)
    e = [np.where(near, 1.0, v / np.expm1(v)) / c]
    q = [high / c]
    for j in range(1, top + 1):
        each = [comb(j - 1, i) * e[i] * q[j - 1 - i] for i in range(j)]
        e.append(sum(each[1:], each[0]))
        q.append(high + e[j])
    out = []
    for j, one in enumerate(e):
        close = high * (0.5 + _NEAR[j] * high) + (j == 0)
        one = np.where(inside, one, np.inf)
        out.append(np.where(high <= 1.0, np.minimum(one, close), one))
    return out


def _less_1(high: Array, most: Array) -> Array:
    """A bound of ``|E - 1|`` from that of ``|E|``."""
    return np.where(high <= 1.0, high * (0.5 + _NEAR[0] * high), 1.0 + most)


class Shares:
    """The pieces of the rows, and the log of the scale that they are written
    in: that of ``k`` where every piece has a start, and else of ``k / b``."""

    def __init__(self, curve: Curve) -> None:
        some: Pieces = pieces_of(curve)
        self.failed = some.failed[:, None]
        self.y = some.end[:, None]
        self.weight = some.weight[:, None]
        self.size = np.abs(self.weight)
        self.late = np.isfinite(some.length)[:, None]
        self.length = np.where(self.late, some.length[:, None], 1.0)
        self.log_length = np.where(self.late, np.log(self.length), 0.0)
        all_late = bool(self.late.all())
        #: The share of log b in the log of each piece, and in the failures
        self.power = self.late * 1.0 - all_late
        self.exact, self.ages = some.exact, float(some.ages.mid)
        self.powers = 0.0 if all_late else some.exact
        self.all_late = all_late
        n = curve.n
        self.all_ages = float(np.sum((n * np.abs(curve.start))[curve.exact]))
        #: What a sum over the pieces can be off by, as a share of the sizes
        self.sums = (len(n) + len(self.y) + 8.0) * 2.0**-52

    def total(self, x: _Disc) -> _Disc:
        """The sum over the pieces, with their weights."""
        out = _Disc(np.sum(self.weight * x.mid, axis=0))
        lost = self.sums * np.sum(self.size * x.size, axis=0)
        out.off = np.sum(self.size * x.off, axis=0) + lost
        out.far = np.sum(self.size * x.far, axis=0) + lost
        return out

    # In plain numbers, for a start

    def _log_share(self, b: Array) -> "tuple[Array, Array]":
        """``log((1 - e^{-x}) / x)`` at ``x = b`` times the length, and its
        slope in ``log b``."""
        x = b * self.length
        small = np.abs(x) < _SMALL
        far = np.where(small, 1.0, x)
        u = np.where(small, x, 0.0)
        square, rest = u * u, np.zeros_like(u)
        for j, c in reversed(list(enumerate(_SERIES))):
            rest = square * (c / (2 * j + 2) + rest)
        value = np.where(small, rest - 0.5 * u, _log_ratio(far))
        slope = _chain(x, np.full(x.shape, True), 0)[1]
        return np.where(self.late, value, 0.0), np.where(self.late, slope, 0.0)

    def logs(self, f: Array, b: Array) -> Array:
        """The logs of the hazards over the pieces."""
        z = f + b * self.y + self.log_length + self._log_share(b)[0]
        return z + self.power * np.log(b)

    def slope(self, f: Array, b: Array) -> "tuple[Array, Array]":
        """The slope in the log of the scale, and the slope of that."""
        z = np.exp(self.logs(f, b))
        (first, second), _ = _chain(z, self.failed, 1)
        return (
            np.sum(self.weight * first, axis=0) + self.exact,
            np.sum(self.weight * second, axis=0),
        )


def _log_ratio(x: Array) -> Array:
    return np.log((1.0 - np.exp(-x)) / x)


class _Found(NamedTuple):
    """Along an arc: the slope in the log of the scale, the slope of that in
    the scale, and the slope of the log-likelihood along the arc, each with
    its own slope along the arc and a bound of the next one; a bound of the
    third derivative in the scale, and of the slope along the arc of the
    first; and how far the hazards turn, and how large they get."""

    a: "tuple[_Disc, _Disc, Array]"
    b: "tuple[_Disc, _Disc, Array]"
    h: "tuple[_Disc, _Disc, Array]"
    third: Array
    moves: Array
    turn: Array
    high: Array


def _along(
    d: Shares,
    f: "list[_Disc]",
    b: "list[_Disc]",
    e: "list[_Disc]",
    reach: float,
    r: Any,
) -> "tuple[_Found, Any]":
    """What there is to know on arcs that go ``reach`` to each side: ``f``,
    ``b`` and ``e`` are the logs of the scale, the ``b`` and their logs, each
    with three derivatives along the arc. ``r`` is how far from ``f`` the best
    scale is looked for (chosen here where it is not given)."""
    # The log of (1 - e^{-x}) / x, x = b times the length
    x = b[0].mid * d.length
    spread = e[0].far + _TRUST
    tilt = np.abs(e[0].mid.imag) + spread
    size = b[0].size * d.length
    grow = np.exp(spread)
    most = _bounds(size / grow, size * grow, tilt, 3)
    values, less = _chain(x, np.full(x.shape, True), 2)
    high = size * grow
    sizes = [_less_1(high, most[0]), most[1], most[2]]
    inner = []
    for j, one in enumerate([less, values[1], values[2]]):
        lost = _TRUST * sizes[j]
        inner.append(
            _Disc(
                np.where(d.late, one, 0.0),
                np.where(d.late, (e[0].off + _TRUST) * most[j + 1] + lost, 0),
                np.where(d.late, spread * most[j + 1] + lost, 0),
            )
        )
    squares = e[1] * e[1]
    own = [
        inner[0] * e[1],
        inner[1] * squares + inner[0] * e[2],
        inner[2] * (squares * e[1])
        + 3.0 * (inner[1] * (e[1] * e[2]))
        + inner[0] * e[3],
    ]
    z = [
        own[j] + f[j + 1] + b[j + 1] * d.y + e[j + 1] * d.power
        for j in range(3)
    ]
    z[1] = z[1].over(z[2], reach)
    z[0] = z[0].over(z[1], reach)
    own[1] = own[1].over(own[2], reach)
    own[0] = own[0].over(own[1], reach)
    # The log of the hazard over the piece
    log = d.logs(f[0].mid, b[0].mid)
    parts = f[0].size + b[0].size * np.abs(d.y) + np.abs(d.log_length)
    off = f[0].off + b[0].off * np.abs(d.y)
    off = off + e[0].off * (1.0 + inner[0].most)
    off = off + _TRUST * (2.0 + parts + e[0].size)
    far = off + reach * z[0].most
    w = np.exp(log)
    values, less = _chain(w, d.failed, 3)
    size, turn = np.exp(log.real), np.abs(log.imag) + far
    if r is None:
        steep = np.abs(np.sum(d.weight * values[1], axis=0))
        bend = np.sum(d.size * np.abs(values[2]), axis=0)
        r = float(min(0.05, 0.1 * np.min(steep / np.maximum(bend, 1e-300))))
    grow = np.exp(far + r)
    low, high, turn = size / grow, size * grow, turn + r
    most = _bounds(low, high, turn, 4)
    failed = d.failed
    dead = failed & (w.real > 200.0)
    psi = []
    for j, one in enumerate(values):
        lost = _TRUST * most[j] + np.where(dead, most[j], 0.0)
        psi.append(
            _Disc(
                one,
                np.where(failed, off * most[j + 1] + lost, 2.0 * off * high),
                np.where(failed, far * most[j + 1] + lost, 2.0 * far * high),
            )
        )
    third = np.where(
        failed, np.minimum(most[2], psi[2].most + r * most[3]), high
    )
    first = psi[1] * z[0]
    zz = z[0] * z[0]
    second = psi[2] * zz + psi[1] * z[1]
    a = (d.total(psi[0]) + d.exact, d.total(first), d.total(second).most)
    turned = psi[2] * z[0]
    bends = d.total(psi[3] * zz + psi[2] * z[1]).most
    steep_ = (d.total(psi[1]), d.total(turned), bends)
    # Small ones: log(1 - e^{-w}) is log w and little more, and the logs are
    # added up exactly
    near = failed & (size < 1.0)
    small = _less_1(high, most[0])
    flat = _Disc(
        np.where(near, less, psi[0].mid),
        np.where(near, off * most[1] + _TRUST * small, psi[0].off),
        np.where(near, far * most[1] + _TRUST * small, psi[0].far),
    )
    counts = np.where(near, d.weight, 0.0)

    def sums(x: "Array | float", more: float, all_: float) -> _Disc:
        each = counts * x
        out = _Disc(np.sum(each, axis=0) + more)
        out.off = d.sums * (np.sum(np.abs(each), axis=0) + all_)
        out.far = out.off
        return out

    shares = [
        sums(1.0, d.exact, d.exact),
        sums(d.power, d.powers, d.powers),
        sums(d.y, d.ages, d.all_ages),
    ]

    def whole(rows: _Disc, j: int) -> _Disc:
        out = d.total(rows + own[j] * near)
        out = out + shares[0] * f[j + 1] + shares[1] * e[j + 1]
        return out + shares[2] * b[j + 1]

    third_one = psi[2] * (zz * z[0]) + 3.0 * (psi[1] * (z[0] * z[1]))
    h = (
        whole(flat * z[0], 0),
        whole(psi[1] * zz + flat * z[1], 1),
        whole(third_one + flat * z[2], 2).most,
    )
    bound = np.sum(d.size * third, axis=0)
    moves = a[1].most + r * np.sum(d.size * third * z[0].most, axis=0)
    return (
        _Found(
            a,
            steep_,
            h,
            bound,
            moves,
            np.where(failed, turn, 0.0),
            np.where(failed, high, 0.0),
        ),
        r,
    )


# The ring
# --------


def _grown(v: _Disc) -> "list[_Disc]":
    """``b = log(1 + e^v)`` and its first three derivatives, at the middles
    alone, for ``v`` off the axis by less than pi or to the right of 0."""
    right = v.mid.real > 0
    p = _Disc(np.exp(np.where(right, -v.mid, v.mid)))
    p.off = p.size * (2.0 * v.off + _TRUST)
    p.far = p.off
    # log(1 + p), also where p is small
    small = p.size < 0.1
    u = np.where(small, p.mid, 0.0)
    near = np.zeros_like(u)
    for j in range(17, 0, -1):
        near = u * ((-1.0) ** (j + 1) / j + near)
    log = np.where(small, near, np.log(1.0 + np.where(small, 1.0, p.mid)))
    over = (p + 1.0).inverse()
    b = _Disc(np.where(right, v.mid + log, log))
    b.off = 2.0 * p.off * over.most + _TRUST * (
        np.where(right, 1.0 + v.size, 0.0) + np.minimum(2.0 * p.size, 3.0)
    )
    b.off = b.off + np.where(right, v.off, 0.0)
    b.far = b.off
    share = p * over
    rise = _pick(right, over, share)
    left = _pick(right, share, over)
    second = rise * left
    return [b, rise, second, second * (left + rise * -1.0)]


def _pick(where: Array, x: _Disc, y: _Disc) -> _Disc:
    return _Disc(
        np.where(where, x.mid, y.mid),
        np.where(where, x.off, y.off),
        np.where(where, x.far, y.far),
    )


class Ring:
    """An ellipse in ``v`` with a ``middle``, half its width between the foci
    ``half``, and a half height; and the polynomial that stands for the log of
    the best scale, with coefficients ``poly`` on those of Chebyshev. (Any
    real polynomial serves; a good one leaves less to bound.)"""

    def __init__(
        self, middle: float, half: float, height: float, poly: Array
    ) -> None:
        self.middle, self.half, self.poly = middle, half, poly
        self.wide = float(np.arcsinh(height / half))
        self.k = np.arange(len(poly))[:, None]
        # Bounds of the size of each derivative of the polynomial on the ring
        size = np.abs(poly)[:, None] * np.cosh(self.k * self.wide)
        self.sizes = [
            float(np.sum(size * self.k**j)) * (1 + 1e-12) for j in range(5)
        ]

    @property
    def radius(self) -> float:
        """Half the width of the ellipse."""
        return self.half * float(np.cosh(self.wide))

    @property
    def height(self) -> float:
        return self.half * float(np.sinh(self.wide))

    def is_inside_its_domain(self) -> bool:
        """Whether ``b`` and its log are analytic inside the ring."""
        return self.height < 3.1 or self.middle - self.radius > 1.0

    def along(self, t: Array, half: float) -> Any:
        """The discs of the log of the scale, of ``b`` and of its log, with
        their three derivatives, on the arcs of the angles pi ``t``, ``half``
        to each side; and how far that reaches."""
        reach = np.pi * half * (1.0 + 1e-12)
        at = self.wide + 1j * np.pi * t
        up, down = np.exp(self.k * at), np.exp(-self.k * at)
        cosh, sinh = 0.5 * (up + down), 0.5 * (up - down)
        f = []
        for j in range(4):
            wave = sinh if j % 2 else cosh
            mid = np.sum(self.poly[:, None] * self.k**j * wave, axis=0) * (
                1j**j
            )
            f.append(_Disc(mid, _TRUST * self.sizes[j]))
        f[3].far = f[3].off + reach * self.sizes[4]
        for j in (2, 1, 0):
            f[j] = f[j].over(f[j + 1], reach)
        # v and its derivatives
        top = self.radius * (1.0 + 1e-12)
        c, s = self.half * np.cosh(at), self.half * np.sinh(at)
        lost = _TRUST * (np.abs(self.middle) + top)
        moves = np.minimum(np.abs(s) + reach * top + lost, top)
        v = [_Disc(x, lost) for x in (self.middle + c, 1j * s, -c, -1j * s)]
        # Bounds of the derivatives of b over the arc (Lemma 2)
        x = v[0].mid.real
        room = reach * moves + lost
        low, high = x - room, x + room
        close = np.cos(0.5 * self.height) if self.height < 3.1 else 0.0
        close = np.maximum(close, np.tanh(0.5 * np.maximum(low, 0.0)))
        rise = 1.0 / (1.0 + np.exp(-high)) / close
        two = rise / (1.0 + np.exp(low)) / close
        three, four = two / close, 2.0 * two / close**2
        fourth = (
            four * moves**4
            + 6.0 * three * moves**2 * top
            + two * (3.0 * top**2 + 4.0 * moves**2)
            + rise * top
        )
        g = _grown(v[0])
        square = v[1] * v[1]
        b = [
            g[0],
            g[1] * v[1],
            g[2] * square + g[1] * v[2],
            g[3] * (square * v[1])
            + 3.0 * (g[2] * (v[1] * v[2]))
            + g[1] * v[3],
        ]
        b[3].far = b[3].off + reach * fourth
        for j in (2, 1, 0):
            b[j] = b[j].over(b[j + 1], reach)
        return f, b, _logs_of(b, fourth, reach), reach


def _logs_of(b: "list[_Disc]", fourth: Array, reach: float) -> "list[_Disc]":
    """The log of ``b`` and its derivatives, from those of ``b``."""
    one = b[0].inverse()
    q = [x * one for x in b[1:]]
    square = q[0] * q[0]
    e = [
        _Disc(np.log(b[0].mid)),
        q[0],
        q[1] + square * -1.0,
        q[2] + (q[0] * q[1]) * -3.0 + (square * q[0]) * 2.0,
    ]
    e[0].off = b[0].off * one.most + _TRUST * (1.0 + e[0].size)
    m = [x.most for x in q]
    last = (
        fourth * one.most
        + 4.0 * m[2] * m[0]
        + 3.0 * m[1] ** 2
        + 12.0 * m[1] * m[0] ** 2
        + 6.0 * m[0] ** 4
    )
    e[3].far = e[3].off + reach * last
    for j in (2, 1, 0):
        e[j] = e[j].over(e[j + 1], reach)
    return e


# Round the ring
# --------------


def _from_0(p: Array, q: Array) -> Array:
    """How far the segment from ``p`` to ``q`` stays from 0."""
    way = q - p
    share = -np.real(np.conj(way) * p) / np.maximum(np.abs(way) ** 2, 1e-300)
    return np.abs(p + np.clip(share, 0.0, 1.0) * way)


def _scale_within(found: _Found, reach: float, r: Any) -> Array:
    """How far the best scale is from the polynomial at most, all along each
    arc; not a number where it is not shown to be within ``r`` (Theorem 2)."""
    second = 0.5 * reach**2
    value, slope, bend = found.a
    a = value.size + value.off + (slope.size + slope.off) * reach
    a = a + second * bend
    value, slope, bend = found.b
    step = slope.mid * reach
    b = _from_0(value.mid - step, value.mid + step)
    b = b - 1.01 * (value.off + slope.off * reach + second * bend)
    third = 0.505 * found.third
    b = np.where(b > 0, b, np.nan)
    known = 1.01 * a + third * r**2 < b * r
    less = np.minimum(r, 2.02 * a / b)
    less = np.where(1.01 * a + third * less**2 < b * less, less, r)
    return np.where(known, less, np.nan)


class _Arcs(NamedTuple):
    """Arcs that are settled: their middles, and at both their ends the slope
    along the ring and the bend in the scale, on the line of each arc."""

    t: Array
    h: "tuple[Array, Array]"
    b: "tuple[Array, Array]"


def _turning(t: Array, ends: "tuple[Array, Array]", axis: complex) -> float:
    """How often the lines of the arcs turn round 0, in half turns, from the
    axis back to it."""
    order = np.argsort(t)
    first, last = ends[0][order], ends[1][order]
    points = np.column_stack([first, last]).ravel()

    def on_axis(z: complex) -> complex:
        return axis * np.sign((z / axis).real)

    points = np.concatenate(
        [[on_axis(points[0])], points, [on_axis(points[-1])]]
    )
    return float(np.sum(np.angle(points[1:] / points[:-1]))) / np.pi


def turns(
    d: Shares, ring: Ring, arcs: int, most: int
) -> "tuple[int | None, str, int]":
    """The number of level points inside the ring (Theorem 3), or ``None`` and
    why it is not known; and how many arcs were looked at, ``most`` of them
    allowed."""
    if not ring.is_inside_its_domain():
        return None, "too high a ring", 0
    t, half = (np.arange(arcs) + 0.5) / arcs, 0.5 / arcs
    r, used = None, 0
    done: "list[_Arcs]" = []
    turn = high = np.zeros(1)
    for _ in range(_ROUNDS):
        used += len(t)
        if used > most:
            return None, "too much work", used
        f, b, e, reach = ring.along(t, half)
        found, r = _along(d, f, b, e, reach, r)
        off = _scale_within(found, reach, r)
        value, slope, bend = found.h
        step = slope.mid * reach
        h = (value.mid - step, value.mid + step)
        room = value.off + slope.off * reach + 0.5 * reach**2 * bend
        room = 1.01 * (room + off * found.moves)
        tilt = np.abs(e[0].mid.imag) + e[0].far
        ok = (_from_0(*h) > room) & (tilt < 1.5)
        if ok.any():
            step = found.b[1].mid * reach
            ends = (found.b[0].mid - step, found.b[0].mid + step)
            done.append(
                _Arcs(
                    t[ok],
                    (h[0][ok], h[1][ok]),
                    (ends[0][ok], ends[1][ok]),
                )
            )
            turn = np.maximum(turn, np.max(found.turn[:, ok], axis=1))
            high = np.maximum(high, np.max(found.high[:, ok], axis=1))
        t = t[~ok]
        if not len(t):
            break
        half *= 0.5
        t = np.concatenate([t - half, t + half])
    else:
        return None, "an arc could not be settled", used
    if np.any((turn > 1.57) & (high > 1.0)):
        return None, "a hazard turns too far", used
    at = np.concatenate([x.t for x in done])
    scale, level = (
        _turning(
            at,
            (
                np.concatenate([ends(x)[0] for x in done]),
                np.concatenate([ends(x)[1] for x in done]),
            ),
            axis,
        )
        for ends, axis in ((_b_of, 1.0), (_h_of, 1j))
    )
    if round(scale) != 0 or abs(level - round(level)) > 1e-6:
        return None, "more than one scale", used
    # (the ring itself turns once)
    return round(level) - 1, "", used


def _b_of(x: _Arcs) -> "tuple[Array, Array]":
    return x.b


def _h_of(x: _Arcs) -> "tuple[Array, Array]":
    return x.h


def signs(d: Shares, b: Array, f: Array) -> Array:
    """The sign of the slope of the curve at each ``b``, where the log of the
    best scale is about ``f``; 0 where it is not shown."""
    none, one = _Disc(np.zeros(len(b))), _Disc(np.ones(len(b)))
    log = _Disc(np.log(b))
    log.off = _TRUST * (1.0 + log.size)
    log.far = log.off
    found, r = _along(
        d,
        [_Disc(f), none, none, none],
        [_Disc(b), one, none, none],
        [log, _Disc(b).inverse(), none, none],
        0.0,
        np.full(len(b), 0.02),
    )
    off = _scale_within(found, 0.0, r)
    value = found.h[0]
    known = value.size > 1.01 * (value.off + off * found.moves)
    return np.where(known, np.sign(value.mid), 0.0).astype(int)


# From end to end
# ---------------


def _v_of(b: Any) -> Any:
    return b + np.log(-np.expm1(-b))


def _b_at(v: Any) -> Any:
    return np.logaddexp(0.0, v)


#: Points that the polynomial is fitted through, and its coefficients; the
#: arcs of a new ring; and the arcs that one ring may take
_FIT, _TERMS, _ARCS, _FOR_ONE = 32, 16, 16, 260
#: More points of the axis, where fewer level points were seen than there are
_MORE = (0, 40)
#: The heights of the rings that are tried, in ``v`` (more at large ``b``);
#: after what a flatter one is of no use; and how many times as far as it
#: starts a stretch can end
_HEIGHTS, _LONG = (0.4, 0.12), 8.0
_NO_USE = ("", "no scale", "too much work", "not all were seen")
#: How often a stretch is cut in two, at most, and the narrowest one
_CUTS, _NARROW = 14, 0.1
#: From where on a stretch that a ring does not settle is left to the fine
#: strips as it is, with all that is beyond it
_FAR = 20.0
#: The least share of a stretch, beside points without a best scale, that is
#: tried by itself
_BESIDE = 0.05


class _Stretches:
    """The search: the points of the axis that were looked at, with the sign
    of the slope at each, and the rings that were counted."""

    def __init__(self, curve: Curve) -> None:
        self.curve, self.shares = curve, Shares(curve)
        self.b = np.empty(0)
        self.sign = np.empty(0, dtype=int)
        self.rings: "list[tuple[float, float, int]]" = []
        self.used = 0
        #: Where the last ring found no best scale, of the points it is fitted
        #: through
        self.no_scale = np.empty(0)

    def best(self, b: Array) -> Array:
        """About the log of the best scale."""
        f = follow(self.curve, b).log_k
        if not self.shares.all_late:
            f = f - np.log(b)
        for _ in range(2):
            first, second = self.shares.slope(f, b)
            step = first / second
            f = np.where(np.abs(step) < 0.1, f - step, f)
        return f

    def look(self, b: Array, f: "Array | None" = None) -> None:
        """The signs at some more points."""
        f = self.best(b) if f is None else f
        there = np.isfinite(f)
        sign = signs(self.shares, b[there], f[there])
        self.used += len(b)
        known = sign != 0
        at, first = np.unique(
            np.concatenate([self.b, b[there][known]]), return_index=True
        )
        self.b = at
        self.sign = np.concatenate([self.sign, sign[known]])[first]

    def changes(self) -> "list[tuple[float, float, int]]":
        """The pieces that the sign changes on, with that at their end."""
        at = np.flatnonzero(self.sign[1:] != self.sign[:-1])
        return [
            (float(self.b[i]), float(self.b[i + 1]), int(self.sign[i + 1]))
            for i in at
        ]

    def seen(self, low: float, high: float) -> int:
        """How many of them lie between the two."""
        return sum(low <= a and b <= high for a, b, _ in self.changes())

    def ring(self, low: float, high: float, height: float) -> "Ring | None":
        """A ring about a stretch of ``v``, with the polynomial from the best
        scales on the stretch and then on the ring itself."""
        middle, half = 0.5 * (low + high), 0.5 * (high - low)
        angles = np.pi * (np.arange(_FIT) + 0.5) / _FIT
        k = np.arange(_FIT)[:, None]
        b = _b_at(middle + half * np.cos(angles))
        f = self.best(b)
        self.used += _FIT
        self.no_scale = b[~np.isfinite(f)]
        if len(self.no_scale):
            return None
        self.look(b, f)
        wide = np.arcsinh(height / half)
        poly = 2.0 / _FIT * np.sum(f * np.cos(k * angles), axis=1)
        poly[0] *= 0.5
        z = np.cosh(k[:_TERMS] * (wide + 1j * angles))
        on = np.sum(poly[:_TERMS, None] * z, axis=0)
        v = middle + half * np.cosh(wide + 1j * angles)
        right = v.real > 0
        b = np.where(right, v, 0) + np.log(
            1.0 + np.exp(np.where(right, -v, v))
        )
        for _ in range(7):
            first, second = self.shares.slope(on, b)
            step = first / second
            size = float(np.max(np.abs(step)))
            if not size < 3.0:
                return None
            on = on - step
            if size < 1e-10:
                break
        up = np.sum((on * np.exp(-1j * k * angles)).real, axis=1) / _FIT
        down = np.sum((on * np.exp(1j * k * angles)).real, axis=1) / _FIT
        grown = np.exp(k[:, 0] * wide)
        poly = 2.0 * (up * grown + down / grown) / (grown**2 + grown**-2.0)
        poly[0] = up[0]
        return Ring(middle, half, height, poly[:_TERMS])

    def settle(self, low: float, high: float, height: float) -> str:
        """``""`` where each level point inside a ring about the stretch of
        ``v`` was seen, and else why not."""
        ring = self.ring(low, high, height)
        if ring is None:
            return "no scale" if len(self.no_scale) else "no polynomial"
        n, why, used = turns(self.shares, ring, _ARCS, _FOR_ONE)
        self.used += used
        if n is None:
            return why
        # (a little less than the ring reaches)
        ends = _b_at(
            ring.middle + ring.radius * np.array([-1.0, 1.0]) * (1 - 1e-9)
        )
        first, last = float(ends[0]), float(ends[1])
        self.look(ends)
        for more in _MORE:
            if more:
                v = np.linspace(low, high, more + 2)
                self.look(_b_at(v))
            if self.seen(first, last) == n:
                self.rings.append((first, last, n))
                return ""
        return "not all were seen"

    def checked(
        self, low: float, high: float, failed: "list[tuple[float, float]]"
    ) -> "tuple[Any, Any] | None":
        """The pieces that hold a peak and the stretches left (from those of
        ``v`` that ``failed``), once the rings and those are shown to reach
        from ``low`` to ``high``, and each ring to hold as many changes of the
        sign as level points, with all the points that were looked at."""
        spare = [
            (max(float(_b_at(a)), low), min(float(_b_at(b)), high))
            for a, b in failed
        ]
        self.look(np.unique([low, high, *np.ravel(spare)]))
        # (each end at a point where the sign is known, or the next beyond it)
        known = np.unique([low, high, *self.b])
        known = known[(known >= low) & (known <= high)]
        left: "list[tuple[float, float]]" = []
        for a, b in sorted(spare):
            first = float(known[np.searchsorted(known, a, "right") - 1])
            last = float(known[np.searchsorted(known, b, "left")])
            if left and first <= left[-1][1]:
                first, before = left.pop()
                last = max(last, before)
            left.append((first, last))
        # (a ring reaches beyond the two ends: which side is each change on?)
        if any(a < x < b for a, b, _ in self.changes() for x in (low, high)):
            return None
        end = low
        spans = [(a, b, None) for a, b in left]
        for first, last, n in sorted(
            [*self.rings, *spans], key=lambda x: x[:2]
        ):
            if first > end:
                return None
            if n is not None and self.seen(first, last) != n:
                return None
            end = max(end, last)
        if end < high:
            return None
        peaks = tuple(
            (a, b)
            for a, b, sign in self.changes()
            if sign < 0
            and low <= a
            and b <= high
            and not any(p <= a and b <= q for p, q in left)
        )
        return peaks, tuple(left)

    def cut(self, low: float, high: float) -> float:
        """Where a stretch of ``v`` that is not settled is cut in two."""
        if low < 4.0 and high > 20.0:
            return float(np.clip(0.25 * high, 5.0, 12.0))
        if low >= 4.0 and high > 2.5 * low:
            return float(min(np.sqrt(low * high), _LONG * low))
        return low + 0.47 * (high - low)


class Between(NamedTuple):
    """What the rings showed: for each peak a piece of the curve that holds
    that peak and no other level point; the stretches that they say nothing
    of, at whose ends the curve is not level, and which hold none of these;
    and the work, in arcs and points times rows."""

    peaks: "tuple[tuple[float, float], ...]"
    left: "tuple[tuple[float, float], ...]"
    work: int


def between(curve: Curve, low: float, high: float, most: int) -> Between:
    """The peaks of the curve with ``b`` from ``low`` (above 0) to ``high``,
    with rings that take ``most`` work (Theorem 4)."""
    search = _Stretches(curve)
    rows = len(curve.n)
    left = [(0, float(_v_of(low)), float(_v_of(high)), 0)]
    failed: "list[tuple[float, float]]" = []
    far = np.inf
    with np.errstate(all="ignore"):
        while left:
            # (those first that come of the fewest rings that did not settle)
            left.sort(reverse=True)
            tries, a, b, cuts = left.pop()
            enough = search.used * rows > most or cuts > _CUTS
            if enough or b - a < _NARROW or a >= far:
                failed.append((a, b))
                continue
            why = "too long"
            scale = float(np.clip(0.25 * a, 1.0, 5.0))
            for height in _HEIGHTS if b < _LONG * max(a, 5.0) else ():
                height = min(height * scale, 0.4 * (b - a))
                why = search.settle(a, b, height)
                if why in _NO_USE:
                    break
            if why == "no scale":
                # (the best one is 0 up to somewhere, or from there on: these
                # points are left out, and what they reach to)
                there = _v_of(search.no_scale)
                lower, upper = float(np.min(there)), float(np.max(there))
                if upper - lower > 0.5 * (b - a):
                    failed.append((lower, upper))
                    for x, y in ((a, lower), (upper, b)):
                        done = y - x < _BESIDE * (b - a)
                        if y > x and done:
                            failed.append((x, y))
                        elif y > x:
                            left.append((tries + 1, x, y, cuts + 1))
                    continue
            if why and why != "too long" and a > _FAR:
                failed.append((a, b))
                far = a
            elif why:
                tries += why != "too long"
                middle = search.cut(a, b)
                left.append((tries, a, middle, cuts + 1))
                left.append((tries, middle, b, cuts + 1))
        found = search.checked(low, high, failed)
    if found is None:
        return Between((), ((low, high),), search.used * rows)
    return Between(*found, search.used * rows)
