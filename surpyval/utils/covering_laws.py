r"""The laws of :mod:`surpyval.utils.covering_proof`: a ceiling on the
log-likelihood of units seen through windows, over a cell of parameter values
that may reach to infinity.

A unit was first watched at ``l`` (minus infinity: from the start), was still
running at ``s``, had failed by ``e`` (infinite: still running) and would only
be known of if it failed by ``r``. Its log-likelihood is

.. math::
    \log P(s, e) - \log P(l, r),

or, for a failure at ``s = e``, the log of the density there less the last
term. All ages are on [0, 1].

Coordinates
-----------
Each law has coordinates, a linear predictor :math:`\mu = x'k` for each unit
and one number ``b >= 0`` for the spread, in which each term is convex or
concave and has a limit wherever the law can run off to:

- *Logistic*, :math:`z = \mu + b v`. With :math:`\zeta(z) = \log(1 + e^z)` and
  :math:`J(b)` the log of the integral of :math:`e^{b v}` over ``(A, B)``,

  .. math::
      \log P(A, B) = \mu + \log b + J(b) - \zeta(z_A) - \zeta(z_B).

  In a window with two ends :math:`\mu + \log b` cancels.
- *Weibull, Gumbel*, :math:`\mu + b v` the log hazard. With
  :math:`H(A, B)` the hazard from ``A`` to ``B``, whose log
  :math:`t = \mu + J(b)` is convex,

  .. math::
      \log P(s, e) - \log P(l, r) = -H(l, s) + \log(1 - e^{-H(s, e)})
      - \log(1 - e^{-H(l, r)}).

- *Normal, LogNormal*, :math:`\mu = b^2 m`, in :math:`q = b^2` in place of
  ``b``: the density is :math:`\exp(-q v^2/2 - \mu v)` over its integral, and
  the log of such an integral is convex in :math:`(\mu, q)`.

Ceilings
--------
A cell is the convex hull of its corners, some of them at infinity: those are
directions, along which the cell goes on for ever. A linear function is above
the log-likelihood on the whole cell where it is above each term:

- a concave term lies below its tangent plane at any point;
- a convex term lies below the plane through its values at the finite corners,
  with its steepest slope along each direction (its recession function).

What is neither is put together from the two:

- :math:`-\log(1 - e^{-H})` is :math:`-t + \chi(H)`, with
  :math:`\chi(H) = -\log((1 - e^{-H})/H)` concave and rising with a slope
  :math:`c \le 1/2`. So it is at most :math:`-t` at its tangent and
  :math:`\chi_0 + c (H - H_0)`; and :math:`c H(l, r) - H(l, s)` is
  :math:`c H(s, r) - (1 - c) H(l, s)`, convex and concave. Or it is at most
  its value at the tangent of :math:`t`, as it falls with :math:`t`, which is
  convex.
- :math:`\log(1 - e^{-H})` is concave in :math:`t` and rises with it, so it is
  below its tangent in :math:`t`, and that is convex.
- The hazard of a Normal, :math:`b h(z)` with ``h`` convex, is at least
  :math:`(h_0 - h_0' z_0)\, b + h_0'\, b z` whatever :math:`z_0` is, and
  :math:`b z = \mu + q v` is linear. So a unit that ran on from ``l`` to ``s``
  adds at most :math:`-(I_0 \sqrt q + I_1 \mu + I_2 q)`, and
  :math:`-\sqrt q` is convex. This is finite where the law spreads out for
  ever, ``q`` to 0.
- A chance is at most 1, so its log is at most 0.

Each tangent may be taken at any point and stays a ceiling. ``ceilings`` gives
the planes that touch at one, first; and where the cell goes on for ever others
that do not rise along its directions, which a tangent can do by a hair.

Rounding
--------
Each ceiling is raised by a bound on the rounding of its terms. Along a
direction the planes' slopes have to be at most 0. Those of the second kind
are sums of numbers none of which is above 0, each a whole number times a
predictor that is computed exactly from the covariates, so that what cancels
cancels exactly.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.special import erfcx, expit, log_ndtr, ndtr

Array = npt.NDArray

_EPS = float(np.finfo(float).eps)
#: The rounding of a sum of terms, as a share of their size.
_LOST = 1e3 * _EPS
#: What stands for a ceiling that a row does not give.
_NONE = 1e200
#: The log of the most hazard at which a tangent to it is taken: a unit with
#: more has next to no chance as it is, and a steeper plane helps no one.
_HELD = 3.0
_ROOT = float(np.sqrt(2.0))
_LOG_ROOT_2PI = 0.5 * float(np.log(2.0 * np.pi))


def _softplus(z: Array) -> Array:
    return np.logaddexp(0.0, z)


def _share(x: Array) -> tuple[Array, Array]:
    """:math:`\\log((1 - e^{-x})/x)` for ``x >= 0``, and minus its slope."""
    small = x < 1e-3
    y = np.where(small, 1.0, x)
    value = np.where(small, x * (x / 24 - 0.5), np.log(-np.expm1(-y) / y))
    slope = np.where(
        small, 0.5 - x / 12, 1 / y - 1 / np.expm1(np.minimum(y, 700))
    )
    return value, slope


def _chi(H: Array) -> tuple[Array, Array]:
    """:math:`\\chi(H)` and its slope."""
    value, slope = _share(H)
    return -value, slope


def _stretch(A: Array, B: Array, b: Any) -> tuple[Array, Array]:
    """The log of the integral of :math:`e^{b v}` over ``(A, B)``, ``A`` minus
    infinity or not, and the mean of ``v`` under it."""
    b = np.asarray(b, dtype=float)
    known = np.isfinite(A)
    width = np.where(known, B - np.where(known, A, 0), 1.0)
    some = width > 0
    value, slope = _share(b * width)
    log = np.log(np.where(some, width, 1))
    out = np.where(known, b * B + np.where(some, log + value, 0), 0.0)
    mean = np.where(known, B - np.where(some, width * slope, 0), 0.0)
    return (
        np.where(known, out, b * B - np.log(b)),
        np.where(known, mean, B - 1 / b),
    )


def _spread(A: Array, B: Array, b: Any) -> Array:
    """The variance of ``v`` there. It falls as ``b`` grows."""
    b = np.asarray(b, dtype=float)
    known = np.isfinite(A)
    width = np.where(known, B - np.where(known, A, 0), 1.0)
    x = b * width
    small = x < 0.1
    y = np.where(small, 1.0, x)
    out = 1 / y**2 - 1 / (4 * np.sinh(np.minimum(y, 600) / 2) ** 2)
    # (the next term is below 1e-17)
    w = np.where(small, x * x, 0.0)
    near = 1 / 12 - w * (1 / 240 - w * (1 / 6048 - w * (1 / 172800)))
    out = np.where(small, near + w**4 / 5322240, out)
    return np.where(known, width**2 * out, 1 / b**2)


def _failing(H: Array) -> Array:
    """The slope of :math:`\\log(1 - e^{-H})` in the log of ``H``."""
    H = np.minimum(H, 700.0)
    return np.where(H < 1e-8, 1 - H / 2, H / np.expm1(H))


def _known(least: Array, most: Array) -> tuple[Array, Array]:
    """Two bounds, none where one is not a number: a sum or a product of
    bounds that has no value (infinity less infinity, or 0 times it) says
    nothing. Every bound of a slope passes through here."""
    unknown = np.isnan(least) | np.isnan(most)
    return (
        np.where(unknown, -np.inf, least),
        np.where(unknown, np.inf, most),
    )


def _wide(x: Array) -> Array:
    """A row's number, the same at every corner of a cell."""
    return x[:, None, :]


class Law:
    """The distinct rows of the data under one law. The arrays of a method
    are ``mu`` and ``b`` at the corners of some cells, ``(cells, corners,
    rows)`` and ``(cells, corners)``, and ``fin`` whether a corner is a point
    (else a direction)."""

    def __init__(
        self,
        X: Array,
        l: Array,
        s: Array,
        e: Array,
        r: Array,
        n: Array,
    ) -> None:
        ends = np.column_stack([l, s, e, r])
        # a row that fills its window says nothing
        says = (s == e) | (s != l) | (e != r)
        every = np.column_stack([X, ends])[says]
        rows, at = np.unique(every, axis=0, return_inverse=True)
        self.n = np.bincount(np.ravel(at), np.asarray(n, float)[says])
        self.X = rows[:, :-4]
        self.l, self.s, self.e, self.r = rows[:, -4:].T
        #: The different rows of covariates, and which each unit has.
        self.G, g = np.unique(self.X, axis=0, return_inverse=True)
        self.g = np.ravel(g)
        self.exact = self.s == self.e
        self.late, self.seen = np.isfinite(self.l), np.isfinite(self.s)
        self.found, self.ends = np.isfinite(self.e), np.isfinite(self.r)
        self.S = np.where(self.seen, self.s, 0.0)
        self.E = np.where(self.found, self.e, 0.0)
        self.R = np.where(self.ends, self.r, 0.0)
        self.L = np.where(self.late, self.l, 0.0)
        self.total = float(self.n.sum())
        self.setup()

    def setup(self) -> None:
        """What a law works out once."""

    # -- the log-likelihood ---------------------------------------------------

    def rows(self, mu: Array, b: Array) -> Array:
        """What each row adds."""
        raise NotImplementedError

    def slopes(self, mu: Array, b: Array) -> tuple[Array, Array]:
        """Its slopes in ``mu`` and ``b``."""
        raise NotImplementedError

    def value(self, at: Array) -> Array:
        """The log-likelihood at the points ``at``, one a line."""
        at = np.atleast_2d(at)
        return self.rows(at[:, :-1] @ self.X.T, at[:, -1:]) @ self.n

    def gradient(self, at: Array) -> Array:
        """Its slope at a point."""
        by_mu, by_b = self.slopes(self.X @ at[:-1], at[-1])
        return np.r_[self.X.T @ (self.n * by_mu), self.n @ by_b]

    def bend(self, at: Array) -> Array:
        """Its second derivative there, from the slopes: it places cells and
        steps, and proves nothing."""
        size = np.maximum(np.abs(at), 1e-3 * np.max(np.abs(at)))
        out = np.zeros((at.size, at.size))
        for j in range(at.size):
            step = np.zeros(at.size)
            step[j] = 1e-5 * size[j]
            rise = self.gradient(at + step) - self.gradient(at - step)
            out[j] = rise / (2 * step[j])
        return 0.5 * (out + out.T)

    def noise(self, at: Array) -> Array:
        """By how much rounding can move the value at the points ``at``."""
        at = np.atleast_2d(at)
        far = np.max(np.abs(at[:, :-1] @ self.G.T), -1) + at[:, -1]
        return _LOST * self.total * (3 + far)

    def above(self, at: Array, S: Array, R: float) -> Array | None:
        """A matrix above the second derivative at every point ``at + S w``
        with ``w`` no longer than ``R``; ``None`` where the law has none."""
        return None

    # -- cells ----------------------------------------------------------------

    def ceilings(
        self,
        mu: Array,
        b: Array,
        fin: Array,
        weight: Array,
    ) -> list[Array]:
        """Planes above the log-likelihood on each cell, by their values at its
        corners and slopes along its directions: first that of the tangents at
        the point with the ``weight`` of each corner."""
        raise NotImplementedError

    def curve(self, mu: Array, b: Array, mu0: Array, b0: Array) -> Array:
        """The second derivative of what is under tangents, in the weights of
        the corners, near enough to step by."""
        raise NotImplementedError

    def chords(self, mu0: Array, b0: Array) -> tuple[Callable, Callable]:
        """The parts under chords, near enough to choose where to cut a cell:
        their values at ``(mu, b)`` and slopes along ``(mu, b)``."""
        raise NotImplementedError

    # -- slopes over a whole cell ---------------------------------------------

    def slope_ranges(
        self, low: Array, high: Array, b0: Array, b1: Array
    ) -> tuple[Array, Array, Array, Array]:
        """The least and the most that each row's slope in ``mu``, and that in
        ``b``, can be on each cell, its ``mu`` between ``low`` and ``high``
        (infinite for one that runs off) and ``b`` between ``b0`` and ``b1``;
        infinite where that is not known. Every age is at least 0."""
        raise NotImplementedError

    def tails(
        self, side: Array, high: Array, b0: Array, b1: Array
    ) -> tuple[Array, Array]:
        """How the slope along a direction goes that leaves ``b`` alone and
        moves each group's predictor to infinity on its ``side`` (1, -1, or 0
        for a group that stays). By group ``g`` the slope is
        :math:`\\sum_g |x_g'd|\\, e^{-|\\mu_g|} c_g`: the least and the most
        that :math:`c_g` can be on each cell. ``high`` is the most that
        :math:`-|\\mu_g|` is there. (Minus infinity where the group's
        likelihood falls for ever.)"""
        none = np.full(side.shape, -np.inf)
        return none, none

    def _slopes_at(self, mu: Array, b: Array) -> tuple[Array, Array]:
        """The slope at one point a cell, in ``k`` and in ``b``."""
        by_mu, by_b = self.slopes(mu, b[:, None])
        return (by_mu * self.n) @ self.X, by_b @ self.n

    def _by_group(self, x: Array) -> Array:
        """The sum of the rows' numbers over each group."""
        out = np.zeros(x.shape[:-1] + (len(self.G),))
        for g in range(len(self.G)):
            out[..., g] = x[..., self.g == g] @ self.n[self.g == g]
        return out

    def _middle(
        self, mu: Array, b: Array, weight: Array
    ) -> tuple[Array, Array]:
        """The point with these weights."""
        mu0 = np.einsum("cv,cvm->cm", weight, mu)
        return mu0, np.einsum("cv,cv->c", weight, b)

    def _summed(
        self,
        rows: Array,
        mu: Array,
        b: Array,
        fin: Array,
        size: Array,
    ) -> Array:
        """The planes of the ``rows`` together, raised by what rounding can
        hide: a share of each number and of ``size``, that of the terms each
        row's was made of."""
        near = np.where(np.isfinite(rows), rows, _NONE)
        out = near @ self.n
        lost = _LOST * (np.abs(near) @ self.n + size @ self.n)
        if fin.all():
            return out + lost
        # along a direction that leaves the spread alone each slope is exact
        # in sign: a sum of such, none above 0, is not above 0
        sure = ~fin & (b == 0) & (near <= 0).all(-1)
        return np.where(sure, np.minimum(out, 0.0), out + lost)


class Logistic(Law):
    """``z = mu + b v`` with the logistic law."""

    def setup(self) -> None:
        # the softplus terms: of which row, at which age, how often
        terms: dict[tuple[int, float], float] = {}
        size = self.n.size
        self.lead, self.age = np.zeros(size), np.zeros(size)

        def add(i: int, v: float, w: float) -> None:
            terms[i, v] = terms.get((i, v), 0.0) + w

        logs = np.zeros(size)
        for i in range(size):
            for A, B, sign in (
                (self.s[i], self.e[i], 1.0),
                (self.l[i], self.r[i], -1.0),
            ):
                if A == B:
                    self.age[i] += sign * A
                if np.isfinite(A):
                    add(i, A, -sign)
                if np.isfinite(B):
                    self.lead[i] += sign
                    add(i, B, -sign)
                    if np.isfinite(A):
                        logs[i] += sign
                    else:
                        self.age[i] += sign * B
        terms = {key: w for key, w in terms.items() if w}
        keys = sorted(terms)
        self.i = np.array([key[0] for key in keys], dtype=int)
        self.v = np.array([key[1] for key in keys])
        self.w = np.array([terms[key] for key in keys])
        self.many = self.n[self.i] * self.w
        self.flat = self.w < 0
        # the first term of each row, and which rows have one
        self.first = np.searchsorted(self.i, np.arange(size))
        self.some = np.bincount(self.i, minlength=size) > 0
        # how many rows have log b left over (never below 0: a window with
        # two ends has a range with two)
        self.logs, self.log_b = logs, float(self.n @ logs)
        self.up = self.seen & self.found & ~self.exact
        self.down = self.late & self.ends

    def _z(self, mu: Array, b: Array) -> Array:
        return mu[..., self.i] + b[..., None] * self.v

    def _by_row(self, x: Array) -> Array:
        """The sum over each row's terms."""
        if not self.i.size:
            return np.zeros(x.shape[:-1] + (self.n.size,))
        at = np.minimum(self.first, self.i.size - 1)
        out = np.add.reduceat(x, at, axis=-1)
        return np.where(self.some, out, 0.0)

    def rows(self, mu: Array, b: Array) -> Array:
        z = mu[..., self.i] + b * self.v
        out = mu * self.lead + b * self.age
        out = out + self._by_row(self.w * _softplus(z))
        out = out + np.where(self.logs != 0, self.logs * np.log(b), 0.0)
        up = _stretch(self.S, np.where(self.up, self.E, self.S), b)[0]
        down = _stretch(self.L, np.where(self.down, self.R, self.L), b)[0]
        out = out + np.where(self.up, up, 0.0)
        return out - np.where(self.down, down, 0.0)

    def slopes(self, mu: Array, b: Array) -> tuple[Array, Array]:
        p = self.w * expit(mu[..., self.i] + b * self.v)
        up = _stretch(self.S, np.where(self.up, self.E, self.S), b)[1]
        down = _stretch(self.L, np.where(self.down, self.R, self.L), b)[1]
        by_b = self.age + self._by_row(p * self.v)
        by_b = by_b + np.where(self.logs != 0, self.logs / b, 0.0)
        by_b = by_b + np.where(self.up, up, 0) - np.where(self.down, down, 0)
        return self.lead + self._by_row(p), by_b

    def above(self, at: Array, S: Array, R: float) -> Array | None:
        rows = np.column_stack([self.X[self.i], self.v])
        z = np.abs(rows @ at)
        far = R * np.linalg.norm(rows @ S, axis=1)
        side = R * float(np.linalg.norm(S[-1]))
        b = float(at[-1])
        if not b > side:
            return None
        # the density falls from 0 both ways
        most = np.where(self.w > 0, np.maximum(z - far, 0.0), z + far)
        out = (rows.T * (self.many * expit(most) * expit(-most))) @ rows
        n, up, down = self.n, self.up, self.down
        out[-1, -1] -= self.log_b / (b + side) ** 2
        out[-1, -1] += n[up] @ _spread(self.s[up], self.e[up], b - side)
        out[-1, -1] -= n[down] @ _spread(self.l[down], self.r[down], b + side)
        return out

    def ceilings(
        self, mu: Array, b: Array, fin: Array, weight: Array
    ) -> list[Array]:
        mu0, b0 = self._middle(mu, b, weight)
        B, F, B0 = b[..., None], fin[..., None], b0[:, None]
        z, z0 = self._z(mu, b), self._z(mu0, b0)
        up, flat = ~self.flat, self.flat
        chord = np.where(F, _softplus(z[..., up]), np.maximum(z[..., up], 0))
        base = B * self.age
        # log b at its tangent, with the windows' and the ranges' integrals
        base = base + self.logs * (B / _wide(B0) + F * _wide(np.log(B0) - 1))
        if self.up.any():
            E = np.where(self.up, self.E, self.S)
            rise = np.where(F, _stretch(self.S, E, B)[0], B * E)
            base = base + np.where(self.up, rise, 0.0)
        if self.down.any():
            R = np.where(self.down, self.R, self.L)
            J0, mean = _stretch(self.L, R, B0)
            fall = B * _wide(mean) + F * _wide(J0 - mean * B0)
            base = base - np.where(self.down, fall, 0.0)
        size = np.abs(mu) + B
        size = size + F * _wide(np.abs(mu0) + B0 + np.abs(np.log(B0)))
        size = 4 * size + 3
        ray = np.where(F, 0.0, z[..., flat])
        rises, falls = (ray > 0).any(1), (ray < 0).any(1)
        out = []
        for touching in (True, False) if not fin.all() else (True,):
            p, q = expit(z0[:, flat]), expit(-z0[:, flat])
            if not touching:
                one, none = rises & ~falls, falls & ~rises
                p = np.where(one, 1.0, np.where(none, 0.0, p))
                q = np.where(one, 0.0, np.where(none, 1.0, q))
            # softplus(z) >= p z + the entropy of p
            entropy = -np.where(p > 0, p * np.log(p), 0)
            entropy = entropy - np.where(q > 0, q * np.log(q), 0)
            part = np.zeros(z.shape)
            slope = np.zeros(z.shape)
            part[..., up] = self.w[up] * chord
            slope[..., up] = self.w[up] * (z[..., up] > 0)
            part[..., flat] = self.w[flat] * (
                _wide(p) * z[..., flat] + F * _wide(entropy)
            )
            slope[..., flat] = self.w[flat] * _wide(p)
            rows = mu * self.lead + base + self._by_row(part)
            # (a chance is at most 1)
            here = np.einsum("cv,cvm->cm", weight, rows)
            rows = np.where(_wide((here > 0) & ~self.exact), 0.0, rows)
            if not fin.all():
                # (whole numbers times mu, exactly)
                exact = mu * (self.lead + self._by_row(slope))
                exact = np.where(_wide((here > 0) & ~self.exact), 0.0, exact)
                rows = np.where(~F & (B == 0), exact, rows)
            out.append(self._summed(rows, mu, b, fin, size))
        return out

    def slope_ranges(
        self, low: Array, high: Array, b0: Array, b1: Array
    ) -> tuple[Array, Array, Array, Array]:
        lo, hi, w, v = b0[:, None], b1[:, None], self.w, self.v
        less = expit(low[:, self.i] + lo * v)
        more = expit(high[:, self.i] + np.where(v > 0, hi * v, 0.0))
        least = np.where(w > 0, w * less, w * more)
        most = np.where(w > 0, w * more, w * less)
        out = [self.lead + self._by_row(x) for x in (least, most)]
        for x, b, wide, thin in (
            (least, hi, lo, hi),
            (most, lo, hi, lo),
        ):
            # (the means rise with b)
            by_b = self.age + self._by_row(x * v)
            by_b = by_b + np.where(self.logs != 0, self.logs / b, 0.0)
            E = np.where(self.up, self.E, self.S)
            up = _stretch(self.S, E, wide)[1]
            R = np.where(self.down, self.R, self.L)
            down = _stretch(self.L, R, thin)[1]
            out.append(
                by_b
                + np.where(self.up, up, 0.0)
                - np.where(self.down, down, 0.0)
            )
        return *_known(out[0], out[1]), *_known(out[2], out[3])

    def tails(
        self, side: Array, high: Array, b0: Array, b1: Array
    ) -> tuple[Array, Array]:
        """With :math:`p` the logistic function, a row's slope in ``mu`` is a
        whole number and a sum of :math:`w p(z)`; as :math:`p(z)` is
        :math:`e^z/(1 + e^z)`, and 1 less :math:`e^{-z}/(1 + e^{-z})`, what is
        left when the whole numbers cancel goes as :math:`e^{-|\\mu|}`."""
        way = side[:, self.g]
        whole = np.where(way > 0, self.lead + self._by_row(self.w), self.lead)
        to, v = way[:, self.i], self.v
        ends = np.exp(-to * b0[:, None] * v), np.exp(-to * b1[:, None] * v)
        most = np.maximum(*ends)
        # (1 + e^(-|z|) is between 1 and this)
        below = 1 + np.exp(high[:, self.g][:, self.i]) * most
        least = np.minimum(*ends) / below
        up = np.where(self.w > 0, self.w * least, self.w * most)
        down = np.where(self.w > 0, self.w * most, self.w * least)
        low, top = -self._by_row(down), -self._by_row(up)
        still = way == 0
        low = np.where(whole != 0, -np.inf, low)
        top = np.where(whole != 0, -np.inf, top)
        low, top = np.where(still, 0.0, low), np.where(still, 0.0, top)
        return _known(self._by_group(low), self._by_group(top))

    def curve(self, mu: Array, b: Array, mu0: Array, b0: Array) -> Array:
        z = self._z(mu, b)[..., self.flat]
        z0 = self._z(mu0, b0)[:, self.flat]
        k = self.many[self.flat] * expit(z0) * expit(-z0)
        down = self.down
        q = -self.log_b / b0**2
        q = q - _spread(self.l[down], self.r[down], b0[:, None]) @ self.n[down]
        out = np.einsum("cvm,cm,cwm->cvw", z, k, z)
        return out + q[:, None, None] * b[:, :, None] * b[:, None, :]

    def chords(self, mu0: Array, b0: Array) -> tuple[Callable, Callable]:
        i, v = self.i[~self.flat], self.v[~self.flat]
        w, up, n = self.many[~self.flat], self.up, self.n[self.up]

        def value(mu: Array, b: Array) -> Array:
            b = b[:, None]
            bent = _stretch(self.s[up], self.e[up], b)[0] * n
            return np.c_[_softplus(mu[:, i] + b * v) * w, bent]

        def slope(mu: Array, b: Array) -> Array:
            b = b[:, None]
            z = np.maximum(mu[:, i] + b * v, 0)
            return np.c_[z * w, b * self.e[up] * n]

        return value, slope


class Hazard(Law):
    """``mu + b v`` the log hazard: Weibull and Gumbel; and an Exponential,
    ``b`` held at 0 and ``v`` the age."""

    def setup(self) -> None:
        self.range = self.found & ~self.exact
        self.lived = self.s > self.l
        #: Found failed, and watched from the start.
        self.first = self.range & ~self.seen
        self.all_known = bool(self.exact.all())

    def _hazard(self, A: Array, B: Array, mu: Array, b: Array) -> Array:
        return np.where(A < B, np.exp(mu + _stretch(A, B, b)[0]), 0.0)

    @staticmethod
    def _log_failing(t: Array, H: Array) -> Array:
        """:math:`\\log(1 - e^{-H})`, ``t`` the log of ``H``."""
        near = np.where(H < 0.1, H, 0.1)
        return np.where(H < 0.1, t - _chi(near)[0], np.log(-np.expm1(-H)))

    def rows(self, mu: Array, b: Array) -> Array:
        out = np.where(self.exact, mu + b * self.S, 0.0)
        out = out - self._hazard(self.l, self.S, mu, b) * self.lived
        for on, A, B, sign in (
            (self.range, self.s, self.E, 1.0),
            (self.ends, self.l, self.R, -1.0),
        ):
            if on.any():
                t = mu + _stretch(A, B, b)[0]
                part = self._log_failing(t, np.exp(t))
                out = out + np.where(on, sign * part, 0.0)
        return out

    def slopes(self, mu: Array, b: Array) -> tuple[Array, Array]:
        ran, mean = self._ran(mu, b)
        by_mu = np.where(self.exact, 1.0, 0.0) - ran
        by_b = np.where(self.exact, self.S, 0.0) - ran * mean
        for on, A, B, sign in (
            (self.range, self.s, self.E, 1.0),
            (self.ends, self.l, self.R, -1.0),
        ):
            t, mean = _stretch(A, B, b)
            part = np.where(on, sign * _failing(np.exp(mu + t)), 0.0)
            by_mu, by_b = by_mu + part, by_b + part * np.where(on, mean, 0)
        return by_mu, by_b

    def _ran(self, mu: Array, b: Array) -> tuple[Array, Array]:
        """The hazard that a unit is known to have run through, and the mean
        of ``v`` under it."""
        t, mean = _stretch(self.l, self.S, b)
        on = self.lived
        return np.where(on, np.exp(mu + t), 0.0), np.where(on, mean, 0.0)

    # -- the second derivative over a region ----------------------------------

    def above(self, at: Array, S: Array, R: float) -> Array | None:
        """Between two ages :math:`e^{\\mu + b v}` moves by a factor of at most
        ``exp(+-far)``, ``far`` the most that the log hazard moves at them;
        from the start it is integrated over ``(s - 3/b, s)`` alone, where a
        bound from below is wanted, or at the least ``b``."""
        mu, b = self.X @ at[:-1], float(at[-1])
        side = R * float(np.linalg.norm(S[-1]))
        if not (b > side or (b == 0 and side == 0 and self.late.all())):
            return None

        def far(v: Array) -> Array:
            return R * np.linalg.norm(np.column_stack([self.X, v]) @ S, axis=1)

        d = at.size
        out = np.zeros((d, d))
        n, X = self.n, self.X

        def add(k: Array, mean: Array, square: Array) -> None:
            """``k (1, v)(1, v)'``, of the means of ``v`` and ``v^2``."""
            cross = X.T @ (n * k * mean)
            out[:-1, :-1] += (X.T * (n * k)) @ X
            out[:-1, -1] += cross
            out[-1, :-1] += cross
            out[-1, -1] += n @ (k * square)

        # what a unit ran through, at the least
        A = np.where(self.late, self.L, self.S - 3 / b if b else self.L)
        A = np.minimum(A, self.S)
        t, mean = _stretch(A, self.S, b)
        least = np.exp(mu + t - np.maximum(far(A), far(self.S)))
        least = np.where(self.lived, least, 0.0)
        add(-least, mean, _spread(A, self.S, b) + mean**2)
        for on, A, B, sign in (
            (self.range, self.s, self.E, 1.0),
            (self.ends, self.l, self.R, -1.0),
        ):
            if not on.any():
                continue
            known = np.isfinite(A)
            t, mean = _stretch(A, B, b)
            move = np.maximum(far(np.where(known, A, B)), far(B))
            H = np.exp(mu + t)
            more, less = np.exp(move), np.exp(-move)
            if b:
                more = np.where(known, more, more * b / (b - side))
                less = np.where(known, less, less * b / (b + side))
            low, high = np.where(on, H * less, 1), np.where(on, H * more, 1)
            x1, x2 = _failing(low), _failing(high)
            # x (H + x - 1), minus the slope of x in log H, over the region
            y1 = np.where(low < 1e-4, low / 2 * (1 - low), low + x1 - 1)
            y2 = high + x2 - 1 + 1e-12
            ends = [_stretch(A, B, b - side)[1], _stretch(A, B, b + side)[1]]
            gap = np.maximum(mean - ends[0], ends[1] - mean)
            part = np.clip(gap, 1e-6, 0.5)
            wide, thin = _spread(A, B, b - side), _spread(A, B, b + side)
            if sign < 0:
                k = x1 * y2 * (1 + part)
                q = x1 * y2 * (1 + 1 / part) * gap**2 - x2 * thin
            else:
                k = -x2 * y1 * (1 - part)
                q = x2 * y1 * (1 / part - 1) * gap**2 + x1 * wide
            k, q = np.where(on, k, 0.0), np.where(on, q, 0.0)
            mean = np.where(on, mean, 0.0)
            add(k, mean, mean**2)
            out[-1, -1] += n @ q
        return out

    # -- slopes over a whole cell ---------------------------------------------

    @staticmethod
    def _integrals(
        A: Array, B: Array, b0: Array, b1: Array
    ) -> tuple[Array, Array]:
        """The least and the most that the integral of :math:`e^{b v}` over
        ``(A, B)`` is: it rises with ``b``, or from the start it is
        :math:`e^{b B}/b`, least at ``b = 1/B``."""
        ends = [np.exp(_stretch(A, B, b)[0]) for b in (b0, b1)]
        # (as b grows for ever: without end, or at the age 0 to nothing)
        ends[1] = np.where(np.isinf(b1), np.where(B > 0, np.inf, 0.0), ends[1])
        turn = np.clip(1 / np.maximum(B, 1e-300), b0, b1)
        least = np.exp(turn * B) / turn
        known = np.isfinite(A)
        return (
            np.where(known, ends[0], least),
            np.where(known, ends[1], np.maximum(*ends)),
        )

    def slope_ranges(
        self, low: Array, high: Array, b0: Array, b1: Array
    ) -> tuple[Array, Array, Array, Array]:
        """The slope in ``mu`` is 1 for a failure, less the hazard run
        through, and with :math:`f(H) = H/(e^H - 1)`, which falls, :math:`f`
        of a range's hazard less that of the window's; and in ``b`` each is
        multiplied by its mean ``v``, which rises with ``b``."""
        lo, hi = b0[:, None], b1[:, None]
        e = np.exp(low), np.exp(high)
        first = np.where(self.exact, 1.0, 0.0)
        out = [first, first, first * self.S, first * self.S]
        for on, A, B, sign in (
            (self.lived, self.l, self.S, 0.0),
            (self.range, self.s, self.E, 1.0),
            (self.ends, self.l, self.R, -1.0),
        ):
            if not on.any():
                continue
            I0, I1 = self._integrals(A, B, lo, hi)
            H0, H1 = e[0] * I0, e[1] * I1
            # (0 times infinity: anything)
            H0 = np.where(np.isnan(H0), 0.0, H0)
            H1 = np.where(np.isnan(H1), np.inf, H1)
            if sign:
                H0, H1 = _failing(H1), _failing(H0)
                H0 = np.where(np.isnan(H0), 0.0, H0)
                H1 = np.where(np.isnan(H1), 1.0, H1)
            means = _stretch(A, B, lo)[1], _stretch(A, B, hi)[1]
            sides = [x * m for x in (H0, H1) for m in means]
            # (a minimum with one that is not a number is none either)
            m0, m1 = _known(np.minimum.reduce(sides), np.maximum.reduce(sides))
            if sign <= 0:
                H0, H1, m0, m1 = -H1, -H0, -m1, -m0
            for k, x in enumerate((H0, H1, m0, m1)):
                out[k] = out[k] + np.where(on, x, 0.0)
        return *_known(out[0], out[1]), *_known(out[2], out[3])

    def tails(
        self, side: Array, high: Array, b0: Array, b1: Array
    ) -> tuple[Array, Array]:
        """As the hazard falls to 0 a row's slope in ``mu`` is
        :math:`g(H(l, r)) - g(H(s, e)) - H(l, s)`, where :math:`g(H) = 1 -
        H/(e^H - 1)` is between :math:`H/2 - H^2/12` and :math:`H/2` (the
        second for ranges, and not 0 only for them), and each hazard is
        :math:`e^\\mu` times an integral ``I`` that rises with ``b``."""
        way, top = side[:, self.g], high[:, self.g]
        lo, hi = b0[:, None], b1[:, None]

        def part(A: Array, B: Array, on: Array) -> tuple[Array, Array]:
            if not on.any():
                return np.zeros(way.shape), np.zeros(way.shape)
            ends = self._integrals(A, B, lo, hi)
            return np.where(on, ends[0], 0.0), np.where(on, ends[1], 0.0)

        ran = part(self.l, self.S, self.lived)
        ranged = part(self.s, self.E, self.range)
        whole = part(self.l, self.R, self.ends)
        e = np.exp(top)
        half = [np.maximum(0.5 - e * x[1] / 12, 0) for x in (whole, ranged)]
        least = half[0] * whole[0] - ranged[1] / 2 - ran[1]
        most = whole[1] / 2 - half[1] * ranged[0] - ran[0]
        # (a failure in a window without an end has no chance in the limit,
        # nor has any unit whose hazard grows)
        gone = (way > 0) | ((way < 0) & self.found & ~self.ends)
        gone = gone | ~np.isfinite(least) | ~np.isfinite(most)
        low = np.where(gone, -np.inf, -most)
        up = np.where(gone, -np.inf, -least)
        still = way == 0
        low, up = np.where(still, 0.0, low), np.where(still, 0.0, up)
        return _known(self._by_group(low), self._by_group(up))

    # -- ceilings -------------------------------------------------------------

    def ceilings(
        self, mu: Array, b: Array, fin: Array, weight: Array
    ) -> list[Array]:
        planes = _HazardPlanes(self, mu, b, fin, weight)
        rows = [planes.touching()]
        size = planes.size()
        if not fin.all():
            rows.append(planes.level())
            best = planes.at_the_best(rows[-1])
            if best is not None:
                rows.append(best)
            size = np.maximum(size, planes.size())
        return [self._summed(row, mu, b, fin, size) for row in rows]

    def curve(self, mu: Array, b: Array, mu0: Array, b0: Array) -> Array:
        B0, n = b0[:, None], self.n
        ran, mean = self._ran(mu0, B0)
        ran = np.where(ran < np.exp(_HELD), ran, 1.0)
        spread = _spread(self.l, self.S, B0)
        q = np.zeros(len(b0))
        out = np.zeros(b.shape + b.shape[1:])
        if self.ends.any():
            t, _ = _stretch(self.l, self.R, B0)
            c = _chi(np.where(self.ends, np.exp(mu0 + t), 1.0))[1]
            ran = ran * np.where(self.ends, 1 - c, 1.0)
            at = self.ends
            q = q - _spread(self.l[at], self.r[at], B0) @ n[at]
        q = q - np.where(self.lived, ran * spread, 0.0) @ n
        z = mu + b[..., None] * _wide(mean)
        out = out - np.einsum("cvm,cm,cwm->cvw", z, ran * n, z)
        if self.range.any():
            t, mean = _stretch(self.s, self.E, B0)
            H = np.minimum(np.exp(mu0 + t), 700.0)
            x = _failing(H)
            k = np.where(self.range, np.minimum(x * (1 - H - x), 0), 0) * n
            z = mu + b[..., None] * _wide(np.where(self.range, mean, 0))
            out = out + np.einsum("cvm,cm,cwm->cvw", z, k, z)
        return out + q[:, None, None] * b[:, :, None] * b[:, None, :]

    def chords(self, mu0: Array, b0: Array) -> tuple[Callable, Callable]:
        B0, n = b0[:, None], self.n
        after = self.ends & (self.s < self.r)
        t, _ = _stretch(self.l, self.R, B0)
        c = _chi(np.where(after, np.exp(mu0 + t), 1.0))[1]
        c = np.where(after, np.maximum(c, 1e-3), 0.0) * n
        t, _ = _stretch(self.s, self.E, B0)
        f = np.where(self.range, np.exp(mu0 + t), 1.0)
        f = np.where(self.range, np.clip(_failing(f), 1e-3, 1), 0.0) * n
        # (from the start in a window that ends: log b goes with a tangent)
        with_it = self.first & self.ends

        def value(mu: Array, b: Array) -> Array:
            b = b[:, None]
            t = mu + _stretch(self.s, self.R, b)[0]
            # (beyond a hazard of 30 by its log)
            H = np.where(t < 3.4, np.exp(np.minimum(t, 3.4)), 30 + 5 * t - 17)
            x = _stretch(self.s, self.E, b)[0]
            x = np.where(np.isfinite(x), x, 50.0)
            x = np.where(self.range & ~with_it, x, 0.0)
            return np.c_[c * np.where(after, H, 0.0), f * x]

        def slope(mu: Array, b: Array) -> Array:
            b = b[:, None]
            H = np.where(after, 5 * np.maximum(mu + b * self.R, 0), 0.0)
            x = np.where(self.range & ~with_it, b * self.E, 0.0)
            return np.c_[c * H, f * x]

        return value, slope


class _HazardPlanes:
    """The ceilings of :class:`Hazard` on some cells, a row at a time."""

    def __init__(
        self, law: Hazard, mu: Array, b: Array, fin: Array, weight: Array
    ) -> None:
        self.law, self.mu, self.fin, self.weight = law, mu, fin, weight
        self.b, self.B, self.F = b, b[..., None], fin[..., None]
        mu0, b0 = law._middle(mu, b, weight)
        B0 = b0[:, None]
        # a tangent to the hazard is taken where it is not beyond use
        t = np.where(law.lived, _stretch(law.l, law.S, B0)[0], -np.inf)
        mu0 = mu0 - np.maximum(mu0 + t - _HELD, 0)
        self.mu0, self.B0 = mu0, B0
        self.ran, self.mean = law._ran(mu0, B0)
        self.z = mu + self.B * law.S
        # (a corner with b = 0, where a hazard from the start has no end)
        self.zero = ((b == 0) & fin).any(1)
        self.shut = ~law.seen & self.zero[:, None]
        self.near: Array | None = None
        self.f = self.v = np.zeros(mu0.shape)
        self.t0 = np.zeros(mu0.shape)
        if law.range.any():
            self._ranges()

    def _along(self, up: Array) -> Array:
        """The rows for which ``up`` holds along some direction."""
        return (up & ~self.F).any(1)

    def _at(self, rows: Array) -> Array:
        """The planes at the point with the weights."""
        rows = np.where(np.isfinite(rows), rows, _NONE)
        return np.einsum("cv,cvm->cm", self.weight, rows)

    def _tangent(self, a: Array) -> Array:
        """Minus the hazard that a unit ran through, by its tangent, times
        ``a`` over it."""
        level = _wide(1 - self.mu0 - self.B0 * self.mean)
        return -_wide(a) * (
            self.mu + self.F * level + self.B * _wide(self.mean)
        )

    # -- ranges ---------------------------------------------------------------

    def _ranges(self) -> None:
        """The tangent of :math:`\\log(1 - e^{-H(s, e)})` in the log of
        ``H``: its slope ``f``, value ``v`` and place ``t0``."""
        law = self.law
        on = law.range & ~self.shut
        t, _ = _stretch(law.s, law.E, self.B0)
        self.t0 = self.mu0 + t
        H = np.maximum(np.exp(self.t0), 1e-300)
        self.f = np.where(on, _failing(H), 0.0)
        self.v = np.where(on, law._log_failing(self.t0, H), 0.0)
        ends = _stretch(law.s, law.E, self.B)[0]
        ends = np.where(np.isfinite(ends), ends, 0.0)
        self.chord = np.where(self.F, ends, self.B * law.E)
        if (self.shut & law.range).any():
            self.near = self._by_a_line(H)

    def _range(self, f: Array, v: Array, with_it: Array) -> Array | float:
        """What the ranges add. ``with_it``: those whose log ``b`` is left to
        the tangent of the window's, ``f`` being at most 1."""
        if not self.law.range.any():
            return 0.0
        B, F, B0 = self.B, self.F, self.B0
        t = np.where(_wide(with_it), B * self.law.E, self.chord)
        out = _wide(f) * (self.mu + t) + F * _wide(v - f * self.t0)
        lost = B / _wide(B0) + F * _wide(np.log(B0) - 1)
        return out - np.where(_wide(with_it), _wide(f) * lost, 0.0)

    def _by_a_line(self, H: Array) -> Array:
        """Units found failed by ``e`` and watched from the start, on a cell
        with a corner at ``b = 0``, where they are certain to fail. Such a row
        is at most 0, and at most
        :math:`v + f\\,(\\mu + b e - \\log b - t_0)`. Take a line above
        :math:`-\\log b` from some ``c`` on. What it gives is above the row
        there; and for ``b`` up to ``c`` too, where it is not below 0: at the
        corners at ``b = 0``, and where ``b = c`` on the edges from them."""
        law, fin, b = self.law, self.fin, self.b
        out = np.zeros(self.mu.shape)
        i = np.flatnonzero(law.first)
        at = np.flatnonzero(self.zero & ~(~fin & (b == 0)).any(1))
        if not at.size:
            return out
        mu, b, fin = self.mu[at][..., i], b[at], fin[at]
        t0 = self.t0[at][:, i]
        H = H[at][:, i]
        f, v = _failing(H), law._log_failing(t0, H)
        positive = np.where(b > 0, b, 1.0)
        most = np.where(fin, b, 0).max(1)
        rises = (~fin).any(1)
        least = np.where(fin & (b > 0), b, np.inf).min(1)
        least = np.where(np.isfinite(least), least, self.B0[at, 0])
        zero = fin & (b == 0)
        best, done = np.zeros(mu.shape), np.zeros((at.size, i.size), bool)
        for part in (0.3, 0.1, 0.03, 0.01, 1e-3, 1e-4, 1e-6):
            c = part * least
            tilt = np.log(np.maximum(most, 1e-300) / c)
            tilt = np.where(rises, 0, -tilt / np.where(rises, 1, most - c))
            line = fin * (-np.log(c) - tilt * c)[:, None] + b * tilt[:, None]
            y = _wide(f) * (mu + b[..., None] * law.e[i] + line[..., None])
            y = y + fin[..., None] * _wide(v - f * t0)
            fits = np.ones(done.shape, bool)
            for p in range(b.shape[1]):
                fits &= ~zero[:, p, None] | (y[:, p] >= 1e-9)
                for q in range(b.shape[1]):
                    w = (c / positive[:, q])[:, None]
                    there = np.where(fin[:, q, None], 1 - w, 1.0) * y[:, p]
                    there = there + w * y[:, q]
                    edge = zero[:, p] & (b[:, q] > 0)
                    fits &= ~edge[:, None] | (there >= 1e-9)
            take = fits & ~done
            best = np.where(_wide(take), y, best)
            done |= take
        full = np.zeros((at.size,) + self.mu.shape[1:])
        full[..., i] = best
        out[at] = full
        return out

    # -- windows that end -----------------------------------------------------

    def _windows(
        self, a: Array, f: Array, v: Array
    ) -> tuple[Array, Array, Array]:
        """The rows with the window's term by its two ceilings, and where the
        second can be had."""
        law, B, F, B0 = self.law, self.B, self.F, self.B0
        none = np.zeros(self.mu0.shape, bool)
        base = np.where(law.exact, self.z, 0.0)
        rows = base + self._tangent(a) + self._range(f, v, none)
        if not law.ends.any():
            return rows, rows, none
        ends = law.ends
        t, mean = _stretch(law.l, law.R, B0)
        t, mean = np.where(ends, t, 0.0), np.where(ends, mean, 0.0)
        below = self.mu + B * _wide(mean) + F * _wide(t - B0 * mean)
        far = below < -30
        psi = -np.log(-np.expm1(-np.exp(below)))
        psi = np.where(far, -below + np.exp(np.minimum(below, 0)), psi)
        psi = np.where(F, psi, np.maximum(-below, 0.0))
        first = rows + np.where(ends, psi, 0.0)
        H = np.exp(self.mu0 + t)
        grows = self._along((self.mu + B * law.R > 0) | (self.z > 0))
        can = ends & ~grows & ~self.shut & (H < 1e6)
        x, c = _chi(np.where(can, H, 1.0))
        c = np.where(can, c, 0.0)
        after = _wide(can & (law.s < law.r)) & F
        rest = np.exp(self.mu + _stretch(law.s, law.R, B)[0])
        rest = np.where(after, _wide(c) * np.where(after, rest, 0.0), 0.0)
        second = base + self._tangent((1 - c) * a)
        second = second + self._range(f, v, can & law.first)
        second = second - below + F * _wide(x - c * H) + rest
        return first, second, can

    # -- the ceilings ---------------------------------------------------------

    def touching(self) -> Array:
        """Every tangent at the point with the weights; of two ceilings the
        lower there."""
        law = self.law
        first, second, can = self._windows(self.ran, self.f, self.v)
        if self.near is not None:
            near = np.where(_wide(self._at(self.near) < 0), self.near, 0.0)
            first = first + near
        here = self._at(first), self._at(second)
        lower = can & (here[1] < here[0])
        rows = np.where(_wide(lower), second, first)
        # (a chance is at most 1)
        above = np.where(lower, here[1], here[0]) > 0
        return np.where(_wide(above & ~law.exact), 0.0, rows)

    def level(self) -> Array:
        """Ceilings that do not rise along a direction where the row does
        not: a hazard that falls to 0 is at least 0, the chance of a range is
        at most 1 and, as its hazard falls, at most that. Where the hazard up
        to a failure grows along one direction and falls along another, only
        the tangent where it is 1 rises along neither."""
        law, B = self.law, self.B
        start = self.mu + B * np.where(law.late, law.L, law.S)
        falls, grows = self._along(start < 0), self._along(self.z > 0)
        turns = law.exact & law.lived & grows & self._along(self.z < 0)
        falls &= ~grows | ~law.exact
        if turns.any():
            one = -_stretch(law.l, law.S, self.B0)[0]
            self.mu0 = np.where(turns, one, self.mu0)
            self.ran = np.where(turns, 1.0, self.ran)
        a = np.where(falls & ~turns, 0.0, self.ran)
        f, v = self.f, self.v
        if law.range.any():
            low = self.mu + B * np.where(law.seen, law.S, law.E)
            high = self.mu + B * law.E
            up = self._along(low > 0) & ~self._along(high < 0)
            down = self._along(high < 0) & ~self._along(high > 0) & (f > 0)
            f = np.where(up, 0.0, np.where(down, 1.0, f))
            v = np.where(up, 0.0, np.where(down, self.t0, v))
        first, second, can = self._windows(a, f, v)
        here = [np.where(self.F, x, 0).sum(1) for x in (first, second)]
        rows = np.where(_wide(can & (here[1] < here[0])), second, first)
        rows = np.where(np.isfinite(rows), rows, _NONE)
        if not law.all_known:
            above = np.where(self.F, rows, 0).sum(1) > 0
            above |= np.where(self.F, 0, rows).max(1) > 0
            rows = np.where(_wide(above & ~law.exact), 0.0, rows)
        return rows

    def at_the_best(self, rows: Array) -> Array | None:
        """``rows``, with an exact failure whose hazard grows along a
        direction that leaves ``b`` alone at the best hazard there is, any
        ``mu``. With ``u = H(l, r)`` and ``rho = u / H(l, s)`` it adds
        :math:`b s - J(b) + \\chi(u) - u/\\rho`, ``J`` of the window, and
        :math:`\\chi` is below its tangent at ``u = rho``, whose slope is at
        most ``1 / rho``. ``rho`` grows with ``b``. (In a window without an end
        it is :math:`b s - J(b) - 1` at most, ``J`` up to ``s``.)"""
        law, B, F, B0 = self.law, self.B, self.F, self.B0
        grows = self._along((B == 0) & (self.mu > 0)) & ~self._along(B > 0)
        on = law.exact & grows
        if not on.any():
            return None
        end = np.where(law.ends, law.R, law.S)
        t, mean = _stretch(law.l, end, B0)
        most = np.where(F, B, 0.0).max(1)
        rho = _stretch(law.l, end, most)[0] - _stretch(law.l, law.S, most)[0]
        rho = np.maximum(np.exp(rho) * (1 + _LOST), 1.0)
        x, c = _chi(rho)
        x = np.where(rho <= 2, 0.0, x - c * rho)
        x = np.where(law.ends, x, -1.0)
        best = B * _wide(law.S - mean) + F * _wide(x - t + B0 * mean)
        return np.where(_wide(on), best, rows)

    def size(self) -> Array:
        """The size of the terms that a row's planes are sums of."""
        at = np.abs(self.mu0) + self.B0 + np.abs(np.log(self.B0 + 1e-300))
        out = 4 * (np.abs(self.mu) + self.B) + 3
        return (out + self.F * 4 * _wide(at)) * _wide(1 + self.ran)


# -- the Normal ---------------------------------------------------------------

_FEW, _FEW_W = np.polynomial.legendre.leggauss(20)
_MANY, _MANY_W = np.polynomial.legendre.leggauss(48)
#: How far the log of a density may fall within a stretch that is integrated
#: by the first rule; and how far below its top the second one goes.
_NEAR, _DEEP = 3.0, 40.0
#: The terms of the continued fraction of the Normal's hazard beyond 5.
_FRACTION = 60


def _mills(z: Array) -> Array:
    """The Normal's chance above ``z`` over its density there."""
    return np.sqrt(np.pi / 2) * erfcx(z / _ROOT)


def _log_integral(A: Array, B: Array, u: Array, q: Array) -> Array:
    """The log of the integral of :math:`e^{-(q v^2/2 + u v)}` over
    ``(A, B)``, ``q >= 0`` and either end infinite; infinite where that is."""
    A, B, u, q = np.broadcast_arrays(A, B, u, q)
    below, above = np.isfinite(A), np.isfinite(B)
    A0, B0 = np.where(below, A, 0.0), np.where(above, B, 0.0)
    flat = q == 0
    b = np.where(flat, 1.0, np.sqrt(q))
    # minus the slopes of the exponent at the ends, and its values there
    a1, b1 = u + q * A0, u + q * B0
    a0, b0 = -(q * A0 / 2 + u) * A0, -(q * B0 / 2 + u) * B0

    def tail(p: Array) -> Array:
        """The integral of :math:`e^{-(p t + q t^2/2)}` from 0 on."""
        steep = np.where(p > 0, p, np.nan)
        return np.where(flat, 1 / steep, _mills(p / b) / b)

    def far(p: Array) -> Array:
        """The log of that."""
        z = p / b
        deep = z * z / 2 + np.log(ndtr(-z)) + _LOG_ROOT_2PI - np.log(b)
        out = np.where(flat | (z > -5), np.log(tail(p)), deep)
        return np.where(flat & ~(p > 0), np.inf, out)

    every = _LOG_ROOT_2PI - np.log(b) + (u / b) ** 2 / 2
    out = np.where(flat, np.inf, every)
    out = np.where(below & ~above, a0 + far(a1), out)
    out = np.where(above & ~below, b0 + far(-b1), out)
    both = below & above
    if both.any():
        width = B0 - A0
        top = np.where(
            flat, np.where(u > 0, A0, B0), -u / np.where(flat, 1, q)
        )
        top = np.clip(top, A0, B0)
        peak = -(q * top / 2 + u) * top
        v = A0[..., None] + width[..., None] * (1 + _FEW) / 2
        power = -(q[..., None] * v / 2 + u[..., None]) * v - peak[..., None]
        close = peak + np.log(width / 2 * (np.exp(power) @ _FEW_W))
        down = tail(a1) - np.exp(np.minimum(b0 - a0, 0)) * tail(b1)
        up = tail(-b1) - np.exp(np.minimum(a0 - b0, 0)) * tail(-a1)
        inside = (
            _LOG_ROOT_2PI - np.log(b) + np.log(ndtr(b1 / b) - ndtr(a1 / b))
        )
        wide = np.where(b1 <= 0, b0 + np.log(up), peak + inside)
        wide = np.where(a1 >= 0, a0 + np.log(down), wide)
        some = np.where(peak - np.minimum(a0, b0) <= _NEAR, close, wide)
        out = np.where(both, np.where(width > 0, some, -np.inf), out)
    return out


def _tilted(
    A: Array, B: Array, u: Array, q: Array
) -> tuple[Array, Array, Array]:
    """The nodes ``v`` and weights (of the sum 1) of the law
    :math:`e^{-(q v^2/2 + u v)}` on ``(A, B)``, and the log of its integral.
    ``q > 0`` where an end is infinite. What lies more than ``_DEEP`` below
    the top is left out."""
    A, B, u, q = np.broadcast_arrays(A, B, u, q)
    some = q > 0
    top = np.where(u > 0, -np.inf, np.inf)
    top = np.where(some, -u / np.where(some, q, 1.0), top)
    top = np.clip(top, A, B)
    p = u + q * top
    root = np.sqrt(p * p + 2 * _DEEP * q)
    inner = np.sqrt(2 * _DEEP * q)
    right = np.maximum(p, 0) + np.where(p > 0, root, inner)
    left = np.maximum(-p, 0) + np.where(p < 0, root, inner)
    high = np.minimum(B, top + 2 * _DEEP / right)
    low = np.maximum(A, top - 2 * _DEEP / left)
    half = (high - low) / 2
    v = low[..., None] + half[..., None] * (1 + _MANY)
    peak = -(q * top / 2 + u) * top
    power = -(q[..., None] * v / 2 + u[..., None]) * v - peak[..., None]
    weight = _MANY_W * np.exp(power)
    whole = weight.sum(-1)
    return v, weight / whole[..., None], peak + np.log(half * whole)


def _normal_hazard(z: Array) -> tuple[Array, Array, Array]:
    """The Normal's hazard, its integral up to ``z`` and its slope. Beyond 5
    the hazard is ``z + K`` with ``K = 1/(z + 2/(z + 3/(z + ...)))``,
    Laplace's continued fraction, whose terms are all above 0: no digits are
    lost in ``K``, nor in the slope ``h K``."""
    H = -log_ndtr(-z)
    far = z > 5
    y = np.where(far, z, 5.0)
    K = np.zeros(y.shape)
    for k in range(_FRACTION, 0, -1):
        K = k / (y + K)
    h = np.where(far, y + K, 1 / _mills(np.minimum(z, 5.0)))
    slope = np.where(far, h * K, h * (h - z))
    return h, H, np.clip(slope, 0.0, 1.0)


def _normal_between(z1: Array, z2: Array) -> Array:
    """The integral of that hazard from ``z1`` (minus infinity too) on."""
    z1 = np.where(np.isfinite(z1), z1, -40.0)
    ratio = erfcx(np.maximum(z2, 0) / _ROOT) / erfcx(np.maximum(z1, 0) / _ROOT)
    far = (z2 - z1) * (z2 + z1) / 2 - np.log(ratio)
    out = np.where(z1 > 0, far, log_ndtr(-z1) - log_ndtr(-z2))
    return np.maximum(out, 0.0)


class Natural(Law):
    """The Normal, in ``mu = b (b m)`` and ``b`` standing for its square: the
    density goes as :math:`e^{-(b v^2/2 + \\mu v)}`."""

    def setup(self) -> None:
        self.cens = ~self.exact
        #: Still running, in a window without an end; failed in a range there.
        self.runs = self.cens & ~self.found
        self.range = self.cens & self.found & ~self.ends
        self.open = np.flatnonzero(self.runs | self.range)
        #: The censored in windows that end.
        self.shut = np.flatnonzero(self.cens & self.found)

    def rows(self, mu: Array, b: Array) -> Array:
        S = self.S
        out = np.where(self.exact, -(mu + b * S / 2) * S, 0.0)
        part = _log_integral(self.s, self.e, mu, b)
        out = out + np.where(self.exact, 0.0, part)
        return out - _log_integral(self.l, self.r, mu, b)

    def slopes(self, mu: Array, b: Array) -> tuple[Array, Array]:
        m1, m2 = self._means(self.l, self.r, mu, b)[1:]
        E = np.where(self.exact, self.s + 1.0, self.e)
        k1, k2 = self._means(self.s, E, mu, b)[1:]
        k1 = np.where(self.exact, self.S, k1)
        k2 = np.where(self.exact, self.S**2 / 2, k2)
        return m1 - k1, m2 - k2

    @staticmethod
    def _means(
        A: Array, B: Array, u: Array, q: Array
    ) -> tuple[Array, Array, Array]:
        """The log of an integral, and minus its slopes in ``u`` and ``q``."""
        v, w, log = _tilted(A, B, u, q)
        return log, (w * v).sum(-1), (w * v * v).sum(-1) / 2

    def above(self, at: Array, S: Array, R: float) -> Array | None:
        """A row's second derivative is the covariance matrix of
        :math:`f = (x v, v^2/2)` on its range less that on its window. Over the
        ellipsoid the log of the density at ``v``, but for a constant, moves by
        at most :math:`D = R\\,|S'f|`. So it is between the weights at the
        middle times :math:`e^{-D}` and :math:`e^D`, each over the sum of the
        others; and a covariance matrix, half the mean of
        :math:`(f - f')(f - f')'` over pairs, rises with the weights."""
        if not at[-1] > R * float(np.linalg.norm(S[-1])):
            return None
        mu, b = self.X @ at[:-1], at[-1]
        out = np.zeros((at.size, at.size))
        lead = self.X @ S[:-1]
        for on, A, B, sign in (
            (np.ones(self.n.size, bool), self.l, self.r, -1.0),
            (self.cens, self.s, self.e, 1.0),
        ):
            if not on.any():
                continue
            v, w, _ = _tilted(A[on], B[on], mu[on], b)
            half = v * v / 2
            side = lead[on][:, None, :] * v[..., None]
            D = R * np.linalg.norm(side + half[..., None] * S[-1], axis=-1)
            if not np.max(D) < 8:
                # (what is left out of the integral has to stay out)
                return None
            more, less = w * np.exp(D), w * np.exp(-D)
            ends = (more, less) if sign > 0 else (less, more)
            w = ends[0] / ends[1].sum(-1)[:, None]
            m0, m1, m2 = w.sum(-1), (w * v).sum(-1), (w * half).sum(-1)
            k = sign * self.n[on]
            vv = m0 * (w * v * v).sum(-1) - m1 * m1
            vh = m0 * (w * v * half).sum(-1) - m1 * m2
            hh = m0 * (w * half * half).sum(-1) - m2 * m2
            X = self.X[on]
            out[:-1, :-1] += (X.T * (k * vv)) @ X
            cross = X.T @ (k * vh)
            out[:-1, -1] += cross
            out[-1, :-1] += cross
            out[-1, -1] += k @ hh
        return out

    def noise(self, at: Array) -> Array:
        at = np.atleast_2d(at)
        far = np.max(np.abs(at[:, :-1] @ self.G.T), -1)
        q = np.maximum(at[:, -1], 1e-300)
        return _LOST * self.total * (3 + far + q + far**2 / q)

    # -- ceilings -------------------------------------------------------------

    def ceilings(
        self, mu: Array, b: Array, fin: Array, weight: Array
    ) -> list[Array]:
        mu0, b0 = self._middle(mu, b, weight)
        B, F, B0, S = b[..., None], fin[..., None], b0[:, None], self.S
        log, m1, m2 = self._means(self.l, self.r, mu0, B0)
        level = -log - m1 * mu0 - m2 * B0
        window = mu * _wide(m1) + B * _wide(m2) + F * _wide(level)
        rows = np.where(self.exact, window - mu * S - B * S * S / 2, 0.0)
        size = np.abs(mu) + B + F * _wide(np.abs(mu0) + B0 + np.abs(log))
        size = 4 * size + 3
        out = [rows]
        if not fin.all():
            out.append(rows.copy())

        def at(x: Array) -> Array:
            x = np.where(np.isfinite(x), x, _NONE)
            return np.einsum("cv,cvm->cm", weight, x)

        def whole(x: Array) -> Array:
            """The sum at the corners, none where it rises on the way out."""
            up = np.where(F, -np.inf, x).max(1) > 0
            return np.where(up, _NONE, np.where(F, x, 0).sum(1))

        i = self.shut
        if i.size:
            ends = window[..., i] + self._corners(i, mu, b, fin)
            ends = np.where(np.isfinite(ends), ends, _NONE)
            for k, judge in enumerate((at, whole)[: len(out)]):
                out[k][..., i] = np.where(_wide(judge(ends) < 0), ends, 0.0)
        i = self.open
        if i.size:
            ran = self._ran(mu, b, fin, mu0, b0, weight)
            ran = np.where(np.isfinite(ran), ran, _NONE)
            two = self.range[i]
            if two.any():
                other = window[..., i] + self._corners(i, mu, b, fin)
                other = np.where(np.isfinite(other), other, _NONE)
            for k, judge in enumerate((at, whole)[: len(out)]):
                x = ran
                if two.any():
                    lower = two & (judge(other) < judge(x))
                    x = np.where(_wide(lower), other, x)
                out[k][..., i] = np.where(_wide(judge(x) < 0), x, 0.0)
        return [self._summed(x, mu, b, fin, size) for x in out]

    def slope_ranges(
        self, low: Array, high: Array, b0: Array, b1: Array
    ) -> tuple[Array, Array, Array, Array]:
        """The slopes are the means of ``v`` and :math:`v^2/2` in the window
        less those in the range, and with every age above 0 all four fall with
        ``mu`` and ``b``. A unit that ran on loses its hazard,
        :math:`\\int r h(z)`, ``r`` the root of ``b``: its slope in ``mu`` is
        minus the integral of :math:`h'`, between 0 and 1, and in ``b`` minus
        that of :math:`v h' + (h - z h')/(2 r)`, the last between 0 and 1."""
        known = np.isfinite(low).all(1) & np.isfinite(high).all(1)
        known &= np.isfinite(b1)
        low, high = (np.where(known[:, None], x, 1.0) for x in (low, high))
        lo, hi = b0[:, None], np.where(known, b1, 1.0)[:, None]
        E = np.where(self.exact, self.s + 1.0, self.e)
        out = [np.zeros(low.shape) for _ in range(4)]
        i = np.flatnonzero(~self.runs)
        if i.size:
            u0 = np.where((lo > 0) | (low[:, i] > 0), low[:, i], np.nan)
            u0 = np.where(self.ends[i], low[:, i], u0)
            most = self._means(self.l[i], self.r[i], u0, lo)[1:]
            least = self._means(self.l[i], self.r[i], high[:, i], hi)[1:]
            u0 = np.where(self.found[i] & np.isfinite(E[i]), low[:, i], u0)
            top = self._means(self.s[i], E[i], u0, lo)[1:]
            low_of = self._means(self.s[i], E[i], high[:, i], hi)[1:]
            own = self.S[i], self.S[i] ** 2 / 2
            for k in range(2):
                more = np.where(self.exact[i], own[k], top[k])
                less = np.where(self.exact[i], own[k], low_of[k])
                out[2 * k][:, i] = least[k] - more
                out[2 * k + 1][:, i] = most[k] - less
        i = np.flatnonzero(self.runs)
        if i.size:
            s, entry = self.S[i], self.L[i]
            out[0][:, i] = -(s - entry)
            extra = (s - entry) / (2 * np.sqrt(lo))
            out[2][:, i] = -(s * s - entry * entry) / 2 - extra
        for k, x in enumerate(out):
            none = -np.inf if k % 2 == 0 else np.inf
            x = np.where(np.isnan(x) | ~self.late, none, x)
            out[k] = np.where(known[:, None], x, none)
        return *_known(out[0], out[1]), *_known(out[2], out[3])

    def _corners(self, i: Array, mu: Array, b: Array, fin: Array) -> Array:
        """The log of a range's integral at the corners, or its steepest slope
        along a direction."""
        m, B = mu[..., i], b[..., None]
        value = _log_integral(self.s[i], self.e[i], m, B)
        return np.where(fin[..., None], value, self._steepest(i, m, B))

    def _steepest(self, i: Array, m: Array, B: Array) -> Array:
        top = np.where(m > 0, -np.inf, np.where(m < 0, np.inf, self.S[i]))
        top = np.where(B > 0, -m / np.where(B > 0, B, 1.0), top)
        top = np.clip(top, self.s[i], self.e[i])
        known = np.isfinite(top)
        v = np.where(known, top, 0.0)
        return np.where(known, -(B * v / 2 + m) * v, np.inf)

    def _ran(
        self,
        mu: Array,
        b: Array,
        fin: Array,
        mu0: Array,
        b0: Array,
        weight: Array,
    ) -> Array:
        """Minus the hazard that a unit ran through, by the tangents to it,
        and the log of the chance to fail in a range after that. They are taken
        where ``z = (mu0 + b0 v) / S0``, ``S0`` the root of ``b`` along its
        chord."""
        i = self.open
        B = b[..., None]
        root = np.where(fin, np.sqrt(b), 0.0)
        S0 = np.einsum("cv,cv->c", weight, root)[:, None]
        q0, u0, u = b0[:, None], mu0[:, i], mu[..., i]
        entry, s, late = self.L[i], self.S[i], self.late[i]
        slope, start = q0 / S0, u0 / S0
        z2 = start + slope * s
        z1 = np.where(late, start + slope * entry, -40.0)
        h2, H2, _ = _normal_hazard(z2)
        h1, H1, _ = _normal_hazard(z1)
        h1, H1 = np.where(late, h1, 0.0), np.where(late, H1, 0.0)
        # the integrals of h - h'z, h' and h'v over (entry, s)
        first = z2 * h2 - np.where(late, z1 * h1, 0.0) - (H2 - H1)
        I0 = np.maximum((H2 - H1 - first) / slope, 0.0)
        I1 = (h2 - h1) / slope
        I2 = (first - start * (h2 - h1)) / slope**2
        short = late & ((z1 > 6) | (slope * (s - entry) < 0.05))
        if short.any():
            # with one tangent for each of a few pieces, which is a ceiling
            # as well, where the integrals would lose their digits
            step = (s - entry)[:, None] / 8
            cut = entry[:, None] + step * np.arange(9)
            middle, width = (cut[:, 1:] + cut[:, :-1]) / 2, np.diff(cut)
            z = start[..., None] + slope[..., None] * middle
            h, _, d = _normal_hazard(z)
            left = np.maximum(h - d * z, 0.0) * (1 - _LOST)
            I0 = np.where(short, (left * width).sum(-1), I0)
            I1 = np.where(short, (d * width).sum(-1), I1)
            I2 = np.where(short, (d * width * middle).sum(-1), I2)
        lived = self.s[i] > self.l[i]
        I0, I1, I2 = (np.where(lived, x, 0.0) for x in (I0, I1, I2))
        out = -_wide(I0) * root[..., None] - _wide(I1) * u - _wide(I2) * B
        if self.range[i].any():
            out = out + self._fails(mu, b, fin, mu0, b0)
        return out

    def _fails(
        self, mu: Array, b: Array, fin: Array, mu0: Array, b0: Array
    ) -> Array:
        """:math:`\\log(1 - e^{-H})` of a range at its tangent in ``H``, and
        ``H`` along its chord: :math:`S h(w/S)` is convex in ``w`` and ``S``
        and rises with ``S``, so with the root of ``b`` at its tangent ``T``
        the integral of it is convex, and above ``H``. ``H`` is the
        :math:`T^2/b` fold of the Normal's hazard from ``w/T`` to ``w/T``; by
        the mean of the ends where it hardly changes, as ``h`` is convex."""
        i = self.open
        on = self.range[i]
        F, B, r0 = fin[..., None], b[..., None], np.sqrt(b0)[:, None]
        s, seen, e = self.S[i], self.seen[i], np.where(on, self.E[i], 1.0)
        u0, u = mu0[:, i], mu[..., i]
        z1 = np.where(seen, u0 / r0 + r0 * s, -np.inf)
        H0 = np.where(on, _normal_between(z1, u0 / r0 + r0 * e), 1.0)
        H0 = np.clip(H0, 1e-12, 500.0)
        c = 1 / np.expm1(H0)
        T = 0.5 * (F * _wide(r0) + B / _wide(r0))
        T1, B1 = np.where(T > 0, T, 1.0), np.where(B > 0, B, 1.0)
        w1, w2 = (u + B * s) / T1, (u + B * e) / T1
        H = _normal_between(np.where(seen, w1, -np.inf), w2) * T1 * T1 / B1
        H = np.where(B > 0, H, np.inf)
        ends = (_normal_hazard(w1)[0] + _normal_hazard(w2)[0]) / 2
        H = np.where(seen & (w2 - w1 < 1e-3), (e - s) * T1 * ends, H)
        flat = np.where(w2 > 0, np.inf, 0.0)
        flat = np.where(seen, np.maximum(u + B * e, 0) * (e - s), flat)
        H = np.where(T > 0, H, flat) * (1 + _LOST)
        value = np.log(-np.expm1(-H0)) - c * H0
        return np.where(on, F * _wide(value) + _wide(c) * H, 0.0)

    def curve(self, mu: Array, b: Array, mu0: Array, b0: Array) -> Array:
        B0, n = b0[:, None], self.n
        v, w, _ = _tilted(self.l, self.r, mu0, B0)
        x = v - (w * v).sum(-1)[..., None]
        y = v * v / 2
        y = y - (w * y).sum(-1)[..., None]
        k = [
            np.where(self.exact, (w * p).sum(-1), 0.0) * n
            for p in (x * x, x * y, y * y)
        ]
        out = -np.einsum("cvm,cm,cwm->cvw", mu, k[0], mu)
        cross = np.einsum("cvm,cm->cv", mu, k[1])
        cross = cross[:, :, None] * b[:, None, :]
        out = out - cross - cross.transpose(0, 2, 1)
        square = b[:, :, None] * b[:, None, :]
        out = out - k[2].sum(1)[:, None, None] * square
        i = self.open
        if i.size:
            r = np.sqrt(B0)
            s = np.where(self.seen, self.S, self.E)[i]
            entry = np.where(self.late[i], self.L[i], s - 1 / r)
            at = (s + entry) / 2
            z = (mu0[:, i] + B0 * at) / r
            h, _, d = _normal_hazard(z)
            bent = (
                np.maximum(d * (2 * h - z) - h, 0.0) * (s - entry) / r * n[i]
            )
            line = mu[..., i] + b[..., None] * _wide(at)
            line = line - _wide(z) * np.sqrt(b)[..., None]
            out = out - np.einsum("cvm,cm,cwm->cvw", line, bent, line)
        return out

    def chords(self, mu0: Array, b0: Array) -> tuple[Callable, Callable]:
        i, n = self.open, self.n
        root = np.zeros(len(b0))
        if i.size:
            r = np.sqrt(b0)[:, None]
            width = np.where(self.late, self.S - self.L, np.inf)[i]
            width = np.minimum(width, 3 / r)
            z = mu0[:, i] / r + r * (self.S[i] - width / 2)
            h, _, d = _normal_hazard(z)
            left = np.maximum(h - d * z, 0.0) * width
            root = (left * (self.s > self.l)[i]) @ n[i]
        k = np.flatnonzero(self.cens & self.found)

        def value(mu: Array, b: Array) -> Array:
            x = _log_integral(self.s[k], self.e[k], mu[:, k], b[:, None])
            x = np.where(np.isfinite(x), x, 100.0) * n[k]
            return np.c_[x, -root * np.sqrt(b)]

        def slope(mu: Array, b: Array) -> Array:
            m = mu[:, k]
            x = self._steepest(k, m, b[:, None])
            x = np.where(np.isfinite(x), x, 50 * np.abs(m))
            return np.c_[x * n[k], 0 * b]

        return value, slope


#: The laws by the name of the link of units looked at once.
LAWS: dict[str, type[Law]] = {
    "logit": Logistic,
    "cloglog": Hazard,
    "probit": Natural,
}


def natural(at: Array) -> Array:
    """``(k, b)`` of ``z = x'k + b v`` in the coordinates of
    :class:`Natural`."""
    return np.r_[at[:-1] * at[-1], at[-1] ** 2]


def standard(at: Array) -> Array:
    """And back."""
    b: Any = np.sqrt(at[-1])
    return np.r_[at[:-1] / b, b]
