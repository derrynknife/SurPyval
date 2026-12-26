r"""Proof that a proportional hazards or odds regression is at its maximum,
over every parameter value there is, for a baseline of a position and a
spread that the linear predictor does not add to.

Failures at known ages, at least one, and units censored in any way, watched
from the start. With ``y`` the age or its log, ``v = a + b y``
has a known law (``b > 0``) and each row reads it through one curve,
:math:`z = \psi(v) + \gamma' Z` (:mod:`._baseline_curves`; ``gamma`` is
``beta``, or ``-beta`` for the odds). It adds

- ``log b + lam(v) + g(z)`` for an exact failure, ``lam = log psi'`` and
  ``g`` the log density of a smallest extreme value or a logistic law,
- ``g(z)``, the log of that law's survival or distribution function,
  otherwise.

**1. A ceiling without the coefficients.** Every ``g`` is concave. So for
any number ``s`` of its slopes, ``g(z) <= g*(s) + s z`` with ``g*(s)`` the
most of ``g(z) - s z``. Take an ``s`` for each row with ``sum n s Z = 0`` in
every column. The coefficients then drop out, and at *every* one of them

.. math::
    \ell \le B_s(a, b) = \sum_{\text{failed}} n (\log b + \lambda(v)) +
    \sum n (g^*(s) + s \psi(v)).

Where ``s`` are the slopes at the best coefficients for some ``(a, b)``, the
two sides are equal there: the likelihood is concave in the coefficients.

**2. Cells** (:meth:`Problem.ceilings`). In a parallelogram of ``(a, b)``
let ``s`` move along a line with ``(a, b)``, ``s = s_0 + D delta``, ``Z' n D
= 0``, as the best slopes do to first order. ``B`` is then at most a
polynomial of degree two in ``delta``: ``psi``, ``lam``, ``log b`` and
``g*`` are each at most their tangents and half of the most of their second
derivative times a square. Its highest point on the parallelogram is a
formula. A cell whose ceiling is no higher than the fit is done, and any
other is halved. Beside the fit this needs no neighbourhood of its own: the
polynomial there is the likelihood's, to second order.

**3. Far out** (:meth:`Problem.beyond`). The half-plane ``b > 0`` is cut
into wedges from the origin. In a wedge one ``s`` is held, and two things
are shown: that ``B_s`` is no higher than the fit all along the arc at some
distance ``r``, and that it never rises along a ray beyond it. Along a ray
``v = r c``, and ``r dB/dr`` is the number of failures and the sums of ``v
lam'(v)`` over those and of ``n s v psi'(v)`` over every row. It is shown to
be at most 0 from the arc on in one of two ways:

- *By size* (:meth:`Problem._never_rises`). ``v psi'(v)`` is a power of
  ``|v|``, or ``|v| exp(|v|)``, and a rest between two known numbers. What
  is negative among the first grows at least as fast as all else.
- *By order* (:meth:`Problem._falls_by_order`). ``v`` rises with ``y`` and
  ``v psi'(v)`` with ``v``, so that sums of ``n s`` from the last row back,
  and from the first row on, say it.

Units that can only raise the ceiling far out are left out there: what they
add to the likelihood is at most 0. A stretch between two distances is
covered by the ends of what each row can reach in it.

**4. So there is a maximum, and the fit is it**, to within the most that a
ceiling was above it. Every ``(a, b)`` at which some coefficients do better
than the fit is in the bounded region of the cells. At each ``(a, b)`` the
best coefficients are reached, as they are at the fit, where the curvature
is asked to be clear of 0 in every direction: whether they are depends on the
rows' kinds and covariates alone. The best value is continuous in ``(a, b)``
and goes to minus infinity with ``log b`` at the edge ``b = 0``. So it has a
highest point there.

Any ``s`` with ``sum n s Z = 0`` gives a ceiling. Far out they are those for
``psi / tau`` or for a line in ``y``, as Newton's method needs some curvature
to go by (:meth:`Problem._tempered`).

What is worked out in floating point: the coefficients are taken to where
the next step promises less than 1e-20, and 1e-12 of the size of the terms is
added to each ceiling for the rounding of the sums.

A unit that failed between two ages is one still running at the first and
one failed by the second, and a term free of the coefficients
(:meth:`Problem._joined`). At least one failure is at a known age.

What is not proven: truncated units; covariates that take in a constant, or
are next to doing so (coded 30 and 31), and data in which no unit with every
covariate at 0 failed, for which the likelihood need not fall far out; and
data of some thousands of different rows.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from scipy import special

from surpyval.utils.linalg import finite_pinv
from surpyval.utils.maximum_proof import PROVEN_WITHIN

from ._baseline_curves import Curve, curve_of

_Array = npt.NDArray

#: The kinds of rows.
EXACT, RUNNING, FAILED = 0, 1, 2
#: Failed between two ages: given to :class:`Problem` with the later one, and
#: the first in ``since``. There it becomes a unit running at the first and
#: one failed by the later, and what is left (:meth:`Problem._joined`).
BETWEEN = 3

#: How far above the fit the ceiling of a cell may be.
_ALLOWED = 0.25 * PROVEN_WITHIN
#: The rounding of a sum, as a share of the sizes of its terms.
_ROUNDING = 1e-12
#: The least curvature in the coefficients, in units of each row's covariates.
_CURVED = 1e-9
#: The most cells looked at, and the most cells times rows.
_CELLS = 4_000
_WORK = 3_000_000
#: About how many rows are worked on together, over all cells.
_AT_ONCE = 20_000
#: How much higher a point has to be to take the fit's place.
_HIGHER = 1e-6
#: How much further out a wedge is tried next.
_GROW = 1.4
#: How far apart the rows' ``psi`` may be where the slopes for a wedge are
#: looked for.
_APART = 30.0
#: Where on its arc a wedge's slopes are looked for, one try after another.
_SHARES = (0.5, 0.999, 0.001)
#: From where the exponential on a steep side is made to pay for a line.
_LINE = 3.0
#: How far out the wedges may begin.
_FAR = 1e4
#: The wedges at first, the most rounds of taking them further out or
#: halving them, and the most there may be.
_WEDGES = 24
_ROUNDS = 40
_MOST_WEDGES = 400


# -- the laws of z ------------------------------------------------------------


def _hazard_terms(z: _Array, kind: _Array) -> tuple[_Array, _Array, _Array]:
    w = np.exp(np.minimum(z, 690.0))
    some = kind == FAILED
    value = np.where(kind == EXACT, z - w, -w)
    slope = np.where(kind == EXACT, 1.0 - w, -w)
    curve = w
    if some.any():
        small = w < 1e-5
        safe = np.where(small, 1.0, np.minimum(w, 690.0))
        share = np.where(small, 1.0 - 0.5 * w + w * w / 12.0, 0.0)
        share = np.where(small, share, safe / np.expm1(safe))
        log = np.where(
            small, z - 0.5 * w + w * w / 24.0, np.log(-np.expm1(-safe))
        )
        # (w + share - 1, which is w / 2 + w^2 / 12 for a small w)
        rest = np.where(small, 0.5 * w + w * w / 12.0, w - 1.0 + share)
        value = np.where(some, log, value)
        slope = np.where(some, share, slope)
        curve = np.where(some, share * rest, curve)
    return value, slope, curve


def _odds_terms(z: _Array, kind: _Array) -> tuple[_Array, _Array, _Array]:
    up, down = special.expit(z), special.expit(-z)
    log_up, log_down = special.log_expit(z), special.log_expit(-z)
    exact = kind == EXACT
    value = np.where(kind != RUNNING, log_up, 0.0)
    value = value + np.where(kind != FAILED, log_down, 0.0)
    slope = np.where(kind != RUNNING, down, 0.0)
    slope = slope - np.where(kind != FAILED, up, 0.0)
    return value, slope, up * down * np.where(exact, 2.0, 1.0)


def _hazard_of_share(s: _Array) -> _Array:
    """The ``w`` with ``w / (e^w - 1) = s``, for ``s`` from 0 to 1."""
    w = np.maximum(2.0 * (1.0 - s), -np.log(np.maximum(s, 1e-300)))
    for _ in range(8):
        small = w < 1e-4
        safe = np.where(small, 1.0, np.minimum(w, 690.0))
        # Newton on log s, in which the function is close to a line
        value = np.where(
            small, -0.5 * w, np.log(safe) - np.log(np.expm1(safe))
        )
        slope = np.where(
            small, -0.5 + w / 12.0, 1.0 / safe + 1.0 / np.expm1(-safe)
        )
        w = np.maximum(w - (value - np.log(s)) / slope, 0.0)
    return w


def _most_conjugate(
    link: str, low: _Array, high: _Array, kind: _Array
) -> _Array:
    """The most of the second derivative of ``g*`` for ``s`` from ``low`` to
    ``high``, infinite where that leaves the slopes that ``g`` has. It is one
    over minus the second derivative of ``g``, which rises and then falls
    with ``s`` (or does one of them), so that its least is at an end."""
    if link == "odds":

        def curve(s: _Array) -> _Array:
            p = np.where(kind == EXACT, 0.5 * (1.0 + s), np.abs(s))
            return p * (1.0 - p) * np.where(kind == EXACT, 2.0, 1.0)

        first = np.where(kind == EXACT, -1.0, np.where(kind == RUNNING, -1, 0))
        last = np.where(kind == RUNNING, 0.0, 1.0)
        inside = (low > first) & (high < last)
    else:
        some = kind == FAILED

        def curve(s: _Array) -> _Array:
            w = np.where(kind == EXACT, 1.0 - s, -s)
            if some.any():
                s = np.where(some, np.clip(s, 1e-300, 1.0 - 1e-12), 0.5)
                own = _hazard_of_share(s)
                w = np.where(some, s * (own - (1.0 - s)), w)
            return w

        last = np.where(kind == RUNNING, 0.0, 1.0)
        inside = (high < last) & ((low > 0.0) | ~some)
    with np.errstate(all="ignore"):
        least = np.minimum(curve(low), curve(high))
        return np.where(inside & (least > 0), (1.0 + 1e-9) / least, np.inf)


# -- a parabola on a square ---------------------------------------------------


def _top(g: _Array, M: _Array) -> _Array:
    """The most of ``g . x + x' M x / 2`` over ``|x| <= 1`` in each of the one
    or two numbers of ``x``, for each row of ``g`` and ``M``."""

    def line(slope: _Array, q: _Array) -> _Array:
        slope = np.abs(slope)
        bends = -q > slope
        inner = 0.5 * slope * slope / np.where(bends, -q, 1.0)
        return np.where(bends, inner, slope + 0.5 * q)

    if g.shape[1] == 1:
        return line(g[:, 0], M[:, 0, 0])
    best = np.full(len(g), -np.inf)
    for one, other in ((0, 1), (1, 0)):
        for side in (-1.0, 1.0):
            at = side * g[:, one] + 0.5 * M[:, one, one]
            slope = g[:, other] + side * M[:, one, other]
            best = np.maximum(best, at + line(slope, M[:, other, other]))
    p, q, r = -M[:, 0, 0], -M[:, 1, 1], -M[:, 0, 1]
    det = p * q - r * r
    down = (p > 0) & (det > 0)
    safe = np.where(down, det, 1.0)
    x = (q * g[:, 0] - r * g[:, 1]) / safe
    y = (p * g[:, 1] - r * g[:, 0]) / safe
    inside = down & (np.abs(x) <= 1.0) & (np.abs(y) <= 1.0)
    inner = 0.5 * (x * g[:, 0] + y * g[:, 1])
    return np.where(inside, np.maximum(best, inner), best)


# -- the likelihood -----------------------------------------------------------


class Inner(NamedTuple):
    """The best coefficients at some ``(a, b)``, a row for each."""

    gamma: _Array
    #: Whether Newton's method got there.
    found: _Array
    #: The sum of the ``n g(z)``, and of its size.
    value: _Array
    size: _Array
    #: Row by row: ``z``, and ``g``'s slope and minus its second derivative.
    z: _Array
    slope: _Array
    curve: _Array
    #: Minus the second derivative in the coefficients.
    H: _Array


class _Ranges(NamedTuple):
    """The ranges of :meth:`Problem._joined` in some cells: how ``omega(d)``
    goes with ``d``, and ``d`` with the edges.

    Along a line in the cell the second derivative of ``d`` is ``psi''(v2)
    V2^2 - psi''(v1) V1^2``, the ``V`` the slopes of the two ``v``. With ``V2 =
    V1 + G`` it is ``(psi''(v2) - psi''(v1)) V1^2 + psi''(v2) (2 V1 G +
    G^2)``. For a narrow range both are small, as ``d`` is: the first bracket
    is off its value in the middle by at most ``psi``'s fourth derivative
    times the range times ``V1``, and its third times ``G``."""

    #: ``omega`` in the middle, its slope there, and the least of minus its
    #: second derivative in the cell.
    omega: _Array
    slope: _Array
    curve: _Array
    #: How ``d``, the first ``v`` and the range of ``v`` move along each edge.
    moves: _Array
    first: _Array
    gap: _Array
    #: The two numbers of the second derivative in the middle, and how far
    #: each can be off.
    square: _Array
    square_off: _Array
    cross: _Array
    cross_off: _Array
    #: The most that ``d`` can be off its line.
    off: _Array

    @classmethod
    def of(
        cls, problem: "Problem", t: _Array, E: _Array, clear: _Array
    ) -> "_Ranges":
        """The ranges in the cells of the middles ``t`` and edges ``E``. In
        one that is not ``clear`` of ``b = 0``, where every ``d`` is 0,
        ``omega`` is the most that it can be."""
        curve = problem.curve
        one = t[:, :1] + t[:, 1:] * problem.first
        two = t[:, :1] + t[:, 1:] * problem.second
        V = E[:, :, :1] + E[:, :, 1:] * problem.first
        G = E[:, :, 1:] * (problem.second - problem.first)
        w, g = (np.sum(np.abs(part), axis=1) for part in (V, G))
        at, by = curve.at(one), curve.at(two)
        # The most that d can be: from the ends' own extremes, and by the
        # range times the largest slope, which is at an end
        low, high = one - w, two + w + g
        ends = curve.at(low), curve.at(high)
        wide = np.maximum(two - one, 0.0) + g
        most = np.minimum(
            ends[1].psi - ends[0].psi,
            wide * np.maximum(ends[0].slope, ends[1].slope),
        )
        third, fourth = curve.turns(low, high)
        up, down, _ = curve.bends(two - w - g, two + w + g)
        cross = by.slope * by.lam_slope
        square = cross - at.slope * at.lam_slope
        square_off = fourth * wide * w + third * g
        cross_off = np.maximum(np.maximum(up - cross, down + cross), 0.0)
        off = (np.abs(square) + square_off) * w**2
        off = off + (np.abs(cross) + cross_off) * (2.0 * w * g + g**2)
        on = clear[:, None]
        d = np.where(on, by.psi - at.psi, most)
        return cls(
            np.log(-np.expm1(-d)),
            np.where(on, 1.0 / np.expm1(d), 0.0),
            np.where(on, np.exp(-most) / np.expm1(-most) ** 2, 0.0),
            by.slope[:, None] * (V + G) - at.slope[:, None] * V,
            V,
            G,
            square,
            square_off,
            cross,
            cross_off,
            0.5 * off,
        )

    def most(
        self, low: _Array, high: _Array, n: _Array
    ) -> tuple[_Array, _Array]:
        """The second derivative of a parabola above ``omega`` times a number
        from ``low`` to ``high``, summed with the weights ``n``, and what to
        add to it; without the slope. (Infinite where ``low`` is below 0.)

        ``omega`` is concave: at most its line in ``d``, less half of
        ``curve`` times the square of how far ``d`` has moved. And ``(x +
        e)^2 >= (1 - share) x^2 - (1 / share - 1) e^2``, ``|2 x g + g^2| <= k
        x^2 + (1 + 1 / k) g^2``."""
        middle, spread = 0.5 * (low + high), 0.5 * (high - low)
        w = np.sum(np.abs(self.first), axis=1)
        g = np.sum(np.abs(self.gap), axis=1)
        k = np.clip(g / np.maximum(w, 1e-300), 1e-9, 1e9)
        # What the two numbers can be off, with the number that multiplies
        square = high * self.square_off + spread * np.abs(self.square)
        cross = high * self.cross_off + spread * np.abs(self.cross)
        moved = np.sum(np.abs(self.moves), axis=1)
        share = np.clip(2.0 * self.off / moved, 1e-6, 0.5)
        share = np.where(np.isfinite(share), share, 0.5)

        def form(V: _Array, W: _Array, weight: _Array) -> _Array:
            return np.einsum("mkr,mlr->mkl", V * weight[:, None], W)

        by = n * self.slope
        V, G = self.first, self.gap
        across = form(V, G, by * middle * self.cross)
        M = form(V, V, by * (middle * self.square + square + k * cross))
        M = M + across + np.swapaxes(across, 1, 2)
        ends = middle * self.cross + (1.0 + 1.0 / k) * cross
        M = M + form(G, G, by * ends)
        bend = n * low * self.curve * (1.0 - share)
        M = M - form(self.moves, self.moves, bend)
        rise = 0.5 * high * self.curve * (1.0 / share - 1.0) * self.off**2
        rise = np.sum(n * np.where(self.curve > 0, rise, 0.0), axis=1)
        return M, np.where(np.all(low >= 0, axis=1), rise, np.inf)


class Problem:
    """The rows, with ``y`` from its mean in units of its spread, and equal
    ones put together."""

    def __init__(
        self,
        link: str,
        law: str,
        y: _Array,
        Z: _Array,
        kind: _Array,
        n: _Array,
        offset: "_Array | None" = None,
        since: "_Array | None" = None,
    ) -> None:
        self.link = link
        self.curve: Curve = curve_of(link, law)
        known = np.zeros(len(y)) if offset is None else offset
        between = kind == BETWEEN
        first = np.zeros(0) if since is None else since[between]
        every = np.concatenate([y, first])
        self.middle = float(np.mean(every))
        self.spread = float(np.std(every)) or 1.0
        y, first = ((one - self.middle) / self.spread for one in (y, first))
        # Each range as two rows. For the hazards the second has a ``psi`` of
        # its own, and is kept apart by the range's first age
        mate = np.full(len(y), -np.inf)
        if link == "hazard":
            mate[between] = first
        rows = np.column_stack(
            [y, np.where(between, FAILED, kind), mate, known, Z]
        )
        more = rows[between].copy()
        more[:, 0], more[:, 1], more[:, 2] = first, RUNNING, -np.inf
        rows, of = np.unique(
            np.vstack([rows, more]), axis=0, return_inverse=True
        )
        of = np.ravel(of)
        self.kind = rows[:, 1].astype(int)
        self.y, self.known, self.Z = rows[:, 0], rows[:, 3], rows[:, 4:]
        self.n = np.bincount(of, weights=np.r_[n, n[between]])
        #: The part of the weights that is not of ranges
        self.alone = np.bincount(
            of, np.r_[np.where(between, 0.0, n), np.zeros(len(more))]
        )
        ranges = np.column_stack([first, y[between], of[: len(y)][between]])
        if link == "odds":
            ranges[:, 2] = -1.0
        ranges, where = np.unique(ranges, axis=0, return_inverse=True)
        self.first, self.second = ranges[:, 0], ranges[:, 1]
        self.row = ranges[:, 2].astype(int)
        self.many = np.bincount(np.ravel(where), n[between], len(ranges))
        p = self.Z.shape[1]
        self.pairs = (self.Z[:, :, None] * self.Z[:, None, :]).reshape(
            len(self.y), p * p
        )
        self.exact = np.where(self.kind == EXACT, self.n, 0.0)
        self.failures = float(self.exact.sum())
        #: Where each different ``y`` begins among the rows
        self.begins = np.flatnonzero(np.diff(self.y, prepend=-np.inf))
        self._terms = _hazard_terms if link == "hazard" else _odds_terms

    def _joined(self, t: _Array) -> _Array:
        """What a range adds beside its two rows at each ``(a, b)``, with
        ``d`` the difference of ``psi`` between its ages: ``omega = log(1 -
        exp(-d))``. For the odds that is a term of the likelihood without the
        coefficients. For the hazards it is a part of the second row's
        ``psi``: the log of the hazard accumulated between the two ages."""
        ends = [
            self.curve.psi_and_lam(t[:, :1] + t[:, 1:] * y)[0]
            for y in (self.first, self.second)
        ]
        return np.log(-np.expm1(ends[0] - ends[1]))

    def _with_ranges(
        self, t: _Array, psi: _Array, omega: "_Array | None" = None
    ) -> tuple[_Array, _Array]:
        """``psi`` of the rows with that of the ranges put in, and what the
        ranges add to the log-likelihood by themselves."""
        if not self.many.size:
            return psi, np.zeros(len(t))
        if omega is None:
            omega = self._joined(t)
        if self.link == "odds":
            return psi, omega @ self.many
        psi = psi.copy()
        psi[:, self.row] += omega
        return psi, np.zeros(len(t))

    # -- the coefficients at given (a, b) -----------------------------------

    def inner(
        self, psi: _Array, start: _Array, n: "_Array | None" = None
    ) -> Inner:
        """The best coefficients at each row of ``psi``, by Newton's method
        from ``start``, with the weights ``n`` (a row for each) where they
        are not the rows' own."""
        Z, p = self.Z, self.Z.shape[1]
        n = np.broadcast_to(self.n if n is None else n, psi.shape)
        fixed = psi + self.known
        gamma = start.copy()
        z = fixed + gamma @ Z.T
        value, slope, curve = self._terms(z, self.kind)
        total = np.sum(value * n, axis=1)
        found = np.zeros(len(psi), dtype=bool)
        H = np.zeros((len(psi), p, p))
        if not p:
            found[:] = True
            return Inner(
                gamma,
                found,
                total,
                np.sum(np.abs(value) * n, axis=1),
                *(z, slope, curve, H),
            )
        ridge = 1e-13 * np.eye(p)
        busy = np.arange(len(psi))
        for _ in range(30):
            g = (slope[busy] * n[busy]) @ Z
            h = ((curve[busy] * n[busy]) @ self.pairs).reshape(-1, p, p)
            unit = np.sqrt(np.einsum("mii->mi", h))
            unit = np.where((unit > 0) & np.isfinite(unit), unit, 1.0)
            scaled = h / (unit[:, :, None] * unit[:, None, :])
            scaled = np.where(np.isfinite(scaled), scaled, 0.0) + ridge
            try:
                step = np.linalg.solve(scaled, (g / unit)[:, :, None])
            except np.linalg.LinAlgError:
                break
            step = step[:, :, 0] / unit
            gain = np.sum(step * g, axis=1)
            H[busy] = h
            done = gain < 1e-20
            found[busy[done]] = True
            going = ~done & np.isfinite(gain)
            busy, step, gain = busy[going], step[going], gain[going]
            if not busy.size:
                break
            old, before = total[busy], gamma[busy]
            size = np.ones(len(busy))
            for _ in range(20):
                to = before + size[:, None] * step
                at = fixed[busy] + to @ Z.T
                new, new_slope, new_curve = self._terms(at, self.kind)
                sums = np.sum(new * n[busy], axis=1)
                short = ~(
                    sums >= old + 1e-4 * size * gain - 1e-12 * np.abs(old)
                )
                if not short.any():
                    break
                size[short] *= 0.3
            gamma[busy], z[busy], total[busy] = to, at, sums
            slope[busy], curve[busy] = new_slope, new_curve
            value[busy] = new
        return Inner(
            gamma,
            found,
            total,
            np.sum(np.abs(value) * n, axis=1),
            *(z, slope, curve, H),
        )

    def _tau(self, psi: _Array) -> _Array:
        """What to divide each row of ``psi`` by for :meth:`_tempered`."""
        psi = psi + self.known
        apart = np.max(psi, axis=1) - np.min(psi, axis=1)
        return np.maximum(1.0, apart / _APART)

    def _tempered(
        self,
        psi: _Array,
        tau: _Array,
        start: _Array,
        n: _Array,
        anew: bool = False,
    ) -> Inner:
        """The best coefficients for ``psi / tau``, times ``tau``. Their
        slopes ``s`` have ``sum n s Z = 0`` as well, and any such will do.
        Far out, where the rows' ``psi`` are thousands apart, ``g`` has no
        curvature left at the best ones to find them by."""
        by = tau[:, None]
        shown = (psi + self.known) / by
        if self.Z.shape[1] and (anew or np.any(tau > 1.0)):
            # Newton's method goes nowhere from where every row's ``g`` is a
            # straight line: the least squares that take ``z`` to 0 are a start
            n = np.broadcast_to(n, psi.shape)
            p = self.Z.shape[1]
            H = (n @ self.pairs).reshape(len(n), p, p)
            size = np.trace(H, axis1=1, axis2=2)[:, None, None]
            H = H + 1e-10 * (size + 1e-300) * np.eye(p)
            near = -np.linalg.solve(H, ((n * shown) @ self.Z)[..., None])
            near = near[..., 0]
            values = [
                np.sum(n * self._terms(shown + g @ self.Z.T, self.kind)[0], 1)
                for g in (near, start)
            ]
            other = (tau > 1.0) | ~(values[1] >= values[0])
            start = np.where(other[:, None], near, start)
        found = self.inner(shown - self.known, start, n)
        return found._replace(gamma=found.gamma * by)

    def highest(
        self, t: _Array, start: "_Array | None" = None
    ) -> tuple[_Array, Inner]:
        """The log-likelihood at each ``(a, b)`` of ``t`` and its best
        coefficients."""
        if start is None:
            start = np.zeros((len(t), self.Z.shape[1]))
        v = t[:, :1] + t[:, 1:] * self.y
        psi, lam = self.curve.psi_and_lam(v)
        psi, more = self._with_ranges(t, psi)
        found = self.inner(psi, start)
        own = lam @ self.exact + self.failures * np.log(t[:, 1]) + more
        return own + found.value, found

    def settles(self, t: _Array, gamma: _Array) -> bool:
        """Whether the best coefficients at ``(a, b) = t`` are reached, with
        a curvature clear of 0 in every direction."""
        found = self.highest(t[None], gamma[None])[1]
        if not self.Z.shape[1]:
            return True
        size = np.sqrt(self.n @ self.Z**2)
        if not (found.found[0] and np.all(size > 0)):
            return False
        H = found.H[0] / np.outer(size, size)
        return bool(np.linalg.eigvalsh(H)[0] > _CURVED)

    def profile(self, t: _Array) -> tuple[_Array, _Array]:
        """The log-likelihood at the best coefficients of each ``(a, b)`` of
        ``t``, minus infinity where they are not found, and those."""
        v = t[:, :1] + t[:, 1:] * self.y
        psi, lam = self.curve.psi_and_lam(v)
        psi, more = self._with_ranges(t, psi)
        one = np.ones(len(t))
        start = np.zeros((len(t), self.Z.shape[1]))
        found = self._tempered(psi, one, start, self.n, True)
        own = lam @ self.exact + self.failures * np.log(t[:, 1])
        value = own + found.value + more
        good = found.found & np.isfinite(value) & (t[:, 1] > 0)
        return np.where(good, value, -np.inf), found.gamma

    def value(self, t: _Array, gamma: _Array) -> float:
        """The log-likelihood at one ``(a, b)`` and coefficients."""
        psi, lam = self.curve.psi_and_lam(t[0] + t[1] * self.y)
        shown, more = self._with_ranges(t[None], psi[None])
        z = shown[0] + self.known + self.Z @ gamma
        own = lam @ self.exact + self.failures * np.log(t[1]) + more[0]
        return float(own + self._terms(z, self.kind)[0] @ self.n)

    # -- cells --------------------------------------------------------------

    def ceilings(
        self, t: _Array, E: _Array, start: _Array
    ) -> tuple[_Array, _Array, Inner, _Array]:
        return self._ceilings(t, E, start)[:4]

    def _ceilings(
        self, t: _Array, E: _Array, start: _Array
    ) -> tuple[_Array, _Array, Inner, _Array, _Array]:
        """The most that the log-likelihood can be on each parallelogram, of
        the middle ``t`` and half-edges ``E`` (one row of ``E`` for each):
        the ceilings, the values in the middle, the coefficients there, and
        how much each edge adds to the ceiling by its length alone."""
        n, y, exact = self.n, self.y, self.exact
        v = t[:, :1] + t[:, 1:] * y
        at = self.curve.at(v)
        reach = np.sum(np.abs(E[:, :, 1]), axis=1)
        high_b = t[:, 1] + reach
        # ``log b`` is below its tangent at any point: that in the middle, if
        # it is clear of 0
        clear = t[:, 1] > 0.2 * high_b
        base = np.where(clear, t[:, 1], 0.5 * high_b)
        joined = _Ranges.of(self, t, E, clear) if self.many.size else None
        shown, more = self._with_ranges(
            t, at.psi, None if joined is None else joined.omega
        )
        tau = self._tau(shown)
        found = self._tempered(shown, tau, start, self.n)
        s, curve = found.slope, found.curve
        lam = at.lam @ exact
        # (where the slopes are the best ones it is the likelihood; where they
        # are not, what they give is above it)
        psi = shown + self.known
        terms = found.value + np.sum(n * s * (psi - found.z), axis=1)
        value = np.where(tau > 1.0, terms, found.value) + lam + more
        value = value + self.failures * (np.log(base) + t[:, 1] / base - 1.0)
        size = found.size + np.abs(at.lam) @ exact
        size = size + np.sum(n * np.abs(s * psi), axis=1)
        size = size + self.failures * (1.0 + np.abs(np.log(base))) - more

        # The edges as they move v, z and s
        V = E[:, :, :1] + E[:, :, 1:] * y
        wide = np.sum(np.abs(V), axis=1)
        own = at.slope[:, None] * V
        if joined is not None and self.link == "hazard":
            own[:, :, self.row] += joined.slope[:, None] * joined.moves
        moves = self._moved(own, curve, found.H)
        if self.link == "hazard":
            # The slope of a unit found failed long after the law had passed
            # its age is next to 0, and falls to it within the cell: held
            some = (self.kind == FAILED) & (
                np.exp(found.z) * np.sum(np.abs(moves), axis=1) > 0.3
            )
            if some.any():
                curve = np.where(some, 0.0, curve)
                p = self.Z.shape[1]
                H = ((curve * n) @ self.pairs).reshape(len(t), p, p)
                moves = self._moved(own, curve, H)
        D = -curve[:, None] * moves
        room = np.sum(np.abs(D), axis=1)
        low_s, high_s = s - room, s + room

        up, down, lam_up = self.curve.bends(v - wide, v + wide)
        slopes = E[:, :, 1] * (self.failures / base)[:, None] + np.einsum(
            "mki,mi->mk", V, at.lam_slope * exact
        )
        slopes = slopes + np.einsum("mki,mi->mk", own, s * n)
        log_b = np.where(clear, -self.failures / high_b**2, 0.0)
        M_b = log_b[:, None, None] * E[:, :, None, 1] * E[:, None, :, 1]

        def bent(low: _Array, high: _Array) -> _Array:
            """The most of ``s psi''``."""
            return np.maximum(
                np.maximum(low * up, high * up),
                np.maximum(-low * down, -high * down),
            )

        with np.errstate(invalid="ignore"):
            lam_part = np.where(exact > 0, lam_up, 0.0) * exact
            still = lam_part + bent(s, s) * n
            M = np.einsum("mki,mli->mkl", V * still[:, None], V) + M_b
            zero = np.zeros(len(t))
            rise, rise_still = zero, zero
            if joined is not None:
                if self.link == "odds":
                    pull = np.broadcast_to(1.0, joined.slope.shape)
                    pulls = pull, pull, pull
                    slopes = slopes + np.einsum(
                        "mkr,mr->mk", joined.moves, joined.slope * self.many
                    )
                else:
                    row = self.row
                    pulls = s[:, row], low_s[:, row], high_s[:, row]
                M_ranges, rise_still = joined.most(
                    pulls[0], pulls[0], self.many
                )
                M = M + M_ranges
            top_still = _top(slopes, M) + rise_still
            moving = lam_part + bent(low_s, high_s) * n
            conjugate = _most_conjugate(self.link, low_s, high_s, self.kind)
            # (nothing is asked of a slope that is held)
            conjugate = np.where(room > 0, conjugate, 0.0)
            across = np.einsum("mki,mli->mkl", D * n, own)
            M = (
                np.einsum("mki,mli->mkl", V * moving[:, None], V)
                + across
                + np.swapaxes(across, 1, 2)
                + np.einsum("mki,mli->mkl", D * (conjugate * n)[:, None], D)
                + M_b
            )
            if joined is not None:
                M_ranges, rise = joined.most(pulls[1], pulls[2], self.many)
                M = M + M_ranges
            top = np.where(tau > 1.0, np.inf, _top(slopes, M) + rise)
        top = np.where(np.isfinite(top), top, np.inf)
        top_still = np.where(np.isfinite(top_still), top_still, np.inf)
        highest = value + np.minimum(top, top_still)
        size = size + np.abs(slopes).sum(axis=1)
        highest = np.where(found.found, highest + _ROUNDING * size, np.inf)
        gives = np.einsum("mkk->mk", M)
        here = np.where(t[:, 1] > 0, value, -np.inf)
        here = np.where(clear & (tau == 1.0), here - _ROUNDING * size, -np.inf)
        return highest, here, found, gives, M

    def _moved(self, own: _Array, curve: _Array, H: _Array) -> _Array:
        """How the ``z`` move along each edge, of which ``own`` is ``psi``'s
        part, with the best coefficients moving along."""
        p = self.Z.shape[1]
        if not p:
            return own
        pull = (own * (curve * self.n)[:, None]) @ self.Z
        unit = np.sqrt(np.einsum("mii->mi", H))
        unit = np.where(unit > 0, unit, 1.0)
        H = H / (unit[:, :, None] * unit[:, None, :])
        H = np.where(np.isfinite(H), H, 0.0) + 1e-13 * np.eye(p)
        back = np.linalg.solve(H[:, None], (pull / unit[:, None])[..., None])
        return own - (back[..., 0] / unit[:, None]) @ self.Z.T

    def bend(self, t: _Array, E: _Array, start: _Array) -> _Array:
        """The second derivative along ``E`` of the ceiling at ``t``."""
        return self._ceilings(t, E, start)[4]

    # -- far out ------------------------------------------------------------

    def arcs(self, first: _Array, last: _Array) -> tuple[_Array, _Array]:
        """The least and the most of ``v / r = cos + y sin`` of each row over
        the angles from ``first`` to ``last``: at an end, or where it turns.
        (A little further, for rounding.)"""
        size = np.hypot(1.0, self.y)
        ends = [
            np.cos(u)[:, None] + np.sin(u)[:, None] * self.y
            for u in (first, last)
        ]
        low, high = np.minimum(*ends), np.maximum(*ends)
        for turn in (-2.0 * np.pi, 0.0, 2.0 * np.pi):
            u = np.arctan2(self.y, 1.0) + turn
            passes = (first[:, None] <= u) & (u <= last[:, None])
            high = np.where(passes, size, high)
            u = u + np.pi
            passes = (first[:, None] <= u) & (u <= last[:, None])
            low = np.where(passes, -size, low)
        return low - 1e-14 * size, high + 1e-14 * size

    def pulls(
        self,
        t: _Array,
        low: _Array,
        high: _Array,
        start: _Array,
        even: "_Array | None" = None,
    ) -> tuple[_Array, _Array, _Array, Inner]:
        """What :meth:`beyond` takes for wedges with ``v / r`` from ``low`` to
        ``high``: the weights of the rows that it goes by, and their slopes
        ``s``; and the ceiling that they give at the ``(a, b)`` of ``t``, and
        the log-likelihood there at the coefficients found.

        A unit still running adds at most 0, and as much as 0 where the law
        has moved past its age, so that it can only be left out; so can one
        found failed, where the law has not reached it.

        The slopes are those of :meth:`_tempered`; or, where ``even``, those
        for a ``psi`` that rises as a line with ``y`` from far off, so that
        no few rows decide them."""
        below, above = self.curve.sides
        out = np.zeros(low.shape, dtype=bool)
        if below.power:
            out |= (self.kind == RUNNING) & (low < 0)
        if above.power:
            out |= (self.kind == FAILED) & (high > 0)
        # (what a range adds is at most 0 as a whole: it is left out)
        n = np.where(out, 0.0, self.alone)
        psi, lam = self.curve.psi_and_lam(t[:, :1] + t[:, 1:] * self.y)
        by = psi
        if even is not None and even.any():
            v = t[:, :1] + t[:, 1:] * self.y
            line = 8.0 * v / np.max(np.abs(v), axis=1)[:, None] + 3.0 * self.y
            by = np.where(even[:, None], line, psi)
        found = self._tempered(by, self._tau(by), start, n, True)
        psi = psi + self.known
        own = lam @ self.exact + self.failures * np.log(t[:, 1])
        s, z = found.slope, found.z
        g_star = self._terms(z, self.kind)[0] - s * z
        most = own + np.sum(n * (g_star + s * psi), axis=1)
        shown, more = self._with_ranges(t, psi)
        every = self._terms(shown + found.gamma @ self.Z.T, self.kind)[0]
        size = np.sum(self.n * (np.abs(every) + np.abs(psi)), axis=1)
        here = own + every @ self.n + more - _ROUNDING * size
        return n, most, here, found

    def beyond(
        self,
        r: _Array,
        to: _Array,
        first: _Array,
        last: _Array,
        n: _Array,
        found: Inner,
    ) -> tuple[_Array, _Array]:
        """For each wedge of the angles ``first`` to ``last``: a ceiling on
        the log-likelihood at the distances from ``r`` to ``to``, with the
        slopes ``s`` of ``found`` (of any ``(a, b)``, and of the weights
        ``n``, none above the rows' own), and whether it is shown to fall
        along the rays from ``to`` on."""
        exact = self.exact
        s, z = found.slope, found.z
        low, high = self.arcs(first, last)
        near, far = r[:, None], to[:, None]
        low_v = np.minimum(near * low, far * low)
        high_v = np.maximum(near * high, far * high)
        psi_low, lam_low = self.curve.psi_and_lam(low_v)
        psi_high, lam_high = self.curve.psi_and_lam(high_v)
        # psi rises, and lam falls, rises or falls and then rises, so that its
        # most is at an end
        g_star = self._terms(z, self.kind)[0] - s * (z - self.known)
        terms = n * (g_star + s * np.where(s > 0, psi_high, psi_low))
        own = np.where(exact > 0, np.maximum(lam_low, lam_high), 0.0) * exact
        upright = (first <= 0.5 * np.pi) & (last >= 0.5 * np.pi)
        most_sin = np.maximum(np.sin(first), np.sin(last))
        log_b = np.log(to * np.where(upright, 1.0, most_sin))
        arc = terms.sum(axis=1) + own.sum(axis=1) + self.failures * log_b
        size_of = np.abs(terms).sum(axis=1) + np.abs(own).sum(axis=1)
        arc = arc + _ROUNDING * size_of
        good = found.found & np.isfinite(arc)
        falls = self._never_rises(far * low, far * high, s, n)
        return np.where(good, arc, np.inf), falls

    def _never_rises(
        self, low: _Array, high: _Array, s: _Array, n: _Array
    ) -> _Array:
        """Whether ``r dB/dr`` is at most 0 from the arc on, for ``v`` from
        ``low`` to ``high`` on it: each term is what grows with ``r`` and at
        most a number.

        What grows is a power ``c |v|^k`` or ``c |v| exp(|v|)``. The powers
        all have the same ``k``, so their sum goes as ``r^k`` and what is
        negative enough at the arc stays so. Where some exponential is above
        0, those below 0 with an exponent no smaller than any of its kind
        have to make up for it and for everything else: over them, each of
        the others falls as ``r`` grows."""
        by_order = self._falls_by_order(low, high, s * n)
        exact = self.exact
        below, above = self.curve.sides
        up = s > 0
        weight = np.abs(s) * n
        rest = np.full(s.shape, -np.inf)
        powers = np.zeros(len(s))
        helps, harms = [], []
        for side, near, far in (
            (below, np.maximum(-high, 0.0), np.maximum(-low, 0.0)),
            (above, np.maximum(low, 0.0), np.maximum(high, 0.0)),
        ):
            # ``near`` and ``far``: the least and most of |v| on this side
            there = far > 0
            # v psi' is minus the size below 0 and the size above it
            good = up if side is below else ~up
            low_rest, most_lam = -side.low, 0.0 if side.steep else side.most
            if not side.power:
                # (v psi' rises and v lam' falls, from their values here)
                begins = self.curve.at(near)
                low_rest = -near * begins.slope
                most_lam = near * begins.lam_slope
            bound = np.where(up, side.high, low_rest) * weight
            bound = bound + exact * most_lam
            rest = np.maximum(rest, np.where(there, bound, -np.inf))
            if side.power:
                size = np.where(good, near, far)
                sign = np.where(good, -1.0, 1.0)
                if side.steep:
                    # v lam' is at most |v|. Half of a row's own fall makes up
                    # for that but for a number: v (1 - c exp(v)) is at most
                    # log(1 / c), or 0
                    own = good & there & (exact > 0)
                    share = 0.5 * np.abs(s)
                    cover = np.log(
                        1.0 / np.minimum(np.where(own, share, 1), 1)
                    )
                    steep_rest = np.where(own, exact * cover, 0.0)
                    steep_line = np.sum(np.where(good, 0, exact) * far, axis=1)
                    # (on this side: the other has the whole weight)
                    here = np.where(own, 0.5 * weight, weight)
                    helps.append(np.where(good & (near > 0), here, 0.0) * near)
                    harms.append(np.where(there & ~good, here, 0.0) * far)
                    helps.append(near)
                    harms.append(far)
                else:
                    grows = sign * weight * size**side.power
                    powers = powers + np.sum(
                        np.where(there, grows, 0.0), axis=1
                    )
        # (a row at v = 0 stays there)
        rest = np.where(np.isfinite(rest), rest, 0.0)
        constant = self.failures + rest.sum(axis=1)
        if not helps:
            return by_order | (powers + constant <= 0.0) & (powers <= 0.0)
        # helps and harms: (weight |v|, |v|) of the steep side
        constant = constant + steep_rest.sum(axis=1)
        gain, gain_at = helps
        loss, loss_at = harms
        worst = np.max(np.where(loss > 0, loss_at, 0.0), axis=1)
        top = np.maximum(worst, np.max(np.where(gain > 0, gain_at, 0), axis=1))
        use = (gain > 0) & (gain_at >= worst[:, None])
        with np.errstate(over="ignore", under="ignore"):
            made = np.sum(
                np.where(use, gain * np.exp(gain_at - top[:, None]), 0.0),
                axis=1,
            )
            lost = np.sum(
                np.where(loss > 0, loss * np.exp(loss_at - top[:, None]), 0.0),
                axis=1,
            )
            line = steep_line * np.exp(-top)
            # (at least 0: what is below 0 does not grow with the rest)
            others = np.maximum(powers, 0.0) + constant
            others = np.maximum(others, 0.0) * np.exp(-top)
        # The steep side alone falls, and so do the powers with the rest; or
        # it makes up for them too
        alone = lost + line <= made
        by_steep = lost + line + others <= made
        by_power = alone & (powers + constant <= 0.0) & (powers <= 0.0)
        return by_steep | by_power | by_order

    def _falls_by_order(
        self, low: _Array, high: _Array, pull: _Array
    ) -> _Array:
        """:meth:`_never_rises` by the order of the rows, for the slopes
        times weights ``pull``.

        ``F(v) = v psi'(v)`` rises, is 0 at 0, and ``v`` rises with ``y``. So
        its part above 0 is 0 up to some row and rises from there, and the
        sum of ``pull`` times it is the sum of its steps, each times the sum
        of ``pull`` from that row to the last. Where those are all at most 0,
        the steps up to any one row give at most the largest of theirs times
        that row's ``F``, which rises with ``r``. Below 0 it is the same from
        the other end, with sums from the first row on that are at least 0.
        On a steep side ``v lam'`` is at most ``|v|``, which is at most
        ``_LINE + exp(-_LINE) |F|``."""
        # (rows of one age move together)
        low, high = low[:, self.begins], high[:, self.begins]
        pull = np.add.reduceat(pull, self.begins, axis=1)
        exact = np.add.reduceat(self.exact, self.begins)
        below_above = self.curve.sides
        total = np.full(len(pull), self.failures)
        can = np.ones(len(pull), dtype=bool)
        most = np.full(pull.shape, -np.inf)
        for side, sign, near, far in (
            (below_above[1], 1.0, low, high),
            (below_above[0], -1.0, -high, -low),
        ):
            there = far > 0
            tied = pull * sign
            if side.steep:
                tied = tied + np.exp(-_LINE) * exact
            most = np.where(
                there,
                np.maximum(most, _LINE if side.steep else side.most),
                most,
            )
            if sign > 0:
                sums = np.cumsum(tied[:, ::-1], axis=1)[:, ::-1]
            else:
                sums = np.cumsum(tied, axis=1)
            sums = np.where(there, sums, -np.inf)
            can &= np.all(sums <= 0, axis=1)
            near = np.maximum(near, 0.0)
            F = near * self.curve.at(sign * near).slope
            F = np.where(np.isfinite(F), F, 1e300)
            if sign > 0:
                so_far = np.maximum.accumulate(sums, axis=1)
            else:
                so_far = np.maximum.accumulate(sums[:, ::-1], axis=1)[:, ::-1]
            gain = np.where(F > 0, so_far * F, 0.0)
            total += np.min(gain, axis=1, initial=0.0)
        most = np.where(np.isfinite(most), most, 0.0)
        return can & (total + most @ exact <= 0.0)


# -- the proof ----------------------------------------------------------------


class Covered(NamedTuple):
    """What :func:`cover` found."""

    #: Whether nothing is more than ``above`` higher than the fit.
    done: bool
    above: float = 0.0
    #: An ``(a, b)`` and coefficients that are higher, where some are.
    higher: "tuple[_Array, _Array] | None" = None
    #: How many cells and wedges were looked at.
    cells: int = 0
    wedges: int = 0
    why: str = ""


def _wedges(
    problem: Problem, level: float, t: _Array, gamma: _Array
) -> tuple["_Array | None", int, "tuple[_Array, _Array] | None"]:
    """The corners of a region outside of which nothing is as high as
    ``level``, cut out by wedges from the origin; how many were looked at;
    and an ``(a, b)`` with its coefficients that is higher, if met."""
    angles = np.linspace(0.0, np.pi, _WEDGES + 1)
    first, last = angles[:-1], angles[1:]
    r = np.full(_WEDGES, max(1.2 * float(np.hypot(*t)) + 0.3, 1.0))
    #: From where on nothing is as high, as far as is known: up to ``r``
    clear = r.copy()
    start = np.tile(gamma, (_WEDGES, 1))
    tries = np.zeros(_WEDGES, dtype=int)
    seen, corners = 0, [np.zeros((1, 2))]
    for _ in range(_ROUNDS):
        seen += len(r)
        size = len(r)
        done = np.zeros(size, dtype=bool)
        low = np.zeros(size, dtype=bool)
        #: Whether the arc is below, and how far out all is
        below, to = np.zeros(size, dtype=bool), r.copy()
        for even in (False, True):
            # The slopes are those in the middle of the arc, then at either
            # end of it; and where the first did not do, even ones
            some = np.flatnonzero(~done & ((tries > 0) | (not even)))
            if not some.size:
                continue
            f, l, R = first[some], last[some], r[some]
            share = 0.5 if even else np.choose(tries[some] % 3, _SHARES)
            u = f + share * (l - f)
            at = R[:, None] * np.column_stack([np.cos(u), np.sin(u)])
            low_c, high_c = problem.arcs(f, l)
            n, most_at, here, found = problem.pulls(
                at, low_c, high_c, start[some], np.full(len(some), even)
            )
            here = np.where(found.found, here, -np.inf)
            k = int(np.argmax(here))
            if here[k] > level + _HIGHER:
                return None, seen, (at[k], found.gamma[k])
            if not even:
                start[some[found.found]] = found.gamma[found.found]
            low[some] |= most_at < level - 5.0
            for grow in (1.0, _GROW, 1.0 + 0.25 * (_GROW - 1.0)):
                j = np.flatnonzero(~done[some] & (to[some] < grow * R))
                if grow == 1.0:
                    j = np.arange(len(some))
                if not j.size:
                    break
                most, falls = problem.beyond(
                    R[j],
                    grow * R[j],
                    f[j],
                    l[j],
                    n[j],
                    Inner(*(part[j] for part in found)),
                )
                good = most <= level
                done[some[j[good & falls]]] = True
                below[some[j[good]]] = True
                to[some[j[good]]] = grow * R[j[good]]
        # The arc is inside the triangle on its chord, moved out by this
        out = clear[done] / np.cos(0.5 * (last[done] - first[done]))
        for end in (first[done], last[done]):
            corners.append(
                out[:, None] * np.column_stack([np.cos(end), np.sin(end)])
            )
        if done.all():
            return np.vstack(corners), seen, None
        # Halved where the ceiling is above the fit and that in the middle
        # is not, or three times further out did not do; else further out
        halved = low & (~below | (tries >= 3))
        known = to > r
        clear = np.where(known | halved, clear, _GROW * r)
        r = np.where(halved, r, np.where(known, to, _GROW * r))
        tries = np.where(halved, 0, tries + 1)
        u = 0.5 * (first + last)
        first, last, r, clear, tries, start = (
            np.concatenate([one[~done], other[~done & halved]])
            for one, other in (
                (first, u),
                (np.where(halved, u, last), last),
                (r, r),
                (clear, clear),
                (tries, tries),
                (start, start),
            )
        )
        if len(r) + seen > _MOST_WEDGES or np.max(r) > _FAR:
            break
    return None, seen, None


def _ends(
    problem: Problem, level: float, t: _Array, along: _Array, gamma: _Array
) -> "tuple[_Array, int] | None":
    """The two ends, as multiples of ``along`` from ``t``, of the part of a
    line of ``(a, b)`` outside of which nothing is as high as ``level``."""
    ends, seen = [], 0
    for side in (-1.0, 1.0):
        to, start = side * along, gamma[None]
        if to[1] < 0:
            # down to b = 0
            ends.append(-side * t[1] / to[1])
            continue
        step = max(2.0 * float(np.hypot(*t)), 2.0)
        while step < _FAR:
            at = t + step * to
            r, u = float(np.hypot(*at)), float(np.arctan2(at[1], at[0]))
            # Beyond it the line is in the wedge from there to its own
            # direction, at a greater distance from the origin
            last = float(np.arctan2(abs(to[1]), to[0]))
            wedge = np.array([min(u, last)]), np.array([max(u, last)])
            n, _, _, found = problem.pulls(
                at[None], *problem.arcs(*wedge), start
            )
            most, falls = problem.beyond(
                np.array([r]), np.array([r]), *wedge, n, found
            )
            seen += 1
            if most[0] <= level and falls[0]:
                break
            if found.found[0]:
                start = found.gamma
            step *= 1.5
        else:
            return None
        ends.append(side * step)
    return np.array(ends), seen


def _frame(problem: Problem, t: _Array, free: _Array, gamma: _Array) -> _Array:
    """The free directions of ``(a, b)``, as rows, one standard error long
    each and at right angles in those units, as near as is known."""
    size = 1e-3 * max(float(t[1]), 1e-6)
    E = size * free[None]
    M = problem.bend(t[None], E, gamma[None])[0]
    if not np.all(np.isfinite(M)):
        return free * max(float(t[1]), 1e-6)
    values, axes = np.linalg.eigh(-M / size**2)
    least = 1e-6 * max(float(np.max(np.abs(values))), 1e-12)
    return (axes / np.sqrt(np.maximum(np.abs(values), least))).T @ free


def _cells(
    problem: Problem,
    level: float,
    t: _Array,
    gamma: _Array,
    frame: _Array,
    corners: _Array,
    limit: int,
) -> Covered:
    """Whether nothing is higher than ``level`` inside the hull of
    ``corners``, by :meth:`Problem.ceilings` on the cells of a box around it
    that lies along ``frame``, halved where they have to be."""
    inverse = finite_pinv(frame)
    u = (corners - t) @ inverse
    low, high = u.min(axis=0), u.max(axis=0)
    # (a little wider, for rounding)
    middle, half = 0.5 * (low + high), 0.5 * (high - low) * (1.0 + 1e-9)
    d = len(frame)
    normals, offsets = np.zeros((0, d)), np.zeros(0)
    if d == 2:
        normals, offsets = _hull(u)
    centre, half = middle[None], half[None]
    start = gamma[None]
    batch = int(min(max(_AT_ONCE // len(problem.y), 16), 256))
    seen, above = 0, 0.0
    while len(centre):
        if seen > limit:
            return Covered(False, above, None, seen, why="cells")
        c, h, g = centre[-batch:], half[-batch:], start[-batch:]
        centre, half, start = centre[:-batch], half[:-batch], start[:-batch]
        nearest = c @ normals.T - h @ np.abs(normals).T
        inside = np.all(nearest <= offsets, axis=1)
        c, h, g = c[inside], h[inside], g[inside]
        if not len(c):
            continue
        seen += len(c)
        E = h[:, :, None] * frame[None]
        at = t + c @ frame
        most, here, found, gives = problem.ceilings(at, E, g)
        k = int(np.argmax(here))
        if here[k] > level + _HIGHER:
            return Covered(False, above, (at[k], found.gamma[k]), seen)
        over = most - level
        left = ~(over <= _ALLOWED)
        above = max(above, float(np.max(over[~left], initial=0.0)))
        g = np.where(found.found[:, None], found.gamma, g)[left]
        c, h = c[left], h[left]
        centre, half, start = _quarters(c, h, g, (centre, half, start))
    return Covered(True, above, None, seen)


def _quarters(
    c: _Array, h: _Array, g: _Array, others: tuple
) -> tuple[_Array, _Array, _Array]:
    """``others`` and the parts of the cells with the centres ``c`` and
    half-widths ``h``: four of each, cut across both ways, or twice across
    the longer where that is more than twice the other; in one dimension
    two."""
    if c.shape[1] == 1:
        moves = np.array([[-1.0], [1.0]])[:, None] * (0.5 * h)
        parts = [(c + move, 0.5 * h, g) for move in moves]
    else:
        long = np.argmax(h, axis=1)
        row = np.arange(len(c))
        thin = h[row, long] > 2.0 * h[row, 1 - long]
        size = 0.5 * h
        size[row[thin], long[thin]] *= 0.5
        size[row[thin], 1 - long[thin]] *= 2.0
        parts = []
        for one, two, along in (
            (-1, -1, -3),
            (-1, 1, -1),
            (1, -1, 1),
            (1, 1, 3),
        ):
            move = size * np.array([one, two])
            move[thin] = 0.0
            move[row[thin], long[thin]] = along * size[row, long][thin]
            parts.append((c + move, size, g))
    first, second, third = zip(*parts)
    return (
        np.concatenate([others[0], *first]),
        np.concatenate([others[1], *second]),
        np.concatenate([others[2], *third]),
    )


def _hull(points: _Array) -> tuple[_Array, _Array]:
    """The sides of the hull of ``points`` in a plane, as outward normals and
    how far each is out (a little further, for rounding)."""
    from scipy.spatial import ConvexHull

    size = np.max(np.abs(points), axis=0)
    size = np.where(size > 0, size, 1.0)
    sides = ConvexHull(points / size).equations
    return sides[:, :2] / size, -sides[:, 2] + 1e-9


def cover(
    problem: Problem, t: _Array, gamma: _Array, free: "_Array | None" = None
) -> Covered:
    """Whether ``(a, b) = t`` and ``gamma`` are as high as anything, but for
    :data:`_ALLOWED`; or what is higher. ``free`` is the one direction in
    which ``(a, b)`` can move from there (up to ``b = 0``), where it is not
    both."""
    level = problem.value(t, gamma)
    limit = min(_CELLS, _WORK // max(len(problem.y), 1))
    if not np.isfinite(level) or not problem.failures > 0:
        return Covered(False, why="no value")
    if limit < 200:
        return Covered(False, why="too many rows")
    with np.errstate(all="ignore"):
        if not problem.settles(t, gamma):
            return Covered(False, why="coefficients")
        if free is None:
            corners, wedges, higher = _wedges(problem, level, t, gamma)
            free = np.eye(2)
        else:
            free = (free / np.hypot(*free))[None]
            found = _ends(problem, level, t, free[0], gamma)
            corners, wedges, higher = None, 0, None
            if found is not None:
                corners = t + found[0][:, None] * free
                wedges = found[1]
        if corners is None:
            return Covered(False, 0.0, higher, 0, wedges, "far")
        frame = _frame(problem, t, free, gamma)
        out = _cells(problem, level, t, gamma, frame, corners, limit)
    return out._replace(wedges=wedges)
