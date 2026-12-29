r"""Proof that a fit to units seen through windows (``tl``, ``tr``) is the
maximum of its likelihood, or that there is none: a ceiling on the
log-likelihood over every member of the family.

The families are those of a place and a spread: Normal, Logistic, Gumbel and
GumbelLEV, and on the log of the age LogNormal, LogLogistic and Weibull (and
the discrete ones made of them), with any censoring and any windows. Their
truncated likelihood is not concave and can have two peaks, a Logistic's even
where failures were only watched from a late age on (:func:`check`). So a
zero slope proves nothing. What does is that nowhere is higher.

This takes about as long as the fit, up to some hundred rows, and longer than
it for more. So no fit runs it: it is there to be asked.

The setting
-----------
A unit failed at an age ``y`` (or its log) in ``[p, q]`` and is in the data
because that is in its window ``[l, r]``; an exact failure has ``p = q``. The
ages are scaled so that every finite one is from 0 to 1. A member is ``z = a y
+ b`` with ``a > 0``, where ``z`` has a density ``g`` with a concave log and
its mode at 0, distribution function ``G`` and ``S = 1 - G``. A row's *share*
is the log of the probability of its range over that of its window (of its
density over it), and ``L`` is the sum of the shares. A range's share is at
most 0. The mirror image ``y -> 1 - y``, ``z -> -z`` swaps ``G`` and ``S``.
Below, ``psi(y) = log g(a y + b)``, but for what does not depend on ``y``.

1. The ceiling of a box
-----------------------
In two coordinates of the members, on a box with its centre ``v0`` and half
its sides ``R``,

.. math:: L(v) \le L(v_0) + \sum_i |\partial_i L(v_0)| R_i + Q / 2,

``Q`` being at least the second derivative of ``L`` along ``v - v0`` anywhere
on the way, for every ``v`` in the box. Along such a step let ``f`` and ``X``
be the first and second derivatives of ``psi``. A share is the log of an
integral of ``e^psi`` less that of another, so its second derivative is

.. math:: E[X | range] - E[X | window] + Var[f | range] - Var[f | window],

at most the change of ``X`` over the window plus a quarter of the square of
the change of ``f`` over the range. A row counts as 0 where that is lower.
Boxes whose ceiling is not under what is asked are halved until each is.

2. The charts
-------------
They cover every ``a`` up to some ``A`` and reach the limits of the family at
their edges, where ``L`` stays smooth, so that a finite number of boxes will
do however near to a limit the fit is.

- *Next to the ages* (:func:`_plane`): ``(a, a c + b)`` for some age ``c``,
  with ``-low <= a + b`` and ``b <= up``. Here ``f = rho dz`` and ``X = -kappa
  dz^2``, ``rho`` and ``-kappa`` being the first two derivatives of ``log g``.
  Another bound is that of the row's own concavity: the log of the mass of a
  range is concave in ``(a, b)`` (Prekopa 1973), so the second derivative is
  at most minus that of the window's, which is at most ``(da / a)^2 +
  E[kappa] dz^2``. Where the window's ends are both far from the mode it is
  what their densities say (:func:`_bend`), next to nothing. The edge ``a =
  0`` is the flat laws.
- *The tails*, ``b >= up`` and its mirror image, where the law seen in the
  windows tends to an exponential one. For the logistic law and the largest
  value's (:func:`_tail_by_slope`): ``(a, e)``, ``e = e^-b``, with ``psi = -a
  y - phi(e e^(-a y))``, ``phi(x)`` being ``2 log(1 + x)`` or ``x``, and the
  edge ``e = 0``. For the smallest value's (:func:`_tail_by_rate`): ``(h,
  a)``, ``h = a e^b``, with ``psi = a y - h (e^(a y) - 1) / a`` and the edge
  ``a = 0``. For the normal (:func:`_tail_of_normal`): ``(h, k) = (a b,
  a^2)``, with ``psi = -h y - k y^2 / 2`` and the edge ``k = 0``. It is linear
  in them, so ``X = 0``, and beyond the start of a range without an end the
  density falls at a rate ``H`` or more, so that ``E t^m <= m! / H^m`` there.
  Rows without a window's start are bounded by what ``S`` and ``G`` are at
  ``up``.

3. Steep members, ``a >= A``
----------------------------
They are told by the place ``m`` of their mode, in stretches ``[m1, m2]``
(:func:`_steep_cells`). For a row above the mode (below it, the mirror image),
with ``D`` the lesser of ``p - m2`` and ``p - l``:

- a range has at most ``-(log S(c) - log S(p))``, ``c`` being the later of
  ``l`` and ``m2``;
- a failure, whose density is at least that half-way over a stretch of ``D /
  2``: ``log(2 / D)`` less what ``log g`` rises by from there to half-way;
- and, going ``min(1/a, p - l)`` towards the mode, ``log K + log max(a, 1 /
  (p - l))``, with ``K = g(0) / min(g(-1), g(1))``. This one holds wherever
  the mode is;
- either has at most its share of the window from ``c`` on, at ``a = A`` and
  ``m = m2``: there it is the log of 1 over an integral of ``e^(psi(y) -
  psi(p))``, which neither a larger ``a`` nor a mode farther off makes
  smaller;
- a failure at the very start of its window has no room towards the mode.
  Where the hazard is at most 1 it has at most ``log a - log(1 - e^(-k a (r -
  p)))``, ``k`` the hazard's least above the mode; for the smallest value's
  law ``a (p - m1)`` more, and for the normal ``1 + log max(1 / (r - p), a +
  a^2 (p - m1))``.

*For every* ``a >= A`` *at once*: each loss of the first two kinds is an
integral over a stretch of ``a`` times something that rises with ``a``, so
``a`` times its slope is at least itself. Where the losses at ``A`` are more
than the number of terms that grow as ``log a`` (and what grows as ``a``), the
sum only falls from there on. *For a mode ever farther off* the losses above
it grow by at least ``a`` times themselves a unit of distance, which has to
outweigh what the failures at their windows' starts gain.

A tail is ended in the same way (:func:`_far_tail`), beyond some ``h``.

4. Ranges that only touch
-------------------------
Where every range that ends or starts inside its window can hold failures
gathered on both sides of one age ``c``, no row loses anything as ``a`` grows
with ``s = a c + b`` held, and ``L`` tends to ``u log G(s) + v log S(s)`` for
the ``u`` units whose ranges end there and the ``v`` whose start there. Before
the limit a window lacks some mass ``x`` beyond its other ends, and its row
has ``-log(1 - x)`` more at most (:class:`_Touching`). That falls with ``a``,
so it is under any level above the limit from some ``a`` on.

5. What follows
---------------
Where nothing is above the fit by more than :data:`WITHIN`, that is the most
that the fit is short by. There is a maximum, as the fit is above every limit
(``_truncated_maximum.number_to_beat``), which is asked first.

*No maximum* (:func:`none_reaches`). Next to a limit law ``L`` comes as near
to its value as one likes, so no ceiling will be under that. But on a box that
begins at an edge, a slope that is below 0 all over it, down from the edge,
says that ``L`` is below the law it starts from, however near. The slopes'
change over a box is bounded as in section 1: that of ``E[g1 | range] - E[g1 |
window]`` is a change of ``E g1'`` and two covariances. Where the best limit
is exponential or flat and that slope is below 0 at it, this ends, and no
member reaches the limit. It is not known here where the slope is 0 too (the
middles of the ranges and of the windows balance, or a tie), nor where the
best limit is one age that ranges touch at from both sides, but for the rows
that ``_truncated_maximum`` refuses by comparing their windows.

Rounding
--------
Every ceiling has added to it what its numbers can be off by, from the sizes
of their terms (:data:`_ROUNDING`). The special functions are taken to be
right to some last digits. Boxes are halved at a number that both halves
share, so they cover what they came from.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import log_ndtr

from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.own_law import known_class

from ._truncated_maximum import (
    _FAMILIES,
    FAR_FOR_A_PROOF,
    Rows,
    _law_behind,
    _scaled,
    best_limit,
    limits_bound,
    member_above,
    number_to_beat,
    params_at,
    place_and_spread,
    settled,
    truncated_rows,
    windows_prove_none,
)
from ._windowed_laws import (
    LAWS,
    MIRROR,
    NORMAL,
    SMALLEST,
    Array,
    Law,
    Units,
    log1mexp,
    shares,
)
from .share_proof import split_zeros, zero_share

#: The rounding allowed for, in units of the last digit of what
#: ``_windowed_laws.Shares`` says: some six times the most that was found
#: against 60 digits.
_ROUNDING = 40.0 * float(np.finfo(float).eps)
#: How much higher than the fit a ceiling may be.
WITHIN = 5e-7
#: The most entries (boxes times rows) worked out at once.
_AT_ONCE = 100_000
#: Beyond here a box is empty or a tail, and a number a little larger.
_MORE = 1.0 + 1e-12


class _Problem:
    """Units under a law of ``z``, and how far out each tail begins: ``b >=
    up`` is the upper tail, where every age is above the mode."""

    def __init__(self, law: Law, units: Units, up: float) -> None:
        self.law, self.units, self.up = law, units, up
        self.mirror = MIRROR[law.name]
        self.closed = np.isfinite(units.l) & np.isfinite(units.r)
        self.found = np.isinf(units.p) & ~units.exact
        self.running = np.isinf(units.q)
        self.counts = float(np.sum(units.n))


class _Bounds(NamedTuple):
    """For boxes, a line each: the ceiling, whether to halve the first side,
    the log-likelihood at the centre, and whether the box begins at an edge
    of the half-plane and the log-likelihood in it is below its value there
    (:func:`_down`)."""

    top: Array
    first: Array
    centre: Array
    down: "Array | None" = None


def _down(
    p: _Problem, keep: "Array | None", slope: Array, off: Array
) -> Array:
    """The most of a slope of the log-likelihood over boxes, from the most of
    each row's and what that can be off by; infinite where a row has none."""
    n = p.units.n if keep is None else p.units.n[keep]
    most = slope @ n + _ROUNDING * ((off + np.abs(slope)) @ n)
    return np.where(np.isnan(most), np.inf, most)


def _box(boxes: Array) -> "tuple[Array, ...]":
    """The ends of each box, its centre and half its sides, as columns."""
    x1, x2, y1, y2 = (boxes[:, k, None] for k in range(4))
    middle = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    # (the centre may be off by its last digit)
    half = (x2 - x1) / 2.0 * _MORE, (y2 - y1) / 2.0 * _MORE
    return x1, x2, y1, y2, *middle, *half


def _put_together(
    p: _Problem,
    keep: "Array | None",
    values: "tuple[Array, ...]",
    cost: "Callable[[Array, Array], Array]",
    half: "tuple[Array, Array]",
    more: "Array | float" = 0.0,
) -> _Bounds:
    """The ceiling of boxes from each row's: its value at the centre, its two
    slopes and what those two can be off by (``values``), and a bound on its
    second derivative along a step that is no longer than given (``cost``).
    A range has at most 0, and that is taken where it is the lower."""
    v, x, y, off, off_x, off_y = values
    n, exact = p.units.n, p.units.exact
    if keep is not None:
        n, exact = n[keep], exact[keep]
    rx, ry = half
    second = cost(rx, ry)
    own = v + np.abs(x) * rx + np.abs(y) * ry + second / 2.0
    flat = ~exact & ~(own < 0)
    zero = np.zeros_like(rx)
    sides = []
    for slope, r, alone in (
        (x, rx, cost(rx, zero)),
        (y, ry, cost(zero, ry)),
    ):
        line = np.abs(np.where(flat, 0.0, slope) @ n) * r[:, 0]
        sides.append((line, (alone / 2.0 + flat * np.abs(slope) * r) @ n))
    rounding = _ROUNDING * ((off + off_x * rx + off_y * ry) @ n)
    centre = v @ n
    top = np.where(flat, 0.0, v) @ n + sides[0][0] + sides[1][0]
    top = top + np.where(flat, 0.0, second) @ n / 2.0 + rounding
    first, other = (line + rest for line, rest in sides)
    return _Bounds(
        np.where(np.isnan(top), np.inf, top) + more,
        np.where(
            np.isfinite(first) & np.isfinite(other),
            first >= other,
            rx[:, 0] >= ry[:, 0],
        ),
        centre - rounding + more,
    )


# The charts
# ----------


def _bend(
    law: Law, mirror: Law, low: Array, high: Array, dl: Array, dr: Array
) -> Array:
    """The most of minus the second derivative of the log of a window's mass
    along a step that moves its ends by ``dl`` and ``dr``, where they stay
    below ``low`` and above ``high``; infinite where those are too near."""
    far = (low <= -law.outwards) & (high >= law.outwards)
    outside = np.zeros_like(low)
    first, second = np.zeros_like(low), np.zeros_like(low)
    for z, d, own, z_own in (
        (low, dl, mirror, -low),
        (high, dr, law, high),
    ):
        ends = np.isfinite(z)
        at = np.where(ends, z, 0.0)
        density = np.where(ends, np.exp(law.log_density(at)), 0.0)
        beyond = np.exp(own.log_above(np.where(ends, z_own, 0.0)))
        outside = outside + np.where(ends, beyond, 0.0)
        d = np.where(ends, d, 0.0)
        first = first + density * np.abs(law.slope(at)) * d * d
        second = second + density * d
    left = 1.0 - outside
    bound = first / left + (second / left) ** 2
    return np.where(far & (left > 0), bound, np.inf)


def _plane(p: _Problem, boxes: Array, c: float) -> _Bounds:
    """Boxes of ``(a, a c + b)``."""
    law, u = p.law, p.units
    a1, a2, b1, b2, a, beta, ra, rb = _box(boxes)
    s = shares(law, u, a[:, 0], (beta - a * c)[:, 0])
    closed = p.closed
    from_c = [np.where(np.isfinite(v), v - c, 0.0) for v in (u.l, u.r)]

    def most(v: Array) -> Array:
        return b2 + np.maximum(a1 * v, a2 * v)

    def least(v: Array) -> Array:
        return b1 + np.minimum(a1 * v, a2 * v)

    low = least(from_c[0]), most(from_c[0])
    high = least(from_c[1]), most(from_c[1])
    k = law.curvature(low[0], high[1])
    k1 = law.curvature_change(low[0], high[1])
    slope = law.slope_size(low[0], high[1])
    mean = law.mean_curvature(low[1])
    across = np.where(u.exact, 0.0, u.across)
    window = u.window
    # (an end that is not there is as far as one can be)
    ends = (
        np.where(np.isfinite(u.l), low[1], -np.inf),
        np.where(np.isfinite(u.r), high[0], np.inf),
    )
    one = np.ones_like(low[0])
    open_at = np.where(np.isfinite(u.l), from_c[0], from_c[1])
    sided = np.isfinite(u.l) | np.isfinite(u.r)
    alone = np.where(
        np.isfinite(u.l), law.bend_above(low[1]), law.bend_below(high[0])
    )
    alone = np.minimum(alone, _bend(law, p.mirror, *ends, one, one)) * sided

    def cost(da: Array, db: Array) -> Array:
        moved = [np.abs(v) * da + db for v in from_c]
        far = np.maximum(*moved)
        by_law = (across * (k * a2 * far + slope * da)) ** 2 / 4.0
        by_law = by_law + window * (k1 * a2 * far**2 + 2.0 * k * far * da)
        own = np.where(a1 > 0, (da / a1) ** 2 + mean * far**2, np.inf)
        own = np.minimum(own, _bend(law, p.mirror, *ends, *moved))
        open_ = alone * (np.abs(open_at) * da + db) ** 2
        # (nan is 0 times infinity in a bound that is then not the lower)
        return np.where(closed, np.fmin(by_law, own), open_)

    in_a = s.in_a - c * s.in_b
    values = s.value, in_a, s.in_b, s.off, 2.0 * s.slope_off, s.slope_off
    bounds = _put_together(p, None, values, cost, (ra, rb))
    ranges = p.found | p.running
    if c != 0.0 or not (p.closed | ranges).all():
        return bounds
    # The slope in a, down from the flat laws
    far = np.maximum(*(v * ra + rb for v in from_c))
    more = window * far * (k1 * a2 + k) + window * k * ra
    more = (
        more + window**2 * (k * a2 + slope) * (k * a2 * far + slope * ra) / 2
    )
    other = np.zeros_like(more)
    always = np.ones(u.p.size, bool)
    for v, starts in (
        (u.p, p.running),
        (u.q, ~always),
        (u.l, always),
        (u.r, ~always),
    ):
        place = np.where(np.isfinite(v), v, 0.0)
        by = law.bend_below(b1 + 0.0 * place)
        by = np.where(starts, law.bend_above(b2 + a2 * place), by)
        other = other + place * (place * ra + rb) * by
    highest = s.in_a + np.where(p.closed, more, other)
    down = _down(p, None, highest, s.slope_off) < 0
    return bounds._replace(down=down & (boxes[:, 0] == 0))


def _tail_by_slope(p: _Problem, boxes: Array) -> _Bounds:
    """Boxes of ``(a, e^-b)`` in the upper tail of the logistic law and of
    the largest value's."""
    law, u = p.law, p.units
    a1, a2, _, e2, a, e, ra, re = _box(boxes)
    b = -np.log(e)
    s = shares(law, u, a[:, 0], b[:, 0])
    big = law.name == "largest"
    from_start, to_end = np.isfinite(u.l), np.isfinite(u.r)
    y1 = np.where(from_start, u.l, 0.0)
    y2 = np.where(to_end, u.r, np.where(p.running, 1.0, u.q))
    y2 = np.clip(y2, 0.0, 1.0)
    u0 = np.exp(-a1 * y1)
    x0 = e2 * u0
    # |phi''|, and |phi'| and |(x phi')'|; those of the survival function's
    # log and of the distribution function's
    c0, c1 = (0.0, 1.0) if big else (2.0, 2.0)
    s1, s2 = (0.5, 1.0 / 12.0) if big else (1.0, 1.0)
    g1, g2 = (1.0, 0.0) if big else (1.0, 1.0)
    inside = ~(p.found | p.running)
    across = np.where(u.exact | ~inside, 0.0, u.across)
    in_closed = np.where(u.exact, 0.0, np.where(p.closed, u.across, 0.0))
    window = np.where(p.closed, u.window, 0.0)
    # An open row is made of the survival or distribution function at its
    # window's end and, where its range has one end more, at that
    k1 = np.where(from_start, s1, np.where(to_end, g1, 0.0))
    k2 = np.where(from_start, s2, np.where(to_end, g2, 0.0))
    end1 = np.where(inside, 0.0, np.where(p.found, g1, s1))
    end2 = np.where(inside, 0.0, np.where(p.found, g2, s2))

    def cost(da: Array, de: Array) -> Array:
        d = u0 * (de + e2 * y2 * da)
        dd = u0 * (2.0 * y2 * da * de + e2 * (y2 * da) ** 2)
        slope = da + a2 * c1 * d
        second = c0 * d * d + c1 * dd
        if big:
            change = a2 * dd + 2.0 * da * d
        else:
            change = 4.0 * a2 * x0 * d * d + 4.0 * d * (a2 * d + x0 * da)
            change = change + 2.0 * a2 * x0 * dd
            change = change + 2.0 * (a2 * dd + 2.0 * da * d)
        closed = (in_closed * slope) ** 2 / 4.0
        closed = closed + np.minimum(window * change, 2.0 * second)
        open_ = (k2 + end2) * d * d + (k1 + end1) * dd
        open_ = open_ + inside * (second + (across * slope) ** 2 / 4.0)
        return np.where(p.closed, closed, open_)

    values = (
        s.value,
        s.in_a,
        -s.in_b / e,
        s.off,
        s.slope_off,
        s.slope_off / e,
    )
    bounds = _put_together(p, None, values, cost, (ra, re))
    # The slopes down from the exponential laws (in e) and the flat (in a)
    d = u0 * (re + e2 * y2 * ra)
    slope = ra + a2 * c1 * d
    if big:
        more_e = window * u0 * (1.0 + a2 * y2) * ra
        more_a = window * (d * (1.0 + a2 * y2) + y2 * x0 * ra)
    else:
        more_e = 4.0 * a2 * u0 * (x0 + 1.0) * d
        more_e = more_e + 2.0 * u0 * ra * (x0 + a2 * x0 * y2 + 1.0 + a2 * y2)
        more_e = window * more_e
        more_a = 2.0 * d * (1.0 + a2 * y2) + 2.0 * y2 * x0 * ra
        more_a = window * (more_a + 4.0 * a2 * y2 * x0 * d)
    more_e = more_e + window**2 * a2 * u0 * c1 * slope / 2.0
    more_a = more_a + window**2 * (1.0 + c1 * a2 * y2 * x0) * slope / 2.0

    def ends_e(k1: Array, k2: Array) -> Array:
        return u0 * (k2 * d + k1 * y2 * ra)

    def ends_a(k1: Array, k2: Array) -> Array:
        return y2 * (k2 * x0 + k1) * d

    open_e = ends_e(k1, k2) + ends_e(end1, end2)
    held = u0 * (c0 * d + c1 * y2 * ra)
    held = held + across**2 * a2 * u0 * c1 * slope / 4.0
    open_e = open_e + inside * held
    open_a = ends_a(k1, k2) + ends_a(end1, end2)
    down = np.zeros(len(boxes), bool)
    if not (~from_start & ~p.found).any():
        most = -s.in_b / e + np.where(p.closed, more_e, open_e)
        down |= (_down(p, None, most, s.slope_off / e) < 0) & (
            boxes[:, 2] == 0
        )
    if not (inside & ~p.closed).any():
        most = s.in_a + np.where(p.closed, more_a, open_a)
        down |= (_down(p, None, most, s.slope_off) < 0) & (boxes[:, 0] == 0)
    return bounds._replace(down=down)


def _tail_by_rate(p: _Problem, boxes: Array) -> _Bounds:
    """Boxes of ``(h, a)``, ``h = a e^b``, in the upper tail of the smallest
    value's law."""
    u = p.units
    h1, h2, _, a2, h, a, rh, ra = _box(boxes)
    least = np.maximum(np.exp(p.up) / _MORE, h1 / a2)
    none = -least - log1mexp(least)
    more = np.where(
        u.exact,
        np.log(a2) + np.log(least) + none,
        np.where(p.found, 0.0, none),
    )
    keep = np.isfinite(u.l)
    added = np.where(keep, 0.0, more) @ u.n
    if not keep.any():
        return _Bounds(added, rh[:, 0] >= ra[:, 0], np.full(len(h), -np.inf))
    v = Units(*(w[keep] for w in u))
    s = shares(p.law, v, a[:, 0], np.log(h / a)[:, 0])
    running, to_end = p.running[keep], np.isfinite(v.r)
    y = np.where(to_end, v.r, np.where(running, v.p, v.q))
    grown = np.exp(a2 * y)
    slope = np.maximum(1.0, h2 * y * grown)
    across = np.where(v.exact | running, 0.0, v.across)
    late = np.where(running, v.late, 0.0)
    reach = np.where(to_end, v.window, np.where(running, 0.0, y - v.l))
    held = np.where(to_end, h2, 0.0)

    def cost(dh: Array, da: Array) -> Array:
        f = (across * (da * slope + grown * dh)) ** 2 / 4.0
        bent = 2.0 * y * grown * da * dh + held * (y * da) ** 2 * grown
        return np.where(
            running, 2.0 * late * y * grown * dh * da, f + reach * bent
        )

    values = (
        s.value,
        s.in_b / h,
        s.in_a - s.in_b / a,
        s.off,
        s.slope_off / h,
        s.slope_off * (1.0 + 1.0 / a),
    )
    bounds = _put_together(p, keep, values, cost, (rh, ra), added)
    if not keep.all():
        # (not the log-likelihood there, but for the rows that were bounded)
        bounds = bounds._replace(centre=added * 0 - np.inf)
    if (~keep & ~p.found).any():
        return bounds
    # The slope down from the exponential laws (in a), and in h, for the
    # corner that is the flat laws
    bent = ra * slope + grown * rh
    down_a = values[2] + reach * (y * grown * rh + h2 * y**2 * grown * ra)
    down_a = down_a + np.where(
        to_end,
        reach**2 * slope * bent / 2.0,
        across**2 * slope * bent / 4.0,
    )
    lost = h1 * late * (v.p + v.l) / 2.0
    down_a = np.where(running, -lost, down_a)
    off = np.where(running, 0.0, values[5])
    fall = _down(p, keep, down_a, off)
    down = (fall < 0) & (boxes[:, 2] == 0)
    if (running | to_end).all():
        along_h = (
            values[1] + reach * y * grown * ra + reach**2 * grown * bent / 2.0
        )
        along_h = np.where(running, -late, along_h)
        along = _down(p, keep, along_h, np.where(running, 0.0, values[4]))
        along = along + np.maximum(fall, 0.0) * float(np.exp(-p.up)) * _MORE
        down |= (along < 0) & (boxes[:, 0] == 0) & (boxes[:, 2] == 0)
    return bounds._replace(down=down)


def _tail_of_normal(p: _Problem, boxes: Array) -> _Bounds:
    """Boxes of ``(h, k)``, ``h = a b`` and ``k = a^2``, in the upper tail of
    the normal law."""
    u, Z = p.units, p.up
    h1, h2, k1, k2, h, k, rh, rk = _box(boxes)
    most_a = np.minimum(np.sqrt(k2), h2 / Z)
    inside, beyond = float(log_ndtr(Z)), float(log_ndtr(-Z))
    density = float(NORMAL.log_density(np.array(Z)))
    more = np.where(
        u.exact,
        np.log(most_a) + density - inside,
        np.where(p.found, 0.0, beyond - inside),
    )
    keep = np.isfinite(u.l)
    added = np.where(keep, 0.0, more) @ u.n
    if not keep.any():
        return _Bounds(added, rh[:, 0] >= rk[:, 0], np.full(len(h), -np.inf))
    v = Units(*(w[keep] for w in u))
    a = np.sqrt(k)
    b = h / a
    s = shares(p.law, v, a[:, 0], b[:, 0])
    running = p.running[keep]
    end = np.where(running, v.p, v.q)
    across = np.where(v.exact | running, 0.0, v.across)
    of_squares = across * (v.p + end) / 2.0
    late = np.where(running, v.late, 0.0)
    # Beyond the start of a range without an end the density falls at a rate
    # of this or more
    rate = h1 + k1 * v.p

    def curve(dh: Array, dk: Array) -> Array:
        al, be = dh + v.p * dk, dk / 2.0
        fall = np.where(rate > 0, rate, 1.0)
        open_ = 2.0 * (al / fall) ** 2 + 12.0 * al * be / fall**3
        open_ = open_ + 24.0 * (be / fall**2) ** 2
        open_ = np.where(rate > 0, open_, np.inf)
        ended = (across * dh + of_squares * dk) ** 2 / 4.0
        return np.where(running, open_, ended)

    in_h = s.in_b / a
    in_k = (s.in_a - s.in_b * (b / a)) / (2.0 * a)
    off_k = s.slope_off * (1.0 + b / a) / (2.0 * a)
    value, off = s.value, s.off
    # A unit still running has at most -h (p - l) too, which is the lower
    # next to h = 0
    own = value + np.abs(in_h) * rh + np.abs(in_k) * rk + curve(rh, rk) / 2.0
    line = running & ~(own < -h1 * late)
    values = (
        np.where(line, -h * late, value),
        np.where(line, -late, in_h),
        np.where(line, 0.0, in_k),
        off,
        np.where(line, 1.0, s.slope_off / a),
        np.where(line, 0.0, off_k),
    )

    def cost(dh: Array, dk: Array) -> Array:
        return np.where(line, 0.0, curve(dh, dk))

    bounds = _put_together(p, keep, values, cost, (rh, rk), added)
    centre = value @ v.n if keep.all() else added * 0 - np.inf
    bounds = bounds._replace(centre=centre - _ROUNDING * (off @ v.n))
    if (~keep & ~p.found).any():
        return bounds
    # The slope down from the exponential laws (in k), and in h, for the
    # corner that is the flat laws. A change of either is a difference of two
    # covariances of one sign, each at most the product of the two spreads
    to_end = np.isfinite(v.r)
    window = np.where(to_end, v.window, 0.0)
    squares = window * (v.l + np.where(to_end, v.r, 0.0)) / 2.0

    def spreads(y: Array) -> "tuple[Array, Array]":
        """Of ``y`` and of half its square, beyond ``y`` without an end."""
        at = h1 + k1 * y
        fall = np.where(at > 0, at, 1.0)
        second = 2.0 * (y / fall) ** 2 + 6.0 * y / fall**3 + 6.0 / fall**4
        first = np.where(at > 0, np.sqrt(2.0) / fall, np.inf)
        return first, np.where(at > 0, np.sqrt(second), np.inf)

    def apart(y: Array) -> Array:
        first, second = spreads(y)
        return second * (first * rh + second * rk)

    ended = of_squares * (across * rh + of_squares * rk) / 4.0
    more = np.maximum(apart(v.l), np.where(running, apart(v.p), ended))
    more = np.where(to_end, squares * (window * rh + squares * rk) / 4.0, more)
    most = in_k + more
    every = _down(p, keep, most, off_k)
    some = _down(
        p, keep, np.where(running, 0.0, most), np.where(running, 0.0, off_k)
    )
    fall = np.minimum(every, some)
    down = (fall < 0) & (boxes[:, 2] == 0)
    if (running | to_end).all():
        in_h_ = in_h + window * (window * rh + squares * rk) / 4.0
        along = _down(
            p,
            keep,
            np.where(running, -late, in_h_),
            np.where(running, 0.0, s.slope_off / a),
        )
        along = along + np.maximum(some, 0.0) * boxes[:, 1] / Z**2 * _MORE
        down |= (along < 0) & (boxes[:, 0] == 0) & (boxes[:, 2] == 0)
    return bounds._replace(down=down)


# Steep members, by the place of their mode
# -----------------------------------------


#: A loss that settles any stretch: a larger one counts as this.
_ENOUGH = 1e12


class _Side(NamedTuple):
    """What the rows on one side of the mode have at most, for each stretch
    of modes: by every bound, and by those alone whose fall is known; how
    many times each grows as ``log a``, and by how much each falls."""

    best: Array
    grows: Array
    sinks: Array
    sure: Array
    sure_grows: Array
    sure_sinks: Array
    push: Array
    own: Array


def _above_the_mode(
    law: Law,
    u: Units,
    A: float,
    top: float,
    near: Array,
    far: Array,
) -> _Side:
    """The rows above the mode, that is from ``far`` to ``near``, for a scale
    of ``A`` or more, no more than ``top`` where that is above ``A``."""
    exact = u.exact
    last = np.isinf(far)
    apart = np.where(np.isfinite(u.p), u.p, -np.inf) - near
    beyond = apart >= 0
    D = np.minimum(np.maximum(apart, 0.0), u.late)
    some = beyond & (D > 0)
    D_ = np.where(some, D, 1.0)
    start = A * np.maximum(np.where(np.isfinite(u.l), u.l - near, 0.0), 0.0)
    loss = np.minimum(law.drop(start, A * D_), _ENOUGH)
    at = start + A * D_
    rise = np.minimum(law.rise(at, A * D_ / 2.0), _ENOUGH)
    # (a density twice as high half-way; the range's own loss)
    sure = np.where(exact, np.log(2.0 / D_) - rise, -loss)
    sinks = np.where(exact, rise, loss)
    # The stretch from the mode on, at A and the near end
    kept = -loss
    range_ = np.where(exact, 1.0, u.across)
    kept = kept + np.where(
        exact,
        np.log(A) + np.log(law.hazard(at)) - log1mexp(loss),
        log1mexp(law.drop(at, A * range_))
        - log1mexp(law.drop(start, A * (D_ + range_))),
    )
    kept = np.where(np.isnan(kept), np.inf, np.maximum(kept, -_ENOUGH))
    # Within 1 of the mode, or down towards it by 1 / a
    room = np.where(u.late > 0, u.late, 1.0)
    level = np.log(law.within_one) + np.log(np.maximum(top, 1.0 / room))
    level = np.where(exact & (u.late > 0), level, np.inf)
    sure = np.where(some, sure, np.inf)
    kept = np.where(some, kept, np.inf)
    best = np.minimum(np.minimum(sure, kept), level)
    grows = np.where((best == level) & (level < np.inf), 1.0, 0.0)
    best_sinks = np.where(some & (best == sure), sinks, 0.0)
    only = np.minimum(sure, level)
    only_grows = np.where((only == level) & (level < np.inf), 1.0, 0.0)
    by_loss = some & (only == sure)
    only_sinks = np.where(by_loss, sinks, 0.0)
    push = np.where(by_loss, A * D_ / 2.0 if law is NORMAL else sinks, 0.0)
    # A failure at the start of its own window
    own = exact & (u.late == 0) & (u.p >= far)
    reach = np.where(last, np.where(beyond, apart, np.inf), u.p - far)
    reach = np.where(own, reach, 0.0)
    least = law.least_hazard
    if law is NORMAL:
        cut = 1.0 + np.log(np.maximum(1.0 / u.early, top + top**2 * reach))
        faster = 2.0 * np.ones_like(reach)
    else:
        cut = np.log(top) - log1mexp(least * A * np.where(own, u.early, 1.0))
        faster = np.ones_like(reach)
        if not law.bounded_hazard:
            cut = cut + top * reach
            faster = faster + A * reach
    held = beyond & (exact | some)

    def with_own(v: Array, w: "Array | float") -> Array:
        return np.where(own, w, np.where(held, v, 0.0))

    return _Side(
        with_own(best, cut),
        with_own(grows, faster),
        with_own(best_sinks, 0.0),
        with_own(only, cut),
        with_own(only_grows, faster),
        with_own(only_sinks, 0.0),
        with_own(push, 0.0),
        own & last & (not law.bounded_hazard),
    )


def _steep_cells(p: _Problem, A: float, cells: Array, octave: bool) -> Array:
    """A ceiling for ``a >= A`` (to ``2 A`` with ``octave``) and the mode in
    each of ``cells``."""
    u, n = p.units, p.units.n
    m1, m2 = cells[:, 0, None], cells[:, 1, None]
    top = 2.0 * A if octave else A
    up = _above_the_mode(p.law, u, A, top, m2, m1)
    down = _above_the_mode(p.mirror, u.mirrored(), A, top, 1.0 - m1, 1.0 - m2)
    above, below = u.p >= m2, u.q <= m1
    # A failure that the stretch of modes holds
    room = np.minimum(u.late, u.early)
    at_end = u.exact & (room == 0)
    level = np.log(p.law.within_one) + np.log(
        np.maximum(top, 1.0 / np.where(room > 0, room, 1.0))
    )
    other = np.maximum(u.late, u.early)
    from_end = np.log(p.law.within_one) + np.log(
        np.maximum(top, 1.0 / np.where(other > 0, other, 1.0))
    )
    ends = np.where(u.late == 0, up.sure, down.sure)
    ends_grow = np.where(u.late == 0, up.sure_grows, down.sure_grows)
    held = np.where(at_end, np.maximum(ends, from_end), level)
    held = np.where(u.exact, held, 0.0)
    held_grows = np.where(at_end, np.maximum(ends_grow, 1.0), 1.0) * u.exact

    def row(k: int, inside: "Array | float" = 0.0) -> Array:
        return np.where(above, up[k], np.where(below, down[k], inside)) @ n

    sizes = np.where(above, up.best, np.where(below, down.best, held))
    best, grows, sinks = row(0, held), row(1, held_grows), row(2)
    sure = row(3, held), row(4, held_grows), row(5)
    left = row(7)
    pushed = row(6) >= left
    first = np.where(left > 0, np.inf, best)
    second = np.where(pushed, sure[0], np.inf)
    if not octave:
        first = np.where(grows <= sinks, first, np.inf)
        second = np.where(sure[1] <= sure[2], second, np.inf)
    out = np.minimum(
        np.where(np.isnan(first), np.inf, first),
        np.where(np.isnan(second), np.inf, second),
    )
    return out + _ROUNDING * ((1.0 + np.abs(sizes)) @ n + np.abs(out))


#: Where the mode's stretches are cut to begin with
_CUTS = np.r_[-np.inf, -4.0, -1.0, np.linspace(0, 1, 17), 2.0, 5.0, np.inf]


def _open_cells(
    p: _Problem,
    A: float,
    below: float,
    octave: bool,
    cuts: Array,
    without: "tuple[float, float] | None",
    whole: bool,
) -> Array:
    """The stretches of the mode whose ceiling is not under ``below``, small
    as they were cut; with ``whole`` some of them as soon as one stays."""
    cells = np.column_stack([cuts[:-1], cuts[1:]])
    if without is not None:
        edges = np.unique(np.r_[cuts, without])
        cells = np.column_stack([edges[:-1], edges[1:]])
        apart = (cells[:, 1] <= without[0]) | (cells[:, 0] >= without[1])
        cells = cells[apart]
    kept: "list[Array]" = []
    each = max(_AT_ONCE // max(p.units.p.size, 1), 1)
    least = 0.02 / A if whole else 0.25 / A
    far = 1e4
    count = 0
    while len(cells):
        count += len(cells)
        top = np.concatenate(
            [
                _steep_cells(p, A, cells[k : k + each], octave)
                for k in range(0, len(cells), each)
            ]
        )
        cells = cells[~(top < below)]
        x, y = cells[:, 0], cells[:, 1]
        small = (y - x < least) | (np.isinf(x) & (y < -far))
        small |= np.isinf(y) & (x > far)
        if whole and (small.any() or count > 3000):
            return cells
        kept.append(cells[small])
        x, y = x[~small], y[~small]
        with np.errstate(invalid="ignore"):
            m = np.where(
                np.isinf(x),
                2.0 * y - 1.0,
                np.where(np.isinf(y), 2.0 * x, (x + y) / 2.0),
            )
        cells = np.column_stack([np.r_[x, m], np.r_[m, y]])
    return np.concatenate(kept) if kept else cells


def _far_tail(p: _Problem, A: float, H: float) -> float:
    """A ceiling for ``a <= A``, ``b >= up`` and ``h >= H``, ``h`` the rate at
    which the density falls where the ages begin; infinite where it may rise
    with ``h``."""
    u, n, up = p.units, p.units.n, p.up
    from_start = np.isfinite(u.l)
    some = from_start & (u.late > 0)
    own = u.exact & from_start & (u.late == 0)
    D = np.where(some, u.late, 1.0)
    if p.law is NORMAL:
        z = max(up, H / A)
        inside, beyond = float(log_ndtr(z)), float(log_ndtr(-z))
        density = float(NORMAL.log_density(np.array(z)))
        k = min(A * A, (H / up) ** 2)
        rate = (H + k * np.where(own, u.p, 0.0)) * (1.0 + 1.0 / up)
        at_start = 1.0 + np.log(np.maximum(1.0 / u.early, rate))
        value = np.where(u.exact, np.log(2.0 / D) - H * D / 2.0, -H * D)
        falls = np.where(some, np.where(u.exact, D / 2.0, D), 0.0)
        other = np.where(
            u.exact,
            np.log(A) + density - inside,
            np.where(p.found, 0.0, beyond - inside),
        )
        if H >= up * A:
            falls = np.where(~from_start & ~p.found, z / A, falls)
        rises = 2.0 * float(own @ n)
    else:
        e = float(np.exp(-up)) * _MORE
        w = max(float(np.exp(up)) / _MORE, H / A)
        none = -w - float(log1mexp(np.array(w)))
        if (some & u.exact & (H * D < 2.0)).any():
            return np.inf
        a = min(A, H * e)
        early = np.where(own, u.early, 1.0)
        at_start = np.log(H) + a * np.where(own, u.p, 0.0)
        at_start = at_start - log1mexp(H * early)
        value = np.where(u.exact, np.log(H) - H * D - log1mexp(H * D), -H * D)
        falls = np.where(some, D, 0.0)
        other = np.where(
            u.exact, np.log(A * w) + none, np.where(p.found, 0.0, none)
        )
        # (a row with no window's start falls with w, once that is H / A)
        if H >= A * float(np.exp(up)):
            falls = np.where(from_start | p.found, falls, 1.0 / A)
        rises = float(u.exact @ n)
        if H * e < A:
            rises += H * e * float(np.where(own, u.p, 0.0) @ n)
    row = np.where(some, value, np.where(own, at_start, 0.0))
    row = np.where(from_start, row, other)
    if not rises <= H * float(falls @ n):
        return np.inf
    return float(row @ n + _ROUNDING * ((1.0 + np.abs(row)) @ n))


class _Touching(NamedTuple):
    """Ranges that only meet at the scaled age ``c``: ``before`` units end
    there and ``after`` start there, and ``near`` is how far off the nearest
    other age is."""

    c: float
    before: float
    after: float
    near: float

    @property
    def limit(self) -> float:
        """What the likelihood tends to at most as every failure gathers."""
        total = self.before + self.after
        return self.before * float(np.log(self.before / total)) + (
            self.after * float(np.log(self.after / total))
        )

    def split(self, p: _Problem, s1: Array, s2: Array) -> Array:
        """The most of the share that the units have if ``z`` at ``c`` is
        from ``s1`` to ``s2`` and their windows hold every failure."""

        def log_below(s: Array) -> Array:
            return p.mirror.log_above(-s)

        part = float(np.log(self.before / (self.before + self.after)))

        def at(s: Array) -> Array:
            return self.before * log_below(s) + self.after * p.law.log_above(s)

        low, high = log_below(s2) < part, log_below(s1) > part
        return np.where(low, at(s2), np.where(high, at(s1), self.limit))

    def over(self, p: _Problem, boxes: Array) -> Array:
        """A ceiling for boxes of ``(a, z at c)``, and any larger ``a``."""
        u = p.units
        a, s1, s2 = (boxes[:, k, None] for k in (0, 2, 3))
        lost = np.exp(p.mirror.log_above(-(s2 + a * (u.l - self.c))))
        lost = lost + np.exp(p.law.log_above(s1 + a * (u.r - self.c)))
        touch = self.touch(p)
        # (-log(1 - x) is at most x + x^2, for x up to a half)
        more = np.where(lost <= 0.5, lost + lost**2, np.inf)
        more = np.where(touch, more, 0.0) @ u.n
        top = self.split(p, s1[:, 0], s2[:, 0]) + more
        return top + _ROUNDING * (p.counts + np.abs(top))

    def touch(self, p: _Problem) -> Array:
        """The rows that end or start at ``c`` inside their windows."""
        u = p.units
        ends = (u.q == self.c) & (u.early > 0)
        return ends | ((u.p == self.c) & (u.late > 0))

    def beyond(self, p: _Problem, A: float) -> float:
        """A ceiling for ``a >= A`` and a mode within half of ``near``."""
        z = np.array(A * self.near / 2.0)
        lost = float(
            np.exp(p.mirror.log_above(z)) + np.exp(p.law.log_above(z))
        )
        if not lost < 0.5:
            return np.inf
        total = self.before + self.after
        return (
            self.limit
            - total * float(np.log1p(-lost))
            + (_ROUNDING * (p.counts + abs(self.limit)))
        )


# The whole half-plane
# --------------------


class NotBelow(Exception):
    """Some part of the half-plane was not shown to be below: why, and a
    member ``(a, b)`` that is more likely, where one was met."""

    def __init__(self, why: str, at: "tuple[float, float] | None" = None):
        super().__init__(why)
        self.why, self.at = why, at


#: The entries (boxes times rows) that the proof being worked out may take
#: yet, in a list of one; ``None`` where it may take all it asks for.
_LEFT: "ContextVar[list[float] | None]" = ContextVar("_LEFT", default=None)


@contextmanager
def at_most(entries: float) -> Iterator[None]:
    """A proof inside takes no more than ``entries``, and says that it is too
    much work. (The boxes have a budget of their own, whatever the rows.)"""
    token = _LEFT.set([float(entries)])
    try:
        yield
    finally:
        _LEFT.reset(token)


def spend(entries: float) -> None:
    """Take ``entries`` from what :func:`at_most` leaves."""
    left = _LEFT.get()
    if left is not None:
        left[0] -= entries
        if left[0] < 0:
            raise NotBelow("it takes too much work for so many ages")


class _Cover:
    """Boxes that are halved until each has a ceiling under ``below``, or,
    with ``edges``, is below the laws at the edge that it begins at."""

    def __init__(
        self, p: _Problem, below: float, budget: int, edges: bool
    ) -> None:
        self.p, self.below, self.budget = p, below, budget
        self.edges = edges
        self.count = 0

    def run(
        self,
        boxes: "list[tuple[float, float, float, float]] | Array",
        test: "Callable[[Array], _Bounds]",
        out: "Callable[[Array], Array]",
        back: "Callable[[Array, Array], tuple[Array, Array]]",
    ) -> None:
        """``test`` gives the bounds of boxes, ``out`` tells which of them
        need none, and ``back`` the member ``(a, b)`` at a box's centre."""
        todo = np.asarray(boxes, dtype=float).reshape(-1, 4)
        each = max(_AT_ONCE // max(self.p.units.p.size, 1), 1)
        while len(todo):
            todo = todo[~out(todo)]
            self.count += len(todo)
            if self.count > self.budget:
                raise NotBelow("too many boxes")
            left = []
            for k in range(0, len(todo), each):
                some = todo[k : k + each]
                spend(len(some) * self.p.units.p.size)
                found = test(some)
                j = int(np.argmax(found.centre))
                if found.centre[j] > self.below:
                    middle = (some[j, ::2] + some[j, 1::2]) / 2.0
                    a, b = back(middle[0], middle[1])
                    raise NotBelow("higher", (float(a), float(b)))
                stays, first = ~(found.top < self.below), found.first
                if self.edges and found.down is not None:
                    stays &= ~found.down
                    # (beside an edge the slope is to settle, not the ceiling)
                    x1, x2, y1, y2 = some.T
                    beside = (x1 == 0) | (y1 == 0)
                    first = np.where(beside, x2 - x1 >= y2 - y1, first)
                left.append(_halved(some[stays], first[stays]))
            todo = np.concatenate(left) if left else todo


def _halved(boxes: Array, first: Array) -> Array:
    """Each box in two, across its first side or its second. The two share
    the number that they are cut at, so they cover it."""
    one, two = boxes.copy(), boxes.copy()
    k = np.where(first, 0, 2)
    rows = np.arange(len(boxes))
    m = (boxes[rows, k] + boxes[rows, k + 1]) / 2.0
    if (m <= boxes[rows, k]).any() or (m >= boxes[rows, k + 1]).any():
        raise NotBelow("out of digits")
    one[rows, k + 1] = m
    two[rows, k] = m
    return np.concatenate([one, two])


def _doubling(start: float, end: float, first: float) -> "list[float]":
    """``start``, then the powers of 2 times ``first``, up to ``end``."""
    out, v = [start], first
    while v < end:
        if v > start:
            out.append(v)
        v *= 2.0
    return [*out, end]


def _in_steps(ends: "list[float]", top: "Callable[[float], float]") -> list:
    """Boxes from 0 to ``top(end)`` for each stretch between ``ends``."""
    return [(x, y, 0.0, top(y)) for x, y in zip(ends[:-1], ends[1:])]


def _strips(a1: float, a2: float, c: float, low: float, up: float) -> list:
    """Boxes of ``(a, a c + b)`` that cover ``-low - a <= b <= up``."""
    first, last = -low - a2 * (1.0 - c) - 1e-9, up + a2 * c + 1e-9
    step = max(1.0, min(a2 / 2.0, 4.0))
    b = np.linspace(first, last, max(3, int(np.ceil((last - first) / step))))
    return [(a1, a2, x, y) for x, y in zip(b[:-1], b[1:])]


def below_everywhere(
    law: Law,
    units: Units,
    below: float,
    mode: float,
    touching: "_Touching | None",
    budget: int = 200_000,
    edges: bool = False,
) -> int:
    """Show that the log-likelihood of ``units`` is under ``below`` at every
    member of the law, and say how many boxes that took; else raise
    :class:`NotBelow`. ``mode`` is where a good member has its mode, which
    only places the boxes."""
    if law is SMALLEST:
        up, low = 1.5 if np.isfinite(units.l).all() else 3.25, 2.0
    elif law is NORMAL:
        up = low = 6.0
    else:
        up = low = 2.0
    p = _Problem(law, units, up)
    m = _Problem(p.mirror, units.mirrored(), low)
    cover = _Cover(p, below, budget, edges)
    c = min(1.0, max(0.0, mode))
    without = None
    cuts = _CUTS
    if touching is not None:
        c = touching.c
        half = touching.near / 2.0
        without = (c - half, c + half)

    def settled(A: float) -> bool:
        if touching is not None and not touching.beyond(p, A) < below:
            return False
        return not len(_open_cells(p, A, below, False, cuts, without, True))

    # Beyond a = A
    A = 8.0
    while not settled(A):
        A *= 2.0
        if A > 1e6:
            raise NotBelow("steep members")

    # Members next to the ages
    def out(c: float) -> "Callable[[Array], Array]":
        def outside(boxes: Array) -> Array:
            a1, a2, b1, b2 = boxes.T
            above = np.minimum(b1 - c * a1, b1 - c * a2) >= up
            return above | (
                np.maximum(b2 + a1 * (1.0 - c), b2 + a2 * (1.0 - c)) <= -low
            )

        return outside

    first = 1.0 if touching is not None else 8.0
    ends = [v for v in (0.0, 0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)]
    ends = [v for v in ends if v <= first]
    boxes: list = []
    for a1, a2 in zip(ends[:-1], ends[1:]):
        boxes += _strips(a1, a2, 0.0, low, up)
    cover.run(
        boxes, lambda t: _plane(p, t, 0.0), out(0.0), lambda a, b: (a, b)
    )
    a = first
    while a < A:
        # (a mode farther off is that of a member in a tail)
        near = np.linspace(-up / a - 1e-9, 1.0 + low / a + 1e-9, 17)
        open_ = _open_cells(p, a, below, True, near, without, False)
        if without is not None:
            open_ = np.vstack([open_, np.array([without])])
        outside = out(c)

        def apart(boxes: Array, open_: Array = open_) -> Array:
            """Whether no mode in the box is in an open stretch, or the rows
            that touch settle it."""
            a1, a2, b1, b2 = boxes.T
            at = [c - v / w for v in (b1, b2) for w in (a1, a2)]
            x, y = np.min(at, axis=0) - 1e-12, np.max(at, axis=0) + 1e-12
            gone = (y[:, None] < open_[:, 0]) | (x[:, None] > open_[:, 1])
            gone = gone.all(axis=1) | outside(boxes)
            if touching is not None:
                gone |= touching.over(p, boxes) < below
            return gone

        if len(open_):
            cover.run(
                _strips(a, 2.0 * a, c, low, up),
                lambda t: _plane(p, t, c),
                apart,
                lambda a, s: (a, s - a * c),
            )
        a *= 2.0

    # The tails
    if law is NORMAL:
        for q in (p, m):
            _normal_tail(q, A, cover, q is m)
        return cover.count
    ends = _doubling(0.0, A, 0.25)
    for q in (p, m):
        if q.law is SMALLEST:
            _tail_with_rate(q, A, cover)
            continue
        _slope_tail(q, ends, cover, q is m)
    return cover.count


def _back(mirrored: bool, to: Callable) -> Callable:
    """``to``, and for the mirror image back from that."""

    def back(x: Array, y: Array) -> "tuple[Array, Array]":
        a, b = to(x, y)
        return (a, -a - b) if mirrored else (a, b)

    return back


def _rate_beyond(p: _Problem, A: float, below: float) -> float:
    """An ``h`` beyond which the tail is under ``below``."""
    H = 16.0
    while not _far_tail(p, A, H) < below:
        H *= 2.0
        if H > 1e6:
            raise NotBelow("a tail")
    return H


def _slope_tail(
    p: _Problem, ends: "list[float]", cover: _Cover, mirrored: bool
) -> None:
    e2 = float(np.exp(-p.up)) * _MORE
    cover.run(
        _in_steps(ends, lambda _: e2),
        lambda t: _tail_by_slope(p, t),
        lambda t: np.zeros(len(t), bool),
        _back(mirrored, lambda a, e: (a, -np.log(e))),
    )


def _normal_tail(p: _Problem, A: float, cover: _Cover, mirrored: bool) -> None:
    H, Z = _rate_beyond(p, A, cover.below), p.up
    cover.run(
        _in_steps(
            _doubling(0.0, H, 2.0**-6),
            lambda y: min((y / Z) ** 2 * _MORE, A * A),
        ),
        lambda t: _tail_of_normal(p, t),
        lambda t: t[:, 1] ** 2 * _MORE <= Z * Z * t[:, 2],
        _back(mirrored, lambda h, k: (np.sqrt(k), h / np.sqrt(k))),
    )


def _tail_with_rate(p: _Problem, A: float, cover: _Cover) -> None:
    """The upper tail of the smallest value's law, its last octaves by the
    place of the mode where that will do."""
    cuts = np.r_[-np.inf, -p.up / (2.0 * A)]
    while A > 8.0:
        cuts = np.r_[-np.inf, -p.up / A]
        if len(_open_cells(p, A / 2.0, cover.below, True, cuts, None, True)):
            break
        A /= 2.0
    H = _rate_beyond(p, A, cover.below)
    e = float(np.exp(-p.up)) * _MORE
    cover.run(
        _in_steps(_doubling(0.0, H, 2.0**-6), lambda y: min(y * e, A)),
        lambda t: _tail_by_rate(p, t),
        lambda t: t[:, 1] * e <= t[:, 2],
        lambda h, a: (a, np.log(h / a)),
    )


# From the data
# -------------


class Checked(NamedTuple):
    """What :func:`check` found."""

    #: The most that the log-likelihood can be above the member's, anywhere;
    #: ``None`` where that is not proven.
    gap: "float | None"
    #: A member ``(place, spread)`` that is more likely, where one was met.
    higher: "tuple[float, float] | None" = None
    #: Why it is not proven.
    why: str = ""
    #: How many boxes were looked at.
    boxes: int = 0


def _units(scaled: Any) -> "Units | None":
    """The rows of ``_truncated_maximum._scaled`` from 0 to 1, those alike
    put together; ``None`` where an end lies far outside, as the proofs here
    are for ends from 0 to 1 (one at 1e5 was read as 1, a window that ends at
    the last age, and the proof was of those data)."""
    rows, spans = scaled.rows, scaled.spans
    seen = np.concatenate([v[np.isfinite(v)] for v in rows[:4]])
    if np.any(np.abs(seen) > 0.5 + 1e-9):
        return None
    ends = [np.clip(v + 0.5, 0.0, 1.0) for v in rows[:4]]
    ends = [np.where(np.isinf(v), v, w) for v, w in zip(rows[:4], ends)]
    table = np.column_stack([*ends, rows.exact, *spans])
    table, which = np.unique(table, axis=0, return_inverse=True)
    n = np.bincount(np.ravel(which), weights=rows.n)
    p, q, l, r, exact, late, across, early, window = table.T  # noqa: E741
    return Units(p, q, l, r, n, exact > 0, late, across, early, window)


def _touching(units: Units) -> "_Touching | None":
    """The age that ranges meet at from both sides, if they only do that."""
    u = units
    starts, ends = u.late > 0, u.early > 0
    c = float(np.max(u.p[starts], initial=-np.inf))
    if not (np.isfinite(c) and c == np.min(u.q[ends], initial=np.inf)):
        return None
    ages = np.concatenate(u[:4])
    ages = ages[np.isfinite(ages) & (ages != c)]
    return _Touching(
        c,
        float(np.sum(u.n[ends & (u.q == c)])),
        float(np.sum(u.n[starts & (u.p == c)])),
        float(np.min(np.abs(ages - c))),
    )


def check(
    behind: str, rows: Rows, place: float, spread: float, budget: int = 200_000
) -> Checked:
    """Whether the member at ``place`` and ``spread`` of the family ``behind``
    (a key of ``_truncated_maximum._FAMILIES``; on the logs of the ages for
    the families that are) has the highest likelihood on ``rows``, but for
    :data:`WITHIN`."""
    name, logs = _FAMILIES[behind][:2]
    with np.errstate(all="ignore"):
        limit = number_to_beat(rows, logs)
        if not len(rows.n) or limit.log_likelihood == np.inf:
            return Checked(None, why="no maximum")
        scaled = _scaled(rows, logs, FAR_FOR_A_PROOF)
        if not scaled.wide > 0:
            return Checked(None, why="one age")
        units, law = _units(scaled), LAWS[name]
        if units is None:
            return Checked(None, why="an end far beyond the ages")
        a = scaled.wide / spread
        b = (scaled.middle - scaled.wide / 2.0 - place) / spread
        mirrored = name == "largest"
        if mirrored:
            units, law, b = units.mirrored(), SMALLEST, -a - b
        if not (0 < a < np.inf and np.isfinite(b)):
            return Checked(None, why="no member")
        found = shares(law, units, np.array([a]), np.array([b]))
        value = float(found.value[0] @ units.n)
        value -= _ROUNDING * float(found.off[0] @ units.n)
        # (below a limit no member need be the highest)
        if not limit._replace(
            log_likelihood=limit.log_likelihood - scaled.density
        ).beaten_by(value):
            return Checked(None, why="no higher than a limit")
        try:
            boxes = below_everywhere(
                law, units, value + WITHIN, -b / a, _touching(units), budget
            )
        except NotBelow as short:
            if short.at is None:
                return Checked(None, why=short.why)
            a, b = short.at
            if mirrored:
                b = -a - b
            spread = scaled.wide / a
            place = scaled.middle - scaled.wide / 2.0 - b * spread
            return Checked(None, (place, spread), short.why)
    return Checked(WITHIN, boxes=boxes)


def none_reaches(behind: str, rows: Rows, budget: int = 200_000) -> bool:
    """Whether it is proven that no member of the family ``behind`` is as
    likely on ``rows`` as the best of the laws that the family tends to, so
    that the likelihood has no maximum. ``False`` says nothing."""
    name, logs = _FAMILIES[behind][:2]
    with np.errstate(all="ignore"):
        limit = number_to_beat(rows, logs)
        scaled = _scaled(rows, logs, FAR_FOR_A_PROOF)
        if not (scaled.wide > 0 and np.isfinite(limit.log_likelihood)):
            return False
        units, law = _units(scaled), LAWS[name]
        if units is None:
            return False
        if name == "largest":
            units, law = units.mirrored(), SMALLEST
        below = limit.log_likelihood - scaled.density
        below -= _ROUNDING * float(np.sum(rows.n)) * (1.0 + abs(below))
        try:
            below_everywhere(
                law, units, below, 0.5, _touching(units), budget, True
            )
        except NotBelow:
            return False
    return True


#: Why there is a maximum
_NO_LIMIT = "the rows leave no limit that is as likely"
_BEATEN = "some parameters are more likely than every limit"


class Verdict(NamedTuple):
    """What :func:`check_fit` found of a fit."""

    #: The most that the fit's log-likelihood can be below the maximum's,
    #: which there is; ``None`` where that is not proven.
    gap: "float | None"
    #: Parameters that are more likely than the fit's, where some were met.
    higher: "npt.NDArray | None"
    #: Why it is not proven; empty where it is.
    why: str


def check_fit(dist: Any, data: Any, params: npt.ArrayLike) -> Verdict:
    """Whether ``params`` maximise the likelihood of ``dist``, one of the
    families of a place and a spread, a Gompertz, Gamma, Beta,
    InverseGaussian or BirnbaumSaunders, on truncated ``data`` (a
    ``SurpyvalData``), over every parameter value there is.

    It is about the family itself, with all its parameters free. It cannot
    see a parameter that was held fixed, an offset, a limited share, zeros or
    a known hazard ratio: who asks it of a fitted model asks for those first
    (``windowed_check``).

    Examples
    --------
    Three groups of failures, each watched from a late age on. A Logistic
    has two peaks there, and a search can stop at the lower:

    >>> from surpyval import Logistic, SurpyvalData
    >>> from surpyval.univariate.parametric.fitters.windowed_proof import (
    ...     check_fit,
    ... )
    >>> data = SurpyvalData([2, 9, 10], n=[1, 1, 20], tl=[0, 8, 8])
    >>> lower = check_fit(Logistic, data, [1.4074, 1.8982])
    >>> lower.gap, lower.higher is not None
    (None, True)
    >>> check_fit(Logistic, data, [9.91526, 0.4195386]).gap
    5e-07
    """
    if known_class(dist) == "Gompertz_":
        from .windowed_gompertz import check_gompertz

        return check_gompertz(data, params)
    if known_class(dist) in ("Gamma_", "Beta_", "InverseGaussian_"):
        from .windowed_natural import check_natural

        return check_natural(dist, data, params)
    if known_class(dist) == "BirnbaumSaunders_":
        from .windowed_birnbaum_saunders import check_birnbaum_saunders

        return check_birnbaum_saunders(dist, data, params)
    behind = _law_behind(dist)
    rows = truncated_rows(dist, data) if behind else None
    if rows is None:
        return Verdict(None, None, "not such data")
    if windows_prove_none(dist, data):
        return Verdict(None, None, "no maximum")
    if not limits_bound(dist, data):
        return Verdict(None, None, "a failure at the end of its own window")
    place, spread = place_and_spread(dist, params)
    if not (np.isfinite(place) and 0 < spread < np.inf):
        return Verdict(None, None, "no member")
    found = check(behind, rows, place, spread)
    higher = None
    if found.higher is not None:
        higher = params_at(dist, *found.higher)
    return Verdict(found.gap, higher, found.why)


def check_fit_with_zeros(
    dist: Any, data: Any, params: npt.ArrayLike, f0: float
) -> Verdict:
    """:func:`check_fit` for a fit with a share ``f0`` of zeros (``zi=True``),
    where those split off the likelihood (``share_proof.split_zeros``): no
    unit was only found failed by some age, and no window from the start has
    an end. A unit that entered late then has the share that it has without
    zeros, and the zeros' own best share is known.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import LogLogistic, SurpyvalData
    >>> from surpyval.univariate.parametric.fitters.windowed_proof import (
    ...     check_fit_with_zeros,
    ... )
    >>> data = SurpyvalData(
    ...     [0, 3, 5, 6, 9], c=[0, 0, 0, 0, 1], n=[2, 1, 2, 1, 1],
    ...     tl=[-np.inf, 0, 2, 3, 0],
    ... )
    >>> model = LogLogistic.fit(data, zi=True)
    >>> found = check_fit_with_zeros(
    ...     LogLogistic, data, model.params, model.f0
    ... )
    >>> found.gap is not None and found.gap < 1e-6
    True
    """
    split = split_zeros(data)
    if split is None or not 0.0 <= f0 < 1.0:
        return Verdict(None, None, "the zeros do not split off")
    short = float(zero_share(split, f0)[1])
    found = check_fit(dist, split.rest, params)
    if found.gap is None:
        return found
    if not found.gap + short <= PROVEN_WITHIN:
        return Verdict(None, None, "another share of zeros is better")
    return found._replace(gap=found.gap + short)


#: The families beside those of a place and a spread whose limits the four
#: conditions of ``_truncated_maximum.settled`` rule out as well.
_SETTLED_TOO = ("Gamma_", "Beta_")


def has_maximum(
    dist: Any, data: Any, params: "npt.ArrayLike | None" = None
) -> "tuple[bool | None, str]":
    r"""Whether the likelihood of ``dist`` has a maximum on truncated
    ``data``, and why; ``None`` where it is not known. For the families of a
    place and a spread no fit is asked for. ``params`` is one, where there is
    one, which the limits of the others are held to.

    *Gamma and Beta.* Let ``k`` be the Gamma's shape and ``v`` its rate, so
    that its density is ``x^(k - 1) e^(-v x)``. As they run off, the law
    inside the windows can only tend to these:

    - ``k`` or ``v`` without end: failures at one age, which may be before or
      after all of them. The log density in ``log x`` is ``k`` times a fixed
      concave function of the distance from the mode, or falls with ``v x``.
      So where no age explains every row, some row loses a multiple of ``k``
      (or ``v``), and each exact failure gains a multiple of its log only;
    - ``k = 0``: ``e^(-v x) / x``. Nearly every failure is before all ages, so
      a unit seen from the start that was running at some age rules it out;
    - ``v = 0``: ``x^(k - 1)``, with nearly every failure after all ages: a
      unit in a window without an end that failed by some age does;
    - both 0: ``1 / x``, with any split of the others between the two sides.
      A unit that was running at one age and failed by another, in a window
      open on one side, does: the chance of its range falls with ``k``.

    Those are the four conditions of ``_truncated_maximum.settled``. The Beta
    has the same limits, its second shape in the place of ``v`` and 1 in the
    place of infinity.

    *BirnbaumSaunders and InverseGaussian.* As ``alpha`` grows, or the mean
    does, they tend to laws that give every kind of row some probability, so
    no rows rule those out. They are known to have a maximum where a fit is
    proven to be it (:func:`check_fit`).

    Examples
    --------
    >>> from surpyval import Logistic, SurpyvalData
    >>> from surpyval.univariate.parametric.fitters.windowed_proof import (
    ...     has_maximum,
    ... )
    >>> data = SurpyvalData([2, 9, 10], n=[1, 1, 20], tl=[0, 8, 8])
    >>> has_maximum(Logistic, data)[0]
    True
    >>> data = SurpyvalData([1, 2, 3, 9], tl=[0, 1, 2, 3])
    >>> has_maximum(Logistic, data)[0]
    False
    """
    rows, limit = truncated_rows(dist, data), best_limit(dist, data)
    if rows is None:
        return None, "not such data"
    refused = windows_prove_none(dist, data)
    if refused is not None:
        return False, str(refused.refusal)
    name = known_class(dist)
    if name in _SETTLED_TOO and settled(rows):
        return True, _NO_LIMIT
    if name == "Gompertz_":
        from .windowed_gompertz import gompertz_has_maximum

        return gompertz_has_maximum(data, params)
    if limit is None:
        # (a proof goes over the limits too)
        if params is not None and check_fit(dist, data, params).gap:
            return True, _BEATEN
        return None, ""
    if not limits_bound(dist, data):
        return None, "a failure at the end of its own window"
    if limit.passed or limit.log_likelihood == -np.inf:
        return True, _NO_LIMIT
    if member_above(dist, data, limit=limit) is not None:
        return True, _BEATEN
    if none_reaches(_law_behind(dist), rows):
        return False, "no parameters are as likely as the best limit"
    return None, ""
