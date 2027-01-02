r"""The offset at an age that it passes, of a Weibull: whether the profile has
a peak there (:mod:`.offset_profile`, Theorem 9b).

A unit still running at an age ``p``, or found failed between it and a later
one, adds ``-u`` or as much to the log-likelihood, ``u = e^a w^b`` with ``w``
the time from the offset to ``p``. As the offset comes to ``p`` the slope of
``u`` in it grows without end for a shape ``b`` below 1, and falls to 0 for one
above 1. Once the offset is past ``p`` it adds nothing. So on a short stretch
about ``p`` on which the likelihood without it falls:

- for a shape below 1 the slope of the profile rises up to ``p``, to infinity,
  and is below 0 beyond it: there is a peak at ``p`` itself, a corner, and one
  valley before it at most;
- for a shape above 1 (and below 2) it falls all the way: one peak at most.

:func:`claims` shows which of the two a cell has.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.enclosures import Iv, choose, iv_exp, iv_expm1, iv_log

_Array = npt.NDArray

#: The signs of such cells: the slope of the profile rises up to the age, or
#: falls; and it is below 0 beyond it
CORNER, BEND = 4, 5


class Cells(NamedTuple):
    """What is known of the cells, each number a column of one a cell, for
    ``(a, b)`` within the distance looked within."""

    #: The best ``(a, b)`` with its range
    a: Iv
    b: Iv
    #: One standard error in every direction
    S: _Array
    #: Of the likelihood without those the offset passes: its second
    #: derivative in the chart's coordinate, with ``(a, b)`` held; the size of
    #: its mixed ones, held too, in standard errors; and the least that it
    #: curves down
    level: Iv
    mixed: Iv
    under: Iv


class Items(NamedTuple):
    """Those that the offset passes, cells by rows."""

    some: _Array
    d: Iv
    n: Iv
    #: The most that the time to it is
    w: _Array
    #: For a unit found failed: the later age's ``z``, the size of ``y`` and
    #: that of its first two derivatives
    later: "tuple[Iv, Iv, Iv, Iv] | None"


class _Way(NamedTuple):
    """Of a chart in which ``y = c log w``, one number a cell: ``c``; the
    size of ``w' = dw/ds``; and what is left out, over ``b c w'^2 / w^2``, of
    minus the second derivative of ``u`` by ``w``: ``left[0]``, and as often
    as the shape ``left[1]``. ``log`` is what that of ``y`` is more than ``c
    w' / w``, over it."""

    c: Iv
    speed: Iv
    left: "tuple[Iv, Iv]"
    log: Iv


def _way(far: bool, low: _Array, high: _Array, d: Iv, W: Iv) -> _Way:
    if not far:
        v = _hull(iv_exp(Iv(-high)), iv_exp(Iv(-low)))
        zero = Iv(np.zeros(low.shape))
        return _Way(Iv(np.ones(low.shape)), v, (W / v, zero), zero)
    c = _hull(1.0 / Iv(high), 1.0 / Iv(np.maximum(low, 1e-300)))
    g = (1.0 - W).inverse()
    one = g * W
    log = one * -iv_log(W)
    return _Way(
        c,
        Iv(d.size),
        (2.0 * one + 2.0 * (one * log), 2.0 * log + log.square()),
        log,
    )


def _hull(a: Iv, b: Iv) -> Iv:
    return Iv(np.minimum(a.lo, b.lo), np.maximum(a.hi, b.hi))


def _top(v: Iv) -> Iv:
    return Iv(v.hi)


def _one_age(items: "list[Items]", k: int) -> "tuple[_Array, Iv, Iv]":
    """On which cells the offset passes one age alone, which, and the most
    that the time to it is."""
    lo, hi = np.full(k, np.inf), np.full(k, -np.inf)
    least, W = np.full(k, np.inf), np.zeros(k)
    for one in items:
        dlo, dhi = (
            np.broadcast_to(v, one.some.shape) for v in (one.d.lo, one.d.hi)
        )
        lo = np.minimum(lo, np.where(one.some, dlo, np.inf).min(axis=1))
        hi = np.maximum(hi, np.where(one.some, dlo, -np.inf).max(axis=1))
        least = np.minimum(least, np.where(one.some, dhi, np.inf).min(axis=1))
        W = np.maximum(W, np.where(one.some, one.w, 0.0).max(axis=1))
    known = lo == hi
    d = Iv(np.where(known, lo, -1.0), np.where(known, least, -1.0))
    return known, d, Iv(W)


def _inside(far: bool, low: _Array, high: _Array, d: Iv) -> _Array:
    if far:
        first, last = 1.0 + low * d, 1.0 + high * d
    else:
        first, last = d + iv_exp(Iv(-low)), d + iv_exp(Iv(-high))
    return (first.lo > 0) & (last.hi < 0)


def claims(
    cells: Cells, items: "list[Items]", far: bool, low: _Array, high: _Array
) -> _Array:
    """:data:`CORNER` or :data:`BEND` for the cells on which the slope of the
    profile rises, or falls, up to the one age that the offset passes, which
    is inside the cell; else 0.
    (That it is below 0 beyond it is not looked at here.)"""
    k = len(low)
    out = np.zeros(k)
    known, d, W = _one_age(items, k)
    # (well inside the cell, so that it is on no other)
    known = known & (W.hi < 0.3) & _inside(far, low, high, d)
    if not np.any(known):
        return out
    W = Iv(np.where(known, W.hi, 0.3))
    way = _way(far, low, high, d, W)
    c, speed = way.c, way.speed
    p = cells.b * c
    log = -iv_log(W)
    grown, small = iv_exp(cells.a), Iv(p.lo)
    steep = p.hi < 2.0
    # The most that u is, and the least that u / w^2 is
    u = _top(grown * iv_exp(-(small * log)))
    least = Iv((Iv(grown.lo) * iv_exp((2.0 - Iv(p.hi)) * log)).lo)
    # The most that u times the slope of z at the age is, and with |y| too
    above = p.lo > 1.0
    over = choose(above, small - 1.0, Iv(1.0))
    along = 1.0 + way.log
    first = _top(grown * iv_exp(-(over * log)) * p * speed * along)
    e = Iv(np.e * (1.0 - 1e-15))
    far_first = _top(first * c * (log + (e * over).inverse()))
    far_u = _top(u * c * (log + (e * small).inverse()))
    here = Here(p, W, way, u, far_u, first, far_first, cells.b)
    S = cells.S
    up, down = Iv(np.zeros(k)), Iv(np.zeros(k))
    fine = [known.copy(), known & above]
    cross = [Iv(np.zeros(k)), Iv(np.zeros(k))]
    lost = Iv(np.zeros(k))
    for one in items:
        margins, more, take = _of_items(one, here, S)
        for i, side in enumerate(margins):
            fine[i] &= np.all(~one.some | (side.lo > 0), axis=1)
        zero = Iv(0.0)
        up = up + (choose(one.some, margins[0], zero) * one.n).sum()
        down = down + (choose(one.some, margins[1], zero) * one.n).sum()
        for i in range(2):
            cross[i] = (
                cross[i] + (choose(one.some, more[i], zero) * one.n).sum()
            )
        lost = lost + (choose(one.some, take, zero) * one.n).sum()
    main = Iv((least * Iv(p.lo) * Iv(speed.lo).square()).lo)
    corner = fine[0] & steep & (p.hi < 1.0)
    up_ = np.where(corner, up.lo, 0.0)
    corner &= (main * up_ + cells.level).lo > 0
    # By the best (a, b)'s own move, the profile's is more than that
    under = cells.under - _top(lost)
    bend = fine[1] & steep & (under.lo > 0)
    square = cells.mixed + _root((cross[0].square() + cross[1].square()).hi)
    extra = square.square() / choose(bend, under, Iv(1.0))
    down_ = np.where(bend, down.lo, 0.0)
    bend &= (cells.level + extra - main * down_).hi < 0
    return np.where(corner, CORNER, np.where(bend, BEND, out))


def _root(x: _Array) -> Iv:
    return Iv((np.sqrt(np.maximum(x, 0.0))) * (1.0 + 1e-15))


class Here(NamedTuple):
    p: Iv
    W: Iv
    way: _Way
    u: Iv
    far_u: Iv
    first: Iv
    far_first: Iv
    b: Iv


def _of_items(
    one: Items, here: Here, S: _Array
) -> "tuple[list[Iv], list[Iv], Iv]":
    """Of each, cells by rows: the least that minus its second derivative is,
    and that it is itself, over ``n u b c w'^2 / w^2``; the most that its two
    mixed ones are, in standard errors; and that it takes from what the others
    curve."""

    def column(v: Iv) -> Iv:
        return v[:, None]

    p, W, u, far_u, first, far_first, b = (
        column(v)
        for v in (
            *(here.p, here.W, here.u, here.far_u),
            *(here.first, here.far_first, here.b),
        )
    )
    speed, log = column(here.way.speed), column(here.way.log)
    left = [column(v) for v in here.way.left]
    zero, unit = Iv(0.0), Iv(1.0)
    k = unit
    more = less = zero
    a_, b_ = first, first / b + far_first
    lost = zero
    if one.later is not None:
        z, y, y1, y2 = one.later
        v = iv_exp(z)
        gap = (Iv(v.lo) - u).lo
        apart = one.some & (gap > 0)
        gap_ = Iv(np.where(apart, gap, 1.0))
        # 1 / (e^D - 1) for the least D, and k = 1 / (1 - e^-D) at most
        e1 = iv_expm1(gap_).inverse()
        k, top = 1.0 + e1, Iv(v.hi)
        more = u * e1
        # (of its second derivative in z at the later age, over u)
        rest = e1 * k * top * (1.0 + top * (1.0 + 2.0 * e1))
        Y1, Y2 = _top(b * y1), _top(b * y2)
        w = W / speed
        less = 2.0 * (top * e1) * Y1 * w * (1.0 + log)
        less = less + w.square() / p * (Y2 + rest * Y1.square())
        a_ = k * (first * (1.0 + more + top * e1) + Y1 * u * (top * e1 + rest))
        b_ = k * (
            first / b
            + (1.0 + more) * far_first
            + top * e1 * first * y
            + Y1 * (u / b + top * e1 * far_u + rest * u * y)
        )
        reach = [
            (np.abs(S[:, :1, i]) + np.abs(S[:, 1:, i]) * y).square()
            for i in range(2)
        ]
        lost = u * (1.0 + k) * (reach[0] + reach[1])
        lost = choose(apart, lost, Iv(np.inf))
        less = choose(apart, less, Iv(np.inf))
    left_ = left[0] + (1.0 + more) * _top(p) * left[1]
    margins = [
        1.0 - (1.0 + more) * _top(p) - left_ - less,
        Iv(p.lo) - 1.0 - left_ - less,
    ]
    margins = [Iv(np.broadcast_to(m.lo, one.some.shape)) for m in margins]
    mixed = [
        _top(np.abs(S[:, :1, i]) * a_ + np.abs(S[:, 1:, i]) * b_)
        for i in range(2)
    ]
    shape = one.some.shape
    mixed = [Iv(np.broadcast_to(m.hi, shape)) for m in mixed]
    return margins, mixed, Iv(np.broadcast_to(lost.hi, shape))
