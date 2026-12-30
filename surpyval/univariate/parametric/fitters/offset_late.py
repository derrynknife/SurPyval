r"""Failures and running units of which some entered late, for the peaks of a
Weibull with an offset (:mod:`.offset_profile`).

A unit that entered at the age ``l`` adds ``H(l) - H(x)`` in place of
``-H(x)``, ``H`` the cumulative hazard, so the log-likelihood is not concave in
``(a, b)``. It has one peak at most all the same. At an offset let ``N(w)`` be
the number watched at the time ``w`` from it. With the best scale put in, the
log-likelihood is a constant less ``R log`` of the integral of ``N(w) w^(b -
1)``, plus ``b`` times the sum of the logs of the failures' times: a line less
the log of a sum of exponentials in ``b``, which is strictly concave. So

- its peak is found by one equation in ``b`` (:func:`best`); and
- the best shape is below 1 exactly where the slope at 1 is below 0. That slope
  is ``R`` times the mean of ``log w`` over the failures less its mean over all
  the time that was watched (:func:`below_one`).

With late entry a peak can have a shape below 1, and those are not looked for:
what is known is every peak with a shape of 1 or more.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.enclosures import (
    Iv,
    choose,
    iv_exp,
    iv_log,
    iv_log1p,
    log1p_ratio_at,
    monotone,
)

_Array = npt.NDArray
_RATIO = tuple(log1p_ratio_at(order) for order in range(2))


def _hull(a: Iv, b: Iv) -> Iv:
    return Iv(np.minimum(a.lo, b.lo), np.maximum(a.hi, b.hi))


def best(rows: Any, y: _Array, ahead: _Array) -> _Array:
    """The best ``(a, b)`` for the ages ``y`` of a chart, a line for each
    offset, as numbers; a ``b`` next to 0 where the slope is below 0 from
    there on."""
    n, failed = rows.n.mid, rows.kind == 0
    R = float(np.sum(n[failed]))
    top = np.max(np.where(ahead & (n > 0), y, -np.inf), axis=1)
    z = np.where(ahead, y - top[:, None], 0.0)
    m = np.where(ahead, n, 0.0)
    line = z[:, failed] @ n[failed]

    def sums(b: _Array) -> "tuple[_Array, _Array, _Array]":
        e = m * np.exp(b[:, None] * z)
        return e.sum(axis=1), (e * z).sum(axis=1), (e * z * z).sum(axis=1)

    def slope(b: _Array) -> "tuple[_Array, _Array]":
        A, A1, A2 = sums(b)
        first = A1 / A
        return R / b + line - R * first, -R / b**2 - R * (A2 / A - first**2)

    low = np.full(len(y), 1e-9)
    high = np.ones(len(y))
    with np.errstate(all="ignore"):
        for _ in range(200):
            up = slope(high)[0] > 0
            if not np.any(up):
                break
            low, high = np.where(up, high, low), np.where(up, 2 * high, high)
        b = 0.5 * (low + high)
        for _ in range(200):
            g, h = slope(b)
            low, high = np.where(g > 0, b, low), np.where(g > 0, high, b)
            to = b - g / h
            inside = (to > low) & (to < high)
            to = np.where(inside, to, 0.5 * (low + high))
            if np.all(np.abs(to - b) <= 1e-15 * b):
                break
            b = to
        a = np.log(R / sums(b)[0]) - b * top
    return np.stack([a, b], axis=1)


def _of_far(d: Iv, s: _Array) -> "tuple[Iv, Iv]":
    """``y(d) = log(1 + s d) / s`` and its integral over the ages from 0 to
    ``d``, ``d^2`` times the mean of ``(1 - r) / (1 + s d r)``."""
    t = (s[:, None] * d).clip(low=-1.0)
    near = np.abs(t.mid) < 1e-2
    small = choose(near, t, Iv(0.0))
    ratio = monotone(_RATIO[0], small, False)
    # (the ratio less 1, over t: a mean of its slope from 0 to t)
    slope = _hull(monotone(_RATIO[1], small), Iv(-0.5))
    other = choose(near, Iv(1.0), t)
    w = (1.0 + other).clip(low=0.0)
    log = iv_log1p(other)
    over = choose(near, ratio, log / other)
    some = w.hi > 0
    rest = choose(some, w * choose(some, log, Iv(0.0)), Iv(0.0))
    mean = choose(near, ratio + slope, (rest - other) / other.square())
    return d * over, d.square() * mean


def _sums_far(rows: Any, low: _Array, high: _Array) -> "tuple[Iv, Iv, Iv]":
    """On cells of the far chart: the mean of ``y`` over the failures; and
    the integral of ``y`` over the time that was watched, and that time."""
    d, n, failed = rows.d, rows.n, rows.kind == 0
    R = rows.failures
    early = 1.0 + high[:, None] * d
    y = _hull(_of_far(d[failed], low)[0], _of_far(d[failed], high)[0])
    # The ages from which and to which units were watched, which the offset
    # cuts off
    start = -1.0 / Iv(np.maximum(high, 1e-300)[:, None])
    begin = -1.0 / Iv(np.maximum(low, 1e-300)[:, None])
    ahead = early.lo > 0
    behind = (1.0 + low[:, None] * d).hi <= 0
    a, b = _of_far(d, low)[1], _of_far(d, high)[1]
    whole = _hull(a, b)
    none = _hull(begin.square(), start.square())
    # (it is highest where the offset is at the age, d^2)
    least = np.minimum(whole.lo, none.lo)
    passing = Iv(
        np.minimum(least, d.square().lo), np.maximum(d.square().hi, none.lo)
    )
    area = choose(ahead, whole, choose(behind, none, passing))
    time = choose(
        ahead, d, choose(behind, _hull(begin, start), _hull(d, start))
    )
    total, spent = (area * n).sum(), (time * n).sum()
    if rows.begun:
        # (units that were there from the start: from the offset on)
        always = n.sum()
        total = total - (none * always)[:, 0]
        spent = spent - (_hull(begin, start) * always)[:, 0]
    return (y * n[failed]).sum() / R, total, spent


def _sums_near(rows: Any, low: _Array, high: _Array) -> "tuple[Iv, Iv, Iv]":
    """The same on cells of the near chart, ``y = log w``."""
    d, n, failed = rows.d, rows.n, rows.kind == 0
    first = d.hi == 0
    v = Iv(iv_exp(Iv(-high[:, None])).lo, iv_exp(Iv(-low[:, None])).hi)
    w = (d + v).clip(low=0.0)
    y = iv_log(w)
    y = Iv(y.lo, np.where(first, -low[:, None], y.hi))[..., failed]
    y = Iv(np.maximum(y.lo, -1e300), y.hi)

    def at(w: _Array) -> Iv:
        some = w > 0
        w_ = Iv(np.where(some, w, 1.0))
        return choose(some, w_ * (iv_log(w_) - 1.0), Iv(0.0))

    area = _hull(at(w.lo), at(w.hi))
    # (least at 1)
    across = (w.lo <= 1.0) & (w.hi >= 1.0)
    area = Iv(np.where(across, -1.0, area.lo), area.hi)
    # (from the offset on both start at 0)
    return (
        (y * n[failed]).sum() / rows.failures,
        (area * n).sum(),
        (w * n).sum(),
    )


def _slope_at_one(rows: Any, far: bool, low: _Array, high: _Array) -> Iv:
    """On cells ``(low, high)`` of the far or the near chart (``inf`` for the
    first failure): ``1 / R`` of the slope of the log-likelihood in the shape
    at 1, with the best scale; infinite where that is not known."""
    with np.errstate(all="ignore"):
        sums = _sums_far if far else _sums_near
        failed, total, spent = sums(rows, low, high)
        known = spent.lo > 0
        gap = failed - total / choose(known, spent, Iv(1.0))
        known &= np.isfinite(gap.lo) & np.isfinite(gap.hi)
        return choose(known, gap, Iv(-np.inf, np.inf))


def below_one(rows: Any, far: bool, low: _Array, high: _Array) -> _Array:
    """On which of the cells the best shape is shown to be below 1 at every
    offset. (At the far end of the far chart, the limit: on which its best
    slope is below 0.)"""
    return _slope_at_one(rows, far, low, high).hi < 0


def above_one(rows: Any, far: bool, low: _Array, high: _Array) -> _Array:
    """On which of them it is shown to be above 1 at every offset."""
    return _slope_at_one(rows, far, low, high).lo > 0
