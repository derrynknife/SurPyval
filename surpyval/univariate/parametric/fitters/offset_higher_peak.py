"""A higher peak of a likelihood with an offset than the one a search ended
at.

The likelihood can have several peaks in the offset (:mod:`.offset_profile`),
and the highest can be a narrow one close to the first failure, which a search
from farther out passes by (#2564). So after a search the slope of the profile
is read at offsets from far below the data to close to the first failure, all
at once. Between two of them where it turns from rising to falling, as the
offset comes in, there is a peak, and that is closed in on.

This only looks: two peaks between the same two offsets are not seen, and
nothing is claimed of what was not. It takes a few thousandths of a second.
How many peaks there are, and that none is higher, is settled by
:func:`.offset_profile.highest_peak`, on request (``solve=True``,
``maximum_check()``)."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.enclosures import trusted

from .offset_cells import _Far, _Near, _point, _Rows, _solved
from .offset_profile import (
    Peak,
    _Data,
    _from_chart,
    _in_own_unit,
    _path,
    _read,
    _start,
    _Top,
    _top_of,
    _Turn,
)

Array = npt.NDArray

#: How many offsets are read from minus infinity to one range of the ages
#: before the first failure, and for each e-fold of the distance from there on
_FAR, _NEAR = 16, 5
#: Down to this share of the distance from the first failure to the next age:
#: from there on the likelihood only rises
_CLOSEST = 1e-3
#: The most numbers looked at in one go, and one in how many offsets is solved
#: for from the one before, for the others to start from
_AT_ONCE, _EACH = 200_000, 8


def higher_offset_peak(
    dist: Any, data: Any, gamma: float, level: float, hr: float = 1.0
) -> "Peak | None":
    """The highest peak that is seen of the likelihood of ``dist`` with an
    offset, beside the one that a fit at the offset ``gamma`` is on, where its
    log-likelihood is above ``level``, the fit's; ``None`` where none is, or
    the data are not among those of :mod:`.offset_profile`.

    Examples
    --------
    >>> from surpyval import SurpyvalData, Weibull
    >>> from surpyval.univariate.parametric.fitters.offset_higher_peak import (
    ...     higher_offset_peak,
    ... )
    >>> data = SurpyvalData([10, 10.57, 17.94, 23.76], n=[1, 72, 94, 75])
    >>> found = higher_offset_peak(Weibull, data, 5.0348, -735.377)
    >>> round(found.gamma, 4), found.params.round(3).tolist()
    (9.9953, [7.727, 1.092])
    >>> higher_offset_peak(Weibull, data, 9.9953, -729.199) is None
    True
    """
    known = _read(dist, data, hr) if trusted() else None
    if known is None:
        return None
    with np.errstate(all="ignore"):
        try:
            return _look(known, gamma, level)
        except np.linalg.LinAlgError:
            return None


def _look(known: _Data, gamma: float, level: float) -> "Peak | None":
    rows = known.rows
    rest = known.rest()
    far = np.linspace(0.0, 1.0, _FAR + 1)
    ages = rows.d.mid
    if rows.pairs is not None:
        ages = np.r_[ages, rows.pairs.low.mid, rows.pairs.high.mid]
    later = ages[ages > 0]
    end = -float(np.log(_CLOSEST * np.min(later))) if later.size else 1.0
    near = np.linspace(0.0, end, int(np.ceil(_NEAR * end)) + 1)
    best: "_Top | None" = None
    gap = max((known.first - gamma) / known.unit, 1e-300)
    t = _start(rows)
    for chart, at in ((_Far, far), (_Near, near)):
        # (the two charts are the same at the offset where they meet)
        t, slope = _slopes(rows, chart, at, t)
        for i in np.flatnonzero((slope[:-1] > 0) & (slope[1:] < 0)):
            here = 1.0 / gap if chart is _Far else -float(np.log(gap))
            if at[i] <= here <= at[i + 1]:
                # (the fit's own)
                continue
            turn = _Turn(chart, float(at[i]), float(at[i + 1]), t[i], True)
            top = _top_of(rows, turn)
            if not np.isfinite(float(top.height.mid)):
                continue
            if rows.late and not _shape(top) > 1:
                # (with late entry those are not counted: ``highest_peak``)
                continue
            if best is None or top.height.mid > best.height.mid:
                best = top
        t = t[-1]
    if best is None or not float((best.height + rest).mid) > level:
        return None
    return _in_own_unit(known, best, rest)


class _Plain(NamedTuple):
    """A number in the place of a range of them."""

    mid: Array


class _PlainAges(NamedTuple):
    y: _Plain


class _Quick:
    """One of the two charts in plain numbers, for :func:`_solved`."""

    def __init__(self, far: bool) -> None:
        self.far = far

    def reached(self, d: Any, s: Array, _: Array) -> "tuple[Array, None]":
        x = d.mid
        if self.far:
            return 1.0 + s[:, None] * x > 0, None
        return x + np.exp(-s)[:, None] > 0, None

    def ages(self, d: Any, s: Array, _: Array) -> _PlainAges:
        return _PlainAges(_Plain(self.both(d.mid, s)[0]))

    def both(self, x: Array, s: Array) -> "tuple[Array, Array, Array]":
        """The ``y`` of the ages ``x``, its slope in ``s``, and that of the
        log of the age."""
        s = s[:, None]
        if not self.far:
            v = np.exp(-s)
            return np.log(x + v), -v / (x + v), -v / (x + v)
        small = np.abs(s * x) < 1e-4
        over = np.where(s > 0, s, 1.0)
        y = np.where(small, x - s * x**2 / 2, np.log1p(s * x) / over)
        own = x / (1.0 + s * x)
        turn = np.where(
            small, -(x**2) / 2 + 2 * s * x**3 / 3, (own - y) / over
        )
        return y, turn, own


def _shape(top: _Top) -> float:
    """That of a Weibull at a peak."""
    return _from_chart(top.turn.chart, top.s, top.t)[2]


def _slopes(
    rows: _Rows, chart: Any, at: Array, t: Array
) -> "tuple[Array, Array]":
    """The best ``(a, b)`` at each of the offsets ``at``, and the slope of the
    profile there."""
    some = np.arange(0, len(at), _EACH)
    quick = chart if rows.pairs is not None else _Quick(chart is _Far)
    path = _path(rows, quick, at[some], t)
    start = path[np.arange(len(at)) // _EACH]
    size = max(_AT_ONCE // max(rows.kind.size, 1), 1)
    found, slopes = [], []
    for i in range(0, len(at), size):
        s = at[i : i + size]
        best = _solved(rows, quick, start[i : i + size], s)
        found.append(best)
        if rows.pairs is not None:
            slopes.append(_point(rows, chart, best, s).slope.mid)
        else:
            slopes.append(_slope(rows, quick, best, s))
    return np.concatenate(found), np.concatenate(slopes)


def _slope(rows: _Rows, quick: _Quick, t: Array, s: Array) -> Array:
    """That of the profile, where no unit failed between two ages."""
    use = quick.reached(rows.d, s, s)[0]
    y, turn, own = quick.both(rows.d.mid, s)
    z = t[:, :1] + t[:, 1:] * y
    k, n = rows.kind, rows.n.mid
    G = np.empty_like(z)
    G[:, k == 0] = rows.law.rho(z[:, k == 0])
    G[:, k == 1] = -rows.mirror.hazard(-z[:, k == 1])
    G[:, k == -1] = rows.law.hazard(z[:, k == -1])
    out = t[:, 1] * (np.where(use, G * turn, 0.0) @ n)
    return out - own[:, k == 0] @ n[k == 0]
