r"""Proof that a BirnbaumSaunders fit to units seen through windows is the
maximum of its likelihood: a ceiling over every member.

It is there to be asked, as those of :mod:`~.windowed_proof` and
:mod:`~.windowed_natural` are.

The setting
-----------
``z = u sqrt(x) - v / sqrt(x)`` is a standard normal's, with ``u = 1 / (alpha
sqrt(beta))`` and ``v = sqrt(beta) / alpha``, both above 0. It is linear in
``(u, v)``, rises with ``x`` and is 0 at ``c = v / u``, which is ``beta``. The
ages are in units of the largest. A row's share is the log of the chance
of its range over that of its window, or of its density over it, that being
the normal's times ``z' = u (1 + c / x) / (2 sqrt(x))``. The mirror image ``x
-> 1 / x`` swaps ``u`` with ``v`` and ``z`` with ``-z``.

1. Triangles
------------
The log of the chance of a stretch is concave in its two ends taken together
and so in ``(u, v)``, as is the log of a density. So on a triangle the range's
is at most its tangent plane at the centre, whose height at a corner is at
most what it rises by from a point a little to the other side, times the ratio
of the distances, and the window's at least the plane through its values at
the corners. The sum of the differences is highest at a corner. A range counts
as 0 where that is lower. All of it holds on the edges ``u = 0`` and ``v =
0``, where half of the failures are after every age, or before them (but
inside the windows without an end, or from the start).

2. The corner, ``u`` and ``v`` at most ``t``
--------------------------------------------
There the chance of any stretch goes to 0, and its log has no plane below it.
But ``z`` is small at every age, at most ``w = t (sqrt(x) + 1 / sqrt(x))`` in
size, so the normal's density is at least ``e^(-w^2 / 2)`` times its highest.
A row in a window with two ends has at most the log of the ratio of the two
lengths in ``z``, plus ``w^2 / 2``. That ratio is one of two lines in ``c``,
and so is highest at an end of any stretch of ``c``. In a window with an open
side the chance of the window is a half, to within what ``w`` allows, a unit
found failed or still running there has half at most, to within the same, and
a range or density at most its length in ``z`` times the normal's highest.

3. Far out
----------
Take ``c`` at most 1 and ``u >= U``; the rest is the mirror image. For ``c``
in a stretch ``[c1, c2]`` and a row above ``c2``, the distance in ``z`` from
``c``, or its window's start, to the row is ``D = u d`` or more, with ``d``
the difference of the roots of the ages (and what ``c1`` adds for a row below
``c1``). The normal's hazard is at least 0.7978 above 0, and at least ``z``.
So

- a range has at most ``-max(0.7978 D, D^2 / 2)``;
- a failure has a density at least that half-way, on a stretch of ``D / 2``:
  at most ``log(2 z' / D) - 3 D^2 / 8``, the ratio being again one of two
  lines in ``c``;
- a failure that ``c`` may be at has ``log z' + 1/2 + log max(1, 1 / R)``,
  ``R`` its lesser distance in ``z`` to an end of its window: within 1 of the
  mode the density falls by ``e^(1/2)`` at most;
- one at the very end of its window has ``log z' + 1 + log max(1 + |z|, 1 /
  L)``, ``L`` being the window's length in ``z``.

With ``u`` the last two rise as its log and twice that, and each loss by at
least itself times ``u'/u``. So where the losses at ``U`` are more than what
rises, the sum falls from there on.

Ranges that only touch at one age have their best split, and what lies beyond
the nearest other ages, less than ``2 S(U d)`` for ``c`` within half-way.

4. There is a maximum
---------------------
where the fit is above the limits: the two edges, gone over alone, the corner,
and the best split of ranges that touch.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.special import log_ndtr

from ._truncated_maximum import (
    Rows,
    _shared_age,
    settled,
    truncated_rows,
    windows_prove_none,
)
from ._windowed_laws import NORMAL, _log_mass
from .windowed_natural import _ASIDE, _cover, _touching, _Units
from .windowed_proof import _ROUNDING, WITHIN, NotBelow, Verdict, _doubling

Array = npt.NDArray

_LOG_TOP = -0.5 * float(np.log(2.0 * np.pi))
_HAZARD = 0.7978


def _roots(x: Array) -> "tuple[Array, Array]":
    """The root of an age and of its inverse."""
    with np.errstate(divide="ignore"):
        root = np.sqrt(x)
        return root, 1.0 / root


class _Look:
    """The bounds of the sections above on one set of rows, from ``p`` to
    ``q`` in windows from ``l`` to ``r``, ages from 0 to infinity."""

    def __init__(self, units: _Units) -> None:
        self.u = units
        ages = np.concatenate(units[:4])
        ages = ages[(ages > 0) & np.isfinite(ages)]
        self.low, self.high = float(np.min(ages)), float(np.max(ages))

    def mirrored(self) -> "_Look":
        p, q, l, r, n, exact = self.u  # noqa: E741
        with np.errstate(divide="ignore"):
            ends = (1.0 / q, 1.0 / p, 1.0 / r, 1.0 / l)
        return _Look(_Units(*ends, n, exact))

    def _mass(self, u: Array, v: Array, a: Array, b: Array) -> Array:
        """The log of the chance from ``a`` to ``b``, a row a line. With ``v``
        at 0 half of the failures are at 0, in every stretch from there, and
        with ``u`` at 0 half beyond every age, in those without an end."""
        size = np.broadcast_shapes(u.shape, a.shape)
        (ra, oa), (rb, ob) = _roots(a), _roots(b)
        starts, ends = a > 0, np.isfinite(b)
        low = np.where(starts, u * np.where(starts, ra, 0.0), 0.0)
        low = np.where(starts, low - v * np.where(starts, oa, 0.0), -np.inf)
        high = np.where(ends, u * np.where(ends, rb, 0.0) - v * ob, np.inf)
        both = starts & ends
        length = u * np.where(both, rb - ra, 0.0)
        length = np.where(
            both, length + v * np.where(both, oa - ob, 0), np.inf
        )
        flat = (np.broadcast_to(w, size).ravel() for w in (low, high, length))
        return _log_mass(NORMAL, NORMAL, *flat)[0].reshape(size)

    def _parts(self, u: Array, v: Array) -> Array:
        """The log of the chance of each range, or density."""
        U, e = self.u, self.u.exact
        out = np.empty(np.broadcast_shapes(u.shape, U.p.shape))
        x = U.p[e]
        z = u * np.sqrt(x) - v / np.sqrt(x)
        rate = (u + v / x) / (2.0 * np.sqrt(x))
        out[..., e] = np.log(rate) - z * z / 2.0 + _LOG_TOP
        if (~e).any():
            out[..., ~e] = self._mass(u, v, U.p[~e], U.q[~e])
        return out

    def off(self, *parts: Array) -> Array:
        sizes = sum(np.where(np.isfinite(w), np.abs(w), 0.0) for w in parts)
        return _ROUNDING * ((1.0 + sizes) @ self.u.n)

    def value(self, u: float, v: float) -> "tuple[float, float]":
        at = np.array([[u]]), np.array([[v]])
        part = self._parts(*at)
        whole = self._mass(*at, self.u.l, self.u.r)
        value = float((part - whole)[0] @ self.u.n)
        return value, float(self.off(part, whole)[0])

    def ceilings(self, corners: Array) -> "tuple[Array, Array]":
        """As ``windowed_natural._Look.ceilings``."""
        U = self.u
        centre = corners.mean(axis=1)
        at = centre[:, 0, None], centre[:, 1, None]
        part = self._parts(*at)
        rows, sizes = [], []
        for i in range(corners.shape[1]):
            back = centre - _ASIDE * (corners[:, i] - centre)
            there = self._parts(back[:, 0, None], back[:, 1, None])
            most = part + (part - there) / _ASIDE
            whole = self._mass(
                corners[:, i, 0, None], corners[:, i, 1, None], U.l, U.r
            )
            rows.append(most - whole)
            sizes.append(self.off(part, there, whole))
        row = np.stack(rows)
        unknown = np.isnan(row).any(axis=0)
        flat = ~U.exact & (unknown | ~(np.mean(row, axis=0) < 0))
        top = np.max(np.where(flat, 0.0, row) @ U.n, axis=0)
        top = np.where(np.isnan(top), np.inf, top)
        top = top + 3.0 / _ASIDE * np.max(sizes, axis=0)
        whole = self._mass(*at, U.l, U.r)
        value = np.where(np.isfinite(part), part - whole, -np.inf) @ U.n
        return top, value - self.off(part, whole)

    def bends(self, start: Array, end: Array) -> Array:
        """How much ``z`` at the ages, and its slope, differ between two
        points: which side of a triangle to halve."""
        du, dv = np.abs(start - end).T
        far = [
            np.sqrt(x) * du + dv / np.sqrt(x) for x in (self.low, self.high)
        ]
        most = np.maximum(np.maximum(*start.T), np.maximum(*end.T))
        near = np.minimum(1.0, 1.0 / np.maximum(most, 1e-9))
        return np.maximum(*far) * near + 1e-3 * np.maximum(*far)

    def corner(self, t: float, cells: Array) -> Array:
        """Section 2, for each stretch of ``c / (1 + c)`` in ``cells``."""
        U = self.u
        w = t * (np.sqrt(self.high) + 1.0 / np.sqrt(self.low))
        half = float(log_ndtr(-w))
        most = float(log_ndtr(w))
        closed = (U.l > 0) & np.isfinite(U.r)
        free = (U.l == 0) & np.isinf(U.r)
        ranges = ~U.exact & (U.p > 0) & np.isfinite(U.q)

        def lengths(a: Array, b: Array, s: Array) -> Array:
            """In ``z``, for ``u = 1 - s`` and ``v = s``."""
            (ra, oa), (rb, ob) = _roots(a), _roots(b)
            return (1.0 - s) * (rb - ra) + s * (oa - ob)

        def rate(s: Array) -> Array:
            root = np.sqrt(np.where(U.exact, U.p, 1.0))
            return ((1.0 - s) + s / root**2) / (2.0 * root)

        def of(v: Array) -> Array:
            return np.where(closed | ranges, v, 1.0)

        rows = []
        for s in (cells[:, 0, None], cells[:, 1, None]):
            some = lengths(of(U.p), np.where(closed | ranges, U.q, 2.0), s)
            some = np.where(U.exact, rate(s), some)
            whole = lengths(
                np.where(closed, U.l, 1.0), np.where(closed, U.r, 2.0), s
            )
            # (u and v together at most 2 t)
            opened = np.log(2.0 * t * some) + _LOG_TOP - half
            opened = np.where(U.exact | ranges, opened, 0.0)
            opened = np.where(free & ~U.exact & ~ranges, most, opened)
            rows.append(
                np.where(closed, np.log(some / whole) + w * w / 2.0, opened)
            )
        row = np.maximum(*rows)
        row = np.where(U.exact, row, np.minimum(row, 0.0))
        return row @ U.n + self.off(row)

    def steep(self, u: float, cells: Array) -> Array:
        """Section 3, for each stretch of ``c`` in ``cells``, from 0 to 1."""
        U = self.u
        c1, c2 = cells[:, 0, None], cells[:, 1, None]
        some = np.where(U.exact, U.p, 1.0)
        rate = u * (1.0 + c2 / some) / (2.0 * np.sqrt(some))
        rp, rq, rl, rr = (np.sqrt(v) for v in U[:4])

        # The row above c2, and below c1
        cut = np.maximum(U.l, c2)
        above = (U.p > cut) & (U.p > U.l)
        d_up = np.where(above, rp - np.sqrt(cut), 1.0)
        end = np.minimum(U.r, c1)
        below = (U.q < end) & (U.q < U.r)
        end_ = np.where(below, end, 1.0)
        q_ = np.where(below, U.q, 0.25)
        d_down = np.sqrt(end_) - np.sqrt(q_)
        d_down = d_down + c1 * (1.0 / np.sqrt(q_) - 1.0 / np.sqrt(end_))
        d = np.where(above, d_up, np.where(below, d_down, 1.0))
        D = u * d
        lost = np.maximum(_HAZARD * D, D * D / 2.0)

        def ratio(c: Array) -> Array:
            """``z' / D`` at ``c``, for the failures on either side."""
            top = (1.0 + c / some) / (2.0 * np.sqrt(some))
            far = np.sqrt(end_) - np.sqrt(q_)
            far = far + c * (1.0 / np.sqrt(q_) - 1.0 / np.sqrt(end_))
            return top / np.where(above, d_up, far)

        most = np.maximum(ratio(c1), ratio(c2))
        sinks = np.where(U.exact, 3.0 * D * D / 8.0, lost)
        value = np.where(U.exact, np.log(2.0 * most), 0.0) - sinks
        # A failure that c may be at; and at the end of its window
        room = u * np.minimum(rp - rl, np.where(np.isinf(rr), np.inf, rr - rq))
        level = np.log(rate) + 0.5 + np.maximum(0.0, -np.log(room))
        at_end = U.exact & ((U.p == U.l) | (U.q == U.r))
        length = np.where(np.isinf(rr), np.inf, u * (rr - rl))
        size = u * np.maximum(np.sqrt(some), 1.0 / np.sqrt(some))
        ended = np.log(rate) + 1.0
        ended = ended + np.log(np.maximum(1.0 + size, 1.0 / length))
        level = np.where(at_end, np.maximum(ended, np.log(rate) + 0.5), level)
        known = above | below
        value = np.where(known, value, np.where(U.exact, level, 0.0))
        grows = np.where(known | ~U.exact, 0.0, np.where(at_end, 2.0, 1.0))
        sinks = np.where(known, sinks, 0.0)
        top = np.where(grows @ U.n <= sinks @ U.n, value @ U.n, np.inf)
        top = np.where(np.isnan(top), np.inf, top)
        return top + self.off(np.minimum(np.abs(value), 1e9))


def _cells_under(
    ceiling: Any, cells: Array, below: float, least: float
) -> bool:
    """Whether stretches, halved to ``least``, have ceilings under
    ``below``."""
    count = 0
    while len(cells):
        count += len(cells)
        cells = cells[~(ceiling(cells) < below)]
        x, y = cells.T
        if count > 5000 or (y - x < least).any():
            return False
        m = (x + y) / 2.0
        cells = np.column_stack([np.r_[x, m], np.r_[m, y]])
    return True


def _stretches(ends: Array) -> Array:
    return np.column_stack([ends[:-1], ends[1:]])


def _steep_is_under(
    look: _Look, u: float, below: float, touching: "tuple | None"
) -> bool:
    """Whether every member with ``c`` at most 1 and a first parameter of
    ``u`` or more is under ``below``."""
    ends = np.r_[0.0, np.linspace(np.sqrt(look.low) / 2.0, 1.0, 16) ** 2]
    cells = _stretches(ends)
    if touching is not None:
        c, near, split = touching
        near_c = c * np.exp(-near / 2.0), min(c * np.exp(near / 2.0), 1.0)
        if near_c[0] < 1.0:
            # (the least distance of the roots from there to another age)
            roots = np.sqrt(near_c)
            others = np.sqrt([c * np.exp(-near), c * np.exp(near)])
            apart = min(roots[0] - others[0], others[1] - roots[1])
            lost = 2.0 * np.exp(float(log_ndtr(-u * apart)))
            units = float(np.sum(look.u.n))
            if not (lost < 0.5 and split - units * np.log1p(-lost) < below):
                return False
            cells = _stretches(np.unique(np.r_[ends, near_c]))
            inside = (cells[:, 0] >= near_c[0]) & (cells[:, 1] <= near_c[1])
            cells = cells[~inside]
    return _cells_under(lambda s: look.steep(u, s), cells, below, 0.01 / u)


def below_everywhere(
    look: _Look,
    below: float,
    at_most: float,
    touching: "tuple[float, float, float] | None",
    budget: int,
) -> None:
    """Show that the log-likelihood is under ``below`` at every member, and
    under ``at_most`` in the limits and far out, where some of them are, or
    raise :class:`NotBelow`."""
    other, there = look.mirrored(), None
    if touching is not None:
        there = 1.0 / touching[0], *touching[1:]
        if not touching[2] < at_most:
            raise NotBelow("no higher than a limit")
    far = 8.0
    while not (
        _steep_is_under(look, far, at_most, touching)
        and _steep_is_under(other, far, at_most, there)
    ):
        far *= 2.0
        if far > 1e6:
            raise NotBelow("steep members")
    t, cells = 0.25, _stretches(np.linspace(0.0, 1.0, 17))
    while not _cells_under(
        lambda s, t=t: look.corner(t, s), cells, at_most, 1e-3
    ):
        t /= 2.0
        if t < 1e-7:
            raise NotBelow("no higher than a limit")
    ends = np.array(_doubling(0.0, far, t)[1:])
    ends = np.unique(np.r_[t, ends])
    strips = _stretches(ends)
    for k in (0, 1):
        line = np.zeros((len(strips), 2, 2))
        line[:, :, k] = strips
        try:
            _cover(look, line, at_most, budget)  # type: ignore[arg-type]
        except NotBelow as short:
            if short.at is None:
                raise
            raise NotBelow("no higher than a limit") from None
    all_ = _stretches(np.r_[0.0, ends])
    triangles = [
        corners
        for a, b in all_
        for c, d in all_
        if max(b, d) > t
        for corners in (
            ((a, c), (b, c), (b, d)),
            ((a, c), (a, d), (b, d)),
        )
    ]
    _cover(look, np.array(triangles), below, budget)  # type: ignore[arg-type]


def _units(rows: Rows) -> "tuple[_Units, float]":
    ends = np.concatenate(rows[:4])
    unit = float(np.max(ends[np.isfinite(ends)]))
    table = np.column_stack(
        [np.where(v > 0, v, 0.0) / unit for v in rows[:4]] + [rows.exact]
    )
    table, which = np.unique(table, axis=0, return_inverse=True)
    n = np.bincount(np.ravel(which), weights=rows.n)
    p, q, l, r, exact = table.T  # noqa: E741
    return _Units(p, q, l, r, n, exact > 0), unit


def check_birnbaum_saunders(
    dist: Any, data: Any, params: npt.ArrayLike, budget: int = 60_000
) -> Verdict:
    """Whether ``params``, ``(alpha, beta)``, maximise the likelihood of a
    BirnbaumSaunders on truncated ``data`` (a ``SurpyvalData``), over every
    parameter value there is.

    Examples
    --------
    >>> from surpyval import BirnbaumSaunders, SurpyvalData
    >>> from surpyval.univariate.parametric.fitters import (
    ...     windowed_birnbaum_saunders,
    ... )
    >>> data = SurpyvalData([3, 5, 8, 9], c=[0, 0, 1, 0], tl=[0, 2, 2, 4])
    >>> model = BirnbaumSaunders.fit(data)
    >>> windowed_birnbaum_saunders.check_birnbaum_saunders(
    ...     BirnbaumSaunders, data, model.params
    ... ).gap
    5e-07
    """
    rows = truncated_rows(dist, data)
    if rows is None:
        return Verdict(None, None, "not such data")
    if windows_prove_none(dist, data) or settled(rows) is False:
        return Verdict(None, None, "no maximum")
    alpha, beta = (float(w) for w in np.asarray(params, dtype=float))
    if not (0 < alpha < np.inf and 0 < beta < np.inf):
        return Verdict(None, None, "no member")
    units, unit = _units(rows)
    look = _Look(units)
    latest, earliest = _shared_age(rows)
    touching = None
    with np.errstate(all="ignore"):
        root = np.sqrt(beta / unit)
        value, off = look.value(1.0 / (alpha * root), root / alpha)
        value -= off
        if not np.isfinite(value):
            return Verdict(None, None, "out of digits")
        if latest == earliest:
            p, q, l, r = (np.log(v) for v in units[:4])  # noqa: E741
            logs = _Units(p, q, l, r, units.n, units.exact)
            c, near, split = _touching(None, rows, logs, unit, latest)
            touching = float(np.exp(c)), near, split
        try:
            below_everywhere(look, value + WITHIN, value, touching, budget)
        except NotBelow as short:
            higher = None
            if short.at is not None:
                u, v = short.at
                higher = np.array([1.0 / np.sqrt(u * v), v / u * unit])
            return Verdict(None, higher, short.why)
    return Verdict(WITHIN, None, "")
