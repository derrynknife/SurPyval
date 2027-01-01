"""What the chances of failure of Weibulls with an offset can be over cells of
them, for points seen through windows, and what the sum of squares is above
there and which way it goes: the bounds that
:mod:`.offset_squares_windows` covers every member with.

A law is the numbers ``h``, ``c`` and ``s`` of a :class:`_Piece`, a stretch of
``s`` in which the offset passes no start of a window and no plotted age
(``docs/proofs/other_measures.rst``, Theorem 43). :class:`_Chances` has the
ranges of the chances over cells (Theorem 44), :class:`_Bends` those of the
slopes and the second derivatives of the sum (Theorem 46), and :func:`_below`
what follows from them (Theorem 47).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from .windowed_squares_proof import (
    _bend,
    _by_bend,
    _by_slope,
    _less,
    _over,
    _plus,
    _slope,
    _square,
    _times,
)

_Array = npt.NDArray[np.float64]
_Pair = tuple[_Array, _Array]

#: The laws of a piece, by what is seen of the pivot: its start is ahead of
#: the offset and the shape is 1 or more, or 1 or less; or the offset has
#: passed its start, or it has none
FAST, SLOW, PASSED = "fast", "slow", "passed"


class Places(NamedTuple):
    """The points of a fit, each by where its age and its window are: ``(last
    - age) / (last - first)``, so that the last of all is at 0 and the first
    age by which a unit is known to have failed at 1."""

    u: _Array
    #: The start of each window, infinite without one
    since: _Array
    #: The end of each window, where it is ``ended``
    till: _Array
    ended: npt.NDArray[np.bool_]
    #: The mean of the chances at an age in one window, and how many there are
    p: _Array
    n: _Array
    #: What no law changes of the sum of squares
    rest: float
    #: The pivot, and another that can be one
    k: int
    other: int
    first: float
    last: float
    #: The starts and the plotted ages before ``first``, and the ``s`` at which
    #: the offset comes to each
    stops: _Array
    comes: _Array

    @property
    def cuts(self) -> _Array:
        """Each ``s`` at which the offset comes to one, rising."""
        return np.unique(self.comes)

    @property
    def wide(self) -> float:
        return self.last - self.first

    @property
    def lifted(self) -> bool:
        """Whether a law with its offset at ``first`` and a shape below 1 is
        never the best (Theorem 48, 4)."""
        failed = np.any(self.p[self.u == 1.0] > 0)
        return bool(failed) and not np.any(self.since == 1.0)


def _comes(u: _Array) -> _Array:
    """The first number whose product with ``u`` is 1 or more."""
    with np.errstate(all="ignore"):
        s = np.where(u > 0, 1.0 / u, np.inf)
        return np.where(s * u < 1.0, np.nextafter(s, np.inf), s)


def places(seen: Any, first: float) -> "Places | None":
    """The ages and the windows of ``seen`` in their places, with the points
    at one age in one window taken together; ``None`` where no age is later
    than ``first``, or that is none."""
    x, p, a, b = (np.asarray(v, dtype=float) for v in seen)
    out = (x <= a) | (x >= b)
    rest = float(np.sum((p - (x >= b))[out] ** 2))
    x, p, a, b = (v[~out] for v in (x, p, a, b))
    if not (np.isfinite(first) and np.any(x > first)):
        return None
    rows, at = np.unique(
        np.column_stack([x, a, b]), axis=0, return_inverse=True
    )
    at = np.ravel(at)
    n = np.bincount(at).astype(float)
    mean = np.bincount(at, p) / n
    rest += float(np.sum((p - mean[at]) ** 2))
    x, a, b = rows.T
    ended = np.isfinite(b)
    last = float(np.max(np.append(x, b[ended])))
    wide = last - first
    u, since = (last - x) / wide, (last - a) / wide
    till = np.where(ended, last - np.where(ended, b, last), 0.0) / wide
    after = u < 1.0
    # (the pivot is after ``first``, with a chance that is neither small nor
    # near 1, and of the units that were seen first if it can be)
    far = np.where(after, np.abs(mean - 0.6), np.inf)
    k = np.argmin(np.where(since < np.max(since[after]), np.inf, far))
    stops = np.unique(np.concatenate([x[x < first], a[a < first]]))
    stops = stops[np.isfinite(stops)]
    return Places(
        *(u, since, till, ended, mean, n, rest, int(k), int(np.argmin(far))),
        *(float(first), last, stops, _comes((last - stops) / wide)),
    )


# -- numbers of one law -------------------------------------------------------


def _way(u: _Array, v: Any, s: _Array) -> _Array:
    r""":math:`\int_v^u dt / (1 - s t)`, infinite from ``s u = 1`` on."""
    with np.errstate(all="ignore"):
        by = s * (u - v) / (1.0 - s * v)
        out = np.where(s > 0, -np.log1p(-by) / s, u - v)
        much = by > 0.5
        if np.any(much):
            # (so that the ways to one place from others have one rounding of
            # how near the offset is to it)
            both = (np.log1p(-s * v) - np.log1p(-s * u)) / s
            out = np.where(much, both, out)
        return np.where((s * u >= 1.0) | np.isinf(u), np.inf, out)


def _ways(u: _Array, s: _Array) -> _Pair:
    r""":math:`\int_0^u t (1 - s t)^{-2} dt` and :math:`\int_0^u 2 t^2 (1 - s
    t)^{-3} dt`: the slopes in ``s`` of that way from 0."""
    z = s * u
    with np.errstate(all="ignore"):
        at = u / (1.0 - z)
        one = (at + np.log1p(-z) / s) / s
        two = (at**2 - 2.0 * one) / s
        near = z < 0.1
        if np.any(near):
            # (by the powers of s, where the differences lose their digits)
            power = np.where(near, z, 0.0)
            a, b = np.zeros_like(power), np.zeros_like(power)
            for j in range(19, -1, -1):
                a = a * power + (j + 1) / (j + 2)
                b = b * power + (j + 1) * (j + 2) / (j + 3)
            one = np.where(near, a * u**2, one)
            two = np.where(near, b * u**3, two)
    gone = z >= 1.0
    return np.where(gone, np.inf, one), np.where(gone, np.inf, two)


def _log_begun(lam: _Array, m: _Array) -> _Array:
    """``log(1 - exp(-lam m))``."""
    with np.errstate(all="ignore"):
        t = np.where(np.isinf(m), np.where(lam > 0, np.inf, 0.0), lam * m)
        return np.log(-np.expm1(-t))


def _log_over(lam: _Array, m: _Array, over: _Array) -> _Array:
    """``log{(1 - exp(-lam m)) / (1 - exp(-lam over))}``, at ``lam = 0`` the
    log of ``m / over``."""
    with np.errstate(all="ignore"):
        both = np.isinf(m) & np.isinf(over)
        none = np.where(both, 0.0, np.log(m / over))
        return np.where(
            lam > 0, _log_begun(lam, m) - _log_begun(lam, over), none
        )


def _down(lam: _Array, way: _Array) -> _Array:
    with np.errstate(invalid="ignore"):
        return np.where(lam == 0, 0.0, -lam * way)


def _psi(t: _Array) -> _Array:
    """``t / (exp(t) - 1)``: 1 at 0, falling to 0."""
    t = np.minimum(t, 700.0)
    with np.errstate(all="ignore"):
        return np.where(t == 0, 1.0, t / np.expm1(t))


def _psi_slope(t: _Array) -> _Array:
    """Its slope: -1/2 at 0, rising to 0."""
    with np.errstate(all="ignore"):
        out = _slope(t) + t * _bend(t)
    return np.where(t > 1e3, 0.0, np.minimum(out, 0.0))


def _unspread(t: _Array) -> _Array:
    """``(t / 2 / sinh(t / 2))^2``: 1 at 0, falling to 0."""
    half = 0.5 * np.minimum(t, 700.0)
    with np.errstate(all="ignore"):
        return np.where(half == 0, 1.0, (half / np.sinh(half)) ** 2)


def _by_psi_slope(t: _Pair) -> _Pair:
    """A range of ``t`` times the slope of ``_psi``."""
    a = _plus(
        (_by_slope(t[1]), _by_slope(t[0])), (_by_bend(t[0]), _by_bend(t[1]))
    )
    b = _times(t, (_psi_slope(t[0]), _psi_slope(t[1])))
    return np.fmax(a[0], b[0]), np.fmin(a[1], b[1])


def _hull(a: _Array, b: _Array) -> _Pair:
    return np.minimum(a, b), np.maximum(a, b)


def _minus(a: _Pair) -> _Pair:
    return -a[1], -a[0]


def _narrower(a: _Pair, b: _Pair) -> _Pair:
    return np.fmax(a[0], b[0]), np.fmin(a[1], b[1])


def _chosen(where: npt.NDArray, a: _Pair, b: _Pair) -> _Pair:
    return np.where(where, a[0], b[0]), np.where(where, a[1], b[1])


def _known(a: _Pair) -> _Pair:
    """A range with no number at an end that is none."""
    return (
        np.where(np.isnan(a[0]), -np.inf, a[0]),
        np.where(np.isnan(a[1]), np.inf, a[1]),
    )


def _given(h: _Array, sigma: _Array, q: _Array) -> _Array:
    """``(1 - exp(-C q)) / (1 - exp(-C))`` for ``C = h sigma``, ``q`` at 0; no
    number where ``C`` is too large for one, as the ``q`` of that can be too
    small."""
    with np.errstate(all="ignore"):
        C = np.where((h == 0) | (sigma == 0), 0.0, h * sigma)
        out = -np.expm1(-C * q) / -np.expm1(-C)
        out = np.where(np.isinf(C), np.nan, out)
        return np.where(C < 1e-8, q * (1.0 + 0.5 * C * (1.0 - q)), out)


# -- a stretch of s, and cells in it ------------------------------------------


class _Piece:
    """The laws with ``s`` between two cuts, by one of the coordinates."""

    def __init__(
        self, points: Places, low: float, high: float, kind: str
    ) -> None:
        self.points, self.low, self.high = points, low, high
        self.kind = kind
        u, since, k = points.u, points.since, points.k
        none = np.isinf(since)
        with np.errstate(invalid="ignore"):
            self.passed = none | (low * since >= 1.0)
            self.lost = ~self.passed & (high * since >= 1.0)
        self.gone = low * u >= 1.0
        self.met = ~self.gone & (high * u >= 1.0)
        self.ahead = ~self.passed
        self.k_passed, self.k_lost = bool(self.passed[k]), bool(self.lost[k])
        self.v, self.since_k = float(u[k]), float(since[k])
        #: of the start that is lost
        self.a = float(since[self.lost][0]) if np.any(self.lost) else np.inf
        self.ends = bool(np.any(points.ended & ~self.gone))

    def corners(self, cells: _Array) -> Any:
        """``(lambda, s)`` of the corners between which a share of a stretch
        from a start that is ahead goes, and the same from the offset."""
        c0, c1, s0, s1 = (v[:, None] for v in cells[:, 2:6].T)
        if self.kind == FAST:
            both = (c0 + s0, s0), (c1 + s1, s1)
            return both, both
        if self.kind == SLOW:
            return (
                (((1.0 - c0) * s0, s0), ((1.0 - c1) * s1, s1)),
                (((1.0 - c1) * s0, s0), ((1.0 - c0) * s1, s1)),
            )
        over, under = c0 >= s1, c1 >= s0
        ahead = (
            (
                np.where(over, c0 - s1 + s0, c0),
                np.where(over, s0, s1),
            ),
            (
                np.where(under, c1 - s0 + s1, c1),
                np.where(under, s1, s0),
            ),
        )
        return ahead, ((c0, s0), (c1, s1))

    def touches(self, cells: _Array) -> npt.NDArray[np.bool_]:
        return cells[:, 5] >= self.high


def _part(where: npt.NDArray[np.bool_]) -> Any:
    """Columns: all of them as a slice."""
    return slice(None) if np.all(where) else np.flatnonzero(where)


class _Chances:
    """The ranges over cells (a row each) of what each point's chance is made
    of."""

    def __init__(self, piece: _Piece, cells: _Array) -> None:
        self.piece, self.cells = piece, cells
        points = piece.points
        self.h = cells[:, 0:1], cells[:, 1:2]
        self.s = cells[:, 4:5], cells[:, 5:6]
        self.ahead, self.passed = piece.corners(cells)
        self.lam = self.passed[0][0], self.passed[1][0]
        self.rho = self._ratio(points.u)
        self.D = self._of_h(self.rho)
        F = -np.expm1(-self.D[0]), -np.expm1(-self.D[1])
        if piece.ends:
            self.sigma = self._ratio(points.till)
            self.q = self._share()
            F = _chosen(points.ended, self._with_ends(), F)
        #: The ages that the offset can come to in a cell
        self.loose = piece.met & piece.touches(cells)[:, None]
        low = np.where(self.loose | piece.gone, 0.0, F[0])
        self.F = low, np.where(piece.gone, 0.0, F[1])
        off = np.maximum(self.F[0] - points.p, points.p - self.F[1])
        self.apart = points.n * np.maximum(off, 0.0) ** 2
        self.least = points.rest + self.apart.sum(axis=1)

    def _of_h(self, rho: _Pair) -> _Pair:
        (h0, h1), (r0, r1) = self.h, rho
        with np.errstate(invalid="ignore"):
            low = np.where(h0 == 0, 0.0, h0 * r0)
            high = np.where(h1 == 0, 0.0, h1 * r1)
        # (no share, or an endless hazard of one that can be 0)
        return low, np.where(np.isnan(high), np.inf, high)

    def _with_ends(self) -> _Pair:
        (h0, h1), (r0, r1) = self.h, self.rho
        (z0, z1), (q0, q1) = self.sigma, self.q
        low, high = _given(h0, z0, q0), _given(h1, z1, q1)
        with np.errstate(all="ignore"):
            over = -np.expm1(-h0 * z1), -np.expm1(-h1 * z0)
            low = np.fmax(
                low,
                np.where(h0 == 0, r0 / z1, -np.expm1(-self.D[0]) / over[0]),
            )
            high = np.fmin(
                high,
                np.where(h1 == 0, r1 / z0, -np.expm1(-self.D[1]) / over[1]),
            )
        return low, np.minimum(high, 1.0)

    def _ratio(self, to: _Array) -> _Pair:
        """Of the hazard from the start to a place ``to`` over the pivot's."""
        piece, out = self.piece, np.empty((2, len(self.cells), to.size))
        since, v, own = piece.points.since, piece.v, piece.since_k
        if piece.k_passed:
            kinds = [
                (piece.passed, self._from_offset),
                (piece.ahead, self._from_start),
            ]
        else:
            kinds = [
                (piece.ahead & (since <= own), self._later),
                (piece.ahead & (since > own), self._earlier),
                (piece.passed, self._over_start),
            ]
        for where, by in kinds:
            if np.any(where):
                at = _part(where)
                low, high = by(to[at], since[at], v, own)
                out[0][:, at], out[1][:, at] = low, high
        out[:, :, piece.gone & (to >= 1.0)] = 0.0
        return out[0], out[1]

    def _later(self, to: Any, since: Any, v: float, own: float) -> _Pair:
        ends: list = []
        for lam, s in self.ahead:
            whole = _way(np.array([own]), v, s)
            mine = _way(np.array([own]), to, s)
            first = _down(lam, _way(to, v, s)) + _log_over(lam, mine, whole)
            if np.all(since == own):
                ends.append((first, 0.0))
            else:
                last = _log_over(lam, _way(since, to, s), mine)
                ends.append((first, np.where(since == own, 0.0, last)))
        return self._joined(*ends)

    def _earlier(self, to: Any, since: Any, v: float, own: float) -> _Pair:
        ends = []
        for lam, s in self.ahead:
            mine, whole = _way(since, to, s), _way(since, v, s)
            first = _down(lam, _way(to, v, s)) - _log_over(lam, whole, mine)
            part = _way(np.array([own]), v, s)
            ends.append((first, -_log_over(lam, part, whole)))
        return self._joined(*ends)

    def _from_offset(self, to: Any, since: Any, v: float, own: float) -> _Pair:
        ends = [(_down(at[0], _way(to, v, at[1])), 0.0) for at in self.passed]
        return self._joined(*ends)

    def _from_start(self, to: Any, since: Any, v: float, own: float) -> _Pair:
        ends = [
            (_down(lam, _way(to, v, s)), _log_begun(lam, _way(since, to, s)))
            for lam, s in self.passed
        ]
        return self._joined(*ends)

    def _over_start(self, to: Any, since: Any, v: float, own: float) -> _Pair:
        k = np.array([own])
        ends = [
            (_down(lam, _way(to, v, s)), -_log_begun(lam, _way(k, v, s)))
            for lam, s in self.passed
        ]
        return self._joined(*ends)

    @staticmethod
    def _joined(one: Any, two: Any) -> _Pair:
        first, last = _hull(one[0], two[0]), _hull(one[1], two[1])
        return np.exp(first[0] + last[0]), np.exp(first[1] + last[1])

    def _share(self) -> _Pair:
        """Of the hazard to the age in that to the end of the window."""
        points, ahead = self.piece.points, self.piece.ahead
        ends = []
        for (lam, s), (lam1, s1) in zip(self.ahead, self.passed):
            out = _down(lam1, _way(points.u, points.till, s1))
            if np.any(ahead):
                mine, whole = (
                    _way(points.since, to, s) for to in (points.u, points.till)
                )
                own = _down(lam, _way(points.u, points.till, s))
                own = own + _log_over(lam, mine, whole)
                out = np.where(ahead, own, out)
            ends.append(out)
        low, high = _hull(*ends)
        gone = self.piece.gone
        return (
            np.where(gone, 0.0, np.exp(low)),
            np.where(gone, 0.0, np.exp(high)),
        )


# -- slopes, and second derivatives -------------------------------------------


class _Free(NamedTuple):
    """The ranges of the slopes of the log of a ratio, by the numbers of a
    law but the first: the first slopes, and the second by their pairs."""

    one: "list[_Pair]"
    two: "dict[tuple[int, int], _Pair]"

    def less(self, other: "_Free") -> "_Free":
        return _Free(
            [_less(a, b) for a, b in zip(self.one, other.one)],
            {at: _less(a, other.two[at]) for at, a in self.two.items()},
        )


_ZERO: Any = (0.0, 0.0)


class _Bends:
    """The ranges over cells of the slopes and of the second derivatives of
    the sum of squares of the points that the offset does not come to.

    With ``eta`` (a range for each cell) the hazard before the start that the
    offset comes to at the end of the piece, over that before the pivot, is a
    number of its own."""

    def __init__(
        self,
        piece: _Piece,
        chances: _Chances,
        eta: "_Pair | None" = None,
    ) -> None:
        self.piece, self.points = piece, piece.points
        self.cells, self.h, self.s = chances.cells, chances.h, chances.s
        self.lam, self.eta = chances.lam, eta
        self.loose = chances.loose
        self.rho, self.D, self.F = chances.rho, chances.D, chances.F
        if piece.ends:
            self.sigma, self.q = chances.sigma, chances.q
        v = np.array([piece.v])
        self._v = [_ways(v, s) for s in self.s]
        self._k = self._of_start(v, np.array([piece.since_k]), self._v)
        if eta is not None:
            self._relax()

    # the ranges of the ratios with the free number

    def _hazards(self, to: _Array) -> _Pair:
        """Of the hazard to the place ``to`` over that to the pivot."""
        ends = [
            np.exp(_down(lam, _way(to, self.piece.v, s)))
            for lam, s in zip(self.lam, self.s)
        ]
        return _hull(*ends)

    def _relax(self) -> None:
        piece, points, eta = self.piece, self.points, self.eta
        assert eta is not None
        h = self.h
        if piece.k_lost:
            under = 1.0 - eta[1], 1.0 - eta[0]
        elif piece.k_passed:
            under = np.ones_like(eta[0]), np.ones_like(eta[0])
        else:
            k = np.array([piece.since_k])
            under = _hull(
                *(
                    -np.expm1(_down(lam, _way(k, piece.v, s)))
                    for lam, s in zip(self.lam, self.s)
                )
            )

        def ratio(to: _Array) -> _Pair:
            e = self._hazards(to)
            with np.errstate(all="ignore"):
                if piece.k_lost:
                    four = [(x - y) / (1.0 - y) for x in e for y in eta]
                    lost = np.minimum.reduce(four), np.maximum.reduce(four)
                else:
                    lost = (e[0] - eta[1]) / under[1], (e[1] - eta[0]) / under[
                        0
                    ]
                left = [
                    np.where(
                        piece.ahead,
                        -np.expm1(_down(lam, _way(points.since, to, s))),
                        1.0,
                    )
                    for lam, s in zip(self.lam, self.s)
                ]
                begun = _hull(*left)
                other = (
                    e[0] * begun[0] / under[1],
                    e[1] * begun[1] / under[0],
                )
            out = _chosen(piece.lost, lost, other)
            fine = piece.lost & ~(e[0] > eta[1])
            return np.where(fine, 0.0, np.maximum(out[0], 0.0)), np.where(
                fine, np.inf, out[1]
            )

        self._e = self._hazards(points.u)
        self.rho = ratio(points.u)
        with np.errstate(invalid="ignore"):
            self.D = h[0] * self.rho[0], h[1] * self.rho[1]
        F = -np.expm1(-self.D[0]), -np.expm1(-self.D[1])
        if piece.ends:
            self._till = self._hazards(points.till)
            self.sigma = ratio(points.till)
            with np.errstate(all="ignore"):
                t = _hull(
                    *(
                        np.exp(_down(lam, _way(points.u, points.till, s)))
                        for lam, s in zip(self.lam, self.s)
                    )
                )
                y = eta[0] / self._till[1], eta[1] / self._till[0]
                lost = (t[0] - y[1]) / (1 - y[1]), (t[1] - y[0]) / (1 - y[0])
            self.q = _chosen(piece.lost, lost, self.q)
            self.q = np.maximum(self.q[0], 0.0), self.q[1]
            both = _Chances._with_ends(self)  # type: ignore[arg-type]
            F = _chosen(points.ended, both, F)
        self.F = F

    # the slopes of the logs in lambda and s

    def _of_start(self, to: _Array, since: _Array, ways: Any) -> _Free:
        """Of the log of ``1 - exp(-lambda M)`` but for that of ``lambda``,
        for ``M`` the way from a start to the places ``to``."""
        lam, out = self.lam, []
        from_ = [_ways(since, s) for s in self.s]
        with np.errstate(all="ignore"):
            M = [_way(since, to, s) for s in self.s]
            M1 = [a[0] - b[0] for a, b in zip(from_, ways)]
            M2 = [a[1] - b[1] for a, b in zip(from_, ways)]
            t = lam[0] * M[0], lam[1] * M[1]
            psi, bent = (_psi(t[1]), _psi(t[0])), (
                _unspread(t[1]),
                _unspread(t[0]),
            )
            m = M1[0] / M[0], M1[1] / M[1]
            slope = _psi_slope(t[0]), _psi_slope(t[1])
            out = [
                (_over(lam[0], M[1], 1), _over(lam[1], M[0], 1)),
                (m[0] * psi[0], m[1] * psi[1]),
                (_over(lam[1], M[0], 2), _over(lam[0], M[1], 2)),
                (M1[1] * slope[0], M1[0] * slope[1]),
                (
                    M2[0] / M[0] * psi[0] - m[1] ** 2 * bent[1],
                    M2[1] / M[1] * psi[1] - m[0] ** 2 * bent[0],
                ),
            ]
        out = [_known(each) for each in out]
        return _Free(out[:2], dict(zip(((0, 0), (0, 1), (1, 1)), out[2:])))

    def _line(self, to: _Array, ways: Any) -> _Free:
        """Of ``-lambda N``, the log of the hazard to the places ``to`` over
        that to the pivot."""
        lam, v = self.lam, self.piece.v
        with np.errstate(all="ignore"):
            N = _hull(*(_way(to, v, s) for s in self.s))
            N1, N2 = (
                _hull(*(a[j] - b[j] for a, b in zip(ways, self._v)))
                for j in (0, 1)
            )
            none = np.zeros(1)
            one = [_minus(N), _minus(_times(lam, N1))]
            two = {
                (0, 0): (none, none),
                (0, 1): _minus(N1),
                (1, 1): _minus(_times(lam, N2)),
            }
        return _Free(one, two)

    def _top(self, to: _Array, e: "_Pair | None") -> _Free:
        """Of the log of the hazard from the start of each point to the place
        ``to``, over the pivot's from the offset (and ``lambda``, where the
        start is ahead)."""
        piece = self.piece
        ways = [_ways(to, s) for s in self.s]
        line = self._line(to, ways)
        free = self.eta is not None
        keys = list(line.two) + ([(0, 2), (1, 2), (2, 2)] if free else [])
        one: "list[list[Any]]" = [list(line.one[0]), list(line.one[1])]
        one += [[0.0, 0.0]] * free
        two: "dict[tuple[int, int], list[Any]]" = {
            at: list(line.two.get(at, _ZERO)) for at in keys
        }
        ahead = piece.ahead & ~piece.lost if free else piece.ahead
        if np.any(ahead):
            at = _part(ahead)
            part = [(a[:, at], b[:, at]) for a, b in ways]
            own = self._of_start(to[at], self.points.since[at], part)
            for have, more in zip(one, own.one):
                _add(have, more, ahead)
            for key, more in own.two.items():
                _add(two[key], more, ahead)
        if free:
            assert e is not None and self.eta is not None
            eta, lost = self.eta, piece.lost
            y = line.one
            with np.errstate(all="ignore"):
                tau = e[1] / (e[1] - eta[0]), e[0] / (e[0] - eta[1])
                endless = np.array(-np.inf), np.array(np.inf)
                tau = _chosen(e[0] > eta[1], tau, endless)
                over = tau[0] / e[1], tau[1] / e[0]
                more = tau[0] - 1.0, tau[1] - 1.0
                curl = _minus(_times(tau, more))
                by = _times(tau, over)
                new = [_times(tau, y[0]), _times(tau, y[1]), _minus(over)]
                bent = {
                    (0, 0): _times(curl, _square(y[0])),
                    (0, 1): _plus(
                        _times(curl, _times(y[0], y[1])),
                        _times(tau, line.two[0, 1]),
                    ),
                    (1, 1): _plus(
                        _times(curl, _square(y[1])),
                        _times(tau, line.two[1, 1]),
                    ),
                    (0, 2): _times(by, y[0]),
                    (1, 2): _times(by, y[1]),
                    (2, 2): _minus(_square(over)),
                }
            for have, other in zip(one, new):
                have[:] = _chosen(lost, other, (have[0], have[1]))
            for at_, have in two.items():
                have[:] = _chosen(lost, bent[at_], (have[0], have[1]))
        return _Free(
            [(a[0], a[1]) for a in one],
            {key: (a[0], a[1]) for key, a in two.items()},
        )

    def _pivot(self) -> _Free:
        piece, free = self.piece, self.eta is not None
        zero = np.zeros(1)
        one: list = [(zero, zero)] * (2 + free)
        keys = [(0, 0), (0, 1), (1, 1)]
        keys += [(0, 2), (1, 2), (2, 2)] if free else []
        two: dict = {at: (zero, zero) for at in keys}
        if free and piece.k_lost:
            assert self.eta is not None
            with np.errstate(all="ignore"):
                by = 1.0 / (1.0 - self.eta[0]), 1.0 / (1.0 - self.eta[1])
            one[2] = _minus(by)
            two[2, 2] = _minus((by[0] ** 2, by[1] ** 2))
        elif not piece.k_passed:
            one[:2] = self._k.one
            two.update(self._k.two)
        return _Free(one, two)

    def _with_lambda(self, free: _Free) -> _Free:
        """With the log of ``lambda`` of the starts that are ahead, where the
        pivot's is not, or the other way round."""
        piece = self.piece
        ahead = piece.ahead & ~(piece.lost & (self.eta is not None))
        own = not piece.k_passed and not (
            piece.k_lost and self.eta is not None
        )
        odd = ahead.astype(float) - float(own)
        if not np.any(odd):
            return free
        lam = self.lam
        with np.errstate(all="ignore"):
            by = 1.0 / lam[1], 1.0 / lam[0]
        one, two = list(free.one), dict(free.two)
        one[0] = _plus(one[0], _times((odd, odd), by))
        square = by[0] ** 2, by[1] ** 2
        two[0, 0] = _less(two[0, 0], _times((odd, odd), square))
        return _Free(one, two)

    def _by_c(self, free: _Free) -> _Free:
        """The same in ``c`` and ``s``."""
        kind = self.piece.kind
        if kind == PASSED:
            return free
        one, two = list(free.one), dict(free.two)
        l, st = one[:2]
        ll, ls, ss = two[0, 0], two[0, 1], two[1, 1]
        if kind == FAST:
            one[1] = _plus(st, l)
            two[0, 1] = _plus(ls, ll)
            two[1, 1] = _plus(ss, _times((2.0, 2.0), ls), ll)
            if (0, 2) in two:
                two[1, 2] = _plus(two[1, 2], two[0, 2])
            return _Free(one, two)
        s = self.s
        b = 1.0 - self.cells[:, 3:4], 1.0 - self.cells[:, 2:3]
        one[0], one[1] = _minus(_times(s, l)), _plus(st, _times(b, l))
        two[0, 0] = _times((s[0] ** 2, s[1] ** 2), ll)
        part = _times(s, _plus(ls, _times(b, ll)))
        two[0, 1] = _minus(_plus(l, part))
        two[1, 1] = _plus(
            ss,
            _times((2.0 * b[0], 2.0 * b[1]), ls),
            _times((b[0] ** 2, b[1] ** 2), ll),
        )
        if (0, 2) in two:
            lost = two[0, 2]
            two[0, 2] = _minus(_times(s, lost))
            two[1, 2] = _plus(two[1, 2], _times(b, lost))
        return _Free(one, two)

    # the sum

    def sums(self) -> "tuple[_Pair, _Pair]":
        """The ranges of the slopes, and of the second derivatives."""
        piece, points, n = self.piece, self.points, self.points.n
        free = ~(self.loose | piece.gone)
        top = self._top(points.u, self._e if self.eta is not None else None)
        pivot = self._pivot()
        L = self._by_c(self._with_lambda(top.less(pivot)))
        own = points.u == piece.v
        own = own & (points.since == piece.since_k)
        if np.any(own):
            L = _Free(
                [_chosen(own, _ZERO, a) for a in L.one],
                {at: _chosen(own, _ZERO, a) for at, a in L.two.items()},
            )
        with np.errstate(all="ignore"):
            first, second = self._plain(L)
            if piece.ends:
                T = self._top(
                    points.till, self._till if self.eta is not None else None
                )
                R = self._by_c(top.less(T))
                T = self._by_c(self._with_lambda(T.less(pivot)))
                ended = self._ended(L, T, R)
                first = [
                    _chosen(points.ended, a, b)
                    for a, b in zip(ended[0], first)
                ]
                second = {
                    at: _chosen(points.ended, ended[1][at], a)
                    for at, a in second.items()
                }
            m = len(first)
            slope = np.zeros((2, len(self.cells), m))
            bend = np.zeros((2, len(self.cells), m, m))
            for j, each in enumerate(first):
                for k in (0, 1):
                    slope[k, :, j] = 2.0 * np.where(free, each[k], 0.0) @ n
            for (i, j), each in second.items():
                for k in (0, 1):
                    value = 2.0 * np.where(free, each[k], 0.0) @ n
                    bend[k, :, i, j] = bend[k, :, j, i] = value
        if np.any(self.loose):
            self._ends_of = T if piece.ends else None
        return (slope[0], slope[1]), (bend[0], bend[1])

    def beside(self) -> _Pair:
        """The ranges of what the squares of the ages that the offset comes to
        in a cell add to its slopes."""
        piece, points = self.piece, self.points
        out = np.zeros((2, len(self.cells), 3))
        if not np.any(self.loose):
            return out[0], out[1]
        if not piece.k_passed:
            low = np.where(np.any(self.loose, axis=1)[:, None], -np.inf, 0.0)
            return out[0] + low, out[1] - low
        D, F, h, rho = self.D, self.F, self.h, self.rho
        off = F[0] - points.p, F[1] - points.p
        slopes = _powers(piece, self.cells, points.u)
        with np.errstate(all="ignore"):
            left = np.exp(-D[1]), np.exp(-D[0])
            first = [_times(rho, left)]
            first += [_times(left, _times(h, each)) for each in slopes]
            if piece.ends:
                E = tuple(
                    np.where(a == 0, 0.0, a * b) for a, b in zip(h, self.sigma)
                )
                over = (
                    (E[0] + _psi(E[0])) / self.sigma[1],
                    (E[1] + _psi(E[1])) / self.sigma[0],
                )
                by = _times(F, (_psi(E[1]), _psi(E[0])))
                ended = [
                    _times(
                        F,
                        _less(
                            (_over(h[0], rho[1], 1), _over(h[1], rho[0], 1)),
                            (
                                _over(h[0], self.sigma[1], 1),
                                _over(h[1], self.sigma[0], 1),
                            ),
                        ),
                    )
                ]
                assert self._ends_of is not None
                for each, after in zip(slopes, self._ends_of.one):
                    ended.append(
                        _less(
                            _times(_times(left, over), each), _times(by, after)
                        )
                    )
                first = [
                    _chosen(points.ended, a, b) for a, b in zip(ended, first)
                ]
            for j, each in enumerate(first):
                part = _known(_times(off, each))
                for k in (0, 1):
                    value = np.where(self.loose, part[k], 0.0)
                    out[k, :, j] = 2.0 * value @ points.n
        return out[0], out[1]

    def _plain(self, L: _Free) -> Any:
        """Of ``1 - exp(-h rho)``."""
        D, p = self.D, self.points.p
        out = np.exp(-D[1]), np.exp(-D[0])
        off = 1.0 - out[1] - p, 1.0 - out[0] - p
        peak = (D[0] < 1.0) & (D[1] > 1.0)
        by_D = _hull(D[0] * out[1], D[1] * out[0])
        by_D = by_D[0], np.where(peak, np.exp(-1.0), by_D[1])
        by_rho = _times(self.rho, out)
        turn = _plus(by_D, _times(off, (1.0 - D[1], 1.0 - D[0])))
        mixed, both = _times(by_rho, turn), _times(by_D, turn)
        alone = _times(by_D, off)
        bent = p - 1.0 + 2.0 * out[0], p - 1.0 + 2.0 * out[1]
        first = [_times(by_rho, off)] + [_times(alone, a) for a in L.one]
        second = {(0, 0): _times(_times(_square(self.rho), out), bent)}
        for j, a in enumerate(L.one):
            second[0, j + 1] = _times(mixed, a)
        for (i, j), a in L.two.items():
            one = L.one
            pair = _square(one[i]) if i == j else _times(one[i], one[j])
            second[i + 1, j + 1] = _plus(_times(both, pair), _times(alone, a))
        return first, second

    def _ended(self, L: _Free, T: _Free, R: _Free) -> Any:
        """Of ``exp{k(h rho) - k(h sigma) + log(rho / sigma)}``."""
        h, rho, sigma, F, p = (
            self.h,
            self.rho,
            self.sigma,
            self.F,
            self.points.p,
        )
        D = self.D
        E0, E1 = (np.where(a == 0, 0.0, a * b) for a, b in zip(h, sigma))
        E = E0, E1
        parts = []
        for t, r in ((D, rho), (E, sigma)):
            parts.append(
                (
                    (_over(h[0], r[1], 1), _over(h[1], r[0], 1)),
                    (_over(h[1], r[0], 2), _over(h[0], r[1], 2)),
                    (_psi(t[1]), _psi(t[0])),
                    (_by_slope(t[1]), _by_slope(t[0])),
                    _by_psi_slope(t),
                    _times(r, (_psi_slope(t[0]), _psi_slope(t[1]))),
                )
            )
        a, b = parts
        G = [_less(a[0], b[0])]
        for x, z, r in zip(L.one, T.one, R.one):
            G.append(
                _narrower(
                    _less(_times(a[2], x), _times(b[2], z)),
                    _plus(_less(_times(a[3], x), _times(b[3], z)), r),
                )
            )
        bends = {(0, 0): _less(a[1], b[1])}
        for j, (x, z) in enumerate(zip(L.one, T.one)):
            bends[0, j + 1] = _less(_times(a[5], x), _times(b[5], z))
        for (i, j), r in R.two.items():
            pair = [
                (_square(one[i]) if i == j else _times(one[i], one[j]))
                for one in (L.one, T.one)
            ]
            curl = _less(_times(a[4], pair[0]), _times(b[4], pair[1]))
            x, z = L.two[i, j], T.two[i, j]
            bends[i + 1, j + 1] = _plus(
                curl,
                _narrower(
                    _less(_times(a[2], x), _times(b[2], z)),
                    _plus(_less(_times(a[3], x), _times(b[3], z)), r),
                ),
            )
        twice = 2.0 * F[0] - p, 2.0 * F[1] - p
        both, alone = _times(F, twice), _times(F, (F[0] - p, F[1] - p))
        first = [_times(alone, g) for g in G]
        second = {}
        for (i, j), bend in bends.items():
            pair_ = _square(G[i]) if i == j else _times(G[i], G[j])
            second[i, j] = _plus(_times(both, pair_), _times(alone, bend))
        return first, second


def _powers(piece: _Piece, cells: _Array, to: _Array) -> "list[_Pair]":
    """The ranges of the slopes in ``c`` and ``s`` of the hazard to a place
    that the offset comes to, over the pivot's: ``r^beta`` with ``r`` the
    distance from the offset to the one over that to the other."""
    c0, c1, s0, s1 = (each[:, None] for each in cells[:, 2:6].T)
    v, kind = piece.v, piece.kind
    with np.errstate(all="ignore"):
        r0, r1 = (
            np.maximum(1.0 - s * to, 0.0) / (1.0 - s * v) for s in (s0, s1)
        )
        if kind == SLOW:
            b0, b1 = 1.0 - c1, 1.0 - c0
        elif kind == FAST:
            b0, b1 = 1.0 + c0 / s1, 1.0 + c1 / s0
        else:
            b0, b1 = c0 / s1, c1 / s0
        # r^beta log(1 / r), highest at log(1 / r) = 1 / beta
        inside = (-np.log(r0) < 1.0 / b0) & (1.0 / b0 < -np.log(r1))
        ends = [
            np.where(r > 0, -np.log(r) * r**b, 0.0)
            for r, b in ((r0, b0), (r0, b1), (r1, b0), (r1, b1))
        ]
        most = np.where(inside, 1.0 / (np.e * b0), np.maximum(*ends[::2]))
        most = np.where(b0 > 0, most, np.inf)
        by_log = np.minimum(ends[1], ends[3]), most
        # beta r^(beta - 1) (u - v) / (1 - s v)^2
        less = np.minimum(r0 ** (b1 - 1.0), r1 ** (b1 - 1.0))
        more = np.maximum(r0 ** (b0 - 1.0), r1 ** (b0 - 1.0))
        by_way = (
            b0 * less * (to - v) / (1.0 - s0 * v) ** 2,
            b1 * more * (to - v) / (1.0 - s1 * v) ** 2,
        )
        if kind == SLOW:
            return [_known(by_log), _known(_minus(by_way))]
        by_c = _minus((by_log[0] / s1, by_log[1] / s0))
        turn = by_log[0] * c0 / s1**2, by_log[1] * c1 / s0**2
    return [_known(by_c), _known(_less(turn, by_way))]


def _add(have: Any, more: _Pair, at: npt.NDArray[np.bool_]) -> None:
    """``more`` added to the columns ``at`` of a range."""
    for k in (0, 1):
        full = np.zeros((more[k].shape[0], at.size))
        full[:, at] = more[k]
        have[k] = have[k] + full


# -- a parabola below, and the way the sum goes -------------------------------


class _Below(NamedTuple):
    """What is known of the sum over cells."""

    #: What it is above, by a parabola
    least: _Array
    #: What each side has to do with how far below the sum that is
    costs: _Array
    #: The ranges of its slopes
    slopes: _Pair


def _free_range(piece: _Piece, chances: _Chances) -> _Pair:
    """The range of the hazard before the start that the offset comes to, over
    that before the pivot."""
    a = np.array([piece.a])
    low, high = (
        np.exp(_down(lam, _way(a, piece.v, s)))
        for lam, s in zip(chances.lam[::-1], chances.s[::-1])
    )
    return low, high


def _below(piece: _Piece, chances: _Chances, free: bool) -> _Below:
    """By the slopes at the middle and the second derivatives. ``free`` of
    cells at whose end the offset comes to a start, by the hazard before that
    as a number of its own."""
    points, cells = piece.points, chances.cells
    middle = 0.5 * (cells[:, 0::2] + cells[:, 1::2])
    half = 0.5 * (cells[:, 1::2] - cells[:, 0::2])
    eta = _free_range(piece, chances) if free else None
    bends = _Bends(piece, chances, eta)
    natural, (low, high) = bends.sums()
    at = _Chances(piece, np.repeat(middle, 2, axis=1))
    at.loose = chances.loose
    if eta is None:
        here = _Bends(piece, at)
    else:
        mid = 0.5 * (eta[0] + eta[1])
        half = np.column_stack([half, 0.5 * (eta[1] - eta[0])])
        here = _Bends(piece, at, (mid, mid))
    slope = here.sums()[0][0]
    off = np.where(chances.loose, 0.0, here.F[0] - points.p)
    value = points.rest + off**2 @ points.n
    value = value + np.where(chances.loose, chances.apart, 0.0).sum(axis=1)

    m = half.shape[1]
    each, unit = np.arange(m), half[:, :, None] * half[:, None, :]
    with np.errstate(all="ignore"):
        # (in halves of the sides)
        M = np.where(unit == 0, 0.0, 0.5 * (low + high) * unit)
        D = np.where(unit == 0, 0.0, 0.5 * (high - low) * unit)
        T = M.copy()
        T[:, each, each] -= D.sum(axis=2)
        q = slope * half
        known = np.all(np.isfinite(T), axis=(1, 2)) & np.all(
            np.isfinite(q) & np.isfinite(slope), axis=1
        )
    T[~known], q[~known] = 0.0, 0.0
    least = np.where(known, value + _lowest_of(T, q), -np.inf)
    costs = D.sum(axis=2) + np.maximum(-M[:, each, each], 0.0)
    costs[~known] = np.nan

    with np.errstate(all="ignore"):
        size = np.maximum(np.abs(low), np.abs(high))
        by = np.where(half[:, None, :] == 0, 0.0, size * half[:, None, :])
        by = by.sum(axis=2)
        slopes = _narrower(natural, _known((slope - by, slope + by)))
        if free:
            turned = _powers(piece, cells, np.array([piece.a]))
            extra = slopes[0][:, 3:], slopes[1][:, 3:]
            more = [_times(extra, each_) for each_ in turned]
            both = [np.zeros(len(cells)), *(a[0][:, 0] for a in more)]
            top = [np.zeros(len(cells)), *(a[1][:, 0] for a in more)]
            slopes = _plus(
                (slopes[0][:, :3], slopes[1][:, :3]),
                (np.column_stack(both), np.column_stack(top)),
            )
            costs = np.column_stack([costs[:, :2], costs[:, 2] + costs[:, 3]])
        slopes = _plus(slopes, bends.beside())
    return _Below(least, costs, _known(slopes))


def _lowest_of(T: _Array, q: _Array) -> _Array:
    """A number below ``q y + y T y / 2`` for each ``y`` from -1 to 1."""
    m = q.shape[1]
    each = np.arange(m)
    mu = np.maximum(-np.linalg.eigvalsh(T)[:, 0], 0.0)
    # (and what rounding can have made of the eigenvalue)
    mu = mu + 1e-14 * np.abs(T).sum(axis=(1, 2))
    T = T.copy()
    T[:, each, each] += mu[:, None]
    e = np.zeros_like(q)
    for _ in range(12):
        # (any e gives a bound: this comes near the lowest place)
        for j in range(m):
            rest = q[:, j] + np.einsum("ij,ij->i", T[:, j], e)
            rest = rest - T[:, j, j] * e[:, j]
            flat = ~(T[:, j, j] > 0)
            e[:, j] = np.where(
                flat,
                -np.sign(rest),
                np.clip(-rest / np.where(flat, 1.0, T[:, j, j]), -1, 1),
            )
    Te = np.einsum("ijk,ik->ij", T, e)
    r = q + Te
    out = (q * e).sum(axis=1) + 0.5 * (e * Te).sum(axis=1)
    return out - (np.abs(r) + r * e).sum(axis=1) - 0.5 * m * mu
