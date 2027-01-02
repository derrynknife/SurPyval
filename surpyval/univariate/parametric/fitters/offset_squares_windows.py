r"""Whether a least-squares fit (``how="MSE"``) of a Weibull with an offset has
a best answer, and the proof that a fit is it, on units seen through windows
(late entry, ``tl``, and truncation on the right, ``tr``).

The offset is not searched for. With ``m`` the last of the plotted ages and of
the ends of the windows, and ``E`` the first age by which a unit is known to
have failed, which the offset has to be below, every Weibull with an offset is
a point of a box (``docs/proofs/other_measures.rst``, Theorem 43):

.. math::

    s = \frac{m - E}{m - \gamma} , \quad \lambda = \beta s , \quad
    h = H(x_k) - H(a_k) ,

with ``x_k`` one of the plotted ages, ``a_k`` the start of its window and ``H``
the cumulative hazard. The sides of the box are the laws that the members tend
to. The offset passes the starts of the windows as ``s`` rises, and the plotted
ages of units that are still running, so the box is cut there. Each piece is
cut in cells. What a chance of failure can be in a cell is between two of its
corners (Theorem 44), which gives a number that the sum of squares is above;
next to a fit a parabola does (Theorem 47), and where the sum goes one way
across a cell it has no lowest place inside. When each cell is settled, nothing
is better than the fit by more than is said, or a side is better than each
member (Theorem 48).

What is found is only as good as the arithmetic: the bounds are worked out in
double precision, and what rounding can do to them is not bounded.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from ._offset_squares_again import squares_of, squares_of_law
from ._offset_squares_cells import (
    FAST,
    PASSED,
    SLOW,
    Places,
    _below,
    _Bends,
    _Chances,
    _given,
    _log_begun,
    _Pair,
    _Piece,
    places,
)
from .offset_squares import FAR, NEAR, Look, _log_hazard, is_taken
from .offset_squares import towards as _without_windows
from .squares_in_a_window import Seen, chance

_Array = npt.NDArray[np.float64]

#: The most work, in cells times points, that is done as a fit is made (some
#: seconds), and on request
IN_A_FIT, ON_REQUEST = 3_000_000, 30_000_000
#: From how many laws the lowest is looked for; and before it is said that a
#: simpler law is as near as the lowest that was met
_FEW, _MORE = 10, 24
#: Cells times points worked out at once; what a cell costs with no points, a
#: point with an end to its window next to one without, and a round of cuts,
#: as they were timed
_AT_ONCE, _EACH, _ENDED, _A_ROUND = 40_000, 15, 6, 9_000

#: No member is to be lower than the fit by more than this share of its sum
#: of squares, and this
_SHORT, _NOTHING = 1e-6, 1e-13
#: What is strictly above it is so by more than this share, and this
_ABOVE, _APART = 1e-9, 1e-15
#: By a law with a ``lambda`` above this any two ages are far apart
_STEEPEST = 1e25
#: Powers of 10, of how near to a start an offset is tried besides
_TINY = np.arange(-300.0, -15.0, 15.0)

#: The sides of the box that are not those of the fit without windows: the
#: scale rises without bound; the shape falls to 0, with the start of the
#: pivot ahead of the offset, or passed
WIDE, FLAT, LEVEL = "wide", "flat", "level"


# -- the cover ----------------------------------------------------------------


def _above(squares: float) -> float:
    """A law with fewer squares than this is as near the points."""
    return squares + _ABOVE * squares + _APART


class _Cover:
    """The box of the laws in cells, and what is left of them."""

    def __init__(self, points: Places, squares: float, side: bool) -> None:
        self.points, self.squares, self.side = points, squares, side
        self.goal = squares - _SHORT * squares - _NOTHING
        self.above = _above(squares)
        self.pieces = _pieces(points)
        self.work = 0.0
        self.lower: "tuple[_Piece, _Array] | None" = None
        #: Whether a law that jumps at an age or two, or one that is level, is
        #: as near the points: then no cover ends
        self.tied = False
        self.count = {"value": 0, "parabola": 0, "way": 0, "face": 0}

    def holds(self, most: float) -> bool:
        """Whether every cell is settled, in ``most`` work."""
        points = self.points
        box = _box(points, self.above)
        if box is None or _if_level(self.pieces) < self.above:
            self.tied = True
            return False
        h, lam = box
        self.left: "list[list[_Array]]" = []
        for piece in self.pieces:
            c = 1.0 if piece.kind == SLOW else lam
            whole = [
                [a, b, 0.0, c, piece.far, 0.0] for a, b in zip(h[:-1], h[1:])
            ]
            self.left.append([np.array(whole)] if piece.far > 0 else [])
        size = points.x.size + (_ENDED - 1) * int(np.sum(points.ended))
        size += _EACH
        at_once = max(1, _AT_ONCE // (size - _EACH))
        for j, piece in enumerate(self.pieces):
            while self.left[j]:
                cells = self.left[j].pop()
                while len(cells) < at_once and self.left[j]:
                    cells = np.concatenate([cells, self.left[j].pop()])
                if len(cells) > at_once:
                    self.left[j].append(cells[:-at_once])
                    cells = cells[-at_once:]
                self.work += len(cells) * size + _A_ROUND
                if self.work > most:
                    self.left[j].append(cells)
                    return False
                self._look(j, piece, cells)
                if self.lower is not None:
                    return False
        return True

    def _need(self, piece: _Piece, cells: _Array) -> _Array:
        """What the sum has to be above over each cell."""
        h0, h1, c0, c1, d0, d1 = cells.T
        slow, passed = piece.kind == SLOW, piece.kind == PASSED
        if self.side:
            only = (h1 == 0) | np.isinf(d1) | (piece.far == 0)
            only |= (slow & (c0 == 1)) | (passed & (c1 == 0))
            return np.where(only, self.goal, self.above)
        none = (slow & (c1 == 1)) | (passed & (c0 == 0))
        last = (piece.stop == self.points.first) & (d1 == 0)
        if self.points.lifted and passed:
            # (a law before it is better)
            last &= ~(c1 < 1)
        limits = (h0 == 0) | np.isinf(h1) | none | np.isinf(d0) | last
        return np.where(limits, self.above, self.goal)

    def _look(self, j: int, piece: _Piece, cells: _Array) -> None:
        need = self._need(piece, cells)
        chances = _Chances(piece, cells)
        open_ = ~(chances.least >= need)
        self.count["value"] += int(np.sum(~open_))
        if not np.any(open_):
            return
        cells, need = cells[open_], need[open_]
        far = np.isinf(cells[:, 1])
        free = piece.touches(cells) & bool(np.any(piece.lost)) & ~far
        # (not where the shape is 0 all over: the hazards are all one then)
        free &= piece.corners(cells)[1][1][0][:, 0] > 0
        keep = np.ones(len(cells), dtype=bool)
        costs = np.full((len(cells), 3), np.nan)
        corner = chances.least[open_]
        for rows, by_free in (
            (np.flatnonzero(~free & ~far), False),
            (np.flatnonzero(free), True),
        ):
            if not rows.size:
                continue
            found = _below(piece, _Chances(piece, cells[rows]), by_free)
            done = found.least >= need[rows]
            self.count["parabola"] += int(np.sum(done))
            gone = self._ways(j, piece, cells[rows], found.slopes, ~done)
            keep[rows] = ~(done | gone)
            better = found.least > corner[rows]
            costs[rows[better]] = found.costs[better]
        cells, costs = cells[keep], costs[keep]
        if not len(cells):
            return
        self.lower = _lower_in(
            piece, cells, self.squares - 0.1 * (self.squares - self.goal)
        )
        if self.lower is None:
            self.left[j].append(_halved(piece, cells, costs, need[keep]))

    def _ways(
        self,
        j: int,
        piece: _Piece,
        cells: _Array,
        slopes: _Pair,
        open_: npt.NDArray[np.bool_],
    ) -> npt.NDArray[np.bool_]:
        """Which cells need no more as the sum goes one way in them. Where it
        goes down to a side, or to a law whose offset is an age, the face of
        the cell there is left to look at."""
        h0, h1, c0, c1, d0, d1 = cells.T
        gone = np.zeros(len(cells), dtype=bool)
        # (next to a shape of 0 the chance can jump at the offset, where that
        # has passed the start of a window, or there is a unit without one)
        lam = piece.corners(cells)[1][0][0][:, 0]
        behind = np.any(piece.passed) | piece.touches(cells) & np.any(
            piece.lost
        )
        fine = open_ & ~((lam == 0) & behind)
        no = np.zeros(len(cells), dtype=bool)
        low_side = (
            h0 == 0,
            no,
            d0 == piece.far,
        )
        high_side = no, (piece.kind == SLOW) & (c1 == 1), d1 == 0
        for k in range(3):
            a, b = cells[:, 2 * k], cells[:, 2 * k + 1]
            for up, side, to in (
                (slopes[0][:, k] > 0, low_side[k], a),
                (slopes[1][:, k] < 0, high_side[k], b),
            ):
                one = up & (b != a) & fine & ~gone
                gone |= one
                self.count["way"] += int(np.sum(one & ~side))
                one &= side
                if np.any(one):
                    face = cells[one].copy()
                    face[:, 2 * k] = face[:, 2 * k + 1] = to[one]
                    self.count["face"] += len(face)
                    self._face(j, piece, face)
        return gone

    def _face(self, j: int, piece: _Piece, face: _Array) -> None:
        if piece.far > 0 and np.all(face[:, 4:6] == 0):
            # (where the offset has come to the stop the next piece begins)
            j, face = _next(self.pieces, j), face.copy()
            if self.pieces[j].kind == PASSED and piece.kind != PASSED:
                c, s = face[:, 2:4], piece.high
                if piece.kind == FAST:
                    face[:, 2:4] = c + s
                else:
                    face[:, 2:4] = ((1.0 - c) * s)[:, ::-1]
            face[:, 4:6] = self.pieces[j].far
        self.left[j].append(face)


def _pieces(points: Places) -> "list[_Piece]":
    out = []
    for number in range(points.stops.size + 2):
        if _Piece(points, number, PASSED).k_passed:
            out.append(_Piece(points, number, PASSED))
        else:
            out.append(_Piece(points, number, FAST))
            out.append(_Piece(points, number, SLOW))
    return out


def _next(pieces: "list[_Piece]", j: int) -> int:
    """The piece that begins where this one ends, by the same number or by
    ``lambda``."""
    here = pieces[j]
    for k in range(j + 1, len(pieces)):
        if pieces[k].number == here.number + 1 and pieces[k].kind in (
            here.kind,
            PASSED,
        ):
            return k
    raise AssertionError("no piece begins there")


def _halved(
    piece: _Piece, cells: _Array, costs: _Array, need: _Array
) -> _Array:
    """The cells cut in two, each across the side that costs the most."""
    far = np.isnan(costs[:, 0])
    if np.any(far):
        costs = costs.copy()
        costs[far] = _by_halves(piece, cells[far], need[far])
    wide = cells[:, 1::2] != cells[:, 0::2]
    k = np.argmax(np.where(wide, costs, -1.0), axis=1)
    return np.concatenate(_cut(piece, cells, k))


def _cut(
    piece: _Piece, cells: _Array, k: npt.NDArray
) -> "tuple[_Array, _Array]":
    """The halves of the cells across their sides ``k``."""
    i = np.arange(len(cells))
    a, b = cells[i, 2 * k], cells[i, 2 * k + 1]
    with np.errstate(invalid="ignore"):
        middle = np.where(np.isinf(b), np.maximum(2.0 * a, 1.0), 0.5 * (a + b))
    by = k == 2
    middle[by] = piece.halfway(a[by], b[by])
    lower, upper = cells.copy(), cells.copy()
    lower[i, 2 * k + 1] = middle
    upper[i, 2 * k] = middle
    return lower, upper


def _by_halves(piece: _Piece, cells: _Array, need: _Array) -> _Array:
    """How much nearer to what is asked the bounds of the two halves across
    each side are than that of the cell, or how much the chances change along
    it, where neither half of any is much nearer."""
    here = _Chances(piece, cells).least
    # (next to what is asked one half of a side can always be settled, and
    # the rest be as far from it: then it is the more that counts)
    far = np.maximum(need - here, 0.05 * need)
    out = np.zeros((len(cells), 3))
    for j in range(3):
        for half in _cut(piece, cells, np.full(len(cells), j)):
            least = np.minimum(_Chances(piece, half).least, here + far)
            out[:, j] += np.maximum(least - here, 0.0)
    little = np.max(out, axis=1) < 0.05 * far
    if np.any(little):
        out[little] = _spread(piece, cells[little])
    return out


def _spread(piece: _Piece, cells: _Array) -> _Array:
    """How much the chances change along each side, through the middle."""
    low, high = cells[:, 0::2], cells[:, 1::2].copy()
    high[:, :2] = np.minimum(high[:, :2], 1e6)
    middle = piece.middle(np.stack([low, high], axis=2).reshape(-1, 6))
    out = np.zeros((len(cells), 3))
    for j in range(3):
        ends = []
        for side in (low, high):
            at = middle.copy()
            at[:, j] = side[:, j]
            ends.append(_Chances(piece, np.repeat(at, 2, axis=1)).F[0])
        apart = np.abs(ends[0] - ends[1])
        apart = np.where(np.isnan(apart), 1.0, apart)
        out[:, j] = apart**2 @ piece.points.n
    return out


def _squares(piece: _Piece, at: _Array) -> _Array:
    """The sum of squares of laws, a row of ``h``, ``c`` and ``d`` each."""
    if not len(at):
        return np.zeros(0)
    points = piece.points
    F = _Chances(piece, np.repeat(at, 2, axis=1)).F
    value = points.rest + (0.5 * (F[0] + F[1]) - points.p) ** 2 @ points.n
    return np.where(np.isnan(value), np.inf, value)


def _lower_in(
    piece: _Piece, cells: _Array, squares: float
) -> "tuple[_Piece, _Array] | None":
    """A law in the middle of a cell, or of its face at a side, that is lower
    than ``squares``."""
    low, high = cells[:, 0::2], cells[:, 1::2]
    middle = np.where(np.isinf(high), 2.0 * low + 1.0, 0.5 * (low + high))
    middle[:, 2] = piece.halfway(low[:, 2], high[:, 2])
    at = [middle]
    none = (1, 1.0 if piece.kind == SLOW else 0.0)
    for j, side in ((0, 0.0), (2, piece.far), (2, 0.0), none):
        ends = middle[(low[:, j] == side) | (high[:, j] == side)]
        ends[:, j] = side
        at.append(ends)
    laws = np.concatenate(at)
    values = _squares(piece, laws)
    j = int(np.argmin(values))
    return (piece, laws[j]) if values[j] < squares else None


def _box(points: Places, above: float) -> "tuple[list[float], float] | None":
    """The ends of the sides of ``h``, and a ``lambda``, beyond which every law
    is ``above``."""
    k = points.k
    wide = np.sqrt(max(above - points.rest, 0.0) / points.n[k])
    wide = wide * (1.0 + 1e-12)
    p = points.p[k]
    low, high = np.exp(_log_hazard(np.clip([p - wide, p + wide], 0.0, 1.0)))
    low = 0.0 if points.ended[k] else float(low)
    lam = 4.0
    while not _if_steep(points, lam) >= above:
        # (two ages can be next to each other, and the steepest laws that
        # matter are as steep as it takes to part them)
        lam *= 4.0 if lam > 1e9 else 2.0
        if lam > _STEEPEST:
            return None
    if np.isfinite(high):
        return [low, float(high)], lam
    return [low, max(1.0, 2.0 * low), np.inf], lam


def _if_level(pieces: "list[_Piece]") -> float:
    """The lowest sum of squares met of the laws that a shape falling to 0
    leads to where the offset has passed the start of some window: of the
    units that were seen from such a start a share fails at the offset, and
    the others never. One that was seen later does not fail, or where its
    window has an end by a chance that rises as the log of the age from the
    offset."""
    return min((_level_in(piece) for piece in pieces), default=np.inf)


def _level_in(piece: _Piece) -> float:
    points = piece.points
    p, n, ended = points.p, points.n, points.ended
    here = ~piece.gone
    behind, later = piece.passed & here, piece.ahead & here & ended
    if piece.kind == FAST or piece.far == 0 or not np.any(behind):
        return np.inf

    def off(some: npt.NDArray, F: Any) -> Any:
        return (F - p[some]) ** 2 @ n[some]

    plain = behind & ~ended
    sure = (
        points.rest + off(~here, 0.0) + off(piece.ahead & here & ~ended, 0.0)
    )
    sure += off(behind & ended, 1.0)
    share = n[plain] @ p[plain] / np.sum(n[plain]) if np.any(plain) else 0.0
    lowest = 0.0
    if np.any(later):
        x, a, b = (v[later] for v in (points.x, points.start, points.end))
        low, high, lowest = 0.0, 1.0, np.inf
        # (a few times over a shorter stretch of the offsets)
        for _ in range(4):
            part = np.linspace(low, high, 33)
            d = _at_parts(piece, part)[:, None]
            F = piece.way(a, x, d) / piece.way(a, b, d)
            values = off(later, np.where(np.isnan(F), 1.0, F))
            j = int(np.argmin(values))
            low = float(part[max(j - 1, 0)])
            high = float(part[min(j + 1, 32)])
            lowest = min(lowest, float(values[j]))
    lowest = float(sure + off(plain, share) + lowest)
    if np.any(piece.met | piece.lost):
        lowest = min(lowest, _level_at_stop(piece, off))
    return lowest


def _level_at_stop(piece: _Piece, off: Any) -> float:
    """The same where the offset comes to the stop as the shape falls: of what
    is at risk in all any share can then be before the stop."""
    points = piece.points
    ended, here = points.ended, ~piece.gone
    behind, ahead = piece.passed & here, piece.ahead & here & ~piece.lost
    sure = points.rest + off(~here, 0.0) + off(ahead & ~ended, 0.0)
    sure += off(behind & ended & ~piece.met, 1.0)
    sure += off(piece.lost & ended, 1.0)
    some = ahead & ended
    if np.any(some):
        x, a, b = (v[some] for v in (points.x, points.start, points.end))
        none = np.zeros(1)
        sure += off(some, piece.way(a, x, none) / piece.way(a, b, none))
    plain = behind & ~ended & ~piece.met
    (p0, p1), (e0, e1), lowest = (0.0, 1.0), (0.0, 1.0), np.inf
    for _ in range(4):
        ps, es = np.linspace(p0, p1, 33), np.linspace(e0, e1, 33)
        q, e = (v.reshape(-1, 1) for v in np.meshgrid(ps, es, indexing="ij"))
        before, after = 1.0 - (1.0 - q) ** e, 1.0 - (1.0 - q) ** (1.0 - e)
        values = off(plain, q) + off(behind & piece.met & ~ended, before)
        given = np.where(q > 0, before / np.where(q > 0, q, 1.0), e)
        values = values + off(behind & piece.met & ended, given)
        values = values + off(piece.lost & ~ended, after)
        i, j = divmod(int(np.argmin(values)), 33)
        p0, p1 = ps[max(i - 1, 0)], ps[min(i + 1, 32)]
        e0, e1 = es[max(j - 1, 0)], es[min(j + 1, 32)]
        lowest = min(lowest, float(np.min(values)))
    return float(sure + lowest)


def _at_parts(piece: _Piece, part: _Array) -> _Array:
    """The ``d`` at some parts of the way in ``s`` over a piece."""
    s = piece.low + part * (piece.high - piece.low)
    size = 1.0 if np.isinf(piece.far) else piece.far * piece.low
    with np.errstate(all="ignore"):
        d = np.clip((1.0 - part) * size / s, 0.0, piece.far)
    return np.where(part == 0, piece.far, np.where(part == 1, 0.0, d))


def _if_steep(points: Places, lam: float) -> float:
    order = np.argsort(points.x, kind="stable")
    x, start, end, ended, p, n = (
        v[order]
        for v in (
            points.x,
            points.start,
            points.end,
            points.ended,
            points.p,
            points.n,
        )
    )
    lam = lam / points.wide
    with np.errstate(all="ignore"):
        more = np.where(ended, np.exp(lam * (end - x)), np.inf)
        begun = -np.expm1(-lam * (x - start))

    def most(H: _Array, at: Any) -> _Array:
        plain = -np.expm1(-H)
        given = _given(H, more[at], 1.0 / more[at])
        # (with an endless hazard to the end it is as without one)
        return np.where(ended[at] & ~np.isnan(given), given, plain)

    lowest = np.inf
    for m in range(x.size + 1):
        before, after = slice(0, m), slice(m, None)
        half = 0.5 * lam * (x[m] - x[m - 1]) if 0 < m < x.size else 0.0
        for a, b in ((half, 0.0), (0.0, half)):
            value = 0.0
            with np.errstate(over="ignore"):
                if m:
                    H = np.exp(-lam * (x[m - 1] - x[before]) - a)
                    off = np.maximum(p[before] - most(H, before), 0.0)
                    value += float(n[before] @ off**2)
                if m < x.size:
                    H = np.exp(np.minimum(lam * (x[after] - x[m]) + b, 700.0))
                    F = -np.expm1(-H * begun[after])
                    off = np.maximum(F - p[after], 0.0)
                    value += float(n[after] @ off**2)
            lowest = min(lowest, value)
    return points.rest + lowest


# -- the lowest law met -------------------------------------------------------


class _Law(NamedTuple):
    """One law of a piece: its squares, and its ``h``, ``c`` and ``d``."""

    squares: float
    piece: _Piece
    at: _Array

    @property
    def s(self) -> float:
        return float(self.piece.s(self.at[2]))

    @property
    def lam(self) -> float:
        kind, c, s = self.piece.kind, float(self.at[1]), self.s
        return c + s if kind == FAST else s * (1 - c) if kind == SLOW else c

    @property
    def side(self) -> str:
        """The sides of the box that it is on, if any."""
        h, _, d = self.at
        last = self.piece.stop == self.piece.points.first
        on = [
            (np.isinf(d), FAR),
            (last and d == 0, NEAR),
            (h == 0, WIDE),
            (self.lam == 0, LEVEL if self.piece.kind == PASSED else FLAT),
        ]
        return ", ".join(name for is_on, name in on if is_on)


def _at(
    pieces: "list[_Piece]", number: int, h: float, lam: float, d: float
) -> "_Law | None":
    """A law by its ``h``, ``lambda`` and ``d``, in the ``number``-th stretch
    of the offsets. One whose offset is a stop is in the piece that begins
    there."""
    if d == 0 and number + 1 <= pieces[-1].number:
        number, d = number + 1, np.inf
    for piece in pieces:
        if piece.number != number:
            continue
        at_d = float(min(d, piece.far))
        s = float(piece.s(at_d))
        if piece.kind == PASSED:
            c = lam
        elif (lam >= s) == (piece.kind == FAST):
            c = lam - s if lam >= s else 1.0 - lam / s
        else:
            continue
        at = np.array([h, c, at_d])
        return _Law(float(_squares(piece, at[None])[0]), piece, at)
    return None


def _moved(
    pieces: "list[_Piece]", law: _Law, number: int, d: float
) -> "_Law | None":
    """The law with the same ``h`` and ``lambda`` and another offset."""
    return _at(pieces, number, float(law.at[0]), law.lam, d)


def _bends_at(piece: _Piece, at: _Array) -> "tuple[_Array, _Array]":
    """The slopes and the second derivatives of the sum at a law."""
    found = _Bends(piece, _Chances(piece, np.repeat(at[None], 2, axis=1)))
    slopes, bends = found.sums()
    return 0.5 * (slopes[0] + slopes[1])[0], 0.5 * (bends[0] + bends[1])[0]


def _other_shapes(pieces: "list[_Piece]", law: _Law) -> "_Law | None":
    """A law with a shape of 1 by the coordinates of those on its other
    side."""
    kind = {FAST: SLOW, SLOW: FAST}.get(law.piece.kind)
    if kind is None or law.at[1] > 0 or np.isinf(law.at[2]):
        return None
    for piece in pieces:
        if piece.kind == kind and piece.number == law.piece.number:
            return law._replace(piece=piece)
    return None


def _polished(pieces: "list[_Piece]", law: _Law, held: bool = False) -> _Law:
    """The lowest that damped Newton steps in the piece of ``law`` come to,
    with its offset ``held`` or not."""
    damp, turned = 1e-6, False
    for _ in range(80):
        value, piece, at = law
        slope, bend = _bends_at(piece, at)
        s, near = law.s, _before(piece, at[2])
        here = np.array([at[0], at[1], s])
        high = np.array([np.inf, 1.0 if piece.kind == SLOW else np.inf, 1.0])
        free = np.isfinite(slope) & np.isfinite(np.diag(bend))
        free[:2] &= ~((at[:2] <= 0) & (slope[:2] >= 0))
        free[:2] &= ~((at[:2] >= high[:2]) & (slope[:2] <= 0))
        free[2] &= not held
        free[2] &= not (at[2] >= piece.far and slope[2] >= 0)
        free[2] &= not (at[2] <= near and slope[2] <= 0)
        if not turned and not free[1]:
            other = _other_shapes(pieces, law)
            if other is not None:
                law, turned = other, True
                continue
        f = np.flatnonzero(free)
        part = bend[np.ix_(f, f)]
        if not f.size or not np.all(np.isfinite(part)):
            break
        unit = 1.0 / np.sqrt(np.maximum(np.abs(np.diag(part)), 1e-300))
        sizes, V = np.linalg.eigh(part * np.outer(unit, unit))
        by, there = V.T @ (slope[f] * unit), None
        while damp < 1e8:
            step = np.zeros(3)
            step[f] = -unit * (V @ (by / (np.abs(sizes) + damp)))
            new = np.clip(here + step, 0.0, high)
            new[2] = at[2] if step[2] == 0 else _stepped(piece, at[2], step[2])
            new[2] = min(max(new[2], near), piece.far)
            there = float(_squares(piece, new[None])[0])
            if there < value:
                break
            damp *= 10.0
        else:
            break
        assert there is not None
        law, turned = _Law(there, piece, new), False
        damp = max(0.1 * damp, 1e-13)
        if value - there <= 1e-15 * value:
            break
    return law


def _before(piece: _Piece, d: float) -> float:
    """The least ``d`` of a piece for a step from ``d``: a little before an
    offset that is a start or an age, where the sum has a corner."""
    if piece.stop == piece.points.first:
        return 0.0
    return min(d, 1e-9 * min(piece.unit, piece.far))


def _stepped(piece: _Piece, d: float, step: float) -> float:
    """The ``d`` after a ``step`` in ``s``."""
    s = float(piece.s(d))
    if s + step <= piece.low:
        return piece.far
    if np.isinf(d):
        return 1.0 / step - piece.unit
    return d - step / (s * (s + step))


def _starts(
    points: Places, pieces: "list[_Piece]", most: int = _FEW
) -> "list[_Law]":
    """Of the lowest laws of a grid at each of some places in the box (and of
    each shape there, where more than ``_FEW`` are asked for), the lowest
    ``most``."""
    p = float(np.clip(points.p[points.k], 0.02, 0.98))
    h = -np.log1p(-p) * np.array([0.1, 0.3, 0.6, 1.0, 1.5, 2.5])
    shapes = {
        FAST: [0.3, 1.0, 3.0, 6.0],
        SLOW: [0.1, 0.5, 0.95],
        PASSED: [0.2, 0.5, 1.0, 2.0, 4.0, 8.0],
    }
    parts = np.array([0.0, 0.1, 0.5, 0.9, 1.0 - 1e-6])
    out = []
    for piece in pieces:
        if piece.far == 0:
            continue
        d = _at_parts(piece, parts)
        grid = np.meshgrid(d, h, shapes[piece.kind], indexing="ij")
        at = np.column_stack([grid[j].ravel() for j in (1, 2, 0)])
        values = _squares(piece, at)
        index: Any = np.arange(len(at)).reshape(d.size, h.size, -1)
        if most > _FEW:
            index = np.swapaxes(index, 1, 2).reshape(-1, h.size)
        else:
            index = index.reshape(d.size, -1)
        lowest = np.argmin(values[index], axis=1)
        each = index[np.arange(len(index)), lowest]
        out += [_Law(float(values[j]), piece, at[j]) for j in each]
    out = sorted(out, key=_by_squares)[:most]
    return out if most <= _FEW else out + _steep_ones(points, pieces)[:_FEW]


def _steep_ones(points: Places, pieces: "list[_Piece]") -> "list[_Law]":
    """Laws that are all but a jump at some age, with the chance of a point
    there: the lowest first."""
    after = points.x > points.first
    x, p = points.x[after], np.clip(points.p[after], 0.02, 0.98)
    last = points.stops.size
    near = next(one.far for one in pieces if one.number == last)
    ends: "list[tuple[int, float]]" = [(0, np.inf), (last, min(near, 0.1))]
    out: "list[_Law]" = []
    for lam in (12.0, 30.0, 100.0, 1000.0):
        for j in {int(each) for each in np.linspace(0, x.size - 1, 12)}:
            log = float(np.log(-np.log1p(-p[j])))
            log += lam * float(points.x[points.k] - x[j]) / points.wide
            if not abs(log) < 600:
                continue
            for number, d in ends:
                law = _at(pieces, number, float(np.exp(log)), lam, d)
                if law is not None:
                    out.append(law)
    return sorted(out, key=_by_squares)


def _by_squares(law: _Law) -> float:
    return law.squares


def _lowest_met(
    points: Places, pieces: "list[_Piece]", starts: "list[_Law]"
) -> "_Law | None":
    """The lowest law that the steps come to from ``starts``, and from it with
    the offset at each start and each age that it can be, or a little before
    it."""
    found = [
        _polished(pieces, law) for law in starts if np.isfinite(law.squares)
    ]
    if not found:
        return None
    best = min(found, key=_by_squares)
    last = points.stops.size
    for number, d in [*((j, 0.0) for j in range(last + 1)), (0, np.inf)]:
        law = _moved(pieces, best, number, d)
        if law is None or not np.isfinite(law.squares):
            continue
        law = _polished(pieces, law, held=True)
        found.append(law)
        if d == 0 and 0 < law.lam < law.s:
            found += _a_little_before(pieces, law)
    return min(found, key=_by_squares)


def _a_little_before(pieces: "list[_Piece]", law: _Law) -> "list[_Law]":
    """The best of some laws like ``law`` with an offset before its own, which
    is a start or an age. With a shape below 1 the sum can be lower at any
    distance before that."""
    number = law.piece.number - 1
    piece = next(one for one in pieces if one.number == number)
    size = min(piece.unit, piece.far)
    near = [
        _moved(pieces, law, number, size * part)
        for part in 10.0 ** np.append(_TINY, np.arange(-15, -1.5, 0.5))
    ]
    some = [one for one in near if one is not None]
    lowest = min(some, key=_by_squares, default=None)
    if lowest is None or not lowest.squares < law.squares:
        return []
    return [lowest, _polished(pieces, lowest)]


def _is_tied(
    points: Places, pieces: "list[_Piece]", best: _Law, above: float
) -> bool:
    """Whether a limit is as near the points as ``best``, or a member is where
    ``best`` is a limit: no cover tells the two apart."""
    last = points.stops.size
    if best.side:
        half = next(one for one in pieces if one.high >= 0.5)
        where = [(half.number, max(2.0 - half.unit, 0.0))]
    else:
        where = [(0, np.inf)]
        if not (points.lifted and best.lam < 1):
            # (a member is better than that one else: Theorem 48, 4)
            where.append((last, 0.0))
    for number, d in where:
        law = _moved(pieces, best, number, d)
        if law is None or not np.isfinite(law.squares):
            continue
        law = _polished(pieces, law, held=True)
        if bool(law.side) != bool(best.side) and law.squares < above:
            return True
    return False


def _params(law: _Law, gamma: float) -> _Array:
    """The offset, ``alpha`` and ``beta`` of a member with its offset at the
    number ``gamma``."""
    (h, _, d), piece, lam = law.at, law.piece, law.lam
    beta, begun = lam / law.s, 0.0
    with np.errstate(all="ignore"):
        if not piece.k_passed:
            way = piece.way(piece.since_k, piece.v, np.array(d))
            begun = float(_log_begun(np.array(lam), way))
        scale = (piece.v - gamma) * np.exp((begun - np.log(h)) / beta)
    return np.array([gamma, scale, beta])


def _in_numbers(pieces: "list[_Piece]", law: _Law) -> _Array:
    """The parameters of a member, or where no number is at its offset those of
    the best with one that is next to it."""
    piece, d = law.piece, float(law.at[2])
    if d == piece.far:
        return _params(law, piece.before)
    gamma = piece.stop - d * piece.wide
    own = (piece.stop - gamma) / piece.wide
    if gamma > piece.before and abs(own - d) <= 1e-9 * d:
        return _params(law, gamma)
    found = []
    for each in (gamma, *np.nextafter(gamma, [-np.inf, np.inf]), piece.stop):
        if not piece.before <= each < piece.points.first:
            continue
        far = each == piece.before
        number = piece.number - far
        own = 0.0 if far else (piece.stop - each) / piece.wide
        one = _moved(pieces, law, number, own)
        if one is not None:
            one = _polished(pieces, one, held=True)
            if not one.side:
                found.append((one.squares, _params(one, float(each))))
    return (
        min(found, key=lambda one: one[0])[1] if found else _params(law, gamma)
    )


def _law_of(
    points: Places, pieces: "list[_Piece]", params: Any
) -> "_Law | None":
    """A member by its offset, ``alpha`` and ``beta``."""
    gamma, alpha, beta = (float(each) for each in params)
    if not (gamma < points.first and alpha > 0 and beta > 0):
        return None
    number = int(np.searchsorted(points.stops, gamma))
    piece = next(one for one in pieces if one.number == number)
    d = (piece.stop - gamma) / piece.wide
    v, start = piece.v, piece.since_k
    with np.errstate(all="ignore"):
        log = beta * np.log((v - gamma) / alpha)
        if start > gamma:
            way = beta * np.log1p((v - start) / (start - gamma))
            log += np.log(-np.expm1(-way))
        h = float(np.exp(log))
    if not 0 < h < np.inf:
        return None
    return _at(pieces, number, h, beta * float(piece.s(d)), d)


def look(
    points: Places,
    params: Any = None,
    most: float = IN_A_FIT,
    alone: bool = False,
) -> "Look | None":
    """The least sum of squares of the Weibulls with an offset, from some laws
    all over the box and the one at ``params`` (the offset first) if there is
    one, or from that ``alone``; ``None`` where none was met. With no work
    allowed it is the lowest that was met."""
    pieces = _pieces(points)
    # (a fit that another makes on its way is searched for beside this)
    starts = _starts(points, pieces, _FEW if most > 0 else 4)
    if params is not None:
        own = _law_of(points, pieces, params)
        starts = starts * (not alone or own is None)
        starts += [own] if own is not None else []
    best = _lowest_met(points, pieces, starts)
    if best is None:
        return None
    work, looked = 0.0, alone
    for _ in range(20):
        value, side = best.squares, best.side
        own_ = None if side else _in_numbers(pieces, best)
        open_ = Look(None, value, own_, None, side)
        if own_ is not None and not (
            np.all(np.isfinite(own_)) and np.all(own_[1:] > 0)
        ):
            # (a member that no numbers are near enough to: next to a law that
            # a shape of 0 leads to it can have the very chances of that law)
            level = most > 0 and _if_level(pieces) < _above(value)
            return open_._replace(params=None, tied=level)
        if most <= 0:
            return open_
        cover = _Cover(points, value, bool(side))
        tied = LEVEL in side or _is_tied(points, pieces, best, cover.above)
        covered = not tied and cover.holds(most - work)
        work += cover.work
        if (tied or cover.tied) and not looked:
            # (a simpler law is as near as the best that was met, which can be
            # for want of a better one: then it is looked for from more laws)
            looked = True
            more = _starts(points, pieces, _MORE)
            found = _lowest_met(points, pieces, more)
            if found is not None and found.squares < value:
                best = found
                continue
        if tied:
            return open_._replace(tied=True)
        if covered:
            short_by = _SHORT * value + _NOTHING
            if not abs(squares_of_law(points, best) - value) <= short_by:
                return open_._replace(unsure=True)
            return Look(not side, value, own_, short_by, side)
        if cover.lower is None:
            return open_._replace(tied=cover.tied)
        law = _Law(np.inf, *cover.lower)
        law_ = _moved(pieces, law, law.piece.number, float(law.at[2]))
        found = None if law_ is None else _lowest_met(points, pieces, [law_])
        if found is None or not found.squares < value:
            return open_
        best = found
    return open_


def _by_pivots(points: Places, params: Any, most: float) -> "Look | None":
    """:func:`look`, with half the work kept for another pivot, where there is
    another one: the cells of one can be many times as many as those of the
    other."""
    k = points.other
    if k == points.k or most <= 0:
        return look(points, params, most)
    found = look(points, params, 0.5 * most)
    if found is None or found.exists is not None or found.tied:
        return found
    best = found.params
    params = params if best is None else best
    other = points._replace(k=k)
    again = look(other, params, 0.5 * most, alone=best is not None)
    if again is None or (
        again.exists is None and found.squares < again.squares
    ):
        return found
    return again


#: What the members come nearer to, by the sides that it is on but for the
#: one at the first age by which a unit is known to have failed
_LAWS = {
    "": "",
    FAR: _without_windows(FAR, 0.0),
    FLAT: (
        "beta falls to 0 and the hazard falls as one over the age from gamma"
    ),
    WIDE: (
        "alpha rises without bound and the chance of failure, given a window "
        "(tl to tr), rises as a power of the age from gamma"
    ),
    f"{FAR}, {WIDE}": (
        "gamma falls without bound and the chance of failure, given a window "
        "(tl to tr), rises as an exponential of the age"
    ),
    f"{WIDE}, {FLAT}": (
        "beta falls to 0 and the chance of failure, given a window (tl to "
        "tr), rises as the log of the age from gamma"
    ),
}


def towards(side: str, first: float) -> str:
    """What the best Weibulls with an offset below ``first`` come ever nearer
    to, where the best law is at a ``side``, as the end of a sentence.

    Examples
    --------
    >>> from surpyval.univariate.parametric.fitters import (
    ...     offset_squares_windows as offsets,
    ... )
    >>> offsets.towards("far", 3.0)
    'gamma falls without bound and it is a Gumbel'
    >>> offsets.towards("flat", 3.0)
    'beta falls to 0 and the hazard falls as one over the age from gamma'
    """
    near, *others = side.split(", ") if side.startswith(NEAR) else ("", side)
    law = _LAWS.get(", ".join(others), "")
    if not law and not near:
        return "its parameters run to their limits"
    at_E = _without_windows(NEAR, first) if near else ""
    return ", and ".join(part for part in (at_E, law) if part)


def best_offset(
    dist: Any,
    seen: Seen,
    first: float,
    params: Any = None,
    most: float = IN_A_FIT,
) -> "Look | None":
    """The best least-squares fit of ``dist`` with an offset below ``first``
    to the points ``seen`` through windows, from ``params`` (the offset first)
    if there are any; ``None`` for a family that this is not known for.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters.offset_squares_windows import (  # noqa: E501
    ...     best_offset,
    ... )
    >>> from surpyval.univariate.parametric.fitters.squares_in_a_window import (  # noqa: E501
    ...     Seen,
    ... )
    >>> x = np.array([3.0, 5.0, 6.0, 8.0, 9.0, 13.0])
    >>> p = np.array([0.15, 0.31, 0.46, 0.62, 0.77, 0.9])
    >>> start, end = np.full(6, 2.0), np.full(6, np.inf)
    >>> found = best_offset(sp.Weibull, Seen(x, p, start, end), 3.0)
    >>> found.exists, found.params.round(3)
    (True, array([-4.415, 10.807,  2.193]))

    The squares here fall for as long as the offset does, towards a Gumbel:

    >>> p = np.array([0.15, 0.2, 0.25, 0.35, 0.45, 0.95])
    >>> found = best_offset(sp.Weibull, Seen(x, p, start, end), 3.0)
    >>> found.exists, found.side
    (False, 'far')
    """
    if not is_taken(dist):
        return None
    points = places(seen, first)
    if points is None:
        return None
    with np.errstate(all="ignore"):
        # (ends of cells at which a hazard is 0 or infinite)
        found = _by_pivots(points, params, most)
    if found is None:
        return None
    if params is not None and found.short_by is not None:
        # (the fit in hand cannot be lower than what is below them all)
        least = found.squares - found.short_by
        if squares_of(seen, params) < least:
            found = _unsure(found)
    if found.params is None:
        return found
    # The offset that is best can be nearer to an age than a number can tell:
    # what is said is of the one that is given back
    squares = squares_at(dist, seen, found.params)
    if found.short_by is not None:
        short_by, again = found.short_by, squares_of(seen, found.params)
        if not abs(again - squares) <= _SHORT * again + _NOTHING:
            found = _unsure(found)
        else:
            above = max(squares - found.squares, 0.0)
            found = found._replace(short_by=short_by + above)
    return found._replace(squares=squares)


def _unsure(found: Look) -> Look:
    """What was found, with nothing said of it."""
    return found._replace(exists=None, short_by=None, unsure=True)


def squares_at(dist: Any, seen: Seen, params: Any) -> float:
    """The sum of squares of the member at ``params``, the offset first.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters.offset_squares_windows import (  # noqa: E501
    ...     squares_at,
    ... )
    >>> from surpyval.univariate.parametric.fitters.squares_in_a_window import (  # noqa: E501
    ...     Seen,
    ... )
    >>> seen = Seen(*(np.array([v]) for v in (3.0, 0.5, 2.0, np.inf)))
    >>> round(squares_at(sp.Weibull, seen, [1.0, 1.0, 1.0]), 6)
    0.017467
    """
    gamma, *own = (float(each) for each in params)
    given = np.asarray(chance(dist, seen, tuple(own), gamma), dtype=float)
    return float(np.sum((given - seen.p) ** 2))
