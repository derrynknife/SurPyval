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
    _way,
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

#: The sides of the box that are not those of the fit without windows: the
#: scale rises without bound; the shape falls to 0, with the start of the
#: pivot ahead of the offset, or passed
WIDE, FLAT, LEVEL = "wide", "flat", "level"


# -- the cover ----------------------------------------------------------------


class _Cover:
    """The box of the laws in cells, and what is left of them."""

    def __init__(self, points: Places, squares: float, side: bool) -> None:
        self.points, self.squares, self.side = points, squares, side
        self.goal = squares - _SHORT * squares - _NOTHING
        self.above = squares + _ABOVE * squares + _APART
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
                [a, b, 0.0, c, piece.low, piece.high]
                for a, b in zip(h[:-1], h[1:])
            ]
            self.left.append([np.array(whole)] if piece.low < 1.0 else [])
        size = points.u.size + (_ENDED - 1) * int(np.sum(points.ended))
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
        h0, h1, c0, c1, s0, s1 = cells.T
        slow, passed = piece.kind == SLOW, piece.kind == PASSED
        if self.side:
            only = (h1 == 0) | (s1 == 0) | (s0 == 1)
            only |= (slow & (c0 == 1)) | (passed & (c1 == 0))
            return np.where(only, self.goal, self.above)
        none = (slow & (c1 == 1)) | (passed & (c0 == 0))
        last = s1 == 1
        if self.points.lifted and passed:
            # (a law before it is better)
            last &= ~(c1 < 1)
        limits = (h0 == 0) | np.isinf(h1) | none | (s0 == 0) | last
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
        h0, h1, c0, c1, s0, s1 = cells.T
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
            s0 == piece.low,
        )
        high_side = no, (piece.kind == SLOW) & (c1 == 1), s1 == piece.high
        for k in range(3):
            a, b = cells[:, 2 * k], cells[:, 2 * k + 1]
            for up, side, to in (
                (slopes[0][:, k] > 0, low_side[k], a),
                (slopes[1][:, k] < 0, high_side[k], b),
            ):
                one = up & (b > a) & fine & ~gone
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
        s = face[:, 4]
        if piece.low < piece.high and np.all(s == face[:, 5]):
            if s[0] == piece.high:
                j = _next(self.pieces, j)
                if self.pieces[j].kind == PASSED and piece.kind != PASSED:
                    face = face.copy()
                    c = face[:, 2:4]
                    if piece.kind == FAST:
                        face[:, 2:4] = c + s[:, None]
                    else:
                        face[:, 2:4] = ((1.0 - c) * s[:, None])[:, ::-1]
        self.left[j].append(face)


def _pieces(points: Places) -> "list[_Piece]":
    cuts = [0.0, *points.cuts, 1.0, 1.0]
    out = []
    for low, high in zip(cuts[:-1], cuts[1:]):
        if _Piece(points, low, high, PASSED).k_passed:
            out.append(_Piece(points, low, high, PASSED))
        else:
            out.append(_Piece(points, low, high, FAST))
            out.append(_Piece(points, low, high, SLOW))
    return out


def _next(pieces: "list[_Piece]", j: int) -> int:
    """The piece that begins where this one ends, by the same number or by
    ``lambda``."""
    here = pieces[j]
    for k in range(j + 1, len(pieces)):
        if pieces[k].low == here.high and pieces[k].kind in (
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
    wide = cells[:, 1::2] > cells[:, 0::2]
    k = np.argmax(np.where(wide, costs, -1.0), axis=1)
    return np.concatenate(_cut(cells, k))


def _cut(cells: _Array, k: npt.NDArray) -> "tuple[_Array, _Array]":
    """The halves of the cells across their sides ``k``."""
    i = np.arange(len(cells))
    a, b = cells[i, 2 * k], cells[i, 2 * k + 1]
    with np.errstate(invalid="ignore"):
        middle = np.where(np.isinf(b), np.maximum(2.0 * a, 1.0), 0.5 * (a + b))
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
        for half in _cut(cells, np.full(len(cells), j)):
            least = np.minimum(_Chances(piece, half).least, here + far)
            out[:, j] += np.maximum(least - here, 0.0)
    little = np.max(out, axis=1) < 0.05 * far
    if np.any(little):
        out[little] = _spread(piece, cells[little])
    return out


def _spread(piece: _Piece, cells: _Array) -> _Array:
    """How much the chances change along each side, through the middle."""
    low, high = cells[:, 0::2], np.minimum(cells[:, 1::2], 1e6)
    middle = 0.5 * (low + high)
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
    """The sum of squares of laws, a row of ``h``, ``c`` and ``s`` each."""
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
    at = [middle]
    none = (1, 1.0 if piece.kind == SLOW else 0.0)
    for j, side in ((0, 0.0), (2, piece.low), (2, piece.high), none):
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
        lam *= 2.0
        if lam > 1e9:
            return None
    if np.isfinite(high):
        return [low, float(high)], lam
    return [low, max(1.0, 2.0 * low), np.inf], lam


def _if_level(pieces: "list[_Piece]") -> float:
    """The least sum of squares of the laws that a shape falling to 0 leads to
    where the offset has passed the start of the pivot's window: the units
    fail at the offset or never, and an age that the offset is at can have any
    chance up to that of those after it."""
    lowest = np.inf
    for piece in pieces:
        if piece.kind != PASSED or piece.low == piece.high:
            continue
        # (a few times over a shorter stretch of the chance)
        low, high = 0.0, 1.0
        for _ in range(4):
            p = np.linspace(low, high, 65)
            cells = np.zeros((p.size, 6))
            cells[:, 0:2] = -np.log1p(-p)[:, None]
            cells[:, 4:6] = piece.high
            least = _Chances(piece, cells).least
            j = int(np.nanargmin(least))
            low, high = p[max(j - 1, 0)], p[min(j + 1, p.size - 1)]
        lowest = min(lowest, float(least[j]))
    return lowest


def _if_steep(points: Places, lam: float) -> float:
    order = np.argsort(-points.u, kind="stable")
    u, since, till, ended, p, n = (
        v[order]
        for v in (
            points.u,
            points.since,
            points.till,
            points.ended,
            points.p,
            points.n,
        )
    )
    with np.errstate(all="ignore"):
        more = np.where(ended, np.exp(lam * (u - till)), np.inf)
        begun = -np.expm1(-lam * (since - u))

    def most(H: _Array, at: Any) -> _Array:
        plain = -np.expm1(-H)
        given = _given(H, more[at], 1.0 / more[at])
        # (with an endless hazard to the end it is as without one)
        return np.where(ended[at] & ~np.isnan(given), given, plain)

    lowest = np.inf
    for m in range(u.size + 1):
        before, after = slice(0, m), slice(m, None)
        half = 0.5 * lam * (u[m - 1] - u[m]) if 0 < m < u.size else 0.0
        for a, b in ((half, 0.0), (0.0, half)):
            value = 0.0
            with np.errstate(over="ignore"):
                if m:
                    H = np.exp(-lam * (u[before] - u[m - 1]) - a)
                    off = np.maximum(p[before] - most(H, before), 0.0)
                    value += float(n[before] @ off**2)
                if m < u.size:
                    H = np.exp(np.minimum(lam * (u[m] - u[after]) + b, 700.0))
                    F = -np.expm1(-H * begun[after])
                    off = np.maximum(F - p[after], 0.0)
                    value += float(n[after] @ off**2)
            lowest = min(lowest, value)
    return points.rest + lowest


# -- the lowest law met -------------------------------------------------------


class _Law(NamedTuple):
    """One law of a piece: its squares, and its ``h``, ``c`` and ``s``."""

    squares: float
    piece: _Piece
    at: _Array

    @property
    def lam(self) -> float:
        return _lambda_of(self.piece.kind, self.at[1], self.at[2])

    @property
    def side(self) -> str:
        """The sides of the box that it is on, if any."""
        h, _, s = self.at
        on = [
            (s == 0, FAR),
            (s == 1, NEAR),
            (h == 0, WIDE),
            (self.lam == 0, LEVEL if self.piece.kind == PASSED else FLAT),
        ]
        return ", ".join(name for is_on, name in on if is_on)


def _lambda_of(kind: str, c: float, s: float) -> float:
    return float(c + s if kind == FAST else s * (1 - c) if kind == SLOW else c)


def _moved(pieces: "list[_Piece]", law: _Law, s: float) -> "_Law | None":
    """The law with the same ``h`` and ``lambda`` at another ``s``."""
    lam = law.lam
    for piece in pieces:
        if not piece.low <= s <= piece.high:
            continue
        if piece.kind == PASSED:
            c = lam
        elif (lam >= s) == (piece.kind == FAST):
            c = lam - s if lam >= s else 1.0 - lam / s
        else:
            continue
        at = np.array([law.at[0], c, s])
        return _Law(float(_squares(piece, at[None])[0]), piece, at)
    return None


def _bends_at(piece: _Piece, at: _Array) -> "tuple[_Array, _Array]":
    """The slopes and the second derivatives of the sum at a law."""
    found = _Bends(piece, _Chances(piece, np.repeat(at[None], 2, axis=1)))
    slopes, bends = found.sums()
    return 0.5 * (slopes[0] + slopes[1])[0], 0.5 * (bends[0] + bends[1])[0]


def _other_shapes(pieces: "list[_Piece]", law: _Law) -> "_Law | None":
    """A law with a shape of 1 by the coordinates of those on its other
    side."""
    kind = {FAST: SLOW, SLOW: FAST}.get(law.piece.kind)
    if kind is None or law.at[1] > 0 or law.at[2] == 0:
        return None
    for piece in pieces:
        if piece.kind == kind and piece.low == law.piece.low:
            return law._replace(piece=piece)
    return None


def _polished(pieces: "list[_Piece]", law: _Law, held: bool = False) -> _Law:
    """The lowest that damped Newton steps in the piece of ``law`` come to,
    with its ``s`` ``held`` or not."""
    damp, turned = 1e-6, False
    for _ in range(80):
        value, piece, at = law
        slope, bend = _bends_at(piece, at)
        high = np.array([np.inf, 1.0, _before(piece.high)])
        if piece.kind != SLOW:
            high[1] = np.inf
        low = np.array([0.0, 0.0, piece.low])
        free = np.isfinite(slope) & np.isfinite(np.diag(bend))
        free &= ~((at <= low) & (slope >= 0)) & ~((at >= high) & (slope <= 0))
        free[2] &= not held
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
            new = np.clip(at + step, low, high)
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


def _before(high: float) -> float:
    """The last ``s`` of a piece for a step: a little before an offset that
    is a start or an age, where the sum has a corner."""
    return high * (1.0 - 1e-9) if high < 1.0 else 1.0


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
        if piece.low == piece.high:
            continue
        s = piece.low + parts * (piece.high - piece.low)
        grid = np.meshgrid(s, h, shapes[piece.kind], indexing="ij")
        at = np.column_stack([grid[j].ravel() for j in (1, 2, 0)])
        values = _squares(piece, at)
        index: Any = np.arange(len(at)).reshape(s.size, h.size, -1)
        if most > _FEW:
            index = np.swapaxes(index, 1, 2).reshape(-1, h.size)
        else:
            index = index.reshape(s.size, -1)
        lowest = np.argmin(values[index], axis=1)
        each = index[np.arange(len(index)), lowest]
        out += [_Law(float(values[j]), piece, at[j]) for j in each]
    return sorted(out, key=_by_squares)[:most]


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
    for s in [*points.cuts, 0.0, 1.0]:
        law = _moved(pieces, best, float(s))
        if law is None or not np.isfinite(law.squares):
            continue
        law = _polished(pieces, law, held=True)
        found.append(law)
        if 0 < law.lam < s:
            found += _a_little_before(pieces, law)
    return min(found, key=_by_squares)


def _a_little_before(pieces: "list[_Piece]", law: _Law) -> "list[_Law]":
    """The best of some laws like ``law`` with an offset before its own, which
    is a start or an age. With a shape below 1 the sum can be lower at any
    distance before that."""
    s = law.at[2]
    near = [
        _moved(pieces, law, s * (1.0 - part))
        for part in 10.0 ** np.arange(-15, -1.5, 0.5)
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
    for s in (0.5,) if best.side else (0.0, 1.0):
        if s == 1 and points.lifted and best.lam < 1:
            # (a member is better than that one: Theorem 48, 4)
            continue
        law = _moved(pieces, best, s)
        if law is None or not np.isfinite(law.squares):
            continue
        law = _polished(pieces, law, held=True)
        if bool(law.side) != bool(best.side) and law.squares < above:
            return True
    return False


def _params(points: Places, law: _Law) -> _Array:
    """The offset, ``alpha`` and ``beta`` of a member."""
    (h, _, s), v = law.at, points.u[points.k]
    lam = law.lam
    gamma, beta = points.first - points.wide * (1.0 - s) / s, lam / s
    # (so near to an age or a start that rounding would take it to the other
    # side)
    come = points.comes <= s
    gamma = max([gamma, *points.stops[come]])
    ahead = min([points.first, *points.stops[~come]])
    gamma = min(gamma, float(np.nextafter(ahead, -np.inf)))
    begun = 0.0
    if not law.piece.k_passed:
        way = _way(points.since[points.k], v, np.array(s))
        begun = float(_log_begun(np.array(lam), way))
    rise = points.wide * (1.0 - s * v) / s
    with np.errstate(all="ignore"):
        return np.array(
            [gamma, rise * np.exp((begun - np.log(h)) / beta), beta]
        )


def _law_of(
    points: Places, pieces: "list[_Piece]", params: Any
) -> "_Law | None":
    """A member by its offset, ``alpha`` and ``beta``."""
    gamma, alpha, beta = (float(each) for each in params)
    if not (gamma < points.first and alpha > 0 and beta > 0):
        return None
    s = points.wide / (points.wide + (points.first - gamma))
    come = points.stops <= gamma
    s = max([s, *points.comes[come]])
    s = min([s, *np.nextafter([*points.comes[~come], 1.0], 0.0)])
    k = points.k
    x = points.last - points.u[k] * points.wide
    a = points.last - points.since[k] * points.wide
    with np.errstate(all="ignore"):
        h = ((x - gamma) / alpha) ** beta
        h -= (max(a - gamma, 0.0) / alpha) ** beta
    if not 0 < h < np.inf:
        return None
    whole = _Piece(points, 0.0, 1.0, PASSED)
    return _moved(pieces, _Law(np.inf, whole, np.array([h, beta * s, s])), s)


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
        own_ = None if side else _params(points, best)
        open_ = Look(None, value, own_, None, side)
        if own_ is not None and not (
            np.all(np.isfinite(own_)) and np.all(own_[1:] > 0)
        ):
            # (a member that no numbers are near enough to)
            return open_._replace(params=None)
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
            return Look(not side, value, own_, short_by, side)
        if cover.lower is None:
            return open_._replace(tied=cover.tied)
        piece, at = cover.lower
        law = _Law(float(_squares(piece, at[None])[0]), piece, at)
        found = _lowest_met(points, pieces, [law])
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
    if found is None or found.params is None:
        return found
    # The offset that is best can be nearer to an age than a number can tell:
    # what is said is of the one that is given back
    squares = squares_at(dist, seen, found.params)
    if found.short_by is not None:
        above = max(squares - found.squares, 0.0)
        found = found._replace(short_by=found.short_by + above)
    return found._replace(squares=squares)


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
