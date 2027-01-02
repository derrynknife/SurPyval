"""The furthest values over the whole of a Weibull's likelihood region, every
piece of it, on any rows in any windows: for a cut ``c`` the region is ``{theta
: 2 (l(fit) - l(theta)) <= c}``. Internal: no bound that a user asks for comes
from here. The theorems are in ``docs/proofs/truncated_bounds.rst``, "The
whole region".

At each shape ``b`` the log-likelihood is concave in ``e^phi``, so the members
with that shape are one interval of ``phi``. The shapes are cut into cells. On
some of them it is shown that no member is there (Theorem 6, ``Whole._none``),
and the others are taken to have some. Then what is bounded is held at a value
past the furthest that was found, and on each of those others the line is shown
to be outside the region, on its far side: so all members are on the near one
(Theorem 7, ``Whole._past``).

**From the safe side.** ``outer`` holds whatever was missed, as a shape at
which nothing was shown is taken to have members; where the last step fails it
is the end of what the quantity can be. ``inner`` is the value of a member. The
true end is between the two.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq, minimize_scalar

from surpyval.univariate.parametric.fitters import _truncated_bounds as one
from surpyval.univariate.parametric.fitters import _truncated_floor as shown
from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.utils.enclosures import Iv, iv_log

Array = npt.NDArray

#: The shapes looked at, over the estimate's and as its multiples
_SHAPES = np.geomspace(1e-5, 1e3, 400)
#: Shapes in each piece at which its two sides are found
_ACROSS = 60
#: How far past the furthest member the line is first held, over its distance
#: from the estimate, and how much further each time that it is not shown
_PAST, _MORE, _TRIES = 1e-7, 30.0, 5
#: The most cells of shapes for the pieces, and for a line
_CELLS, _LINE_CELLS = 1_500, 3_000


class End(NamedTuple):
    """An end over the whole region: no member is past ``outer``, which was
    shown, and ``inner`` is the value of a member, which was shown too:
    the true end is between them. ``inner`` is ``nan`` where none was shown.
    Where both are the end of what the quantity can be, members were seen to go
    on to there, and that they do was not shown."""

    outer: float
    inner: float


class Ends(NamedTuple):
    low: End
    high: End


class Piece(NamedTuple):
    """Shapes between which members may be, and outside which, up to the next
    piece, none are. ``member`` is whether one was found."""

    low: float
    high: float
    member: bool


def _top(x: Iv) -> float:
    return float(np.max(x.hi))


class Whole:
    """The region of ``data`` about the fit ``(alpha, beta)`` at a ``cut``."""

    def __init__(
        self, data: shown.Data, alpha: float, beta: float, cut: float
    ) -> None:
        self.data = data
        self.own = one.TruncatedBounds(data, alpha, beta)
        self.region = one._Region(self.own, cut)
        self.look = self.own.look
        self.level, self.low = self.region.level, self.region.low
        self.units = float(np.sum(data.rows.n))
        self.shape = one._shape(data)
        self.left = _CELLS
        #: The units with an entry, where no other counts at small shapes
        self.late = shown.entered_late(data)
        self.pieces: list[Piece] = []
        self.sides: list[tuple[Array, Array, Array]] = []
        with np.errstate(all="ignore"):
            self._cut_up()

    # -- at one shape --------------------------------------------------------
    def best(self, b: float, near: float | None = None) -> tuple[float, float]:
        """The best ``phi`` at a shape, and the log-likelihood there."""
        phi = self.own.phi if near is None else near
        try:
            found = self.region.best(self.shape, b, phi)
        except one._Left:
            return phi, np.nan
        return found.x, found.value

    def over(self, b: float, phi: float) -> float:
        return self.look.at(b, phi).value - self.level

    def side(self, b: float, way: float) -> float:
        """Where the members of a shape end on one side; ``nan`` where there
        is none, infinite where they do not end."""
        phi, value = self.best(b)
        if not value > self.level:
            return np.nan
        step, inside = 0.1, phi
        for _ in range(40):
            there = phi + way * step
            if not self.over(b, there) > 0:
                return float(
                    brentq(
                        lambda v: self.over(b, v), inside, there, xtol=1e-13
                    )
                )
            inside, step = there, 2.0 * step
            if step > 200.0:
                break
        return way * np.inf

    # -- the shapes that have members ----------------------------------------
    def _none(self, lo: float, hi: float) -> bool:
        """Whether no member has a shape from ``lo`` to ``hi`` (Theorem 6)."""
        b = 0.5 * (lo + hi)
        phi, value = self.best(b)
        room = self.level - value
        if not room > 0:
            return False
        h = 1e-3 * b
        ends = [self.best(v, phi)[0] for v in (b - h, b + h)]
        most = float(np.max(np.abs(self.look.y))) + 2.0 / b
        # (where the best place jumps, or is at no phi, that is no slope)
        way = float(np.clip((ends[1] - ends[0]) / (2.0 * h), -most, most))
        curve = -float(self.look.at(b, phi).second[1, 1])
        size = 1.0 / np.sqrt(max(curve, 1e-12))
        d = float(min(0.5, 0.5 * size, 0.4 * size * np.sqrt(room)))
        if self._none_by_pareto(lo, hi, phi + float(np.log(b)), d):
            return True
        cell = Iv(np.array([[lo]]), np.array([[hi]]))

        def line(off: float) -> tuple[float, Iv]:
            """The most on a line beside the best places, and its lift."""
            at = shown.Line(self.data, 0.0, 0.0, 1.0, phi - way * b + off, way)
            x = Iv(np.array([[b]]))
            wide = np.array([max(hi - b, b - lo) * (1 + 1e-15)])
            top = shown.top_of(
                at.value(x).hi, at.slope(x).size, wide, at.bend(cell)
            )
            return float(top[0]), at.lift_over(cell)

        # One line alone, as far above the best place as leaves half the room
        # (it serves where the best is at a phi of minus infinity, or all but)
        alone, off = 0.0, 0.01
        while off < 100.0:
            if not -self.look.at(b, phi + off).slope[1] < 0.4 * room:
                break
            alone, off = off, 1.5 * off
        if alone:
            high, falls = line(alone)
            if falls.hi[0] <= 0 and high - float(falls.lo[0]) < self.low:
                return True
        high, falls = line(d)
        if not falls.hi[0] <= 0:
            return False
        lost = -float(falls.lo[0])
        if high + lost < self.low:
            return True
        low, rises = line(-d)
        if not rises.lo[0] >= 0:
            return False
        # (the two are this far apart, with what their places are rounded by)
        wide = 2.0 * d + 1e-13 * (1.0 + abs(phi) + abs(way * b))
        part = float(np.expm1(wide)) * (1 + 1e-14)
        return bool(
            min(
                high + lost * part * (1 + 1e-14),
                low + float(rises.hi[0]) * part * (1 + 1e-14),
            )
            < self.low - 1e-15 * abs(self.low)
        )

    def _none_by_pareto(
        self, lo: float, hi: float, nu: float, d: float
    ) -> bool:
        """The same along ``phi = nu - log b``, for small shapes: each ``H`` is
        large there, and next to that of the entry."""
        if self.late is None or not hi * np.max(np.abs(self.look.y)) < 0.5:
            return False
        high, falls = shown.to_pareto(self.late, nu + d, hi, lo)
        if not falls.hi[0] <= 0:
            return False
        rises = shown.to_pareto(self.late, nu - d, hi, lo)[1]
        part = float(np.expm1(2.0 * d + 1e-12 * (1.0 + abs(nu))))
        part = part * (1 + 1e-14) if rises.lo[0] >= 0 else 1.0
        return _top(high - float(falls.lo[0]) * part) < self.low

    def _none_above(self, b: float) -> bool:
        """Whether none has this shape or a greater one (Theorem 6)."""
        d, rows = self.data, self.data.rows
        says = (rows.a >= 0) & (rows.a != rows.l)
        if not says.any():
            return False
        last = int(np.max(rows.a[says]))
        here = says & (rows.a == last)
        entry = rows.l[here]
        apart = np.where(
            entry >= 0, (d.y[last] - d.y[np.maximum(entry, 0)]).lo, np.inf
        )
        held = np.sum(rows.n[here] * -np.expm1(-b * apart)) * (1 - 1e-12)
        if not held > 0:
            return False
        for v in np.log(self.units / held) + np.array([0.1, 1.0]):
            line = shown.Line(d, last, 0.0, 1.0, float(v), 0.0)
            # (no H here grows with the shape: each age is at or before it)
            u = (d.y - d.y[last]).hi[rows.a[says]]
            H = np.exp(v + b * np.minimum(u, 0.0))
            lost = np.sum(rows.n[rows.r >= 0]) + np.sum(rows.n[says] * H)
            lost = float(lost) * (1 + 1e-12)
            value = _top(line.value(Iv(np.array([[b]]))))
            if value + lost < self.low and shown._falls_on(line, b):
                return True
        return False

    def _none_below(self, b: float) -> bool:
        """Whether none has this shape or a lower one (Theorem 6)."""
        d, rows = self.data, self.data.rows
        zero = Iv(np.array([[0.0]]), np.array([[b]]))
        start = (rows.l < 0) & (rows.a >= 0)
        if start.any():
            # (units seen from the start, whose H is e^phi or so there)
            for v in (0.0, 1.0, 2.0, 4.0, np.log(self.units) + 3.0):
                line = shown.Line(d, 0.0, 0.0, 1.0, float(v), 0.0)
                lift = line.lift(zero)
                if not (lift.hi[0] <= 0 and d.of_log >= 0):
                    continue
                top = line.value(zero, log=False)
                top = top + d.of_log * iv_log(Iv(np.array([b])))
                if _top(top - lift.lo[0]) < self.low:
                    return True
            return False
        late = self.late
        if late is None:
            return False
        nu = self.best(b)[0] + float(np.log(b))
        for off in (0.003, 0.03, 0.3):
            high, falls = shown.to_pareto(late, nu + off, b)
            low, rises = shown.to_pareto(late, nu - off, b)
            if not falls.hi[0] <= 0:
                continue
            lost = -float(falls.lo[0])
            part = float(np.expm1(2.0 * off)) * (1 + 1e-9)
            part = part if rises.lo[0] >= 0 else 1.0
            if _top(high + lost * part) < self.low:
                return True
        return False

    def _profile(self, b: Array) -> Array:
        """How far the best of each shape is above the level."""
        out, phi = np.empty(len(b)), self.own.phi
        middle = int(np.searchsorted(b, self.own.b))
        for order in (range(middle, len(b)), range(middle - 1, -1, -1)):
            phi = self.own.phi
            for k in order:
                phi, value = self.best(float(b[k]), phi)
                out[k] = value - self.level
        return np.where(np.isnan(out), -np.inf, out)

    def _cut_up(self) -> None:
        """The pieces, by the shapes."""
        b = np.unique(np.append(self.own.b * _SHAPES, self.own.b))
        seen = self._profile(b) > 0
        # (the runs of shapes with members, to where the best is the level)
        edges: list[list[float]] = []
        for k in np.flatnonzero(seen):
            if k and seen[k - 1]:
                continue
            m = k
            while m + 1 < len(b) and seen[m + 1]:
                m += 1
            low = self._root(b[k - 1], b[k]) if k else 0.0
            high = self._root(b[m + 1], b[m]) if m + 1 < len(b) else np.inf
            edges.append([low, high])
        found = [e.copy() for e in edges]
        # Between them, and past them, none is shown to be
        maybe: list[list[float]] = []
        first, last = edges[0][0], edges[-1][1]
        if first > 0:
            at = next(
                (
                    v
                    for v in first * 0.5 ** np.arange(1.0, 40.0)
                    if self._none_below(float(v))
                ),
                None,
            )
            if at is None:
                maybe.append([0.0, first])
            else:
                maybe += self._gap(float(at), first, 0.0, first)
        for (_, low), (high, _) in zip(edges[:-1], edges[1:]):
            maybe += self._gap(low, high, low, high)
        if last < np.inf:
            at = next(
                (
                    v
                    for v in last * 1.3 ** np.arange(1.0, 40.0)
                    if self._none_above(float(v))
                ),
                None,
            )
            if at is None:
                maybe.append([last, np.inf])
            else:
                maybe += self._gap(last, float(at), last, np.inf)
        whole = sorted(edges + maybe)
        joined = [whole[0]]
        for low, high in whole[1:]:
            if low <= joined[-1][1]:
                joined[-1][1] = max(joined[-1][1], high)
            else:
                joined.append([low, high])
        for low, high in joined:
            inside = [e for e in found if low <= e[0] and e[1] <= high]
            self.pieces.append(Piece(low, high, bool(inside)))
        self.found = [(e[0], e[1]) for e in found]

    def _root(self, out: float, inside: float) -> float:
        return float(
            brentq(
                lambda v: self.best(v)[1] - self.level,
                out,
                inside,
                xtol=1e-14 * inside,
            )
        )

    def _gap(
        self, lo: float, hi: float, first: float, last: float
    ) -> list[list[float]]:
        """The shapes between ``lo`` and ``hi`` that are left in doubt.
        ``first`` and ``last`` are those next to which members are."""
        out: list[list[float]] = []
        near = []
        for end, way in ((first, 1.0), (last, -1.0)):
            if end in (lo, hi):
                # (the roots themselves are only known to some digits)
                off = end + way * _PAST * max(
                    abs(end - self.own.b), 1e-3 * self.own.b
                )
                out.append(sorted([end, off]))
                lo, hi = (off, hi) if way > 0 else (lo, off)
                near.append(way)
        if not lo < hi:
            return [[min(lo, hi), max(lo, hi)]]
        # Cells that grow away from an end with members next to it
        marks = [lo, hi]
        for way in near:
            base, step = (lo if way > 0 else hi), 1e-5 * (lo + hi)
            at = base + way * step
            while lo < at < hi:
                marks.append(at)
                step *= 1.6
                at = base + way * step
                if step > 0.2 * (lo + hi):
                    break
        for v in np.geomspace(lo, hi, 2 + int(np.log(hi / lo) / 0.15)):
            marks.append(float(v))
        edges = np.unique(np.clip(marks, lo, hi))
        cells = [(float(a), float(b)) for a, b in zip(edges, edges[1:])]
        while cells:
            low, high = cells.pop()
            self.left -= 1
            if self.left > 0 and self._none(low, high):
                continue
            middle = 0.5 * (low + high)
            small = high - low < 1e-9 * high or not low < middle < high
            if self.left <= 0 or small or self.best(middle)[1] > self.level:
                out.append([low, high])
                continue
            cells += [(low, middle), (middle, high)]
        return out

    # -- the furthest values --------------------------------------------------
    def _edge(self) -> list[tuple[Array, Array, Array]]:
        """For each run of shapes with members: some of them, and where the
        members of each end below and above."""
        if not self.sides:
            for low, high in self.found:
                low = low if low > 0 else 1e-5 * self.own.b
                high = high if high < np.inf else 1e3 * self.own.b
                s = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, _ACROSS + 2))
                b = low + (high - low) * s[1:-1]
                if high > 20 * low:
                    b = np.unique(
                        np.append(b, np.geomspace(low, high, _ACROSS)[1:-1])
                    )
                both = np.array(
                    [[self.side(float(v), w) for v in b] for w in (-1, 1)]
                )
                # (at the two roots the sides are one place, the best)
                tips = np.array([self.best(v)[0] for v in (low, high)])
                b = np.concatenate([[low], b, [high]])
                both = np.column_stack(
                    [np.full(2, tips[0]), both, np.full(2, tips[1])]
                )
                self.sides.append((b, both[0], both[1]))
        return self.sides

    def _reach(
        self, held: Any, hat: float, upward: bool, way: float
    ) -> tuple[float, float]:
        """The furthest ``psi`` of a member that was found, and its shape.
        ``upward``: whether it is at the members' upper ``phi``."""
        side = 1.0 if upward else -1.0

        def value(b: float) -> float:
            phi = self.side(float(b), side)
            if np.isnan(phi):
                return -np.inf
            if np.isinf(phi):
                return np.inf
            return way * held.read(float(b), phi)[0]

        most, where = -np.inf, self.own.b
        for run, (b, low, high) in zip(self.found, self._edge()):
            phi = high if upward else low
            if np.any(np.isinf(phi)):
                return way * np.inf, float(b[int(np.argmax(np.isinf(phi)))])
            psi = np.array([way * held.read(*v)[0] for v in zip(b, phi)])
            psi = np.where(np.isnan(psi), -np.inf, psi)
            k = int(np.argmax(psi))
            if k <= 1 and run[0] == 0 and psi[1] > value(10.0 * b[1]) + 1.0:
                # (it goes on as the shape goes to 0)
                return way * np.inf, float(b[1])
            ends = b[max(k - 1, 0)], b[min(k + 1, len(b) - 1)]
            found = minimize_scalar(
                lambda v: -value(v),
                bounds=ends,
                method="bounded",
                options={"xatol": 1e-9 * b[k]},
            )
            for v, at in ((psi[k], b[k]), (-found.fun, found.x)):
                if v > most:
                    most, where = float(v), float(at)
        return way * most, where

    def _past(self, line: Any, upward: bool) -> bool:
        """Whether every member is on the near side of a line on which ``b`` is
        free: below it where ``upward`` (Theorem 7)."""
        sign = 1.0 if upward else -1.0
        for piece in self.pieces:
            lo, hi = piece.low, piece.high
            if hi == np.inf:
                return False
            if lo == 0:
                for lo in hi * 0.5 ** np.arange(0.0, 45.0):
                    zero = Iv(np.zeros((1, 1)), np.array([[lo]]))
                    top = line.value(zero, log=False)
                    top = top + self.data.of_log * iv_log(Iv(np.array([lo])))
                    lift = line.lift(zero)
                    lift = lift if upward else -lift
                    if _top(top) < self.low and lift.hi[0] < 0:
                        break
                else:
                    return False
                if lo == hi:
                    continue
            count = 8 + int(np.log(hi / lo) / 0.1)
            edges = np.geomspace(lo, hi, count)
            edges[0], edges[-1] = lo, hi
            low, high = edges[:-1], edges[1:]
            seen = 0
            while len(low):
                seen += len(low)
                if seen > _LINE_CELLS:
                    return False
                x = 0.5 * (low + high)
                h = np.maximum(high - x, x - low) * (1 + 1e-15)
                cell, at = shown._column(low, high), shown._column(x)
                top = shown.top_of(
                    line.value(at).hi, line.slope(at).size, h, line.bend(cell)
                )
                lift = line.lift_over(cell)
                far = lift.hi < 0 if sign > 0 else lift.lo > 0
                left = ~((top < self.low) & far)
                if np.any(left & (line.value(at).lo > self.low)):
                    return False
                low, high, x = low[left], high[left], x[left]
                third = (high - low) / 3.0
                if np.any(third < 1e-12 * high):
                    return False
                one_, two = low + third, high - third
                low = np.concatenate([low, one_, two])
                high = np.concatenate([one_, two, high])
        return True

    def _end(self, held: Any, upward: bool, way: float) -> End:
        """The end of ``psi`` on the side ``way``."""
        hat = held.read(self.own.b, self.own.phi)[0]
        far, b = self._reach(held, hat, upward, way)
        if np.isinf(far):
            return End(far, far)
        size = max(abs(far - hat), 1e-9 * max(1.0, abs(hat)))
        # A member a little further in, its height from a range
        inner = np.nan
        for back in (1e-9, 1e-7, 1e-5, 1e-3):
            psi = far - way * back * size
            b_1, phi = held.member(psi, b)
            at = shown.Line(self.data, 0.0, b_1, 0.0, phi, 1.0)
            if at.value(Iv(np.zeros((1, 1)))).lo[0] >= self.region.high:
                inner = psi
                break
        off = _PAST * size
        for _ in range(_TRIES):
            if self._past(held.line(far + way * off), upward):
                return End(far + way * off, inner)
            off *= _MORE
        return End(way * np.inf, inner)

    def shapes(self) -> Ends:
        """The ends of ``beta``."""
        low, high = self.found[0][0], self.found[-1][1]
        ends = []
        for root, outer, way in (
            (low, self.pieces[0].low, -1.0),
            (high, self.pieces[-1].high, 1.0),
        ):
            inner = root
            if 0 < root < np.inf:
                inner = np.nan
                for back in (1e-9, 1e-7, 1e-5, 1e-3):
                    b = root - way * back * max(
                        abs(root - self.own.b), 1e-3 * self.own.b
                    )
                    at = shown.Line(
                        self.data, 0.0, b, 0.0, self.best(b)[0], 1.0
                    )
                    value = at.value(Iv(np.zeros((1, 1))))
                    if value.lo[0] >= self.region.high:
                        inner = b
                        break
            ends.append(End(outer, inner))
        return Ends(*ends)

    def log_hazard(self, age: float) -> Ends:
        """Those of the log of the cumulative hazard at an age."""
        held = one._standard(self.data, age / self.data.unit)
        with np.errstate(all="ignore"):
            return Ends(
                self._end(held, False, -1.0), self._end(held, True, 1.0)
            )

    def log_life(self, q: float) -> Ends:
        """Those of the log, over ``data.unit``, of the age at which the log of
        the cumulative hazard is ``q``."""
        held = one._life(self.data, q)
        with np.errstate(all="ignore"):
            return Ends(
                self._end(held, True, -1.0), self._end(held, False, 1.0)
            )


class WholeRegion:
    """The whole region of a fitted Weibull, in the model's own terms."""

    def __init__(self, whole: Whole) -> None:
        self.whole = whole

    @property
    def pieces(self) -> list[Piece]:
        """The pieces, by the shapes that they have. (Two may be one: shapes
        at which nothing was shown join what is beside them.)"""
        return self.whole.pieces

    def ends(self, on: str, at: float | None = None) -> Ends:
        """The lowest and the highest value over every piece, of ``"alpha"``,
        ``"beta"``, or ``"sf"``, ``"ff"`` or ``"Hf"`` at the age ``at``, or
        ``"qf"`` at the share ``at``."""
        if on == "beta":
            return self.whole.shapes()
        if on in ("alpha", "qf"):
            q = 0.0
            if on == "qf":
                if at is None or not 0 < at < 1:
                    raise ValueError("a share between 0 and 1 is asked for")
                q = float(np.log(-np.log1p(-at)))
            found = self.whole.log_life(q)
            unit = self.whole.data.unit
            return _said(found, lambda v: float(np.exp(v)) * unit)
        if at is None or not 0 < at < np.inf:
            raise ValueError("an age above 0 is asked for")
        found = self.whole.log_hazard(float(at))
        if on == "Hf":
            return _said(found, lambda v: float(np.exp(v)))
        if on == "ff":
            return _said(found, lambda v: float(-np.expm1(-np.exp(v))))
        if on != "sf":
            raise ValueError(f"{on!r} has no ends here")
        low, high = _said(found, lambda v: float(np.exp(-np.exp(v))))
        return Ends(high, low)


def _said(ends: Ends, of: Any) -> Ends:
    with np.errstate(over="ignore"):
        return Ends(*(End(of(e.outer), of(e.inner)) for e in ends))


def whole_region(model: Any, cut: float) -> WholeRegion | None:
    """The region ``{theta : 2 (l(fit) - l(theta)) <= cut}`` of a fitted
    Weibull, all its pieces; ``None`` where the page says nothing of the model.

    Examples
    --------
    >>> from surpyval import Weibull
    >>> from surpyval.univariate.parametric.fitters._truncated_whole import (
    ...     whole_region,
    ... )
    >>> model = Weibull.fit([3, 4, 5, 6, 8, 9], tl=1.0)
    >>> low, high = whole_region(model, 15.0).ends("sf", 5.0)
    >>> low.outer <= low.inner < model.sf(5.0) < high.inner <= high.outer
    True
    """
    if family_of(model.dist) != "Weibull_" or model.method != "MLE":
        return None
    changed = model.offset or model.lfp or model.zi
    if changed or getattr(model, "hr", 1.0) != 1 or model._user_fixed_idx():
        return None
    if not 0 < cut < np.inf:
        raise ValueError("the cut is a number above 0")
    data = shown.data_of(model.surv_data)
    alpha, beta = (float(v) for v in model.params)
    if data is None or not (0 < alpha < np.inf and 0 < beta < np.inf):
        return None
    return WholeRegion(Whole(data, alpha, beta, cut))
