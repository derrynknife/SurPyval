"""Likelihood-ratio bounds of a Weibull on truncated data, found by Newton's
steps and each shown to be the bound before it is given
(``docs/proofs/truncated_bounds.rst``). Asked before the searches, beside
``surpyval.univariate._direct_lr``.

With a late entry or a window the log-likelihood is not concave, and the
members that a bound allows can be in several pieces. But ``log H(x) = phi + b
log x`` is linear in ``(b, phi)``, and with what is bounded held at a value one
number is left: a survival at an age, a quantile or ``alpha`` held is a line in
``(b, phi)``, along which ``b`` is free, and ``beta`` held is one along which
``phi`` is.

**The end is found** (:class:`_Region`) by going out from the estimate along
the best place on each of those lines, to where the log-likelihood there comes
to the level. Nothing rests on how it was found.

**It is shown** (``_truncated_floor``) that no member at all has the value
:data:`_SURE` of the distance from the estimate past the end, and that members
in one piece with the estimate go to that near to it. A bound for which that is
not shown is left to the searches, as are the density, the hazard and the
means, and a side without an end.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters import _truncated_floor as shown
from surpyval.univariate.parametric.fitters._truncated_edge import (
    Arc,
    Edge,
    Likelihood,
    Look,
    Near,
)
from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.utils.enclosures import Iv, iv_log

Array = npt.NDArray

#: How far beyond a bound the true one may be, over its distance from the
#: estimate, and how far short of it
_SURE = 1e-7
#: The most distinct ages: a look at each for every cell takes longer than the
#: searches do at more
_MOST_AGES = 50_000
#: Steps outwards, and steps to the best place on a line
_OUT, _INNER = 80, 150
#: How far before the last value of one piece the path in the next starts, over
#: its distance from the estimate
_TURN = 1e-6
#: How far a best place moves (the log of ``b``, or ``phi``) before others on
#: the line are looked for
_FAR = 0.3
#: Places on a line at which other members are looked for
_LINE = 80
#: How often an end is looked for again, short of a value that no member has,
#: and the places at which such a value is looked for
_AGAIN, _BETWEEN = 4, 24
#: The pieces of the path from the estimate that are tried
_PATHS = (1, 4, 16, 64)


class _Left(Exception):
    """A bound that is left to the searches, and why."""


class _Held(NamedTuple):
    """What is bounded, ``psi``, and the line along which it is held: a
    number ``x`` is free on it."""

    #: ``(b, phi)`` at ``(psi, x)``
    member: Callable[[float, float], tuple[float, float]]
    #: ``(psi, x)`` at a member
    read: Callable[[float, float], tuple[float, float]]
    #: The first and second slopes in ``(psi, x)``, from those in ``(b, phi)``
    turned: Callable[[Look, float, float], tuple[Array, Array]]
    #: The line at a ``psi``, with the log of the unit of the ages
    line: Callable[[float], shown.Line]
    #: Whether the free number is ``b``
    by_b: bool
    #: The sides on which ``psi`` has no end where the members go on to a
    #: limit (to 0 for ``b``): of each side the places of the limit between
    #: which that is so
    runs: Callable[[Arc], list[tuple[float, float, float]]]
    #: Of a limit at which ``psi`` comes to one value without having it: the
    #: value, its line, and the place of the limit at which it goes over from
    #: coming from below to coming from above
    comes_to: Callable[[Arc], "tuple[float, shown.Line, float] | None"] = (
        lambda arc: None
    )


_ALL = -np.inf, np.inf


def _standard(data: shown.Data, age: float) -> _Held:
    """The log of the cumulative hazard at an age."""
    at = float(np.log(age))

    def runs(arc: Arc) -> list[tuple[float, float, float]]:
        ways = {"power law": [-1.0], "Pareto": [1.0]}.get(arc.name, [])
        if arc.name == "flat":
            # (where its place has no end, which is psi)
            ways = [-1.0] * (not arc.before) + [1.0] * (not arc.after)
        elif arc.name == "one age" and arc.age != age:
            ways = [1.0 if age > arc.age else -1.0]
        return [(way, *_ALL) for way in ways]

    place = int(np.searchsorted(data.age, age))
    known = place < len(data.age) and data.age[place] == age

    def line(v: float) -> shown.Line:
        where = iv_log(Iv([age])), 0.0, 1.0, v, 0.0
        return shown.Line(data, *where, place if known else None)

    def turned(seen: Look, psi: float, x: float) -> tuple[Array, Array]:
        J = np.array([[0.0, 1.0], [1.0, -at]])
        return J.T @ seen.slope, J.T @ seen.second @ J

    return _Held(
        lambda v, b: (b, v - b * at),
        lambda b, phi: (phi + b * at, b),
        turned,
        line,
        True,
        runs,
    )


def _life(data: shown.Data, q: float) -> _Held:
    """The log of the age at which the log of the cumulative hazard is
    ``q``."""

    def runs(arc: Arc) -> list[tuple[float, float, float]]:
        if arc.name == "flat":
            return [(1.0, -np.inf, q), (-1.0, q, np.inf)]
        ways = {"power law": [1.0], "Pareto": [-1.0]}.get(arc.name, [])
        return [(way, *_ALL) for way in ways]

    def turned(seen: Look, T: float, b: float) -> tuple[Array, Array]:
        J = np.array([[0.0, 1.0], [-b, -T]])
        out = J.T @ seen.second @ J
        out[0, 1] -= seen.slope[1]
        out[1, 0] -= seen.slope[1]
        return J.T @ seen.slope, out

    def comes_to(arc: Arc) -> tuple[float, shown.Line, float] | None:
        if arc.name != "one age":
            return None
        line = shown.Line(data, 0.0, 0.0, 1.0, q, 0.0, arc.place)
        return float(data.y.mid[arc.place]), line, q

    return _Held(
        lambda T, b: (b, q - b * T),
        lambda b, phi: ((q - phi) / b, b),
        turned,
        lambda T: shown.Line(data, T, 0.0, 1.0, q, 0.0),
        True,
        runs,
        comes_to,
    )


def _shape(data: shown.Data) -> _Held:
    ways = {"flat": -1.0, "Pareto": -1.0, "one age": 1.0}
    return _Held(
        lambda b, phi: (b, phi),
        lambda b, phi: (b, phi),
        lambda seen, b, phi: (seen.slope, seen.second),
        lambda b: shown.Line(data, 0.0, b, 0.0, 0.0, 1.0),
        False,
        lambda arc: [(ways[arc.name], *_ALL)] if arc.name in ways else [],
    )


class _Place(NamedTuple):
    """The best place on a line: the free number, the log-likelihood, its
    slope in ``psi``, and how its second slopes are."""

    x: float
    value: float
    slope: float
    second: Array


class _Region:
    """The range round a member at one level: round the estimate, or round
    ``start``, a peak or a :class:`Near` of the same level."""

    def __init__(
        self,
        own: "TruncatedBounds",
        crit: float,
        start: "tuple[float, float] | Near | None" = None,
    ) -> None:
        self.own, self.crit = own, crit
        self.look, self.data = own.look, own.data
        self.edge, self.level = own.edge(crit)
        self.low, self.high = self.edge.low, self.edge.high
        self.b, self.phi = own.b, own.phi
        self.start, self.arc = own.start, None
        if start is not None:
            self.b, self.phi = start[-2:]
            self.start = Iv([self.b]), Iv([self.phi])
            self.arc = start.arc if isinstance(start, Near) else None
        self.fit = self.look.at(self.b, self.phi).value
        #: Whether the way to a limit was shown
        self.ways: dict[Any, bool] = {}

    def best(self, held: _Held, psi: float, x: float) -> _Place:
        """The top of the line at ``psi`` that is next to ``x``."""

        def at(x: float) -> tuple[float, Array, Array]:
            seen = self.look.at(*held.member(psi, x))
            slope, second = held.turned(seen, psi, x)
            return seen.value, slope, second

        if not held.by_b:
            # (there is one top at most there, and level ground far below it)
            least = self.phi - 2.0
            if self.start is not self.own.start:
                least = -4.0 - psi * float(np.max(self.look.y))
            x = max(x, least)
        value, slope, second = at(x)
        if not np.isfinite(value):
            raise _Left("a line has no best place")
        # (what the sum of the parts can be off by)
        noise = 1e-13 * (abs(value) + self.look.units)
        for _ in range(_INNER):
            g, h = float(slope[1]), float(second[1, 1])
            size = 1.0 / np.sqrt(abs(h)) if h else 1.0
            step = -g / h if h < 0 else np.sign(g) * size
            most = 0.5 * x if held.by_b else 3.0
            step = float(np.clip(step, -most, most))
            if h < 0 and abs(g * step) < 1e-20 * max(1.0, abs(value)):
                return _Place(x, value, float(slope[0]), second)
            # (next to b = 0, or to phi = -infinity, with no more to gain)
            if abs(g) * (x if held.by_b else 1.0) < 1e-15 * max(
                1.0, abs(value)
            ):
                return _Place(x, value, float(slope[0]), second)
            for _ in range(40):
                there, *more = at(x + step)
                if there >= value - noise:
                    break
                step *= 0.3
            else:
                raise _Left("a line has no best place")
            still = h < 0 and abs(step) <= 1e-9 * size
            x, value, (slope, second) = x + step, there, more
            if still:
                return _Place(x, value, float(slope[0]), second)
        raise _Left("a line has no best place")

    def end(self, held: _Held, way: float) -> tuple[float, float]:
        """The value at which the range round the estimate ends on the side
        ``way``, infinite (0 for ``beta``) where it has no end there, and that
        of the estimate."""
        end, told = self.reach(held, way)
        if not told:
            raise _Left("no end was shown")
        return end, held.read(self.b, self.phi)[0]

    def reach(
        self, held: _Held, way: float, stop: float = np.inf
    ) -> tuple[float, bool]:
        """The value at which the range ends on the side ``way``, and whether
        that was shown: else it is where a search ended, or ``nan``. ``stop``
        is a value on that side that no member has."""
        hat, x = held.read(self.b, self.phi)
        if self._runs_on(held, way):
            return way * np.inf if held.by_b or way > 0 else 0.0, True
        last = self._comes_to(held, way)
        if last is not None:
            return last, True
        out = np.nan
        for _ in range(_AGAIN):
            turns: list[tuple[float, float, float]] = []
            try:
                found = self._crossing(held, way, hat, x, turns, stop)
            except (_Left, ValueError):
                break
            out = found[0]
            far = abs(out - hat)
            if not far > 1e-6 * abs(hat):
                break
            try:
                self._shown(held, way, hat, x, found, _SURE * far, turns)
                return out, True
            except (_Left, ValueError):
                # (a step can go over values that no member has, to others)
                gap = self._gap(held, hat, x, found)
            if gap is None:
                break
            stop = gap
        return out, False

    def _gap(
        self, held: _Held, hat: float, x: float, found: tuple[float, _Place]
    ) -> float | None:
        """A value between ``hat`` and the end that was ``found`` that no
        member was seen to have."""
        end, last = found
        near = 0.5 ** np.arange(2.0, 2.0 + _BETWEEN)
        shares = np.linspace(0.0, 1.0, _BETWEEN + 2)[1:-1]
        shares = np.unique(np.concatenate([shares, near, 1.0 - near]))
        if held.by_b:
            places = hat + (end - hat) * shares
        else:
            places = hat * (end / hat) ** shares
        # (from the one end to the other, along the best places on the lines)
        seen: list[_Place | None] = [None] * len(places)
        for order, at in ((1, x), (-1, last.x)):
            for k in range(len(places))[::order]:
                try:
                    here = self.best(held, places[k], at)
                except _Left:
                    continue
                at, before = here.x, seen[k]
                if before is None or here.value > before.value:
                    seen[k] = here
        values = [np.inf if one is None else one.value for one in seen]
        k = int(np.argmin(values))
        ends, lowest = (hat, *places, end), seen[k]
        low, psi, high = ends[k : k + 3]
        for _ in range(_BETWEEN):
            if lowest is None:
                break
            if lowest.value < self.level:
                other = self._elsewhere(held, psi, lowest, last)
                return float(psi) if other is None else None
            # (on to where the best place on the line is lower)
            low, high = (psi, high) if lowest.slope < 0 else (low, psi)
            psi = 0.5 * (low + high)
            try:
                lowest = self.best(held, psi, lowest.x)
            except _Left:
                break
        return None

    # -- sides without an end ------------------------------------------------
    def _runs_on(self, held: _Held, way: float) -> bool:
        """Whether the range was shown to have no end on the side ``way``
        (Theorem 5 of the page)."""
        for arc in self.edge.arcs:
            for side, least, most in held.runs(arc):
                if side == way:
                    near = self.edge.near(arc, least, most)
                    if near is not None and self._reaches(near):
                        return True
        return False

    def _comes_to(self, held: _Held, way: float) -> float | None:
        """The value to which ``psi`` was shown to come on the side ``way``,
        and not to have (Theorem 5 of ``docs/proofs/every_range.rst``)."""
        for arc in self.edge.arcs:
            goes, near = held.comes_to(arc), self.edge.near(arc)
            if goes is None or near is None:
                continue
            psi, line, over = goes
            if way * (near.x - over) > 0 and self._reaches(near):
                try:
                    place = self.best(held, psi, near.b)
                except _Left:
                    continue
                spread = self._spread(held, place)
                if shown.below(line, place.x, spread, self.low):
                    return psi
        return None

    def _reaches(self, near: Near) -> bool:
        """Whether a path of members to ``near`` was shown."""
        if self.arc is not None and self.arc.name == near.arc.name:
            # (the places of one limit that are above the level are next to
            # one another)
            return True
        name = near.arc.name, near.x
        if name not in self.ways:
            held = _shape(self.data)
            if near.arc.name == "power law":
                held = _standard(self.data, 1.0)
            last = near.b, near.phi
            hat, x = held.read(self.b, self.phi)
            try:
                self.ways[name] = self._to(
                    held, hat, x, held.read(*last)[0], last
                )
            except _Left:
                self.ways[name] = False
        return self.ways[name]

    def _to(
        self,
        held: _Held,
        hat: float,
        x: float,
        psi: float,
        last: tuple[float, float],
        start: tuple[Any, Any] | None = None,
    ) -> bool:
        """Whether a path of members to ``last``, whose ``psi`` is given, was
        shown: from the estimate, or from ``start``, about which ``hat`` and
        ``x`` are ``psi`` and the free number."""
        start = self.start if start is None else start
        back = held.read(*last)[1]
        # (along the best places on the lines of psi from the one end, and from
        # the other; and on those of b, steps of which keep to a thin ridge
        # where a small b takes psi far)
        ways = [(held, hat, x, psi, 1), (held, psi, back, hat, -1)]
        if held.by_b and last[0] != start[0].mid[0]:
            b, phi = (float(v.mid[0]) for v in start)
            ways.append((_shape(self.data), b, phi, last[0], 1))
        for many in _PATHS:
            for by, one, at, two, order in ways[: 1 if many == 1 else None]:
                try:
                    members = self._path(by, one, at, two, many)
                except _Left:
                    continue
                if self._members(start, members[::order] + [last]):
                    return True
        return False

    # -- an end --------------------------------------------------------------
    def _crossing(
        self,
        held: _Held,
        way: float,
        hat: float,
        x: float,
        turns: list[tuple[float, float, float]],
        stop: float,
    ) -> tuple[float, _Place]:
        """Newton's steps in ``psi`` on the root of twice the loss, which is
        about linear in it. ``turns`` is given the values at which the way
        went on from another place on the line, with the two places. ``stop``
        is a value past the end, infinite where none is known."""
        seen = self.best(held, hat, x)
        # (the line through a start that is no peak has a higher place)
        top = max(self.fit, seen.value)
        aim = np.sqrt(2.0 * (top - self.level))
        S = seen.second
        curve = -(S[0, 0] - S[0, 1] ** 2 / S[1, 1])
        step = aim / np.sqrt(curve) if curve > 0 else 1e-2 * (1 + abs(hat))
        inside, outside, psi = hat, stop, hat + way * step
        if np.isfinite(stop) and way * (stop - psi) <= 0:
            psi = 0.5 * (hat + stop)
        # (the last place that was asked, and the last that is a member)
        last = kept = hat, seen
        doubt = False
        for _ in range(_OUT):
            if not (held.by_b or psi > 0):
                psi = 0.5 * last[0]
            near, place = last
            # (the best place moves along about a line)
            S = place.second
            x = place.x - (psi - near) * S[0, 1] / S[1, 1]
            near_by = 0.3 * place.x < x < 3.0 * place.x
            if not (near_by if held.by_b else np.isfinite(x)):
                x = place.x
            try:
                seen = self.best(held, psi, x)
            except _Left:
                # (a step so long that no number is left)
                outside, last, before = psi, kept, psi
                psi = 0.5 * (inside + outside)
                if psi in (inside, before):
                    return kept
                continue
            over = seen.value - self.level
            done = abs(over) <= 1e-12 * max(self.crit, 1e-2 * abs(self.level))
            strayed = over <= 0 and self._apart(held, seen.x, kept[1].x)
            if done or strayed or (over <= 0 and np.isinf(outside)):
                other = self._elsewhere(held, psi, seen, kept[1])
                if other is None:
                    if done:
                        return psi, seen
                elif done:
                    # (members in another place on the line: on from there)
                    turns.append((psi, seen.x, other.x))
                    over, seen, strayed = (
                        other.value - self.level,
                        other,
                        False,
                    )
                    outside, doubt = np.inf, False
                elif self._apart(held, other.x, kept[1].x):
                    # (of this way, which has moved, or of another: whether
                    # it is an end is seen from nearer)
                    strayed = doubt = True
                else:
                    over, seen, strayed = (
                        other.value - self.level,
                        other,
                        False,
                    )
            if seen.value > top:
                top = seen.value
                aim = np.sqrt(2.0 * (top - self.level))
            last = psi, seen
            if over > 0:
                inside, kept = psi, last
            else:
                outside = psi
            if doubt and over > 0:
                beyond = self.best(held, outside, seen.x)
                if beyond.value > self.level:
                    inside, kept = outside, (outside, beyond)
                    psi, seen = last = kept
                    outside, doubt = np.inf, False
            loss = np.sqrt(2.0 * (top - seen.value))
            slope = -way * seen.slope / loss if loss > 0 else 0.0
            step = (aim - loss) / slope if slope > 0 else np.inf
            there = psi + way * step
            reach = abs(psi - hat)
            if np.isfinite(outside):
                least, most = sorted((inside, outside))
                if strayed or not least < there < most:
                    there = 0.5 * (inside + outside)
            elif not step < 2.0 * reach:
                there = psi + way * 2.0 * reach
            if strayed:
                # (the lower of two places: on from the last member)
                last = kept
            if there == psi:
                return psi, seen
            psi = there
        return kept

    def _apart(self, held: _Held, one: float, two: float) -> bool:
        """Whether two places on near lines are far from one another."""
        moved = np.log(one / two) if held.by_b else one - two
        return bool(abs(moved) > _FAR)

    def _elsewhere(
        self, held: _Held, psi: float, seen: _Place, kept: _Place
    ) -> _Place | None:
        """A better place on the line than the one next to which the way out
        went, where it is a member. ``kept`` is the last place that was."""
        centres = {seen.x, kept.x}
        if held.by_b:
            places = [x * np.geomspace(1e-3, 30.0, _LINE) for x in centres]
        else:
            places = [x + np.linspace(-30.0, 10.0, _LINE) for x in centres]
        each = np.append(np.concatenate(places), kept.x)
        values = [self.look.at(*held.member(psi, x)).value for x in each]
        found = self.best(held, psi, float(each[int(np.argmax(values))]))
        more = found.value > self.level + 1e-6 * self.crit
        return found if more else None

    def _spread(self, held: _Held, place: _Place) -> float:
        """The standard error of the free number."""
        # (next to a limit there is no curve: the scale is then that of H)
        size = place.x if held.by_b else 1.0
        curve = -place.second[1, 1] * size**2
        return float(size / np.sqrt(max(curve, 1.0)))

    def _shown(
        self,
        held: _Held,
        way: float,
        hat: float,
        x: float,
        found: tuple[float, _Place],
        most: float,
        turns: list[tuple[float, float, float]],
    ) -> None:
        end, place = found
        past, short = end + way * most, end - way * most
        beyond = self.best(held, past, place.x)
        spread = self._spread(held, beyond)
        if not shown.below(held.line(past), beyond.x, spread, self.low):
            raise _Left("not shown to end")
        last = held.member(short, self.best(held, short, place.x).x)
        if not abs(held.read(*last)[0] - short) <= 1e-2 * most:
            raise _Left("the end is not told from the estimate")
        if self._to(held, hat, x, short, last):
            return
        # Members in several pieces, whose values overlap: a path in each,
        # from a value that the one before it has (Proposition 1)
        start = None
        for psi, old, new in turns:
            psi, before = (
                psi - way * k * _TURN * abs(psi - hat) for k in (1, 2)
            )
            turn = held.member(psi, self.best(held, psi, old).x)
            if not self._to(held, hat, x, psi, turn, start):
                raise _Left("the values to the end are not shown to be had")
            hat, x = before, self.best(held, before, new).x
            b, phi = held.member(hat, x)
            start = Iv([b]), Iv([phi])
        if start is None or not self._to(held, hat, x, short, last, start):
            raise _Left("the end is not shown to be joined to the estimate")

    def _path(
        self, held: _Held, hat: float, x: float, last: float, many: int
    ) -> list[tuple[float, float]]:
        """Members on the way from ``hat`` to ``last``, the best on some of
        the lines."""
        out = []
        for k in range(1, many):
            s = k / many
            psi = hat + (last - hat) * s
            if not held.by_b:
                psi = hat * (last / hat) ** s
            x = self.best(held, psi, x).x
            out.append(held.member(psi, x))
        return out

    def _members(
        self, start: tuple[Any, Any], places: list[tuple[float, float]]
    ) -> bool:
        """Whether the lines from ``start`` through ``places`` are
        members."""
        b, phi = start
        floor = self.high
        lines = []
        for b_1, phi_1 in places:
            # (in plain numbers first)
            for s in (0.25, 0.5, 0.75):
                at = self.look.at(
                    float(b.mid[0]) * (1 - s) + s * b_1,
                    float(phi.mid[0]) * (1 - s) + s * phi_1,
                )
                if not at.value > floor:
                    return False
            lines.append(
                shown.Line(self.data, 0.0, b, b_1 - b, phi, phi_1 - phi)
            )
            b, phi = Iv([b_1]), Iv([phi_1])
        return all(shown.joined(line, floor) for line in lines)


class TruncatedBounds:
    """The bounds of a fitted Weibull on truncated data, asked as
    ``_direct_lr.Direct`` is: ``nan`` for one that is left to the searches."""

    def __init__(self, data: shown.Data, alpha: float, beta: float) -> None:
        self.data, self.look = data, Likelihood(data)
        self.scale = alpha / data.unit
        place = iv_log(Iv([self.scale]))
        self.start = Iv([beta]), -beta * place
        self.b, self.phi = beta, -beta * float(np.log(self.scale))
        self.regions: dict[Any, _Region] = {}
        self.edges: dict[float, tuple[Edge, float]] = {}
        self.ends: dict[Any, float] = {}
        self.every: Any = None

    def exactly(self) -> Iv:
        """The log-likelihood at the estimate."""
        b, phi = self.start
        line = shown.Line(self.data, 0.0, b, 0.0, phi, 1.0)
        return line.value(Iv(np.zeros((1, 1))))

    def edge(self, crit: float) -> tuple[Edge, float]:
        """The level at ``crit`` below the estimate, and the limits of the
        family that are above it."""
        if crit not in self.edges:
            # (of the estimate as it is stored)
            with np.errstate(all="ignore"):
                level = self.exactly() - 0.5 * crit
                edge = Edge(self.data, float(level.lo[0]), float(level.hi[0]))
                value = self.look.at(self.b, self.phi).value - 0.5 * crit
            self.edges[crit] = edge, value
        return self.edges[crit]

    def _end(self, crit: float, key: Any, held: _Held, way: float) -> float:
        """An end, ``nan`` where it is left; kept."""
        name = (crit, *key, way)
        if name not in self.ends:
            with np.errstate(all="ignore"):
                if crit not in self.regions:
                    self.regions[crit] = _Region(self, crit)
                try:
                    out = self.regions[crit].end(held, way)[0]
                except (_Left, ValueError):
                    # (or a number that left those a range can be made of)
                    out = self._joined(crit, held, way)
            self.ends[name] = out
        return self.ends[name]

    def _joined(self, crit: float, held: _Held, way: float) -> float:
        """An end that was left, where members next to a limit of the family
        have the values from there on: that of both together (a search from
        the estimate does not come to them). ``nan`` where none was shown."""
        from ._every_range import EveryRange

        if not self.edge(crit)[0].arcs:
            return np.nan
        if self.every is None:
            self.every = EveryRange(self, [])
        one = next(iter(self.every.of(crit, held)[0]), None)
        if one is None:
            return np.nan
        side = 0 if way < 0 else 1
        end, sure = (one.lower, one.upper)[side], one.sure[side]
        here = held.read(self.b, self.phi)[0]
        known = one.told[side] and end == sure
        known = known and one.sure[0] <= here <= one.sure[1]
        return float(end) if known else np.nan

    def _both(
        self, crit: float, key: Any, held: _Held, want: tuple[bool, bool]
    ) -> tuple[float, float]:
        """The two ends, ``nan`` for one that is left or not asked for."""
        low, high = (
            self._end(crit, key, held, way) if asked else np.nan
            for way, asked in zip((-1.0, 1.0), want)
        )
        return low, high

    def _ages(self, ends: tuple[float, float]) -> tuple[float, float]:
        with np.errstate(over="ignore"):
            low, high = (float(np.exp(v)) * self.data.unit for v in ends)
        # (one past the least or the largest double is left to the searches)
        fair = (
            low > 0 or ends[0] == -np.inf,
            high < np.inf or ends[1] == np.inf,
        )
        return low if fair[0] else np.nan, high if fair[1] else np.nan

    def parameter(
        self, name: str, crit: float, want: tuple[bool, bool]
    ) -> tuple[float, float] | None:
        """The least and the greatest value of the parameter ``name``."""
        if name == "beta":
            return self._both(crit, ("beta",), _shape(self.data), want)
        if name == "alpha":
            held = _life(self.data, 0.0)
            return self._ages(self._both(crit, ("qf", 0.0), held, want))
        return None

    def band(
        self, t: Array, Z: Array, on: str, crit: float, want: tuple[bool, bool]
    ) -> tuple[Array, Array] | None:
        """The least and the greatest ``on`` (``"sf"``, ``"ff"`` or ``"Hf"``)
        at each time."""
        falling = on == "sf"
        sides = want[::-1] if falling else want
        out = np.full((2, len(t)), np.nan)
        of: dict[str, Callable[[float], float]] = {
            "sf": lambda v: float(np.exp(-np.exp(v))),
            "ff": lambda v: float(-np.expm1(-np.exp(v))),
            "Hf": lambda v: float(np.exp(v)),
        }
        known = {"sf": (1.0, 0.0), "ff": (0.0, 1.0), "Hf": (0.0, np.inf)}[on]
        for k, time in enumerate(np.asarray(t, dtype=float)):
            if np.isnan(time):
                continue
            if time <= 0 or time == np.inf:
                # (where it is the same for every member)
                value = known[0 if time <= 0 else 1]
                out[:, k] = [value if asked else np.nan for asked in want]
                continue
            age = time / self.data.unit
            if not 1e-290 < age < 1e290:
                continue
            held = _standard(self.data, age)
            ends = self._both(crit, ("sf", age), held, sides)
            with np.errstate(all="ignore"):
                values = [of[on](v) for v in ends]
            out[:, k] = values[::-1] if falling else values
        return out[0], out[1]

    def quantiles(
        self, p: Array, Z: Array, crit: float, want: tuple[bool, bool]
    ) -> tuple[Array, Array] | None:
        """The least and the greatest time by which the share ``p[k]`` has
        failed."""
        out = np.full((2, len(p)), np.nan)
        for k, share in enumerate(np.asarray(p, dtype=float)):
            if 0 < share < 1:
                q = float(np.log(-np.log1p(-share)))
                held = _life(self.data, q)
                out[:, k] = self._ages(self._both(crit, ("qf", q), held, want))
        return out[0], out[1]


def truncated_bounds(
    model: Any, neg_ll: Callable[[Array], float]
) -> TruncatedBounds | None:
    """The bounds of a fitted Weibull without an offset on truncated data, or
    ``None`` where they are the searches'. ``neg_ll`` is the model's own
    negative log-likelihood."""
    data = model.surv_data
    if family_of(model.dist) != "Weibull_" or not (
        data.x_tl.size or data.x_tr.size
    ):
        return None
    found = shown.data_of(data)
    if found is None or len(found.age) > _MOST_AGES:
        return None
    params = np.asarray(model.params, dtype=float)
    alpha, beta = (float(v) for v in params)
    if not (alpha > 0 and beta > 0 and np.all(np.isfinite(params))):
        return None
    out = TruncatedBounds(found, alpha, beta)
    # (is it the model's likelihood? asked at the fit and at one place beside)
    beside = np.array([alpha * np.exp(0.1 / beta), beta * 1.1])
    with np.errstate(all="ignore"):
        own = float(neg_ll(params)), float(neg_ll(beside))
        b, place = float(beside[1]), float(np.log(beside[0] / found.unit))
        here = out.look.at(out.b, out.phi).value
        there = out.look.at(b, -b * place).value
    size = max(abs(own[0]), float(np.sum(found.rows.n)), 1.0)
    if not abs((own[0] - own[1]) - (there - here)) <= 1e-8 * size:
        return None
    return out
