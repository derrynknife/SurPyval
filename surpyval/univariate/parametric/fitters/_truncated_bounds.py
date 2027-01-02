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
#: Places on a line at which other members are looked for
_LINE = 80
#: The pieces of the path from the estimate that are tried
_PATHS = (1, 4, 16)


class _Left(Exception):
    """A bound that is left to the searches, and why."""


class _Look(NamedTuple):
    """The log-likelihood at a member, its slopes in ``(b, phi)`` and its
    second slopes."""

    value: float
    slope: Array
    second: Array


def _parts_of_j(v: Array) -> tuple[Array, Array, Array]:
    """``log((1 - e^-v) / v)``, ``v`` times its slope, and ``v^2`` times its
    second slope."""
    near = v < 1e-2
    small, large = np.where(near, v, 0.0), np.where(near, 1.0, v)
    gone = -np.expm1(-large)
    share = large * np.exp(-large) / gone
    s = small
    return (
        np.where(near, -s / 2 + s**2 / 24 - s**4 / 2880, np.log(gone / large)),
        np.where(near, -s / 2 + s**2 / 12 - s**4 / 720, share - 1.0),
        np.where(near, s**2 / 12 - s**4 / 240, 1.0 - share * large / gone),
    )


class _Likelihood:
    """The log-likelihood in plain numbers, the page's (1)."""

    def __init__(self, data: shown.Data) -> None:
        self.data = d = data
        self.y = np.log(d.age)
        self.after = d.p >= 0
        self.y_q = self.y[d.q]
        self.y_p = np.where(self.after, self.y[np.maximum(d.p, 0)], self.y_q)
        self.w = np.where(self.after, d.apart.mid, 0.0)
        self.of_w = np.where(self.after, d.of_pair, 0.0)
        self.n_z = float(np.sum(d.of_z))
        self.z_y = float(np.sum(d.of_z * self.y))
        self.rest = float(d.rest.mid)
        self.units = float(np.sum(d.rows.n))
        #: The log of the greatest age at which ``H`` counts
        known = np.append(d.rows.a, d.rows.c)
        self.latest = float(self.y[np.max(known)])

    def at(self, b: float, phi: float) -> _Look:
        d, y = self.data, self.y
        if not (b > 0 and np.isfinite(b) and np.isfinite(phi)):
            return _Look(-np.inf, np.zeros(2), np.zeros((2, 2)))
        h = d.of_H * np.exp(phi + b * y)
        value = d.of_log * np.log(b) + self.n_z * phi + self.z_y * b
        value = value + self.rest + np.sum(h)
        # (each sum by numpy: a product of matrices is slow where other work
        # takes the threads it wants)
        bp, pp = np.sum(h * y), np.sum(h)
        bb = np.sum(h * y * y) - d.of_log / b**2
        slope = np.array([d.of_log / b + self.z_y + bp, self.n_z + pp])
        if len(d.p):
            K, v = d.of_pair, b * self.w
            far = np.where(self.after, v, 1.0)
            gone = np.where(self.after, -np.expm1(-far), 1.0)
            over = np.where(self.after, self.w * np.exp(-far) / gone, 0.0)
            H_q = np.exp(phi + b * self.y_q)
            value_D, one, two = _parts_of_j(H_q * gone)
            value_v, one_v, two_v = _parts_of_j(v)
            value += np.sum(K * value_D + self.of_w * value_v)
            by = self.y_q + over
            by_b2 = self.y_q**2 + (self.y_q + self.y_p) * over
            slope[0] += np.sum(K * one * by + self.of_w * one_v / b)
            slope[1] += np.sum(K * one)
            bb += np.sum(K * (two * by**2 + one * by_b2))
            bb += np.sum(self.of_w * two_v) / b**2
            bp += np.sum(K * (two + one) * by)
            pp += np.sum(K * (two + one))
        value = float(value) if value < np.inf else -np.inf
        return _Look(value, slope, np.array([[bb, bp], [bp, pp]]))


class _Held(NamedTuple):
    """What is bounded, ``psi``, and the line along which it is held: a
    number ``x`` is free on it."""

    #: ``(b, phi)`` at ``(psi, x)``
    member: Callable[[float, float], tuple[float, float]]
    #: ``(psi, x)`` at a member
    read: Callable[[float, float], tuple[float, float]]
    #: The first and second slopes in ``(psi, x)``, from those in ``(b, phi)``
    turned: Callable[[_Look, float, float], tuple[Array, Array]]
    #: The line at a ``psi``, with the log of the unit of the ages
    line: Callable[[float], shown.Line]
    #: Whether the free number is ``b``
    by_b: bool
    #: The side on which ``H`` goes to 0 at every age, with one ``b``
    late: float = 0.0


def _standard(data: shown.Data, age: float) -> _Held:
    """The log of the cumulative hazard at an age."""
    at = float(np.log(age))

    def turned(seen: _Look, psi: float, x: float) -> tuple[Array, Array]:
        J = np.array([[0.0, 1.0], [1.0, -at]])
        return J.T @ seen.slope, J.T @ seen.second @ J

    return _Held(
        lambda v, b: (b, v - b * at),
        lambda b, phi: (phi + b * at, b),
        turned,
        lambda v: shown.Line(data, iv_log(Iv([age])), 0.0, 1.0, v, 0.0),
        True,
        -1.0,
    )


def _life(data: shown.Data, q: float) -> _Held:
    """The log of the age at which the log of the cumulative hazard is
    ``q``."""

    def turned(seen: _Look, T: float, b: float) -> tuple[Array, Array]:
        J = np.array([[0.0, 1.0], [-b, -T]])
        out = J.T @ seen.second @ J
        out[0, 1] -= seen.slope[1]
        out[1, 0] -= seen.slope[1]
        return J.T @ seen.slope, out

    return _Held(
        lambda T, b: (b, q - b * T),
        lambda b, phi: ((q - phi) / b, b),
        turned,
        lambda T: shown.Line(data, T, 0.0, 1.0, q, 0.0),
        True,
        1.0,
    )


def _shape(data: shown.Data) -> _Held:
    return _Held(
        lambda b, phi: (b, phi),
        lambda b, phi: (b, phi),
        lambda seen, b, phi: (seen.slope, seen.second),
        lambda b: shown.Line(data, 0.0, b, 0.0, 0.0, 1.0),
        False,
    )


class _Place(NamedTuple):
    """The best place on a line: the free number, the log-likelihood, its
    slope in ``psi``, and how its second slopes are."""

    x: float
    value: float
    slope: float
    second: Array


class _Region:
    """The range round the estimate at one level."""

    def __init__(self, own: "TruncatedBounds", crit: float) -> None:
        self.own, self.crit = own, crit
        self.look, self.data = own.look, own.data
        self.b, self.phi = own.b, own.phi
        self.fit = self.look.at(self.b, self.phi).value
        # (of the estimate as it is stored)
        value = own.exactly() - 0.5 * crit
        self.low, self.high = float(value.lo[0]), float(value.hi[0])
        self.level = self.fit - 0.5 * crit
        self.limits: dict[str, bool] = {}

    def best(self, held: _Held, psi: float, x: float) -> _Place:
        """The top of the line at ``psi`` that is next to ``x``."""

        def at(x: float) -> tuple[float, Array, Array]:
            seen = self.look.at(*held.member(psi, x))
            slope, second = held.turned(seen, psi, x)
            return seen.value, slope, second

        if not held.by_b:
            # (there is one top at most there, and level ground far below it)
            least = -2.0 - psi * self.look.latest
            x = x if x > least and at(x)[0] > at(least)[0] else least
        value, slope, second = at(x)
        if not np.isfinite(value):
            raise _Left("a line has no best place")
        # (what the sum of the parts can be off by)
        noise = 1e-13 * (abs(value) + self.look.units)
        wide = 3.0
        for _ in range(_INNER):
            g, h = float(slope[1]), float(second[1, 1])
            size = 1.0 / np.sqrt(abs(h)) if h else 1.0
            step = -g / h if h < 0 else np.sign(g) * size
            most = 0.5 * x if held.by_b else wide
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
            wide = min(2.0 * wide, 50.0) if abs(step) == wide else 3.0
            near = min(size, x if held.by_b else 1.0)
            still = h < 0 and abs(step) <= 1e-9 * near
            x, value, (slope, second) = x + step, there, more
            if still:
                return _Place(x, value, float(slope[0]), second)
        raise _Left("a line has no best place")

    def end(self, held: _Held, way: float) -> tuple[float, float]:
        """The value at which the range round the estimate ends on the side
        ``way``, infinite (0 for ``beta``) where it has no end there, and that
        of the estimate."""
        hat, x = held.read(self.b, self.phi)
        if self._runs_on(held, way):
            return 0.0 if not held.by_b else way * np.inf, hat
        turns: list[tuple[float, float, float]] = []
        found = self._crossing(held, way, hat, x, turns)
        far = abs(found[0] - hat)
        if not far > 1e-6 * abs(hat):
            raise _Left("the end is at the estimate")
        self._shown(held, way, hat, x, found, _SURE * far, turns)
        return found[0], hat

    # -- sides without an end ------------------------------------------------
    def _runs_on(self, held: _Held, way: float) -> bool:
        """Whether the range was shown to have no end on the side ``way``
        (Theorem 5 of the page)."""
        if not held.by_b:
            return way < 0 and (self.to_flat() or self.to_pareto())
        # (towards a cumulative hazard of 0, or a life without end)
        if way == held.late and self.to_power_law():
            return True
        if way == -held.late and self.to_pareto():
            return True
        d = self.data
        evenly = float(np.sum(d.of_z)) == 0 and float(np.sum(d.of_H)) == 0
        return evenly and self.to_flat()

    def _kept(self, name: str, ask: Callable[[], bool]) -> bool:
        if name not in self.limits:
            try:
                self.limits[name] = ask()
            except _Left:
                self.limits[name] = False
        return self.limits[name]

    def to_power_law(self) -> bool:
        """Whether members in one piece with the estimate go on to ``phi`` at
        minus infinity, with one ``b``."""
        if float(np.sum(self.data.of_z)) != 0:
            return False
        return self._kept("power law", self._power_law)

    def _power_law(self) -> bool:
        held = _standard(self.data, 1.0)
        far = self.best(held, self.phi - 60.0 - self._reach(), self.b)
        if not far.value > self.high:
            return False
        for k in range(8):
            phi = self.phi - 0.5 * 2.0**k
            b = self.best(held, phi, far.x).x
            line = shown.Line(self.data, 0.0, b, 0.0, 0.0, 1.0)
            if shown.floor_to_0(line, phi) > self.high:
                last = b, phi
                return self._to(held, self.phi, self.b, phi, last)
        return False

    def _reach(self) -> float:
        """The most of ``z - phi`` at the estimate's shape."""
        return float(np.max(np.abs(self.b * self.look.y)))

    def to_flat(self) -> bool:
        """Whether they go on to ``b = 0``, with one ``phi``."""
        if self.data.of_log != 0:
            return False
        return self._kept("flat", self._flat)

    def _flat(self) -> bool:
        held = _shape(self.data)
        for k in range(1, 40):
            b = self.b * 0.5**k
            phi = self.best(held, b, self.phi).x
            line = shown.Line(self.data, 0.0, 0.0, 1.0, phi, 0.0)
            if shown.floor_at_0(line, b) > self.high:
                return self._to(held, self.b, self.phi, b, (b, phi))
        return False

    def to_pareto(self) -> bool:
        """Whether they go on to ``b = 0`` with ``b e^phi`` the same: to a
        Pareto law, whose ``H`` is infinite at every age here."""
        if np.any(self.data.rows.l < 0):
            return False
        return self._kept("Pareto", self._pareto)

    def _pareto(self) -> bool:
        held = _shape(self.data)
        phi = self.phi
        for k in range(1, 40):
            b = self.b * 0.5**k
            phi = self.best(held, b, phi + np.log(2.0)).x
            nu = phi + float(np.log(b))
            if shown.floor_to_pareto(self.data, nu, b) > self.high:
                return self._to(held, self.b, self.phi, b, (b, phi))
        return False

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
        start = self.own.start if start is None else start
        back = held.read(*last)[1]
        for many in _PATHS:
            # (along the best places from the one end, or from the other)
            ways = [(hat, x, psi), (psi, back, hat)][:many]
            for k, way in enumerate(ways):
                try:
                    members = self._path(held, *way, many)
                except _Left:
                    continue
                if self._members(start, members[:: 1 - 2 * k] + [last]):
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
    ) -> tuple[float, _Place]:
        """Newton's steps in ``psi`` on the root of twice the loss, which is
        about linear in it. ``turns`` is given the values at which the way
        went on from another place on the line, with the two places."""
        aim = np.sqrt(self.crit)
        seen = self.best(held, hat, x)
        S = seen.second
        curve = -(S[0, 0] - S[0, 1] ** 2 / S[1, 1])
        step = aim / np.sqrt(curve) if curve > 0 else 1e-2 * (1 + abs(hat))
        inside, outside, psi = hat, np.inf, hat + way * step
        last = hat, seen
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
            seen = self.best(held, psi, x)
            over = seen.value - self.level
            last = psi, seen
            if abs(over) <= 1e-12 * max(self.crit, 1e-2 * abs(self.level)):
                other = self._elsewhere(held, psi, seen)
                if other is None:
                    return psi, seen
                # (members in another place on the line: on from there)
                turns.append((psi, seen.x, other.x))
                over, last, outside = 1.0, (psi, other), np.inf
                seen = other
            if over > 0:
                inside = psi
            else:
                outside = psi
            loss = np.sqrt(max(2.0 * (self.fit - seen.value), 0.0))
            slope = -way * seen.slope / loss if loss > 0 else 0.0
            step = (aim - loss) / slope if slope > 0 else np.inf
            there = psi + way * step
            reach = abs(psi - hat)
            if np.isfinite(outside):
                least, most = sorted((inside, outside))
                if not least < there < most:
                    there = 0.5 * (inside + outside)
            elif not step < 2.0 * reach:
                there = psi + way * 2.0 * reach
            if there == psi:
                return psi, seen
            psi = there
        raise _Left("no end was found")

    def _elsewhere(
        self, held: _Held, psi: float, seen: _Place
    ) -> _Place | None:
        """A better place on the line than the one next to which the way out
        went, where it is a member."""
        if held.by_b:
            places = seen.x * np.geomspace(1e-3, 30.0, _LINE)
        else:
            places = seen.x + np.linspace(-30.0, 10.0, _LINE)
        values = [self.look.at(*held.member(psi, x)).value for x in places]
        found = self.best(held, psi, float(places[int(np.argmax(values))]))
        more = found.value > self.level + 1e-6 * self.crit
        return found if more else None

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
        # (next to a limit there is no curve: the scale is then that of H)
        size = beyond.x if held.by_b else 1.0
        spread = size / np.sqrt(max(-beyond.second[1, 1] * size**2, 1.0))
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
        self.data, self.look = data, _Likelihood(data)
        self.scale = alpha / data.unit
        place = iv_log(Iv([self.scale]))
        self.start = Iv([beta]), -beta * place
        self.b, self.phi = beta, -beta * float(np.log(self.scale))
        self.regions: dict[float, _Region] = {}
        self.ends: dict[Any, float] = {}

    def exactly(self) -> Iv:
        """The log-likelihood at the estimate."""
        b, phi = self.start
        line = shown.Line(self.data, 0.0, b, 0.0, phi, 1.0)
        return line.value(Iv(np.zeros((1, 1))))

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
                    out = np.nan
            self.ends[name] = out
        return self.ends[name]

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
