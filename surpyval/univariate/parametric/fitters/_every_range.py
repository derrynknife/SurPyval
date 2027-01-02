"""Every range of values that a likelihood-ratio test keeps, for a Weibull on
truncated data (``docs/proofs/every_range.rst``).

The members that fit nearly as well as the best can be in several pieces
there. Each piece holds a peak of the log-likelihood, or runs on to one of four
limits of the family (Theorem 1 of the page). The peaks are counted
(``docs/proofs/turning_count.rst``), and each limit has one top (Theorem 2), so
there is a list of places that has one in every piece. The range about each of
them is found, and shown to end where it does, as the one about the estimate is
(:mod:`._truncated_bounds`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import numpy as np

from surpyval.univariate.parametric.fitters._truncated_bounds import (
    TruncatedBounds,
    _Held,
    _life,
    _Region,
    _shape,
    _standard,
)

#: How near to the level (over the units) a peak is not told from it
_NEAR = 1e-11


class Range(NamedTuple):
    """Values that the test keeps, all those between the two ends."""

    lower: float
    upper: float
    #: Whether each end was shown to be one: no member has the values next to
    #: it on the other side
    told: tuple[bool, bool]
    #: The numbers of the peaks whose value is in it, 0 for the fit
    peaks: tuple[int, ...]
    #: Two values between which all were shown to be kept
    sure: tuple[float, float]

    @property
    def checked(self) -> bool:
        """Whether all of it was shown."""
        return all(self.told) and self.sure == (self.lower, self.upper)


class EveryRange:
    """The ranges of a fitted Weibull. ``peaks`` are the other peaks,
    ``(alpha, beta)`` each."""

    def __init__(
        self, own: TruncatedBounds, peaks: Sequence[tuple[float, float]]
    ) -> None:
        self.own = own
        self.places = [(own.b, own.phi)]
        for alpha, beta in peaks:
            log = float(np.log(alpha / own.data.unit))
            self.places.append((float(beta), -float(beta) * log))
        self.heights = [own.look.at(*place).value for place in self.places]
        self.regions: dict[Any, _Region] = {}

    def of(self, crit: float, held: _Held) -> tuple[list[Range], bool]:
        """The ranges, the fit's own first, and whether every one is known to
        be among them."""
        edge, level = self.own.edge(crit)
        near = _NEAR * (1.0 + abs(level) + self.own.look.units)
        starts: list[Any] = []
        told = edge.told
        for k, (place, height) in enumerate(zip(self.places, self.heights)):
            if height > level + near:
                starts.append(place)
            elif height > level - near or not np.isfinite(height):
                # (a range of next to no width, or none; or a peak whose
                # height is not known here)
                told = False
        starts += [n for n in map(edge.near, edge.arcs) if n is not None]
        found: list[tuple[Any, float, Range]] = []

        def about(start: Any, value: float, rest: list) -> None:
            one = self._about(crit, held, start, value, [r for *_, r in rest])
            found.append((start, value, one))

        for start in starts:
            value = float(held.read(*start[-2:])[0])
            if not any(
                r.checked and r.lower <= value <= r.upper for *_, r in found
            ):
                about(start, value, found)
        # (an end that was shown since can be on the way to one that was not)
        for _ in range(len(found)):
            start, value, one = found.pop(0)
            over = _ends([r for *_, r in found])
            if one.checked or not any(one.lower < v < one.upper for v in over):
                found.append((start, value, one))
            else:
                about(start, value, list(found))
        out = _joined([r for *_, r in found])
        return [self._named(r, held, level) for r in out], told

    def _about(
        self,
        crit: float,
        held: _Held,
        start: Any,
        value: float,
        others: Sequence[Range],
    ) -> Range:
        """The range about a member, whose value is given. No value next to an
        end of one of the ``others`` that was shown is kept."""
        name = crit, start[-2:]
        with np.errstate(all="ignore"):
            if name not in self.regions:
                self.regions[name] = _Region(self.own, crit, start)
            region = self.regions[name]
            ends, told = [], []
            for way in (-1.0, 1.0):
                past = [way * (end - value) for end in _ends(others)]
                stop = min((v for v in past if v > 0), default=np.inf)
                end, shown = region.reach(held, way, value + way * stop)
                # (at least as far as the member that is known)
                ends.append(value if np.isnan(end) else end)
                told.append(shown)
        low, high = ends
        sure = low if told[0] else value, high if told[1] else value
        return Range(low, high, (told[0], told[1]), (), sure)

    def _named(self, one: Range, held: _Held, level: float) -> Range:
        inside = [
            k
            for k, (place, height) in enumerate(zip(self.places, self.heights))
            if height > level
            and one.lower <= held.read(*place)[0] <= one.upper
        ]
        return one._replace(peaks=tuple(inside))


def _ends(ranges: Sequence[Range]) -> list[float]:
    """The ends that were shown."""
    each = [(r.lower, r.told[0]) for r in ranges]
    each += [(r.upper, r.told[1]) for r in ranges]
    return [end for end, told in each if told and np.isfinite(end)]


def _joined(ranges: Sequence[Range]) -> list[Range]:
    """The ranges, those that overlap put together."""
    out: list[Range] = []
    for one in ranges:
        apart, place = [], len(out)
        for k, other in enumerate(out):
            if _are_apart(one, other):
                apart.append(other)
            else:
                place = min(place, k)
                one = _together(other, one)
        out = [*apart[:place], one, *apart[place:]]
    return out


def _are_apart(one: Range, two: Range) -> bool:
    """Whether the values that are known to be in the one are not in the
    other: past its end, or past one that was shown of the other."""
    if one.upper < two.lower or two.upper < one.lower:
        return True
    return any(
        (a.told[0] and b.sure[1] < a.lower)
        or (a.told[1] and b.sure[0] > a.upper)
        for a, b in ((one, two), (two, one))
    )


def _together(one: Range, two: Range) -> Range:
    """Two ranges that overlap as one."""
    both = one, two
    lower = [r.lower for r in both if r.told[0]]
    upper = [r.upper for r in both if r.told[1]]
    low = max(lower, default=min(r.lower for r in both))
    high = min(upper, default=max(r.upper for r in both))
    sure = one.sure
    if max(r.sure[0] for r in both) <= min(r.sure[1] for r in both):
        sure = (min(r.sure[0] for r in both), max(r.sure[1] for r in both))
        sure = max(sure[0], low), min(sure[1], high)
    return Range(low, high, (bool(lower), bool(upper)), (), sure)


def of_function(on: str, age: float) -> Callable[[Any], _Held]:
    return lambda data: _standard(data, age / data.unit)


def of_life(share: float) -> Callable[[Any], _Held]:
    return lambda data: _life(data, float(np.log(-np.log1p(-share))))


of_shape = _shape
