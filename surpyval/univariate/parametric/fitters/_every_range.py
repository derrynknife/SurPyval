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
    _Left,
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
    #: Whether each end was shown to be one
    told: tuple[bool, bool]
    #: The numbers of the peaks whose value is in it, 0 for the fit
    peaks: tuple[int, ...]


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
            elif height > level - near:
                # (a range of next to no width, or none)
                told = False
        starts += [n for n in map(edge.near, edge.arcs) if n is not None]
        out: list[Range] = []
        for start in starts:
            value = held.read(*start[-2:])[0]
            if any(r.lower <= value <= r.upper for r in out):
                continue
            one = self._about(crit, held, start, value)
            out = _joined(out, one)
        return [self._named(r, held, level) for r in out], told

    def _about(
        self, crit: float, held: _Held, start: Any, value: float
    ) -> Range:
        """The range about a member, whose value is given."""
        name = crit, start[-2:]
        with np.errstate(all="ignore"):
            if name not in self.regions:
                self.regions[name] = _Region(self.own, crit, start)
            region = self.regions[name]
            ends, told = [], []
            for way in (-1.0, 1.0):
                try:
                    end, shown = region.end(held, way)[0], True
                except (_Left, ValueError):
                    # (at least as far as the member that is known)
                    end, shown = region.found(held, way), False
                    end = value if np.isnan(end) else end
                ends.append(end)
                told.append(shown)
        return Range(ends[0], ends[1], (told[0], told[1]), ())

    def _named(self, one: Range, held: _Held, level: float) -> Range:
        inside = [
            k
            for k, (place, height) in enumerate(zip(self.places, self.heights))
            if height > level
            and one.lower <= held.read(*place)[0] <= one.upper
        ]
        return one._replace(peaks=tuple(inside))


def _joined(ranges: list[Range], one: Range) -> list[Range]:
    """``ranges`` and another, which is put together with those that it
    overlaps."""
    out = []
    place = len(ranges)
    for k, other in enumerate(ranges):
        if other.upper < one.lower or one.upper < other.lower:
            out.append(other)
            continue
        place = min(place, k)
        low = min((one, other), key=lambda r: r.lower)
        high = max((one, other), key=lambda r: r.upper)
        one = Range(low.lower, high.upper, (low.told[0], high.told[1]), ())
    out.insert(place, one)
    return out


def of_function(on: str, age: float) -> Callable[[Any], _Held]:
    return lambda data: _standard(data, age / data.unit)


def of_life(share: float) -> Callable[[Any], _Held]:
    return lambda data: _life(data, float(np.log(-np.log1p(-share))))


of_shape = _shape
