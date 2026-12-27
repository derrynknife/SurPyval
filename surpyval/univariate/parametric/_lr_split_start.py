"""The search for a likelihood-ratio bound on a function from where two
parameters that are alike are parted (``SplitStartSearch``)."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.univariate._lr_edge_start import EdgeStartSearch

#: How many times the search starts again from its own answer, parted.
_ROUNDS = 5


class SplitStartSearch(EdgeStartSearch):
    """``EdgeStartSearch`` that starts again with parameters that are
    alike parted, or one that has run off brought back, for a family that
    says how (``dist._lr_splits``).

    The rates of a ``Hypoexponential``'s stages can be exchanged, so where
    two are equal the likelihood and every function of the life have no
    slope along the line that parts them. A search that comes to such a
    point stays on it, and so does the check after it, though the region's
    extreme can be where the two differ: a three-stage fit with three equal
    rates gave a 99% lower bound on ``sf(5)`` of 0.61429 where the region
    has 0.60864 (#1993). There is no slope either where a stage takes no
    time, its rate having run off, and the family says how to bring it back.

    On truncated data a family can give members far from the point as well
    (``dist._lr_far_members``), where another fit about as good goes further:
    the 95% lower bound on a survival of 120 draws of a ``Beta4`` was 0.492,
    of fits with an end of the support near the data, where those with it
    further off reach 0.470 (#2043).

    Once a side has its answer, it is searched for again from the estimate
    and from that answer with the two parted, then from what that finds,
    until it finds no more. Each end so found is a point of the region, and
    is the bound where it is beyond the answer.
    """

    #: Whether the members to start again from are far ones
    _far = False

    def solve_side(self, direction: float) -> float:
        answer = super().solve_side(direction)
        splits = self._other_members()
        if splits is None or not np.isfinite(answer):
            return answer
        starts = [self.u_hat]
        if self.settled_at is not None:
            starts.append(self.settled_at)
        end: tuple[float, npt.NDArray] | None = None
        for _ in range(_ROUNDS):
            found = [
                at
                for u in starts
                for theta in splits(self.theta_of(u))
                if (at := self._end_from(direction, u, theta)) is not None
            ]
            if not found:
                break
            best = max(found, key=lambda at: direction * at[0])
            if end is not None and not self._beyond(direction, best, end[0]):
                break
            end, starts = best, [best[1]]
        if end is None or not self._beyond(direction, end, answer):
            return answer
        self.known.append(end)
        return self.settle(direction, end[0])

    def _other_members(self) -> Any:
        """The function of the parameters that gives the members to start
        again from, or ``None``."""
        dist = getattr(self.model, "dist", None)
        splits = getattr(dist, "_lr_splits", None)
        far = getattr(dist, "_lr_far_members", None)
        self._far = (
            splits is None
            and far is not None
            and self.model._lr_problem().truncated()
        )
        return far if self._far else splits

    @staticmethod
    def _beyond(
        direction: float, end: tuple[float, npt.NDArray], answer: float
    ) -> bool:
        """Whether ``end`` is further out than ``answer`` by more than the
        searches tell two answers apart by."""
        return direction * (end[0] - answer) > 1e-6 * max(1.0, abs(answer))

    def _end_from(
        self, direction: float, u: npt.NDArray, theta: npt.NDArray
    ) -> tuple[float, npt.NDArray] | None:
        """The extreme that the search from ``theta``, a member that the
        family gives for the parameters at ``u``, finds, and where, or
        ``None``. (The start is brought back towards ``u``, a point of the
        region, until it is one. A member far off is started from as it is
        as well: from an answer on the boundary the whole way to it can be
        outside the region, by 2e-6 to 0.003, and there was no start.)"""
        to = [c.to_u(theta[j]) for c, j in zip(self.free_coords, self.free)]
        member = self.model._lr_start(np.array(to), self.box)
        start = member
        starts = []
        for _ in range(10):
            if self.dev_u(start) <= self.crit:
                starts.append(start)
                break
            start = 0.5 * (start + u)
        if self._far and start is not member and self.dev_u(member) < np.inf:
            starts.append(member)
        ends = [
            end
            for at in starts
            if (end := self._extreme_from(direction, at)) is not None
        ]
        return max(ends, key=lambda end: direction * end[0], default=None)

    def _extreme_from(
        self, direction: float, start: npt.NDArray
    ) -> tuple[float, npt.NDArray] | None:
        """The extreme that the search from ``start`` finds, a point of the
        region, and where, or ``None``."""
        x = self.extreme(direction, start, self.crit)
        if x is not None and not self.dev_u(x) <= self.crit:
            outside = x
            x = self.back_onto_boundary(outside, self.crit)
            if x is None and self.dev_u(start) <= self.crit:
                x = self.onto_boundary(start, outside, self.crit)
        if x is None or not np.isfinite(self.psi_u(x)):
            return None
        return self.psi_u(x), x
