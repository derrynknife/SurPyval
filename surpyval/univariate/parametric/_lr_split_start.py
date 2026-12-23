"""The search for a likelihood-ratio bound on a function from where two
parameters that are alike are parted (``SplitStartSearch``)."""

from __future__ import annotations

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

    Once a side has its answer, it is searched for again from the estimate
    and from that answer with the two parted, then from what that finds,
    until it finds no more. Each end so found is a point of the region, and
    is the bound where it is beyond the answer.
    """

    def solve_side(self, direction: float) -> float:
        answer = super().solve_side(direction)
        splits = getattr(getattr(self.model, "dist", None), "_lr_splits", None)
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
        """The extreme that the search from ``theta``, the parameters at
        ``u`` parted, finds, and where, or ``None``. (The start is brought
        back towards ``u``, a point of the region, until it is one.)"""
        to = [c.to_u(theta[j]) for c, j in zip(self.free_coords, self.free)]
        start = self.model._lr_start(np.array(to), self.box)
        for _ in range(10):
            if self.dev_u(start) <= self.crit:
                break
            start = 0.5 * (start + u)
        else:
            return None
        x = self.extreme(direction, start, self.crit)
        if x is not None and not self.dev_u(x) <= self.crit:
            outside = x
            x = self.back_onto_boundary(outside, self.crit)
            if x is None:
                x = self.onto_boundary(start, outside, self.crit)
        if x is None or not np.isfinite(self.psi_u(x)):
            return None
        return self.psi_u(x), x
