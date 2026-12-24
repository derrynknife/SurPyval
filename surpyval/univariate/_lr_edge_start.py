"""The search for a likelihood-ratio bound on a function that is at an edge
of its range at the estimate (``EdgeStartSearch``)."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval._likelihood_ratio.search import PsiBoundSearch

#: How close two answers are taken as the same, of the answer beyond 1: as
#: the shared search does.
_SAME = 1e-6


class EdgeStartSearch(PsiBoundSearch):
    """``PsiBoundSearch`` for a function that is at an edge of its range
    at the estimate but not over the whole likelihood region, where the
    search it extends gives the edge for both bounds.

    The survival at a time before the estimated offset is 1 at the estimate
    (its logit is infinite), and below 1 wherever the region holds an
    offset below that time; past a ``Uniform``'s estimated end it is 0, and
    above 0 where the region holds a later end; the mean of a log-logistic
    life is infinite where the estimate of its shape is at most 1, and
    finite where the region holds a larger one (#2040).

    The bound on the side away from the edge is searched as usual, from a
    point of the region found so far (the parameters' walks and the traced
    boundary) where the function is inside its range; the side at the edge
    is the edge. It is searched from two of them, and the further answer
    kept: the point of least deviance, and the one where the function is
    most extreme on that side. Where the region holds the other edge too
    (a ``Weibull``'s hazard at time 0, infinite for a shape below 1 and 0
    for one above it), that is the other bound. Where no point of the
    region found has the function anywhere but at the estimate's edge, both
    bounds are that edge.

    (From the most extreme point alone, a limited-failure Weibull's 95%
    lower bound on the median, with 41% of the units estimated to fail,
    was 11.87 for 5.34: that point had all of them failing, where neither
    the likelihood nor the quantile changes with the share in its search
    coordinate, so the search stayed there.)

    A function that jumps to the edge, not one that reaches it (a
    ``Uniform``'s density, ``1 / (b - a)`` up to ``b`` and 0 past it), can
    be most extreme where it jumps, inside the region, where neither the
    search nor the check after it looks. The last point inside its range
    on the way to the estimate is the bound where it is beyond the
    search's, and the side is then unsettled (``warn_unsettled``): it is a
    point of the region, not shown to be the extreme.

    A function past the end of its scale at the estimate, short of the edge
    (a survival of 1e-310, where the scale ends at the smallest normal
    double, 2.2e-308), is at that edge as far as a search on the scale can
    tell: where the usual one finds no answer there, this one looks from
    elsewhere in the region too.
    """

    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        #: The sides whose bound was too large to settle (``_along_boundary``)
        self.too_large: set[float] = set()

    def run(
        self,
        want_lower: bool,
        want_upper: bool,
        seeds: list[list[npt.NDArray]],
        trace: list[npt.NDArray] | None,
    ) -> tuple[float, float]:
        psi_hat = self.psi_of(self.theta_of(self.u_hat))
        if not np.isinf(psi_hat):
            usual = super().run(want_lower, want_upper, seeds, trace)
            lost = (want_lower and np.isnan(usual[0])) or (
                want_upper and np.isnan(usual[1])
            )
            if not lost or not (
                psi_hat < self.ends[0] or psi_hat > self.ends[1]
            ):
                return usual
            psi_hat = -np.inf if psi_hat < self.ends[0] else np.inf
        side = 1.0 if psi_hat > 0 else -1.0
        out = [psi_hat if want_lower else np.nan] + [
            psi_hat if want_upper else np.nan
        ]
        away = 0 if side > 0 else 1
        if not (want_lower, want_upper)[away]:
            return out[0], out[1]
        starts, other_edge = self._starts(side, seeds, trace)
        if other_edge:
            out[away] = -psi_hat
        if other_edge or not starts:
            return out[0], out[1]
        found: list[tuple[float, bool]] = []
        for start in starts:
            search = type(self)(
                self.model,
                self.psi_of,
                self.free,
                self.crit,
                self.ends,
                self.box,
            )
            search.u_hat = start
            bound = search.run(away == 0, away == 1, seeds, trace)[away]
            self.too_large |= search.too_large
            bound = search._or_at_the_jump(bound, -side, start, self.u_hat)
            found.append((bound, bool(search.unsettled_sides)))
        reached = [bound for bound, _ in found if not np.isnan(bound)]
        if not reached:
            out[away] = np.nan
            return out[0], out[1]
        out[away] = best = min(reached) if side > 0 else max(reached)
        if all(
            unsettled
            for bound, unsettled in found
            if bound == best
            or abs(bound - best) <= _SAME * max(1.0, abs(best))
        ):
            self.unsettled_sides.add(-side)
        return out[0], out[1]

    def _starts(
        self,
        side: float,
        seeds: list[list[npt.NDArray]],
        trace: list[npt.NDArray] | None,
    ) -> tuple[list[npt.NDArray], bool]:
        """The points of the region found so far to search from: of those
        with the function inside its scale, the one of least deviance, and
        the one where it is furthest from the edge on ``side`` (1 upper, -1
        lower), if that is another; the latter alone where one parameter is
        free. And whether the function is at its other edge at one of them,
        which is then the bound on that side."""
        points = [u for group in seeds for u in group] + list(trace or [])
        if len(self.free) == 1:
            # (the region is the parameter's interval, which may have been
            # found without a walk)
            points += [
                self.u_hat + s * (end - self.u_hat)
                for end in self.box[0]
                if end is not None
                for s in (0.25, 0.5, 0.75, 1 - 1e-6)
            ]
        inside = []
        with np.errstate(all="ignore"):
            for u in points:
                u = np.asarray(self.model._lr_start(u, self.box), dtype=float)
                psi, deviance = self.psi_of(self.theta_of(u)), self.dev_u(u)
                if not deviance <= self.crit:
                    continue
                if psi == -side * np.inf:
                    return [], True
                if self.ends[0] <= psi <= self.ends[1]:
                    inside.append((float(deviance), side * float(psi), u))
        if not inside:
            return [], False
        first = min(inside, key=lambda k: k[0])
        second = min(inside, key=lambda k: k[1])
        if second is first or len(self.free) == 1:
            return [second[2]], False
        return [first[2], second[2]], False

    def _along_boundary(
        self, direction: float, x: npt.NDArray
    ) -> npt.NDArray | None:
        """``PsiBoundSearch._along_boundary``, or ``None``, no further point,
        where the function is so large that its square is past the largest
        double (a ``Normal``'s quantile, on its own scale, with the scale
        run off): Python raises for that, where numpy gives infinity. The
        answer then stays as the search found it, and is not confirmed
        (``too_large``): a call that raised must not end in a silent number."""
        try:
            return super()._along_boundary(direction, x)
        except OverflowError:
            self.too_large.add(direction)
            self.unsettled_sides.add(direction)
            return None

    def _or_at_the_jump(
        self,
        bound: float,
        direction: float,
        start: npt.NDArray,
        at_fit: npt.NDArray,
    ) -> float:
        """``bound``, the search's answer on the side ``direction`` (-1
        lower, 1 upper), or the function at the last point inside its range
        from ``start`` to the estimate ``at_fit``, where that is a point of
        the region beyond it."""
        start = np.asarray(start, dtype=float)
        low, high = np.minimum(start, at_fit), np.maximum(start, at_fit)
        if not (np.isfinite(bound) and np.all(np.isfinite(high - low))):
            return bound

        def on_the_way(s: float) -> npt.NDArray:
            # (kept between the two points: a rounding error past a limit
            # of the parameters is outside the region)
            return np.clip(start + s * (at_fit - start), low, high)

        inside, outside = 0.0, 1.0
        with np.errstate(all="ignore"):
            for _ in range(53):
                mid = 0.5 * (inside + outside)
                # (not psi_u, which gives the end of the scale at the edge)
                if np.isfinite(self.psi_of(self.theta_of(on_the_way(mid)))):
                    inside = mid
                else:
                    outside = mid
            u = on_the_way(inside)
            psi = self.psi_u(u)
            if (
                direction * (psi - bound) > 1e-9 * max(1.0, abs(bound))
                and self.dev_u(u) <= self.crit
            ):
                self.unsettled_sides.add(direction)
                return float(psi)
        return bound
