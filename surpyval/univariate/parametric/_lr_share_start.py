"""The search for a likelihood-ratio bound on a quantile past the share of
units estimated to fail (``ShareStartSearch``)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize

from surpyval._likelihood_ratio.check import side_confirmed
from surpyval._likelihood_ratio.search import LRPath
from surpyval.univariate._lr_edge_start import EdgeStartSearch
from surpyval.univariate.parametric._function_check import KNOWN as _KNOWN
from surpyval.univariate.parametric._function_check import _window_error

#: A share estimated below this is next to 0. No sample with a failure in it
#: has one, but where the failures are right truncated: the likelihood is
#: then all but level in the share.
_NEXT_TO_0 = 1e-4
#: The shares the region is looked through at, and how far each other
#: parameter is taken there towards the ends of its own interval.
_SHARES = (0.001, 0.01, *np.arange(0.05, 0.96, 0.05), 0.99, 1 - 1e-6)
_PART_WAY = (0.02, 0.1, 0.25, 0.5, 0.75, 1 - 1e-6)
#: And from the estimate, to be just beside it.
_BESIDE = (1e-12, 1e-9, 1e-6, 1e-3)
#: The searches are started from the best point in each of so many bands of
#: the share, and an answer counts as further out by more than ``_FURTHER``.
_BANDS, _FURTHER = 6, 1e-7
#: How often, and how far below an answer, the region is looked for past it
#: (``ShareStartSearch._just_past``): at how many shares, at what values of
#: the parameter that is not solved for, and how far out the other is taken.
_AGAIN, _PAST, _SHARES_PAST = 5, 1e-2, 11
_SHAPES = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
_FAR = 705.0
#: The log of a lower bound that stands for 0.
_TINY = -230.0
#: How many times the size of the data a bound is that stands for no end.
_HUGE = 1e6
#: The points of a line that are looked at to see that it is in the region.
_ON_THE_LINE = np.linspace(0.0, 1.0, 17)[1:-1]


class ShareStartSearch(EdgeStartSearch):
    """``EdgeStartSearch``, which for a quantile of a limited-failure model
    looks for its lower end over every share the region holds.

    A quantile past the estimated share is infinite, and finite where the
    region holds a larger share. With failures seen only up to a time
    (right truncated) the likelihood can be all but level in the share, and
    its estimate next to 0: the walks of the other parameters stay there, so
    none of their points has the quantile finite, or the few that do are far
    from where it is least. On 15 lives both bounds on the time by which 40%
    fail were infinite, where the lower one is 6.70, and on 25 others the
    lower one was 110.89 for 18.27 (#2043).
    """

    def run(
        self,
        want_lower: bool,
        want_upper: bool,
        seeds: list[list[npt.NDArray]],
        trace: list[npt.NDArray] | None,
    ) -> tuple[float, float]:
        found = self._found(want_lower, want_upper, seeds, trace)
        if getattr(self.model, "_p_idx", None) in self.free:
            for side, bound in zip((-1.0, 1.0), found):
                if self._run_off(bound):
                    self.unsettled_sides.add(side)
        return found

    def _run_off(self, bound: float) -> bool:
        """Whether a bound on a function's own scale (a ``Normal``'s quantile)
        is so far from the data that it stands for no end: the search stops
        somewhere on the way, at a number that depends on the machine."""
        low, high = self.ends
        # (an end of the scale is infinity, an answer)
        if low > -1e3 or not low < bound < high:
            return False
        x = np.asarray(self.model.surv_data.x, dtype=float)
        size = np.max(np.abs(x[np.isfinite(x)]), initial=1.0)
        return bool(abs(bound) > _HUGE * size)

    def _found(
        self,
        want_lower: bool,
        want_upper: bool,
        seeds: list[list[npt.NDArray]],
        trace: list[npt.NDArray] | None,
    ) -> tuple[float, float]:
        lower, upper = super().run(want_lower, want_upper, seeds, trace)
        at = getattr(self.model, "_p_idx", None)
        if (
            not want_lower
            or at not in self.free
            or not np.array_equal(self.u_hat, self._at_the_fit())
            or self.psi_of(self.theta_of(self.u_hat)) != np.inf
            or not (lower == np.inf or self.theta_hat[at] < _NEXT_TO_0)
        ):
            return lower, upper
        with np.errstate(all="ignore"):
            return self._over_the_shares(lower, seeds), upper

    def _at_the_fit(self) -> npt.NDArray:
        return np.array(
            [self.coords[j].to_u(self.theta_hat[j]) for j in self.free]
        )

    def _over_the_shares(
        self, answer: float, seeds: list[list[npt.NDArray]]
    ) -> float:
        """The lower bound ``answer``, or the lower one found from the points
        of the region at each share (``_at_the_shares``); its side is
        unsettled where the check after the search does not confirm it."""
        if answer == np.inf and not self._a_share_reaches():
            return answer
        points, apart = self._at_the_shares(seeds)
        finite: list[tuple[float, float, npt.NDArray]] = []
        for u, origin in points:
            psi = self.psi_of(self.theta_of(u))
            if psi < self.ends[0]:
                if self._line_inside(origin, u):
                    # (0, or as near to it as the scale goes)
                    self.unsettled_sides.discard(-1.0)
                    return -np.inf
            elif psi <= self.ends[1]:
                share = float(self.theta_of(u)[self.model._p_idx])
                finite.append((share, float(psi), u))
        best = answer
        best_u: npt.NDArray | None = None
        if finite:
            shares = np.array([f[0] for f in finite])
            edges = np.linspace(shares.min(), shares.max(), _BANDS + 1)[1:-1]
            band = np.searchsorted(edges, shares)
            for b in np.unique(band):
                of_band = [f for f, i in zip(finite, band) if i == b]
                at = min(of_band, key=lambda f: f[1])[2]
                psi, u = self._least_from(at)
                further = _FURTHER * max(1.0, abs(psi))
                if psi < best - further and self._line_inside(at, u):
                    best, best_u = psi, u
        for _ in range(_AGAIN):
            # (the region can hold the quantile there in another valley)
            start = self._just_past(best)
            if start is None:
                break
            psi, u = self._least_from(start)
            if psi >= best:
                break
            best, best_u = psi, u
            if self._as_good_as_0(best):
                break
        if best_u is None:
            if answer == np.inf and any(
                np.isfinite(self.psi_of(self.theta_of(u))) for u in apart
            ):
                self.unsettled_sides.add(-1.0)
            return answer
        if self._as_good_as_0(best):
            self.unsettled_sides.discard(-1.0)
            return -np.inf
        self.known.append((best, best_u))
        self.psi_hat = best if not np.isfinite(self.psi_hat) else self.psi_hat
        best = self.settle(-1.0, best)
        if -1.0 not in self.too_large and side_confirmed(self, -1.0, best):
            self.unsettled_sides.discard(-1.0)
        else:
            self.unsettled_sides.add(-1.0)
        return best

    def _a_share_reaches(self) -> bool:
        """Whether the quantile is finite with the share at the upper end of
        its own interval: where it is not, no share of the region has it so,
        and an infinite lower end is right."""
        k = self.free.index(self.model._p_idx)
        at = np.array(self.u_hat, dtype=float)
        most = self.box[k][1]
        end = self.free_coords[k].to_u(1 - 1e-6)
        at[k] = end if most is None else min(most, end)
        # (beside the estimate too, whose scale can be 0 or infinite to
        # rounding in the search's coordinates)
        beside = self._towards_the_ends(at, k, _BESIDE + _PART_WAY)
        return any(
            self.psi_of(self.theta_of(u)) != np.inf for u in (at, *beside)
        )

    def _as_good_as_0(self, psi: float) -> bool:
        """Whether a bound on the log scale is at its end, or so far down the
        valley of a shape going to 0 that the end alone stops it."""
        return psi <= self.ends[0] or (self.ends[0] > -1e3 and psi < _TINY)

    def _just_past(self, answer: float) -> npt.NDArray | None:
        """A point of the region with the function a little below ``answer``
        (or, for an infinite one, at the value it has near the data), looked
        for over the shares and the shapes; ``None`` where there is none.

        A family can tend to a simpler law as its shape goes to 0, with the
        scale as many powers of ten away: no walk or line leads there, and it
        holds the function at any value at nearly the same deviance."""
        model = self.model
        core = [self.free.index(j) for j in model._core_idx if j in self.free]
        if len(core) != 2 or model._gamma_idx is not None:
            return None
        k = self.free.index(model._p_idx)
        value = answer
        if answer == np.inf:
            at = np.array(self.u_hat, dtype=float)
            at[k] = self.free_coords[k].to_u(1 - 1e-6)
            value = self.psi_of(self.theta_of(at))
            if not np.isfinite(value):
                return None
        else:
            value -= _PAST * max(1.0, abs(answer))
        found: list[tuple[float, npt.NDArray]] = []
        for share in np.linspace(0.05, 1 - 1e-6, _SHARES_PAST):
            if share <= self.theta_hat[model._p_idx]:
                continue
            for j, other in (core, core[::-1]):
                for shape in _SHAPES:
                    u = np.array(self.u_hat, dtype=float)
                    u[k] = self.free_coords[k].to_u(share)
                    u[other] = self.free_coords[other].to_u(shape)
                    at_value = self._solved(u, j, value)
                    if at_value is not None:
                        found.append((float(self.dev_u(at_value)), at_value))
        found = [f for f in found if np.isfinite(f[0])]
        for deviance, u in sorted(found, key=lambda f: f[0])[:3]:
            if self._holds(u):
                return u
            _, best = self.solve(value, [u])
            if (
                best is not None
                and abs(self.psi_u(best) - value) < 0.5 * _PAST
                and self._holds(best)
            ):
                return best
        return None

    def _solved(
        self, u: npt.NDArray, j: int, value: float
    ) -> npt.NDArray | None:
        """``u`` with coordinate ``j`` where the function is ``value``."""
        low, high = self.free_coords[j].ends
        low, high = max(low, -_FAR), min(high, _FAR)
        at = np.array(u, dtype=float)

        def over(v: float) -> float:
            at[j] = v
            return self.psi_of(self.theta_of(at)) - value

        a, b = over(low), over(high)
        if np.isnan(a) or np.isnan(b) or not a * b < 0:
            return None
        for _ in range(60):
            middle = 0.5 * (low + high)
            m = over(middle)
            if np.isnan(m):
                return None
            if m * a > 0:
                low, a = middle, m
            else:
                high = middle
            if high - low < 1e-10 * max(1.0, abs(low)):
                break
        at[j] = middle
        return at

    def _least_from(self, start: npt.NDArray) -> tuple[float, npt.NDArray]:
        """The least of the function over the region from ``start``, a point
        of it, and where that is."""
        scale = np.ones(len(start)) if self.scale is None else self.scale
        scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
        scale = np.minimum(scale, 1.0)

        def to_u(z: npt.NDArray) -> npt.NDArray:
            return self.model._lr_start(start + scale * z, self.box)

        best, at = self.psi_u(start), start
        z = np.zeros(len(start))
        for _ in range(3):
            try:
                found = minimize(
                    lambda z: self.psi_u(to_u(z)),
                    z,
                    method="SLSQP",
                    constraints=[
                        {
                            "type": "ineq",
                            "fun": lambda z: self.crit - self.dev_u(to_u(z)),
                        }
                    ],
                    options={"ftol": 1e-12, "maxiter": 100},
                )
            except (ValueError, np.linalg.LinAlgError):
                break
            if not np.all(np.isfinite(found.x)):
                break
            u = to_u(found.x)
            if not self.dev_u(u) <= self.crit:
                back = self.onto_boundary(at, u, self.crit)
                if back is None:
                    break
                u = back
            psi = self.psi_u(u)
            if not psi < best - _FURTHER * max(1.0, abs(best)):
                if psi < best:
                    best, at = psi, u
                break
            best, at = psi, u
            z = (u - start) / scale
        return float(best), at

    def _line_inside(self, a: npt.NDArray, b: npt.NDArray) -> bool:
        """Whether the straight line from ``a`` to ``b`` is in the region."""
        return self._holds(b) and all(
            self.dev_u(a + f * (b - a)) <= self.crit for f in _ON_THE_LINE
        )

    def _holds(self, u: npt.NDArray) -> bool:
        """Whether the region holds ``u``, and its likelihood is known there:
        next to a shape of 0 the probability of a window is a difference that
        has lost its digits, and a drop of 7.99 was read as 4.24."""
        if not self.dev_u(u) <= self.crit:
            return False
        core, gamma, _, _ = self.model._split(self.theta_of(u))
        error = _window_error(
            self.model.dist, self.model.surv_data, core, float(gamma)
        )
        return error <= _KNOWN

    def _at_the_shares(
        self, seeds: list[list[npt.NDArray]]
    ) -> tuple[list[tuple[npt.NDArray, npt.NDArray]], list[npt.NDArray]]:
        """Points of the region at each of ``_SHARES`` above the estimate,
        each with the point of it that it was taken from: the best fit with
        the share held there, followed from the estimate for as long as it
        is inside; that with one other parameter taken part of the way to an
        end of its interval; and the walks' points (``seeds``) with the
        share moved. And the best fits that are inside again beyond a share
        whose best is not, which are in no piece known to hold the estimate.
        Kept for the level: they are the same for every quantile."""
        model = self.model
        kept = model.__dict__.setdefault("_lr_at_shares", {})
        key = (self.theta_hat.tobytes(), tuple(self.free), float(self.crit))
        if key in kept:
            return kept[key]
        index = model._p_idx
        k = self.free.index(index)
        coord = self.free_coords[k]
        walks = [np.asarray(u, dtype=float) for group in seeds for u in group]
        # (an estimate next to the edge of its space can be on it to rounding
        # in the search's coordinates, where there is no likelihood)
        at_fit = np.asarray(self.u_hat, dtype=float)
        walks += [at_fit, *self._towards_the_ends(at_fit, k, _BESIDE)]
        walks = [u for u in walks if self._holds(u)]
        points: list[tuple[npt.NDArray, npt.NDArray]] = []
        apart: list[npt.NDArray] = []
        path = LRPath()
        before = np.asarray(self.u_hat, dtype=float)
        joined = True
        for share in _SHARES:
            if not share > self.theta_hat[index]:
                continue
            w = coord.to_u(share)
            for u in walks:
                moved = np.array(u)
                moved[k] = w
                if self._holds(moved):
                    points.append((moved, u))
            solved = len(path.w)
            nll = model._profile_neg_ll(index, share, path=path)
            if len(path.w) == solved or not np.isfinite(nll):
                joined = False
                continue
            best = np.insert(np.asarray(path.u[-1], dtype=float), k, w)
            if not self._holds(best):
                joined = False
                continue
            if not joined:
                apart.append(best)
                continue
            points.append((best, before))
            before = best
            points += [
                (moved, best)
                for moved in self._towards_the_ends(best, k, _PART_WAY)
                if self._holds(moved)
            ]
        kept[key] = points, apart
        return kept[key]

    def _towards_the_ends(
        self, u: npt.NDArray, but: int, parts: tuple[float, ...]
    ) -> list[npt.NDArray]:
        """``u`` with one parameter, any ``but`` that one, taken each of
        ``parts`` of the way to each end of its interval."""
        out = []
        for j, ends in enumerate(self.box):
            for end in ends:
                if j == but or end is None or not np.isfinite(end):
                    continue
                for part in parts:
                    moved = np.array(u, dtype=float)
                    moved[j] += part * (end - moved[j])
                    out.append(moved)
        return out
