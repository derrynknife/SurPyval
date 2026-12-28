"""The likelihood-ratio region of a location and scale family, measured, where
the level allows an exponential law that the family tends to (``_lr_tails``).

Such a region has no end, and the shared searches run out along it: to spreads
of 1e15 times the data's range, where the chances of the data's windows have
lost their digits and a point far outside of the level is read as inside of it
(a survival of 1/e for 8e-5, with no word). It has two parameters only. Here
it is looked at all over, at spreads up to ``_WIDEST`` of the data's range,
where the digits hold; what is further out is the exponential laws' own, which
the members on the way to them (``_lr_tails._ways_out``) stand for.

- A parameter's side (:meth:`TailRegion.crossing`) is the first value, from the
  estimate, at which the least over the other parameter reaches the level.
- A function's bound (:meth:`TailRegion.extreme`) is its extreme over the
  region, within the box of the parameters' sides.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq, minimize, minimize_scalar

#: The largest spread looked at, in the data's ranges: a chance of a window is
#: then a difference of 1e-5 or more of its terms, good to 1e-10 or so
_WIDEST = 1e5
#: ... and the smallest
_NARROWEST = 1e-6
#: The most times of the data that the location is looked for around
_AROUND = 8
#: How many spreads the region is cut across at
_CUTS = 48
#: The most steps, each half as long again as the last, out to a crossing
_STEPS = 60
#: How many of the lowest places on a line are followed down
_VALLEYS = 3
#: A likelihood this far above the best there is is one that lost its digits
_ABOVE = 1e-6
#: How far, in deviance, a point may be past the level and still be on it
_ON_IT = 1e-9


class TailRegion:
    """The region of the plain two-parameter model of ``searches``, whose
    parameters are the location and the spread of the time, or (``log``) of
    its log; ``inverse`` where they are written as the scale of the time and
    one over the spread."""

    def __init__(self, searches: Any, log: bool, inverse: bool) -> None:
        self.searches, self.inverse = searches, inverse
        x = np.asarray(searches.surv_data.x, dtype=float).ravel()
        x = np.unique(x[np.isfinite(x) & ((x > 0) | (not log))])
        y = np.log(x) if log else x
        self.middle = float(np.median(y)) if y.size else 0.0
        self.wide = float(np.ptp(y)) if y.size else 0.0
        if y.size > _AROUND:
            y = np.quantile(y, np.linspace(0.0, 1.0, _AROUND))
        self.around = y
        self.best = float(searches._lr_reference_nll())
        self.at = self.of(np.asarray(searches.params, dtype=float))
        # (as far as a double holds the scale of a time)
        self.most = 700.0 if inverse else np.inf
        self._cut: dict[Any, tuple] = {}

    # -- the coordinates ----------------------------------------------------

    def of(self, theta: npt.NDArray) -> tuple[float, float]:
        """The location, and the log of the spread, of the parameters."""
        with np.errstate(all="ignore"):
            if self.inverse:
                return float(np.log(theta[0])), float(-np.log(theta[1]))
            return float(theta[0]), float(np.log(theta[1]))

    def theta(self, place: float, spread: float) -> npt.NDArray:
        """The parameters at a location and a log of the spread."""
        if self.inverse:
            return np.array([np.exp(place), np.exp(-spread)])
        return np.array([place, np.exp(spread)])

    def deviance(self, place: float, spread: float) -> float:
        """Twice what the log-likelihood falls short of the best there is."""
        nll = float(self.searches._lr_raw_neg_ll(self.theta(place, spread)))
        if not np.isfinite(nll) or nll < self.best - _ABOVE:
            return np.inf
        return 2.0 * (nll - self.best)

    def places(self, spread: float) -> npt.NDArray:
        """Where the location is looked for at a spread: around the data's
        times by that spread, and out to both sides by the data's range."""
        size = float(np.exp(spread))
        near = np.sinh(np.linspace(-6.5, 6.5, 27)) * size
        far = np.sinh(np.linspace(-14.0, 14.0, 57)) * self.wide
        out = [self.middle + far, *(t + near for t in self.around)]
        at = np.unique(np.concatenate(out))
        return at[np.abs(at) < self.most]

    def spreads(self, place: float) -> npt.NDArray:
        """The logs of the spread that are looked at at a location."""
        away = self.wide + abs(place - self.middle)
        top = np.log(min(3.0 * away, _WIDEST * self.wide))
        return np.linspace(np.log(_NARROWEST * self.wide), top, 90)

    # -- a parameter --------------------------------------------------------

    def _least(self, f: Callable[[float], float], at: npt.NDArray) -> float:
        """The least of ``f``, from the lowest of its places ``at``."""
        values = np.array([f(float(v)) for v in at])
        padded = np.r_[np.inf, values, np.inf]
        low = np.flatnonzero(
            np.isfinite(values)
            & (values <= padded[:-2])
            & (values <= padded[2:])
        )
        if not low.size:
            return float(np.min(values, initial=np.inf))
        best = float(np.min(values))
        for j in low[np.argsort(values[low])][:_VALLEYS]:
            a, b = at[max(j - 1, 0)], at[min(j + 1, at.size - 1)]
            found = minimize_scalar(
                f,
                bounds=(a, b),
                method="bounded",
                options={"xatol": 1e-9 * (b - a)},
            )
            best = min(best, float(found.fun))
        return best

    def profile(self, idx: int, value: float) -> float:
        """The least deviance with the location (``idx`` 0) or the log of the
        spread at ``value``."""
        with np.errstate(all="ignore"):
            if idx == 0:
                at = self.spreads(value)
                return self._least(lambda s: self.deviance(value, s), at)
            at = self.places(value)
            return self._least(lambda m: self.deviance(m, value), at)

    def crossing(self, idx: int, crit: float, way: float) -> float | None:
        """Where the profile of a coordinate first reaches ``crit``, below
        (``way`` -1) or above the estimate; ``None`` where that is not found
        while the digits hold."""
        start = self.at[idx]
        low, high = np.log(np.array([_NARROWEST, _WIDEST]) * self.wide)
        if idx == 0:
            low, high = -self.most, self.most
        unit = 1.0 if idx else self.wide

        def above(v: float) -> float:
            return min(self.profile(idx, v), 1e300) - crit

        at, step = start, 0.25 * unit
        if not low < at < high or not above(at) < 0:
            return None
        for _ in range(_STEPS):
            there = at + way * step
            if not low < there < high:
                return None
            if above(there) >= 0:
                break
            at, step = there, 1.5 * step
        else:
            return None
        points = np.linspace(at, there, 9)
        for a, b in zip(points, points[1:]):
            if above(b) >= 0:
                break
        root = float(brentq(above, a, b, xtol=1e-12 * unit, rtol=1e-14))
        hair = 1e-6 * unit
        if not all(abs(above(root + s * hair)) < 1e-3 for s in (-1, 1)):
            return None
        return root

    # -- a function ---------------------------------------------------------

    def _cuts(self, crit: float, box: tuple) -> tuple[list, list]:
        """Points of the region at ``crit`` within ``box`` (the least and the
        most of the location and of the log of the spread): those on its
        boundary, and those inside of it."""
        key = (float(crit), box)
        if key in self._cut:
            return self._cut[key]
        low, high = box[1]
        low = max(low, np.log(_NARROWEST * self.wide))
        high = min(high, np.log(_WIDEST * self.wide))
        edge, inside = [], []
        for s in np.unique(np.r_[np.linspace(low, high, _CUTS), self.at[1]]):
            at = self.places(s)
            ends = [v for v in (*box[0], self.at[0]) if np.isfinite(v)]
            at = np.unique(np.r_[at, ends])
            at = at[(at >= box[0][0]) & (at <= box[0][1])]
            d = np.array([self.deviance(float(m), float(s)) for m in at])
            allowed = d <= crit
            inside += [(float(m), float(s)) for m in at[allowed]]
            for k in np.flatnonzero(allowed[1:] != allowed[:-1]):
                a, b = float(at[k]), float(at[k + 1])

                def over(m: float, s: float = float(s)) -> float:
                    return min(self.deviance(m, s), 1e300) - crit

                root = float(brentq(over, a, b, xtol=1e-13 * abs(b - a)))
                edge.append((root, float(s)))
        self._cut[key] = edge, inside
        return edge, inside

    def extreme(
        self,
        psi: Callable[[npt.NDArray], float],
        crit: float,
        side: float,
        box: tuple,
        ways: list[list[npt.NDArray]],
    ) -> float | None:
        """The least (``side`` -1) or the most of ``psi`` over the region
        within ``box``, and over the last of the members on each of ``ways``;
        ``None`` where ``psi`` is a number nowhere."""

        def value(point: Any) -> float:
            v = side * float(psi(self.theta(*point)))
            return -np.inf if np.isnan(v) else v

        with np.errstate(all="ignore"):
            edge, inside = self._cuts(crit, box)
            points = edge + inside
            values = np.array([value(p) for p in points])
            far = [side * float(psi(way[-1])) for way in ways]
            top = max([v for v in far if not np.isnan(v)], default=-np.inf)
            if values.size:
                top = max(top, float(np.max(values)))
                for k in self._highest(points, values):
                    top = max(top, self._climbed(value, points[k], crit, box))
        return None if top == -np.inf and not np.any(far) else side * top

    def _highest(self, points: list, values: npt.NDArray) -> list[int]:
        """The places of the few highest points on cuts apart."""
        out: list[int] = []
        for k in np.argsort(-values)[:200]:
            if all(abs(points[k][1] - points[j][1]) > 1.0 for j in out):
                out.append(int(k))
            if len(out) == _VALLEYS:
                break
        return out

    def _climbed(
        self, value: Callable, point: tuple, crit: float, box: tuple
    ) -> float:
        """The highest of ``value`` that a climb from ``point`` along the
        region comes to."""
        start = np.array(point, dtype=float)
        # (the location in units of the spread there, or of the region's own
        # width where that is less)
        unit = np.array([min(np.exp(start[1]), 10.0 * self.wide), 1.0])
        best = value(start)
        size = max(abs(best), 1.0) if np.isfinite(best) else 1.0
        for _ in range(4):
            at = start

            def aim(u: npt.NDArray, at: npt.NDArray = at) -> float:
                v = value(at + unit * u)
                return -v / size if np.isfinite(v) else 1e10

            def room(u: npt.NDArray, at: npt.NDArray = at) -> float:
                d = self.deviance(*(at + unit * u))
                return crit - min(d, 1e10)

            limits = [
                ((lo - a) / w, (hi - a) / w)
                for (lo, hi), a, w in zip(box, at, unit)
            ]
            found = minimize(
                aim,
                np.zeros(2),
                method="SLSQP",
                jac="3-point",
                bounds=limits,
                constraints={"type": "ineq", "fun": room},
                options={"ftol": 1e-15, "maxiter": 100},
            )
            new = at + unit * found.x
            new = self._brought_back(new, unit, crit)
            if new is None:
                break
            there = value(new)
            if not there > best:
                break
            moved = there - best
            start, best = new, there
            if moved < 1e-9 * size:
                break
        return max(best, self._along(value, start, crit, box))

    def _along(
        self, value: Callable, point: npt.NDArray, crit: float, box: tuple
    ) -> float:
        """The highest of ``value`` along the level beside ``point`` on it: by
        the spread alone, the location being where the deviance is ``crit``.
        (A search with a constraint stops 1e-4 short on so thin a region.)"""
        place, spread = float(point[0]), float(point[1])
        best = value(point)
        size = min(float(np.exp(spread)), 10.0 * self.wide)
        hair = 1e-4 * size
        fall = [self.deviance(place + v, spread) for v in (-hair, hair)]
        if (
            abs(self.deviance(place, spread) - crit) > 1e-5
            or fall[0] == fall[1]
        ):
            return best
        out = 1.0 if fall[1] > fall[0] else -1.0

        def edge(s: float, near: float) -> float:
            def over(m: float) -> float:
                return min(self.deviance(m, s), 1e300) - crit

            way = out if over(near) < 0 else -out
            a, step = near, 1e-3 * size
            for _ in range(60):
                b = a + way * step
                if (over(b) < 0) != (way == out):
                    return float(
                        brentq(over, *sorted((a, b)), xtol=1e-14 * size)
                    )
                a, step = b, 2.0 * step
            return np.nan

        width = 0.1
        for _ in range(40):
            low = max(spread - width, box[1][0])
            high = min(spread + width, box[1][1])
            if not low < high:
                break

            def aim(s: float, near: float = place) -> float:
                m = edge(s, near)
                m = min(max(m, box[0][0]), box[0][1])
                v = value((m, s)) if np.isfinite(m) else -np.inf
                return -v if np.isfinite(v) else 1e300

            found = minimize_scalar(
                aim,
                bounds=(low, high),
                method="bounded",
                options={"xatol": 1e-9},
            )
            if not -found.fun >= best:
                break
            moved = abs(float(found.x) - spread)
            best, spread = float(-found.fun), float(found.x)
            place = edge(spread, place)
            if not np.isfinite(place) or moved < 0.5 * width:
                break
        return best

    def _brought_back(
        self, point: npt.NDArray, unit: npt.NDArray, crit: float
    ) -> npt.NDArray | None:
        """``point``, moved onto the level by the shortest way where it is a
        little past it."""
        for _ in range(6):
            over = self.deviance(*point) - crit
            if over <= _ON_IT:
                return point
            steps = np.diag(1e-6 * unit)
            slope = np.array(
                [
                    self.deviance(*(point + v)) - self.deviance(*(point - v))
                    for v in steps
                ]
            ) / (2e-6)
            size = float(slope @ slope)
            if not (np.isfinite(size) and size > 0):
                return None
            point = point - unit * slope * (over / size)
        return None
