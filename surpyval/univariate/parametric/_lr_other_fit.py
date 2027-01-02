"""The end of a likelihood-ratio interval on a parameter of an offset model,
where the walk to it lost the best fit of the others (#2043).

With one parameter held, the others of an offset model can have two best
fits: one with the offset near the lives, one with it far below them. The
walk out from the estimate follows the one it is on. It gives a crossing
where that one leaves the region, or where it is lost to rounding, though the
other is inside there and the interval goes on.

``further_side`` looks a hair past such a crossing, over the place and the
spread of the lives. In those the likelihood is round, whatever the offset,
where in the parameters themselves the fits lie along a narrow curve. It
follows what it finds there to its own end. Every deviance is that of a
point, by the model's own likelihood, so an end can only move out, and only
over values that the region holds.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq, minimize

from surpyval.utils.rows_as_read import rows_as_read
from surpyval.utils.warnings import ignoring_warnings

#: How far past a crossing the other fit is looked for, in the search
#: coordinate (the log of a scale, a shape or the offset's gap).
_PAST = 1e-3
#: The first step out from there, how each is longer than the last, and the
#: most of them.
_STEP, _LONGER, _STEPS = 0.05, 1.6, 40
#: The most fits followed, one past the end of another.
_FITS = 4
#: How far above the critical value a rough search is still taken to its end.
_NEAR = 0.5
#: The spreads searched from, in those of the lives that failed.
_SPREADS = (0.5, 1.0, 2.0)
#: A profile whose deviance changes by less than this as the offset's gap
#: grows tenfold has levelled off.
_LEVEL = 0.01


class ByPlace:
    """The least deviance with parameter ``idx`` of ``searches`` (an
    ``ExtendedLikelihoodRatio``) held at a value, over the place and the
    spread of the family's members (``ridge``, see ``_RIDGES``) and the
    other parameters."""

    def __init__(self, searches: Any, idx: int, ridge: tuple) -> None:
        self.searches, self.idx = searches, idx
        self.to_size, self.from_size, self.size_at = ridge
        self.at = searches._gamma_idx
        #: The scale and the shape that say the place and the spread
        self.pair = list(searches._core_idx[:2])
        self.coords, _ = searches._lr_coords()
        self.rest = [
            i
            for i in range(len(searches.params))
            if i not in (self.at, idx, *self.pair)
        ]
        self.reference = searches._lr_reference_nll()
        cap = searches.__dict__.get("_lr_offset_cap")
        first = float(searches._bounds[self.at][1])
        self.most = first if cap is None else float(cap)
        self.least = float(searches._lr_offset_reach())
        data = searches.surv_data
        low, high, codes = rows_as_read(data.x, data.c, data.t)
        x = 0.5 * (low + high)
        failed = np.isfinite(x) & (codes != 1)
        if searches._f0_idx is not None:
            failed &= x != 0
        self.lives = x[failed]
        self.width = float(np.ptp(self.lives)) or 1.0
        #: The last solution, and its deviance
        self.kept: npt.NDArray | None = None

    def theta(self, value: float, z: npt.NDArray) -> npt.NDArray | None:
        """The parameters at a place and a log spread ``z[:2]``, in ranges
        of the lives, and the others in their search coordinates; ``None``
        where the offset would be out of its range."""
        theta = np.array(self.searches.params, dtype=float)
        place = self.lives[0] + self.width * z[0]
        spread = self.width * np.exp(z[1])
        if self.idx == self.at:
            size = place - value
        else:
            size = self.size_at[self.pair.index(self.idx)](value, spread)
        offset = place - size
        if not (size > 0 and self.least <= offset < self.most):
            return None
        theta[self.pair] = self.from_size(size, spread)
        theta[self.at] = offset
        for i, u in zip(self.rest, z[2:], strict=True):
            theta[i] = self.coords[i].from_u(u)
        theta[self.idx] = value
        return theta

    def _starts(self) -> list[npt.NDArray]:
        params = np.asarray(self.searches.params, dtype=float)
        size, spread = self.to_size(*params[self.pair])
        place = params[self.at] + size
        middle, by = np.median(self.lives), np.std(self.lives) or self.width
        pairs = [(place, spread)] + [(middle, by * k) for k in _SPREADS]
        others = [
            np.array([self.coords[i].to_u(params[i]) for i in self.rest])
        ]
        share = self.searches._lr_failed_share()
        if share is not None:
            # (a search from a share at 1 stays there, its logit flat)
            k = self.rest.index(self.searches._p_idx)
            others.append(others[0].copy())
            others[1][k] = self.coords[self.rest[k]].to_u(share)
        return [
            np.r_[
                (a - self.lives[0]) / self.width, np.log(b / self.width), rest
            ]
            for a, b in pairs
            if b > 0
            for rest in others
        ]

    def from_everywhere(self, value: float, enough: float) -> float:
        """The least deviance at ``value`` from every start, or the first
        found that is below ``enough``: each is searched roughly, and the
        ones that come near to that to the end."""
        self.kept, best = None, np.inf
        rough = [
            self._solve(value, start, 0.3, 1e-3) for start in self._starts()
        ]
        for dev, at in sorted(rough, key=lambda one: one[0]):
            if not dev < enough + _NEAR:
                break
            dev, at = self._solve(value, at, 0.03, 1e-7)
            if dev < best:
                best, self.kept = dev, at
            if best < enough:
                break
        return best

    def __call__(self, value: float) -> float:
        """The least deviance at ``value`` from the last solution."""
        if self.kept is None:
            return np.inf
        dev, at = self._solve(value, self.kept, 0.1, 1e-7)
        self.kept = at
        return dev

    def _solve(
        self, value: float, start: npt.NDArray, size: float, within: float
    ) -> tuple[float, npt.NDArray]:
        def deviance(z: npt.NDArray) -> float:
            theta = self.theta(value, z)
            if theta is None:
                return np.inf
            nll = float(self.searches._lr_neg_ll(theta))
            out = 2.0 * (nll - self.reference)
            return out if np.isfinite(out) else np.inf

        # (a logit's unit is some three of a place's and a log's)
        steps = size * np.diag([1.0, 1.0, *[3.0] * len(self.rest)])
        with np.errstate(all="ignore"), ignoring_warnings():
            found = minimize(
                deviance,
                start,
                method="Nelder-Mead",
                options={
                    "initial_simplex": np.vstack([start, start + steps]),
                    "xatol": 10.0 * within,
                    "fatol": within,
                    "maxiter": 200 * len(start),
                },
            )
        return float(found.fun), found.x

    def gap(self, value: float) -> float:
        """How far the last solution's offset is below the first failure, in
        ranges of the lives."""
        theta = None if self.kept is None else self.theta(value, self.kept)
        if theta is None:
            return 0.0
        first = float(self.searches._bounds[self.at][1])
        return (first - float(theta[self.at])) / self.width


def further_side(
    least: ByPlace,
    crit: float,
    direction: float,
    value: float,
    far: float,
    resolved: float,
    ends: bool = True,
) -> tuple[float | None, list[npt.NDArray], tuple[float, float] | None]:
    """The end of the interval past the crossing ``value``: ``None`` where
    there is none further, the end, or the edge of the parameter's space
    where the profile stays below ``crit`` out to it or to an offset ``far``
    ranges of the lives below them. With the points of the region found on
    the way, and, for an edge that the profile had not levelled off on its
    way to, the last value and its deviance. A side that a crossing found
    here is not to be trusted on (not ``ends``) is left open at it."""
    coord = least.coords[least.idx]
    points: list[npt.NDArray] = []

    def keep(at: float, dev: float) -> None:
        if dev < crit and least.kept is not None:
            theta = least.theta(at, least.kept)
            if theta is not None:
                points.append(theta)

    def deviance(w: float) -> float:
        at = float(coord.from_u(w))
        dev = least(at)
        keep(at, dev)
        return dev

    w = float(coord.to_u(value))
    scale = max(1.0, abs(w)) if coord.kind == "identity" else 1.0
    edge, end = float(coord.edge(direction)), None
    # (an end that is found is looked past as the first was)
    for _ in range(_FITS):
        w += direction * _PAST * scale
        if not coord.ends[0] < w < coord.ends[1]:
            return end, points, None
        at = float(coord.from_u(w))
        last = least.from_everywhere(at, crit - resolved)
        if not last < crit - resolved:
            return end, points, None
        keep(at, last)
        step, root = _STEP * scale, None
        for _ in range(_STEPS):
            ahead = w + direction * step
            if not coord.ends[0] < ahead < coord.ends[1]:
                break
            dev = deviance(ahead)
            if dev >= crit:
                if ends:
                    root = _crossing(deviance, crit, w, ahead)
                break
            w, step, last = ahead, _LONGER * step, dev
            if least.gap(float(coord.from_u(w))) > far:
                break
        if root is not None:
            w, end = root, float(coord.from_u(root))
            continue
        if least.gap(float(coord.from_u(w))) > far and last + _LEVEL < crit:
            # (the scale, the shape and the gap all grow with it, by logs)
            nearer = w - direction * np.log(10.0)
            if abs(deviance(nearer) - last) < _LEVEL:
                return edge, points, None
        return edge, points, (float(coord.from_u(w)), last)
    return end, points, None


def _crossing(f: Callable, crit: float, inside: float, out: float) -> float:
    """Where ``f`` reaches ``crit`` between ``inside`` and ``out``."""
    return float(
        brentq(lambda w: min(f(w), 1e3) - crit, inside, out, xtol=1e-9)
    )
