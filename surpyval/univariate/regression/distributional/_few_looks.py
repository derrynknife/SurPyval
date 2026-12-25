"""A fit that gives units, each looked at once, the shares that had failed.

A look is the units of one group at one age, and no law gives the looks more
than their shares (``.._no_maximum.Shares``). A search of the likelihood can
run off all the same, as the likelihood is nearly level far away, and then say
that there is no maximum. Where there are as many parameters as looks, or more,
the shares are equations to solve: the log odds of each look at the ones seen.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import least_squares

from .._no_maximum import fit_to_the_ages, shares_alone

#: How many starts are tried. (Nearly each arrives where any does.)
_STARTS = 10
#: How near the log odds of every look have to come.
_SOLVED = 1e-9
#: Parameters this many of their sizes from the start are not looked at.
_FAR = 50.0
_TO_THE_END = {"ftol": 1e-15, "xtol": 1e-15, "gtol": 1e-15}


def _log_odds(bound: Any, at: npt.NDArray, params: Any) -> npt.NDArray:
    """The log odds of having failed at each look ``at`` (its covariates, the
    entry and the age), of the units that worked at the entry."""
    Z, entry, age = at[:, :-2], at[:, -2], at[:, -1]
    out = bound.log_ff(age, Z, *params) - bound.log_sf(age, Z, *params)
    late = entry > bound.dist.support[0]
    if np.any(late):
        left = bound.log_sf(age[late], Z[late], *params)
        left = left - bound.log_sf(entry[late], Z[late], *params)
        out[late] = np.log(-np.expm1(left)) - left
    return out


def _sizes(bound: Any, at: npt.NDArray, space: Any, start: Any) -> Any:
    """How far apart the starts are, for each parameter of the search."""
    everywhere = not np.isfinite(bound.dist.support[0])
    size = np.ones(space.n)
    for k in range(space.k_dist):
        if space.links[k] == "identity" and k in space.positions_free:
            here = abs(float(start[space.positions_free[k]]))
            size[k] = np.std(at[:, -1]) if everywhere else max(1.0, here)
            size[k] = size[k] or 1.0
    j = space.k_dist
    for k, cols in enumerate(space.positions):
        spread = np.std(at[:, :-2][:, cols], axis=0)
        spread = np.where(spread > 0, spread, 1.0)
        size[j : j + cols.size] = size[k] / spread
        j += cols.size
    return size[space.free]


def fit_at_the_shares(bound: Any, data: Any, space: Any) -> npt.NDArray | None:
    """A point of the search ``space`` at which every look of ``data`` has its
    share, the first that is found from a law of the size of the ages and
    others about it; ``None`` where none is, where the data say more than the
    shares, or where there are more looks than parameters."""
    shares = shares_alone(data, bound.dist.support)
    if shares is None or len(space.free) < shares.looks:
        return None
    lives = getattr(bound.dist, "latency", bound.dist)
    base = list(fit_to_the_ages(lives, data).params)
    # (and half of the units, where there is a share)
    base += [0.5] * (space.k_dist - len(base))
    middle = np.asarray(space.start(base), dtype=float)
    size = _sizes(bound, shares.at, space, middle)
    target = np.log(shares.share) - np.log1p(-shares.share)

    def off(v: npt.NDArray) -> npt.NDArray:
        params = space.to_natural(middle + size * v)
        with np.errstate(all="ignore"):
            out = _log_odds(bound, shares.at, params) - target
        return np.where(np.isfinite(out), np.clip(out, -1e3, 1e3), 1e3)

    # (the starts of a fit are the same every time)
    draws = np.random.default_rng(0).normal(size=(_STARTS, middle.size))
    draws[0] = 0.0
    for start in draws:
        end = _solve(off, start)
        if end is not None:
            return middle + size * end
    return None


def _solve(off: Callable, start: npt.NDArray) -> npt.NDArray | None:
    """Where ``off`` is 0, from ``start``, or ``None``."""
    with np.errstate(all="ignore"):
        found = least_squares(off, start, max_nfev=100, **_TO_THE_END)
    near = np.max(np.abs(found.x)) < _FAR
    return found.x if near and np.max(np.abs(found.fun)) < _SOLVED else None
