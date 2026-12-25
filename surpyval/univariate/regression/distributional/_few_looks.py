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
#: Steps this large from the start (``_units``) are not looked at.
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


def _units(bound: Any, at: npt.NDArray, space: Any, start: Any) -> Any:
    """The matrix that takes steps of about 1 to steps of the search: each
    moves what one parameter comes to at the looks (its link, the covariates
    counted) by about its size there, whatever the covariates' own units and
    origin. A parameter that is held is not at the covariates' centre, and a
    coefficient that is large for the spread of a covariate far from 0 took
    every look out of sight."""
    everywhere = not np.isfinite(bound.dist.support[0])
    free = space.positions_free
    out = np.zeros((len(space.free), len(space.free)))
    j = space.k_dist
    for k, cols in enumerate(space.positions):
        size = 1.0
        if space.links[k] == "identity" and k in free:
            here = abs(float(start[free[k]]))
            size = np.std(at[:, -1]) if everywhere else max(1.0, here)
            size = float(size) or 1.0
        design = [(k, np.ones(len(at)))]
        design += [
            (j + a, space.signs[k] * at[:, col]) for a, col in enumerate(cols)
        ]
        j += cols.size
        design = [(free[i], column) for i, column in design if i in free]
        if not design:
            continue
        where = [i for i, _ in design]
        D = np.column_stack([column for _, column in design])
        scale = np.sqrt(np.mean(D**2, axis=0))
        scale = np.where(scale > 0, scale, 1.0)
        _, r, turn = np.linalg.svd(D / scale, full_matrices=True)
        # (as many as the columns; one the looks say nothing of stays small)
        r = np.r_[r, np.zeros(len(where) - r.size)] / np.sqrt(len(at))
        step = turn.T / np.where(r > 1e-12 * r[0], r, 1.0)
        out[np.ix_(where, where)] = size * step / scale[:, None]
    return out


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
    units = _units(bound, shares.at, space, middle)
    target = np.log(shares.share) - np.log1p(-shares.share)

    def off(v: npt.NDArray) -> npt.NDArray:
        params = space.to_natural(middle + units @ v)
        with np.errstate(all="ignore"):
            out = _log_odds(bound, shares.at, params) - target
        return np.where(np.isfinite(out), np.clip(out, -1e3, 1e3), 1e3)

    # (the starts of a fit are the same every time)
    draws = np.random.default_rng(0).normal(size=(_STARTS, middle.size))
    draws[0] = 0.0
    for start in draws:
        end = _solve(off, start)
        if end is not None:
            return middle + units @ end
    return None


def _solve(off: Callable, start: npt.NDArray) -> npt.NDArray | None:
    """Where ``off`` is 0, from ``start``, or ``None``."""
    with np.errstate(all="ignore"):
        found = least_squares(off, start, max_nfev=100, **_TO_THE_END)
    near = np.max(np.abs(found.x)) < _FAR
    return found.x if near and np.max(np.abs(found.fun)) < _SOLVED else None
