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
from autograd import value_and_grad
from scipy.optimize import least_squares, minimize

import surpyval.utils.boxed_numpy as anp
from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.utils.linalg import finite_svd
from surpyval.utils.warnings import ignoring_warnings

from .._no_maximum import fit_to_the_ages, read_rows, shares_alone

#: How many starts are tried. (Nearly each arrives where any does.)
_STARTS = 10
#: From how many of their ends the likelihood is searched, where none is at
#: the shares.
_NEAREST = 4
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
        _, r, turn = finite_svd(D / scale, full_matrices=True)
        # (as many as the columns; one the looks say nothing of stays small)
        r = np.r_[r, np.zeros(len(where) - r.size)] / np.sqrt(len(at))
        step = turn.T / np.where(r > 1e-12 * r[0], r, 1.0)
        out[np.ix_(where, where)] = size * step / scale[:, None]
    return out


def looks_alone(data: Any) -> bool:
    """Whether every unit was only looked at once: it had failed by then, or
    had not."""
    return bool(data.mask_l.any() or data.mask_r.any()) and not (
        np.any(data.mask_o)
        or np.any(data.mask_i)
        or np.any(np.isfinite(np.asarray(data.t, dtype=float)[:, 1]))
    )


def only_a_limit(bound: Any, data: Any, held: dict) -> bool:
    """Whether the highest likelihood there is of units each looked at once
    is proven to be a limit that no fit reaches: of one group in a
    zero-inflated model with nothing held, in which the same share had failed
    at every age but the last, and more by then.

    Let the life steepen without end about an age between the last two, or at
    the last, so that the share of the others that fail by the last is the one
    wanted: by every age before it, the share that failed tends to that of the
    failures at 0. So each look comes to its share, and the likelihood to the
    highest there is. No fit has it, as every life here has a chance above 0
    of ending between any two ages."""
    if (
        family_of(getattr(bound.dist, "latency", None))
        not in ("Weibull_", "Gamma_", "LogNormal_", "LogLogistic_")
        or bound.parameter_names[-1] != "f0"
        or any(value != 0 for value in held.values())
        or any(name in held for name in bound.parameter_names)
        or not looks_alone(data)
    ):
        return False
    rows = read_rows(data, np.asarray(data.Z, dtype=float), bound.dist.support)
    if np.ptp(rows.Z, axis=0).any() or np.any(rows.opens > 0):
        return False
    failed = rows.has_high
    ends = np.where(failed, rows.high, rows.low)
    ages, look = np.unique(ends, return_inverse=True)
    every = np.bincount(look, rows.n)
    some = np.bincount(look, rows.n * failed)
    if not ages[0] > 0 or len(ages) < 3:
        return False
    # (counts are whole numbers: equal shares are equal products)
    equal = some[:-1] * every[0] == some[0] * every[:-1]
    more = some[-1] * every[0] > some[0] * every[-1]
    return bool(equal.all() and more and 0 < some[0] and some[-1] < every[-1])


def in_units(
    bound: Any, data: Any, space: Any, fun: Callable, x: npt.NDArray
) -> tuple[Callable, npt.NDArray]:
    """``fun`` about the point ``x`` of the search, and that point, in the
    steps of :func:`_units`: how many ways the parameters move the looks is
    then not lost in the rounding of covariates far from 0. As they are, for
    data that say more than the shares."""
    shares = shares_alone(data, bound.dist.support)
    if shares is None or not np.all(np.isfinite(x)):
        return fun, x
    units = _units(bound, shares.at, space, x)

    def about(v: Any) -> Any:
        return fun(x + anp.dot(units, v))

    return about, np.zeros(x.size)


def fit_at_the_shares(
    bound: Any, data: Any, space: Any, fun: Callable
) -> tuple[npt.NDArray | None, list[npt.NDArray]]:
    """A point of the search ``space`` at which every look of ``data`` has its
    share, the first that is found from a law of the size of the ages and
    others about it, or ``None`` where none is; and then the likeliest (by
    ``fun``) of the points at which the looks came nearest to their shares, to
    search from. ``None`` and no points where the data say more than the
    shares."""
    shares = shares_alone(data, bound.dist.support)
    if shares is None:
        return None, []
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
    ends: list = []
    for start in draws:
        end, solved = _solve(off, start)
        x = middle + units @ end
        if solved and len(space.free) >= shares.looks:
            return x, []
        with np.errstate(all="ignore"):
            value = float(fun(x))
        if np.isfinite(value) and all(
            abs(value - other) > 1e-6 for other, _ in ends
        ):
            ends.append((value, x))
    ends.sort(key=lambda end: end[0])
    near = [x for _, x in ends[:_NEAREST]]
    return None, [_searched(fun, x, units) for x in near]


def _searched(fun: Callable, x: npt.NDArray, units: npt.NDArray) -> Any:
    """Where a search of ``fun`` from ``x`` ends, made in the steps
    ``units``."""

    def about(v: Any) -> Any:
        return fun(x + anp.dot(units, v))

    with ignoring_warnings(), np.errstate(all="ignore"):
        found = minimize(
            value_and_grad(about), np.zeros(x.size), jac=True, method="BFGS"
        )
    better = np.isfinite(found.fun) and np.all(np.isfinite(found.x))
    return x + units @ found.x if better else x


def _solve(off: Callable, start: npt.NDArray) -> tuple[npt.NDArray, bool]:
    """Where ``off`` is least, from ``start``, and whether it is 0 there."""
    with np.errstate(all="ignore"):
        found = least_squares(off, start, max_nfev=100, **_TO_THE_END)
    near = np.max(np.abs(found.x)) < _FAR
    return found.x, bool(near and np.max(np.abs(found.fun)) < _SOLVED)
