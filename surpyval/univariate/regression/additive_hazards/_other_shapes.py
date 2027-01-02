"""Whether an additive hazards likelihood has a higher peak at another shape
than the one that the search ended at.

With a Weibull or a Gompertz baseline the likelihood is concave in the scale
and the coefficients at a fixed shape (``docs/proofs/additive_weibull.rst``,
lemma 1 and theorem 11). So its highest value at each shape is found surely
and quickly, and what is left is a curve over one number, the shape. It can
have more than one peak (theorem 7). With late entry it often has: the limits
of the model are other ones for a hazard that rises and one that falls, and
the curve can have a corner where the hazard is level, at a Weibull's shape of
1.

The curve is looked at on a grid of shapes. A peak of it is a shape at which
it is higher than at the next ones on either side, never an end: on data
without a highest point the curve rises without limit with the shape
(:mod:`._ridge`), and that way is not taken.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize_scalar

from ..kinds import ADDITIVE_HAZARD
from ._shape_ceiling import (
    FALLING,
    NEXT,
    RISING,
    WEIBULL,
    Rows,
    best_at,
    rows_of,
)

#: The shapes looked at: a Weibull's, and a Gompertz's growth times the last
#: age. The fit's own are added, and some about it.
_SHAPES = {
    True: np.r_[np.geomspace(0.1, 10.0, 10), 0.95, 1.0, 1.05],
    False: np.r_[-20, -10, -5, -2.5, -1, -0.3, 0, 0.3, 1, 2.5, 5, 10, 20],
}
_ABOUT = np.array([0.6, 1.0, 1.6])
#: How much higher another peak has to be to be gone to.
HIGHER = 1e-4
#: The most units that a fit is looked at whose search passed its checks: the
#: look takes longer with each, and the search does not. (Of 210 random fits of
#: 100 to 2,000 units none had a higher peak; those that had were of 13 to 58.)
MOST_UNITS = 100
#: How far a peak is held against its neighbours, as a share of the shape, and
#: how much they may be above it by what the search leaves.
_NEAR = (1e-3, 1e-2, 5e-2)
_SHORT = 1e-6
#: How far below its height the curve may be read while it is looked at.
_ROUGH = 1e-5


def rows_from(
    fitter: Any, data: Any, fixed: dict, pmap: dict
) -> "tuple[Rows, npt.NDArray] | None":
    """The rows of a fit in progress, where some entered late and the
    likelihood is concave at each shape; and which of its parameters are
    searched. A covariate whose coefficient is not (one made of the others, or
    held at 0) is left out. ``pmap`` is the coefficients' places."""
    names = list(fitter.param_map)
    held = {k: v for k, v in fixed.items() if v == v and v != 0}
    if held or any(name in fixed for name in names):
        return None
    Z = np.asarray(data.Z, dtype=float)
    free = [name not in fixed for name in sorted(pmap, key=pmap.__getitem__)]
    # (all that is asked of the data, with the covariates that are left)
    searched = SimpleNamespace(
        x=data.x,
        c=data.c,
        t=data.t,
        Z=Z[:, free],
        _likelihood_counts=data._likelihood_counts,
    )
    found = rows_of(
        SimpleNamespace(
            kind=ADDITIVE_HAZARD, model=fitter, fixed={}, data=searched
        )
    )
    if isinstance(found, str) or found.e is None:
        return None
    return found, np.r_[np.ones(len(names), dtype=bool), free]


def all_of(params: npt.NDArray, free: npt.NDArray) -> npt.NDArray:
    """``params``, those that are searched, among all: 0 for the others."""
    out = np.zeros(free.size)
    out[free] = params
    return out


def law_at(rows: Rows, s: float) -> Rows:
    """``rows`` with the law that the shape ``s`` is worked out by."""
    if rows.law is WEIBULL:
        below = s < 1 and rows.e is not None and bool(np.all(rows.e > 0))
        return rows._replace(law=NEXT) if below else rows
    return rows._replace(law=RISING if s >= 0 else FALLING)


def parameters(rows: Rows, s: float, best: npt.NDArray) -> npt.NDArray:
    """The model's parameters at the shape ``s`` (a Gompertz's growth times
    the last age), of what ``best_at`` found there."""
    last, t = float(np.max(rows.x)), float(best[0])
    with np.errstate(all="ignore"):
        if rows.law is WEIBULL or rows.law is NEXT:
            t = t / s if rows.law is NEXT else t
            return np.r_[last * np.exp(-np.log(t) / s), s, best[1:]]
        if s < 0 and rows.e is not None:
            # (counted from the first entry)
            t = t * np.exp(-s * float(np.min(rows.e)) / last)
        per = last if s == 0 else last * np.expm1(s) / s
        return np.r_[s / last, t / per, best[1:]]


def value(
    rows: Rows, s: float, within: float = 1e-7
) -> "tuple[float, npt.NDArray | None]":
    """The highest log-likelihood at the shape ``s``, to ``within``, in
    doubles, and the parameters there."""
    rows = law_at(rows, s)
    with np.errstate(all="ignore"):
        best = best_at(rows, abs(s), within=within)
        if best is None:
            return -np.inf, None
        a, _, loss = rows.numbers(abs(s))
        more = rows.Z @ best[1:]
        h = a * best[0] + more
        total = float(
            rows.n[rows.failed] @ np.log(h[rows.failed])
            - rows.n @ (loss * best[0] + rows.watched * more)
        )
    return (total if np.isfinite(total) else -np.inf), parameters(
        rows, s, best
    )


def higher_peak(
    rows: Rows, params: npt.NDArray, level: float
) -> "npt.NDArray | None":
    """Parameters near the top of the highest peak over the shapes, where that
    is above the fit ``params`` of the log-likelihood ``level``."""
    weibull = rows.law is WEIBULL
    own = float(params[1] if weibull else params[0] * np.max(rows.x))
    grid = np.unique(np.r_[_SHAPES[weibull], own * _ABOUT])
    if weibull:
        grid = grid[(grid > 1e-3) & (grid < 1e3)]
    at = [value(rows, float(s), _ROUGH)[0] for s in grid]
    top, found = level + HIGHER, None
    for k in range(1, grid.size - 1):
        if not (at[k] >= at[k - 1] and at[k] >= at[k + 1] > -np.inf):
            continue
        ends = float(grid[k - 1]), float(grid[k + 1])
        # (a peak between them is seldom higher by more than they differ)
        if at[k] + max(at[k] - min(at[k - 1], at[k + 1]), 0.0) < top:
            continue
        seen = minimize_scalar(
            lambda s: -value(rows, float(s), _ROUGH)[0],
            bounds=ends,
            method="bounded",
            options={"xatol": 1e-4 * (ends[1] - ends[0]), "maxiter": 30},
        )
        for s, high in ((float(seen.x), -float(seen.fun)), (grid[k], at[k])):
            if high > top:
                there = value(rows, float(s))[1]
                if there is not None and np.all(np.isfinite(there)):
                    top, found = high, there
    return found


def is_peak(rows: Rows, params: npt.NDArray, level: float) -> bool:
    """Whether ``params``, of the log-likelihood ``level``, are finite and as
    high as any that the model allows near them: those with a hazard of 0 at a
    unit that did not fail included. At each shape near theirs the highest of
    all is known, so the shape alone has to be moved."""
    if not np.all(np.isfinite(params)):
        return False
    weibull = rows.law is WEIBULL
    s = float(params[1] if weibull else params[0] * np.max(rows.x))
    size = s if weibull else max(abs(s), 1.0)
    near = [s + way * step * size for step in _NEAR for way in (-1, 0, 1)]
    return all(value(rows, at)[0] <= level + _SHORT for at in near)
