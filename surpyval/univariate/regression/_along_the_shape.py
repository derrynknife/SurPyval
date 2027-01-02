"""Where else than at a fit's peak the likelihood of a regression on a
Gompertz has one, on right-truncated data.

Such a likelihood can have a peak with a hazard that falls with age and
another with one that rises, each a fair way from the other (#2386). A search
ends at the one it began below. Between them lies the shape: at each, the
likelihood has a best value of all the other parameters, and nearly always one
only. So the peaks are those of a curve in one number. It is followed from the
fit both ways, from what was best at the shape before, and where it turns down
after a rise there is a place to search from. The slope of the curve is that
of the likelihood in the shape alone, as its other slopes are 0 on it.

The steps are short beside the shape's own unit, one over the last age at
which a unit could have been seen, and longer further out, where the curve
changes with the ratio of two shapes. A rise and a fall within one step are
not seen, so silence is no proof that there is no other peak.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from autograd import value_and_grad
from scipy.optimize import minimize

from surpyval.utils.warnings import ignoring_warnings

from ._log_age import name_of_ours

#: The first step from a shape of 0, in its unit, and how much longer each is
#: for each unit of distance from there.
_STEP, _LONGER = 0.75, 0.25
#: How far below the fit's the curve may be to be followed: a peak beyond
#: such a valley would have to rise by as much.
_DEEP = 25.0
#: How far below the fit a turn of the curve may seem to be, and be searched
#: from: between two steps it is higher than at either.
_NEAR = 0.5
#: How far the shape is followed: until the hazard changes by so many e-folds
#: over the ages, when all but one of them are at one end.
_FOLDS = 15.0
#: What a search reads where the likelihood is no number.
_UNKNOWN = 1e10


class _On(NamedTuple):
    """A point of the curve: the parameters, the negative log-likelihood, its
    slope in the shape, and the inverse of its second derivatives in the
    others where that is known."""

    at: npt.NDArray
    fun: float
    slope: float
    bend: "npt.NDArray | None" = None


def shape_to_follow(
    dist: Any, data: Any, fixed: dict
) -> "tuple[float, float] | None":
    """The unit of the shape of ``dist`` and how far out it is followed
    (:func:`turns_of`), for a Gompertz whose shape is free on right-truncated
    ``data``; ``None`` for any other, and where all the ages are one.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.univariate.regression._along_the_shape import (
    ...     shape_to_follow,
    ... )
    >>> data = sp.SurpyvalData([5, 20, 35], tr=50)
    >>> shape_to_follow(sp.Gompertz, data, {})
    (0.02, 0.5)
    """
    if name_of_ours(dist) != "Gompertz" or "shape" in fixed:
        return None
    last = np.asarray(data.t, dtype=float)[:, 1]
    last = last[np.isfinite(last)]
    ages = np.asarray(data.x, dtype=float)
    apart = float(np.ptp(ages[np.isfinite(ages)]))
    if not (last.size and apart > 0):
        return None
    return 1.0 / float(np.max(last)), _FOLDS / apart


def turns_of(
    fun: Callable[[npt.NDArray], Any],
    peak: npt.NDArray,
    shape: int,
    unit: float,
    out: float,
) -> "list[npt.NDArray]":
    """Places to search for other peaks from, the most likely first: where
    the curve of ``fun``, a negative log-likelihood, turns from falling to
    rising as the parameter at ``shape`` moves away from ``peak``, in steps of
    its ``unit``, and no further from 0 than ``out``.

    Examples
    --------
    A curve with a valley at -1 and a lower one near 3:

    >>> import surpyval.utils.boxed_numpy as np
    >>> from surpyval.univariate.regression._along_the_shape import turns_of
    >>> def fun(u):
    ...     return (
    ...         0.1 * (u[0] + 1) ** 2 * (u[0] - 3) ** 2
    ...         - 0.1 * u[0] + (u[1] - u[0]) ** 2
    ...     )
    >>> [turn.round(0).tolist() for turn in turns_of(
    ...     fun, np.array([-1.0, -1.0]), 0, 1.0, 20.0
    ... )]
    [[3.0, 3.0]]
    """
    slopes = value_and_grad(fun)
    others = np.delete(np.arange(len(peak)), shape)

    def best_at(
        value: float, near: npt.NDArray, bend: "npt.NDArray | None"
    ) -> "_On | None":
        """The point of the curve at a shape of ``value``, from ``near`` it,
        with the inverse of the second derivatives that is known (``bend``).
        """

        def held(rest: npt.NDArray) -> "tuple[float, npt.NDArray]":
            point = np.insert(rest, shape, value)
            f, g = slopes(point)
            if not (np.isfinite(f) and np.all(np.isfinite(g))):
                return _UNKNOWN, np.zeros(len(rest))
            seen[:] = [float(g[shape])]
            return float(f), np.asarray(g)[others]

        seen: list[float] = []
        known = {} if bend is None else {"hess_inv0": bend}
        # (where the likelihood is no number, a fit can give one for it)
        with ignoring_warnings(message="Output seems independent"):
            res = minimize(
                held,
                near[others],
                jac=True,
                method="BFGS",
                options={**_QUICK, **known},
            )
            if not res.fun < _UNKNOWN:
                return None
            held(res.x)
        at = np.insert(np.asarray(res.x, dtype=float), shape, value)
        bend = np.asarray(res.hess_inv, dtype=float)
        bend = 0.5 * (bend + bend.T)
        good = bool(np.all(np.linalg.eigvalsh(bend) > 0))
        return _On(at, float(res.fun), seen[0], bend if good else None)

    top = float(fun(peak))
    found: list[tuple[float, npt.NDArray]] = []
    for way in (1.0, -1.0):
        here = _On(np.asarray(peak, dtype=float), top, 0.0)
        behind = here
        while here.at[shape] * way < out:
            off = abs(here.at[shape]) / unit
            step = way * unit * (_STEP + _LONGER * off)
            # (the others go on as they went)
            near = here.at
            moved = here.at[shape] - behind.at[shape]
            if moved:
                near = near + (here.at - behind.at) * step / moved
            there = best_at(float(here.at[shape] + step), near, here.bend)
            if there is None or there.fun > top + _DEEP:
                break
            # (it fell on the way here, and rises from here on)
            if here.slope * way < 0 and there.slope * way >= 0:
                low = min(here, there, key=lambda one: one.fun)
                if low.fun < top + _NEAR:
                    found.append((low.fun, low.at))
            here, behind = there, here
    return [at for _, at in sorted(found, key=lambda one: one[0])]


#: The climb at one shape: its answer is only where the next begins
_QUICK: dict[str, Any] = {"gtol": 1e-4, "maxiter": 40}
