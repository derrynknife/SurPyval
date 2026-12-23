"""The last step of an additive hazards fit that ends on the edge of the
model's support.

The likelihood is ``nan`` outside the support (``neg_ll``), a wall that the
fit's searches run into rather than along: one whose maximum is on the edge
could stop well below it, held by the first observation it met.
:func:`climb_edge` goes on from there with the support as constraints, which
a sequential quadratic search (SLSQP) follows.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize, nnls

#: The share of the baseline's (cumulative) hazard kept at an observed point
#: on the edge: what the fit's own searches leave, and below
#: ``SUPPORT_BOUNDARY_FRACTION``, so that the fit still says it is there.
_MARGIN = 1e-8
#: The least rise of the log-likelihood for which a fit is moved.
_LEAST_RISE = 1e-4
#: The slope of the log-likelihood, for a change of each parameter by its
#: own size, that may be left at a maximum on the edge.
_SLOPE = 1e-2
#: The observed points nearest the edge that the search is told of. One it
#: is not told of still stops it, and is among them in the next round.
_NEAREST = 50
_ROUNDS = 4


def climb_edge(
    neg_ll: Callable[[npt.NDArray], float],
    gradient: Callable[[npt.NDArray], Any],
    shares: Callable[[npt.NDArray], npt.NDArray],
    x: npt.NDArray,
    floor: npt.ArrayLike,
) -> npt.NDArray | None:
    """The maximum on the edge of the support that ``x``, a point on it,
    stopped short of, or ``None`` where it did not, or none is found.

    ``shares`` gives the (cumulative) hazard at each observed point over the
    baseline's there, 0 or more in the support, and ``floor`` each
    parameter's least unit. What is found is returned only where it is a
    maximum along the edge (:func:`_is_maximum`): on data whose likelihood
    has no highest point the search can run off instead.
    """
    start = best = float(neg_ll(x))
    if not np.isfinite(start):
        return None
    for _ in range(_ROUNDS):
        unit = np.maximum(np.abs(x), floor)
        near = np.argsort(_finite(shares(x)))[:_NEAREST]

        def fun(u: npt.NDArray, unit: npt.NDArray = unit) -> float:
            value = float(neg_ll(u * unit))
            return value if np.isfinite(value) else 1e15

        def jac(u: npt.NDArray, unit: npt.NDArray = unit) -> npt.NDArray:
            return _finite(np.asarray(gradient(u * unit)) * unit)

        def inside(
            u: npt.NDArray,
            unit: npt.NDArray = unit,
            near: npt.NDArray = near,
        ) -> npt.NDArray:
            return _finite(shares(u * unit))[near] - _MARGIN

        found = minimize(
            fun,
            x / unit,
            jac=jac,
            method="SLSQP",
            constraints={
                "type": "ineq",
                "fun": inside,
                "jac": lambda u, inside=inside: _slopes(inside, u),
            },
            options={"maxiter": 100, "ftol": 1e-10},
        )
        rise = best - float(neg_ll(found.x * unit))
        if not rise > 0:
            break
        x, best = found.x * unit, best - rise
        if rise < 0.1 * _LEAST_RISE:
            break
    if start - best > _LEAST_RISE and _is_maximum(gradient, shares, x, floor):
        return x
    return None


def _finite(values: npt.ArrayLike) -> npt.NDArray:
    """``values`` as finite numbers a search can take: a share can be
    infinite or undefined where the baseline's hazard is 0."""
    return np.clip(np.nan_to_num(np.asarray(values, float)), -1e6, 1e6)


def _slopes(
    f: Callable[[npt.NDArray], npt.NDArray], u: npt.NDArray
) -> npt.NDArray:
    """The derivatives of each of ``f(u)`` in ``u`` (of about 1 or less),
    by central differences."""
    h = 1e-6
    steps = h * np.eye(u.size)
    return np.column_stack([(f(u + s) - f(u - s)) / (2 * h) for s in steps])


def _is_maximum(
    gradient: Callable[[npt.NDArray], Any],
    shares: Callable[[npt.NDArray], npt.NDArray],
    x: npt.NDArray,
    floor: npt.ArrayLike,
) -> bool:
    """Whether the likelihood rises from ``x`` only by leaving the support:
    whether its slope is a sum of the slopes of the shares that are 0 there,
    none of them with the wrong sign (the Karush-Kuhn-Tucker conditions)."""
    unit = np.maximum(np.abs(x), floor)
    at = np.flatnonzero(_finite(shares(x)) < 100 * _MARGIN)
    if not at.size:
        return False
    walls = _slopes(lambda u: _finite(shares(u * unit))[at], x / unit)
    size = np.maximum(np.max(np.abs(walls), axis=1), 1e-300)
    slope = np.asarray(gradient(x), dtype=float) * unit
    if not np.all(np.isfinite(slope)):
        return False
    return bool(nnls((walls / size[:, None]).T, slope)[1] <= _SLOPE)
