"""The proof of a fit of a law that is only known to its user: what can be
said if the log-likelihood is concave in coordinates that they name.

SurPyval has the cumulative hazard function of a ``CustomDistribution`` and
its derivatives at points. Values at points, however many, bound nothing
between them, so of the law alone neither that there is a maximum nor that a
fit is it can be proven: such a fit is ``"not proven"``. With a declaration
it can, *given that*: the user says that on data of these kinds the
log-likelihood is concave in ``t = to(params)`` on a convex set, and the
planes of :mod:`surpyval.utils.maximum_proof` do the rest. What has to be true
for that:

- failures at known ages: the log of the density is concave in ``t`` at every
  age;
- units still running: the log of the survival function is;
- units found failed, or in an interval: the log of the probability of every
  range is. A density whose log is concave in the age and ``t`` *together*
  gives all three (Prekopa 1973); one whose log is concave in ``t`` at each
  age gives the first alone;
- windows: the log of the probability of the window is taken off, so it would
  have to be convex. In general nothing gives that. (Late entry with failures
  and running units is concave where the log of the *hazard* is linear, or the
  hazard itself is.)

A Gompertz ``H(x) = nu (exp(b x) - 1)`` has the log hazard ``log(nu b) + b
x``: concave on failures and running units in ``(log(nu b), b)``.

A declaration cannot be proven here, but a wrong one can be caught:
:func:`refuted` looks for a chord above the log-likelihood on lines through
members around the fit. That it finds none is no evidence that there is none.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from .concave import Coordinates, flat_of, in_the_set, prove_in

#: Lines tried for a refutation, and how far out in log parameters
_LINES = 40
_FAR = 0.7


def _neg_ll(dist: Any, surv_data: Any) -> Any:
    return lambda p: dist._neg_ll_func(surv_data, *p, 0.0, 0.0, 1.0)


def refuted(
    dist: Any, surv_data: Any, params: npt.ArrayLike, declared: Coordinates
) -> bool:
    """Whether the log-likelihood is seen not to be concave in the
    ``declared`` coordinates: at the middle of some line between two members
    it is below the mean of the two, by more than rounding."""
    at = np.asarray(params, dtype=float)
    rng = np.random.default_rng(0)
    neg_ll = _neg_ll(dist, surv_data)

    def value(t: npt.NDArray) -> float:
        return -float(neg_ll(np.asarray(declared.back(t), dtype=float)))

    with np.errstate(all="ignore"):
        for _ in range(_LINES):
            ends = [
                np.asarray(
                    declared.to(at * np.exp(rng.normal(0.0, _FAR, at.size))),
                    dtype=float,
                )
                for _ in range(2)
            ]
            if not all(in_the_set(declared.positive, t) for t in ends):
                continue
            first, last = (value(t) for t in ends)
            middle = value(0.5 * (ends[0] + ends[1]))
            size = 1.0 + abs(first) + abs(last) + abs(middle)
            if np.isfinite(size) and (
                middle < 0.5 * (first + last) - 1e-9 * size
            ):
                return True
    return False


def shortfall_if_concave(
    dist: Any, surv_data: Any, params: npt.ArrayLike, declared: Coordinates
) -> "float | None":
    """How far the log-likelihood at ``params`` is below the highest at any
    values, at most, *if* it is concave in the ``declared`` coordinates;
    ``None`` where that is refuted, or the fit is not shown to be within
    ``PROVEN_WITHIN``.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters.concave import (
    ...     Coordinates,
    ... )
    >>> from surpyval.univariate.parametric.fitters.declared_concave import (
    ...     shortfall_if_concave,
    ... )
    >>> law = sp.CustomDistribution(
    ...     "GompertzOfMine",
    ...     lambda x, nu, b: nu * (sp.np.exp(b * x) - 1),
    ...     ["nu", "b"],
    ...     ((0, None), (0, None)),
    ...     (0, np.inf),
    ... )
    >>> log_linear_hazard = Coordinates(
    ...     frozenset({"exact", "right"}),
    ...     (1,),
    ...     lambda p: sp.np.array([sp.np.log(p[0] * p[1]), p[1]]),
    ...     lambda t: sp.np.array([sp.np.exp(t[0]) / t[1], t[1]]),
    ...     {},
    ... )
    >>> data = sp.SurpyvalData([1, 2, 3, 4, 5, 5], c=[0, 0, 0, 0, 0, 1])
    >>> model = law.fit(data)
    >>> model.maximum
    'not proven'
    >>> shortfall_if_concave(law, data, model.params, log_linear_hazard) < 1e-6
    True
    """
    from .concave import kinds_of_data

    if not kinds_of_data(surv_data, dist.support) <= declared.data:
        return None
    if refuted(dist, surv_data, params, declared):
        return None
    size = np.asarray(params).size
    where = (declared.to, declared.back, declared.positive)
    found = prove_in(
        _neg_ll(dist, surv_data), where, flat_of(size, []), params
    )
    if found is None or not found[0].holds or found[0].moved:
        return None
    return found[0].short_by
