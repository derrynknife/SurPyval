r"""The accelerated failure time regressions on the whole line (Normal,
Logistic, Gumbel, GumbelLEV) whose covariates only name groups: the
coordinates in which their log-likelihood is concave.

The model multiplies a unit's age ``x``, which can be below 0, by
``e^(beta'Z)``. So its standardised age is

.. math::
    z = \frac{e^{\beta' Z} x - \mu}{\sigma} = r x - m, \qquad
    r = \frac{e^{\beta' Z}}{\sigma}, \quad m = \frac{\mu}{\sigma}.

Let there be as many different rows of covariates as coefficients and one,
with ``(1, Z)`` of full rank over them. Then ``log r = -log(sigma) +
beta'Z`` takes any value in each group, whatever it is in the others, so
the parameters and the numbers ``(r_1, ..., r_G, m)``, every ``r`` above 0,
are the same thing in other terms, one to one and continuously both ways.
A row then adds

- ``log r + log g(r x - m)`` for an exact failure, with ``g`` the law's
  density, whose log is concave;
- the log of the probability of a range of ``z`` whose ends are linear in
  ``(r, m)`` for any other. That is concave in the two ends together, as
  ``g`` is log-concave (Prekopa 1973).

So the log-likelihood is concave, for ages of any sign and any censoring,
and ``utils.maximum_proof`` proves a fit.

With a covariate that is a measurement the ``r`` of the units are tied to
each other by ``log r`` being linear, which is not a convex set of them. A
coefficient held at a value multiplies each unit's age by a number known,
so it is the other covariates that have to name groups. With ``mu`` or
``sigma`` held, nothing is said, nor of units seen through windows.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import autograd.numpy as anp
import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters.concave import (
    ANY_CENSORING,
    Coordinates,
    family_of,
    kinds_of_data,
)

from .kinds import ACCELERATED_FAILURE_TIME

#: The laws of a position and a spread on the whole line, each with a
#: log-concave density and the parameters ``(mu, sigma)``.
_WHOLE_LINE = ("Normal_", "Logistic_", "Gumbel_", "GumbelLEV_")

#: The largest condition number of ``(1, Z)`` over the groups, its columns
#: scaled, at which their ``log r`` still give the coefficients back.
_CONDITION = 1e8


def grouped_coordinates(
    kind: str,
    dist: Any,
    data: Any,
    k_coef: int,
    fixed: "dict[int, float]",
) -> "Coordinates | None":
    """The coordinates ``(r_1, ..., r_G, m)``, and after them each
    coefficient held at a value, of a regression of ``kind`` with the
    baseline ``dist`` whose log-likelihood is concave in them on ``data``
    (this module's docstring); ``None`` where it is not known to be.
    ``fixed`` are the parameters held, by position."""
    if (
        kind != ACCELERATED_FAILURE_TIME
        or family_of(dist) not in _WHOLE_LINE
        or any(i < 2 for i in fixed)
        or not kinds_of_data(data, dist.support) <= ANY_CENSORING
    ):
        return None
    Z = np.asarray(data.Z, dtype=float)
    if Z.shape[1] != k_coef:
        return None
    held = np.array(sorted(i - 2 for i in fixed), dtype=int)
    free = np.array([j for j in range(k_coef) if j + 2 not in fixed], int)
    groups = np.unique(Z[:, free], axis=0)
    G = len(free) + 1
    if len(groups) != G:
        return None
    D = np.column_stack([np.ones(G), groups])
    size = np.abs(D).max(axis=0)
    if not np.all(size > 0) or np.linalg.cond(D / size) > _CONDITION:
        return None
    inverse = np.linalg.inv(D / size) / size[:, None]
    #: Where each coefficient is among the free and then the held
    order = np.argsort(np.r_[free, held])

    def to(p: Any) -> Any:
        r = anp.exp(anp.dot(D[:, 1:], p[2:][free])) / p[1]
        return anp.concatenate([r, anp.array([p[0] / p[1]]), p[2:][held]])

    def back(t: Any) -> Any:
        c = anp.dot(inverse, anp.log(t[:G]))
        sigma = anp.exp(-c[0])
        beta = anp.concatenate([c[1:], t[G + 1 :]])[order]
        return anp.concatenate([anp.array([t[G] * sigma, sigma]), beta])

    def on(place: int) -> Callable:
        row: npt.NDArray = np.zeros(2 + k_coef)
        row[place] = 1.0
        return lambda v: (tuple(row), v)

    return Coordinates(
        ANY_CENSORING,
        tuple(range(G)),
        to,
        back,
        {j + 2: on(G + 1 + k) for k, j in enumerate(held.tolist())},
    )
