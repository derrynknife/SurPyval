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

import numpy as np
import numpy.typing as npt

import surpyval.utils.boxed_numpy as anp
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


#: The regressions whose proof is no part of the checks of a fit: where
#: rounding loses it, a fit that passes those is "not proven".
_LOST_QUIETLY = {
    ("Proportional Hazard", "Gompertz_"),
    ("Proportional Hazard", "Rayleigh_"),
    ("Proportional Odds", "LogLogistic_"),
    ("Accelerated Failure Time", "Rayleigh_"),
    *((ACCELERATED_FAILURE_TIME, name) for name in _WHOLE_LINE),
}


def lost_quietly(kind: str, dist: Any) -> bool:
    """Whether a fit of ``kind`` with the baseline ``dist`` that passes its
    checks and is without a proof is "not proven", and not "unverified"."""
    return (kind, family_of(dist)) in _LOST_QUIETLY


def grouped_ages_say(data: Any, Z: npt.NDArray) -> "bool | None":
    """Whether there is a maximum, for a regression of this module with
    nothing held on units watched from the start: ``None`` unless the
    covariates ``Z`` only name groups, in each of which a unit failed at a
    known age.

    The log-likelihood is concave and goes to minus infinity where some
    ``r`` goes to 0, by the ``log r`` of that group's failures. So there is a
    maximum unless some direction ``(r', m')``, no ``r'`` below 0, never
    lowers a row: ``r' x = m'`` at every failure, at most that at each unit
    still running and at least that at each one found failed. With ``m'``
    above 0 every group's failures are then at one age above 0, with none
    known to have run beyond it and none known to have failed before it; with
    ``m'`` below 0 the same with ages below 0; and with ``m' = 0`` it is so of
    some one group, at the age 0. Along each of these the law tightens and
    the likelihood rises without limit."""
    groups, of = np.unique(Z, axis=0, return_inverse=True)
    of = np.ravel(of)
    X = np.column_stack([np.ones(len(groups)), groups])
    if len(groups) != X.shape[1] or np.linalg.matrix_rank(X) < len(groups):
        return None
    signs = []
    for g in range(len(groups)):
        here = of == g
        ages = np.unique(np.asarray(data.x_o, float)[here[data.mask_o]])
        if not ages.size:
            return None
        low = np.r_[data.x_r[here[data.mask_r]], data.x_il[here[data.mask_i]]]
        high = np.r_[data.x_l[here[data.mask_l]], data.x_ir[here[data.mask_i]]]
        one = ages.size == 1
        one = one and bool(np.all(low <= ages[0]) and np.all(high >= ages[0]))
        signs.append(np.sign(ages[0]) if one else None)
    if 0 in signs:
        return False
    return not (all(s == 1 for s in signs) or all(s == -1 for s in signs))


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
