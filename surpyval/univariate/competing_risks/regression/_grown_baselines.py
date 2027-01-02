r"""The shapes that the baselines of a shared-frailty model of competing risks
have as their hazards grow without bound (#2537).

A multiple of a Weibull's or an Exponential's hazard is another's. A multiple
of a LogNormal's, a LogLogistic's or a Gamma's is not one of its family, but
each has members with hazards as large as one likes at the ages of the data,
and there their cumulative hazards, one divided by another, tend to those of:

- a LogNormal: :math:`\log(t / c)^2` past an age :math:`c`, and 0 before it
  (:math:`\log c = \mu`, as :math:`\sigma \to 0`);
- a LogLogistic: :math:`\log(t / c)` past :math:`c`, and 0 before it
  (:math:`c = \alpha`, as :math:`\beta \to \infty` or :math:`\alpha \to 0`);
- a Gamma: :math:`t - c - c \log(t / c)` past :math:`c`, and 0 before it
  (:math:`c = \alpha / \beta`, as :math:`\alpha` and :math:`\beta` grow), or
  :math:`t + d` (:math:`d = -\log(\alpha) / \beta`, as :math:`\alpha \to 0`).

There are no others: :math:`-\log \bar\Phi(z) \sim z^2 / 2`,
:math:`\log(1 + e^w) \sim w`, and a Gamma's is large with a large
:math:`\beta t`, or a small :math:`\alpha`. (Docs: ``proofs/frailty.rst``, the
hazards of a family that nothing scales.)
"""

from __future__ import annotations

import copy
from itertools import product
from typing import Any

import numpy as np
import numpy.typing as npt

import surpyval.utils.boxed_numpy as xnp
from surpyval.univariate.regression._fit_skeleton import optimise_ph
from surpyval.univariate.regression._log_age import name_of_ours
from surpyval.univariate.regression.frailty.frailty_fitter import (
    AUTOGRAD_OPS,
    NUMPY_OPS,
)
from surpyval.utils.warnings import ignoring_warnings

from ._growing_groups import ways_to_grow

#: The most causes with more shapes than one (a Gamma's two): each choice of
#: them is searched. And the most causes whose ages start apart.
_MOST_CHOICES = 3

#: The ages that the searches start from, as parts of the latest that leaves
#: every failure and every group a hazard, and how many of their choices for
#: the causes are searched from, the best first
_AGES = (0.03, 0.5, 0.95)
_MOST_STARTS = 5


class _Grown:
    """The hazards ``scale * shape(t)`` of a family's limit, its age ``c`` (or
    ``d``) a part ``odds / (1 + odds)`` of ``first``, the cause's earliest
    failure (``odds`` times it), so that every failure has a hazard."""

    parameter_names = ("scale", "odds")
    bounds = ((0, None), (0, None))
    support = (0.0, np.inf)
    #: (the part in the vector, and the way, that it grows by:
    #: ``CausePart.scale``)
    grows_by = (0, 1.0)

    def __init__(self, first: float) -> None:
        self.first = float(first)

    def _age(self, odds: Any) -> Any:
        return self.first * odds / (1.0 + odds)

    def _past(self, t: Any, c: Any) -> tuple[Any, Any]:
        """Which of ``t`` are past ``c``, and the log of ``t / c`` there."""
        past = t > c
        return past, xnp.log(xnp.where(past, t, 2.0 * c) / c)

    def hf(self, t: Any, scale: Any, odds: Any) -> Any:
        raise NotImplementedError

    def Hf(self, t: Any, scale: Any, odds: Any) -> Any:
        raise NotImplementedError


class _LogNormal(_Grown):
    def hf(self, t: Any, scale: Any, odds: Any) -> Any:
        past, far = self._past(t, self._age(odds))
        return scale * xnp.where(past, 2.0 * far / t, 0.0)

    def Hf(self, t: Any, scale: Any, odds: Any) -> Any:
        past, far = self._past(t, self._age(odds))
        return scale * xnp.where(past, far**2, 0.0)


class _LogLogistic(_Grown):
    def hf(self, t: Any, scale: Any, odds: Any) -> Any:
        past, _ = self._past(t, self._age(odds))
        return scale * xnp.where(past, 1.0 / t, 0.0)

    def Hf(self, t: Any, scale: Any, odds: Any) -> Any:
        past, far = self._past(t, self._age(odds))
        return scale * xnp.where(past, far, 0.0)


class _LateGamma(_Grown):
    def hf(self, t: Any, scale: Any, odds: Any) -> Any:
        c = self._age(odds)
        return scale * xnp.where(t > c, 1.0 - c / t, 0.0)

    def Hf(self, t: Any, scale: Any, odds: Any) -> Any:
        c = self._age(odds)
        past, far = self._past(t, c)
        return scale * xnp.where(past, t - c - c * far, 0.0)


class _EarlyGamma(_Grown):
    def hf(self, t: Any, scale: Any, odds: Any) -> Any:
        return scale * xnp.ones(np.shape(t))

    def Hf(self, t: Any, scale: Any, odds: Any) -> Any:
        return scale * (t + self.first * odds)


_SHAPES: dict[str, tuple[type[_Grown], ...]] = {
    "LogNormal": (_LogNormal,),
    "LogLogistic": (_LogLogistic,),
    "Gamma": (_LateGamma, _EarlyGamma),
}


def _multiples(lik: Any) -> bool:
    """Whether the covariates alone can multiply the hazards of some groups: a
    combination of them that is the same in all of a group, or in every row.
    The hazards that grow so keep the shape of any member of the family."""
    for part in lik.parts:
        Z, p = lik.Z[:, part.kept], part.kept.size
        if p and np.linalg.matrix_rank(Z - Z.mean(axis=0)) < p:
            return True
    ways, every = ways_to_grow(lik)
    return bool(ways) or not every


def grown_likelihoods(lik: Any) -> list:
    """The likelihoods, of ``lik``'s rows, whose baselines are the limits of
    its own as every hazard grows without bound, each a choice of the shapes
    above: the limit of ``lik`` is the best of theirs (``neg_ll_grown``).
    None where a larger family's is all that is known: where the covariates
    can multiply some groups' hazards (:func:`_multiples`), and with more than
    ``_MOST_CHOICES`` causes of two shapes."""
    shapes = []
    for part in lik.parts:
        own = _SHAPES.get(name_of_ours(part.dist))
        first = float(lik.x[part.failed].min())
        if own is not None:
            shapes.append([shape(first) for shape in own])
        elif part.scale is not None:
            shapes.append([part.dist])
        else:
            return []
    if sum(len(own) > 1 for own in shapes) > _MOST_CHOICES or _multiples(lik):
        return []
    out = []
    for dists in product(*shapes):
        grown = copy.copy(lik)
        grown.dists = list(dists)
        grown.__post_init__()
        out.append(grown)
    return out


def _starts(
    grown: Any, coefs: list[npt.NDArray], thetas: list[float]
) -> list[list[npt.NDArray]]:
    """Where the search of ``grown`` starts, on the logs of what is positive:
    for each choice of every cause's age ``c`` (``_AGES``), those of the
    ``thetas``. The scales are what the failures of each cause are to its
    hazard at 1, as they would be without a frailty."""
    entry = np.zeros(grown.x.size) if grown.tl is None else grown.tl
    last = np.zeros(grown.n_groups)
    np.maximum.at(last, grown.inv, entry)
    some = len(grown.parts) <= _MOST_CHOICES
    ages = [(a,) * len(grown.parts) for a in _AGES]
    out = []
    for at in product(_AGES, repeat=len(grown.parts)) if some else ages:
        u = np.zeros(grown.size)
        for part, coef, age in zip(grown.parts, coefs, at):
            u[part.coef] = coef
            dist = part.dist
            if not isinstance(dist, _Grown):
                continue
            # (before the last entry of some row of every group: a group
            # whose hazards are all 0 until then has no survival to divide by)
            c = age * min(dist.first, float(last.min()))
            odds = np.array([c / (dist.first - c)])
            eta = np.exp(grown.Z[:, part.kept] @ coef)
            H = dist.Hf(np.maximum(grown.x, 1e-300), 1.0, odds)
            H = H - np.where(
                entry > 0, dist.Hf(np.maximum(entry, 1e-300), 1.0, odds), 0.0
            )
            failed = float(grown.n[part.failed].sum())
            u[part.base] = np.log(
                [failed / float(grown.n @ (eta * H)), odds[0]]
            )
        out.append([np.r_[u[:-1], np.log(theta)] for theta in thetas])
    return out


def _least_of(
    grown: Any, coefs: list[npt.NDArray], thetas: list[float]
) -> float:
    """The least that the negative log-likelihood of ``grown`` tends to as
    every hazard grows, by searches from the best of the :func:`_starts`."""
    positive, none = grown.positive(), np.zeros(grown.n_groups, dtype=bool)
    every = np.ones((len(grown.parts), grown.x.size))
    # A factor of every hazard is no matter, and is held: left free it drifts
    # to where the hazards are no longer doubles
    first = grown.parts[0].base.start
    held = isinstance(grown.parts[0].dist, _Grown)
    free = np.arange(grown.size) != (first if held else -1)
    into = np.eye(grown.size)[:, free]

    def neg_ll(u: Any, ops: Any = AUTOGRAD_OPS) -> Any:
        u = ops.np.dot(into, u)
        v = ops.np.where(positive, ops.np.exp(positive * u), u)
        return grown.neg_ll_grown(v, ops, every, none)

    begun = []
    for of_an_age in _starts(grown, coefs, thetas):
        tried = []
        for u in of_an_age:
            for part in grown.parts if held else ():
                u[part.start] -= u[first] if part.start != first else 0.0
            tried.append((float(neg_ll(u[free], NUMPY_OPS)), u[free]))
        begun.append(
            min(tried, key=lambda pair: np.nan_to_num(pair[0], nan=np.inf))
        )
    begun.sort(key=lambda pair: np.nan_to_num(pair[0], nan=np.inf))
    # (a LogLogistic's has a corner at each age of the data, and more valleys)
    corners = any(isinstance(part.dist, _LogLogistic) for part in grown.parts)
    least = np.inf
    for _, u in begun[:_MOST_STARTS]:
        found = float(optimise_ph(neg_ll, u, quiet=True).fun)
        if abs(found - least) < 1e-6 and not corners:
            break
        least = float(np.fmin(least, found))
    return least


def least_grown(
    lik: Any, coefs: list[npt.NDArray], thetas: list[float]
) -> float | None:
    """What the negative log-likelihood of ``lik`` tends to, at the least, as
    every hazard grows without bound: the best over the shapes that its
    baselines come to. ``None`` where that is not known
    (:func:`grown_likelihoods`). ``coefs`` (each cause's) and ``thetas`` are
    where to start."""
    likelihoods = grown_likelihoods(lik)
    if not likelihoods:
        return None
    with np.errstate(all="ignore"), ignoring_warnings():
        return min(_least_of(grown, coefs, thetas) for grown in likelihoods)
