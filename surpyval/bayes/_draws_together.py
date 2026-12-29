"""A regression's function at every draw of a posterior, asked in a few calls.

A prediction averages the function over a thousand draws or so of the
parameters. Called once a draw, nearly all of its time went to the calls and
not to the arithmetic. Here every pair of a draw and a time is a row of its
own, as the rows of data are: the distribution's parameters are the draw's,
and the covariates' part is worked out draw by draw, as it was, since a matrix
product over all of them can round differently.

The numbers are the same to the last bit, which is what limits it:

- to SurPyval's own fitters and laws, and of these to :data:`LAWS`. A law, a
  fitter or a multiplier of the user's own can be written for one draw. (A
  Gamma and a GeneralizedGamma stop their series on the whole call, and a
  value then depends on those beside it; a GeneralizedF is a GeneralizedGamma
  near that limit. The hazards of a BirnbaumSaunders and an InverseGaussian
  take one of two orders of the same steps by the whole call, and differ in
  the last digit, 3e-16 of the value. A Beta4 and a Uniform take one range a
  call.)
- to draws of an ordinary size (:func:`_ordinary`). Some laws choose between
  a formula and its logs for the whole call, by the largest of its numbers.
  Any other draw is asked by itself.
- to powers that numpy takes alike (:func:`_same_power`). So a fit whose shape
  is held at 2 has its draws asked one by one.

At thousands of times a draw's arithmetic outweighs its call, and a row for
every pair is the slower way: there each draw has its own call too
(``_FEWEST``). A Royston-Parmar baseline is no law of :data:`LAWS`, and the
frailty and spline fits have loops of their own; both are as they were.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.univariate.regression._log_age import name_of_ours

#: The laws whose functions give a row the same number whatever is beside it,
#: at ordinary parameters.
LAWS = frozenset(
    {
        "Beta",
        "ExpoWeibull",
        "Exponential",
        "Gompertz",
        "Gumbel",
        "GumbelLEV",
        "LogLogistic",
        "LogNormal",
        "Logistic",
        "Normal",
        "Rayleigh",
        "Weibull",
    }
)
#: Draws times times in one call.
_AT_ONCE = 100_000
#: The fewest draws in a block that are worth one call: at more than 4,000
#: times (``_AT_ONCE / _FEWEST``) each draw has its own. Measured with 1,024
#: draws of a WeibullPH, one call a draw beside blocks: 93 and 43 ms at 1,000
#: times, 137 and 116 at 3,000, 169 and 170 at 4,000, and at 20,000, where the
#: blocks were kept, 699 and 1,120.
_FEWEST = 25
#: A number in here, or one over it, is of an ordinary size.
_LARGE = 1e30


def _ordinary(values: npt.NDArray, positive: bool) -> npt.NDArray:
    """Which draws (the rows of ``values``) have numbers of an ordinary size
    alone: none larger than ``_LARGE`` and, of what is to be ``positive``, none
    below one over it. (A life that is linear in the stress can be negative.)
    """
    fits = np.abs(values) < _LARGE
    if positive:
        fits &= values > 1.0 / _LARGE
    return fits.all(axis=1)


def _same_power(values: npt.NDArray) -> npt.NDArray:
    """Which draws (the rows) have no exponent among their ``values``, or one
    below them, that numpy has a way of its own for when it is one number (an
    array of one number too): a square, a root or a reciprocal, whose last
    digit can be another than that of the power taken row by row."""
    own = np.isin(values, (0.5, 2.0)) | np.isin(values - 1.0, (-1.0, 0.5, 2.0))
    return ~own.any(axis=1)


def _linear(fitter: Any) -> str | None:
    """``"phi"`` for a proportional hazards, accelerated failure time or
    proportional odds fitter with ``exp(beta'Z)``, ``"sum"`` for an additive
    hazards one, by class; ``None`` for any other."""
    from surpyval.univariate.regression._fit_skeleton import LogLinearPhi
    from surpyval.univariate.regression.accelerated_failure_time import (
        aft_fitter,
    )
    from surpyval.univariate.regression.additive_hazards import (
        additive_hazards_fitter,
    )
    from surpyval.univariate.regression.proportional_hazards import (
        proportional_hazards_fitter,
    )
    from surpyval.univariate.regression.proportional_odds import (
        proportional_odds_fitter,
    )

    kind = type(fitter)
    if kind is proportional_hazards_fitter.ProportionalHazardsFitter:
        return "phi" if fitter.phi is LogLinearPhi.phi else None
    if kind in (
        aft_fitter.AFTFitter,
        proportional_odds_fitter.ProportionalOddsFitter,
    ):
        return "phi"
    if kind is additive_hazards_fitter.AdditiveHazardsFitter:
        return "sum"
    return None


def _by_rows(fitter: Any) -> str | None:
    """The method that gives a distributional or an accelerated life fitter's
    law its parameters at each row, by class; ``None`` for any other."""
    from surpyval.univariate.regression.accelerated_life import (
        parameter_substitution,
    )
    from surpyval.univariate.regression.distributional import (
        fitter as distributional,
    )
    from surpyval.univariate.regression.distributional import (
        mixture_cure,
        promotion_time,
        zero_inflated,
    )

    kind = type(fitter)
    if kind in (
        distributional.DistributionalFitter,
        mixture_cure.MixtureCureFitter,
        promotion_time.PromotionTimeCureFitter,
        zero_inflated.ZeroInflatedFitter,
    ):
        return "_dist_params_at"
    if kind is parameter_substitution.ParameterSubstitutionFitter:
        return "_dist_params_by_row"
    return None


def _as_written(thing: Any) -> bool:
    """Whether no function of its class has another set in its place on the
    law or the fitter ``thing`` itself, which could be written for one
    draw."""
    kind = type(thing)
    return not any(
        callable(v) and hasattr(kind, k) for k, v in vars(thing).items()
    )


def _ours(fitter: Any) -> bool:
    """Whether the fitter's law is one of :data:`LAWS`, or units of one that
    may never fail or fail at 0, with nothing of the user's set on either."""
    dist = fitter.dist
    law = getattr(dist, "latency", dist)
    if name_of_ours(law) not in LAWS or not type(dist).__module__.startswith(
        "surpyval."
    ):
        return False
    if not all(_as_written(thing) for thing in (dist, law, fitter)):
        return False
    # (a fitter's ``Hf_dist`` is the law's ``Hf``)
    return all(
        v == getattr(dist, name.removesuffix("_dist"), None)
        for name, v in vars(fitter).items()
        if name.endswith("_dist") and callable(v)
    )


class _Rows:
    """The draws' parameters at each of ``n`` rows, and a call of the fitter
    with those of some draws."""

    def __init__(self, fitter: Any, Z: Any, draws: npt.NDArray, n: int):
        self.fitter, self.n, self.draws = fitter, n, draws
        self.linear = _linear(fitter)
        # What each draw has at every row, or once for all of them
        if self.linear is not None:
            k = fitter.k_dist
            self.lines = np.array([np.ravel(np.dot(Z, d[k:])) for d in draws])
            self.at = [draws[:, [i]] for i in range(k)]
            single = [True] * k
            part, positive = self.lines, self.linear == "phi"
            self.good = _ordinary(np.exp(part) if positive else part, positive)
        else:
            self.method = str(_by_rows(fitter))
            find = getattr(fitter, self.method)
            self.rows = Z
            if self.method == "_dist_params_by_row":
                self.rows = fitter._stress_matrix(Z)
            each = [find(self.rows, tuple(d)) for d in draws]
            self.at = [
                np.array([np.ravel(v[i]) for v in each], dtype=float)
                for i in range(len(each[0]))
            ]
            single = [np.size(v) == 1 for v in each[0]]
            self.good = np.ones(len(draws), dtype=bool)
        for i, (low, _) in enumerate(fitter.dist.bounds):
            self.good &= _ordinary(self.at[i], low is not None)
            if single[i]:
                self.good &= _same_power(self.at[i])

    def __call__(
        self, name: str, x: npt.NDArray, some: npt.NDArray
    ) -> npt.NDArray:
        """The fitter's function ``name`` at the times ``x`` (one a row), at
        ``some`` of the draws."""
        shape = (some.size, self.n)
        ages = np.broadcast_to(x, shape).ravel()
        at = [np.broadcast_to(v[some], shape).ravel() for v in self.at]
        fitter = self.fitter
        if self.linear is not None:
            # A covariate that is beta'Z, whose coefficient is 1
            line = np.broadcast_to(self.lines[some], shape).reshape(-1, 1)
            out = getattr(fitter, name)(ages, line, *at, 1.0)
        else:
            fitter = copy.copy(fitter)
            setattr(fitter, self.method, lambda Z, params: at)
            Z = np.atleast_2d(np.asarray(self.rows, dtype=float))
            Z = np.broadcast_to(Z, (self.n, Z.shape[1]))
            Z = np.tile(Z, (some.size, 1))
            out = getattr(fitter, name)(ages, Z, *self.draws[some[0]])
        return np.asarray(out, dtype=float).reshape(shape)


def values(
    fitter: Any, name: str, x: Any, Z: Any, draws: npt.NDArray
) -> npt.NDArray:
    """The function ``name`` (``sf``, ``ff``, ``df`` or ``hf``) of the
    regression ``fitter`` at the times ``x`` and the rows ``Z``, at each of
    the ``draws`` of its parameters: one row per draw."""
    fn = getattr(fitter, name)

    def alone(draw: npt.NDArray) -> npt.NDArray:
        return np.asarray(fn(x, Z, *draw), dtype=float)

    together = (
        len(draws) > 1
        and np.ndim(x) == 1
        and np.ndim(Z) in (1, 2)
        and (_linear(fitter) is not None or _by_rows(fitter) is not None)
        and _ours(fitter)
    )
    if not together:
        return np.stack([alone(d) for d in draws])
    first = alone(draws[0])
    n = first.size
    if first.ndim != 1 or n == 0 or n * _FEWEST > _AT_ONCE:
        return np.stack([first, *(alone(d) for d in draws[1:])])
    out = np.empty((len(draws), n))
    out[0] = first
    step = max(1, _AT_ONCE // n)
    for a in range(1, len(draws), step):
        block = np.arange(a, min(a + step, len(draws)))
        rows = _Rows(fitter, Z, np.asarray(draws[block], dtype=float), n)
        if rows.good.any():
            out[block[rows.good]] = rows(name, x, np.flatnonzero(rows.good))
        for i in block[~rows.good]:
            out[i] = alone(draws[i])
    return out
