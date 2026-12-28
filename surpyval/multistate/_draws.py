"""The transitions' hazards at many draws of their parameters, together.

A prediction of a Bayesian multi-state model solves the model at each of
1,000 draws. On the clock going forward all of them are solved on one grid,
and the hazards at its nodes were most of the work, a call for each draw and
transition: here one call gives them for a piece of the draws.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.parametric import Parametric
from surpyval.univariate.regression._fit_skeleton import LogLinearPhi
from surpyval.univariate.regression._log_age import name_of_ours
from surpyval.univariate.regression.accelerated_failure_time.aft_fitter import (  # noqa: E501
    AFTFitter,
)
from surpyval.univariate.regression.parametric_regression_model import (
    ParametricRegressionModel,
)
from surpyval.univariate.regression.proportional_hazards.proportional_hazards_fitter import (  # noqa: E501
    ProportionalHazardsFitter,
)
from surpyval.univariate.regression.proportional_odds.proportional_odds_fitter import (  # noqa: E501
    ProportionalOddsFitter,
)

#: The most draws of a piece
PIECE = 200
#: The most numbers of a piece's matrices, one a node of the grid: of a grid
#: of many nodes a piece is fewer draws
MOST_NUMBERS = 1_000_000
#: The distributions whose functions take a parameter for each time, with the
#: value that they give for one alone, to rounding (``bayes/
#: test_multistate_draws_together``). (Not the Uniform: it takes numbers only.)
TAKE_ARRAYS = frozenset(
    {
        "Beta",
        "Exponential",
        "ExpoWeibull",
        "Gamma",
        "GeneralizedGamma",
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


def _takes_arrays(dist: Any) -> bool:
    return dist is not None and name_of_ours(dist) in TAKE_ARRAYS


class _Plain:
    """One transition's distribution at each draw."""

    def __init__(self, models: list) -> None:
        self.dist = models[0].dist
        self.params = np.array([m.params for m in models], dtype=float)
        self.gamma = np.array([m.gamma for m in models], dtype=float)

    @staticmethod
    def of(models: list) -> bool:
        """Whether this reads the ``models``."""
        dist = getattr(models[0], "dist", None)
        return _takes_arrays(dist) and all(
            type(m) is Parametric
            and m.dist is dist
            and m.hr == 1
            and m.lfp_p == 1
            and m.f0 == 0
            for m in models
        )

    def __call__(
        self, t: npt.NDArray, z: npt.NDArray, rate: bool
    ) -> npt.NDArray:
        # (as Parametric.Hf and hf for such a model)
        at = np.tile(t, len(self.params)) - np.repeat(self.gamma, t.size)
        params = np.repeat(self.params, t.size, axis=0).T
        f = self.dist.hf if rate else self.dist.Hf
        out: npt.NDArray = np.where(
            at < self.dist.support[0], 0.0, f(at, *params)
        )
        return out


class _Regression:
    """One transition's regression at each draw, at one row of covariates:
    there the coefficients of a draw are one number, ``beta'z``, which is
    given as the covariate of a model whose coefficient is 1."""

    def __init__(self, models: list) -> None:
        self.models = models
        self.first = models[0]
        self.k = self.first.k_dist
        self.params = np.array([m._eval_params() for m in models], dtype=float)

    @staticmethod
    def of(models: list) -> bool:
        """Whether this reads the ``models``."""
        family = getattr(models[0], "model", None)
        return (
            all(
                type(m) is ParametricRegressionModel and m.model is family
                for m in models
            )
            and (
                type(family) in (AFTFitter, ProportionalOddsFitter)
                or type(family) is ProportionalHazardsFitter
                and family.phi is LogLinearPhi.phi
            )
            and _takes_arrays(models[0].distribution)
        )

    def __call__(
        self, t: npt.NDArray, z: npt.NDArray, rate: bool
    ) -> npt.NDArray:
        # (as ParametricRegressionModel._eval)
        effect = [
            np.dot(np.ravel(m._centred(z[None, :])), p[self.k :])
            for m, p in zip(self.models, self.params)
        ]
        at = np.tile(t, len(self.models))
        lower = self.first.distribution.support[0]
        below = at < lower
        if np.any(below):
            at = np.where(below, lower + 1.0, at)
        params = np.repeat(self.params[:, : self.k], t.size, axis=0).T
        family = self.first.model
        f = family.hf if rate else family.Hf
        out = np.asarray(f(at, np.repeat(effect, t.size)[:, None], *params, 1))
        return np.where(below, 0.0, out)


class Together:
    """The hazards of a piece of the draws at the covariates ``z``:
    ``draws`` has each draw's models, in the order of the transitions, and
    ``own(model, t, z, rate)`` asks one of them, where a transition's cannot
    be read together."""

    def __init__(self, draws: list, z: npt.NDArray, own: Any) -> None:
        self.size, self.z, self.own = len(draws), z, own
        self.models = [list(models) for models in zip(*draws)]
        self.read = [
            next((c(m) for c in (_Plain, _Regression) if c.of(m)), None)
            for m in self.models
        ]

    def __call__(self, t: npt.NDArray, rate: bool) -> npt.NDArray:
        """``(draws, len(t), transitions)``: the cumulative hazards (the
        hazards with ``rate``) at the times ``t``."""
        out = np.empty((self.size, t.size, len(self.models)))
        with np.errstate(all="ignore"):
            for h, (models, read) in enumerate(zip(self.models, self.read)):
                if read is None:
                    for d, m in enumerate(models):
                        out[d, :, h] = np.ravel(self.own(m, t, self.z, rate))
                    continue
                values = np.asarray(read(t, self.z, rate), dtype=float)
                out[:, :, h] = values.reshape(self.size, t.size)
        return out


def in_pieces(draws: list, numbers: int) -> Iterator[list]:
    """The ``draws`` in pieces that are read together, each of ``numbers``
    numbers in its matrices."""
    most = int(np.clip(MOST_NUMBERS // max(numbers, 1), 1, PIECE))
    for start in range(0, len(draws), most):
        yield draws[start : start + most]


__all__ = ["Together", "in_pieces"]
