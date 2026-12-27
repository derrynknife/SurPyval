"""Bayesian fits of the parametric regressions: priors on the coefficients
and on the baseline's parameters.

``WeibullPH.fit_bayes(x, Z, c, priors=...)``, ``AFT(dist).fit_bayes`` and
``AcceleratedLife(dist, life_model).fit_bayes`` come here. The posterior
is the fitter's own likelihood (every censoring and truncation ``fit``
takes) times the priors, approximated by the Laplace engine
(:mod:`surpyval.bayes.engines.laplace`): a normal at the posterior's peak
on the parameters' unconstrained scale, checked against the exact
posterior by importance sampling. For the exact posterior, sample it with
PyMC through :mod:`surpyval.pymc`, whose regression likelihoods are this
fitter's.

How it is computed
------------------
- The maximum-likelihood fit is made first, as a user would call it. It
  gives the data as the fitter reads them, the parameters' names and
  ranges, the comparison in the summary, and the search's start.
- The posterior's peak is found on the parameters' unconstrained scale
  (the log of a positive parameter), and its curvature there gives the
  normal's covariance, correlations included (a baseline's scale and a
  coefficient are strongly correlated whenever a covariate's mean is far
  from 0, a temperature in kelvin), so the covariates are used as given;
  nothing is standardised in the model.
- A coefficient of ``exp(beta'Z)`` with no prior gets
  ``Normal(0, 2.5 / sd)``, ``sd`` its covariate's standard deviation in
  the data (:data:`COEFFICIENT_SCALE`): weakly informative, and the same
  whatever the covariate's unit; a proportional odds model's the same,
  on its log odds ratio; an additive hazards model's, a hazard per unit
  of the covariate, ``Normal(0, 2.5 r / sd)`` with ``r`` the data's
  failures per unit of time at risk. Every other parameter with no prior is
  flat on its unconstrained scale, as for ``Weibull.fit_bayes``. The
  defaults used are listed on the result (``default_priors``) and in its
  summary.
"""

from __future__ import annotations

import copy
import warnings
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.bayes._quantile import predictive_quantile
from surpyval.bayes.engines.grid import weighted_quantile
from surpyval.bayes.posterior import Posterior
from surpyval.bayes.prior import (
    BoundPriors,
    FlatAtMeans,
    NormalOnScale,
    PowerPrior,
    PriorSpec,
)
from surpyval.bayes.result import (
    BayesianResult,
    fit_target,
    interval_levels,
)
from surpyval.bayes.target import (
    Reparameterisation,
    Target,
    register_adapter,
    register_target,
)
from surpyval.serialisation import require_model_tag, stamp_schema
from surpyval.univariate.regression._fit_skeleton import (
    BaselineAtOriginError,
)
from surpyval.utils.no_maximum import AT_A_MAXIMUM
from surpyval.utils.rows_as_read import known_to_have_failed, rows_as_read
from surpyval.utils.shapes import (
    check_paired_rows,
    covariate_rows,
    keeps_query_shape,
    paired_shape,
)
from surpyval.utils.surpyval_data import SurpyvalData
from surpyval.utils.validation import check_alpha_ci
from surpyval.utils.warnings import ignoring_warnings
from surpyval.utils.ways_out import names_its_missing_bounds

#: The default prior on a coefficient of ``exp(beta'Z)`` is
#: ``Normal(0, COEFFICIENT_SCALE / sd)``, ``sd`` the covariate's standard
#: deviation: a change of 2.5 in the log hazard (or log life) for one
#: standard deviation of the covariate is one prior standard deviation.
COEFFICIENT_SCALE = 2.5
#: The families ``fit_bayes`` covers, by the fitted model's ``kind``.
COVERED = (
    "Proportional Hazard",
    "Accelerated Failure Time",
    "Accelerated Life",
    "Proportional Odds",
    "Additive Hazard",
)
#: The Laplace engine's draws for a regression: each predictive value is
#: a sum over them, through the fitted model's own functions.
DRAWS = 1024
_ON = ("sf", "ff", "Hf", "hf", "df")

_NOT_HERE = {
    "w": "weights (the posterior of a weighted pseudo-likelihood is not a "
    "posterior; use fit(..., w=) for the weighted estimate, or counts n "
    "for identical units)",
    "penalizer": "a penalty (a prior on the coefficients is the Bayesian "
    "penalty: priors={'coef_0': surpyval.Normal.from_params([0, s])}; "
    "fit(..., penalizer=) gives the penalised maximum-likelihood fit)",
    "l1_ratio": "a penalty (use fit(..., penalizer=, l1_ratio=), or a prior "
    "on the coefficients)",
    "init": "a starting point (the search for the posterior's peak "
    "starts from the maximum-likelihood fit)",
    "center": "centring (the normal's covariance holds the correlations "
    "between the parameters, so the covariates are used as given)",
}


def refuse_options(what: str, options: dict) -> None:
    """Refuse the arguments of ``fit`` that a Bayesian regression does
    not take, each with what to do instead."""
    for k in options:
        if k in _NOT_HERE:
            raise ValueError(f"{what} does not take {k}: {_NOT_HERE[k]}.")
    if options:
        raise ValueError(
            f"{what} does not take {', '.join(sorted(options))}. It takes "
            "the data (x, Z, c, n, t, tl, tr), priors, fixed, method and "
            "importance."
        )


def refuse_time_varying(Z: Any) -> None:
    from surpyval.univariate.regression.tvc_path import CovariatePath
    from surpyval.univariate.regression.tvc_schedule import StepSchedule

    if isinstance(Z, (CovariatePath, StepSchedule, dict)):
        raise ValueError(
            "fit_bayes does not take time-varying covariates in this "
            "version: it covers covariates fixed for each unit, with the "
            "proportional hazards, accelerated failure time, proportional "
            "odds, additive hazards and accelerated life fitters. Use "
            "fit_tvc for the maximum-likelihood fit."
        )


def _is_mixture_cure(mle: Any) -> bool:
    """Whether ``mle`` is a mixture-cure regression's fit."""
    from surpyval.univariate.regression.distributional.mixture_cure import (
        MixtureCureModel,
    )

    return isinstance(mle, MixtureCureModel)


def _spline_knots(mle: Any) -> npt.NDArray | None:
    """The knots (log time) of a regression on the Royston-Parmar spline
    baseline, or ``None`` for any other baseline."""
    from surpyval.univariate.regression.royston_parmar_regression import (
        SplineBaseline,
    )

    dist = getattr(mle, "dist", None)
    if isinstance(dist, SplineBaseline):
        return np.asarray(dist.knots, dtype=float)
    return None


def _is_distributional(mle: Any) -> bool:
    """Whether ``mle`` is the fit of a regression with covariates on
    every parameter (``Distributional``, and the mixture-cure,
    promotion-time cure and zero-inflated regressions built on it)."""
    from surpyval.univariate.regression.distributional.model import (
        DistributionalRegressionModel,
    )

    return isinstance(mle, DistributionalRegressionModel)


#: The parameters of a distribution that are a time (power 1) or one
#: over a time (power -1) and can take the identity link: a location on
#: the whole line, and a Gompertz's ``shape`` (the hazard is ``rate
#: e^{shape t}``). A coefficient on the identity link is in that unit
#: per unit of its covariate. Every other parameter that takes the
#: identity link is a location of log time or has no unit.
_TIME_POWER = {
    ("Normal", "mu"): 1,
    ("Gumbel", "mu"): 1,
    ("GumbelLEV", "mu"): 1,
    ("Logistic", "mu"): 1,
    ("Gompertz", "shape"): -1,
}


def _time_spread(data: Any) -> float:
    """The spread of the data's times: their standard deviation, each
    row counted ``n`` times (the middle of an interval, the known end of
    a left- or right-censored row). It rescales with the unit of time
    and does not move with the clock's origin."""
    n = np.asarray(data.n, dtype=float)
    x = np.asarray(data.x, dtype=float)
    if x.ndim == 2:
        lo = np.where(np.isfinite(x[:, 0]), x[:, 0], x[:, 1])
        hi = np.where(np.isfinite(x[:, 1]), x[:, 1], x[:, 0])
        x = 0.5 * (lo + hi)
    keep = np.isfinite(x)
    if not keep.any():
        return float("nan")
    x, n = x[keep], n[keep]
    mean = float(np.sum(n * x) / n.sum())
    return float(np.sqrt(np.sum(n * (x - mean) ** 2) / n.sum()))


def _coefficient_units(mle: Any) -> dict[str, tuple[float, str]]:
    """``{name: (unit, words)}`` for the coefficients that are not a
    change in a log, a logit or another link's scale with no unit, but a
    quantity in the unit of time per unit of the covariate: an additive
    hazards model's (a hazard), and a distributional regression's on
    the identity link of a location in time or of a Gompertz's
    ``shape``. The unit is the data's own (so that it rescales with the
    unit of time as the coefficient does); the default prior's scale
    and the peak search's steps are multiplied by it."""
    if mle.kind == "Additive Hazard":
        unit = _hazard_unit(mle.data)
        words = f"the data's failures per unit of time at risk ({unit:.4g})"
        return {name: (unit, words) for name in _coefficient_names(mle)}
    if not _is_distributional(mle):
        return {}
    fitter = mle.model
    latency = getattr(mle.dist, "latency", mle.dist)
    family = str(getattr(latency, "name", ""))
    out: dict[str, tuple[float, str]] = {}
    names = list(mle.parameter_names)
    at = int(mle.k_dist)
    for i, cols in enumerate(mle.covariate_positions):
        m = int(np.size(cols))
        power = _TIME_POWER.get((family, names[i]), 0)
        if power and fitter.links[i] == "identity":
            spread = _time_spread(mle.data)
            for name in names[at : at + m]:
                if power > 0:
                    out[name] = (
                        spread,
                        f"the spread of the data's times ({spread:.4g})",
                    )
                else:
                    out[name] = (
                        1.0 / spread if spread > 0 else float("nan"),
                        "one over the spread of the data's times "
                        f"({spread:.4g})",
                    )
        at += m
    return out


def _incidence_default(mle: Any) -> tuple[str, Any] | None:
    """``(name, prior)``: the proper prior a cure or
    zero-inflation model's own parameter gets where it is given none,
    or ``None`` for a model without one.

    - A mixture-cure regression's ``lfp_p`` (the probability of ever
      failing at the reference row): uniform on (0, 1).
    - A zero-inflated regression's ``f0`` (the probability of a failure
      at time 0 at the reference row): uniform on (0, 1).
    - A promotion-time cure regression's ``theta`` (the ceiling of the
      cumulative hazard at the reference row): Exponential with rate 1,
      under which the cure fraction there, ``exp(-theta)``, is uniform
      on (0, 1).

    None has a unit of time or of a covariate."""
    from surpyval.bayes.prior import from_distribution, uniform

    if _is_mixture_cure(mle):
        return "lfp_p", uniform(0.0, 1.0)
    if not _is_distributional(mle):
        return None
    names = list(mle.parameter_names)
    kind = type(mle).__name__
    if kind == "ZeroInflatedModel" and "f0" in names:
        return "f0", uniform(0.0, 1.0)
    if kind == "PromotionTimeCureModel" and "theta" in names:
        import surpyval

        prior = from_distribution(surpyval.Exponential.from_params([1.0]))
        return "theta", prior
    return None


def _coefficient_columns(mle: Any) -> dict[str, int]:
    """``{name: its column of Z}`` for the parameters that are
    coefficients of a covariate: a proportional hazards, accelerated
    failure time, proportional odds or additive hazards model's with the
    log-linear link, and every coefficient of a regression with
    covariates on every parameter (each on its parameter's link; the
    mixture-cure, promotion-time cure and zero-inflated regressions'
    among them)."""
    if _is_distributional(mle):
        return dict(mle._coefficient_columns())
    return {name: k for k, name in enumerate(_coefficient_names(mle))}


def _coefficient_names(mle: Any, data: Any = None) -> list[str]:
    """The parameters that are coefficients of the covariates: those of
    ``exp(beta'Z)`` in a proportional hazards, accelerated failure time
    or proportional odds model with the log-linear link, and of the
    hazard added, ``beta'Z``, in an additive hazards model. (An
    accelerated life model's are its life model's parameters, and a
    custom ``phi``'s need not be one per covariate.)"""
    from surpyval.univariate.regression._fit_skeleton import LogLinearPhi

    if mle.kind == "Accelerated Life":
        return []
    phi = getattr(mle.model, "phi", LogLinearPhi.phi)
    if phi is not LogLinearPhi.phi:
        return []
    names = list(mle.parameter_names)[mle.k_dist :]
    # (a loaded maximum-likelihood fit holds no data: the target's)
    Z = (mle.data if data is None else data).Z
    return names if len(names) == np.shape(Z)[1] else []


def _covariate_sds(data: Any) -> npt.NDArray:
    """Each covariate's standard deviation in the data, the rows weighted
    by their counts."""
    Z = np.asarray(data.Z, dtype=float)
    n = np.asarray(data.n, dtype=float)
    mean = np.sum(n[:, None] * Z, axis=0) / n.sum()
    out: npt.NDArray = np.sqrt(
        np.sum(n[:, None] * (Z - mean) ** 2, axis=0) / n.sum()
    )
    return out


#: The centrings that are shifts of unconstrained coordinates by
#: ``+-beta' zbar`` (affine in phi).
_AFFINE = {
    ("Proportional Hazard", "Exponential"),
    ("Accelerated Failure Time", "Weibull"),
    ("Accelerated Failure Time", "LogLogistic"),
    ("Accelerated Failure Time", "Exponential"),
    ("Accelerated Failure Time", "Gamma"),
    ("Accelerated Failure Time", "LogNormal"),
}

#: The accelerated failure time families on the whole line, whose
#: location a covariate's origin scales (``mu = mu_c e^{beta' zbar}``).
_LOCATION_SCALE = ("Normal", "Gumbel", "Logistic")

#: The covariates' means below which (each relative to its spread) the
#: data count as centred already, and no centring is done.
_CENTRED = 1e-8


def _covariate_means(data: Any) -> npt.NDArray:
    """Each covariate's mean in the data, the rows weighted by their
    counts."""
    Z = np.asarray(data.Z, dtype=float)
    n = np.asarray(data.n, dtype=float)
    out: npt.NDArray = np.sum(n[:, None] * Z, axis=0) / n.sum()
    return out


def _known_means(data: Any, bound: Any) -> npt.NDArray:
    """The covariates' means over every row the posterior knows: the
    data's, and an earlier fit's held as a power prior
    (``prior.from_fit``), at its weight. A power prior at weight 1 is
    then centred where the pooled fit is, and its posterior is the
    pooled one's, term for term."""
    Zs = [np.asarray(data.Z, dtype=float)]
    ns = [np.asarray(data.n, dtype=float)]
    for j in getattr(bound.spec, "joint", []):
        old = getattr(getattr(j, "target", None), "data", None)
        if not getattr(j, "is_likelihood", False) or old is None:
            continue
        Z_old = getattr(old, "Z", None)
        if Z_old is None or np.shape(Z_old)[1:] != Zs[0].shape[1:]:
            continue
        Zs.append(np.asarray(Z_old, dtype=float))
        ns.append(float(j.weight) * np.asarray(old.n, dtype=float))
    Z, n = np.concatenate(Zs), np.concatenate(ns)
    out: npt.NDArray = np.sum(n[:, None] * Z, axis=0) / n.sum()
    return out


def design_collinearity(data: Any) -> float:
    """The smallest eigenvalue of the correlation-normalised Gram matrix
    of the design ``[1, Z]`` (rows weighted by their counts): 1 for a
    centred, uncorrelated design, about ``1 / (2 m^2)`` for a covariate
    ``m`` of its spreads from 0. It is what ties a baseline at
    covariates of 0 to the coefficients, and it needs no fit (the
    maximum-likelihood covariance is not always finite where it
    matters)."""
    Z = np.asarray(data.Z, dtype=float)
    n = np.asarray(data.n, dtype=float)
    X = np.column_stack([np.ones(len(Z)), Z])
    G = (X * n[:, None]).T @ X
    d = np.sqrt(np.diag(G))
    with np.errstate(all="ignore"):
        R = G / np.outer(d, d)
    keep = np.isfinite(d) & (d > 0)
    R = R[np.ix_(keep, keep)]
    return float(np.linalg.eigvalsh(0.5 * (R + R.T)).min())


def centring_map(kind: str, dist_name: str) -> Any | None:
    """The baseline of a model at the covariates' means, as a function
    ``(theta, s) -> theta_c`` of the baseline's parameters (columns of
    ``theta``) and ``s = beta' zbar`` per row, with its inverse and the
    log of ``|d phi / d u|`` (``u`` the centred baseline's unconstrained
    parameters), or ``None`` where the family has no closed form.

    A proportional hazards model's cumulative hazard is ``e^{beta'z}
    H0(t)``: at ``z = zbar + z_c`` its baseline is ``e^s H0``, which is
    a member of the family for the Weibull (``alpha e^{-s / shape}``),
    the Exponential (``rate e^s``) and the Gumbel (``mu - sigma s``). An
    accelerated failure time model's is ``H0(e^{beta'z} t)``: its
    baseline ``H0(e^s t)`` is a member of any scale family (the scale
    over ``e^s``, a rate times it, a log-location less ``s``) and of
    the location-scale families on the whole line (``mu`` and
    ``sigma`` both over ``e^s``)."""
    if dist_name == "RoystonParmar" and kind in (
        "Proportional Hazard",
        "Proportional Odds",
    ):
        # log H = s(log t) + beta'z, and logit F = s(log t) - beta'z: the
        # baseline at the means is the spline with its intercept moved
        sign = 1.0 if kind == "Proportional Hazard" else -1.0
        return (
            lambda th, s: np.column_stack([th[:, 0] + sign * s, th[:, 1:]]),
            lambda th, s: np.column_stack([th[:, 0] - sign * s, th[:, 1:]]),
            lambda s: np.zeros_like(s),
            (0,),
        )
    if kind == "Proportional Hazard":
        if dist_name == "Weibull":
            return (
                lambda th, s: np.column_stack(
                    [th[:, 0] * np.exp(-s / th[:, 1]), th[:, 1]]
                ),
                lambda th, s: np.column_stack(
                    [th[:, 0] * np.exp(s / th[:, 1]), th[:, 1]]
                ),
                lambda s: np.zeros_like(s),
                (0,),
            )
        if dist_name == "Exponential":
            return (
                lambda th, s: th * np.exp(s)[:, None],
                lambda th, s: th * np.exp(-s)[:, None],
                lambda s: np.zeros_like(s),
                (0,),
            )
        if dist_name == "Gumbel":
            return (
                lambda th, s: np.column_stack(
                    [th[:, 0] - th[:, 1] * s, th[:, 1]]
                ),
                lambda th, s: np.column_stack(
                    [th[:, 0] + th[:, 1] * s, th[:, 1]]
                ),
                lambda s: np.zeros_like(s),
                (0,),
            )
        return None
    if kind != "Accelerated Failure Time":
        return None
    if dist_name in ("Weibull", "LogLogistic"):
        return (
            lambda th, s: np.column_stack([th[:, 0] * np.exp(-s), th[:, 1:]]),
            lambda th, s: np.column_stack([th[:, 0] * np.exp(s), th[:, 1:]]),
            lambda s: np.zeros_like(s),
            (0,),
        )
    if dist_name == "Exponential":
        return (
            lambda th, s: th * np.exp(s)[:, None],
            lambda th, s: th * np.exp(-s)[:, None],
            lambda s: np.zeros_like(s),
            (0,),
        )
    if dist_name == "Gamma":  # (shape, rate)
        return (
            lambda th, s: np.column_stack([th[:, 0], th[:, 1] * np.exp(s)]),
            lambda th, s: np.column_stack([th[:, 0], th[:, 1] * np.exp(-s)]),
            lambda s: np.zeros_like(s),
            (1,),
        )
    if dist_name == "LogNormal":  # mu is log time's location
        return (
            lambda th, s: np.column_stack([th[:, 0] - s, th[:, 1]]),
            lambda th, s: np.column_stack([th[:, 0] + s, th[:, 1]]),
            lambda s: np.zeros_like(s),
            (0,),
        )
    if dist_name in ("Normal", "Gumbel", "Logistic"):
        # mu and sigma both over e^s: d mu / d mu_c = e^s (sigma, on the
        # log scale, only shifts)
        return (
            lambda th, s: th * np.exp(-s)[:, None],
            lambda th, s: th * np.exp(s)[:, None],
            lambda s: s,
            (0, 1),
        )
    return None


def _hazard_unit(data: Any) -> float:
    """The data's own unit of hazard: the failures over the time at risk
    (the rate of an exponential fitted to them), which rescales with the
    time unit as an additive hazards coefficient does. The time at risk
    runs from a row's entry (its left truncation; else 0, or the
    earliest time where times are negative) to its time: the middle of
    an interval, the upper end of a left-censored row (one of a unit seen
    from an entry on is the interval from there). So it is the same
    for the same lives on a shifted clock with their entries given."""
    n = np.asarray(data.n, dtype=float)
    first, last, c = rows_as_read(data.x, data.c, getattr(data, "t", None))
    low = np.where(np.isfinite(first), first, last)
    end = np.where(c == 2, 0.5 * (low + last), last)
    end = np.where(c == 1, first, end)
    finite = end[np.isfinite(end)]
    origin = min(float(finite.min(initial=0.0)), 0.0)
    tl = getattr(data, "tl", None)
    start = np.full(end.shape, origin)
    if tl is not None:
        tl = np.asarray(tl, dtype=float)
        start = np.where(np.isfinite(tl), tl, origin)
    events = float(n[c != 1].sum())
    at_risk = float(np.nansum(n * np.maximum(end - start, 0.0)))
    return max(events, 1.0) / at_risk if at_risk > 0 else 1.0


def coefficient_priors(
    columns: dict[str, int],
    sds: npt.NDArray,
    spec: PriorSpec,
    fixed: dict,
    units: dict[str, tuple[float, str]] | None = None,
) -> dict:
    """``Normal(0, COEFFICIENT_SCALE / sd)`` for each coefficient with
    no prior: ``columns`` is ``{name: its column of Z}`` and ``sds`` each
    column's standard deviation in the data. A coefficient in ``units``
    (``{name: (unit, words)}``, as :func:`_coefficient_units` gives
    them: a quantity in the unit of time per unit of its covariate) has
    its scale multiplied by its unit. None where a joint prior covers
    every free parameter. (The parametric regressions' and the Cox
    model's default.)

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.bayes.prior import PriorSpec
    >>> from surpyval.bayes.regression import coefficient_priors
    >>> out = coefficient_priors(
    ...     {"coef_0": 0}, np.array([0.5]), PriorSpec.parse(None), {})
    >>> out["coef_0"].scale
    5.0
    """
    units = units or {}
    covered = _covered(spec, fixed)
    if covered is None:
        return {}
    out: dict = {}
    for name, k in columns.items():
        if name in covered:
            continue
        sd = float(sds[k])
        if not sd > 0:
            raise ValueError(
                f"The covariate of {name} is the same for every row, so "
                "the data say nothing about its coefficient and it has no "
                "scale for a default prior. Leave the column out, or give "
                f"the coefficient a prior (priors={{{name!r}: ...}})."
            )
        scale = COEFFICIENT_SCALE / sd
        said = (
            f"{COEFFICIENT_SCALE:g} over the covariate's standard "
            f"deviation ({sd:.4g})"
        )
        if name in units:
            unit, words = units[name]
            if not (np.isfinite(unit) and unit > 0):
                raise ValueError(
                    f"The data's times are all the same, so they give no "
                    f"unit of time for a default prior on {name} (a "
                    "quantity in the unit of time per unit of its "
                    "covariate). Give the coefficient a prior "
                    f"(priors={{{name!r}: ...}})."
                )
            scale *= unit
            said = (
                f"{COEFFICIENT_SCALE:g} times {words}, over the "
                f"covariate's standard deviation ({sd:.4g})"
            )
        out[name] = NormalOnScale(
            loc=0.0,
            scale=scale,
            kind="identity",
            said=f"default: Normal(0, {scale:.4g}), which is {said}",
        )
    return out


def _covered(spec: PriorSpec, fixed: dict) -> set | None:
    """The parameters given a prior or fixed; ``None`` where a joint
    prior covers every free parameter (``on_quantities`` with a
    statement for each)."""
    covered = set(spec.single) | set(fixed)
    for j in spec.joint:
        if j.is_likelihood:
            continue
        if j.names is None:
            return None
        covered |= set(j.names)
    return covered


def _default_priors(mle: Any, spec: PriorSpec, fixed: dict) -> dict:
    """``Normal(0, 2.5 / sd)`` for each coefficient with no prior: of
    ``exp(beta'Z)``, or of a proportional odds model's log odds. A
    coefficient that is a quantity in the unit of time per unit of its
    covariate (an additive hazards model's, a distributional
    regression's on a time location's identity link) has its scale
    multiplied by the data's unit (:func:`_coefficient_units`). A cure
    or zero-inflation model's own parameter gets its proper default
    (:func:`_incidence_default`)."""
    covered = _covered(spec, fixed)
    if covered is None:
        return {}
    out: dict = {}
    incidence = _incidence_default(mle)
    if incidence is not None and incidence[0] not in covered:
        # a proper prior: flat on its unconstrained scale, a cure
        # model's posterior has no finite mass (see _check_flat)
        out[incidence[0]] = incidence[1]
    out.update(
        coefficient_priors(
            _coefficient_columns(mle),
            _covariate_sds(mle.data),
            spec,
            fixed,
            _coefficient_units(mle),
        )
    )
    return out


def _mle(fitter: Any, how: Any) -> Any:
    """The maximum-likelihood fit, quietly but for the rows it drops (a
    missing covariate value), which this fit drops too and says so, and
    (a mixture-cure regression) for its finding that the data show no
    cured fraction, said again here; its refusal is this fit's, with the
    reason."""
    from surpyval.utils.no_maximum import quiet_maximum_warnings
    from surpyval.utils.warnings import caller_stacklevel, collecting_warnings

    try:
        with collecting_warnings() as caught:
            with quiet_maximum_warnings(), np.errstate(all="ignore"):
                model = how()
    except ValueError as e:
        far = isinstance(e, BaselineAtOriginError)
        raise (BaselineAtOriginError if far else ValueError)(
            "fit_bayes starts from the maximum-likelihood fit, which "
            f"refuses these data: {e}"
        ) from None
    from surpyval.univariate.regression.proportional_hazards.cox_ph import (
        EVENT_FREE_STRATA,
    )

    for w in caught:
        if str(w.message).startswith(("Dropped ", EVENT_FREE_STRATA)):
            warnings.warn(
                str(w.message), w.category, stacklevel=caller_stacklevel()
            )
    if _is_mixture_cure(model) and model.maximum == "no finite maximum":
        _warn_no_cure(model)
    elif _is_promotion_time(model) and model.maximum == "no finite maximum":
        _warn_no_cure_promotion_time(model)
    return model


def named_by(priors: Any) -> set[str]:
    """The parameters ``priors`` (as ``fit_bayes`` takes them: a dict, a
    joint prior, a list of these) gives a prior."""
    if priors is None:
        return set()
    if isinstance(priors, dict):
        return {str(k) for k in priors}
    if isinstance(priors, (list, tuple)):
        return set().union(*(named_by(p) for p in priors))
    found = {str(k) for k in getattr(priors, "names", None) or ()}
    for part in ("single", "joint"):
        found |= named_by(getattr(priors, part, None))
    return found


def _warn_no_failures_at_zero(mle: Any, priors: Any, fixed: Any) -> None:
    """Warn, for a zero-inflated fit whose ``f0`` coefficients are left
    to their default priors, where the data say nothing about ``f0`` for
    some units, so that its posterior there is the prior's (the
    maintainer's decision of 9 Dec 2026, ``DECISIONS.md``; the default
    priors are unchanged):

    - where ``f0``'s covariates take no more distinct values than ``f0``
      has parameters (the model is saturated: a group per row, such as
      the levels of a factor), a group with no failure at time 0;
    - otherwise, a covariate of ``f0`` that separates the units that
      failed at time 0 from the rest (all of them above, or all below,
      every other unit), so that its coefficient's likelihood has no
      finite maximum.

    No warning where every ``f0`` coefficient is given a prior or is
    fixed: that is what the warning advises."""
    from surpyval.utils.warnings import caller_stacklevel

    coefs = sorted(
        (k for k in mle.phi_param_map if k.startswith("f0_")),
        key=mle.phi_param_map.__getitem__,
    )
    given = named_by(priors) | {str(k) for k in (fixed or {})}
    if coefs and set(coefs) <= given:
        return
    data = mle.data
    x = np.asarray(data.x, dtype=float)
    first = x if x.ndim == 1 else x[:, 0]
    counts = np.asarray(data.n, dtype=float)
    at_zero = (np.asarray(data.c) == 0) & (first == 0.0)
    cols = np.asarray(
        mle.covariate_positions[mle.distribution_param_map["f0"]], dtype=int
    )
    Z = np.asarray(data.Z, dtype=float).reshape(len(first), -1)[:, cols]
    rows, inverse = np.unique(Z, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    units = np.bincount(inverse, weights=counts, minlength=len(rows))
    zeros = np.bincount(inverse, weights=counts * at_zero, minlength=len(rows))
    advice = (
        "Give the incidence (f0) coefficients a prior from what is known "
        "(priors={"
        + ", ".join(f"'{k}': ..." for k in coefs or ["f0"])
        + "}, each a surpyval.Normal.from_params([0.0, scale]), say), or "
        "leave the covariate off f0 (covariates={'f0': [...]})."
    )
    if len(rows) <= 1 + len(cols):
        empty = [g for g in range(len(rows)) if zeros[g] == 0]
        if not empty:
            return
        where = (
            "Z columns " + ", ".join(str(int(c)) for c in cols)
            if cols.size
            else "no covariates"
        )
        listed = "; ".join(
            (
                ", ".join(
                    f"Z[:, {int(c)}] = {v:g}" for c, v in zip(cols, rows[g])
                )
                or "every unit"
            )
            + f": {units[g]:g} unit{'' if units[g] == 1 else 's'}"
            for g in empty
        )
        warnings.warn(
            f"No unit failed at time 0 in {len(empty)} of the "
            f"{len(rows)} groups of f0's covariates ({where}"
            + (f"; coefficients {', '.join(coefs)}" if coefs else "")
            + f"): {listed}. The data say nothing about f0 in such a "
            "group, so the posterior of the probability of a failure at "
            "time 0 there is the prior's (on f0 and its coefficients), "
            f"not the data's. {advice}",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
        return
    failed = float(np.sum(counts * at_zero))
    rest = float(np.sum(counts * ~at_zero))
    if failed == 0:
        # (the maximum-likelihood fit refuses such data first)
        return
    separated = []
    for j, name in zip(range(len(cols)), coefs):
        z_at, z_rest = Z[at_zero, j], Z[~at_zero, j]
        if z_rest.size and (
            z_at.max() < z_rest.min() or z_at.min() > z_rest.max()
        ):
            separated.append(name)
    if not separated:
        return
    warnings.warn(
        f"The covariate(s) of {', '.join(separated)} separate the "
        f"{failed:g} units that failed at time 0 from the other {rest:g} "
        "(all of them on one side), so the coefficient's likelihood has "
        "no finite maximum. The data say nothing about f0 beyond the "
        "units that failed at time 0, so the posterior of the "
        "probability of a failure at time 0 there is the prior's (on f0 "
        f"and its coefficients), not the data's. {advice}",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def _is_promotion_time(mle: Any) -> bool:
    """Whether ``mle`` is a promotion-time cure regression's fit."""
    return _is_distributional(mle) and (
        type(mle).__name__ == "PromotionTimeCureModel"
    )


def _is_zero_inflated(mle: Any) -> bool:
    """Whether ``mle`` is a zero-inflated regression's fit."""
    return _is_distributional(mle) and (
        type(mle).__name__ == "ZeroInflatedModel"
    )


def _warn_no_cure_promotion_time(mle: Any) -> None:
    """Say, as the maximum-likelihood fit says it, that a promotion-time
    cure fit's likelihood has no finite maximum, so that the data do not
    identify the cure fraction."""
    from surpyval.utils.no_maximum import warn_no_maximum

    theta = float(mle.params[list(mle.parameter_names).index("theta")])
    warn_no_maximum(
        f"the maximum-likelihood fit's theta ({theta:.4g}), the ceiling "
        "of the cumulative hazard at the reference row, runs on towards "
        "infinity (or a coefficient without bound), and the cure fraction "
        "exp(-theta) towards 0: the data show no sign of units that never "
        "fail there (no plateau at the end of follow-up), so they do not "
        "identify the cure fraction",
        "The posterior of theta and of the cure fraction is then its "
        "prior's, shaped by F0",
        "give theta a prior from what is known about the cure fraction, "
        "fit F0 alone (a PH or AFT model, or Distributional(dist)), or "
        "follow the units for longer",
    )


def _warn_no_cure(mle: Any) -> None:
    """Say, as the maximum-likelihood fit says it, that a mixture-cure
    fit's likelihood has no finite maximum, so that the data do not
    identify the cure fraction."""
    from surpyval.utils.no_maximum import warn_no_maximum

    p = float(mle.params[list(mle.parameter_names).index("lfp_p")])
    warn_no_maximum(
        f"the maximum-likelihood fit's lfp_p ({p:.4g}), the probability "
        "of ever failing at the reference row, runs on towards 1 (or a "
        "coefficient without bound): the data show no sign of units that "
        "never fail there (no plateau at the end of follow-up), so they "
        "do not identify the cure fraction",
        "The posterior of lfp_p and of the cure fraction is then its "
        "prior's, shaped by the latency",
        "give lfp_p a prior from what is known about the cure fraction, "
        "fit the latency alone (an AFT model or Distributional(dist)), or "
        "follow the units for longer",
    )


def fit(
    fitter: Any,
    x: Any,
    Z: Any,
    c: Any = None,
    n: Any = None,
    t: Any = None,
    *,
    priors: Any = None,
    fixed: dict[str, float] | None = None,
    tl: Any = None,
    tr: Any = None,
    importance: bool = False,
    method: str = "auto",
    **options: Any,
) -> BayesianRegression:
    """The Bayesian fit of a parametric regression; see the fitters'
    ``fit_bayes``."""
    # (what a family's own fit takes beside the data: each parameter's
    # columns and link, for a regression with covariates on every
    # parameter)
    own = {
        k: options.pop(k)
        for k in getattr(fitter, "_bayes_fit_options", ())
        if k in options
    }
    refuse_options("fit_bayes", options)
    refuse_time_varying(Z)

    def how(**center: Any) -> Any:
        return fitter.fit(
            x, Z, c, n, t, fixed=fixed, tl=tl, tr=tr, **own, **center
        )

    try:
        mle = _mle(fitter, how)
        if _is_zero_inflated(mle):
            _warn_no_failures_at_zero(mle, priors, fixed)
        return from_mle(mle, priors, importance, method)
    except BaselineAtOriginError as error:
        return _at_the_means(
            fitter, how, priors, fixed, importance, method, error
        )


def fit_from_df(
    fitter: Any,
    df: Any,
    *,
    priors: Any = None,
    importance: bool = False,
    method: str = "auto",
    **columns: Any,
) -> BayesianRegression:
    """``fit_bayes`` on the columns of a DataFrame, named as
    ``fit_from_df`` names them."""
    from surpyval.utils.dataframe import as_pandas as _as_pandas

    df = _as_pandas(df)
    for k in ("w_col", "penalizer", "l1_ratio", "init", "center"):
        if columns.get(k) is not None:
            refuse_options("fit_bayes_from_df", {k.replace("_col", ""): 1})
        columns.pop(k, None)

    def how(**center: Any) -> Any:
        return fitter.fit_from_df(df, **columns, **center)

    fixed = columns.get("fixed")
    try:
        mle = _mle(fitter, how)
        if _is_zero_inflated(mle):
            _warn_no_failures_at_zero(mle, priors, fixed)
        return from_mle(mle, priors, importance, method)
    except BaselineAtOriginError as error:
        return _at_the_means(
            fitter, how, priors, fixed, importance, method, error
        )


def _at_the_means(
    fitter: Any,
    how: Any,
    priors: Any,
    fixed: Any,
    importance: bool,
    method: str,
    error: ValueError,
) -> BayesianRegression:
    """The fit with its baseline at the covariates' means, where the one at
    covariates of 0 is past the largest number there is (a covariate near
    1000): the same posterior and the same predictions, less the numbers of
    the baseline's parameters that move with the covariates' origin. A
    prior or a value given to one of those is about the baseline at 0, so
    the fit is then refused as it was, with ``error``."""
    from surpyval.univariate.regression._fit_skeleton import centred_copy
    from surpyval.utils.warnings import caller_stacklevel

    try:
        kept = _mle(fitter, lambda: how(center=True))
    except (TypeError, ValueError):
        raise error from None
    mapping = centring_map(kept.kind, getattr(kept.dist, "name", ""))
    if mapping is None or _spline_knots(kept) is not None:
        raise error
    names = [list(kept.parameter_names)[j] for j in mapping[3]]
    given = named_by(priors) | {str(k) for k in (fixed or {})}
    if given & set(names) or holds_earlier_data(priors):
        raise error
    center = np.array(kept.center, dtype=float)
    plain = copy.copy(kept)
    plain.data = centred_copy(kept.data, center)
    plain.center = np.zeros_like(center)
    model = from_mle(plain, priors, importance, method)
    model._keep_at(center, names)
    warnings.warn(
        f"{model._not_held(names[0])} Every prediction is unchanged.",
        stacklevel=caller_stacklevel(),
    )
    return model


def holds_earlier_data(priors: Any) -> bool:
    """Whether the priors hold an earlier fit's data (which are read at
    covariates of 0)."""
    if isinstance(priors, (list, tuple)):
        return any(holds_earlier_data(p) for p in priors)
    if bool(getattr(priors, "is_likelihood", False)):
        return True
    joint = getattr(priors, "joint", None)
    return isinstance(joint, list) and holds_earlier_data(joint)


def _check_covered(mle: Any) -> None:
    """Refuse the families ``fit_bayes`` does not cover, and a design
    the data do not determine."""
    if mle.kind not in COVERED and not _is_distributional(mle):
        raise ValueError(
            f"fit_bayes covers the proportional hazards, accelerated "
            f"failure time, proportional odds, additive hazards, "
            f"accelerated life, distributional, mixture-cure, "
            f"promotion-time cure and zero-inflated fitters; this is a "
            f"{mle.kind} model. Use fit for its maximum-likelihood fit "
            "and that fit's bounds."
        )
    aliased = np.atleast_1d(getattr(mle, "aliased", ())).astype(int)
    if aliased.size:
        names = list(mle.parameter_names)
        which = ", ".join(names[mle.k_dist + j] for j in aliased.tolist())
        raise ValueError(
            f"The data do not determine {which} (the coefficient of a "
            "column that is constant or a combination of the others). "
            "Leave the column out."
        )


def centring_reparam(
    bound: Any,
    all_names: list[str],
    k: int,
    names: list[str],
    zbar: npt.NDArray,
    sds: npt.NDArray,
    mapping: tuple,
    affine: bool,
) -> Any | None:
    """The engines' working coordinates for a model with coefficients of
    ``exp(beta'Z)``: the baseline at the covariates' means ``zbar`` in
    place of the baseline at covariates of 0, by ``mapping``
    (:func:`centring_map`). ``all_names`` are every parameter's names,
    the first ``k`` the baseline's, and ``names`` the coefficients', a
    column of ``Z`` each (``sds`` the columns' spreads). ``None`` where
    the covariates are centred already or a baseline parameter the map
    changes is held fixed."""
    to_c, from_c, log_det_s, changed = mapping
    if any(all_names[j] in bound.fixed for j in changed):
        return None
    if np.all(np.abs(zbar) <= _CENTRED * np.where(sds > 0, sds, 1.0)):
        return None
    coef_idx = [all_names.index(nm) for nm in names]
    transforms = [bound.transforms[i] for i in range(k)]

    def s_of(theta: npt.NDArray) -> npt.NDArray:
        out: npt.NDArray = theta[:, coef_idx] @ zbar
        return out

    def to_free(theta: npt.NDArray) -> npt.NDArray:
        return np.stack(
            [bound.transforms[i].to_phi(theta[:, i]) for i in bound.free_idx],
            axis=1,
        )

    def full(free: npt.NDArray) -> npt.NDArray:
        out: npt.NDArray = bound.full_theta(np.atleast_2d(free))
        return out

    def forward(phi: npt.NDArray) -> npt.NDArray:
        theta = full(phi)
        s = s_of(theta)
        with np.errstate(all="ignore"):
            theta[:, :k] = to_c(theta[:, :k], s)
        return to_free(theta)

    def inverse(u: npt.NDArray) -> npt.NDArray:
        theta = full(u)
        s = s_of(theta)
        with np.errstate(all="ignore"):
            theta[:, :k] = from_c(theta[:, :k], s)
        return to_free(theta)

    def log_det(u: npt.NDArray) -> npt.NDArray:
        theta = full(u)
        s = s_of(theta)
        # only a free location on the whole line scales (its
        # transform is the identity); every other change is a shift
        # of an unconstrained coordinate, a Jacobian of 1
        free_loc = 0 in bound.free_idx and transforms[0].kind == "identity"
        out: npt.NDArray = (
            np.asarray(log_det_s(s), dtype=float)
            if free_loc
            else np.zeros(len(s))
        )
        return np.broadcast_to(out, (len(s),)).copy()

    working = [
        (f"{nm} at the covariates' means" if bound.names.index(nm) < k else nm)
        for nm in bound.free_names
    ]
    # the coefficients' coordinates are the parameters' own; a shift
    # of the baseline's unconstrained parameters by +-beta'zbar is
    # affine in phi, so the Laplace normal is one on phi too
    return Reparameterisation(
        working,
        forward,
        inverse,
        log_det,
        same=[j for j, i in enumerate(bound.free_idx) if i >= k],
        affine=affine,
    )


@register_target
class RegressionTarget(Target):
    """The parametric regressions' side of a Bayesian fit
    (:mod:`surpyval.bayes.target`): the fitter's own likelihood, the
    maximum-likelihood fit's names, ranges and start, and the default
    prior on a coefficient.

    ``method="auto"`` is the Laplace engine for a regression, whatever
    the number of parameters: its likelihood is evaluated one parameter
    point at a time, which the grid's tens of thousands of points make
    slow. The grid is there on request (``method="grid"``, up to three
    free parameters).
    """

    tag = "regression"
    unit_name = "row"
    default_method = "laplace"
    laplace_draws = DRAWS
    laplace_only = True
    #: What the covariates of ``data`` are less, where the baseline is held
    #: at their means (``BayesianRegression.center``).
    center: Any = None

    def __init__(self, mle: Any, data: SurpyvalData | None = None) -> None:
        self.mle = mle
        self.fitter = mle.model
        self.dist = mle.dist
        self.kind = mle.kind
        # (a loaded maximum-likelihood fit holds no data: it comes apart)
        self.data = mle.data if data is None else data
        self.names = list(mle.parameter_names)
        self.bounds = list(mle.parameter_bounds)
        self.fixed = {k: float(v) for k, v in dict(mle.fixed).items()}
        self.family = f"{self.dist.name} {self.kind}"
        #: A spline baseline's knots (log time), else None. Its
        #: coefficients are a model only where the spline does not fall
        #: (surpyval.bayes.spline): the likelihood is 0 elsewhere, and a
        #: reweighted Laplace fit's draws there are left out.
        self.knots = _spline_knots(mle)
        self.drop_weightless = self.knots is not None

    def neg_ll(self, theta: npt.NDArray) -> float:
        if self.knots is not None:
            if not self._inside(theta):
                return float("inf")
            data, theta = self._at_means(theta)
            return float(self.fitter.neg_ll(data, *theta))
        return float(self.fitter.neg_ll(self.data, *theta))

    def _at_means(self, theta: npt.NDArray) -> tuple:
        """A spline regression's data with its covariates less their
        means, and ``theta`` with the baseline at those means: the same
        likelihood, term for term (``s(log t) + beta'z`` is ``[gamma_0 +
        beta' zbar] + ... + beta'(z - zbar)``), computed where its
        pieces are in range. At covariates of 0 far from the data's the
        baseline alone can be past the largest double (``e^{gamma_0}``
        with ``gamma_0`` in the hundreds) although every row's own
        cumulative hazard is moderate; such draws were given a
        likelihood of 0."""
        found = self.prediction_centring()
        if found is None:
            return self.data, theta
        zbar, to_c = found
        cached = getattr(self, "_centred_data", None)
        if cached is None:
            from surpyval.univariate.regression._fit_skeleton import (
                centred_copy,
            )

            cached = self._centred_data = centred_copy(self.data, zbar)
        return cached, to_c(theta)[0]

    def _inside(self, theta: npt.NDArray) -> bool:
        """Whether a spline baseline's coefficients in ``theta`` are a
        survival distribution."""
        from surpyval.bayes.spline import inside_model

        assert self.knots is not None
        k = int(self.mle.k_dist)
        gamma = np.asarray(theta, dtype=float)[None, :k]
        return bool(inside_model(self.knots, gamma)[0])

    def _spline_extra(self, bound: Any) -> dict[str, float]:
        """What a spline baseline's centring adds to ``gamma_0`` beside
        ``gamma_1`` times the middle of the knots: each coefficient
        times its covariate's mean (signed: a proportional odds model's
        linear predictor is ``s(log t) - beta'z``), the baseline at the
        covariates' means."""
        names = _coefficient_names(self.mle, self.data)
        if not names:
            return {}
        zbar = _known_means(self.data, bound)
        sign = 1.0 if self.kind == "Proportional Hazard" else -1.0
        return {nm: sign * float(zbar[j]) for j, nm in enumerate(names)}

    def coordinate_scales(self, bound: Any) -> npt.NDArray | None:
        """A coefficient of ``exp(beta'Z)`` is searched in units of one
        over its covariate's standard deviation (as if the covariate
        were standardised), so that the search is the same whatever the
        covariate's unit; the other parameters in units of their
        maximum-likelihood standard errors on the unconstrained scale
        (:meth:`Target.coordinate_scales`), so that it is the same
        whatever the time unit too. The prior is on the coefficient as
        given, per unit of the covariate: only the search's steps
        change."""
        base = super().coordinate_scales(bound)
        if self.knots is not None:
            # in the working coordinates of the spline's centring, which
            # are the same in every unit of time
            from surpyval.bayes.spline import centred_scales

            try:
                with ignoring_warnings(), np.errstate(all="ignore"):
                    base = centred_scales(
                        self.knots,
                        bound,
                        self.estimates(),
                        self.covariance(),
                        self._spline_extra(bound),
                    )
            except Exception:  # a fit that cannot give its covariance
                base = None
        out = np.full(bound.d, np.nan) if base is None else base.copy()
        columns = _coefficient_columns(self.mle)
        if not columns:
            return out
        sds = _covariate_sds(self.data)
        # (a coefficient in the unit of time per unit of its covariate,
        # an additive hazards model's or one on the identity link of a
        # location in time: its steps are in the data's unit too)
        units = _coefficient_units(self.mle)
        for j, name in enumerate(bound.free_names):
            if name in columns:
                sd = float(sds[columns[name]])
                unit = units[name][0] if name in units else 1.0
                if np.isfinite(sd) and sd > 0 and np.isfinite(unit):
                    out[j] = unit / sd
        return out

    def reparam(self, bound: Any) -> Any | None:
        """The engines work with the baseline at the covariates' means
        (count-weighted), where a family has it in closed form
        (:func:`centring_map`): a covariate far from 0 makes the
        baseline and its coefficient nearly collinear, and the
        posterior a curved ridge in the parameters' own coordinates
        (at a covariate mean of 50 a Weibull PH's Laplace survival at
        that mean was 0.08 off the centred fit's), where at the means
        they are nearly independent. The priors, the results and every
        summary stay on the user's parameters; the change of variables is
        exact. ``None`` (no change) where the covariates are centred
        already, a coefficient is not one of ``exp(beta'Z)``, the family
        has no closed form, or a baseline parameter the map changes is
        held fixed."""
        if self.knots is not None:
            # a spline baseline: its value at the middle of the knots
            # and at the covariates' means in place of gamma_0, which
            # moves with the unit of time as well as with the
            # covariates' origin
            from surpyval.bayes.spline import centred_reparam

            return centred_reparam(
                self.knots, bound, self._spline_extra(bound)
            )
        names = _coefficient_names(self.mle, self.data)
        if not names:
            return None
        mapping = centring_map(self.kind, getattr(self.dist, "name", ""))
        if mapping is None:
            return None
        return centring_reparam(
            bound,
            self.names,
            int(self.mle.k_dist),
            names,
            _known_means(self.data, bound),
            _covariate_sds(self.data),
            mapping,
            (self.kind, getattr(self.dist, "name", "")) in _AFFINE,
        )

    def collinearity(self, bound: Any) -> float | None:
        """The design's collinearity (:func:`design_collinearity`) for a
        model with coefficients of
        ``exp(beta'Z)`` whose family has no centring (proportional
        hazards with a LogNormal, Gamma, Normal or Logistic baseline, for
        example): a covariate far from 0 ties the baseline to its
        coefficient along a curved ridge there, which the Laplace normal
        misses. ``None`` (no check) for the others: those with a centring
        are worked out at the covariates' means, and the accelerated life
        models, custom covariate links and mixture-cure regressions are
        not covered by this check."""
        if not _coefficient_names(self.mle, self.data):
            return None
        if centring_map(self.kind, getattr(self.dist, "name", "")):
            return None
        return design_collinearity(self.data)

    def prediction_centring(self) -> tuple | None:
        """``(zbar, to_c)``: the covariates' means in the data and the map
        of full parameter rows to the same rows with the baseline at those
        means (:func:`centring_map`), or ``None`` where the family has no
        such map. A prediction at ``Z`` is then the model's at ``Z -
        zbar`` with those parameters, exactly (any centre would do):
        with a covariate near 1000, ``e^{beta'Z}`` itself overflows (it
        was formed for every draw, and sent their survival to 0), where
        ``e^{beta'(Z - zbar)}`` is near 1."""
        names = _coefficient_names(self.mle, self.data)
        mapping = centring_map(self.kind, getattr(self.dist, "name", ""))
        if not names or mapping is None:
            return None
        to_c = mapping[0]
        k = int(self.mle.k_dist)
        coef_idx = [self.names.index(nm) for nm in names]
        zbar = _covariate_means(self.data)

        def centred(theta: npt.NDArray) -> npt.NDArray:
            theta = np.array(theta, dtype=float, ndmin=2)
            s = theta[:, coef_idx] @ zbar
            with np.errstate(all="ignore"):
                theta[:, :k] = to_c(theta[:, :k], s)
            return theta

        return zbar, centred

    def with_params(self, theta: npt.NDArray) -> Any:
        return self.mle.with_params(theta)

    def default_priors(self, spec: Any, fixed: dict) -> dict:
        """``Normal(0, 2.5 / sd)`` on each coefficient given none, and,
        for an accelerated failure time model on the whole line (Normal,
        Gumbel, Logistic), a flat prior on the location at the
        covariates' means for ``mu`` given none (:class:`FlatAtMeans`;
        the maintainer's decision, 27 Nov 2026)."""
        out: dict = _default_priors(self.mle, spec, fixed)
        if (
            self._location_at_means()
            and "mu" in self.names
            and "mu" not in spec.single
            and "mu" not in fixed
            and not any(
                j.names is None or "mu" in (j.names or [])
                for j in spec.joint
                if not j.is_likelihood
            )
        ):
            out["mu"] = FlatAtMeans()
        return out

    def _location_at_means(self) -> bool:
        """Whether the model is an accelerated failure time one on the
        whole line with coefficients of ``exp(beta'Z)``, whose default
        prior on ``mu`` is flat at the covariates' means."""
        return (
            self.kind == "Accelerated Failure Time"
            and getattr(self.dist, "name", "") in _LOCATION_SCALE
            and bool(_coefficient_names(self.mle, self.data))
        )

    def extra_prior(self, bound: Any) -> Any | None:
        """The term of :class:`FlatAtMeans` on the free parameters' rows
        ``phi``: ``log |d mu_c / d mu| = -beta' zbar`` (``zbar`` the
        covariates' means, with any power prior's rows, as the centring
        takes them), so that the prior is flat on ``mu_c = mu e^{-beta'
        zbar}``. ``None`` where ``mu`` has another prior."""
        if not isinstance(bound.spec.single.get("mu"), FlatAtMeans):
            return None
        names = _coefficient_names(self.mle, self.data)
        coef_idx = [self.names.index(nm) for nm in names]
        zbar = _known_means(self.data, bound)

        def log_density(phi: npt.NDArray) -> npt.NDArray:
            theta = bound.full_theta(np.atleast_2d(phi))
            out: npt.NDArray = -(theta[:, coef_idx] @ zbar)
            return out

        return log_density

    def check(self, bound: BoundPriors) -> None:
        for j in bound.spec.joint:
            if isinstance(j, PowerPrior):
                raise ValueError(
                    "prior.from_data holds the lives of a life "
                    "distribution, without covariates. For an earlier "
                    "regression's data use prior.from_fit(earlier_model, "
                    "weight=...), or prior.from_model(earlier_model) for "
                    "its estimates and their covariance."
                )
        if self.knots is not None:
            from surpyval.bayes.spline import check_same_knots

            check_same_knots(
                bound,
                self.knots,
                "RoystonParmarRegression(knots=K)",
            )

    # -- units: one row -------------------------------------------------------
    def unit_log_lik(self, theta: npt.NDArray) -> npt.NDArray:
        from surpyval.univariate.regression._likelihood import (
            regression_row_ll,
        )

        theta = np.atleast_2d(theta)
        out = np.empty((len(theta), len(self.data.c)))
        with ignoring_warnings(), np.errstate(all="ignore"):
            for k, row in enumerate(theta):
                data = self.data
                if self.knots is not None:
                    data, row = self._at_means(row)
                out[k] = regression_row_ll(self.fitter, data, *row)
        return out

    def unit_counts(self) -> npt.NDArray:
        return np.asarray(self.data.n, dtype=float)

    # -- replicates under the observed design ---------------------------------
    def _design(self) -> dict:
        """What a replicate keeps from the data: each unit's covariates,
        its entry time (left truncation) and when it would be censored.

        A unit that was right-censored keeps its own censoring time. A
        unit that failed was never seen censored, so its censoring time
        is not in the data: it is taken to be the latest time in the
        data where the data have any censoring (exact for a test ended
        at one time, the usual case), and none otherwise.
        """
        d = self.data
        c = np.asarray(d.c)
        if np.any(np.isin(c, (-1, 2))):
            raise ValueError(
                "A posterior predictive check simulates lives and censors "
                "them as the data were; left- and interval-censored rows "
                "come from an inspection scheme the data do not record, so "
                "it is not available for them. The Laplace checks are in "
                "model.diagnostics, and the family's residual checks on "
                "the maximum-likelihood fit: model.mle.diagnose()."
            )
        t = np.asarray(d.t, dtype=float)
        if np.isfinite(t[:, 1]).any():
            raise ValueError(
                "A posterior predictive check is not available for "
                "right-truncated data: a unit is in them because it "
                "failed early, which a replicate cannot be made to do. "
                "Use model.mle.diagnose()."
            )
        n = np.asarray(d.n)
        if np.any(n != np.round(n)):
            raise ValueError(
                "A posterior predictive check simulates each unit, so the "
                "counts n must be whole numbers."
            )
        x = np.asarray(d.x, dtype=float)
        x = x if x.ndim == 1 else x[:, 0]
        latest = float(np.max(x)) if np.any(c == 1) else np.inf
        rep = n.astype(int)
        return {
            "Z": np.repeat(np.asarray(d.Z, dtype=float), rep, axis=0),
            "censor": np.repeat(np.where(c == 1, x, latest), rep),
            "entry": np.repeat(
                np.where(np.isfinite(t[:, 0]), t[:, 0], 0.0), rep
            ),
            "x": np.repeat(x, rep),
            "c": np.repeat(c, rep),
        }

    def simulate(self, theta: npt.NDArray, rng: Any) -> dict:
        """Lives for every unit at its covariates, from the regression
        at ``theta``, each entering at its truncation time and censored
        as :meth:`_design` says: ``{"x", "c"}``."""
        design = self._design()
        model = self.mle.with_params(theta)
        Z = design["Z"]
        entry = design["entry"]
        lo = np.zeros(len(Z))
        late = entry > 0
        if late.any():
            lo[late] = np.asarray(model.ff(entry[late], Z[late]), dtype=float)
        u = lo + (1.0 - lo) * rng.random(len(Z))
        life = np.asarray(model.qf(u, Z), dtype=float)
        censored = life > design["censor"]
        return {
            "x": np.where(censored, design["censor"], life),
            "c": censored.astype(int),
        }

    def observed(self) -> dict:
        design = self._design()
        return {"x": design["x"], "c": design["c"]}

    def statistics(self) -> dict:
        def failures(d: dict) -> float:
            return float(np.sum(d["c"] == 0))

        def time_on_test(d: dict) -> float:
            return float(np.sum(d["x"]))

        def shortest(d: dict) -> float:
            return float(np.min(d["x"]))

        out = {}
        if np.any(np.asarray(self.data.c) == 1):
            out["number of failures"] = failures
        out["total time on test"] = time_on_test
        out["shortest time"] = shortest
        return out

    def check_flat(self, bound: BoundPriors) -> None:
        _check_flat(self.mle, self.data, bound)

    def describe_data(self) -> str:
        n = np.asarray(self.data.n)
        c = np.asarray(self.data.c)
        total, failed = int(n.sum()), int(n[c == 0].sum())
        k = int(np.asarray(self.data.Z).shape[1])
        return (
            f"{total} items ({failed} failed), {k} "
            f"covariate{'s' if k != 1 else ''}"
        )

    def same_data(self, other: Any) -> bool:
        a, b = self.data, other.data
        for name in ("x", "c", "n", "t", "Z"):
            u = np.asarray(getattr(a, name))
            v = np.asarray(getattr(b, name))
            if u.shape != v.shape:
                return False
            if name == "Z" and (
                self.center is not None or other.center is not None
            ):
                # (one or both less its covariates' means: the same again
                # but for the subtraction's rounding)
                u = u + (0.0 if self.center is None else self.center)
                v = v + (0.0 if other.center is None else other.center)
                if not np.allclose(u, v, rtol=1e-12, atol=0.0):
                    return False
            elif not np.array_equal(u, v):
                return False
        return True

    def to_dict(self) -> dict:
        return {
            "target": self.tag,
            "mle": self.mle.to_dict(),
            "data": self.data.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> RegressionTarget:
        import surpyval

        with ignoring_warnings():
            mle = surpyval.from_dict(d["mle"])
        return cls(mle, SurpyvalData.from_dict(d["data"]))


def _is_regression_fit(model: Any) -> bool:
    return (
        getattr(model, "kind", None) in COVERED
        and hasattr(model, "k_dist")
        and getattr(model, "data", None) is not None
        and not isinstance(model, BayesianResult)
    )


register_adapter(_is_regression_fit, lambda model: RegressionTarget(model))


def _check_flat(mle: Any, data: Any, bound: BoundPriors) -> None:
    """A flat prior is allowed only where the data determine the
    parameter: refused with no failure information, and, where every
    free parameter is flat, unless the maximum-likelihood fit's maximum
    is verified; and a mixture-cure regression's ``lfp_p`` is always
    refused one (the posterior would have no finite mass)."""
    improper = bound.improper_names
    if not improper:
        return
    if _is_mixture_cure(mle) and "lfp_p" in improper:
        raise ValueError(
            "lfp_p, the probability of ever failing at the reference row, "
            "cannot have a prior flat on its logit scale: the cure model "
            "holds the model with no cure as lfp_p goes to 1, where its "
            "likelihood tends to a positive constant (that model's), so "
            "with a flat prior on logit(lfp_p) the posterior has no finite "
            "mass on any data. Leave lfp_p's prior out for the default, "
            "uniform on (0, 1), or give one from what is known about the "
            "cure fraction (priors={'lfp_p': surpyval.prior.between(0.6, "
            "0.95)})."
        )
    if _is_promotion_time(mle) and "theta" in improper:
        raise ValueError(
            "theta, the ceiling of the cumulative hazard at the reference "
            "row, cannot have a prior flat on its log scale: the "
            "promotion-time model holds the model with no cure as theta "
            "goes to infinity (with F0's scale going with it), where its "
            "likelihood tends to a positive constant (that model's), so "
            "with a flat prior on log(theta) the posterior has no finite "
            "mass on any data. Leave theta's prior out for the default, "
            "Exponential with rate 1 (the cure fraction exp(-theta) "
            "uniform on (0, 1)), or give one from what is known about the "
            "cure fraction (priors={'theta': surpyval.prior.between(0.2, "
            "2.0)})."
        )
    if not np.any(known_to_have_failed(data.c, data.t)):
        raise ValueError(
            f"With no failures, the data do not determine "
            f"{', '.join(improper)}; give each a prior (for example "
            "prior.around(value, between=(low, high)))."
        )
    if (
        set(improper) == set(bound.free_names)
        and mle.maximum not in AT_A_MAXIMUM
    ):
        raise ValueError(
            "Every parameter has no prior (flat), and the data alone do "
            "not determine them: the maximum-likelihood fit's maximum is "
            f"{mle.maximum!r}. Give a prior for {', '.join(improper)}."
        )


#: The follow-up check's level: above it, follow-up was not shown to be
#: long enough to tell a cured fraction from failures still to come.
FOLLOW_UP_LEVEL = 0.05


def _warn_follow_up(mle: Any) -> None:
    """Warn where a mixture-cure fit's follow-up was not shown to be
    long enough to identify the cured fraction (Maller and Zhou's check,
    ``MixtureCureModel.follow_up``), for data it applies to (exact and
    right-censored times)."""
    from surpyval.utils.warnings import caller_stacklevel

    try:
        check = mle.follow_up()
    except ValueError:
        return
    if check["p_value"] < FOLLOW_UP_LEVEL:
        return
    if check["plateau"] > 0 and check["n_plateau"] > 0:
        found = (
            f"{check['n_failures_in_window']:g} of the {check['n']:g} "
            "units failed in the last stretch of the failure times as long "
            f"as the plateau ({check['plateau']:.4g}), so the failures were "
            "still arriving when follow-up ended (Maller and Zhou's check, "
            f"p = {check['p_value']:.3g})"
        )
    else:
        found = (
            "no unit was still under observation after the last failure "
            "(there is no plateau at the end of follow-up)"
        )
    # (a promotion-time model's cure parameter is theta, and its latency
    # F0)
    name, shape = "lfp_p", "the latency's"
    if _is_promotion_time(mle):
        name, shape = "theta", "F0's"
    warnings.warn(
        f"The follow-up may be too short to identify the cure fraction: "
        f"{found}. The data cannot then tell a cured unit "
        f"from one that has not failed yet, and the posterior of {name} (and "
        f"of the cure fraction) rests on its prior and on {shape} "
        f"shape. Give {name} a prior from what is known about the cure "
        "fraction, or follow the units for longer.",
        stacklevel=caller_stacklevel(),
    )


def from_mle(
    mle: Any,
    priors: Any,
    importance: bool = False,
    method: str = "auto",
) -> BayesianRegression:
    """The posterior of the regression ``mle`` was fitted for, with
    ``priors``: by the Laplace engine unless ``method`` says otherwise."""
    _check_covered(mle)
    if _is_mixture_cure(mle) or _is_promotion_time(mle):
        _warn_follow_up(mle)
    if _is_distributional(mle):
        return _distributional_from_mle(mle, priors, importance, method)
    if _spline_knots(mle) is not None:
        from surpyval.bayes.spline import fit_spline_target

        scale = "PH" if mle.kind == "Proportional Hazard" else "PO"
        fitted: BayesianRegression = fit_spline_target(
            RegressionTarget(mle),
            priors,
            importance,
            method,
            BayesianRegression,
            "Royston-Parmar regression",
            "RoystonParmarRegression(df=...).fit_bayes",
            f"Weibull{scale}.fit_bayes",
        )
        return fitted
    additive = mle.kind == "Additive Hazard"
    if additive and method in ("auto", "laplace"):
        # The posterior is 0 where a hazard, h0 + beta'Z, is below 0 at
        # a row of the data, which a normal's draws do not know: they
        # are always reweighted by the exact posterior, which gives
        # those draws no weight.
        importance = True
    target = RegressionTarget(mle)
    try:
        model: BayesianRegression = fit_target(
            target,
            priors,
            method=method,
            importance=importance,
            result=BayesianRegression,
        )
    except ValueError as err:
        if not (additive and "edge of where the density" in str(err)):
            raise
        raise ValueError(
            "The posterior of this additive hazards fit peaks on the edge "
            "of the model's support (the hazard, h0 + beta'Z, is 0 at a "
            "row of the data), so no normal approximation can be made "
            "there. Use a proportional hazards fitter's fit_bayes (such as "
            "WeibullPH.fit_bayes), whose hazard cannot reach 0, or fit "
            "for the maximum-likelihood fit and its bounds."
        ) from None
    diagnostics = model.diagnostics
    if (
        additive
        and model.method == "laplace"
        and not diagnostics["importance"]
    ):
        _refuse_unweighted_additive(model, target)
    return model


def _refuse_unweighted_additive(model: Any, target: Any) -> None:
    """The engine reweights only where its check allows (a Pareto k of
    at most 0.7, with half the draws inside the support). An additive
    hazards fit it could not reweight is refused where any of its draws
    is outside the model (a hazard below 0 at a row of the data), as
    they would be counted equally with the rest; the message says which
    of the two is the cause. With every draw inside the model it is
    returned as any other family's, with the engine's own warning."""
    points = np.asarray(model.posterior.points, dtype=float)
    with np.errstate(all="ignore"):
        inside = np.array(
            [np.isfinite(target.neg_ll(theta)) for theta in points]
        )
    outside = int(np.sum(~inside))
    if outside == 0:
        return
    share = outside / inside.size
    k = float(model.diagnostics["pareto_k"])
    if share >= 0.05:
        why = (
            f"{share:.0%} of the normal's draws are outside the model's "
            "support, where the hazard, h0 + beta'Z, is below 0 at a row "
            "of the data: the posterior is cut off close to its peak"
        )
    else:
        why = (
            "the posterior is far from normal, as it is where the data "
            "hardly determine a parameter (the baseline's shape and scale "
            f"with few failures, say), and {outside} of its {inside.size} "
            "draws are outside the model's support, where the hazard, h0 "
            "+ beta'Z, is below 0 at a row of the data"
        )
    raise ValueError(
        "The normal approximation of this additive hazards fit cannot be "
        f"reweighted to its posterior (Pareto k {k:.2f}, above 0.7): "
        f"{why}. Its draws outside the model would be counted with the "
        "rest. Give the parameters the data hardly determine a prior "
        "(priors={...}: the baseline's, or the coefficient's from what is "
        "known of the effect), use a proportional hazards fitter's "
        "fit_bayes (such as WeibullPH.fit_bayes), whose hazard cannot "
        "reach 0, or use fit for the maximum-likelihood fit and its "
        "bounds."
    )


def _distributional_words(mle: Any) -> tuple[str, str]:
    """``(what the fit is, what to do)`` for the refusal of a Laplace
    fit that cannot be trusted, by family: the parameter whose posterior
    is far from normal and the prior that repairs it."""
    if _is_mixture_cure(mle):
        return (
            "mixture-cure fit",
            "This is usual where "
            "follow-up is short and the data hardly fix the cure "
            "fraction. Give lfp_p an informative prior (priors={'lfp_p': "
            "surpyval.prior.between(low, high)}), or sample the exact "
            "posterior with PyMC through surpyval.pymc.",
        )
    if _is_promotion_time(mle):
        return (
            "promotion-time cure fit",
            "This is usual where follow-up is short and the data hardly "
            "fix the cure fraction. Give theta an informative prior "
            "(priors={'theta': surpyval.prior.between(low, high)}), or use "
            "the maximum-likelihood fit (fit), whose likelihood-ratio and "
            "bootstrap bounds do not rest on a normal posterior.",
        )
    if _is_zero_inflated(mle):
        return (
            "zero-inflated fit",
            "This is usual where very few units, or nearly all, fail at "
            "time 0, so that f0 is next to 0 or 1 at some rows. Give f0 "
            "(and its coefficients) informative priors (priors={'f0': "
            "surpyval.prior.between(low, high)}), or use the "
            "maximum-likelihood fit (fit), whose likelihood-ratio and "
            "bootstrap bounds do not rest on a normal posterior.",
        )
    return (
        "distributional regression fit",
        "This is usual with few failures for the number of coefficients "
        "(a covariate on every parameter). Put the covariates on fewer "
        "parameters (covariates={...}), give the coefficients "
        "informative priors, or use the maximum-likelihood fit (fit), "
        "whose likelihood-ratio and bootstrap bounds do not rest on a "
        "normal posterior.",
    )


def _distributional_from_mle(
    mle: Any, priors: Any, importance: bool, method: str
) -> BayesianRegression:
    """The posterior of a regression with covariates on every parameter
    (``Distributional``, and the mixture-cure, promotion-time cure and
    zero-inflated regressions), refused where its Laplace approximation
    cannot be trusted (Pareto k above ``K_BAD``): its posterior then is
    far from normal (short follow-up and a cure fraction the data hardly
    fix, a probability next to 0 or 1), and neither the normal nor its
    reweighting describes it. No draw of such a fit is outside the
    model: every parameter is searched and drawn on its unconstrained
    scale (a log, a logit) and every link keeps its parameter in range,
    so a probability at any covariate stays in (0, 1)."""
    from surpyval.bayes.engines.laplace import K_BAD
    from surpyval.utils.warnings import caller_stacklevel, collecting_warnings

    cls: Any = BayesianRegression
    if _is_mixture_cure(mle) or _is_promotion_time(mle):
        cls = BayesianMixtureCure
    elif _is_zero_inflated(mle):
        cls = BayesianZeroInflated
    with collecting_warnings() as caught:
        model: BayesianRegression = fit_target(
            RegressionTarget(mle),
            priors,
            method=method,
            importance=importance,
            result=cls,
        )
    k = model.diagnostics.get("pareto_k")
    if model.method == "laplace" and k is not None and float(k) > K_BAD:
        what, advice = _distributional_words(mle)
        raise ValueError(
            "The Laplace approximation cannot be trusted for this "
            f"{what}: the Pareto k of the exact posterior against "
            f"the normal is {float(k):.2f} (above {K_BAD}), so the "
            "posterior is far from normal, and reweighting the draws "
            f"(importance=True) cannot repair it. {advice}"
        )
    for w in caught:
        warnings.warn(
            str(w.message), w.category, stacklevel=caller_stacklevel()
        )
    return model


@names_its_missing_bounds
class BayesianRegression(BayesianResult):
    """
    A Bayesian fit of a parametric regression (proportional hazards,
    accelerated failure time or accelerated life): the posterior of the
    baseline's parameters and the coefficients, and the posterior
    predictive distribution of a new unit's life at given covariates.

    Built by a regression fitter's ``fit_bayes`` (or
    ``fit_bayes_from_df``).

    Attributes
    ----------
    params : numpy.ndarray
        The posterior medians of every parameter, named by
        ``parameter_names`` (the baseline's, then the coefficients, as
        the maximum-likelihood fit names them).
    posterior : Posterior
        The posterior's draws: ``draws``, ``to_dataframe``, ``quantile``.
    priors : PriorSpec
        The priors used, the defaults among them.
    default_priors : dict
        The priors SurPyval chose (none was given), by parameter name,
        in words.
    mle : ParametricRegressionModel
        The maximum-likelihood fit to the same data.
    diagnostics : dict
        How the posterior was computed and its checks against the exact
        posterior (``pareto_k``, ``shift``, ``approximation``; see
        :mod:`surpyval.bayes.engines.laplace`), and ``prior_conflict``:
        the parameters whose prior the data disagree with.
    method : str
        The engine: ``"laplace"`` unless ``fit_bayes`` was asked for
        another.
    kind : str
        The family, as the maximum-likelihood model names it.
    center : numpy.ndarray or None
        ``None``, except where the covariates are so far from 0 that no
        number holds the baseline there: then the covariates' means, at
        which the baseline is held. Every prediction is as it would be; a
        baseline parameter such as ``alpha`` is nan in ``params`` and its
        interval refuses, and ``param_cri("alpha_at_means")`` is the
        baseline's at those means.

    Examples
    --------
    A proportional hazards fit with a prior belief that the covariate
    raises the hazard (a log hazard ratio near 0.5):

    >>> import numpy as np
    >>> import surpyval as sp
    >>> rng = np.random.default_rng(1)
    >>> Z = rng.normal(size=(40, 1))
    >>> x = sp.Weibull.random(40, 50.0, 2.0, random_state=2)
    >>> x = x * np.exp(-0.25 * Z[:, 0])
    >>> model = sp.WeibullPH.fit_bayes(
    ...     x, Z, priors={"coef_0": sp.Normal.from_params([0.5, 0.2])})
    >>> model.parameter_names
    ['alpha', 'beta', 'coef_0']
    >>> bool(0.2 < model.params[2] < 0.8)
    True
    >>> lo, hi = model.param_cri("coef_0")
    >>> bool(lo < model.params[2] < hi)
    True
    >>> bool(0 < model.sf(40.0, [[1.0]]) < model.sf(40.0, [[0.0]]) < 1)
    True
    """

    model_tag = "BayesianRegression"

    def __init__(
        self,
        mle: Any,
        posterior: Posterior,
        priors: PriorSpec,
        default_priors: dict[str, str],
        diagnostics: dict,
        data: SurpyvalData | None = None,
    ) -> None:
        target = (
            mle if isinstance(mle, Target) else RegressionTarget(mle, data)
        )
        diagnostics = {"method": "laplace", **dict(diagnostics)}
        super().__init__(
            target, posterior, priors, default_priors, diagnostics
        )
        mle = target.mle
        self.model = mle.model
        self.kind = mle.kind
        self.fixed = dict(mle.fixed)
        self.k_dist = mle.k_dist
        self.k = mle.k
        self.unit = getattr(mle, "unit", None)
        self._point = mle.with_params(self.params)
        #: The covariates at which the baseline is held, where the one at 0
        #: is past the largest number there is; else ``None``.
        self.center: npt.NDArray | None = None
        self._lost: list[str] = []

    def _keep_at(self, center: npt.NDArray, names: list[str]) -> None:
        """Hold the baseline at the covariates ``center``: the fit was made
        to covariates less ``center``, and the parameters ``names`` are
        not those at 0. They are kept in the posterior as
        ``<name>_at_means``, and have no number under their own names."""
        self.center = np.asarray(center, dtype=float)
        self._lost = list(names)
        self.target.center = self.center
        for own in (
            self.posterior.parameter_names,
            self.posterior.free_names,
        ):
            own[:] = [f"{n}_at_means" if n in names else n for n in own]
        if (self.kind, getattr(self.dist, "name", "")) not in _AFFINE:
            # (its normal at the means is not one in the parameters at 0, so
            # that a fit with its baseline there reads its parameters off
            # the draws; this one does too, and gives the same numbers)
            self.posterior.normal = None
            self.params = np.asarray(self.posterior.median(), dtype=float)
            self._point = self.target.mle.with_params(self.params)
        self.params = self.params.copy()
        for name in names:
            self.params[self.target.names.index(name)] = np.nan
        self.mle = self._from_center(self.target.mle)

    def _from_center(self, model: Any) -> Any:
        """A model of the covariates less :attr:`center`, as one of the
        covariates themselves."""
        if self.center is None:
            return model
        out = copy.copy(model)
        out.center = self.center
        return out

    def _model_at(self, theta: npt.NDArray) -> Any:
        return self._from_center(self.target.with_params(theta))

    def _not_held(self, name: str) -> str | None:
        if self.center is None or name not in self._lost:
            return None
        at = ", ".join(f"{v:.6g}" for v in np.atleast_1d(self.center))
        return (
            f"{name} is the baseline's at covariates of 0, which is past the "
            "largest number there is, these covariates being so far from 0, "
            f"so it has no number to report. '{name}_at_means' is the "
            f"baseline's at their means ({at})."
        )

    @property
    def parameter_names(self) -> list[str]:
        """The names of ``params``."""
        return list(self.target.names)

    def at_params(self) -> Any:
        """The plug-in regression model at the posterior medians (a
        ``ParametricRegressionModel`` built from parameters)."""
        return self._from_center(self._point)

    def _as_prior(self, weight: Any, param: Any, widen: Any) -> Any:
        wanted = [param] if isinstance(param, str) else param
        if self._lost and (wanted is None or set(wanted) & set(self._lost)):
            raise ValueError(
                f"{self._not_held(self._lost[0])} A prior for another fit "
                "would need it: name the other parameters with param=, or "
                "centre the covariates of both fits at the same values."
            )
        return super()._as_prior(weight, param, widen)

    # ------------------------------------------------------------------
    # The posterior predictive at covariates
    # ------------------------------------------------------------------
    def _draws(self) -> npt.NDArray:
        """The posterior's draws, which the predictive functions average
        over with :meth:`_weights`."""
        return self.posterior.points

    def _weights(self) -> npt.NDArray:
        """The draws' weights: equal, or the importance weights where the
        fit was reweighted."""
        return self.posterior.weights

    def _centred(self, draws: Any, Z: Any) -> tuple:
        """The draws and covariates a prediction is formed from: the
        target's centring where it has one
        (:meth:`RegressionTarget.prediction_centring`: the same
        predictions, with ``beta'(Z - zbar)`` in place of ``beta'Z``,
        which overflows for a covariate far from 0), else as given."""
        if self.center is not None:
            Z = np.asarray(Z, dtype=float) - self.center
        centring = getattr(self.target, "prediction_centring", None)
        found = centring() if callable(centring) else None
        if found is None:
            return draws, Z
        zbar, to_c = found
        return to_c(np.asarray(draws, dtype=float)), (
            np.asarray(Z, dtype=float) - zbar
        )

    def _per_draw(self, fname: str) -> Any:
        """The family's function ``fname`` at every predictive draw, as a
        function of prepared ``(x, Z)``: one row per draw."""
        fn = getattr(self.model, fname)

        def values(x: Any, Z: Any, *_: Any) -> npt.NDArray:
            draws, Zc = self._centred(self._draws(), Z)
            with np.errstate(all="ignore"):
                return np.stack(
                    [np.asarray(fn(x, Zc, *d), dtype=float) for d in draws]
                )

        return values

    def _predict(self, fname: str, x: Any, Z: Any, grid: bool) -> Any:
        per_draw = self._per_draw("sf" if fname in ("Hf", "hf") else fname)
        below = 1.0 if fname == "sf" else 0.0

        def mean(x: Any, Z: Any, *p: Any) -> npt.NDArray:
            return self.posterior.expectation(per_draw(x, Z))

        if fname in ("sf", "ff", "df"):
            return self._point._eval(mean, x, Z, below, grid)
        sf = self._point._eval(mean, x, Z, 1.0, grid)
        if fname == "Hf":
            with np.errstate(divide="ignore"):
                return -np.log(sf)
        density = self._per_draw("df")

        def mean_df(x: Any, Z: Any, *p: Any) -> npt.NDArray:
            return self.posterior.expectation(density(x, Z))

        df = self._point._eval(mean_df, x, Z, 0.0, grid)
        with np.errstate(divide="ignore", invalid="ignore"):
            return df / sf

    @keeps_query_shape
    def sf(self, x: npt.ArrayLike, Z: Any, *, grid: bool = False) -> Any:
        """
        The posterior predictive survival function at covariates ``Z``:
        the probability that a new unit with those covariates survives
        past ``x``, the uncertainty in the parameters averaged in.

        Parameters
        ----------
        x : array like or scalar
            The times.
        Z : array like or DataFrame
            The covariates: one row per time, or one row for every time,
            as for the maximum-likelihood model's ``sf``.
        grid : bool, optional
            ``True`` gives every time for every row,
            ``(len(Z),) + x.shape``.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> Z = np.random.default_rng(1).normal(size=(30, 1))
        >>> x = sp.Weibull.random(30, 50.0, 2.0, random_state=2)
        >>> model = sp.WeibullPH.fit_bayes(
        ...     x, Z)
        >>> model.sf([20.0, 40.0], [[0.0]]).shape
        (2,)
        """
        return self._predict("sf", x, Z, grid)

    @keeps_query_shape
    def ff(self, x: npt.ArrayLike, Z: Any, *, grid: bool = False) -> Any:
        """The posterior predictive CDF at covariates ``Z`` (see
        :meth:`sf`).

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> Z = np.random.default_rng(1).normal(size=(30, 1))
        >>> x = sp.Weibull.random(30, 50.0, 2.0, random_state=2)
        >>> model = sp.WeibullPH.fit_bayes(
        ...     x, Z)
        >>> bool(abs(model.ff(40.0, [[0.0]])
        ...          + model.sf(40.0, [[0.0]]) - 1) < 1e-12)
        True
        """
        return self._predict("ff", x, Z, grid)

    @keeps_query_shape
    def df(self, x: npt.ArrayLike, Z: Any, *, grid: bool = False) -> Any:
        """The posterior predictive density at covariates ``Z`` (see
        :meth:`sf`).

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> Z = np.random.default_rng(1).normal(size=(30, 1))
        >>> x = sp.Weibull.random(30, 50.0, 2.0, random_state=2)
        >>> model = sp.WeibullPH.fit_bayes(
        ...     x, Z)
        >>> bool(model.df(40.0, [[0.0]]) > 0)
        True
        """
        return self._predict("df", x, Z, grid)

    @keeps_query_shape
    def hf(self, x: npt.ArrayLike, Z: Any, *, grid: bool = False) -> Any:
        """The hazard of the posterior predictive distribution at
        covariates ``Z``, ``df / sf`` (not the posterior mean of the
        hazard: the units that survive are those with low hazards).

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> Z = np.random.default_rng(1).normal(size=(30, 1))
        >>> x = sp.Weibull.random(30, 50.0, 2.0, random_state=2)
        >>> model = sp.WeibullPH.fit_bayes(
        ...     x, Z)
        >>> bool(model.hf(40.0, [[0.0]]) > 0)
        True
        """
        return self._predict("hf", x, Z, grid)

    @keeps_query_shape
    def Hf(self, x: npt.ArrayLike, Z: Any, *, grid: bool = False) -> Any:
        """The cumulative hazard of the posterior predictive distribution
        at covariates ``Z``, ``-log sf``.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> Z = np.random.default_rng(1).normal(size=(30, 1))
        >>> x = sp.Weibull.random(30, 50.0, 2.0, random_state=2)
        >>> model = sp.WeibullPH.fit_bayes(
        ...     x, Z)
        >>> bool(model.Hf(40.0, [[0.0]]) > 0)
        True
        """
        return self._predict("Hf", x, Z, grid)

    def _paired(
        self, values: npt.NDArray, Z: Any, at: str = "time"
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The flat times (or probabilities) and the covariate rows of a
        query, a single value being every row's (#1997), as a single row
        is every value's. For the methods with no ``grid``, which the
        refusal of rows that do not pair does not name (#2002)."""
        rows = covariate_rows(self._point._prepare_Z(Z), self._n_covariates())
        check_paired_rows(values.size, len(rows), grid=False, at=at)
        if values.size == 1:
            values = np.broadcast_to(values, (len(rows),))
        return values, rows

    def _draw_quantiles(self, p: npt.NDArray, Z: Any) -> npt.NDArray:
        """Each predictive draw's own quantile function at ``(p, Z)``:
        one row per draw."""
        draws, Zc = self._centred(self._draws(), Z)
        with ignoring_warnings(), np.errstate(all="ignore"):
            return np.stack(
                [
                    np.atleast_1d(
                        np.asarray(
                            self.target.mle.with_params(d).qf(p, Zc),
                            dtype=float,
                        )
                    )
                    for d in draws
                ]
            )

    @keeps_query_shape
    def qf(self, p: npt.ArrayLike, Z: Any) -> Any:
        """
        The quantile function of the posterior predictive distribution
        at covariates ``Z``: the time by which a new unit with those
        covariates has failed with probability ``p``.

        It inverts :meth:`ff` numerically. Where some units never fail (a
        mixture-cure model) and ``p`` is above the share that ever does,
        it is ``inf``.

        Parameters
        ----------
        p : array like or scalar
            Probabilities; outside [0, 1] gives ``nan``.
        Z : array like or DataFrame
            One row per probability, or one row for all of them; or one
            probability for several rows.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> Z = np.random.default_rng(1).normal(size=(30, 1))
        >>> x = sp.Weibull.random(30, 50.0, 2.0, random_state=2)
        >>> model = sp.WeibullPH.fit_bayes(
        ...     x, Z)
        >>> b10 = model.qf(0.1, [[0.0]])
        >>> bool(abs(model.ff(b10, [[0.0]]) - 0.1) < 1e-8)
        True
        """
        from surpyval.utils.validation import warn_outside_unit_interval

        p = np.atleast_1d(np.asarray(p, dtype=float))
        warn_outside_unit_interval(p)
        p, rows = self._paired(p, Z, "probability")
        per_draw = self._draw_quantiles(p, rows)
        rows = np.broadcast_to(rows, (len(p), rows.shape[1]))
        out = np.full(len(p), np.nan)
        for i, pi in enumerate(p):
            if not np.isfinite(pi) or not 0 <= pi <= 1:
                continue
            z = rows[i : i + 1]

            def curve(name: str, t: float, z: Any = z) -> float:
                return float(getattr(self, name)(t, z))

            out[i] = predictive_quantile(curve, float(pi), per_draw[:, i])
        return out

    def random(
        self, size: int, Z: Any, random_state: Any = None
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """
        Lives drawn from the posterior predictive distribution at
        covariates ``Z``: for each, a posterior draw (of those
        :meth:`sf` averages over) at random, and a life from it, so the
        draws follow :meth:`sf`.

        Parameters
        ----------
        size : int
            The number of lives at each covariate row.
        Z : array like or DataFrame
            The covariate rows.
        random_state : None, int or numpy.random.Generator, optional
            The seed, by the one seed rule (``None``: numpy's global
            stream).

        Returns
        -------
        x : numpy.ndarray
            The ``size`` lives of each row, row after row.
        Z : numpy.ndarray
            The covariate row of each life.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> Z = np.random.default_rng(1).normal(size=(30, 1))
        >>> x = sp.Weibull.random(30, 50.0, 2.0, random_state=2)
        >>> model = sp.WeibullPH.fit_bayes(
        ...     x, Z)
        >>> lives, rows = model.random(5, [[0.0], [1.0]], random_state=3)
        >>> lives.shape, rows.shape
        ((10,), (10, 1))
        """
        from surpyval.utils.rng import as_generator

        size = int(size)
        rows = covariate_rows(self._point._prepare_Z(Z), self._n_covariates())
        rows = np.repeat(rows, size, axis=0)
        rng = as_generator(random_state)
        draws, rows_c = self._centred(self._draws(), rows)
        which = rng.choice(len(draws), size=len(rows), p=self._weights())
        u = rng.random(len(rows))
        out = np.empty(len(rows))
        with ignoring_warnings(), np.errstate(all="ignore"):
            for k in np.unique(which):
                at = which == k
                model = self.target.mle.with_params(draws[k])
                out[at] = np.asarray(model.qf(u[at], rows_c[at]), dtype=float)
        return out, rows

    def _n_covariates(self) -> int:
        return int(np.asarray(self.data.Z).shape[1])

    # ------------------------------------------------------------------
    # Credible intervals
    # ------------------------------------------------------------------
    def cri(
        self,
        x: npt.ArrayLike,
        Z: Any,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
    ) -> npt.NDArray:
        """
        A credible interval for a function of the regression at
        covariates ``Z``: the posterior's ``alpha_ci / 2`` and
        ``1 - alpha_ci / 2`` points of the function's value over the
        parameters' draws.

        Parameters
        ----------
        x : array like or scalar
            The times.
        Z : array like or DataFrame
            The covariates: one row per time, or one row for all; or one
            time for several rows.
        on : {'sf', 'ff', 'Hf', 'hf', 'df'}, optional
            The function (``'R'`` and ``'F'`` are ``'sf'`` and ``'ff'``).
            Default ``'sf'``.
        alpha_ci : float, optional
            1 minus the credible level. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided adds a last ``[lower, upper]`` axis.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> Z = np.random.default_rng(1).normal(size=(30, 1))
        >>> x = sp.Weibull.random(30, 50.0, 2.0, random_state=2)
        >>> model = sp.WeibullPH.fit_bayes(
        ...     x, Z)
        >>> lo, hi = model.cri(40.0, [[0.0]])
        >>> bool(lo < model.sf(40.0, [[0.0]]) < hi)
        True
        """
        check_alpha_ci(alpha_ci)
        # ``'R'`` and ``'F'`` are ``'sf'`` and ``'ff'``, as for every model
        on = {"R": "sf", "F": "ff"}.get(on, on)
        if on not in _ON:
            raise ValueError(
                f"on must be one of {', '.join(_ON)}; got {on!r}. "
                "(quantile_cri gives the interval of a quantile, param_cri "
                "of a parameter.)"
            )
        levels = interval_levels(alpha_ci, bound)
        flat, rows = self._paired(
            np.reshape(np.asarray(x, dtype=float), -1), Z
        )
        shape = paired_shape(x, flat.size)
        # ff and Hf are falling functions of sf: their interval is sf's,
        # transformed, so the three agree exactly (as the predictive's do)
        # rather than by the interpolation between draws.
        via_sf = on in ("ff", "Hf")
        per_draw = self._per_draw("sf" if via_sf else on)
        below = 1.0 if on == "sf" or via_sf else 0.0
        out = []
        for level in levels:

            # (sf's point at 1 - level, where the function falls in sf)
            at = 1.0 - level if via_sf else level

            def at_level(
                x: Any, Z: Any, *p: Any, at: float = at
            ) -> npt.NDArray:
                return weighted_quantile(per_draw(x, Z), self._weights(), at)

            if via_sf:
                sf = self._point._eval(at_level, flat, rows, 1.0)
                with np.errstate(divide="ignore"):
                    value = 1.0 - sf if on == "ff" else -np.log(sf)
            else:
                value = self._point._eval(at_level, flat, rows, below)
            out.append(np.reshape(value, shape))
        return np.stack(out, axis=-1) if len(out) == 2 else out[0][()]

    def quantile_cri(
        self,
        p: npt.ArrayLike,
        Z: Any,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
    ) -> npt.NDArray:
        """
        A credible interval for the ``p`` quantile of life at covariates
        ``Z`` (a B10 life at a use condition): the posterior's points of
        each draw's own quantile.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> Z = np.random.default_rng(1).normal(size=(30, 1))
        >>> x = sp.Weibull.random(30, 50.0, 2.0, random_state=2)
        >>> model = sp.WeibullPH.fit_bayes(
        ...     x, Z)
        >>> lo, hi = model.quantile_cri(0.1, [[0.0]])
        >>> bool(lo < hi)
        True
        """
        check_alpha_ci(alpha_ci)
        from surpyval.utils.validation import warn_outside_unit_interval

        levels = interval_levels(alpha_ci, bound)
        flat = np.reshape(np.asarray(p, dtype=float), -1)
        warn_outside_unit_interval(flat, "quantile_cri")
        flat, rows = self._paired(flat, Z, "probability")
        shape = paired_shape(p, flat.size)
        per_draw = self._draw_quantiles(flat, rows)
        out = [
            np.reshape(
                weighted_quantile(per_draw, self._weights(), level), shape
            )
            for level in levels
        ]
        return np.stack(out, axis=-1) if len(out) == 2 else out[0][()]

    def param_cri(
        self, name: str, alpha_ci: float = 0.05, bound: str = "two-sided"
    ) -> npt.NDArray:
        """
        A credible interval for a parameter (a coefficient by its name,
        ``coef_0`` or its column's).

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> Z = np.random.default_rng(1).normal(size=(30, 1))
        >>> x = sp.Weibull.random(30, 50.0, 2.0, random_state=2)
        >>> model = sp.WeibullPH.fit_bayes(
        ...     x, Z)
        >>> model.param_cri("coef_0").shape
        (2,)
        """
        check_alpha_ci(alpha_ci)
        return super().param_cri(name, alpha_ci, bound)

    def _refuse_cb(self, what: str, instead: str) -> Any:
        raise ValueError(
            f"A Bayesian fit has credible intervals, not confidence "
            f"bounds: use {instead} in place of {what}."
        )

    def cb(self, *args: Any, **kwargs: Any) -> Any:
        """Refuses: a Bayesian fit's interval is :meth:`cri`."""
        return self._refuse_cb("cb", "cri(x, Z, on=...)")

    def quantile_cb(self, *args: Any, **kwargs: Any) -> Any:
        """Refuses: use :meth:`quantile_cri`."""
        return self._refuse_cb("quantile_cb", "quantile_cri(p, Z)")

    def param_cb(self, *args: Any, **kwargs: Any) -> Any:
        """Refuses: use :meth:`param_cri`."""
        return self._refuse_cb("param_cb", "param_cri(name)")

    def diagnose(self, replicates: int = 1000, random_state: Any = 0) -> Any:
        """
        The fit's checks in one report: the Laplace approximation's
        checks against the exact posterior, where the data disagree with
        the priors, and posterior predictive checks.

        A predictive check, in words: simulate ``replicates`` data sets
        from the fitted regression, each from one posterior draw, for
        the same units at the same covariates and censored as the data
        were, and see whether the data's number of failures, total time
        on test and shortest time sit among the simulated ones. A value
        in the extreme 2.5% at either end is flagged: the model does not
        reproduce that feature of the data. (A unit that was censored
        keeps its censoring time; one that failed is censored at the
        latest time in the data, which is exact for a test ended at one
        time. Left- and interval-censored and right-truncated data are
        refused, saying so.)

        The family's residual checks are those of the maximum-likelihood
        fit, ``model.mle.diagnose()``.

        Parameters
        ----------
        replicates : int, optional
            The data sets simulated for each check. Default 1000.
        random_state : None, int or numpy.random.Generator, optional
            The seed. Default 0, so the report is the same on each call.

        Returns
        -------
        surpyval.bayes.BayesianDiagnosis
            Printable; ``checks`` holds ``(name, ok, detail)`` rows,
            ``predictive`` each check by its statistic, and ``ok``
            whether all passed.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> Z = np.random.default_rng(1).normal(size=(30, 1))
        >>> x = sp.Weibull.random(30, 50.0, 2.0, random_state=2)
        >>> model = sp.WeibullPH.fit_bayes(
        ...     x, Z)
        >>> report = model.diagnose()
        >>> [name for name, ok, detail in report.checks]  # doctest: +ELLIPSIS
        ['posterior', 'priors against the data', 'predictive check, ...]
        >>> report.ok
        True
        """
        return super().diagnose(replicates, random_state)

    def waic(self) -> Any:
        """
        WAIC of the regression: the expected log predictive density of a
        new unit, summed over the data's rows (see
        :class:`~surpyval.bayes.PredictiveCriterion`). Compare two
        regressions fitted to the same data with
        :func:`surpyval.bayes.compare`.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> Z = np.random.default_rng(1).normal(size=(30, 1))
        >>> x = sp.Weibull.random(30, 50.0, 2.0, random_state=2)
        >>> model = sp.WeibullPH.fit_bayes(
        ...     x, Z)
        >>> res = model.waic()
        >>> res.method, bool(res.p > 0)
        ('draws', True)
        """
        return super().waic()

    def loo(self) -> Any:
        """
        Leave-one-out cross-validation of the regression, by
        Pareto-smoothed importance sampling over the posterior's draws:
        each row's log predictive density from the posterior of the
        others, summed (see
        :class:`~surpyval.bayes.PredictiveCriterion`; a row whose Pareto
        k is high is flagged).

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> Z = np.random.default_rng(1).normal(size=(30, 1))
        >>> x = sp.Weibull.random(30, 50.0, 2.0, random_state=2)
        >>> model = sp.WeibullPH.fit_bayes(
        ...     x, Z)
        >>> res = model.loo()
        >>> res.method, int(res.units)
        ('psis', 30)
        """
        return super().loo()

    # ------------------------------------------------------------------
    # Comparison and summary
    # ------------------------------------------------------------------
    def compare(self, alpha_ci: float = 0.05) -> Any:
        """
        The prior, the maximum-likelihood estimate (with its Wald
        confidence interval) and the posterior of each free parameter,
        side by side.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> Z = np.random.default_rng(1).normal(size=(30, 1))
        >>> x = sp.Weibull.random(30, 50.0, 2.0, random_state=2)
        >>> model = sp.WeibullPH.fit_bayes(
        ...     x, Z)
        >>> sorted(model.compare().table)
        ['alpha', 'beta', 'coef_0']
        """
        check_alpha_ci(alpha_ci)
        return super().compare(alpha_ci)

    def summary(self, alpha_ci: float = 0.05) -> str:
        """The fit in words: the data, the priors (the defaults marked),
        the posterior of each parameter and how it was computed.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> Z = np.random.default_rng(1).normal(size=(30, 1))
        >>> x = sp.Weibull.random(30, 50.0, 2.0, random_state=2)
        >>> model = sp.WeibullPH.fit_bayes(
        ...     x, Z)
        >>> "coef_0: default: Normal(0," in model.summary()
        True
        """
        check_alpha_ci(alpha_ci)
        return super().summary(alpha_ci)

    # ------------------------------------------------------------------
    # Saving and loading
    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        """
        A strict-JSON dictionary of the model: the maximum-likelihood fit
        (which holds the family and the covariates' names), the data, the
        priors, the posterior's draws and the diagnostics.
        ``surpyval.from_dict`` reads it.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> Z = np.random.default_rng(1).normal(size=(30, 1))
        >>> x = sp.Weibull.random(30, 50.0, 2.0, random_state=2)
        >>> model = sp.WeibullPH.fit_bayes(
        ...     x, Z)
        >>> again = sp.from_dict(model.to_dict())
        >>> bool(again.sf(40.0, [[0.0]]) == model.sf(40.0, [[0.0]]))
        True
        """
        import surpyval

        out = {
            "model": self.model_tag,
            "kind": self.kind,
            "mle": self.target.mle.to_dict(),
            "priors": self.priors.to_dict(),
            "default_priors": dict(self.default_priors),
            "posterior": self.posterior.to_dict(),
            "data": self.data.to_dict(),
            "diagnostics": self._diagnostics_dict(),
            "surpyval_version": surpyval.__version__,
        }
        if self.center is not None:
            out["center"] = self.center.tolist()
            out["not_held"] = list(self._lost)
        return stamp_schema(out)

    @classmethod
    def from_dict(cls, model_dict: dict) -> BayesianRegression:
        """Rebuild a model from :meth:`to_dict`."""
        import surpyval
        from surpyval.bayes.model import saved_diagnostics

        require_model_tag(model_dict, cls.model_tag, "a Bayesian regression")
        with ignoring_warnings():
            mle = surpyval.from_dict(model_dict["mle"])
        model = cls(
            mle,
            Posterior.from_dict(model_dict["posterior"]),
            PriorSpec.from_dict(model_dict["priors"]),
            model_dict.get("default_priors", {}),
            saved_diagnostics(model_dict.get("diagnostics")),
            data=SurpyvalData.from_dict(model_dict["data"]),
        )
        model.unit = model_dict.get("unit", model.unit)
        if model_dict.get("center") is not None:
            model._keep_at(model_dict["center"], model_dict["not_held"])
        return model


class BayesianMixtureCure(BayesianRegression):
    """
    A Bayesian fit of a mixture-cure regression (``MixtureCure(dist)
    .fit_bayes``): the posterior of the latency's parameters, ``lfp_p``
    (the probability of ever failing at the reference row) and the
    coefficients, by the Laplace approximation with its checks. Beside a
    regression's predictive functions, :meth:`cure_probability` and
    :meth:`cure_cri` give the posterior of the cured fraction at given
    covariates.

    A promotion-time cure regression's fit (``PromotionTimeCure(dist)
    .fit_bayes``) is one too: its parameters are F0's, ``theta`` (the
    ceiling of the cumulative hazard at the reference row) and the
    coefficients, and its cured fraction at covariates is
    ``exp(-theta(Z))``.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> rng = np.random.default_rng(3)
    >>> Z = rng.binomial(1, 0.5, size=(150, 1)).astype(float)
    >>> cured = rng.uniform(size=150) < np.where(Z[:, 0] > 0, 0.5, 0.25)
    >>> life = sp.Weibull.random(150, 10.0, 2.0, random_state=4)
    >>> x = np.where(cured, 40.0, np.minimum(life, 40.0))
    >>> c = np.where(cured | (life > 40.0), 1, 0)
    >>> model = sp.MixtureCure(sp.Weibull).fit_bayes(x, Z, c)
    >>> type(model).__name__, model.method
    ('BayesianMixtureCure', 'laplace')
    >>> lo, hi = model.cure_cri([[1.0]])
    >>> bool(0 < lo < model.cure_probability([[1.0]]) < hi < 1)
    True
    """

    model_tag = "BayesianMixtureCure"

    def _cure_draws(self, Z: Any) -> npt.NDArray:
        """The cured fraction at ``Z`` (one row) at every posterior
        draw, ``(draws,)``."""
        mle = self.mle
        with np.errstate(all="ignore"):
            value = mle._parameter_at_draws(
                mle._cure_parameter, self._draws(), Z
            )
            return np.asarray(mle._cured_from_value(value), dtype=float)

    def cure_probability(self, Z: Any) -> float:
        """The posterior mean of the cured fraction (the probability of
        never failing) of units with covariates ``Z`` (one row)."""
        return float(self.posterior.expectation(self._cure_draws(Z)))

    def cure_cri(
        self, Z: Any, alpha_ci: float = 0.05, bound: str = "two-sided"
    ) -> npt.NDArray:
        """A credible interval for the cured fraction at covariates ``Z``
        (one row): the posterior's quantiles of it."""
        check_alpha_ci(alpha_ci)
        return _probability_cri(self, self._cure_draws(Z), alpha_ci, bound)


def _probability_cri(
    model: Any, values: npt.NDArray, alpha_ci: float, bound: str
) -> npt.NDArray:
    """The posterior's quantiles of ``values`` (one per draw)."""
    levels = interval_levels(alpha_ci, bound)
    out = np.array(
        [
            float(weighted_quantile(values, model._weights(), level))
            for level in levels
        ]
    )
    return out if len(out) == 2 else out[0]


class BayesianZeroInflated(BayesianRegression):
    """
    A Bayesian fit of a zero-inflated regression (``ZeroInflated(dist)
    .fit_bayes``): the posterior of the latency's parameters, ``f0``
    (the probability of a failure at time 0 at the reference row) and
    the coefficients, by the Laplace approximation with its checks.
    Beside a regression's predictive functions, :meth:`doa_probability`
    and :meth:`doa_cri` give the posterior of the probability of a
    failure at time 0 at given covariates.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> rng = np.random.default_rng(5)
    >>> Z = rng.binomial(1, 0.5, size=(200, 1)).astype(float)
    >>> dead = rng.uniform(size=200) < np.where(Z[:, 0] > 0, 0.3, 0.1)
    >>> life = sp.Weibull.random(200, 10.0, 2.0, random_state=6)
    >>> x = np.where(dead, 0.0, life)
    >>> model = sp.ZeroInflated(sp.Weibull).fit_bayes(x, Z)
    >>> type(model).__name__, model.method
    ('BayesianZeroInflated', 'laplace')
    >>> lo, hi = model.doa_cri([[1.0]])
    >>> bool(0 < lo < model.doa_probability([[1.0]]) < hi < 1)
    True
    """

    model_tag = "BayesianZeroInflated"

    def _doa_draws(self, Z: Any) -> npt.NDArray:
        """The probability of a failure at time 0 at ``Z`` (one row) at
        every posterior draw, ``(draws,)``."""
        with np.errstate(all="ignore"):
            return np.asarray(
                self.mle._parameter_at_draws("f0", self._draws(), Z)
            )

    def doa_probability(self, Z: Any) -> float:
        """The posterior mean of the probability that a unit with
        covariates ``Z`` (one row) fails at time 0 (is dead on
        arrival)."""
        return float(self.posterior.expectation(self._doa_draws(Z)))

    def doa_cri(
        self, Z: Any, alpha_ci: float = 0.05, bound: str = "two-sided"
    ) -> npt.NDArray:
        """A credible interval for the probability of a failure at time
        0 at covariates ``Z`` (one row): the posterior's quantiles of
        it."""
        check_alpha_ci(alpha_ci)
        return _probability_cri(self, self._doa_draws(Z), alpha_ci, bound)
