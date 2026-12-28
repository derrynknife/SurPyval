"""What to use instead: the two tables that refusals read, and their readers.

A refusal names what was asked for and what to use instead (principle 2).
What to use is kept here, one table for each of the two things a model may
not have, so that the same question gets the same answer everywhere, and so
that a test can read every answer back:

- a **bound method** it lacks (``model.mean_cb``): :data:`MISSING`, by the
  model's class, checked by ``conformance/test_missing_bounds.py``;
- a **form of data** its fit has no place for (``fit(..., tr=tr)``):
  :data:`WHO_TAKES`, by the kind of model, checked by
  ``conformance/test_data_forms.py``.

The bounds
----------
Every bound method of SurPyval has one name for what it bounds (``cb`` the
survival function, ``quantile_cb``, ``mean_cb``, ``param_cb``, ``cif_cb``,
...), and no model has all of them. Asking a model for one it lacks is
refused with an error that names the method, says why it is not there and
what to use on that model instead (principle 2), in place of Python's bare
``AttributeError``.

:data:`MISSING` is the one list of them: for each model class, the bounds it
lacks among those the package's models share, why, and what to use. A class
is given its refusals by :func:`names_its_missing_bounds`, one line above it.

The error, :class:`MissingBound`, is a ``ValueError``, as every refusal is,
*and* an ``AttributeError``, raised when the name is read. So the model does
not have the method: ``hasattr(model, "mean_cb")`` is ``False``,
``getattr(model, "mean_cb", None)`` is ``None``, and ``dir(model)`` leaves the
name out, as before. (The names removed from the package are refused as they
are read, too: :class:`~surpyval.utils.removed_names.RemovedName`.)

A kind of bound that a method does not offer (``method="lr"``) is another
matter: :func:`~surpyval.utils.validation.check_bound_method`.

The forms of data
-----------------
A fit takes the letters of the data model it can use and refuses the rest,
naming a model that takes them (principle 1). The refusals are made in many
places -- a keyword a ``fit`` does not have, a ``SurpyvalData`` holding what
it cannot take, a censoring code its likelihood has no term for -- and each
reads the model to name from :data:`WHO_TAKES` (:func:`who_takes`).
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import re
from collections.abc import Callable, Collection, Iterable, Iterator
from inspect import getattr_static
from typing import Any, NoReturn, TypeVar

from surpyval.utils.validation import bound_owner

T = TypeVar("T")
F = TypeVar("F", bound=Callable[..., Any])

#: Why a bound is not there, as a clause, and what to use, as the object of
#: "Use".
Entry = tuple[str, str]


#: The regressions with ``how="MOM"`` and ``how="MPS"``
BY_MOMENTS = (
    "WeibullAFT.fit, WeibullPH.fit, LogNormalAFT.fit and AFT(LogLogistic).fit"
)


class MissingBound(ValueError, AttributeError):
    """A bound that the model does not have was asked for.

    Examples
    --------
    >>> import surpyval as sp
    >>> model = sp.CoxPH.fit([1, 2, 3, 4, 5], [[0], [1], [0], [1], [0]])
    >>> hasattr(model, "mean_cb")
    False
    >>> try:
    ...     model.mean_cb(0)
    ... except ValueError as error:
    ...     print(error)  # doctest: +ELLIPSIS
    SemiParametricRegressionModel.mean_cb is not available: ...
    """


class Missing:
    """A bound that a class lacks: reading it raises. (A non-data
    descriptor: a subclass's own method of the name wins.)"""

    def __init__(self, name: str, entry: Entry) -> None:
        self.name = name
        self.entry = entry

    def __get__(self, obj: Any, owner: type | None = None) -> NoReturn:
        # (read from the class, the model is the class's name)
        model = bound_owner(
            getattr(owner, "__name__", "") if obj is None else obj
        )
        why, use = self.entry
        raise MissingBound(
            f"{model}.{self.name} is not available: {why}. Use {use}."
        )


# -- the reasons that families of models share --------------------------------

#: Why a model whose survival function is a step function has no mean.
_NO_MEAN = (
    "its survival function is estimated only up to the last failure, so the "
    "data do not determine a mean life"
)
_CROSS = "the times at which its bounds cross 1 - p bound the p quantile"


def _not_built(what: str) -> str:
    return f"no bound on {what} is built for this model"


def _quantile(args: str = "x", on: str = "sf", why: str = "") -> Entry:
    """A quantile, by a model that bounds its survival function; ``why`` it
    has no bound, where that is known to be more than not built."""
    use = f"cb({args}, on={on!r}) over a range of x: {_CROSS}"
    return why or _not_built("a quantile"), use


#: Why some models that bound a survival function bound no quantile.
_NO_QF = "it has no quantile function to bound"
_CAN_RISE = (
    "its curve's bounds can rise as well as fall, so the times at which they "
    "hold 1 - p need not be an interval"
)


def _weibull(fitter: str, call: str, why: str) -> Entry:
    """A bound that the parametric regression ``fitter`` has."""
    use = f"{fitter}.fit(x, Z).{call}, which assumes a Weibull baseline"
    return why, use


def _curves(fitter: str, *names: str, instead: str = "") -> dict[str, Entry]:
    """The bounds on a curve, by a regression that has none (or not
    these); ``instead`` is what this model offers, before the parametric
    one."""
    calls = {
        "cb": ("the survival function", "cb(x, Z)"),
        "quantile_cb": ("a quantile", "quantile_cb(p, Z)"),
        "cs_cb": ("the conditional survival", "cs_cb(x, given, Z)"),
        "mean_cb": ("", "mean_cb(Z)"),
        "rmst_cb": ("the restricted mean", "rmst_cb(tau, Z)"),
    }
    out = {}
    for name in names:
        what, call = calls[name]
        why = _not_built(what) if what else _NO_MEAN
        why, use = _weibull(fitter, call, why)
        out[name] = why, f"{instead}, or {use}" if instead else use
    return out


def _recurrent(count: str, gap: str = "", *more: str) -> dict[str, Entry]:
    """The bounds of one life, by a recurrent-event model: ``count`` bounds
    its expected number of events and ``gap`` the mean time between them.
    ``more`` are other names for what ``count`` bounds."""
    why = "a recurrent process has many events for each item, not one life"
    use = f"{count} for the expected number of events by a time"
    out = {name: (why, use) for name in ("cb", "quantile_cb", "mean_cb")}
    if gap:
        out["mean_cb"] = why, f"{gap} for the mean time between events"
    for name in more:
        out[name] = "the bound of the expected number has another name", count
    return out


def _next_failure(sf: str, mean: str, quantile: str = "") -> dict[str, Entry]:
    """The bounds of one life, by a model of the failures of one system,
    whose life is that to its next failure."""
    why = "its predictions are of the time to the next failure"
    return {
        "cb": (why, sf),
        "mean_cb": (why, mean),
        "quantile_cb": (why, quantile or f"{sf}, or {mean} for its mean"),
    }


def _states(stay: str) -> dict[str, Entry]:
    """The bounds of one life, by a multi-state model: ``stay`` bounds a
    time in a state."""
    why = "a multi-state model has a time in each state, not one life"
    return {"quantile_cb": (why, stay), "mean_cb": (why, stay)}


def _credible(**calls: str) -> dict[str, Entry]:
    """The confidence bounds, by a Bayesian fit."""
    why = "a Bayesian fit has credible intervals, not confidence bounds"
    return {name: (why, call) for name, call in calls.items()}


_COEFFICIENTS = (
    "the intervals of its parameters are in its summary",
    "summary(alpha_ci=0.05)",
)
_NO_PARAMETERS = "the estimate is a step function, which has no parameters"
_CERTAIN = "it is given, not estimated from data, so nothing is uncertain"
_TREES = "no bound on the prediction of a tree or a forest is built"

_BY_CAUSE = "models[event]"


def _eventual(call: str) -> dict[str, Entry]:
    """The bound on the chance of ever failing from a cause, which ``call``
    gives."""
    why = (
        "the chance of ever failing from a cause is its incidence at infinity"
    )
    return {"probability_of_cause_cb": (why, call)}


#: The bounds a Cox model with random effects does not have.
_COX_FRAILTY: dict[str, Entry] = {
    "mean_cb": (_NO_MEAN, "quantile_cb(0.5, Z) for the median life"),
    "cs_cb": (
        _not_built("the conditional survival"),
        "WeibullFrailty.fit(x, Z, groups=groups).cs_cb(x, given, Z), which "
        "assumes a Weibull baseline",
    ),
}
_POINT_MASS: dict[str, Entry] = {
    "cb": (_CERTAIN, "sf(x), which is exact"),
    "quantile_cb": (_CERTAIN, "qf(p), which is exact"),
    "mean_cb": (_CERTAIN, "mean(), which is exact"),
    "param_cb": (_CERTAIN, "sf(x), which is exact: it has no parameters"),
}
_FOREST: dict[str, Entry] = {
    "cb": (_TREES, "CoxPH.fit(x, Z).cb(x, Z), a model that has one"),
    "quantile_cb": (
        _TREES,
        "CoxPH.fit(x, Z).quantile_cb(p, Z), a model that has one",
    ),
    "mean_cb": (
        _TREES,
        "WeibullPH.fit(x, Z).mean_cb(Z), a model that has one",
    ),
    "param_cb": (
        "it is made of splits, and has no parameters",
        "CoxPH.fit(x, Z).summary() for the effect of each covariate",
    ),
    "cif_cb": (
        _TREES,
        "FineGray.fit(x, Z, e, event=event).cb(x, Z), a model that has one",
    ),
    "total_cif_cb": (
        _TREES,
        "CoxPH.fit(x, Z).cb(x, Z, on='ff'), with every cause a failure",
    ),
}
_PATH = _not_built("a mean life")
_MEDIAN = "quantile_cri(0.5) for the median life"
_MEDIAN_AT_Z = "quantile_cri(0.5, Z) for the median life"

#: For each model class (by name), the bounds it lacks among those that the
#: package's models share: ``{class: {bound: (why, what to use)}}`` (or
#: another method that its fellows have). A
#: subclass has its parent's. ``conformance/test_missing_bounds.py`` finds a
#: model without its entries, and an entry that names something that is not
#: there or does not answer.
MISSING: dict[str, dict[str, Entry]] = {
    # -- one sample -------------------------------------------------------
    "_PointMass": _POINT_MASS,
    "NonParametric": {
        "param_cb": (_NO_PARAMETERS, "cb(x) for its survival function"),
        "rmst_cb": (
            "the bound of the restricted mean has another name",
            "mean_cb(tau=tau)",
        ),
        "mrl_cb": (
            _not_built("the mean residual life"),
            "cs_cb(x, given) for the survival beyond an age",
        ),
    },
    "EquivalenceModel": {
        "quantile_cb": (
            "the bound of a quantile is given at a rate of usage",
            "quantile_cb_at_usage(p, rate)",
        ),
        "mean_cb": (
            "the bound of a mean is given at a rate of usage",
            "mean_cb_at_usage(rate)",
        ),
    },
    "ServiceAgeingModel": {
        "quantile_cb": (
            "the bound of a quantile is given for an interval between "
            "services",
            "quantile_cb_at_interval(p, interval)",
        ),
        "mean_cb": (
            "the bound of a mean is given for an interval between services",
            "mean_cb_at_interval(interval)",
        ),
    },
    "RelativeSurvival": {
        "param_cb": (_NO_PARAMETERS, "cb(x) for the net survival"),
        "quantile_cb": (_CAN_RISE, "cb(x) for the net survival"),
        "mean_cb": (_NO_MEAN, "cb(x) for the net survival"),
    },
    # -- regressions ------------------------------------------------------
    "SemiParametricRegressionModel": _curves(
        "WeibullPH", "mean_cb", "cs_cb", "rmst_cb"
    ),
    "IntervalCoxPHModel": {
        "quantile_cb": _quantile("x, Z"),
        **_curves("WeibullPH", "mean_cb", "cs_cb", "rmst_cb"),
    },
    "CoxNPMLEModel": {
        "quantile_cb": _quantile("x, Z"),
        **_curves("WeibullPH", "mean_cb", "cs_cb", "rmst_cb"),
        "cif_cb": (
            "the bound of an incidence is one of cb",
            "cb(x, Z, event, on='cif')",
        ),
    },
    "CoxAalenModel": _curves("WeibullPH", "mean_cb", "cs_cb"),
    "AalenAdditiveModel": {
        "param_cb": (
            "its coefficients are functions of time",
            "cumulative_coefficients_cb(x)",
        ),
        "quantile_cb": _weibull("WeibullAH", "quantile_cb(p, Z)", _CAN_RISE),
        **_curves("WeibullAH", "mean_cb", "cs_cb"),
    },
    "AdditiveHazardsModel": _curves("WeibullAH", "mean_cb", "cs_cb"),
    "ProportionalOddsModel": _curves(
        "WeibullPO", "mean_cb", "cs_cb", "rmst_cb"
    ),
    "BuckleyJamesModel": _curves("WeibullAFT", "mean_cb", "cs_cb"),
    "RankAFTModel": _curves("WeibullAFT", "mean_cb", "cs_cb"),
    "QuantileRegressionModel": {
        "mean_cb": (
            "it models quantiles, not a mean",
            "quantile_cb(p, Z)",
        ),
    },
    "DiscreteTimeRegressionModel": {
        "quantile_cb": _quantile("x, Z", why=_NO_QF),
        "mean_cb": (
            "survival is modelled only over the periods observed, so the "
            "data do not determine a mean life",
            "cb(x, Z) for the survival to each period",
        ),
    },
    "DiscreteTimeCompetingRisksModel": {
        "quantile_cb": _quantile("x, Z"),
        "mean_cb": (
            "survival is modelled only over the counts observed, so the "
            "data do not determine a mean life",
            "cb(x, Z, on='sf') for the survival to each count",
        ),
        "cif_cb": ("the bound of an incidence is cb", "cb(x, Z, event)"),
        **_eventual(
            "cb(numpy.inf, Z, event) with a constant baseline, or with "
            "another cb(x, Z, event) at a late count, which has bounds"
        ),
    },
    "ExcessHazard": {
        "quantile_cb": _quantile("x, Z"),
        "mean_cb": (_PATH, "cb(x, Z) for the net survival"),
    },
    "LandmarkCox": {
        "param_cb": (
            "its coefficients depend on the landmark",
            "beta_cb(s) at a landmark s",
        ),
        "quantile_cb": _quantile("x, Z, s", why=_NO_QF),
        "mean_cb": (_NO_MEAN, "cb(x, Z, s) for the survival function"),
    },
    "FrailtyModel": {
        "mean_cb": (
            _not_built("a mean life"),
            "quantile_cb(0.5, Z) for the median life",
        ),
    },
    "CoxFrailtyModel": _COX_FRAILTY,
    "CoxMixedEffectsModel": _COX_FRAILTY,
    "JointModel": {
        "mean_cb": (_PATH, "quantile_cb(0.5, Z) for the median life"),
    },
    # -- competing risks --------------------------------------------------
    "CompetingRisks": {
        "param_cb": (_NO_PARAMETERS, "cb(x, event) for an incidence"),
        "quantile_cb": _quantile("x", why=_NO_QF),
        "mean_cb": (_NO_MEAN, "cb(x, on='sf') for the survival function"),
        "cif_cb": ("the bound of an incidence is cb", "cb(x, event)"),
        "iif_cb": (
            "no bound on the increments of an incidence is built",
            "cb(x, event) for the incidence itself",
        ),
    },
    "ParametricCompetingRisks": {
        "param_cb": (
            "its parameters are those of each cause's distribution",
            f"{_BY_CAUSE}.param_cb(name)",
        ),
        "cif_cb": ("the bound of an incidence is cb", "cb(x, event)"),
        **_eventual("cb(numpy.inf, event)"),
    },
    "ParametricCompetingRisksRegression": {
        "param_cb": (
            "its parameters are those of each cause's regression",
            f"{_BY_CAUSE}.param_cb(name)",
        ),
        "cif_cb": ("the bound of an incidence is cb", "cb(x, Z, event)"),
        **_eventual("cb(numpy.inf, Z, event)"),
    },
    "CompetingRisksFrailty": {
        "mean_cb": (_PATH, "quantile_cb(0.5, Z) for the median life"),
        "cif_cb": ("the bound of an incidence is cb", "cb(x, Z, event)"),
        **_eventual("cb(numpy.inf, Z, event)"),
    },
    "CompetingRisksProportionalHazards": {
        "cif_cb": ("the bound of an incidence is cb", "cb(x, Z, event)"),
        "quantile_cb": (
            _NO_QF,
            f"cb(x, Z, on='sf') over a range of x: {_CROSS}",
        ),
        "mean_cb": (_NO_MEAN, "cb(x, Z, on='sf') for the survival function"),
    },
    "FineGrayModel": {
        "cif_cb": ("the bound of the incidence is cb", "cb(x, Z)"),
        **{
            name: (
                "an incidence need not reach 1, so it has no mean or "
                "quantile of its own",
                "cb(x, Z) for the incidence",
            )
            for name in ("quantile_cb", "mean_cb")
        },
    },
    # -- multi-state ------------------------------------------------------
    "MultiState": {
        "param_cb": (_NO_PARAMETERS, "cb(x, state)"),
        **_states("cb(x, state) for the chance of being in a state"),
    },
    "MultiStateProportionalHazards": {
        "param_cb": _COEFFICIENTS,
        **_states("cb(x, Z, state) for the chance of being in a state"),
    },
    "ParametricMultiState": {
        **_states("length_of_stay_cb(x, state) for the time in a state"),
    },
    "ParametricMultiStateRegression": {
        **_states("length_of_stay_cb(x, Z, state) for the time in a state"),
    },
    "DiscreteTimeMultiState": _states(
        "length_of_stay_cb(x, Z, state) for the counts spent in the state"
    ),
    "_PanelMultiStateBase": _states("sojourn_cb(state)"),
    "PanelMultiStateRegression": _states("sojourn_cb(state, Z)"),
    # -- recurrent events -------------------------------------------------
    "ParametricRecurrenceModel": _recurrent(
        "cif_cb(x)", "mtbf_cb(x)", "mcf_cb"
    ),
    "ProportionalIntensityModel": _recurrent(
        "cif_cb(x, Z)", "1 / iif_cb(x, Z)", "mcf_cb"
    ),
    "SharedFrailtyModel": _recurrent("mcf_cb(x)"),
    "NestedFrailtyModel": _recurrent("mcf_cb(x)"),
    "RenewalModel": {
        name: (
            "a renewal process has many events for each item, and no "
            "bound on their expected number is built",
            "next_failure_qf_cb(p) for the time to the next failure, or "
            "param_cb(name) for its parameters",
        )
        for name in ("cb", "quantile_cb", "mean_cb", "mcf_cb")
    },
    "NonParametricCounting": {
        "param_cb": (_NO_PARAMETERS, "mcf_cb(x)"),
        **_recurrent("mcf_cb(x)"),
    },
    "CauseSpecificMCF": {
        "param_cb": (_NO_PARAMETERS, "mcf_cb(x, event)"),
        **_recurrent("mcf_cb(x, event)"),
    },
    "PanelCountMCF": {
        "param_cb": (_NO_PARAMETERS, "mcf_cb(x)"),
        **_recurrent("mcf_cb(x)"),
    },
    "PanelCountRegression": _recurrent("mcf_cb(x, Z)"),
    "TerminalMCF": {
        "param_cb": (_NO_PARAMETERS, "mcf_cb(x)"),
        **_recurrent("mcf_cb(x)"),
    },
    "GhoshLinModel": _recurrent("mcf_cb(x, Z)"),
    "RecurrentCoxFrailtyModel": {
        **_recurrent("cif_cb(x, Z)"),
        "random": (
            "it draws no histories",
            "cif(x, Z) for the expected number of events by a time, or "
            "AndersenGill.fit(x, Z, i, c).time_terminated_simulation_data(T, "
            "Z), which draws histories without a frailty",
        ),
    },
    "CauseSpecificFrailty": _recurrent("cif_cb(x, Z, event)"),
    "CauseSpecificPanelCountMCF": {
        "param_cb": (_NO_PARAMETERS, "mcf_cb(x, event)"),
        **_recurrent("mcf_cb(x, event)"),
    },
    "CauseSpecificPanelCountRegression": {
        "param_cb": (
            "its coefficients are those of each cause's regression",
            f"{_BY_CAUSE}.param_cb(name)",
        ),
        **_recurrent("cif_cb(x, Z, event)"),
    },
    "RecurrentCoxModel": _recurrent("cif_cb(x, Z)"),
    "CauseSpecificAndersenGill": {
        "param_cb": _COEFFICIENTS,
        **_recurrent("cif_cb(x, Z, event)"),
    },
    "CauseSpecificNHPP": {
        "param_cb": (
            "its parameters are those of each cause's process",
            f"{_BY_CAUSE}.param_cb(name)",
        ),
        **_recurrent("cif_cb(x, event)", "mtbf_cb(x, event)", "mcf_cb"),
    },
    "CauseSpecificProportionalIntensity": {
        "param_cb": (
            "its parameters are those of each cause's process",
            f"{_BY_CAUSE}.param_cb(name)",
        ),
        **_recurrent("cif_cb(x, Z, event)", "mtbf_cb(x, Z, event)", "mcf_cb"),
    },
    "JointFrailtyModel": {
        **_recurrent("cif_cb(x)"),
        "cb": (
            "it has two processes, the events and the end of life",
            "sf_cb(x) for the survival function, and cif_cb(x) for the "
            "expected number of events",
        ),
    },
    "DiscreteGrowthModel": {
        name: (
            "its bounds are of the reliability of a trial, not of a life",
            "reliability_cb(stage), or next_reliability_cb() for the "
            "configuration next on test",
        )
        for name in ("cb", "quantile_cb", "mean_cb")
    },
    "JelinskiMorandaModel": {
        **{
            name: (
                "its bounds are of the faults left and the rate now",
                "remaining_faults_cb() or mtbf_cb()",
            )
            for name in ("cif_cb", "iif_cb")
        },
        **_next_failure("next_failure_sf_cb(x)", "mtbf_cb()"),
    },
    "LittlewoodVerrallModel": _next_failure(
        "next_failure_sf_cb(x)", "mtbf_cb()", "next_failure_qf_cb(p)"
    ),
    # -- degradation ------------------------------------------------------
    "DegradationModel": {
        "param_cb": (
            "its life distribution is fitted to estimated failure times, so "
            "bounds of its parameters alone would be too narrow",
            "cb(x), which carries the error of both stages",
        ),
        "mean_cb": (_PATH, "quantile_cb(0.5) for the median life"),
    },
    "InducedFailureDistribution": {
        name: (
            "it is computed from a fitted degradation model, and carries no "
            "uncertainty of its own",
            "the bounds of that DegradationModel: cb(x), or for a path linear "
            "in its parameters induced_cb(x)",
        )
        for name in ("cb", "param_cb", "quantile_cb", "mean_cb", "median_cb")
    },
    # -- several lives, and trees -----------------------------------------
    "CopulaModel": {
        "correlation_cb": (
            "a bound is on one number, not on a matrix of correlations",
            "param_cb(name) for each of parameter_names",
        ),
        **{
            name: (
                "a copula joins the probabilities of several lives, and "
                "models none of them",
                "param_cb(name) for its parameters, and the bounds of the "
                "distribution fitted to each life",
            )
            for name in ("quantile_cb", "mean_cb")
        },
    },
    "CopulaRegressionModel": {
        **{
            name: (
                "no bound on the survival of one life given the other's is "
                "built",
                "cb(x, Z) for the chance that both outlast their times",
            )
            for name in ("sf_given_failure_cb", "sf_given_survival_cb")
        },
        **{
            name: (
                "it is of the joint survival of two lives, not of one life",
                f"WeibullPH.fit(x, Z).{call} on each",
            )
            for name, call in (
                ("quantile_cb", "quantile_cb(p, Z)"),
                ("mean_cb", "mean_cb(Z)"),
            )
        },
    },
    "BivariateTurnbullModel": {
        "param_cb": (_NO_PARAMETERS, "cb(x) for the joint survival"),
        **{
            name: (
                "it estimates the joint survival of two lives, not one life",
                f"Turnbull.fit(x).{call} on each",
            )
            for name, call in (
                ("quantile_cb", "quantile_cb(p)"),
                ("mean_cb", "mean_cb()"),
            )
        },
    },
    "BivariateNonParametric": {
        "param_cb": (_NO_PARAMETERS, "cb(x) for the joint survival"),
        **{
            name: (
                "it estimates the joint survival of two lives, not one life",
                f"KaplanMeier.fit(x).{call} on each",
            )
            for name, call in (
                ("quantile_cb", "quantile_cb(p)"),
                ("mean_cb", "mean_cb()"),
            )
        },
    },
    "SurvivalTree": _FOREST,
    "RandomSurvivalForest": _FOREST,
    # -- Bayesian fits ----------------------------------------------------
    "BinomialRegressionModel": {
        name: (
            "it is of failures out of demands, which have no time to bound",
            "cb(Z) for the chance of a failure on a demand",
        )
        for name in ("quantile_cb", "mean_cb")
    },
    "BayesianParametric": _credible(
        cs_cb="the quantiles of cs(x, given) over draw_models()",
        mrl_cb="the quantiles of mrl(x) over draw_models()",
    ),
    "BayesianRegression": _credible(mean_cb=_MEDIAN_AT_Z),
    "BayesianCox": _credible(mean_cb=_MEDIAN_AT_Z),
    "BayesianFrailty": _credible(mean_cb=_MEDIAN_AT_Z),
    "BayesianRoystonParmar": _credible(mean_cb=_MEDIAN),
    "BayesianCompetingRisks": _credible(
        cb="cri(x, on='sf')",
        cif_cb="cri(x, event)",
        probability_of_cause_cb="cri(numpy.inf, event)",
        param_cb="param_cri(event, name)",
        quantile_cb="quantile_cri(p)",
        mean_cb=_MEDIAN,
    ),
    "BayesianCompetingRisksRegression": _credible(
        cb="cri(x, Z, on='sf')",
        cif_cb="cri(x, Z, event)",
        probability_of_cause_cb="cri(numpy.inf, Z, event)",
        param_cb="param_cri(event, name)",
        quantile_cb="quantile_cri(p, Z)",
        mean_cb=_MEDIAN_AT_Z,
    ),
    "BayesianMultiState": _credible(
        cb="occupancy_cri(x, state)",
        param_cb="param_cri(transition, name)",
        quantile_cb="length_of_stay_cri(x, state)",
        mean_cb="length_of_stay_cri(x, state)",
        length_of_stay_cb="length_of_stay_cri(x, state)",
    ),
    "BayesianMultiStateRegression": _credible(
        cb="occupancy_cri(x, Z, state)",
        param_cb="param_cri(transition, name)",
        quantile_cb="length_of_stay_cri(x, Z, state)",
        mean_cb="length_of_stay_cri(x, Z, state)",
        length_of_stay_cb="length_of_stay_cri(x, Z, state)",
    ),
    "BayesianPanelMultiState": _credible(
        cb="occupancy_cri(x, state)",
        param_cb="param_cri(transition, name)",
        quantile_cb="length_of_stay_cri(x, state)",
        mean_cb="length_of_stay_cri(x, state)",
        length_of_stay_cb="length_of_stay_cri(x, state)",
    ),
    "BayesianPanelMultiStateRegression": _credible(
        cb="occupancy_cri(x, Z, state)",
        param_cb="param_cri(transition, name)",
        quantile_cb="length_of_stay_cri(x, Z, state)",
        mean_cb="length_of_stay_cri(x, Z, state)",
        length_of_stay_cb="length_of_stay_cri(x, Z, state)",
    ),
    "BayesianJelinskiMoranda": _credible(
        cb="cri(x) for the time to the next failure",
        param_cb="param_cri(name)",
        remaining_faults_cb="remaining_faults_cri()",
        current_rate_cb="current_rate_cri()",
        next_failure_sf_cb="cri(x)",
        next_failure_qf_cb="quantile_cri(p)",
        cif_cb="cri(x, on='cif')",
        iif_cb="cri(x, on='iif')",
        mtbf_cb="1 / current_rate_cri()",
        quantile_cb="quantile_cri(p) for the time to the next failure",
        mean_cb="1 / current_rate_cri()",
    ),
    "BayesianLittlewoodVerrall": _credible(
        cb="cri(x) for the time to the next failure",
        param_cb="param_cri(name)",
        next_failure_sf_cb="cri(x)",
        next_failure_qf_cb="quantile_cri(p)",
        current_rate_cb="current_rate_cri()",
        quantile_cb="quantile_cri(p) for the time to the next failure",
        mean_cb="quantile_cri(0.5), of the median time to the next failure "
        "(the mean is infinite where alpha <= 1)",
    ),
    "BayesianDegradation": _credible(
        cb="cri(x)",
        param_cb="param_cri(name)",
        quantile_cb="quantile_cri(p)",
        mean_cb="quantile_cri(0.5), of the median life (the mean is not "
        "finite)",
        induced_cb="cri(x, on='ff')",
    ),
    "BayesianRecurrence": _credible(
        cb="cri(x, on='cif')",
        mcf_cb="cri(x, on='cif')",
        quantile_cb="cri(x, on='cif')",
        mean_cb="mtbf_cri(x)",
    ),
    "BayesianProportionalIntensity": _credible(
        cb="cri(x, Z, on='cif')",
        mcf_cb="cri(x, Z, on='cif')",
        quantile_cb="cri(x, Z, on='cif')",
        mean_cb="mtbf_cri(Z)",
    ),
    "BayesianRenewal": _credible(
        cb="function_cri(lambda m: m.mcf(x))",
        mcf_cb="function_cri(lambda m: m.mcf(x))",
        quantile_cb="next_failure_cri(x)",
        mean_cb="next_failure_cri(x)",
        next_failure_sf_cb="next_failure_cri(x)",
        next_failure_qf_cb="next_failure_cri(x)",
    ),
    "BayesianCauseSpecific": _credible(
        cb="cri(x, event)",
        cif_cb="cri(x, event)",
        iif_cb="cri(x, event, on='iif')",
        mtbf_cb="1 / cri(x, event, on='iif')",
        param_cb="param_cri(event, name)",
        quantile_cb="cri(x, event)",
        mean_cb="1 / cri(x, event, on='iif')",
    ),
}


def _dir(self: Any) -> list[str]:
    """``dir(model)`` without the bounds that the model lacks."""
    cls = type(self)
    return [
        name
        for name in object.__dir__(self)
        if not isinstance(getattr_static(cls, name, None), Missing)
    ]


def names_its_missing_bounds(cls: type[T]) -> type[T]:
    """A class decorator: the bounds that :data:`MISSING` lists for the class
    are refused with a :class:`MissingBound`: ``"<model>.<bound> is not
    available: <why>. Use <what>."``

    Examples
    --------
    >>> import surpyval as sp
    >>> model = sp.NonParametricCounting.fit([1, 2], i=[1, 1], c=[0, 1])
    >>> try:
    ...     model.cb([1.0, 2.0])
    ... except ValueError as error:
    ...     print(str(error).split(". ")[1])
    Use mcf_cb(x) for the expected number of events by a time.
    """
    for name, entry in MISSING[cls.__name__].items():
        # (a bound built since wins, the class's own or one it inherits, and
        # the conformance test asks for the entry to go)
        found = getattr_static(cls, name, None)
        if found is None or isinstance(found, Missing):
            setattr(cls, name, Missing(name, entry))
    setattr(cls, "__dir__", _dir)
    return cls


# ---------------------------------------------------------------------------
# Which models take each form of data
# ---------------------------------------------------------------------------
#: What each letter is, for a refusal of it.
MEANING: dict[str, str] = {
    "c": "censoring flags",
    "n": "counts",
    "t": "truncation windows",
    "tl": "left truncation, late entry",
    "tr": "right truncation",
    "xl": "the lower end of a range",
    "xr": "the upper end of a range",
    "e": "event types",
    "i": "unit ids",
    "s": "states",
    "state": "states",
    "a": "terminal flags",
    "Z": "covariates",
}

#: The entry of :data:`WHO_TAKES` that answers each letter.
_FORM = {"xl": "range", "xr": "range", "state": "s"}

_PAIR = "an interval as a pair [left, right] in x"
_CODES = f"left- and interval-censored times (c = -1 and 2), {_PAIR}"
_COUNTS = (
    "counts of events before a time or in an interval (c = -1 and 2, with "
    f"n), {_PAIR}"
)
_RANGES = "ranges xl and xr, or pairs [left, right] in x"
_INTENSITY = "CrowAMSAA, HPP and the other intensity models"
_PROPORTIONAL = "ProportionalIntensityNHPP and ProportionalIntensityHPP"
_LIVES = "Weibull and the other distributions"

#: Kind of model -> form of data -> the sentence saying who takes it. A
#: form a kind has no entry for is answered by the kind it is a case of
#: (:data:`_CASE_OF`). The forms are the letters, ``"range"`` (``xl`` and
#: ``xr``) and ``"inspected"`` (the codes -1 and 2).
WHO_TAKES: dict[str, dict[str, str]] = {
    "lifetime": {
        "c": f"{_LIVES}, KaplanMeier and Turnbull take censored times.",
        "inspected": (
            f"{_LIVES} (by maximum likelihood) and Turnbull take {_CODES}."
        ),
        "range": f"{_LIVES} and Turnbull take ranges xl and xr.",
        "n": f"{_LIVES} and KaplanMeier take counts n.",
        "tl": (
            f"{_LIVES}, KaplanMeier and Turnbull take left truncation (tl)."
        ),
        "tr": (
            f"{_LIVES} (by maximum likelihood) and Turnbull take right "
            "truncation (tr)."
        ),
        "e": "CompetingRisks and ParametricCompetingRisks take event types.",
        "i": (
            "Give each unit one row. Repeated events of a unit are for the "
            "recurrent models, such as CrowAMSAA and NonParametricCounting, "
            "which take i."
        ),
        "s": "MultiState and ParametricMultiState take states.",
        "a": (
            "Terminal flags are held by a SurpyvalData with unit ids, "
            "SurpyvalData(x, c, i=i, a=a), which JointFrailty takes."
        ),
        "Z": "WeibullPH, WeibullAFT and CoxPH take covariates.",
    },
    "regression": {
        "c": "WeibullPH, WeibullAFT and CoxPH take censored times.",
        "inspected": (
            f"WeibullPH, WeibullAFT and IntervalCoxPH take {_CODES}."
        ),
        "range": f"WeibullPH, WeibullAFT and IntervalCoxPH take {_RANGES}.",
        "n": "WeibullPH, WeibullAFT and CoxPH take counts n.",
        "tl": "WeibullPH, WeibullAFT and CoxPH take left truncation (tl).",
        "tr": "WeibullPH, WeibullAFT and CoxPH take right truncation (tr).",
        "e": (
            "CompetingRisksProportionalHazards, FineGray and "
            "ParametricCompetingRisksRegression take event types with "
            "covariates."
        ),
        "i": (
            "Give each unit one row. Stretches of a unit with its "
            "covariates fixed in each are for CoxPH.fit_tvc and "
            "WeibullPH.fit_tvc, and repeated events for AndersenGill and "
            "ProportionalIntensityNHPP, which take i."
        ),
        "s": (
            "MultiStateProportionalHazards and "
            "ParametricMultiStateRegression take states with covariates."
        ),
    },
    "sampled": {
        "inspected": (
            "No fit to a sampled cohort takes them. With the whole cohort, "
            f"WeibullPH, WeibullAFT and IntervalCoxPH take {_CODES}."
        ),
        "range": (
            "No fit to a sampled cohort takes an interval. With the whole "
            f"cohort, WeibullPH, WeibullAFT and IntervalCoxPH take {_RANGES}."
        ),
        "n": "Give each unit sampled its own row.",
        "tr": (
            "No fit to a sampled cohort takes right truncation (tr). With "
            "the whole cohort, "
            "WeibullPH, WeibullAFT and CoxPH take right truncation (tr)."
        ),
        "e": (
            "Count the cause of interest as the event, and a unit's failure "
            "from another as censored. With the whole cohort, "
            "CompetingRisksProportionalHazards and FineGray take event types "
            "with covariates."
        ),
    },
    "nested-sets": {
        "c": (
            "case marks the unit of each set that had the event; the others "
            "were at risk then, so leave c out."
        ),
        "tl": (
            "The sets say who was at risk at each event: draw each set's "
            "controls from the units under observation then, and leave tl "
            "out."
        ),
    },
    "frailty": {
        "inspected": (
            f"WeibullFrailty and the other parametric frailty fits take "
            f"{_CODES}. Without the frailty, so does IntervalCoxPH."
        ),
        "range": (
            "WeibullFrailty and the other parametric frailty fits take "
            f"{_RANGES}. Without the frailty, so does IntervalCoxPH."
        ),
        "tl": (
            "WeibullFrailty and the other parametric frailty fits, and "
            "CoxMixedEffects, take left truncation (tl)."
        ),
        "e": (
            "CompetingRisksFrailty takes event types with groups that share "
            "a frailty."
        ),
        "tr": (
            "No frailty fit takes right truncation (tr). Without the "
            "frailty, WeibullPH, WeibullAFT and CoxPH do."
        ),
    },
    "relative": {
        form: f"No relative survival fit takes {what}. Without a rate table, "
        for form, what in (
            ("inspected", "them"),
            ("range", "a range"),
            ("tl", "it"),
            ("tr", "it"),
        )
    }
    | {"Z": "ExcessHazard takes covariates with a rate table."},
    "degradation": {
        "c": (
            "DestructiveDegradation takes readings censored at the limit of "
            f"a gauge. {_LIVES} take censored times."
        ),
        "i": (
            "DegradationAnalysis, WienerProcess and GammaProcess take "
            "several readings of a unit, by i."
        ),
        "Z": (
            "DegradationAnalysis, WienerProcess and GammaProcess take each "
            "unit's stress as Z."
        ),
    },
    "copula": {
        **dict.fromkeys(
            ("tl", "tr", "t"),
            "Clayton, Frank and the other copulas of two series take "
            "truncation as t, of shape (rows, 2, 2): the window [tl, tr] of "
            "each row and series.",
        ),
        "inspected": (
            "Clayton, Frank and the other copulas, with parametric margins, "
            "take left- and interval-censored times (c = -1 and 2), an "
            "interval as xl and xr."
        ),
        "range": (
            "Clayton, Frank and the other copulas, with parametric margins, "
            "take ranges xl and xr."
        ),
        "Z": (
            "CopulaRegression takes covariates on each lifetime. So do "
            "WeibullFrailty and CoxFrailty, each lifetime a row and the "
            "lifetimes of a unit one group."
        ),
    },
    "causes": {
        "inspected": (
            f"CompetingRisks and ParametricCompetingRisks take {_CODES}."
        ),
        "range": (
            "CompetingRisks and ParametricCompetingRisks take ranges xl and "
            "xr."
        ),
        "tl": (
            "CompetingRisks and ParametricCompetingRisks take left "
            "truncation (tl)."
        ),
        "tr": (
            "No competing risks fit without covariates takes right "
            "truncation (tr). With covariates CoxPH does: "
            "fit(x, Z, c=c, e=e, tr=tr)."
        ),
        "Z": (
            "CompetingRisksProportionalHazards, FineGray and "
            "ParametricCompetingRisksRegression take covariates with the "
            "event types."
        ),
    },
    "causes-regression": {
        "inspected": (
            "With event types and covariates CoxPH and "
            f"ParametricCompetingRisksRegression take {_CODES}: "
            "fit(x, Z, c=c, e=e)."
        ),
        "range": (
            "With event types and covariates CoxPH and "
            "ParametricCompetingRisksRegression take ranges: "
            "fit(Z=Z, xl=xl, xr=xr, c=c, e=e)."
        ),
        "tl": (
            "CompetingRisksProportionalHazards, FineGray and "
            "ParametricCompetingRisksRegression take left truncation (tl)."
        ),
        "tr": (
            "With event types and covariates CoxPH takes right truncation: "
            "fit(x, Z, c=c, e=e, tr=tr)."
        ),
    },
    "recurrent": {
        "c": (
            f"{_INTENSITY} take the end of an item's observation (c = 1) and "
            "counts in an interval (c = 2)."
        ),
        "inspected": f"{_INTENSITY} take {_COUNTS}.",
        "range": (
            f"{_INTENSITY} take the ends of the interval of a count (c = 2) "
            "as xl and xr."
        ),
        "n": f"{_INTENSITY} take counts n of events in an interval (c = 2).",
        "tl": (
            f"{_INTENSITY}, and NonParametricCounting, take left truncation "
            "(tl)."
        ),
        "tr": (
            f"{_INTENSITY}, by maximum likelihood, take right truncation "
            "(tr)."
        ),
        "e": "CauseSpecificMCF and CauseSpecificNHPP take event types.",
        "i": (
            "NonParametricCounting, GoelOkumoto and the other intensity "
            "models take several units, by i."
        ),
        "Z": (f"{_PROPORTIONAL} take covariates, and so does AndersenGill."),
    },
    "recurrent-regression": {
        "c": (
            f"{_PROPORTIONAL} take the end of an item's observation (c = 1) "
            "and counts in an interval (c = 2)."
        ),
        "inspected": f"{_PROPORTIONAL} take {_COUNTS}.",
        "range": (
            f"{_PROPORTIONAL} take the ends of the interval of a count "
            "(c = 2) as xl and xr."
        ),
        "n": (
            f"{_PROPORTIONAL} take counts n of events in an interval "
            "(c = 2)."
        ),
        "tl": f"{_PROPORTIONAL} take left truncation (tl).",
        "tr": f"{_PROPORTIONAL} take right truncation (tr).",
        "e": (
            "CauseSpecificProportionalIntensity and "
            "CauseSpecificAndersenGill take event types."
        ),
        "s": (
            "MultiStateProportionalHazards and "
            "ParametricMultiStateRegression take states with covariates."
        ),
    },
    "recurrent-causes": {
        "inspected": (
            "CauseSpecificPanelCountMCF takes the counts of each type "
            "between inspections. Fitted to the events of one type at a "
            f"time, {_INTENSITY} take {_COUNTS}."
        ),
        "tl": (
            "CauseSpecificMCF and CauseSpecificNHPP take left truncation "
            "(tl)."
        ),
        "tr": (
            "No cause-specific recurrent model takes right truncation (tr). "
            f"Fitted to the events of every type together, {_INTENSITY} "
            "take it."
        ),
        "Z": (
            "CauseSpecificProportionalIntensity and "
            "CauseSpecificAndersenGill take covariates with the event types."
        ),
    },
    "recurrent-causes-regression": {
        "inspected": (
            "CauseSpecificPanelCountRegression takes the counts of each "
            "type between inspections. Fitted to the events of one type at "
            f"a time, {_PROPORTIONAL} take {_COUNTS}."
        ),
        "tl": (
            "CauseSpecificProportionalIntensity takes left truncation (tl)."
        ),
        "tr": (
            "No cause-specific recurrent model takes right truncation (tr). "
            "Fitted to the events of every type together, "
            f"{_PROPORTIONAL} take it."
        ),
    },
    "states": {
        "c": (
            "The state entered, e, says it: blank where the unit was still "
            "in its state at x. ParametricMultiState takes a move found "
            "between two looks as a pair [left, right] in x."
        ),
        "range": (
            "ParametricMultiState takes a move found between two looks, the "
            "looks as xl and xr."
        ),
        "tr": (
            "ParametricMultiState takes right truncation: tr, with the "
            "units i and the state reached that puts a unit in the data."
        ),
        "a": (
            "The transitions say which states end a unit's history, so "
            "leave a out."
        ),
        "Z": (
            "MultiStateProportionalHazards and "
            "ParametricMultiStateRegression take covariates."
        ),
    },
    "states-regression": {
        "c": (
            "The state entered, e, says it: blank where the unit was still "
            "in its state at x. ParametricMultiStateRegression takes a move "
            "found between two looks as a pair [left, right] in x."
        ),
        "range": (
            "ParametricMultiStateRegression takes a move found between two "
            "looks, the looks as xl and xr."
        ),
        "tr": (
            "ParametricMultiStateRegression takes right truncation: tr, "
            "with the units i and the state reached that puts a unit in the "
            "data."
        ),
        "a": (
            "The transitions say which states end a unit's history, so "
            "leave a out."
        ),
    },
    "panel": {
        "c": (
            "A panel fit reads the state seen at each visit. MultiState and "
            "ParametricMultiState take stays in states, a stay not yet over "
            "with its e blank."
        ),
        "range": (
            "A panel fit reads the state seen at each visit. "
            "ParametricMultiState takes a move found between two looks, the "
            "looks as xl and xr."
        ),
        **{
            form: (
                "A panel fit reads the state seen at each visit of a unit. "
                f"MultiState and ParametricMultiState take {what} of stays "
                "in states."
            )
            for form, what in (
                ("n", "counts n"),
                ("tl", "the start tl"),
                ("e", "the state entered e"),
            )
        },
        "tr": (
            "A panel fit reads the state seen at each visit. "
            "ParametricMultiState takes right truncation (tr) of stays in "
            "states."
        ),
        "a": (
            "The transitions say which states end a unit's history, so "
            "leave a out."
        ),
        "Z": (
            "PanelMultiStateRegression and "
            "ParametricPanelMultiStateRegression take covariates."
        ),
    },
}

#: The arguments of a penalised fit.
PENALTY = ("penalizer", "l1_ratio", "standardise", "penalty_groups")

#: Kind of model -> which fits of such data take a penalty on their
#: coefficients, for one that takes none (:data:`_CASE_OF` as above).
WHO_PENALISES: dict[str, str] = {
    "regression": (
        "CoxPH, ProportionalOdds, AdditiveHazards and the PH, AFT and PO "
        "fits of a distribution (WeibullPH, WeibullAFT, WeibullPO, ...) take "
        "one."
    ),
    "frailty": (
        "WeibullFrailty and the other parametric frailty fits take one, and "
        "CoxPH without the frailty."
    ),
    "causes-regression": (
        "CompetingRisksProportionalHazards and FineGray take one."
    ),
    "recurrent-regression": "ProportionalIntensityHPP takes one.",
    "recurrent-causes-regression": (
        "ProportionalIntensityHPP takes one, fitted to the events of one type "
        "(data.for_event_type(t))."
    ),
    "states-regression": (
        "CoxPH takes one, fitted to the stays in one state (one move an "
        "event, the others censored)."
    ),
    "panel": "No fit to visits, the state seen at each, takes one.",
}

_WINDOWED = (
    "HPP, CrowAMSAA and the other intensity models, and "
    "NonParametricCounting, take windows"
)
#: Options that the fits of some models have -> what each is, and, by kind
#: of model, who has it, for a fit that does not.
OPTIONS: dict[str, tuple[str, dict[str, str]]] = {
    "windows": (
        "the stretches each unit was observed over",
        {
            "recurrent": f"{_WINDOWED}. Here, give a late entry as tl.",
            "recurrent-regression": (
                "ProportionalIntensityHPP, ProportionalIntensityNHPP and "
                "AndersenGill take a unit seen in several stretches by "
                "fit_tvc, a row for each."
            ),
            "recurrent-causes": (
                f"{_WINDOWED}, given the x and i of the events of one type "
                "alone. Here, give a late entry as tl."
            ),
            "recurrent-causes-regression": (
                "CauseSpecificProportionalIntensity and "
                "CauseSpecificAndersenGill take a unit seen in several "
                "stretches by fit_tvc, a row for each."
            ),
        },
    ),
    "frailty": (
        "a multiplier of each unit's or group's own",
        {
            "lifetime": (
                "WeibullFrailty and the other frailty fits have one, with "
                "the groups as groups."
            ),
            "recurrent": (
                "CrowAMSAA, Duane and CoxLewis take one, "
                "CrowAMSAA.fit(..., frailty='gamma')."
            ),
            "recurrent-regression": (
                "ProportionalIntensityNHPP takes one, "
                "ProportionalIntensityNHPP.fit(..., frailty='gamma'), and "
                "RecurrentCoxFrailty has one."
            ),
            "recurrent-causes-regression": "CauseSpecificFrailty has one.",
            "recurrent-causes": "CauseSpecificFrailty has one.",
        },
    ),
}

#: What to do with a letter that a ``fit_tvc`` does not take: its rows are
#: the stretches of a unit, each from ``xl`` to ``xr``.
TVC_WAYS: dict[str, str] = {
    "tl": (
        "A row is a stretch of a unit from xl to xr: a unit that entered "
        "late has its first row start there."
    ),
    "tr": (
        "No fit of covariates that change with time takes right truncation. "
        "With each unit's covariates fixed, WeibullPH, WeibullAFT and CoxPH "
        "take tr."
    ),
    "e": (
        "Fit one cause at a time, c = 1 where another ended the unit; "
        "DiscreteTimeCompetingRisks takes causes by its fit_tvc, and "
        "CauseSpecificProportionalIntensity types of repeated events."
    ),
    "s": (
        "ParametricMultiStateRegression takes states with covariates that "
        "change (time_varying_covariates=)."
    ),
    "a": (
        "The last row of a unit ends it, c = 0 for a failure there and 1 "
        "for one still running: leave a out."
    ),
}

#: The kind whose sentences answer for what a kind has none of its own.
_CASE_OF = {
    "regression": "lifetime",
    "frailty": "regression",
    "sampled": "regression",
    "nested-sets": "sampled",
    "relative": "lifetime",
    "relative-regression": "relative",
    "degradation": "lifetime",
    "copula": "lifetime",
    "causes": "lifetime",
    "causes-regression": "regression",
    "recurrent": "lifetime",
    "recurrent-regression": "recurrent",
    "recurrent-causes": "recurrent",
    "recurrent-causes-regression": "recurrent-regression",
    "states": "lifetime",
    "states-regression": "states",
    "panel": "states",
}


def kind_of(names: Collection[str]) -> str:
    """The kind of model a fit taking the arguments ``names`` is of, a key
    of :data:`WHO_TAKES`.

    Examples
    --------
    >>> from surpyval.utils.ways_out import kind_of
    >>> kind_of({"x", "c", "n"}), kind_of({"x", "Z", "c", "n"})
    ('lifetime', 'regression')
    >>> kind_of({"x", "i", "c", "n", "Z", "e"})
    'recurrent-causes-regression'
    """
    has = set(names).__contains__
    if has("obstype"):
        return "panel"
    if has("state"):
        return "states-regression" if has("Z") else "states"
    if has("y"):
        return "degradation"
    if has("rate_table"):
        return "relative-regression" if has("Z") else "relative"
    if has("margins") or has("common_censoring"):
        return "copula"
    if has("subcohort") or has("sets"):
        return "nested-sets" if has("sets") else "sampled"
    if has("markers"):
        return "regression"
    if has("i") or has("gaps"):
        return (
            "recurrent"
            + ("-causes" if has("e") else "")
            + ("-regression" if has("Z") else "")
        )
    if has("groups") or has("random_effects"):
        return "frailty"
    if has("e") and not has("tr"):
        # (a tree or CoxPH may be given causes, and takes tr)
        return "causes-regression" if has("Z") else "causes"
    return "regression" if has("Z") else "lifetime"


def who_takes(form: str, kind: str = "lifetime") -> str:
    """The sentence saying which models take ``form`` -- a letter of the
    data model, ``"range"`` (``xl`` and ``xr``) or ``"inspected"`` (the
    codes -1 and 2) -- for data that a model of ``kind`` was given.

    Examples
    --------
    >>> from surpyval.utils.ways_out import who_takes
    >>> who_takes("tl", "frailty")
    'WeibullFrailty and the other parametric frailty fits, and \
CoxMixedEffects, take left truncation (tl).'
    """
    form = _FORM.get(form, form)
    if kind in ("relative", "relative-regression") and form != "Z":
        # Said of the same data without the rate table
        rest = who_takes(
            form, "regression" if kind.endswith("regression") else "lifetime"
        )
        return WHO_TAKES["relative"].get(form, "") + rest
    at: str | None = kind
    while at is not None:
        if form in WHO_TAKES.get(at, {}):
            return WHO_TAKES[at][form]
        at = _CASE_OF.get(at)
    if form == "t":
        return _joined(who_takes("tl", kind), who_takes("tr", kind))
    raise KeyError(form)


def refuse_penalty(where: str, given: list[str], kind: str) -> ValueError:
    """The refusal of the arguments ``given`` of a penalty by ``where``, a
    fit of a model of ``kind`` that has none, saying which fits do."""
    at: str | None = kind
    while at is not None and at not in WHO_PENALISES:
        at = _CASE_OF.get(at)
    return ValueError(
        f"{where} does not take {', '.join(given)} (a penalty on the "
        "coefficients): no penalised fit of this model is built. "
        + WHO_PENALISES[at or "regression"]
        + f" Leave {'it' if len(given) == 1 else 'them'} out here."
    )


def refuse_option(where: str, option: str, kind: str) -> ValueError | None:
    """The refusal by ``where``, a fit of a model of ``kind``, of an
    ``option`` that it does not have and some fits do (:data:`OPTIONS`);
    None where no model of such data has it."""
    what, who = OPTIONS[option]
    at: str | None = kind
    while at is not None and at not in who:
        at = _CASE_OF.get(at)
    if at is None or (at == "lifetime" and kind.startswith("recurrent")):
        return None
    return ValueError(f"{where} does not take {option} ({what}). {who[at]}")


def refuses_arguments(**said: str) -> Callable[[F], F]:
    """A decorator: each argument named in ``said``, which the function
    does not have, is refused with its sentence, in place of Python's
    ``TypeError`` (principle 2).

    Examples
    --------
    >>> from surpyval.utils.ways_out import refuses_arguments
    >>> @refuses_arguments(w="Give identical rows as counts n.")
    ... def table(x, n=None): ...
    >>> table([1, 2], w=[1, 2])
    Traceback (most recent call last):
    ...
    ValueError: table does not take w. Give identical rows as counts n.
    """

    def decorate(function: F) -> F:
        name = function.__qualname__.rpartition("<locals>.")[2]
        cls, _, method = name.rpartition(".")

        @functools.wraps(function)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            for key, sentence in said.items():
                if kwargs.get(key) is not None:
                    owner = args[0] if cls and args else None
                    where = f"{public_name(owner, name)}.{method}"
                    raise ValueError(
                        f"{where if cls else name} does not take {key}. "
                        + sentence
                    )
            return function(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorate


def _joined(*sentences: str) -> str:
    """The sentences, each said once."""
    return " ".join(dict.fromkeys(sentences))


def _ways(
    given: Iterable[str], names: Collection[str], kind: str | None = None
) -> str:
    """What to do with the letters ``given`` to a fit that takes the
    arguments ``names`` and none of them, of a model of ``kind``
    (:func:`kind_of` the arguments by default)."""
    kind = kind or kind_of(names)
    out = []
    for letter in given:
        if letter == "t" and "tl" in names:
            # The fit takes the window's sides by themselves
            out.append(
                "Give the columns of t as tl and tr."
                if "tr" in names
                else "Give the left column of t as tl. "
                + who_takes("tr", kind)
            )
        elif letter in ("tl", "tr") and "t" in names and kind != "copula":
            out.append(
                "Give tl and tr as the two columns of t, of shape (rows, 2)."
            )
        else:
            out.append(who_takes(letter, kind))
    return _joined(*out)


def public_name(owner: Any, qualname: str) -> str:
    """How a user writes the fitter ``owner`` (a fitter, or its class)
    whose method is ``qualname``, for a message.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.utils.ways_out import public_name
    >>> public_name(sp.WeibullAFT, "AFTFitter.fit")
    'WeibullAFT'
    >>> public_name(sp.CompetingRisks, "CompetingRisks.fit")
    'CompetingRisks'
    """
    if owner is None or not hasattr(owner, "fit"):
        return (qualname.rsplit(".", 1)[0] or "This model").rstrip("_")
    if isinstance(owner, type):
        return owner.__name__.strip("_")
    # One class is behind several public fitters: the instance's name says
    # which of them this is, as its repr does
    named = getattr(owner, "_repr_name", None)
    if named is not None:
        return named()
    given = getattr(owner, "name", None)
    if isinstance(given, str) and given.isidentifier():
        return given
    return type(owner).__name__.strip("_").removesuffix("Fitter")


# -- a Bayesian fit, whose model's own fit may take what it does not ---------

#: How a Bayesian fit speaks of itself where a check it shares with ``fit``
#: refuses the data ("This fit takes no ...").
BAYESIAN_FIT = "This Bayesian fit (fit_bayes)"
_SPEAKS = re.compile(r"This fit(?= (?:takes|needs|is of) )")
#: The sentences that say already by which fit (:func:`by_own_fit`).
_SAID = re.compile(
    r"(?:By maximum likelihood, \S+|\S+\.fit, by maximum likelihood,) "
    r"takes [^.]*\."
)


def by_their_fit(ways: str) -> str:
    """The note that ends a ``fit_bayes``'s refusal whose ``ways`` name
    models by what their ``fit`` takes; ``""`` where they name none."""
    if re.search(r"\b(?:takes?|taken)\b", _SAID.sub("", ways)):
        return " (By their fit: a fit_bayes may not.)"
    return ""


@contextlib.contextmanager
def in_bayesian_words() -> Iterator[None]:
    """Within it, a refusal by a check that ``fit`` and ``fit_bayes``
    share, "This fit takes no ...", is said of the Bayesian fit: the model
    it names to use instead may be the same one, by its ``fit``."""
    try:
        yield
    except (ValueError, TypeError) as error:
        said = error.args[0] if error.args else None
        if isinstance(said, str) and _SPEAKS.match(said):
            said = _SPEAKS.sub(BAYESIAN_FIT, said, count=1)
            said += by_their_fit(said.partition(". ")[2])
            error.args = (said, *error.args[1:])
        raise


def by_own_fit(
    owner: Any,
    letters: Iterable[str],
    kind: str,
    given: str = "arrays",
    names: Collection[str] = (),
) -> tuple[list[str], list[str]]:
    """What a ``fit_bayes`` of the fitter ``owner``, a model of ``kind``,
    says of the ``letters`` it has no place for where the same model's
    maximum-likelihood fit takes them: the sentences, and the letters that
    fit does not take either. ``given`` is how the data came:
    ``"arrays"``, ``"data"`` (a ``SurpyvalData``) or ``"frame"``.
    ``names`` are the arguments the ``fit_bayes`` takes.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.utils.ways_out import by_own_fit
    >>> by_own_fit(sp.WeibullFrailty, ["tl", "tr"], "frailty")
    (['By maximum likelihood, WeibullFrailty.fit takes left truncation \
(tl).'], ['tr'])
    """
    name = public_name(owner, "")
    fit = "fit_from_df" if given == "frame" else "fit"
    takes = _parameters(getattr(owner, fit, None))
    column = "_col" if given == "frame" else ""
    call = fit + ("(data)" if given == "data" else "")
    said, others = [], []
    for letter in letters:
        sides = [letter]
        if (
            letter == "t"
            and not {"tl", "tr"} & set(names)
            and {f"tl{column}", f"tr{column}"} & takes
        ):
            sides = ["tl", "tr"]  # (a window, by the sides that fit takes)
        for side in sides:
            if side + column not in takes:
                others.append(side)
                continue
            # (the table's own sentence may say more)
            ways = in_own_words(owner, who_takes(side, kind))
            if not _SAID.match(ways):
                what = MEANING[side].split(",")[0]
                ways = (
                    f"By maximum likelihood, {name}.{call} takes {what} "
                    f"({side})."
                )
            said.append(ways)
    return said, others


def in_own_words(owner: Any, ways: str) -> str:
    """``ways``, said by the ``fit_bayes`` of ``owner``: that model takes
    what it takes by its ``fit``."""
    name = public_name(owner, "")
    return re.sub(
        rf"\b{name}(?= takes )", f"{name}.fit, by maximum likelihood,", ways
    )


#: The fits to a sample of a cohort, methods of ``CoxPH``.
SAMPLED = ("fit_case_cohort", "fit_nested_case_control")


def _keywords(method: Callable[..., Any]) -> dict[str, str]:
    """The keywords that name a letter of the data model and that
    ``method`` (a ``fit``, a ``fit_bayes`` or the ``_from_df`` form of one)
    does not have, with the letter each names."""
    signature = inspect.signature(method)
    params = signature.parameters
    any_keyword = any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    out = {}
    if method.__name__ in ("fit", "fit_bayes", *SAMPLED):
        if any_keyword and method.__name__ == "fit":
            return {}
        out = {letter: letter for letter in MEANING}
    elif method.__name__ == "fit_tvc":
        out = {letter: letter for letter in TVC_WAYS}
        out |= {"t": "tr", "state": "s"}
    elif method.__name__ in ("fit_from_df", "fit_bayes_from_df"):
        out = {f"{letter}_col": letter for letter in MEANING}
        out |= {f"{letter}_cols": letter for letter in MEANING}
        del out["Z_col"]  # (covariates are named by Z_cols)
    return {k: letter for k, letter in out.items() if k not in params}


def _parameters(function: Any) -> set[str]:
    """The names of a function's arguments; none where it has none to
    show."""
    try:
        return set(inspect.signature(function).parameters)
    except (TypeError, ValueError):
        return set()


def _letters_taken(method: Callable[..., Any], owner: Any) -> set[str]:
    """The arguments of the ``fit`` that ``method`` is, or is the
    DataFrame form of."""
    names = set(inspect.signature(method).parameters)
    if method.__name__.endswith("_from_df"):
        fit = getattr(owner, method.__name__.removesuffix("_from_df"), None)
        names |= _parameters(fit)
        if getattr(fit, "_ranges_are_pairs", False):
            # (which a fit that takes no interval is given too)
            names -= {"xl", "xr"}
    if getattr(owner, "_refuses_right_truncation", False):
        names.discard("tr")
    return names


#: Arguments of the fits whose ``x`` is no time of an event, or holds two.
_NO_RANGE = frozenset({"y", "obstype", "margins", "common_censoring"})


def takes_ranges(method: F) -> F:
    """Give a ``fit`` or ``fit_bayes`` whose times are ``x`` and that has
    no ``xl`` and ``xr`` the two as keywords: the ends of each row's range,
    another spelling of ``x = [[left, right], ...]``, and read as it is
    (``left == right`` is an exact time, an infinite end a time censored on
    that side). A fit that takes no interval refuses one as it refuses the
    pair. With ``x`` too, each row is a time in ``x`` or a range (the other
    blank), as :func:`~surpyval.utils.data_formats.exact_or_range` reads
    them. A ``fit_from_df`` or ``fit_bayes_from_df`` is given ``xl_col``
    and ``xr_col`` in the same way. Any other method is returned as it
    is."""
    if method.__name__ in ("fit_from_df", "fit_bayes_from_df"):
        return _takes_range_columns(method)
    if method.__name__ not in ("fit", "fit_bayes", "_fit_penalised"):
        return method
    signature = inspect.signature(method)
    names = signature.parameters
    if (
        "x" not in names
        or not {"c", "state"} & set(names)
        or {"xl", "xr"} & set(names)
        or _NO_RANGE & set(names)
    ):
        return method

    @functools.wraps(method)
    def wrapper(*args: Any, xl: Any = None, xr: Any = None, **kw: Any) -> Any:
        if xl is None and xr is None:
            return method(*args, **kw)
        from surpyval.utils.data_formats import ranges_as_pairs

        bound = signature.bind_partial(*args, **kw)
        given = bound.arguments
        x, c = ranges_as_pairs(given.get("x"), xl, xr, given.get("c"))
        given["x"] = x
        if c is not None:
            given["c"] = c
        return method(*bound.args, **bound.kwargs)

    _with_keywords(wrapper, signature, "xl", "xr")
    setattr(wrapper, "_ranges_are_pairs", True)
    return wrapper  # type: ignore[return-value]


def _takes_range_columns(method: F) -> F:
    """:func:`takes_ranges` for a ``fit_from_df``: the columns ``xl_col``
    and ``xr_col`` are read as the pair ``x_col=[xl_col, xr_col]``."""
    signature = inspect.signature(method)
    names = signature.parameters
    if (
        "x_col" not in names
        or not {"c_col", "state_col"} & set(names)
        or {"xl_col", "xr_col"} & set(names)
        or {f"{name}_col" for name in _NO_RANGE} & set(names)
    ):
        return method

    @functools.wraps(method)
    def wrapper(
        *args: Any, xl_col: Any = None, xr_col: Any = None, **kw: Any
    ) -> Any:
        if xl_col is None and xr_col is None:
            return method(*args, **kw)
        from surpyval.utils.dataframe import (
            check_columns,
            exact_or_range_frame,
            require_frame,
        )

        bound = signature.bind_partial(*args, **kw)
        given = bound.arguments
        given["df"] = df = require_frame(given.get("df"))
        check_columns(df, xl_col=xl_col, xr_col=xr_col)
        if given.get("x_col") is not None:
            given["df"], _, xl_col, xr_col = exact_or_range_frame(
                df, given["x_col"], xl_col, xr_col, given.get("c_col")
            )
        elif xl_col is None or xr_col is None:
            raise ValueError(
                "xl_col and xr_col are the two ends of a range: name the "
                "columns of both."
            )
        given["x_col"] = [xl_col, xr_col]
        return method(*bound.args, **bound.kwargs)

    _with_keywords(wrapper, signature, "xl_col", "xr_col")
    return wrapper  # type: ignore[return-value]


def _with_keywords(
    wrapper: Callable[..., Any], signature: inspect.Signature, *names: str
) -> None:
    """Show ``names``, optional keywords, in the signature of ``wrapper``."""
    params = list(signature.parameters.values())
    at = len(params)
    if params[-1].kind is inspect.Parameter.VAR_KEYWORD:
        at -= 1
    params[at:at] = [
        inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=None)
        for name in names
    ]
    setattr(wrapper, "__signature__", signature.replace(parameters=params))


def refuse_other_letters(
    method: Callable[..., Any], answered: Collection[str] = ()
) -> Callable[[tuple, dict], None]:
    """A check of the arguments given to ``method``: a keyword that names
    a letter of the data model the method does not take is refused with a
    ``ValueError`` naming it and the models that take it, in place of
    Python's ``TypeError`` for an unknown keyword (principle 1).
    ``answered`` are the letters the method refuses itself."""
    known = {
        k: letter
        for k, letter in _keywords(method).items()
        if letter not in answered
    }

    params = inspect.signature(method).parameters
    any_keyword = any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    passes_on = method.__name__ == "fit_bayes" and any_keyword
    # (a fit of no covariates has no coefficients to penalise)
    unpenalised = (
        method.__name__ in ("fit", "fit_from_df")
        and not any_keyword
        and {"Z", "Z_cols"} & set(params)
        and "max_depth" not in params  # (nor has a tree)
    )

    options = (
        [k for k in OPTIONS if k not in params]
        if method.__name__ == "fit" and not any_keyword
        else []
    )
    no_formula = method.__name__ == "fit_from_df" and "formula" not in params
    # (the regressions that are fitted by more than their likelihood have it)
    no_how = (
        method.__name__.startswith("fit")
        and "how" not in params
        and not any_keyword
        and bool({"Z", "Z_cols"} & set(params))
    )

    def check(args: tuple, kwargs: dict) -> None:
        if no_how and "how" in kwargs:
            owner = args[0] if args else None
            raise ValueError(
                f"{public_name(owner, method.__qualname__)}."
                f"{method.__name__} does not take how: only {BY_MOMENTS} "
                "are fitted by moments (how='MOM') or product of spacings "
                "(how='MPS') too. Leave how out."
            )
        for option in options:
            if kwargs.get(option) is not None:
                owner = args[0] if args else None
                refusal = refuse_option(
                    f"{public_name(owner, method.__qualname__)}.fit",
                    option,
                    getattr(owner, "_data_kind", None)
                    or kind_of(_letters_taken(method, owner)),
                )
                if refusal is not None:
                    raise refusal
        if no_formula and kwargs.get("formula") is not None:
            owner = args[0] if args else None
            raise ValueError(
                f"{public_name(owner, method.__qualname__)}.fit_from_df does "
                "not take formula. "
                + (
                    "Name the covariates' columns with Z_cols, a term's "
                    "(a square, a category's 0/1 columns) added to the "
                    "frame first."
                    if "Z_cols" in params
                    else who_takes("Z", kind_of(_letters_taken(method, owner)))
                )
            )
        if unpenalised:
            penalty = [k for k in PENALTY if k in kwargs and k not in params]
            if penalty:
                owner = args[0] if args else None
                raise refuse_penalty(
                    f"{public_name(owner, method.__qualname__)}."
                    f"{method.__name__}",
                    penalty,
                    getattr(owner, "_data_kind", None)
                    or kind_of(_letters_taken(method, owner)),
                )
        given = [k for k in known if kwargs.get(k) is not None]
        if not given:
            return
        owner = args[0] if args else None
        if passes_on:
            # (what the model's fit takes is for the method to answer: ARA
            # hands tl to it among its options)
            fits = _parameters(getattr(owner, "fit", None))
            given = [k for k in given if known[k] not in fits]
            if not given:
                return
        names = _letters_taken(method, owner)
        fit = method.__name__.removesuffix("_from_df")
        where = public_name(owner, method.__qualname__)
        letters = [known[k] for k in given]
        said = ", ".join(
            f"{k} ({MEANING[letter]})" for k, letter in zip(given, letters)
        )
        message = f"{where}.{method.__name__} does not take {said}. "
        if method.__name__ == "fit_tvc":
            raise ValueError(
                message + _joined(*(TVC_WAYS[letter] for letter in letters))
            )
        taken = [letter for letter in letters if letter in names]
        if method.__name__.endswith("_from_df") and taken == letters:
            message += (
                f"{where}.{fit} does: give it the columns as arrays, "
                f"{taken[0]}=df[...]."
            )
        else:
            if method.__name__ != fit and {"xl", "xr"} & set(letters):
                message += "By fit, from arrays: "
            asked = [k for k in letters if k not in names] or letters
            # (a fitter whose arguments do not tell its kind says it)
            kind = getattr(owner, "_data_kind", None) or kind_of(names)
            if fit == "fit_bayes":
                given_as = "arrays" if fit == method.__name__ else "frame"
                own, asked = by_own_fit(owner, asked, kind, given_as, names)
                own.append(in_own_words(owner, _ways(asked, names, kind)))
                ways = " ".join(filter(None, own))
                message += ways + by_their_fit(ways)
            else:
                message += _ways(asked, names, kind)
        raise ValueError(message)

    return check


def refuses_other_letters(*answered: str) -> Callable[[F], F]:
    """A decorator applying :func:`refuse_other_letters` to a ``fit`` that
    has not the :func:`~surpyval.utils.units.takes_unit` wrapper, which
    applies it too. ``answered`` are the letters the method refuses
    itself, with an answer of its own."""

    def decorate(method: F) -> F:
        method = takes_ranges(method)
        check = refuse_other_letters(method, answered)
        names = set(inspect.signature(method).parameters)
        bayesian = method.__name__.startswith("fit_bayes")
        weights = None
        if (
            method.__name__ in ("fit", *SAMPLED)
            and not {"w", "kwargs", "options"} & names
        ):
            weights = "w"
        elif method.__name__ == "fit_from_df" and "w_col" not in names:
            weights = "w_col"

        @functools.wraps(method)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            check(args, kwargs)
            if (
                weights is not None
                and weights in kwargs
                # (a fit_from_df may read w_col among its other keywords)
                and "w"
                not in _letters_taken(method, args[0] if args else None)
            ):
                from surpyval.utils.weights import refuse_unsupported_weights

                raise refuse_unsupported_weights(
                    args[0] if args else None,
                    method.__qualname__,
                    weights,
                    module=method.__module__,
                )
            if bayesian:
                with in_bayesian_words():
                    return method(*args, **kwargs)
            return method(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorate
