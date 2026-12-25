"""A bound that a model does not have, asked for, says why and what to use.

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
"""

from __future__ import annotations

from inspect import getattr_static
from typing import Any, NoReturn, TypeVar

from surpyval.utils.validation import bound_owner

T = TypeVar("T")

#: Why a bound is not there, as a clause, and what to use, as the object of
#: "Use".
Entry = tuple[str, str]


class MissingBound(ValueError, AttributeError):
    """A bound that the model does not have was asked for.

    Examples
    --------
    >>> import surpyval as sp
    >>> model = sp.CoxPH.fit([1, 2, 3, 4, 5], [[0], [1], [0], [1], [0]])
    >>> hasattr(model, "param_cb")
    False
    >>> try:
    ...     model.param_cb("coef_0")
    ... except ValueError as error:
    ...     print(error)  # doctest: +ELLIPSIS
    SemiParametricRegressionModel.param_cb is not available: ...
    """


class _Missing:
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


def _quantile(args: str = "x", on: str = "sf") -> Entry:
    """A quantile, by a model that bounds its survival function."""
    use = f"cb({args}, on={on!r}) over a range of x: {_CROSS}"
    return _not_built("a quantile"), use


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
_FRAILTY_BAYES = "WeibullFrailty.fit_bayes(x, Z, groups=groups)"
_BY_CAUSE = "models[event]"
_TRANSITIONS = (
    "its parameters are those of each transition's distribution",
    "standard_errors() for the large-sample error of each of parameter_names",
)


def _frailty(own: str) -> dict[str, Entry]:
    """The curves of a frailty regression, which bounds ``own`` alone."""
    calls = {
        "cb": ("the survival function", "cri(x, Z)"),
        "quantile_cb": ("a quantile", "quantile_cri(p, Z)"),
        "mean_cb": ("a mean life", "quantile_cri(0.5, Z)"),
        "cs_cb": ("the conditional survival", "cri(x, Z)"),
    }
    return {
        name: (
            _not_built(what),
            f"{own}, or the credible interval {_FRAILTY_BAYES}.{call}"
            + (", of the median" if name == "mean_cb" else "")
            + (", of the survival function" if name == "cs_cb" else ""),
        )
        for name, (what, call) in calls.items()
    }


_SHARED_FRAILTY = {
    **_frailty("param_cb(name) for a parameter"),
    "kendall_tau_cb": (
        _not_built("Kendall's tau"),
        "param_cb('theta'): tau depends on the frailty's theta alone, and "
        "rises or falls with it throughout",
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
        f"CoxPH.fit(x, Z).cb(x, Z) over a range of x: {_CROSS}",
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
#: package's models share: ``{class: {bound: (why, what to use)}}``. A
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
    "MixtureModel": {
        "mean_cb": (_PATH, "quantile_cb(0.5) for the median"),
        "cs_cb": (
            _not_built("the conditional survival"),
            "cb(x) for the survival function",
        ),
    },
    "RoystonParmarModel": {
        "param_cb": _COEFFICIENTS,
        "quantile_cb": _quantile(),
        "mean_cb": (_PATH, "cb(x) for the survival function"),
    },
    "EquivalenceModel": {
        "quantile_cb": (
            "the bound of a quantile is given at a rate of usage",
            "quantile_cb_at_usage(p, rate)",
        ),
        "mean_cb": (_PATH, "quantile_cb_at_usage(0.5, rate) for a median"),
    },
    "ServiceAgeingModel": {
        "quantile_cb": (
            "the bound of a quantile is given for an interval between "
            "services",
            "quantile_cb_at_interval(p, interval)",
        ),
        "mean_cb": (
            _not_built("the mean life alone"),
            "interval_effect_cb(interval, than) for the ratio of two mean "
            "lives, or quantile_cb_at_interval(0.5, interval) for a median",
        ),
    },
    "RelativeSurvival": {
        "param_cb": (_NO_PARAMETERS, "cb(x) for the net survival"),
        "quantile_cb": _quantile(),
        "mean_cb": (_NO_MEAN, "cb(x) for the net survival"),
    },
    # -- regressions ------------------------------------------------------
    "SemiParametricRegressionModel": {
        "param_cb": _COEFFICIENTS,
        "quantile_cb": _quantile("x, Z"),
        **_curves("WeibullPH", "mean_cb", "cs_cb"),
    },
    "IntervalCoxPHModel": {
        "quantile_cb": _quantile("x, Z"),
        **_curves("WeibullPH", "mean_cb", "cs_cb"),
    },
    "CoxNPMLEModel": {
        "quantile_cb": _quantile("x, Z"),
        **_curves("WeibullPH", "mean_cb"),
        "cif_cb": (
            "the bound of an incidence is one of cb",
            "cb(x, Z, event, on='cif')",
        ),
    },
    "CoxAalenModel": {
        "quantile_cb": _quantile("x, Z"),
        **_curves("WeibullPH", "mean_cb", "cs_cb"),
    },
    "AalenAdditiveModel": {
        "param_cb": (
            "its coefficients are functions of time",
            "cumulative_coefficients_cb(x)",
        ),
        "quantile_cb": _quantile("x, Z"),
        **_curves("WeibullAH", "mean_cb", "cs_cb"),
    },
    "AdditiveHazardsModel": {
        "param_cb": _COEFFICIENTS,
        **_curves("WeibullAH", "cb", "quantile_cb", "mean_cb", "cs_cb"),
    },
    "ProportionalOddsModel": _curves(
        "WeibullPO", "cb", "quantile_cb", "mean_cb", "cs_cb"
    ),
    "BuckleyJamesModel": _curves(
        "WeibullAFT", "cb", "quantile_cb", "mean_cb", "cs_cb"
    ),
    "RankAFTModel": _curves(
        "WeibullAFT", "cb", "quantile_cb", "mean_cb", "cs_cb"
    ),
    "QuantileRegressionModel": {
        "mean_cb": (
            "it models quantiles, not a mean",
            "quantile_cb(p, Z)",
        ),
    },
    "DiscreteTimeRegressionModel": {
        "quantile_cb": _quantile("x, Z"),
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
        "iif_cb": (
            _not_built("the rate of an incidence"),
            "cb(x, Z, event) for the incidence itself",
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
        "quantile_cb": _quantile("x, Z, s"),
        "mean_cb": (_NO_MEAN, "cb(x, Z, s) for the survival function"),
    },
    "FrailtyModel": _SHARED_FRAILTY,
    "CoxFrailtyModel": _SHARED_FRAILTY,
    "CoxMixedEffectsModel": _frailty(
        "param_cb(name) for a coefficient and variance_cb() for the "
        "variances"
    ),
    "JointModel": {
        "quantile_cb": _quantile("x, Z"),
        "mean_cb": (_PATH, "cb(x, Z) for the survival function"),
    },
    # -- competing risks --------------------------------------------------
    "CompetingRisks": {
        "param_cb": (_NO_PARAMETERS, "cb(x, event) for an incidence"),
        "quantile_cb": _quantile("x"),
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
        "quantile_cb": _quantile("x"),
        "mean_cb": (_PATH, "cb(x, on='sf') for the survival function"),
        "cif_cb": ("the bound of an incidence is cb", "cb(x, event)"),
        "iif_cb": (
            _not_built("the rate of an incidence"),
            "cb(x, event) for the incidence itself",
        ),
    },
    "ParametricCompetingRisksRegression": {
        "param_cb": (
            "its parameters are those of each cause's regression",
            f"{_BY_CAUSE}.param_cb(name)",
        ),
        "quantile_cb": _quantile("x, Z"),
        "mean_cb": (_PATH, "cb(x, Z, on='sf') for the survival function"),
        "cif_cb": ("the bound of an incidence is cb", "cb(x, Z, event)"),
        "iif_cb": (
            _not_built("the rate of an incidence"),
            "cb(x, Z, event) for the incidence itself",
        ),
    },
    "CompetingRisksFrailty": {
        "quantile_cb": _quantile("x, Z"),
        "mean_cb": (_PATH, "cb(x, Z, on='sf') for the survival function"),
        "cif_cb": ("the bound of an incidence is cb", "cb(x, Z, event)"),
        "iif_cb": (
            _not_built("the rate of an incidence"),
            "cb(x, Z, event) for the incidence itself",
        ),
    },
    "CompetingRisksProportionalHazards": {
        "param_cb": _COEFFICIENTS,
        **{
            name: (
                "no bound on a curve is built for the causes together",
                "FineGray.fit(x, Z, e, event=event).cb(x, Z) for one cause's "
                "incidence",
            )
            for name in ("cb", "quantile_cb", "mean_cb", "cif_cb")
        },
    },
    "FineGrayModel": {
        "param_cb": _COEFFICIENTS,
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
        "param_cb": _TRANSITIONS,
        **_states("length_of_stay_cb(x, state) for the time in a state"),
    },
    "ParametricMultiStateRegression": {
        "param_cb": _TRANSITIONS,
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
        **{
            name: (
                "a renewal process has many events for each item, and no "
                "bound on their expected number is built",
                "param_cb(name) for its parameters",
            )
            for name in ("cb", "quantile_cb", "mean_cb", "mcf_cb")
        },
        "next_failure_sf_cb": (
            _not_built("the next failure"),
            "param_cb(name) for its parameters",
        ),
        "next_failure_qf_cb": (
            _not_built("a quantile of the time to the next failure"),
            "param_cb(name) for its parameters",
        ),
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
    "RecurrentCoxFrailtyModel": _recurrent("cif_cb(x, Z)"),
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
    "RecurrentCoxModel": {
        "param_cb": _COEFFICIENTS,
        **_recurrent("cif_cb(x, Z)"),
    },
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
            for name in ("cb", "quantile_cb", "cif_cb", "iif_cb")
        },
        "mean_cb": (
            "its mean is of the time to the next failure, by another name",
            "mtbf_cb()",
        ),
        "next_failure_sf_cb": (
            _not_built("the next failure's chance"),
            "mtbf_cb() for the mean time to it",
        ),
    },
    "LittlewoodVerrallModel": {
        name: (
            "only its parameters have bounds",
            "param_cb(name)",
        )
        for name in (
            "cb",
            "quantile_cb",
            "mean_cb",
            "mtbf_cb",
            "current_rate_cb",
            "next_failure_sf_cb",
            "next_failure_qf_cb",
            "next_failure_mean_cb",
        )
    },
    # -- degradation ------------------------------------------------------
    "DegradationModel": {
        "param_cb": (
            "its life distribution is fitted to estimated failure times, so "
            "bounds of its parameters alone would be too narrow",
            "cb(x), which carries the error of both stages",
        ),
        "quantile_cb": _quantile(),
        "mean_cb": (_PATH, "cb(x) for the survival function"),
    },
    "DestructiveDegradationModel": {
        "param_cb": (
            _not_built("a parameter"),
            "cb(x) for the survival function",
        ),
        "quantile_cb": _quantile(),
        "mean_cb": (_PATH, "cb(x) for the survival function"),
    },
    "FirstPassageProcessModel": {
        "quantile_cb": _quantile(),
        "mean_cb": (_PATH, "cb(x) for the survival function"),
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
        "spearman_rho_cb": (
            "its measure of the dependence with a bound is Kendall's tau, "
            "which rises with Spearman's rho",
            "kendall_tau_cb()",
        ),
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
        param_cb="param_cri(event, name)",
        quantile_cb="quantile_cri(p)",
        mean_cb=_MEDIAN,
    ),
    "BayesianCompetingRisksRegression": _credible(
        cb="cri(x, Z, on='sf')",
        cif_cb="cri(x, Z, event)",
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
        if not isinstance(getattr_static(cls, name, None), _Missing)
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
        if found is None or isinstance(found, _Missing):
            setattr(cls, name, _Missing(name, entry))
    setattr(cls, "__dir__", _dir)
    return cls
