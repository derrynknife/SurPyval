"""Option combinations (#379, principles 18 and 21).

The rest of the suite calls each model with its default options; many
past bugs lived in the others. This module sweeps them:

- every uncertainty method a case declares (its ``bounds``, see
  :class:`~registry.Bound`) over ``on=``, ``bound=``, the levels in
  :data:`~registry.ALPHAS` and its variants (``method=``,
  ``bound_type=``, ``interp=``), checking that the bounds contain the
  estimate, stay in the function's range (or the parameter's support)
  with lower <= upper, that a one-sided bound at alpha is the matching
  end of the two-sided bound at 2 alpha, that a smaller alpha gives a
  wider interval around the narrower one, that a Wald interval closes
  onto the estimate as alpha -> 1, that the bounds on ``ff`` and ``Hf``
  are those on ``sf`` transformed, and the documented shapes;
- every ``interp=`` value a case declares: a valid curve, equal to the
  step estimate at its step times, and an unknown value refused;
- the choice of covariance, ``robust=``, on every model whose
  ``covariance()`` takes it: both values give a symmetric, positive
  semi-definite covariance, and ``standard_errors()`` and ``summary()``
  follow the same choice;
- every estimation option a case declares (``how=``, Cox's ``method=``,
  the non-parametric estimator choices): each gives a valid model, and on
  a large sample from the model they agree;
- the names, meanings and defaults of the shared options across every
  registered model (principle 21), in ``test_option_convention``.

A case whose uncertainty methods are not all declared fails
``cb_declared``, so a new model's bounds join the sweep.

Every bound method takes ``method=`` (``cb_method``): each of ``"wald"``,
``"lr"``, ``"bootstrap"`` and ``"exact"`` is a ``Bound`` the case sweeps,
a kind ``registry_bound_methods.py`` declares as offered, or refused by
a ``ValueError`` that names ``method=``, says why and what to use instead
(and what it says to use must work) -- never a ``TypeError``, and never
bounds of a kind that was not asked for. :data:`NO_METHOD` lists the
exemptions.
"""

import contextlib
import fnmatch
import functools
import importlib
import inspect
import re
import sys
import time
import warnings
from dataclasses import replace

import numpy as np
import pytest

from surpyval.tests.conformance.checks import (
    COUNTING_RULES,
    RULES,
    check_valid,
)
from surpyval.tests.conformance.kept import Kept, kept_searches, token
from surpyval.tests.conformance.registry import (
    ALPHAS,
    BIVARIATE,
    CASE_BY_NAME,
    CASES,
    KNOWN_INCONSISTENCIES,
    NON_STRICT,
    Q_PROBS,
    ROBUST_COVARIANCE,
    WITH_COVARIATES,
    call,
    cases_for,
    refit,
    skip_without_finite_maximum,
)
from surpyval.tests.conformance.registry_bound_methods import also_offered
from surpyval.tests.conformance.routing import ENGINE_OF_KIND, Routed, routing
from surpyval.tests.conformance.shared import (
    UnitResults,
    fresh_fit,
    shared_fit,
)

SIDES = ("two-sided", "lower", "upper")

# Public methods taking a level or bound= that are not swept, and why.
_NEXT_FAILURE = (
    "with arguments that are not the case's times, declared and swept "
    "where the case's fixture has a finite answer (registry_cases.py, "
    "_NEXT_FAILURE), and here left out of the cases whose "
    "fixture's time is infinite (a finite number of failures left); "
    "checked against the bound it inverts, closed forms and the HPP's "
    "exact bounds in recurrent/test_next_failure_bounds.py"
)
_GROWTH_ANSWERS = (
    "with arguments that are not the case's times, declared and swept "
    "where the case's fixture has the answer (registry_cases.py, "
    "_GROWTH_ANSWERS, #1823), and here left out of the cases whose "
    "fixture has none (an intensity that does not fall, no finite number "
    "of faults); checked against closed forms, the bound it inverts and "
    "by coverage in "
    "recurrent/test_growth_answers.py and calibration/"
    "test_coverage_growth_answers.py"
)

NOT_SWEPT = {
    "hazard_ratios": "a Bayesian Cox fit's hazard ratios: exp of each "
    "coefficient's posterior median and of its param_cri (swept), checked "
    "against them in tests/bayes/test_cox_bayes.py",
    "baseline": "a Bayesian Cox fit's posterior of the baseline's "
    "cumulative hazard at its own cuts (a table, not a function of the "
    "case's times): checked against the exact posterior by numerical "
    "integration in tests/bayes/test_cox_bayes.py",
    "cure_cri": "a Bayesian mixture-cure fit's credible interval of the "
    "cured fraction at one covariate row (the posterior's quantiles of "
    "MixtureCureModel.cure_probability, not a function of time); checked "
    "against the draws' own values in tests/bayes/test_mixture_cure_bayes.py",
    "cure_probability_cb": "a cure regression's bounds on the share that "
    "never fails at covariate rows (not a function of time): the bound of "
    "lfp_p or theta there (param_cb with Z, swept) through 1 - lfp_p or "
    "exp(-theta); every kind checked against it, and the likelihood-ratio "
    "one against a profile of the share itself, in "
    "univariate/regression/test_cure_probability_cb.py",
    "doa_cri": "a Bayesian zero-inflated fit's credible interval of the "
    "probability of a failure at time 0 at one covariate row (the "
    "posterior's quantiles of ZeroInflatedModel.doa_probability, not a "
    "function of time); checked against the truth and the range in "
    "tests/bayes/test_distributional_bayes.py",
    "next_failure_cri": "a Bayesian renewal fit's credible interval of "
    "each unit's next-failure survival function (a units-by-times "
    "matrix, from each unit's own history, not a function of the case's "
    "times alone): the posterior's quantiles of RenewalModel."
    "next_failure_sf, checked point by point against the model's own in "
    "tests/bayes/test_renewal_bayes.py",
    "next_failure_sf_cb": "the reliability over a mission from each unit's "
    "age, " + _GROWTH_ANSWERS,
    "next_failure": "the next failure's answers in one call, as plain "
    "data (a dictionary for each unit), whose bounds are those of "
    "next_failure_qf_cb, next_failure_mean_cb and next_failure_sf_cb (or "
    "Jelinski-Moranda's mtbf_cb), checked against them in "
    "recurrent/test_next_failure_bounds.py",
    "next_failure_qf_cb": "a quantile of the time to each unit's next "
    "failure from its age, " + _NEXT_FAILURE,
    "next_failure_mean_cb": "the mean time to each unit's next failure from "
    "its age, " + _NEXT_FAILURE,
    "expected_events_cb": "the events expected in a stretch of time (two "
    "arguments, its ends), " + _GROWTH_ANSWERS,
    "time_to_intensity_cb": "the testing time to a target intensity, "
    + _GROWTH_ANSWERS,
    "time_to_reliability_cb": "the testing time to a target reliability, "
    + _GROWTH_ANSWERS,
    "release_time_cb": "the cheapest release time for given costs (its "
    "arguments are costs, not the case's times), declared and swept where "
    "the case's fixture has a release time (registry_cases.py, #1823), and "
    "here left out of those with none; the delta method against "
    "its closed form and the seeded bootstraps (parametric, and over "
    "the systems) in recurrent/test_release_time.py, and coverage in "
    "calibration/"
    "test_coverage_growth_answers.py",
    "activation_energy": "the life model's parameter's param_cb (swept) "
    "scaled by Boltzmann's constant, refused for a life model that is not "
    "thermally activated; checked in regression/test_accelerated_life.py",
    "plot_life_stress": "draws the bounds of the life at each stress, "
    "mean_cb and quantile_cb's (swept)",
    "concordance": "a validation metric of the model's risk scores on "
    "data, with its own standard error and interval, not a bound on a "
    "function of the model; checked against R's survival and lifelines "
    "in reference/test_concordance_references.py and in "
    "metrics/test_concordance_estimate.py",
    "plot": "draws the bounds of a swept method",
    "plot_partial_effects": "draws the bounds of cb, a swept method (#876)",
    "plot_parameter": "draws the bounds of param_cb(name, Z=...), a swept "
    "method",
    "get_plot_data": "collects the bounds of a swept method for plot",
    "bound_check": "a check of one of the model's bounds (param_cb, cb, "
    "quantile_cb, mean_cb, each swept) by a refit with it held there: "
    "alpha_ci and bound are passed on to that bound, not an interval of its "
    "own; checked in conformance/test_bound_check.py, "
    "univariate/parametric/test_bound_check.py and "
    "univariate/parametric/test_function_bound_check.py",
    "coverage_check": "a simulation of the coverage of one of the model's "
    "bounds (cb, param_cb, quantile_cb, mean_cb, each swept): alpha_ci and "
    "bound are passed on to that bound, not an interval of its own; "
    "checked in univariate/parametric/test_coverage_check.py and, for the "
    "parametric regressions, univariate/regression/test_coverage_check.py",
    "diagnose": "checks of the model's assumptions: alpha_ci is the level "
    "each check's test is judged at, not an interval's; checked in "
    "tests/diagnostics",
    "life_parameter_covariance": "a covariance, not an interval",
    "frailties": "a table of each cluster's predicted frailty with the "
    "interval of its distribution given the cluster's history (not a "
    "confidence bound on a function; checked against the gamma posterior "
    "and by quadrature in recurrent/test_shared_frailty.py)",
    "variance_cb": "a table of the variance components' profile-likelihood "
    "intervals of a mixed-effects Cox model (no point method to sweep; "
    "checked in regression/test_cox_mixed_effects.py)",
    "function_cri": "the credible interval of a function of the model that "
    "the caller gives, on every family's Bayesian fit (checked against "
    "closed forms in tests/bayes/test_shared_layer.py)",
    "summary": "a table of the parameters' Wald intervals (param_cb's for "
    "the baseline; checked in regression/test_summary.py, #484)",
    "trend_test": "a hypothesis test: alpha_ci is the level its trend is "
    "concluded at (#481), not an interval's",
    "infinite_count_test": "a hypothesis test: alpha_ci is the level its "
    "verdict rejects at, and of the parameter's interval printed beside it, "
    "which is param_cb's (swept)",
    "repair_test": "a hypothesis test: alpha_ci is the level its "
    "conclusion about the repair is drawn at, not an interval's",
    "cumulative_coefficients_cb": "intervals on the additive models' "
    "cumulative regression functions (Wald, B +/- z se, or the case "
    "bootstrap), one per time and term, not on a function of time at a "
    "covariate row; checked against timereg's variance and, with its "
    "method= contract (method_contract_problems), in "
    "regression/test_aalen_additive.py and regression/test_cox_aalen.py",
    "compare": "a table of a Bayesian fit's prior, posterior (param_cri, "
    "swept) and maximum-likelihood (param_cb, swept) intervals",
    "cb_tvc": "needs a covariate path; checked against cb along a constant "
    "path, for every bound and on=, in conformance/test_tvc.py (#172)",
    "beta_cb": "intervals on a landmark model's covariate effects at "
    "landmark times (robust Wald, b(s) +/- z se, or the case bootstrap), "
    "not on a function of time; checked, with its method= contract "
    "(method_contract_problems), in univariate/test_landmark.py",
    "table": "the dynamic prediction table: cb's bounds (swept) at each "
    "landmark and covariate profile",
    "rmst": "the restricted mean with rmst_cb's Wald interval (swept) in a "
    "dict, as the non-parametric models' rmst",
    "rmst_diff": "a comparison of two covariate rows' restricted means (a "
    "difference and its test), not a bound on the model's own quantity",
    "likelihood_contour": "a joint confidence region of two parameters, "
    "not an interval; checked against WeibullR's MLEcontour in "
    "parametric/test_likelihood_contour.py",
    "growth": "a table of each cause's trend parameter (param_cb's "
    "interval), its test and the cause's iif_cb / mtbf_cb (swept) at one "
    "time; checked against them in recurrent/test_event_marks.py",
    "coefficients": "a table of each cause's coefficients with their Wald "
    "intervals (param_cb's, of each cause's own model); checked against "
    "them in recurrent/test_cause_specific_proportional_intensity.py",
    "total_cb_tvc": "needs a covariate schedule; checked against "
    "total_cif_cb / total_iif_cb (swept) along a constant schedule, and "
    "against the causes' cb_tvc, in "
    "recurrent/test_cause_specific_proportional_intensity.py",
    "reading": "a sentence quoting param_cb('k')'s interval (swept)",
    "forecast": "a prediction interval of a count (surpyval.forecast), "
    "where alpha_ci is its level, not a confidence bound's; checked in "
    "recurrent/test_event_marks.py",
}
# "confidence" was the recurrent models' level until v0.22; a method
# that took it again would be an unswept uncertainty method.
_LEVEL_NAMES = ("alpha_ci", "confidence")


# ---------------------------------------------------------------------------
# Parametrisation
# ---------------------------------------------------------------------------
def _bound_params(prop, where=None):
    """(case, bound) pairs ``prop`` applies to.

    A known failure of one method is keyed ``"<prop>[<bound name>]"``.
    """
    params = []
    for param in cases_for(prop):
        case = param.values[0]
        for spec in case.bounds:
            if where is not None and not where(case, spec):
                continue
            marks = list(param.marks)
            key = f"{prop}[{spec.name}]"
            reason = case.xfail.get(key)
            if reason:
                # Non-strict where the outcome depends on the build
                strict = key not in NON_STRICT.get(case.name, ())
                marks.append(pytest.mark.xfail(strict=strict, reason=reason))
            if spec.slow:
                marks.append(pytest.mark.slow)
            if spec.nightly:
                # Opt in with --run-calibration (the root conftest).
                marks.append(pytest.mark.calibration)
            params.append(
                pytest.param(
                    case, spec, id=f"{case.name}-{spec.name}", marks=marks
                )
            )
            _UNIT_PROPS.setdefault((case.name, spec.name), set()).add(prop)
            _UNITS_SEEN[(case.name, spec.name)] = (case, spec)
    return params


#: The bound properties each (case, bound) unit is tested for, and the
#: unit's case and bound, as the parametrisations above list them.
_UNIT_PROPS: dict = {}
_UNITS_SEEN: dict = {}


def _functions(case, spec):
    """(function, cause) pairs a "function" bound is swept over."""
    names = spec.on or (spec.point,)
    causes = case.events if spec.per_cause else (None,)
    return [(f, e) for f in names for e in causes]


# ---------------------------------------------------------------------------
# Calling an uncertainty method. The results are shared by the property
# tests of one (case, bound) pair -- one parametrize id, one unit
# (shared.UnitResults): the first test of the unit computes every bound
# its tests read (_unit_plan), in a fixed order, on a fit of the unit's
# own, and the unit's results are kept until its last test has run. The
# root conftest keeps a unit in one --shard part, and in one worker under
# -n ... --dist loadgroup (_shared_unit), so each bound is computed once.
# ---------------------------------------------------------------------------
def _query(case, spec):
    if spec.on or spec.point != "qf":
        return np.asarray(spec.query, float) if spec.query else case.x
    return Q_PROBS


def _level(spec, alpha):
    return {spec.level: alpha}


#: The parameters a kind of bound is refused on alone, where the model's
#: others have it, and those kinds.
_NOT_BY = {
    # (a resample's estimate of a spread is too low: #1602)
    ("DestructiveDegradationModel", "sigma"): ("bootstrap", "bca"),
}


def _parameters(model):
    """(names, estimates, supports) of the parameters ``param_cb`` takes."""
    if type(model).__name__ in (
        "BayesianRegression",
        "BayesianMixtureCure",
        "BayesianZeroInflated",
    ):
        # the posterior medians of the distribution's parameters, then of
        # the coefficients
        names = list(model.parameter_names)
        k = len(model.dist.parameter_names)
        supports = list(model.dist.bounds) + [(None, None)] * (len(names) - k)
        return names, np.asarray(model.params, float), supports
    if type(model).__name__ in (
        "BayesianRecurrence",
        "BayesianProportionalIntensity",
        "BayesianRenewal",
        "BayesianCox",
        "BayesianJelinskiMoranda",
        "BayesianLittlewoodVerrall",
        "BayesianDegradation",
    ):
        # the posterior medians of the process's parameters (then of the
        # coefficients; a Cox fit's coefficients), each in its target's
        # range
        names = list(model.parameter_names)
        supports = [tuple(b) for b in model.target.bounds]
        return names, np.asarray(model.params, float), supports
    if hasattr(model, "_parameter_bounds"):
        names = list(model.parameter_names)
        values = getattr(model, "_mle", None)
        values = model.params if values is None else values
        supports = model._parameter_bounds()
        # An accelerated life model's life parameter is given by its life
        # model, not estimated, and param_cb refuses it (#489).
        keep = [
            k
            for k, n in enumerate(names)
            if n != getattr(model, "life_parameter", None)
        ]
        return (
            [names[k] for k in keep],
            np.asarray(values, float)[keep],
            [supports[k] for k in keep],
        )
    if hasattr(model, "_param_vector"):  # a frailty model
        names = list(model.parameter_names)
        # (no distribution for a Cox baseline)
        dist = [] if model.dist is None else list(model.dist.bounds)
        supports = [
            (
                (0, None)
                if n == "theta"
                else dist[k] if k < len(dist) else (None, None)
            )
            for k, n in enumerate(names)
        ]
        return names, np.asarray(model._param_vector(), float), supports
    if hasattr(model, "_with_estimates"):  # a process model (#666)
        names = list(model.covariance_names)
        k = len(model.parameter_names)
        supports = [(0, None)] * k + [(None, None)] * (len(names) - k)
        return names, model._estimates(), supports
    if type(model).__name__ == "JointModel":
        # the path, spread, noise and survival parameters (#1637)
        names = list(model.parameter_names)
        values = np.asarray(model.params, float)
        return names, values, list(model.parameter_bounds)
    if hasattr(model, "covariance_names") and hasattr(model, "m"):
        # a mixture (#651); a Parametric fit has covariance_names too
        names = list(model.covariance_names)
        values = np.r_[np.ravel(model.params), model.w]
        supports = list(model.dist.bounds) * model.m + [(0, 1)] * model.m
        return names, np.asarray(values, float), supports
    if hasattr(model, "transitions"):
        # a parametric multi-state model: each transition's parameters
        names = list(model.parameter_names)
        supports = [
            b
            for pair in model.transitions.transitions
            for b in model.models[pair].parameter_bounds
        ]
        return names, np.asarray(model.params, float), supports
    if not hasattr(model, "dist"):
        # coefficients (a Fine-Gray or recurrent Cox fit's, a spline's, a
        # destructive test's line), with a spread where the model has one
        names = list(model.parameter_names)
        supports = [(0 if n == "sigma" else None, None) for n in names]
        return names, np.asarray(model.params, float), supports
    names = list(model.dist.parameter_names)
    values = list(model.params)
    supports = list(model.dist.bounds)
    if getattr(model, "lfp", False):  # (not a regression's)
        names.append("lfp_p")
        values.append(model.lfp_p)
        supports.append((0, 1))
    if getattr(model, "zi", False):
        names.append("f0")
        values.append(model.f0)
        supports.append((0, 1))
    return names, np.asarray(values, float), supports


def _raw(case, spec, model, side, alpha, fname=None, event=None, k=None):
    """One call of the method, as a (rows,) or (rows, 2) array; ``k``
    queries the ``k``-th time alone, as a scalar (a () or (2,) result)."""
    with _silenced():
        return _call(case, spec, model, side, alpha, fname, event, k)


@contextlib.contextmanager
def _silenced():
    # The sweeps check values. Warnings, leaked or deliberate, are
    # principle 22's (test_warnings.py): a bound is computed once and
    # cached, so a leak would fail whichever test happened to compute it
    # first, and the xfails here would depend on the order of the tests.
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        yield


def _given(case, model, name):
    """What the case gives every call of a curve or a life: the stratum of
    a stratified model, the covariates of a model that takes them by
    name (a two-clock fit's, whose ``param_cb`` takes none)."""
    given = {
        key: value
        for key, value in case.call_kwargs.items()
        if key in ("stratum", "Z")
    }
    if "Z" in given:
        # (of the class: a test can put its own in the model's place)
        method = getattr(type(model), name)
        if "Z" not in inspect.signature(method).parameters:
            del given["Z"]
    return given


def _call(case, spec, model, side, alpha, fname, event, k):
    kw = dict(spec.kwargs)
    kw.update(_level(spec, alpha))
    if spec.sides:
        kw["bound"] = side
    method = getattr(model, spec.method)
    if spec.kind == "function":
        x = _query(case, spec)
        if spec.on:
            kw["on"] = fname
        kw = {**_given(case, model, spec.method), **kw}
        if case.interface == "bivariate":
            # (a copula regression's covariates)
            kw.update(case.call_kwargs)
        args = [x if k is None else x[k]]
        if case.interface in WITH_COVARIATES:
            if case.z_style != "paired":
                # one covariate vector a call (a joint model's item): the
                # first, for every point and for a single point alike, as
                # the estimate is taken
                args.append(case.Z[0])
            else:
                args.append(case.Z[: x.size] if k is None else case.Z[k])
        if spec.per_cause:
            args.append(event)
        return np.asarray(method(*args, **kw), float)
    if spec.kind == "param":
        names = [
            n
            for n in _parameters(model)[0]
            if str(kw.get("method")).lower()
            not in _NOT_BY.get((type(model).__name__, n), ())
        ]
        if not names:
            # (the independence copula: nothing to bound)
            return np.empty((0, 2) if side == "two-sided" else (0,))
        rows = [np.asarray(method(n, **kw), float) for n in names]
        return np.vstack(rows) if side == "two-sided" else np.hstack(rows)
    if spec.kind == "coef":
        return np.asarray(method(**kw), float)
    rows = []
    kw = {**_given(case, model, spec.method), **kw}
    for args in spec.query:
        out = method(*args, **kw)
        if spec.kind == "rul":
            rows.append(out.rul_interval)
        elif isinstance(out, dict):  # rmst
            rows.append((out["lower"], out["upper"]))
        elif "Z" in spec.kwargs:  # param_cb at one covariate row a call
            rows.append(np.asarray(out, float)[0])
        elif spec.method in _AT_AGES:
            # (one unit's age a call: its row. A software model's one
            # campaign has no ages, and so no row to take)
            out = np.asarray(out, float)
            rows.append(out[0] if out.ndim > (side == "two-sided") else out)
        elif side != "two-sided" and np.size(out) == 1:
            # (one side of a param_cb that keeps its array shape, [value])
            rows.append(np.ravel(np.asarray(out, float))[0])
        else:
            rows.append(out)
    return np.asarray(rows, float)


#: The bounds of the next failure, at each unit's age: one row a unit
_AT_AGES = ("next_failure_sf_cb", "next_failure_qf_cb", "next_failure_mean_cb")


def bounds(
    case, spec, side="two-sided", alpha=0.05, fname=None, event=None, k=None
):
    """The method's bounds at the case's query (``k``: at its ``k``-th
    point alone), from the unit's results (:data:`UNIT_RESULTS`)."""
    return UNIT_RESULTS.get(
        (case.name, spec.name), (side, alpha, fname, event, k)
    )


def _keys_contains(case, spec):
    sides = SIDES if spec.sides else ("two-sided",)
    return [
        (s, a, f, e, None)
        for _, f, e in _sweep(case, spec)
        for a in ALPHAS
        for s in sides
    ]


def _keys_range(case, spec):
    out = []
    for _, f, e in _sweep(case, spec):
        for a in ALPHAS:
            out.append(("two-sided", a, f, e, None))
            if spec.in_range and spec.sides:
                out += [(s, a, f, e, None) for s in ("lower", "upper")]
    return out


def _keys_sides(case, spec):
    return [
        key
        for _, f, e in _sweep(case, spec)
        for a in ALPHAS
        for key in (
            ("two-sided", 2 * a, f, e, None),
            ("lower", a, f, e, None),
            ("upper", a, f, e, None),
        )
    ]


def _keys_band_sides(case, spec):
    return [
        key
        for _, f, e in _sweep(case, spec)
        for a in ALPHAS
        for key in (
            ("two-sided", a, f, e, None),
            ("two-sided", 2 * a, f, e, None),
            ("lower", a, f, e, None),
            ("upper", a, f, e, None),
        )
    ]


def _keys_nested(case, spec):
    return [
        ("two-sided", a, f, e, None)
        for _, f, e in _sweep(case, spec)
        for a in sorted(ALPHAS)
    ]


def _keys_centre(case, spec):
    return [
        key
        for _, f, e in _sweep(case, spec)
        for key in (
            ("two-sided", 1 - 1e-6, f, e, None),
            ("two-sided", 0.05, f, e, None),
        )
    ]


def _keys_transform(case, spec):
    out = []
    for f in ("ff",) if _percentile(spec) else ("ff", "Hf"):
        if f not in spec.on:
            continue
        for a in ALPHAS:
            out.append(("two-sided", a, "sf", None, None))
            out.append(("two-sided", a, f, None, None))
            if spec.sides:
                for side, other in (("lower", "upper"), ("upper", "lower")):
                    out.append((other, a, "sf", None, None))
                    out.append((side, a, f, None, None))
    return out


def _keys_shape(case, spec):
    k = _shape_point(case, spec)
    sides = SIDES if spec.sides else ("two-sided",)
    return [
        key
        for _, f, e in _sweep(case, spec)
        for s in sides
        for key in ((s, 0.05, f, e, None), (s, 0.05, f, e, k))
    ]


def _keys_api(case, spec):
    event = _functions(case, spec)[0][1] if spec.kind == "function" else None
    return [
        key
        for alias, f in (("R", "sf"), ("F", "ff"))
        if f in spec.on
        for s in SIDES
        for key in ((s, 0.05, alias, event, None), (s, 0.05, f, event, None))
    ]


#: The keys ``(side, alpha, function, cause, k)`` of the bounds each
#: property's test reads, in the order it reads them, by property; and
#: so the order in which a unit's results are computed (the properties in
#: the order of this module). A key a test reads that is not here fails
#: it (``UnitResults.get``).
_PLAN = {
    "cb_contains": _keys_contains,
    "cb_range": _keys_range,
    "cb_sides": _keys_sides,
    "cb_band_sides": _keys_band_sides,
    "cb_nested": _keys_nested,
    "cb_centre": _keys_centre,
    "cb_transform": _keys_transform,
    "cb_shape": _keys_shape,
    "cb_api": _keys_api,
}


def _unit_plan(unit):
    case, spec = _UNITS_SEEN[unit]
    props = _UNIT_PROPS[unit]
    return [
        key
        for prop, keys in _PLAN.items()
        if prop in props
        for key in keys(case, spec)
    ]


def _compute(unit, model, key):
    case, spec = _UNITS_SEEN[unit]
    side, alpha, fname, event, k = key
    return _raw(case, spec, model, side, alpha, fname, event, k)


#: The bounds of each unit, computed once (see above).
UNIT_RESULTS = UnitResults(
    _unit_plan, _compute, lambda unit: _UNITS_SEEN[unit][0]
)


#: The bounds of a life at a rate of usage, with what each is of
def estimate(case, spec, fname=None, event=None):
    """The estimate the method's bounds are about, one per row."""
    with _silenced():
        return _estimate(case, spec, fname, event)


#: The method whose value a bound method of the same arguments is about,
#: where its name doesn't say.
_ESTIMATE_OF = {
    "cb_at_usage": "sf_at_usage",
    "quantile_cb_at_usage": "qf_at_usage",
    "mean_cb_at_usage": "mean_at_usage",
    "cb_at_interval": "sf_at_interval",
    "quantile_cb_at_interval": "qf_at_interval",
    "mean_cb_at_interval": "mean_at_interval",
    "interval_effect_cb": "interval_effect",
    "ageing_rate_cb": "ageing_rate",
}


def _estimate(case, spec, fname, event):
    model = shared_fit(case)
    if spec.kind == "function":
        # The estimate interpolated as its bounds are.
        extra = {k: v for k, v in spec.kwargs.items() if k == "interp"}
        c = replace(case, call_kwargs={**case.call_kwargs, **extra})
        x = _query(case, spec)
        Z = None
        if case.interface in WITH_COVARIATES:
            # the covariate rows the bounds are taken at: one a point,
            # or (one covariate vector a call) the first at every point
            Z = (
                case.Z[: x.size]
                if case.z_style == "paired"
                else np.repeat(np.asarray(case.Z)[:1], x.size, axis=0)
            )
        return np.asarray(call(c, model, fname, x, Z, event), float)
    if spec.kind == "param":
        return _parameters(model)[1]
    if spec.kind == "coef":
        if "tau" in spec.kwargs:
            # (a quantile regression's intercept and coefficients at tau)
            return np.asarray(model.coefficients(spec.kwargs["tau"]), float)
        return np.asarray(model.coef, float)
    out = []
    for args in spec.query:
        if spec.kind == "rul":
            out.append(getattr(model, spec.method)(*args, **spec.kwargs).rul)
        elif spec.method == "rmst":
            out.append(model.rmst(*args)["rmst"])
        elif spec.method == "rmtl":
            out.append(model.rmtl(*args)["rmtl"])
        elif spec.method == "rmst_cb":
            # (the point alone: a model with no covariance, the Uniform,
            # has likelihood-ratio bounds but no rmst() interval)
            if len(args) == 1:
                out.append(model.mean(tau=args[0]))
            else:
                out.append(model.rmst(*args)["rmst"])
        elif spec.method == "cs_cb":
            out.append(model.cs(*args))
        elif spec.method in _ESTIMATE_OF:
            name = _ESTIMATE_OF[spec.method]
            kw = _given(case, model, name)
            out.append(getattr(model, name)(*args, **kw))
        elif spec.method == "param_cb" and "Z" in spec.kwargs:
            # (the distribution's parameter at a covariate row)
            (name,) = args
            k = list(model.distribution.parameter_names).index(name)
            out.append(model.parameters_at(spec.kwargs["Z"])[0, k])
        elif spec.method == "param_cb":
            out.append(model.params[model.parameter_names.index(args[0])])
        elif spec.method == "sojourn_cb":
            out.append(model.mean_sojourn(*args))
        elif spec.method in (
            "remaining_faults_cb",
            "current_rate_cb",
            "kendall_tau_cb",
            "spearman_rho_cb",
        ):
            # (at the dependence's covariates, where it follows some; a
            # frailty model's Kendall's tau is a value, not a call)
            at = {k: v for k, v in spec.kwargs.items() if k == "Z_dependence"}
            value = getattr(model, spec.method.removesuffix("_cb"))
            out.append(value(**at) if callable(value) else value)
        elif spec.method == "mtbf_cb":
            out.append(model.mtbf())
        elif spec.method in _AT_AGES:
            # (one unit's age a call: its row; Jelinski-Moranda's mean
            # has no age, and is a number)
            point = getattr(model, spec.method.removesuffix("_cb"))
            out.append(np.ravel(point(*args))[0])
        elif spec.method == "release_time_cb":
            out.append(model.release_time(*args)["time"])
        elif spec.method in (
            "correlation_cb",
            "expected_events_cb",
            "time_to_intensity_cb",
            "time_to_reliability_cb",
        ):
            out.append(getattr(model, spec.method.removesuffix("_cb"))(*args))
        elif spec.method == "mtbf_cri":
            # (a Bayesian fit's instantaneous MTBF, its posterior median:
            # now, at the latest time observed, or at a later time; for
            # one covariate set first where the model has covariates)
            out.append(_bayes_mtbf(model, args))
        elif spec.method in _CREDIBLE:
            out.append(_CREDIBLE[spec.method](model, args))
        else:
            # (a regression's mean_cb is at the covariates of its query)
            out.append(model.mean(*args))
    return np.asarray(out, float)


def _bayes_param(model, args):
    """One cause's (transition's) parameter, by its name: its posterior
    median."""
    event, name = args
    if not hasattr(model, "models"):
        # (one posterior over every transition's parameters)
        s, own, _ = model.target.parts[event]
        return model.params[s.start + own.index(name)]
    fit = model.models[event]
    return fit.params[fit.parameter_names.index(name)]


#: The estimate inside a Bayesian fit's interval of a number, by the
#: interval's name (the software models' time to the next failure is
#: ``quantile_cri``'s; a fleet of degradation paths' is a unit's life).
_CREDIBLE = {
    "param_cri": _bayes_param,
    "remaining_faults_cri": lambda model, args: model.remaining_faults(),
    "current_rate_cri": lambda model, args: model.current_rate(),
    "quantile_cri": lambda model, args: (
        model.next_failure_qf
        if hasattr(model, "next_failure_qf")
        else model.qf
    )(*args),
}


def _bayes_mtbf(model, args):
    if type(model).__name__ == "BayesianProportionalIntensity":
        Z, *at = args
        return float(model.mtbf(at[0] if at else model.end, Z))
    return float(model.mtbf(args[0] if args else model.end))


def value_range(case, spec, fname):
    """(lower, upper) arrays of the valid values, one per row."""
    rows = len(estimate(case, spec, fname, _functions(case, spec)[0][1]))
    if spec.kind == "param":
        supports = _parameters(shared_fit(case))[2]
        lo = [-np.inf if s[0] is None else s[0] for s in supports]
        hi = [np.inf if s[1] is None else s[1] for s in supports]
        return np.asarray(lo, float), np.asarray(hi, float)
    if spec.kind == "function":
        counting = case.interface.startswith("counting")
        lower, upper, _ = (COUNTING_RULES if counting else RULES)[fname]
    elif spec.method in ("kendall_tau_cb", "spearman_rho_cb"):
        lower, upper = -1.0, 1.0
        if not callable(getattr(shared_fit(case), "kendall_tau", None)):
            # (a shared frailty only ever makes a group's lives alike)
            lower = 0.0
    elif spec.kind in ("rul", "summary"):
        lower, upper = 0.0, np.inf
    else:
        lower, upper = -np.inf, np.inf
    return np.full(rows, lower), np.full(rows, upper)


def _sweep(case, spec):
    """(label, function, cause) for each curve the method bounds."""
    if spec.kind != "function":
        return [(spec.kind, None, None)]
    return [
        (f if e is None else f"{f}[{e}]", f, e)
        for f, e in _functions(case, spec)
    ]


def _tol(spec, ref):
    # No tolerance where the reference is infinite (a Kaplan-Meier Hf
    # past a survival of 0, a limited-failure quantile or mean): an
    # infinity compares by equality, where ``ref - tol`` was inf - inf, a
    # RuntimeWarning (#746).
    infinite = np.isinf(ref)
    scale = np.maximum(np.abs(np.where(infinite, 0.0, ref)), 1.0)
    return np.where(infinite, 0.0, spec.rtol * scale + 1e-12)


# ---------------------------------------------------------------------------
# Bounds
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", cases_for("cb_declared"))
def test_every_uncertainty_method_is_swept(case):
    missing = _undeclared(case, shared_fit(case))
    assert not missing, (
        f"{case.name}: uncertainty methods not declared in its bounds "
        f"(registry.py, _bounds): {missing}"
    )


def _undeclared(case, model):
    """The public uncertainty methods of ``model`` (one taking a level or
    ``bound=``) that ``case`` neither declares nor is excused from."""
    declared = {spec.method for spec in case.bounds}
    missing = []
    for name in dir(model):
        if name.startswith("_") or name in NOT_SWEPT or name in declared:
            continue
        if name == "rmst_cb" and not getattr(case, "continuous", True):
            # refused on a discrete distribution, with the sum to use
            continue
        if name == "remaining_faults_cb" and not _finite_faults(model):
            # refused for a process whose failures go on without limit,
            # saying so and what to ask instead
            continue
        if name in ("kendall_tau_cb", "spearman_rho_cb") and np.ndim(
            getattr(model, name.removesuffix("_cb"))()
        ):
            # refused where the measure is a matrix (a vine's, one for
            # each pair), saying to bound a pair's parameter instead
            continue
        if name == "cb" and hasattr(
            getattr(model, "copula", None), "_no_joint_probability"
        ):
            # refused by a vine, which has no joint sf or CDF, saying to
            # estimate them from draws
            continue
        if name == "induced_cb" and _refuses_induced(model):
            # refused for a path not linear in its parameters (no closed
            # form), naming induced_life
            continue
        if name == "band" and _refuses_band(model):
            # refused for a Turnbull estimate of interval- or left-censored
            # rows (no Brownian-bridge limit there, #1682), naming cb
            continue
        if name == "rmtl" and getattr(model, "estimator", "") == "NPMLE":
            # refused for interval-censored rows (the time lost depends on
            # where in each window the mass lies), saying what to use
            continue
        try:
            with warnings.catch_warnings():
                # A deprecated attribute's old name warns when read; it
                # is not a method to sweep.
                warnings.simplefilter("ignore", DeprecationWarning)
                params = inspect.signature(getattr(model, name)).parameters
        except (TypeError, ValueError, AttributeError):
            continue
        if not any(p in params for p in _LEVEL_NAMES + ("bound",)):
            continue
        if _refuses_without_maximum(model, name):
            # refused, whatever its method=, on a fit with no maximum (a
            # Beta4 end run onto an observation, #1862), saying why and
            # what to use: test_beta4_no_maximum.py checks each. (Called
            # only for a bound method: calling every public method with
            # its defaults would run bootstrap() too.)
            continue
        missing.append(name)
    return missing


def _refuses_without_maximum(model, name):
    """Whether the bound method ``name`` refuses as documented on a fit
    with no maximum (#1862): a ValueError that it has no bound of any
    kind, saying why and naming how='MPS'. Called with its own defaults
    and a query at the middle of the data. Or of a Uniform on censored rows,
    which has the estimates alone (#2524)."""
    alone = getattr(model, "_is_solved_uniform", bool)()
    if getattr(model, "maximum", None) != "no finite maximum" and not alone:
        return False
    method = getattr(model, name, None)
    if not callable(method):
        return False
    params = inspect.signature(method).parameters
    middle = float(np.median(np.asarray(model.data["x"], dtype=float)))
    args = {
        "param_cb": ("alpha",),
        "quantile_cb": (0.5,),
        "cs_cb": (0.1, middle),
    }.get(name, (middle,) if params and "x" in params else ())
    try:
        method(*args)
    except ValueError as error:
        message = str(error)
        use = "Use the estimates alone" if alone else "how='MPS'"
        return "has no bound on this fit, of any kind" in message and (
            use in message
        )
    except Exception:  # noqa: BLE001 (not the documented refusal)
        return False
    return False


def _refuses_induced(model):
    """Whether ``induced_cb`` refuses as documented for a path not linear
    in its parameters: a ValueError naming the reason and
    ``induced_life``."""
    path = getattr(model, "path_model", None)
    if getattr(path, "linear_in_parameters", True):
        return False
    try:
        model.induced_cb(1.0)
    except ValueError as error:
        return "linear in its" in str(error) and "induced_life()" in str(error)
    return False


def _refuses_band(model):
    """Whether ``band`` refuses as documented for a Turnbull estimate of
    interval- or left-censored rows (#1682): a ValueError naming the
    reason and ``cb(x)``."""
    if getattr(model, "model", None) != "Turnbull":
        return False
    try:
        model.band()
    except ValueError as error:
        return "n^(1/3)" in str(error) and "cb(x)" in str(error)
    return False


def _finite_faults(model):
    try:
        model.remaining_faults(1.0)
    except ValueError:
        return False
    return True


# ---------------------------------------------------------------------------
# method= on every bound method (#1602, property cb_method): each of
# "wald", "lr", "bootstrap", "exact", "bca" (the BCa bootstrap
# interval, #1630) and "parametric_bootstrap" (#1730) is offered or
# refused by name, by a declaration and
# not by what a call happens to do
# ---------------------------------------------------------------------------
BOUND_METHODS = (
    "wald",
    "lr",
    "bootstrap",
    "exact",
    "bca",
    "parametric_bootstrap",
)

#: Uncertainty methods that take no ``method=``, and why (a name, or a
#: pattern of names).
NO_METHOD = {
    "cri": "a Bayesian fit's credible interval: the quantiles of the "
    "posterior, not a Wald, likelihood-ratio or bootstrap bound, so there "
    "is no kind of bound to choose",
    "*_cri": "a Bayesian fit's credible interval of one quantity "
    "(quantile_cri, mean_cri, param_cri, mtbf_cri, occupancy_cri, ...): "
    "the posterior's quantiles, as cri",
    "predict_rul": "a prediction interval of one unit's remaining life "
    "(the quantiles of its distribution given the unit's readings), not a "
    "confidence bound on a function of the model",
}

#: (model class or case, bound method, kind) whose bounds are those of the
#: default method by design, with the reason: an offered kind otherwise has
#: to give bounds that differ from the default's (a method that ignored
#: ``method=`` would return them).
SAME_AS_DEFAULT: dict[tuple[str, str, str], str] = {
    (case, "param_cb", "exact"): "the default of a probability from counts "
    "is the exact (Clopper-Pearson) interval"
    for case in ("Bernoulli", "Binomial", "FixedEventProbability")
}


def _no_method(name):
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in NO_METHOD)


@pytest.mark.parametrize("case", cases_for("cb_method"))
def test_cb_method_every_bound_method_takes_method(case):
    # Every bound the case declares and every method the sweep above
    # would count, but the exemptions of NO_METHOD.
    model = shared_fit(case)
    names = {spec.method for spec in case.bounds}
    names.update(_undeclared(case, model))
    missing = [
        name
        for name in sorted(names)
        if not _no_method(name)
        and "method" not in inspect.signature(getattr(model, name)).parameters
    ]
    assert not missing, (
        f"{case.name}: bound methods that take no method= (give each "
        "method=, checked by surpyval.utils.validation.check_bound_method, "
        f"or list it in NO_METHOD with the reason): {missing}"
    )


#: (model class or case, bound method, kind) a refusal of another kind says
#: to use, and the probe's call of it is refused, with why that stands.
NOT_FOLLOWED = {
    ("NonParametric", "mean_cb", "bootstrap"): "it needs a tau inside the "
    "data, which its own refusal asks for",
    **{
        ("Uniform", name, "exact"): "the Wald refusal, one text for every "
        "bound, says which bounds have it: not this one"
        for name in ("cs_cb", "mrl_cb", "rmst_cb")
    },
}


#: The seconds one probe call made for real may run: a bootstrap (its
#: draws are made: ``routing.py``), a call of a bound with an engine of
#: its own (:data:`OWN_ENGINES`), the real call of an offered kind not
#: swept, the alternative a refusal names, and the real calls that
#: compare a kind with the default where the routing cannot
#: (``_same_as_default_real``). A likelihood-ratio probe stops where it
#: reaches the search, and needs no limit. A refusal is a
#: check, so it comes at once: a refusal still running at the limit
#: fails. A kind declared as offered may be a search or a bootstrap that
#: takes longer, and is then left there (its results are the sweeps', on
#: the cases that sweep it). Where the platform has no alarm a call runs
#: to its end.
_PROBE_SECONDS = 20


class _StillComputing(BaseException):
    # (not an Exception: a search that catches a failed step and goes on
    # must not catch this)
    pass


class _time_limit:
    """Stop the block with :class:`_StillComputing` once it has run
    ``seconds`` (a SIGALRM timer; ``0`` sets none). Where the platform has
    no alarm, or off the main thread, the block runs to its end.

    The alarm stops the call at whatever line it has reached, which may
    be half way through a ``with`` block's ``__enter__`` or ``__exit__``
    (the package's warning blocks', numpy's errstate's,
    catch_warnings'): what the call had changed is put back as it was
    here, or a collecting block left open took every warning the worker
    raised afterwards, and later tests' ``pytest.warns`` saw none (the
    0.33 release run's part 7 on Python 3.12, whose coverage made more
    probes reach the limit).

    The limit's own edges are safe from its alarm: one that comes once
    the block has finished (in ``__exit__``, before the timer is
    cancelled) is too late and does nothing, so a call that finished
    is never reported as still running; one that comes in ``__enter__``,
    just after the timer is set, stops the block before it starts and
    puts everything back first. (Python runs a signal's handler between
    two bytecodes of whatever frame is running, so the handler, not the
    code around it, has to tell where it landed.)
    """

    def __init__(self, seconds):
        self._seconds = seconds
        self._signal = None
        self._armed = False
        self._fired = False

    def _stop(self, signum, frame):
        if not self._armed or (
            frame is not None and frame.f_code is _time_limit.__exit__.__code__
        ):
            # too late: the block has finished
            return
        self._armed = False
        self._fired = True
        raise _StillComputing()

    def __enter__(self):
        import signal
        import threading

        if (
            not hasattr(signal, "SIGALRM")
            or threading.current_thread() is not threading.main_thread()
        ):
            return None
        from surpyval.utils.warnings import _open_blocks

        self._signal = signal
        self._blocks = _open_blocks()
        self._errors = np.geterr()
        self._shown = (
            warnings.filters,
            warnings.showwarning,
            warnings._showwarnmsg_impl,
        )
        self._before = signal.signal(signal.SIGALRM, self._stop)
        self._armed = True
        try:
            signal.setitimer(signal.ITIMER_REAL, self._seconds)
        except BaseException:
            # the alarm came before the block began
            self._end()
            raise
        return None

    def __exit__(self, exc_type, exc, tb):
        self._armed = False
        if self._signal is not None:
            self._end()
        return False

    def _end(self):
        from surpyval.utils.warnings import _restore_open_blocks

        signal = self._signal
        self._armed = False
        signal.setitimer(signal.ITIMER_REAL, 0)
        # (``signal.signal`` first runs a handler still pending, which
        # now does nothing)
        before = self._before
        signal.signal(
            signal.SIGALRM, signal.SIG_DFL if before is None else before
        )
        self._signal = None
        if self._fired:
            _restore_open_blocks(self._blocks)
            np.seterr(**self._errors)
            (
                warnings.filters,
                warnings.showwarning,
                warnings._showwarnmsg_impl,
            ) = self._shown
            warnings._filters_mutated()


def _refusal_problem(message, how):
    """What a refusal of ``method=how`` leaves out, or ``None``: it names
    the argument (``method=`` or ``'method'``), says why the bound is not
    there (a sentence besides the list of values ``check_option`` gives
    and besides the fix), and names what to use instead ("Use ...", or
    another ``method='...'``)."""
    if not re.search(r"(?<![\w-])method=|'method'", message):
        return "does not name the argument method="
    rest = re.sub(
        r"^'method' must be .*?; got [^.]*?(\.\s+|$)", "", message, count=1
    )
    reasons = [
        part
        for part in re.split(r"(?<=[.;])\s+", rest)
        if part and not part.startswith(("Use ", "Case does not matter"))
    ]
    if not reasons:
        return "does not say why this kind of bound is not available"
    others = set(re.findall(r"method='([\w-]+)'", message)) - {how}
    if not others and not re.search(r"\b[Uu]se\b", message):
        return "does not name what to use instead"
    return None


def _named_methods(message, how):
    """Each ``method='...'`` a refusal says to use (those after "Use"),
    once, in the order named."""
    use = re.search(r"\b[Uu]se\b(.*)", message, re.DOTALL)
    if not use:
        return []
    named = re.findall(r"method='([\w-]+)'", use.group(1))
    return [m for m in dict.fromkeys(named) if m != how]


def _named_functions(message):
    """The methods a refusal says to use, where it names any by a call:
    ``bootstrap_cb(x)``, ``cb(x)``."""
    use = re.search(r"\b[Uu]se\b(.*)", message, re.DOTALL)
    if not use:
        return []
    # (a call that carries method= is the method='...' followed above)
    return [
        name
        for name, args in re.findall(r"\b([a-z_]\w*)\(([^)]*)\)", use.group(1))
        if "method=" not in args
    ]


def _refusal_problems(message, how, call, other, answered=None):
    """What is wrong with the refusal ``message`` of ``method=how``: what
    it leaves out, or a ``method='...'`` or a method it says to use that
    does not itself answer. ``answered`` keeps those that did, so that a
    fix several refusals name is followed once."""
    answered = set() if answered is None else answered
    lack = _refusal_problem(message, how)
    if lack:
        return [f"the refusal of method={how!r} {lack}: {message}"]
    follow = [
        (f"method={named!r}", call, named)
        for named in _named_methods(message, how)
    ]
    if other is not None:
        follow += [
            (f"{function}(...)", other, function)
            for function in _named_functions(message)
        ]
    problems = []
    for what, do, arg in follow:
        if what in answered:
            continue
        answered.add(what)
        try:
            do(arg)
        except (_StillComputing, Routed):
            # (running at the limit, or reaching its engine: it answers)
            pass
        except Exception as error:
            problems.append(
                f"the refusal of method={how!r} says to use {what}, which "
                f"raises {type(error).__name__}: {error}"
            )
    return problems


def method_contract_problems(
    call,
    swept,
    offered,
    same=(),
    other=None,
    own=(),
    real=None,
    reached=None,
    renamed=None,
    default_kind="wald",
    answered=(),
    cut=None,
):
    """What is wrong with a bound method's ``method=``, as a list of
    sentences (empty when it keeps the rule).

    ``call(method)`` calls the bound method with that ``method`` (with
    none for ``None``, the default) inside :func:`routing.routing`: it
    returns the bounds the call computes in place (a Wald or exact bound,
    or one with an engine of its own), raises what it raises, raises
    :class:`~routing.Routed` where it reaches an engine, or
    :class:`_StillComputing` at the time limit (a bound in ``own``).
    ``swept`` are the kinds the registry sweeps (their values checked by
    the sweeps; here, that each reaches its engine), ``offered`` the kinds
    it declares as offered besides, and ``same`` those of them whose
    bounds are the default's by design. Each other kind must be refused
    by name, and so must an unknown value. A kind computed by an engine
    (:data:`~routing.ENGINE_OF_KIND`) must reach that engine, unless it is
    in ``own`` (an engine of the bound's own, :data:`OWN_ENGINES`): one
    that returns bounds without reaching it has run another kind.
    ``other(name)`` calls another method of the model that a refusal
    names (``bootstrap_cb(x)``): it must be there, and answer.
    ``real(method)`` calls the bound method outside the routing, under the
    time limit: an offered kind stopped at its engine is called for real
    once (what follows the engine -- its last steps, their errors -- is
    checked by no sweep where the kind is not swept), and where an
    offered kind and the default reach the same engine with the same
    arguments, their bounds are compared from real calls.
    ``reached(kind)`` gives the engines the last call of ``kind`` reached
    without being stopped there (the bootstrap's draws, which a probe
    makes): that call's own, so that a kind falling back is not hidden by
    another kind of the same engine called before it. Without it (a test
    outside the probes, whose ``call`` computes every bound for real),
    each call is made inside ``routing(stop=False)``, which stops nothing
    and records every engine reached, and those engines are read.
    ``renamed`` maps a kind the method reads as another, until a rename
    is finished (a deprecated alias), to the kind it is read as: it must
    reach that kind's engine. ``default_kind`` is the kind ``call(None)``
    gives: a swept kind computed in place (Wald, exact), which reaches no
    engine to tell it by, must give other bounds than the default's.
    ``answered`` are the fixes a refusal may name that are not followed
    (``"method='bootstrap'"``).
    ``cut`` takes the offered kinds a call of which was stopped at the time
    limit: nothing is wrong with them, and nothing shows that they work.
    """
    call, reached = _observed(call) if reached is None else (call, reached)
    engine_of = _engines(renamed)
    problems = []
    default = None
    answered = set(answered)
    cut = [] if cut is None else cut
    for how in BOUND_METHODS:
        in_place = engine_of.get(how) is None
        if how in swept:
            if engine_of.get(how) and how not in own:
                problems += _engine_problems(call, how, reached, engine_of)
            elif in_place and how != default_kind:
                problems += _in_place_problems(call, how, how in same)
            continue
        try:
            result = call(how)
        except Routed as routed:
            if how in offered and how not in same and default is None:
                default = _default_outcome(call)
            problems += _offered_route_problems(
                how, routed, offered, same, default, real, engine_of, cut
            )
            continue
        except _StillComputing:
            if how in offered:
                cut.append(how)
            else:
                problems.append(
                    f"method={how!r} is neither swept nor declared as "
                    "offered, and was not refused at once (still running "
                    f"after {_PROBE_SECONDS} s)"
                )
            continue
        except ValueError as refusal:
            if how in offered:
                problems.append(
                    f"method={how!r} is declared as offered "
                    f"(registry_bound_methods.py) and is refused: {refusal}"
                )
            else:
                problems += _refusal_problems(
                    str(refusal), how, call, other, answered
                )
            continue
        except Exception as error:
            problems.append(
                f"method={how!r} raised {type(error).__name__} (a bound is "
                f"given, or refused with a ValueError): {error}"
            )
            continue
        if how not in offered:
            problems.append(
                f"method={how!r} returned bounds, and is neither swept nor "
                "declared as offered (registry_bound_methods.py): a method "
                "that ignores method= does this. Refuse it with "
                "check_bound_method, or declare it"
            )
            continue
        if engine_of.get(how) and how not in own and _informative(result):
            wrong = _reached_problems(how, reached, engine_of)
            if wrong:
                problems += wrong
                continue
        if how in same:
            continue
        if default is None:
            default = _default_outcome(call)
        if (
            default is not None
            and default[0] == "bounds"
            and _same_informative_bounds(result, default[1])
        ):
            problems.append(
                f"method={how!r} returned exactly the default method's "
                "bounds: is method= ignored? (SAME_AS_DEFAULT lists the "
                "kinds that equal the default by design)"
            )
    # A value that is no kind of bound is refused, listing what is.
    try:
        call("no-such-method")
    except Routed as routed:
        problems.append(
            f"method='no-such-method' reached the {routed.engine} engine: "
            "method= is ignored"
        )
    except _StillComputing:
        problems.append("method='no-such-method' was not refused at once")
    except ValueError as refusal:
        message = str(refusal)
        missing = [
            kind
            for kind in BOUND_METHODS
            if (kind in swept or kind in offered)
            and f"'{kind}'" not in message
        ]
        if "method" not in message or missing:
            problems.append(
                "the refusal of method='no-such-method' does not list the "
                f"values method takes (missing {missing}): {message}"
            )
    except Exception as error:
        problems.append(
            f"method='no-such-method' raised {type(error).__name__} (it "
            f"must be a ValueError listing the values): {error}"
        )
    else:
        problems.append(
            "method='no-such-method' returned bounds: method= is ignored"
        )
    return problems


def _engines(renamed):
    """The engine of each kind, a renamed kind's that of the kind it is
    read as (``method_contract_problems``' ``renamed``)."""
    engine_of = dict(ENGINE_OF_KIND)
    for alias, kind in (renamed or {}).items():
        engine_of[alias] = ENGINE_OF_KIND.get(kind)
    return engine_of


def _observed(call):
    """``call``, made inside ``routing(stop=False)``, and a function giving
    the engines the last call of a kind reached (its own call's: see
    ``_Probe.reached``)."""
    engines: dict = {}

    def observed(how):
        with routing(stop=False) as reached:
            try:
                return call(how)
            finally:
                engines[how] = {engine for engine, _ in reached}

    return observed, lambda how: set(engines.get(how, ()))


def _offered_route_problems(
    how,
    routed,
    offered,
    same,
    default,
    real,
    engine_of=ENGINE_OF_KIND,
    cut=None,
):
    """What is wrong with ``method=how`` (neither swept nor refused)
    having reached ``routed``'s engine."""
    if how not in offered:
        return [
            f"method={how!r} reached the {routed.engine} engine, and is "
            "neither swept nor declared as offered "
            "(registry_bound_methods.py): a method that ignores method= "
            "does this. Refuse it with check_bound_method, or declare it"
        ]
    wrong = _routed_problems(how, routed, engine_of)
    if wrong:
        return wrong
    # What follows the engine is run once for real: no sweep checks it
    # where the kind is not swept.
    problems = _real_problems(real, how, cut)
    if problems or how in same:
        return problems
    if default == ("routed", routed.engine, routed.detail):
        # (the same engine with the same arguments: the bounds decide, as
        # they did before the routing)
        return _same_as_default_real(real, how)
    return []


def _real_problems(real, how, cut=None):
    """What a real call of the offered ``method=how`` raises, under the
    time limit (one still running at the limit is left there, and
    ``how`` added to ``cut``)."""
    if real is None:
        return []
    try:
        real(how)
    except _StillComputing:
        if cut is not None:
            cut.append(how)
        return []
    except ValueError as refusal:
        return [
            f"method={how!r} is declared as offered "
            f"(registry_bound_methods.py) and is refused: {refusal}"
        ]
    except Exception as error:
        return [
            f"method={how!r} raised {type(error).__name__} (a bound is "
            f"given, or refused with a ValueError): {error}"
        ]
    return []


def _fell_back(how, want):
    return (
        f"method={how!r} returned bounds without reaching the "
        f"{want} engine: it ran another kind of bound (a "
        "method that compares method= before reading it, or falls back "
        "to its default, does this; OWN_ENGINES lists the bounds with an "
        "engine of their own)"
    )


def _routed_problems(how, routed, engine_of=ENGINE_OF_KIND):
    """What is wrong with ``method=how`` having reached ``routed``'s
    engine: it must be the engine of that kind."""
    want = engine_of.get(how)
    if routed.engine == want:
        return []
    where = (
        f"the {want} engine" if want else "no engine (it is computed in place)"
    )
    return [
        f"method={how!r} reached the {routed.engine} engine "
        f"({routed.detail}); a {how!r} bound reaches {where}"
    ]


def _reached_problems(how, reached, engine_of=ENGINE_OF_KIND):
    """What is wrong with ``method=how`` having returned bounds that say
    which kind computed them: it must have reached its engine on the way
    (the bootstrap's draws, which a probe makes)."""
    got = reached(how) if reached is not None else set()
    want = engine_of[how]
    if want in got:
        return []
    if got:
        return [
            f"method={how!r} reached the {', '.join(sorted(got))} engine; a "
            f"{how!r} bound reaches the {want} engine"
        ]
    return [_fell_back(how, want)]


def _engine_problems(call, how, reached=None, engine_of=ENGINE_OF_KIND):
    """A swept kind ``how`` computed by an engine: that it reaches it.
    (Its values, and any refusal, are the sweeps'.)"""
    try:
        result = call(how)
    except Routed as routed:
        return _routed_problems(how, routed, engine_of)
    except (_StillComputing, Exception):
        return []
    if not _informative(result):
        return []
    return _reached_problems(how, reached, engine_of)


def _in_place_problems(call, how, same=False):
    """A swept kind ``how`` computed in place (Wald, exact): that it is
    not the default under another name, or, where it is the default's by
    design (``same``), that it is."""
    result, default = _default_outcome(call, how), _default_outcome(call)
    if (
        result is None
        or default is None
        or "routed"
        in (
            result[0],
            default[0],
        )
    ):
        return []
    alike = _same_informative_bounds(result[1], default[1])
    if same and not alike:
        return [
            f"method={how!r} gave {result[1].tolist()} and the default "
            f"{default[1].tolist()}: SAME_AS_DEFAULT says they are equal"
        ]
    if same or not alike:
        return []
    return [
        f"method={how!r} returned exactly the default method's bounds: is "
        "method= ignored? (SAME_AS_DEFAULT lists the kinds that equal the "
        "default by design)"
    ]


def _default_outcome(call, how=None):
    """The default's (``method=None``; or ``method=how``'s) outcome:
    ("bounds", array), ("routed", engine, detail), or ``None`` where it
    gives neither."""
    try:
        return ("bounds", call(how))
    except Routed as routed:
        return ("routed", routed.engine, routed.detail)
    except (_StillComputing, Exception):
        return None


def _same_as_default_real(real, how):
    """``how`` against the default from real calls (under the time
    limit), where the routing cannot tell them apart."""
    if real is None:
        return []
    try:
        result, default = real(how), real(None)
    except (_StillComputing, Exception):
        return []
    if _same_informative_bounds(result, default):
        return [
            f"method={how!r} returned exactly the default method's "
            "bounds: is method= ignored? (SAME_AS_DEFAULT lists the "
            "kinds that equal the default by design)"
        ]
    return []


def _informative(result):
    """Whether bounds say which kind computed them: some finite interval
    with a width. An infinite mean's bounds, or a survival of exactly 1
    before any failure, are the same by every method, and a bound method
    returns them before it reaches any engine."""
    result = np.asarray(result, float)
    finite = np.isfinite(result)
    if not finite.any():
        return False
    if result.ndim and result.shape[-1] == 2:
        both = finite.all(axis=-1)
        return bool(np.any(both & (result[..., 0] != result[..., 1])))
    return True


def _same_informative_bounds(result, default):
    """Whether two methods' bounds are exactly equal where equality says
    something: finite bounds of an interval with some width. An infinite
    mean's bounds, a survival of exactly 1 before any failure or a
    discrete quantile are the same by every method."""
    result, default = np.asarray(result, float), np.asarray(default, float)
    if result.shape != default.shape or not result.size:
        return False
    if not (np.isfinite(result).all() and np.isfinite(default).all()):
        return False
    if result.shape[-1] != 2 or np.all(default[..., 0] == default[..., 1]):
        return False
    if np.all(np.mod(default, 1) == 0):
        # (whole numbers: a discrete distribution's quantiles)
        return False
    return bool(np.array_equal(result, default))


def _method_probe_params():
    """(case, bound method) pairs: each method a case declares that takes
    ``method=``, slow where every sweep of it is."""
    params = []
    for param in cases_for("cb_method"):
        case = param.values[0]
        by_method: dict = {}
        for spec in case.bounds:
            by_method.setdefault(spec.method, []).append(spec)
        for name, specs in by_method.items():
            if _no_method(name):
                continue
            # (a known failure keyed "cb_method" is of a signature:
            # test_cb_method_every_bound_method_takes_method's)
            slow = case.is_slow("cb_method") or all(s.slow for s in specs)
            marks = [pytest.mark.slow] if slow else []
            params.append(
                pytest.param(case, name, id=f"{case.name}-{name}", marks=marks)
            )
    return params


def _probe_spec(spec, how, params):
    """``spec`` asking for ``method=how`` (the default for ``None``): a
    bootstrap small and seeded."""
    kwargs = {
        k: v
        for k, v in spec.kwargs.items()
        if k not in ("method", "n_boot", "random_state")
    }
    if how is not None:
        kwargs["method"] = how
    # (the bootstrap's arguments for a bootstrap alone: a Wald bound may
    # refuse them)
    resampled = how in ("bootstrap", "bca", "parametric_bootstrap") or (
        how is None and "n_boot" in spec.kwargs
    )
    if resampled and "n_boot" in params:
        kwargs["n_boot"] = 5
    if resampled and "random_state" in params:
        kwargs["random_state"] = 0
    return replace(spec, kwargs=kwargs)


#: (model class, bound method, kind) whose bounds of a kind computed by an
#: engine (``routing.ENGINE_OF_KIND``) come from an engine of the bound's
#: own, which :func:`routing.routing` does not stop, with the reason. Their
#: probes call the bound for real, stopped at the time limit
#: (:data:`_PROBE_SECONDS`), as every probe did before the routing. A
#: kind ``"*"``: every call of the bound method is made for real (it
#: reaches an engine's entry point whatever kind it computes, so the
#: routing cannot tell its kinds apart).
#: A key's first entry is the model class, or the case's name where the
#: class's other cases route as usual.
_EMPIRICAL_LIKELIHOOD = (
    "the non-parametric estimate's likelihood-ratio bound is the empirical "
    "likelihood's (Thomas and Grunkemeier; its own root search in "
    "univariate/nonparametric), not the parametric engine's"
)
_COUNTS = (
    "the probability of a Bernoulli, Binomial or FixedEventProbability "
    "fit is bounded from its event and trial counts (the distribution's "
    "_probability_cb, a closed-form search of its own)"
)
OWN_ENGINES: dict[tuple[str, str, str], str] = {
    ("DiscreteTimeRegressionModel", "cb", "*"): "computes the chi-squared "
    "critical value (critical_value) for every method, the Wald and the "
    "bootstrap bound's too, so reaching it does not say the bound is the "
    "likelihood-ratio one",
    **{
        ("NonParametric", name, "lr"): _EMPIRICAL_LIKELIHOOD
        for name in ("cb", "quantile_cb", "median_cb", "mean_cb", "rmst")
    },
    **{
        (case, "param_cb", "lr"): _COUNTS
        for case in ("Bernoulli", "Binomial", "FixedEventProbability")
    },
}


#: The engines a computed kind's call reaches and is not stopped at.
_DRAWING_ENGINES = {"bootstrap", "parametric_bootstrap"}


def _kind_of(how, default):
    """The kind ``how`` asks for (``None`` the default), as every bound
    method reads it, or ``None`` for a value that is no kind."""
    from surpyval.utils.validation import canonical_bound_method

    if how is None:
        return default
    kind = canonical_bound_method(how, BOUND_METHODS)
    return kind if kind in BOUND_METHODS else None


class _Probe:
    """Calls of one bound method of one case, as the probes make them: at
    its first declared bound, at the first query point, two-sided at
    0.05, a bootstrap small and seeded (:func:`_probe_spec`).

    A call is made inside :func:`routing.routing` (it stops where it
    reaches an engine), but for a kind in :data:`OWN_ENGINES`, made for
    real and stopped at the time limit."""

    def __init__(self, case, name):
        self.case = case
        self.name = name
        # (a fit of the probes' own: a bound may keep its bootstrap's
        # refits on the model, and a later call reads them instead of
        # drawing, so a fit another test used could hide a draw. One fit
        # for the unit's three probe tests, which run one after another
        # in a worker under --dist loadgroup, so they share the refits a
        # bound keeps, as on the shared fit before.)
        self.model, self.engines, self.kept, self.cut = _probe_fit(case, name)
        # (a test that has put something in a bootstrap's way asks it anew)
        self.anew = False
        self.params = inspect.signature(getattr(self.model, name)).parameters
        self.specs = [spec for spec in case.bounds if spec.method == name]
        self.base = self.specs[0]
        base = self.base
        self.fname = (base.on or (base.point,))[0]
        self.event = case.events[0] if base.per_cause else None
        self.side, self.alpha = "two-sided", 0.05
        # (a function at one query point alone: one search)
        self.k = self._point() if base.kind == "function" else None
        self.cls = case.model_class.rsplit(".", 1)[-1]
        # (None is "wald", the plain parametric models' default)
        self.default = (
            self.params["method"].default if "method" in self.params else None
        ) or "wald"
        # (a "*" entry: every call of the method is made for real)
        owners = (self.cls, case.name)
        self.unrouted = any((o, name, "*") in OWN_ENGINES for o in owners)
        self.own = {
            kind
            for kind in BOUND_METHODS
            if self.unrouted
            or any((o, name, kind) in OWN_ENGINES for o in owners)
        }

    def _point(self):
        """The first query point whose estimate is not at an end of its
        range: before the first event a survival is 1 and an incidence 0,
        and the bounds are the same by every method and at every level."""
        case, name = self.case, self.fname
        x = _query(case, self.base)
        Z = None
        if case.interface in WITH_COVARIATES:
            Z = np.repeat(np.asarray(case.Z)[:1], x.size, axis=0)
        with _silenced():
            value = call(case, self.model, name, x, Z, self.event)
        value = np.asarray(value, float)
        ends = (0.0, 1.0) if name in ("sf", "ff", "cif") else (0.0,)
        inside = np.isfinite(value) & ~np.isin(value, ends)
        return int(np.argmax(inside))

    def spec(self, how):
        spec = _probe_spec(self.base, how, self.params)
        if str(how).lower() == "bootstrap" and how != "bootstrap":
            # (the bootstrap's small seeded arguments, as for "bootstrap")
            boot = _probe_spec(self.base, "bootstrap", self.params)
            spec = replace(boot, kwargs={**boot.kwargs, "method": how})
        return spec

    def run(self, spec):
        return _raw(
            self.case,
            spec,
            self.model,
            self.side,
            self.alpha,
            self.fname,
            self.event,
            self.k,
        )

    def call(self, how, spec=None):
        spec = self.spec(how) if spec is None else spec
        kind = _kind_of(how, self.default)
        if self.unrouted or kind in self.own:
            with _time_limit(_PROBE_SECONDS):
                return self.run(spec)
        # A bootstrap still running at the limit draws the same refits from
        # the same seed when it is asked the same again, and is waited out
        # once. (Not a search: it goes on from what the model kept of it, and
        # some that one test left are finished by the next.)
        # (the call's arguments too: ``None`` is asked with the default's
        # refits, and with a few of them)
        resampled = ENGINE_OF_KIND.get(kind) in _DRAWING_ENGINES
        question = (how, self.side, self.alpha, self.model, spec.kwargs)
        asked = token(question, self.kept.held) if resampled else None
        if resampled and asked in self.cut and not self.anew:
            raise _StillComputing()
        # Every call under the limit, as on dev: a bootstrap is computed
        # (five refits), a bound computed in place (Wald, exact, ...) runs
        # to its end, and a spelling of either that is still running at
        # the limit, where the kind itself was quick, ran something else
        # (spelling_problems); a likelihood-ratio call stops at its engine.
        with routing() as reached:
            self.last = reached
            try:
                with _time_limit(_PROBE_SECONDS):
                    return self.run(spec)
            except _StillComputing:
                if resampled:
                    self.cut.add(asked)
                raise
            finally:
                self.engines[kind] = {engine for engine, _ in reached}

    def at(self, how, side, alpha):
        """:meth:`call` on another side and at another level."""
        self.side, self.alpha = side, alpha
        try:
            return self.call(how)
        finally:
            self.side, self.alpha = "two-sided", 0.05

    def reached(self, how):
        """The engines the last call of the kind ``how`` reached and was
        not stopped at (the bootstrap's draws): that call's own, so a kind
        that falls back is not hidden by an earlier kind of the same
        engine. Where it reached no bootstrap engine, the kind is called
        again on a fit of its own: a bound may keep its refits on the
        model, and a later kind read them instead of drawing (the BCa
        interval after the percentile one)."""
        got = set(self.engines.get(how, ()))
        if got & _DRAWING_ENGINES:
            return got
        model = self.model
        self.model = fresh_fit(self.case)
        try:
            self.call(how)
        except (Routed, _StillComputing, Exception):
            pass
        finally:
            self.model = model
        return set(self.engines.get(how, ()))

    def real(self, how):
        """The call outside the routing, under the time limit: all of the
        bound method, but that a search asked again what it was asked
        before, under another name, gives the answer it gave
        (``kept.kept_searches``)."""
        return self.searched(self.spec(how))

    def real_again(self, how):
        """:meth:`real`, with every search made anew, and compared with what
        it gave before (``Kept.differed``)."""
        return self.searched(self.spec(how), again=True)

    def searched(self, spec, again=False):
        """:meth:`real` for a ``spec`` made elsewhere."""
        # (the limit inside: its alarm must not come while the block puts
        # the searches back)
        with kept_searches(self.kept, again), _time_limit(_PROBE_SECONDS):
            return self.run(spec)

    def other(self, function):
        # Another method a refusal names: there (an AttributeError
        # otherwise), and answering at the same query where it takes one.
        method = getattr(self.model, function)
        taken = inspect.signature(method).parameters
        kwargs = {}
        if "n_boot" in taken:
            kwargs["n_boot"] = 5
        if "random_state" in taken:
            kwargs["random_state"] = 0
        if self.base.kind != "function":
            return None
        args = [_query(self.case, self.base)[0]]
        if self.case.interface in WITH_COVARIATES:
            args.append(self.case.Z[0])
        # (for real, as the user would follow it: an alternative that
        # fails inside its engine fails the refusal that names it)
        with _time_limit(_PROBE_SECONDS), _silenced():
            return method(*args, **kwargs)

    def swept(self):
        return {spec.kwargs.get("method", self.default) for spec in self.specs}


_PROBE_FIT: dict = {}


def _probe_fit(case, name):
    """The unit's fit for its probes, the engines each kind's last call
    reached, the answers of its searches and the calls stopped at the time
    limit: kept for the last unit only."""
    key = (case.name, name)
    if key not in _PROBE_FIT:
        _PROBE_FIT.clear()
        _PROBE_FIT[key] = (fresh_fit(case), {}, Kept(), set())
    return _PROBE_FIT[key]


def _probe(case, name):
    """The :class:`_Probe` of ``case``'s bound method ``name``, or a skip
    where it has nothing to probe."""
    probe = _Probe(case, name)
    if "method" not in probe.params:
        pytest.skip(
            "takes no method=: test_cb_method_every_bound_method_takes_method"
        )
    if probe.base.kind == "param" and not _parameters(probe.model)[0]:
        pytest.skip("no parameter to bound (the independence copula)")
    return probe


class CutAtTheLimit(UserWarning):
    """A probe's call of an offered kind was still running at the time
    limit (``_PROBE_SECONDS``) and left there: the probe passes, and says
    nothing of what the call gives or raises after that."""


@pytest.mark.parametrize("case, name", _method_probe_params())
def test_cb_method_each_kind_is_offered_or_refused_by_name(case, name):
    probe = _probe(case, name)
    same = {
        how
        for how in BOUND_METHODS
        if {(probe.cls, name, how), (case.name, name, how)}
        & SAME_AS_DEFAULT.keys()
    }
    cut: list = []
    problems = method_contract_problems(
        probe.call,
        probe.swept(),
        also_offered(case, name),
        same,
        probe.other,
        own=probe.own,
        real=probe.real,
        reached=probe.reached,
        default_kind=probe.default,
        answered={
            f"method={kind!r}"
            for owner, bound, kind in NOT_FOLLOWED
            if bound == name and owner in (probe.cls, case.name)
        },
        cut=cut,
    )
    assert not problems, f"{case.name}: {name}: " + "; ".join(problems)
    if cut:
        warnings.warn(
            f"{case.name}.{name}: method={', '.join(map(repr, cut))} still "
            f"running after {_PROBE_SECONDS} s and left there: not shown to "
            "work here",
            CutAtTheLimit,
            stacklevel=1,
        )


#: (model class, bound method or ``"*"``) left out of the level and side
#: test, and why.
LEVEL_NOT_PROBED = {
    ("CompetingRisks", "rmtl"): "takes no bound=",
    ("ParametricCompetingRisks", "rmtl"): "takes no bound=",
    **{
        (cls, "*"): "its bootstraps at three levels take 20 to 80 s a method; "
        "they passed by hand when this was written"
        for cls in (
            "JointFrailtyModel",
            "JointModel",
            "PanelMultiStateRegression",
            "ParametricMultiStateRegression",
            "ParametricPanelMultiStateRegression",
        )
    },
}


def _level_probe_params():
    """One (case, bound method) pair for each method of each model class
    that offers a kind it does not sweep, a fast one where there is one,
    but for those of :data:`LEVEL_NOT_PROBED`."""
    chosen: dict = {}
    for param in _method_probe_params():
        case, name = param.values
        cls = case.model_class.rpartition(".")[2]
        if (
            not also_offered(case, name)
            or case.name == "IndependenceCopula"  # (nothing to bound)
            or {(cls, name), (cls, "*")} & LEVEL_NOT_PROBED.keys()
        ):
            continue
        key = (case.model_class, name)
        if key not in chosen or (chosen[key].marks and not param.marks):
            chosen[key] = param
    return list(chosen.values())


def level_problems(call, kinds, ends=True):
    """What is wrong with the level and the side a bound method gives its
    ``kinds``: ``call(how, side, alpha_ci)`` is the call, as
    :meth:`_Probe.at` makes it. The two-sided bounds at 0.8 are not those
    at 0.05, and a lower bound at 0.4 is the lower of the two at 0.8
    (where ``ends``: not a simultaneous band's); for a kind stopped at its
    engine, the engine is given another level, and another side.

    The BCa interval is not the percentile one. At 0.05 both read the
    smallest and the largest of the probe's five refits, whatever the
    BCa's corrections are; at 0.8 they read between them."""

    def outcome(how, side, alpha):
        return _outcome(lambda _: call(how, side, alpha), how)

    def alike(one, other):
        if one[0] == other[0] == "bounds":
            return _same_informative_bounds(one[1], other[1])
        return one[0] == "routed" and one == other

    problems = []
    narrow = {}
    for how in kinds:
        wide = outcome(how, "two-sided", 0.05)
        inner = outcome(how, "two-sided", 0.8)
        if any(o is None or o[0] == "refused" for o in (wide, inner)):
            # (the other probes': here, nothing to compare)
            continue
        narrow[how] = inner
        if alike(inner, wide):
            problems.append(
                f"method={how!r} gave at alpha_ci=0.8 what it gave at 0.05"
            )
        if not ends:
            continue
        lower = outcome(how, "lower", 0.4)
        if lower is None:
            continue
        routed = lower[0] == "routed"
        if lower[0] != inner[0] or (routed and lower == inner):
            problems.append(
                f"method={how!r} gave {lower} for bound='lower', and "
                f"{inner} for 'two-sided'"
            )
        elif lower[0] == "bounds" and not np.allclose(
            lower[1], inner[1][..., 0], rtol=1e-6, atol=1e-9, equal_nan=True
        ):
            problems.append(
                f"method={how!r}: the lower bound at 0.4, "
                f"{lower[1].tolist()}, is not the lower of the two at 0.8, "
                f"{inner[1].tolist()}"
            )
    if {"bootstrap", "bca"} <= set(narrow) and alike(
        narrow["bca"], narrow["bootstrap"]
    ):
        problems.append(
            "method='bca' returned exactly the percentile interval of "
            "method='bootstrap'"
        )
    return problems


@pytest.mark.parametrize("case, name", _level_probe_params())
def test_cb_method_every_kind_takes_the_level_and_the_side(case, name):
    # The kinds the case offers and does not sweep (the sweeps check the
    # others at every level and side), and the BCa interval against the
    # percentile one.
    probe = _probe(case, name)
    kinds = set(also_offered(case, name))
    if {"bootstrap", "bca"} <= kinds | probe.swept():
        kinds |= {"bootstrap", "bca"}
    problems = level_problems(
        probe.at, sorted(kinds), not probe.base.simultaneous
    )
    assert not problems, f"{case.name}: {name}: " + "; ".join(problems)


class _Simulated(BaseException):
    """Raised by the engine's parametric draw while a case bootstrap is
    probed (a BaseException, so no refit guard counts it)."""


def _advice_problems(call, named):
    """What is wrong with the bounds a warning says to use instead (its
    texts, ``named``): a user must be able to follow it, so each
    ``method='...'`` in them must be one ``call`` takes. A call that
    reaches its engine, or that runs past the probe's time limit, was
    taken."""
    problems = []
    for how in sorted(set(re.findall(r"method='(\w+)'", " ".join(named)))):
        try:
            with _silenced():
                call(how)
        except (Routed, _StillComputing):
            continue
        except Exception as error:
            problems.append(
                f"says to use method={how!r}, which raises "
                f"{type(error).__name__}: {str(error)[:160]}"
            )
    return problems


#: Cases whose likelihood-ratio bounds take a road of their own through a
#: class that other cases stand for (a formula, an event count).
_LR_OWN_ROAD = ("Uniform", "Binomial", "Bernoulli", "Weibull[offset]")


def _lr_probe_params():
    """One (case, bound method) pair for each method of each model class
    that offers ``"lr"``, a fast one where there is one, and those of the
    cases of :data:`_LR_OWN_ROAD`."""
    chosen: dict = {}
    for param in _method_probe_params():
        case, name = param.values
        kinds = {
            spec.kwargs.get("method")
            for spec in case.bounds
            if spec.method == name
        }
        if "lr" not in kinds.union(also_offered(case, name)):
            continue
        if case.name == "IndependenceCopula":
            continue  # (nothing to bound: its answers are known)
        own = case.name if case.name in _LR_OWN_ROAD else None
        key = (case.model_class, own, name)
        if key not in chosen or (chosen[key].marks and not param.marks):
            chosen[key] = param
    return list(chosen.values())


@pytest.mark.parametrize("case, name", _lr_probe_params())
def test_cb_method_lr_past_the_tested_levels_says_so(case, name, monkeypatch):
    # The likelihood-ratio bounds are tested up to 99% (#2067). A call for
    # one past that says so once, on either side, with its level; a call at
    # 99% does not, nor one for a bound of another kind.
    probe = _probe(case, name)
    method = getattr(probe.model, name)
    calls = []

    def counted(*args, **kwargs):
        calls.append(kwargs)
        return method(*args, **kwargs)

    monkeypatch.setattr(probe.model, name, counted, raising=False)

    def said(how, side, alpha):
        calls.clear()
        with warnings.catch_warnings(record=True) as caught, routing():
            warnings.simplefilter("always")
            try:
                with _time_limit(_PROBE_SECONDS), np.errstate(all="ignore"):
                    _call(
                        case,
                        probe.spec(how),
                        probe.model,
                        side,
                        alpha,
                        probe.fname,
                        probe.event,
                        probe.k,
                    )
            except (Routed, _StillComputing):
                pass  # (the warning comes before the search)
            except ValueError:
                if how == "lr":
                    raise
        return [w for w in caught if "are tested up to" in str(w.message)]

    sides = SIDES if probe.base.sides else ("two-sided",)
    for side in sides:
        got = said("lr", side, 0.005)
        assert calls and len(got) == len(calls), (side, len(got), len(calls))
        for w in got:
            assert "tested up to 99%, and this one is at 99.5%" in str(
                w.message
            )
            assert w.filename == __file__  # (the caller's own line)
        assert said("lr", side, 0.01) == []
    assert said("wald", "two-sided", 0.005) == []


#: An argument that no bound method takes, by its name.
_WRONG = {"bound": "both", "on": "no such function", "name": "no such name"}


@pytest.mark.parametrize("case, name", _lr_probe_params())
def test_cb_method_lr_refuses_before_it_says_so(case, name, monkeypatch):
    # A call that is refused for a wrong side, function or parameter gives
    # no advice on a bound past the tested levels first
    probe = _probe(case, name)
    method = getattr(probe.model, name)
    first = next(iter(probe.params))
    for wrong in _WRONG:
        if wrong not in probe.params:
            continue

        def asked(*args, _wrong=wrong, **kwargs):
            if _wrong == first:
                args = (_WRONG[_wrong], *args[1:])
            else:
                kwargs[_wrong] = _WRONG[_wrong]
            return method(*args, **kwargs)

        monkeypatch.setattr(probe.model, name, asked, raising=False)
        with warnings.catch_warnings(record=True) as caught, routing():
            warnings.simplefilter("always")
            with _time_limit(_PROBE_SECONDS), np.errstate(all="ignore"):
                with pytest.raises(ValueError):
                    _call(
                        case,
                        probe.spec("lr"),
                        probe.model,
                        "two-sided",
                        0.005,
                        probe.fname,
                        probe.event,
                        probe.k,
                    )
        said = [w for w in caught if "are tested up to" in str(w.message)]
        assert said == [], wrong


@pytest.mark.parametrize("case, name", _method_probe_params())
def test_cb_method_bootstrap_resamples_the_data(case, name, monkeypatch):
    """``method='bootstrap'`` always resamples the data, and
    ``'parametric_bootstrap'`` is the simulation from the fit (the
    maintainer, 12 Dec 2026, #1730; ``docs/Conventions.rst``, Bootstrap
    names): every bound that sweeps or declares ``'bootstrap'`` is run
    with the engine's parametric draw
    (:meth:`surpyval._bootstrap.Simulation.draw`) made to fail, and must
    not reach it.

    Its limits: it sees simulation through the engine only, so a bound
    that draws from its own generator in a ``'bootstrap'`` path passes
    it (the audit of #1730, in its pull requests, records the bounds
    checked by hand for that); and a call that is refused, raises or
    runs past the probe's time limit before any draw passes it too. It
    probes each bound method once, at its first declared bound.

    The same call checks what the bootstrap says to use instead: the
    warning that every refit is on one side of the estimate names only
    bounds that the call takes on this fit (#1949; principle 22). The name
    is read where the warning is decided, whether or not these five refits
    set it off. So are the texts about refits that failed, that lack a
    parameter or a value, or whose offset is past the data (#2010); one that
    names a bound "where the model offers" it claims nothing of this fit. A
    bound that is taken but says nothing (an infinite or ``nan`` end)
    passes."""
    from surpyval import _bootstrap
    from surpyval._bootstrap import Refits, Simulation
    from surpyval.univariate import _refit_bounds
    from surpyval.univariate.parametric import _bootstrap as _parametric
    from surpyval.univariate.parametric.parametric import Parametric
    from surpyval.univariate.regression.frailty import _frailty_bounds
    from surpyval.univariate.relative import _excess_bounds

    probe = _probe(case, name)
    if "bootstrap" not in probe.swept() | set(also_offered(case, name)):
        pytest.skip("offers no method='bootstrap'")
    drawn = []

    def simulated(self, rng):
        drawn.append(self)
        raise _Simulated("a parametric draw under method='bootstrap'")

    named = []

    def read(draws, estimate, nan_skip=False, alternative=None, left_out=0):
        named.append(alternative or _bootstrap.NO_REFITS)

    def failed(self, advice="", **kwargs):
        # (the advice of the plain parametric models, one text for every
        # way they are fitted)
        if isinstance(probe.model, Parametric):
            named.append(advice)

    def absent(counts, n_refits, alternative=None):
        named.append(alternative or _bootstrap.NO_REFITS)

    refuse, beyond = _bootstrap.refuse_past_half, _parametric._offset_warning

    def refused(draws, cb, bound, instead=_bootstrap.INSTEAD, *args, **kwargs):
        if "where the model offers" not in instead:
            named.append(instead)
        return refuse(draws, cb, bound, instead, *args, **kwargs)

    def offset(*args, **kwargs):
        text = beyond(*args, **kwargs)
        named.append(text or "")
        return text

    probe.anew = True
    monkeypatch.setattr(Simulation, "draw", simulated)
    monkeypatch.setattr(_bootstrap, "_warn_one_sided", read)
    monkeypatch.setattr(Refits, "warn", failed)
    for module in (_refit_bounds, _frailty_bounds, _excess_bounds):
        monkeypatch.setattr(module, "warn_absent", absent)
    for module in (_bootstrap, _refit_bounds):
        monkeypatch.setattr(module, "refuse_past_half", refused)
    monkeypatch.setattr(_parametric, "_offset_warning", offset)
    try:
        with _silenced():
            probe.call("bootstrap")
    except (_Simulated, _StillComputing, Routed, Exception):
        pass
    # (the routing records a Simulation reaching the draws as well, in
    # this call: the unit's other probes may run a parametric bootstrap)
    if any(e == "parametric_bootstrap" for e, _ in getattr(probe, "last", [])):
        drawn.append("parametric_bootstrap")
    assert not drawn, (
        f"{case.name}: {name}(method='bootstrap') simulates from the fit: "
        "that is method='parametric_bootstrap'; 'bootstrap' resamples the "
        "data (docs/Conventions.rst, Bootstrap names)"
    )
    problems = _advice_problems(probe.call, named)
    assert not problems, (
        f"{case.name}: {name}(method='bootstrap'): a warning about its "
        "refits " + "; ".join(problems)
    )


def test_cb_method_one_sided_check_fails_a_refused_bound():
    # The check is tested itself: a bound the call refuses fails it, one
    # that reaches its engine or answers does not.
    def call(how):
        if how == "lr":
            raise ValueError("no likelihood-ratio bound here")
        if how == "bca":
            raise Routed("bootstrap", ())
        return np.array([0.0, 1.0])

    assert len(_advice_problems(call, ["method='lr' or method='wald'"])) == 1
    assert not _advice_problems(call, ["method='wald'", "method='bca'"])
    assert not _advice_problems(call, ["a bound that needs no refits"])


def test_cb_method_bootstrap_check_sees_a_parametric_draw(monkeypatch):
    # The check is tested itself: the draw it patches is the one a
    # parametric bootstrap makes, so a 'bootstrap' that simulated through
    # the engine would be seen.
    from surpyval._bootstrap import Simulation
    from surpyval.recurrent import HPP

    drawn = []

    def simulated(self, rng):
        drawn.append(self)
        raise _Simulated("seen")

    monkeypatch.setattr(Simulation, "draw", simulated)
    model = HPP.fit([40, 110, 210, 340, 500, 2000], c=[0] * 5 + [1])
    with pytest.raises(_Simulated):
        model.param_cb(
            model.parameter_names[0],
            method="parametric_bootstrap",
            n_boot=5,
            random_state=0,
        )
    assert drawn


# The property is a test of declarations, so it is tested itself: a bound
# method that takes method= and ignores it (the mutation: its
# check_bound_method line replaced by ``pass``) must fail it.
def _fake_bounds(kind):
    offsets = {"wald": 0.0, "lr": 0.01, "bootstrap": 0.02}
    return np.array([0.2, 0.8]) + offsets.get(kind, 0.03)


def test_cb_method_property_fails_a_method_that_ignores_method():
    def ignores(how):
        return _fake_bounds("wald")

    problems = method_contract_problems(ignores, {"wald"}, ())
    assert any("method='lr' returned bounds" in p for p in problems)
    assert any("method='bootstrap' returned bounds" in p for p in problems)
    assert any("method='exact' returned bounds" in p for p in problems)
    assert any("'no-such-method' returned bounds" in p for p in problems)


def test_cb_method_property_fails_an_offered_kind_equal_to_the_default():
    from surpyval.utils.validation import check_bound_method

    def ignores(how):
        check_bound_method("Fake", "cb", how, ("wald", "lr"))
        return _fake_bounds("wald")

    # (computed in place, as by an engine of the bound's own: the bounds
    # are compared; routed, 'lr' reaching no engine fails first)
    problems = method_contract_problems(ignores, {"wald"}, ("lr",))
    assert len(problems) == 1 and "without reaching" in problems[0]
    own = {"lr"}
    problems = method_contract_problems(ignores, {"wald"}, ("lr",), own=own)
    assert len(problems) == 1 and "exactly the default" in problems[0]
    assert not method_contract_problems(
        ignores, {"wald"}, ("lr",), {"lr"}, own=own
    )


def test_cb_method_property_passes_a_method_that_keeps_the_rule():
    from surpyval.utils.validation import check_bound_method

    def keeps(how):
        how = check_bound_method("Fake", "cb", how, ("wald", "lr"))
        return _fake_bounds(how)

    # ('lr' computed in place, as by an engine of the bound's own)
    own = {"lr"}
    assert method_contract_problems(keeps, {"wald"}, ("lr",), own=own) == []
    # ... and fails where the registry declares a kind it refuses, or
    # leaves out one it gives.
    assert method_contract_problems(
        keeps, {"wald"}, ("lr", "bootstrap"), own=own
    )
    assert method_contract_problems(keeps, {"wald"}, (), own=own)


@pytest.mark.parametrize(
    "message, lack",
    [
        ("'method' must be one of 'wald' or 'lr'; got 'bootstrap'", "why"),
        (
            "'method' must be 'wald'; got 'lr'. Case does not matter, and "
            "'likelihood' also means 'lr'.",
            "why",
        ),
        ("The delta-method is all this model has. Use cb.", "name the arg"),
        ("method='lr' is not built for this model.", "what to use"),
        (
            "'method' must be 'wald'; got 'lr'. Fake.cb has no "
            "likelihood-ratio bound: it is not built. Use method='wald' "
            "(the default).",
            None,
        ),
    ],
)
def test_cb_method_refusal_rule(message, lack):
    found = _refusal_problem(message, "lr")
    assert (found is None) if lack is None else (lack in found)


def _routes(engines):
    """A fake bound method that reaches, for each kind, the engine
    ``engines`` gives (``None``: bounds computed in place), refusing a
    kind not there."""
    from surpyval.utils.validation import check_bound_method

    def call(how):
        how = check_bound_method("Fake", "cb", how, tuple(engines))
        if engines[how] is None:
            return _fake_bounds(how)
        raise Routed(engines[how], ("fake",))

    return call


def test_cb_method_property_fails_an_engine_kind_that_falls_back():
    # 'lr' offered, read, and then computed as the Wald bound (the branch
    # for it compared before reading): no engine reached
    falls_back = _routes({"wald": None, "lr": None})
    problems = method_contract_problems(falls_back, {"wald"}, ("lr",))
    assert len(problems) == 1 and "without reaching the lr engine" in (
        problems[0]
    )
    # ... the same where 'lr' is swept (its values are the sweeps', its
    # engine is checked here)
    problems = method_contract_problems(falls_back, {"wald", "lr"}, ())
    assert len(problems) == 1 and "without reaching" in problems[0]
    # ... and not where the bound has an engine of its own
    assert not method_contract_problems(
        falls_back, {"wald"}, ("lr",), own={"lr"}
    )
    keeps = _routes({"wald": None, "lr": "lr"})
    assert not method_contract_problems(keeps, {"wald"}, ("lr",))


def test_cb_method_property_fails_a_kind_reaching_another_engine():
    swapped = _routes({"wald": None, "bootstrap": "parametric_bootstrap"})
    problems = method_contract_problems(swapped, {"wald"}, ("bootstrap",))
    assert len(problems) == 1 and "reached the parametric_bootstrap" in (
        problems[0]
    )
    # a refused kind that reaches an engine all the same
    ignores = _routes({"wald": None, "lr": "lr"})
    problems = method_contract_problems(ignores, {"wald"}, ())
    assert len(problems) == 1 and "neither swept nor declared" in problems[0]


def test_cb_method_property_compares_an_engine_shared_with_the_default():
    # 'bca' and a 'bootstrap' default reach the engine alike: the real
    # bounds decide
    call = _routes({"bootstrap": "bootstrap", "bca": "bootstrap"})

    def real(how):
        return _fake_bounds("bootstrap")  # bca ignored: the default's

    problems = method_contract_problems(
        call, {"bootstrap"}, ("bca",), real=real
    )
    assert len(problems) == 1 and "exactly the default" in problems[0]


def test_spelling_property_compares_the_engine_reached():
    from surpyval.utils.validation import check_bound_method

    def reached(how):
        kind = check_bound_method("Fake", "cb", how, ("wald", "lr"))
        if kind == "lr":
            # the spelling passed on, not the kind
            raise Routed("lr", ("fake", how))
        return _fake_bounds(kind)

    problems = spelling_problems(reached, ("wald", "lr"))
    assert len(problems) == 5 and all(
        "must run the same" in p for p in problems
    )


def test_routing_stops_at_the_engines_and_puts_them_back():
    from surpyval import Weibull
    from surpyval._bootstrap import bootstrap_draws
    from surpyval._likelihood_ratio import search
    from surpyval.tests.conformance.routing import routing as routed

    model = Weibull.fit([4.0, 7.0, 9.0, 12.0, 15.0, 21.0], c=[0] * 5 + [1])
    with pytest.raises(Routed) as stopped, routed():
        model.cb(10.0, method="lr")
    assert stopped.value.engine == "lr"
    # the bootstrap is made, and recorded
    with routed() as reached:
        boot = model.cb(10.0, method="bootstrap", n_boot=5, random_state=0)
    assert [engine for engine, _ in reached] == ["bootstrap"]
    np.testing.assert_array_equal(
        boot, model.cb(10.0, method="bootstrap", n_boot=5, random_state=0)
    )
    with routed() as reached:
        wald = model.cb(10.0)  # computed in place
    assert reached == []
    np.testing.assert_array_equal(wald, model.cb(10.0))
    # put back, everywhere
    assert search.critical_value.__module__ == search.__name__
    assert not hasattr(search.critical_value, "__wrapped__")
    assert not hasattr(bootstrap_draws, "__wrapped__")
    assert np.all(np.isfinite(model.cb(10.0, method="lr")))


def test_routing_records_without_stopping():
    from surpyval import Weibull
    from surpyval._likelihood_ratio import search
    from surpyval.tests.conformance.routing import routing as routed

    model = Weibull.fit([4.0, 7.0, 9.0, 12.0, 15.0, 21.0], c=[0] * 5 + [1])
    expected = model.cb(10.0, method="lr")
    with routed(stop=False) as reached:
        got = model.cb(10.0, method="lr")
    assert "lr" in {engine for engine, _ in reached}
    np.testing.assert_array_equal(got, expected)
    assert not hasattr(search.critical_value, "__wrapped__")


def test_cb_method_property_observes_a_real_call():
    # A caller outside the probes gives no reached(): the engines its
    # calls reach are observed (routing(stop=False)).
    from surpyval._likelihood_ratio import search
    from surpyval.utils.validation import check_bound_method

    def computes(how):
        kind = check_bound_method("Fake", "cb", how, ("wald", "lr"))
        if kind == "lr":
            search.critical_value(0.05, "two-sided")
        return _fake_bounds(kind)

    assert not method_contract_problems(computes, {"wald"}, ("lr",))
    assert not method_contract_problems(computes, {"wald", "lr"}, ())


def test_cb_method_property_reads_each_kinds_own_engines():
    # 'bca' falls back to the Wald bound after 'bootstrap' has drawn: the
    # draws of the earlier kind do not hide it
    from surpyval.utils.validation import check_bound_method

    def make(offers):
        engines = {}

        def call(how):
            kind = check_bound_method("Fake", "cb", how, offers)
            engines[kind] = {"bootstrap"} if kind == "bootstrap" else set()
            if kind == "bca":
                return _fake_bounds("wald") * (1 + 1e-6)
            return _fake_bounds(kind)

        return call, lambda how: engines.get(how, set())

    call, reached = make(("wald", "bootstrap", "bca"))
    problems = method_contract_problems(
        call, {"wald"}, ("bootstrap", "bca"), reached=reached
    )
    assert len(problems) == 1 and (
        "method='bca' returned bounds without reaching the bootstrap"
        in (problems[0])
    )


def test_cb_method_property_reads_a_renamed_kind_as_its_new_name():
    # 'bootstrap' read as the parametric bootstrap until a rename is done
    def call(how):
        from surpyval.utils.validation import check_bound_method

        check_bound_method("Fake", "cb", how, ("wald", "bootstrap"))
        return _fake_bounds(how)

    def parametric(how):
        return {"parametric_bootstrap"}

    problems = method_contract_problems(
        call, {"wald"}, ("bootstrap",), reached=parametric
    )
    assert len(problems) == 1 and "reached the parametric_bootstrap" in (
        problems[0]
    )
    renamed = {"bootstrap": "parametric_bootstrap"}
    assert not method_contract_problems(
        call, {"wald"}, ("bootstrap",), reached=parametric, renamed=renamed
    )
    # ... and must reach that engine all the same
    problems = method_contract_problems(
        call,
        {"wald"},
        ("bootstrap",),
        reached=lambda how: set(),
        renamed=renamed,
    )
    assert len(problems) == 1 and (
        "without reaching the parametric_bootstrap engine" in problems[0]
    )


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_fresh_fit_is_the_shared_fit_made_again(case):
    # A unit's fit (shared.fresh_fit) keeps everything a fit of the case
    # keeps, private state included: a copy of a fit loses what pickling
    # drops (a frailty model's profile of its variance, which its
    # likelihood-ratio bounds need), so a unit's bounds would refuse.
    from surpyval.tests.conformance.shared import fingerprint

    unit = fresh_fit(case)
    direct = refit(case, case.data())
    if isinstance(unit, type):
        pytest.skip("the fit is the class itself (a degenerate model)")
    assert unit is not shared_fit(case)
    assert type(unit) is type(direct)
    assert sorted(vars(unit)) == sorted(vars(direct))
    # (both fits are this test's own; a Bayesian fit's diagnostics record
    # the fit's running time, which is no part of the model)
    assert fingerprint(_without_clock(unit)) == fingerprint(
        _without_clock(direct)
    )


def _without_clock(value, depth=0):
    """``value`` with each ``"seconds"`` entry of a ``diagnostics`` dict
    (a Bayesian fit's running time) removed, in place, in the model and
    the models it holds (a model per cause)."""
    if depth > 3:
        return value
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if k == "seconds":
                continue
            out[k] = _without_clock(v, depth + 1)
        return out
    attrs = getattr(value, "__dict__", None)
    if isinstance(attrs, dict) and not isinstance(value, type):
        for k in ("diagnostics", "models"):
            if isinstance(attrs.get(k), dict):
                attrs[k] = _without_clock(attrs[k], depth + 1)
    return value


def test_cb_method_property_reads_the_engine_a_computed_kind_reached():
    # a bootstrap computed for real: its bounds must have come through
    # the draws (reached), not from another kind
    def call(how):
        from surpyval.utils.validation import check_bound_method

        check_bound_method("Fake", "cb", how, ("wald", "bootstrap"))
        return _fake_bounds(how)

    problems = method_contract_problems(
        call, {"wald"}, ("bootstrap",), reached=lambda how: set()
    )
    assert len(problems) == 1 and "without reaching" in problems[0]
    problems = method_contract_problems(
        call,
        {"wald"},
        ("bootstrap",),
        reached=lambda how: {"parametric_bootstrap"},
    )
    assert len(problems) == 1 and "reached the parametric_bootstrap" in (
        problems[0]
    )
    assert not method_contract_problems(
        call, {"wald"}, ("bootstrap",), reached=lambda how: {"bootstrap"}
    )


def test_cb_method_property_runs_a_routed_offered_kind_for_real():
    # stopped at its engine, an offered kind not swept is still run once
    # for real: an error after the engine fails it
    def call(how):
        from surpyval.utils.validation import check_bound_method

        if check_bound_method("Fake", "cb", how, ("wald", "lr")) == "lr":
            raise Routed("lr", ("fake",))
        return _fake_bounds(how)

    def real(how):
        raise TypeError("after the search")

    problems = method_contract_problems(call, {"wald"}, ("lr",), real=real)
    assert len(problems) == 1 and "raised TypeError" in problems[0]


def test_cb_method_property_says_which_offered_kinds_were_cut():
    # One cut in the call itself, one in the real call that follows its
    # engine: neither is a problem, and both are named.
    def call(how):
        if how == "bootstrap":
            raise _StillComputing()
        if how == "lr":
            raise Routed("lr", ("critical_value", 0.05, "two-sided"))
        if how in ("wald", None):
            return np.array([0.2, 0.8])
        raise ValueError(
            f"method={how!r} has no bound here: 'wald', 'lr' and "
            "'bootstrap' are offered. Use method='wald'."
        )

    def real(how):
        raise _StillComputing()

    cut: list = []
    problems = method_contract_problems(
        call,
        {"wald"},
        ("lr", "bootstrap"),
        real=real,
        reached=lambda how: set(),
        cut=cut,
    )
    assert problems == []
    assert sorted(cut) == ["bootstrap", "lr"]


def test_cb_method_property_follows_the_alternative_a_refusal_names():
    def call(how):
        if how in (None, "wald"):
            raise ValueError("The model carries no covariance.")
        raise ValueError(
            f"'method' must be 'wald'; got {how!r}. Fake.cb has no such "
            "bound: it is not built. Use method='wald' (the default)."
        )

    problems = method_contract_problems(call, set(), ())
    assert any(
        "says to use method='wald', which raises" in p for p in problems
    )


def test_cb_method_property_fails_a_refusal_naming_a_missing_method():
    class Model:
        def bootstrap_cb(self, x):
            return _fake_bounds("bootstrap")

    def call(how):
        if how in (None, "wald"):
            return _fake_bounds("wald")
        use = {
            "bootstrap": "bootstrap_cb(x).",
            "bca": "bootstrap_cb(x).",
            "lr": "from_draws(x).",
        }.get(how, "method='wald' (the default).")
        raise ValueError(
            f"'method' must be 'wald'; got {how!r}. Model.cb has no such "
            "bound: it is a method of its own. Use " + use
        )

    def other(function):
        return getattr(Model(), function)(1.0)

    problems = method_contract_problems(call, {"wald"}, (), other=other)
    assert len(problems) == 1, problems
    assert "says to use from_draws(...), which raises AttributeError" in (
        problems[0]
    )


#: Other spellings of each kind, which every bound method reads as the
#: kind itself (``surpyval.utils.validation.canonical_bound_method``): case
#: does not matter, and three names mean ``"lr"``.
BOUND_METHOD_SPELLINGS = {
    "wald": ("WALD", "Wald"),
    "lr": ("LR", "likelihood", "likelihood-ratio", "profile", "Profile"),
    "bootstrap": ("BOOTSTRAP", "Bootstrap"),
    "exact": ("EXACT", "Exact"),
}


class SpellingsNotCompared(UserWarning):
    """Spellings of ``method`` the probe did not compare, the call still
    running at the time limit (``_PROBE_SECONDS``); the warning gives
    how many, of how many."""


def _outcome(call, how):
    """What ``call(how)`` gives: ("bounds", array), ("refused", type,
    message), ("routed", engine, detail) where it reached an engine
    (:func:`routing.routing`), or ``None`` at the time limit."""
    try:
        result = call(how)
    except Routed as routed:
        return ("routed", routed.engine, routed.detail)
    except _StillComputing:
        return None
    except Exception as error:
        return ("refused", type(error).__name__, str(error))
    return ("bounds", np.asarray(result, float))


def _echo(value):
    """The pattern of a refusal showing ``value`` as the value of
    ``method``: ``got 'value'`` or ``method='value'``, not where it is
    named as what to use instead (``Use method='wald'``, ``or
    method='lr'``)."""
    return re.compile(
        r"(?<!Use )(?<!use )(?<!or )(got |method=)" + re.escape(repr(value))
    )


def _spelling_refusal_problem(kind, spelling, expected, got):
    """What is wrong with the refusal ``got`` of ``method=spelling``,
    against ``expected``, that of ``method=kind``: the same type, and the
    same message with what the user typed in each place the kind is
    shown as the value given. A refusal that does not show the kind (the
    model's state refuses it, whatever the method) is the same message."""
    if got[1] != expected[1]:
        return (
            f"method={spelling!r} raised {got[1]}, method={kind!r} "
            f"{expected[1]}: {got[2]}"
        )
    if not _echo(kind).search(expected[2]):
        if got[2] != expected[2]:
            return (
                f"method={spelling!r} and method={kind!r} are refused "
                f"differently: {got[2]!r} against {expected[2]!r}"
            )
        return None
    if not _echo(spelling).search(got[2]):
        return (
            f"the refusal of method={spelling!r} shows another value than "
            f"the one given: {got[2]}"
        )
    restored = _echo(spelling).sub(lambda m: m.group(1) + repr(kind), got[2])
    if restored != expected[2]:
        return (
            f"method={spelling!r} and method={kind!r} are refused "
            f"differently: {got[2]!r} against {expected[2]!r}"
        )
    return None


def spelling_problems(
    call, kinds, not_compared=None, unfinished=None, refused=(), again=None
):
    """What is wrong with the other spellings of ``kinds`` (the values a
    bound method gives bounds for): each must give exactly what the kind
    itself gives: the same bounds, or the same refusal, its message
    showing the value the user typed (``"got 'Profile'"``, not
    ``"got 'lr'"``; the refusal of a kind in ``refused``, which the method
    does not offer, may speak of the kind itself, as in
    ``"cb(method='exact') has no exact bound"``). A method that compares
    the value before reading it (``if method == "lr"`` ahead of
    ``check_bound_method``) gives the wrong kind of bound under another
    name.

    ``again`` is the call that asks the kind the second time, where that is
    another than ``call``.

    A kind whose own call does not finish within the time limit has
    nothing to compare against: it is appended to ``unfinished``. A
    spelling still running at the limit is a problem where the kind was
    refused, or gave its bounds in under a quarter of the limit (it ran
    something else); otherwise it is appended to ``not_compared``."""
    if not_compared is None:
        not_compared = []
    if unfinished is None:
        unfinished = []
    problems = []
    for kind in kinds:
        spellings = BOUND_METHOD_SPELLINGS.get(kind, ())
        if not spellings:
            continue
        # (the kind asked twice, the second compared: a method's first
        # call may differ in the last bit from the next ones, whose state
        # it caches -- InverseGaussian.cs_cb's does)
        if _outcome(call, kind) is None:
            unfinished.append(kind)
            continue
        began = time.perf_counter()
        expected = _outcome(again or call, kind)
        took = time.perf_counter() - began
        if expected is None:
            unfinished.append(kind)
            continue
        for spelling in spellings:
            got = _outcome(call, spelling)
            if got is None:
                if expected[0] == "refused":
                    problems.append(
                        f"method={spelling!r} still ran after "
                        f"{_PROBE_SECONDS} s, where method={kind!r} is "
                        f"refused: {expected[2]}"
                    )
                elif took < _PROBE_SECONDS / 4:
                    problems.append(
                        f"method={spelling!r} still ran after "
                        f"{_PROBE_SECONDS} s, where method={kind!r} gave "
                        f"its bounds in {took:.1f} s: a spelling must run "
                        "what the kind runs"
                    )
                else:
                    not_compared.append(spelling)
                continue
            if expected[0] == "bounds" and got[0] == "bounds":
                if not np.array_equal(got[1], expected[1], equal_nan=True):
                    problems.append(
                        f"method={spelling!r} gave {got[1].tolist()}, "
                        f"method={kind!r} {expected[1].tolist()}: the same "
                        "kind of bound under another name must be the same"
                    )
            elif expected[0] == "routed" and got[0] == "routed":
                if got != expected:
                    problems.append(
                        f"method={spelling!r} reached the {got[1]} engine "
                        f"with {got[2]}, method={kind!r} the {expected[1]} "
                        f"engine with {expected[2]}: the same kind of bound "
                        "under another name must run the same"
                    )
            elif expected[0] != got[0]:
                problems.append(
                    f"method={spelling!r} and method={kind!r} disagree: "
                    f"{got[0]} {got[1:]!r} against {expected[0]} "
                    f"{expected[1:]!r}"
                )
            elif kind not in refused or got != expected:
                problem = _spelling_refusal_problem(
                    kind, spelling, expected, got
                )
                if problem:
                    problems.append(problem)
    return problems


def default_problem(omitted, none, default):
    """What is wrong with ``method=None`` (``none``, an outcome), against
    leaving ``method`` out (``omitted``): None is the default, so the two
    give the same bounds, or the same refusal (its message may show
    ``None`` where the other shows the default, ``default``)."""
    if omitted is None or none is None:
        return None
    if omitted[0] == "bounds" and none[0] == "bounds":
        if np.array_equal(none[1], omitted[1], equal_nan=True):
            return None
        return (
            f"method=None gave {none[1].tolist()}, method left out "
            f"{omitted[1].tolist()}: None is the default"
        )
    if omitted[0] == none[0] == "routed" and omitted == none:
        return None
    if omitted[0] == none[0] == "refused" and omitted[1] == none[1]:
        if none[2] in (omitted[2], omitted[2].replace(repr(default), "None")):
            return None
    return (
        f"method=None and method left out disagree: {none[0]} {none[1:]!r} "
        f"against {omitted[0]} {omitted[1:]!r}: None is the default"
    )


def test_spelling_property_fails_a_method_that_compares_before_reading():
    from surpyval.utils.validation import check_bound_method

    def compares_first(how):
        # the Wald branch taken for "profile" before it is read as "lr"
        if how == "lr":
            return _fake_bounds("lr")
        how = check_bound_method("Fake", "cb", how, ("wald", "lr"))
        return _fake_bounds("wald")

    problems = spelling_problems(compares_first, ("wald", "lr"))
    # ("LR", "likelihood", "likelihood-ratio", "profile" and "Profile")
    assert len(problems) == 5, problems
    assert all("must be the same" in p for p in problems)

    def reads_first(how):
        return _fake_bounds(
            check_bound_method("Fake", "cb", how, ("wald", "lr"))
        )

    assert spelling_problems(reads_first, ("wald", "lr")) == []


def test_spelling_property_fails_a_refusal_showing_another_value():
    from surpyval.utils.validation import canonical_bound_method

    def converted(how):
        # the refusal shows the value after reading, not what was typed
        how = canonical_bound_method(how, ("wald",))
        if how != "wald":
            raise ValueError(f"method={how!r} is not built. Use 'wald'.")
        return _fake_bounds("wald")

    problems = spelling_problems(converted, ("wald", "lr"))
    # (each of the five spellings of "lr")
    assert len(problems) == 5, problems
    assert all("shows another value" in p for p in problems)

    def typed(how):
        if canonical_bound_method(how, ("wald",)) != "wald":
            raise ValueError(f"method={how!r} is not built. Use 'wald'.")
        return _fake_bounds("wald")

    assert spelling_problems(typed, ("wald", "lr")) == []

    def other_words(how):
        # the same type, the value shown, but another message
        if canonical_bound_method(how, ("wald",)) != "wald":
            extra = "" if how == "lr" else " (and more)"
            raise ValueError(f"method={how!r} is not built.{extra}")
        return _fake_bounds("wald")

    problems = spelling_problems(other_words, ("lr",))
    assert len(problems) == 5 and all("differently" in p for p in problems)

    def state(how):
        # a refusal of the model's state, whatever the method: the same
        raise ValueError("The model has no data; fit it first.")

    assert spelling_problems(state, ("wald", "lr")) == []


def test_spelling_property_counts_what_it_did_not_compare(monkeypatch):
    def slow_spelling(how):
        if how.lower() == "bootstrap" and how != "bootstrap":
            raise _StillComputing
        return _fake_bounds("wald")

    # a kind that finished at once, a spelling of it at the limit: it
    # ran something else
    problems = spelling_problems(slow_spelling, ("bootstrap",))
    assert len(problems) == 2, problems
    assert all("must run what the kind runs" in p for p in problems)

    # a kind that took most of the limit: its slow spellings are counted,
    # not failed (a limit of 0 s makes any kind slow)
    monkeypatch.setattr(sys.modules[__name__], "_PROBE_SECONDS", 0)
    not_compared: list = []
    assert spelling_problems(slow_spelling, ("bootstrap",), not_compared) == []
    assert not_compared == ["BOOTSTRAP", "Bootstrap"]

    def slow_kind(how):
        if how.lower() == "lr":
            raise _StillComputing
        return _fake_bounds("wald")

    # the kind itself unfinished: nothing compared, the kind reported,
    # once (no second call after the first ran out)
    calls: list = []

    def counted(how):
        calls.append(how)
        return slow_kind(how)

    unfinished: list = []
    not_compared = []
    assert spelling_problems(counted, ("lr",), not_compared, unfinished) == []
    assert unfinished == ["lr"] and not_compared == [] and calls == ["lr"]


@pytest.mark.parametrize(
    "case_name, name, kind, slow",
    [
        ("Weibull", "cb", "wald", "Wald"),
        ("Exponential[complete]", "param_cb", "exact", "EXACT"),
    ],
)
def test_probe_spelling_of_a_bound_computed_in_place_is_timed(
    case_name, name, kind, slow, monkeypatch
):
    # A Wald or exact bound is computed in place (it reaches no engine):
    # a spelling of it still running at the probe's limit, where the kind
    # itself was quick, fails, rather than running on unwatched.
    case = CASE_BY_NAME[case_name]
    probe = _Probe(case, name)
    model = probe.model
    method = getattr(model, name)

    def sleeps(*args, **kwargs):
        if kwargs.get("method") == slow:
            time.sleep(2.0)
        return method(*args, **kwargs)

    monkeypatch.setattr(model, name, sleeps)
    monkeypatch.setattr(sys.modules[__name__], "_PROBE_SECONDS", 1.0)
    try:
        problems = spelling_problems(probe.call, (kind,))
    finally:
        _PROBE_FIT.clear()
    assert any(
        f"method={slow!r} still ran after" in p
        and "must run what the kind runs" in p
        for p in problems
    ), problems


def test_spelling_property_reads_the_echo_in_context():
    # the kind named as what to use, not as the value given: the same
    # message for every spelling is right
    def names_the_alternative(how):
        raise ValueError(
            "The model has no data: fit it, then use method='lr'."
        )

    assert spelling_problems(names_the_alternative, ("lr",)) == []

    def echo_and_alternative(how):
        raise ValueError(
            f"'method' must be 'wald'; got {how!r}. Use method='lr'."
        )

    assert spelling_problems(echo_and_alternative, ("lr",)) == []

    # the value shown twice: both are the value given
    def twice(how):
        raise ValueError(f"got {how!r}: method={how!r} is not built.")

    assert spelling_problems(twice, ("lr",)) == []


def test_default_property_fails_none_running_another_bound():
    bounds = ("bounds", np.array([1.0, 2.0]))
    other = ("bounds", np.array([0.0, 0.0]))
    refused = ("refused", "ValueError", "'method' must be 'b'; got 'wald'.")
    assert default_problem(bounds, bounds, "wald") is None
    assert "None is the default" in default_problem(refused, other, "wald")
    assert (
        default_problem(
            refused,
            ("refused", "ValueError", "'method' must be 'b'; got None."),
            "wald",
        )
        is None
    )


@pytest.mark.parametrize("case, name", _method_probe_params())
def test_cb_method_every_spelling_gives_the_kind_itself(case, name):
    # "LR", "profile", "Wald", ... give exactly the bounds (or the
    # refusal, or the engine and its arguments) of "lr" and "wald", for
    # every kind the method gives.
    probe = _probe(case, name)
    kinds = probe.swept() | set(also_offered(case, name))
    not_compared: list = []
    unfinished: list = []
    # (the kinds it refuses too: a spelling of one is refused alike)
    problems = spelling_problems(
        probe.call,
        BOUND_METHOD_SPELLINGS,
        not_compared,
        unfinished,
        refused=set(BOUND_METHOD_SPELLINGS) - kinds,
    )
    # A kind the routing stops at its engine is compared by its engine and
    # arguments above; what the method does with the engine's answer is
    # compared here, by value, from real calls under the time limit, as on
    # dev. The kind asked the second time makes its searches anew, which must
    # give what they gave; a spelling that asks a search the same reads that
    # answer, and one that asks another makes its own
    problems += spelling_problems(
        probe.real,
        _routed_kinds(probe, kinds),
        not_compared,
        unfinished,
        again=probe.real_again,
    )
    problems += [
        f"a search asked the same twice gave {second} and {third}"
        for second, third in probe.kept.differed
    ]
    # None is the default: where the signature's default is a value
    # ("wald"), method=None gives what leaving it out does (a method that
    # passes None to a check offering another value first would run that
    # value instead)
    signature_default = probe.params["method"].default
    if signature_default is not None:

        def default_spec(explicit_none):
            spec = _probe_spec(probe.base, None, probe.params)
            if signature_default == "bootstrap":
                # (small and seeded, as every bootstrap of the probes: two
                # that draw for themselves are never the same)
                boot = _probe_spec(probe.base, "bootstrap", probe.params)
                boot.kwargs.pop("method", None)
                spec = replace(spec, kwargs={**spec.kwargs, **boot.kwargs})
            if explicit_none:
                spec = replace(spec, kwargs={**spec.kwargs, "method": None})
            return spec

        def call_default(explicit_none):
            return probe.call(None, default_spec(explicit_none))

        def real_default(explicit_none):
            return probe.searched(default_spec(explicit_none))

        omitted = _outcome(call_default, False)
        none = _outcome(call_default, True)
        problem = default_problem(omitted, none, signature_default)
        if problem is None and "routed" in (
            omitted and omitted[0],
            none and none[0],
        ):
            # (routed alike: the bounds decide, from real calls)
            problem = default_problem(
                _outcome(real_default, False),
                _outcome(real_default, True),
                signature_default,
            )
        if problem:
            problems.append(problem)
    assert not problems, f"{case.name}: {name}: " + "; ".join(problems)
    for kind in unfinished:
        warnings.warn(
            f"{case.name}.{name}: method={kind!r} itself did not finish "
            f"within {_PROBE_SECONDS} s, so its "
            f"{len(BOUND_METHOD_SPELLINGS[kind])} spellings were not "
            "compared",
            SpellingsNotCompared,
            stacklevel=1,
        )
    if not_compared:
        total = sum(len(BOUND_METHOD_SPELLINGS.get(k, ())) for k in kinds)
        warnings.warn(
            f"{case.name}.{name}: {len(not_compared)} of {total} spellings "
            f"not compared, still running after {_PROBE_SECONDS} s (where "
            "the kind itself took over a quarter of that): "
            f"{', '.join(map(repr, not_compared))}",
            SpellingsNotCompared,
            stacklevel=1,
        )


def _routed_kinds(probe, kinds):
    """The kinds of ``kinds`` that :meth:`_Probe.call` stops at an engine
    (a likelihood-ratio kind not in the bound's ``OWN_ENGINES``), whose
    spellings are compared by value from real calls too."""
    if probe.unrouted:
        return []
    return sorted(
        kind
        for kind in kinds
        if ENGINE_OF_KIND.get(kind) == "lr" and kind not in probe.own
    )


def _percentile(spec):
    return "n_boot" in spec.kwargs


def _beyond_an_extreme(case, spec):
    # A Uniform's exact bounds (#1639): the estimates of its ends are the
    # sample's extremes, which the ends lie beyond with probability 1, so
    # the exact interval of a (b) is strictly below X(1) (above X(n)),
    # and so are those of a quantile and of sf near an end. The MLE is
    # outside the interval by the method's definition (DECISIONS.md, 10
    # Dec 2026, #1639 part b); the levels, order and range are checked
    # by the other sweeps.
    # (Its mean, the midrange's interval, is checked.)
    return (
        case.name == "Uniform"
        and spec.kwargs.get("method") == "exact"
        and spec.method in ("param_cb", "quantile_cb", "cb")
    )


def _of_a_skewed_mean(case, spec):
    # A Bayesian regression's sf is the predictive, the mean of the
    # draws' sf, and its credible interval's ends are their quantiles: in
    # the far tail, where a few draws carry most of the mean, the mean is
    # above the upper quantile (on this case's last query time, 2.3e-5
    # against an 80% interval's upper end of 3.8e-6). Its ordering, levels
    # and transforms are checked by the other sweeps.
    # (a mixture-cure regression's Bayesian fit is one too)
    # The zero-inflated, Royston-Parmar and frailty Bayesian fits are
    # too: the maintainer's decision of 9 Dec 2026 (DECISIONS.md), a
    # known property of a posterior mean against posterior quantiles.
    # As found: WeibullZeroInflated[bayes], predictive sf 5.50e-5
    # against a one-sided upper 80% bound of 2.65e-5;
    # RoystonParmar[bayes], 0.99619 against a lower bound of 0.99655,
    # before the first failure; WeibullFrailty[bayes], 0.00578 against
    # 0.00501; and DegradationAnalysis[bayes], a new unit's sf 0.99880
    # against a lower bound of 0.99905, before the first failure.
    return case.model_class.endswith(
        (
            "BayesianRegression",
            "BayesianMixtureCure",
            "BayesianZeroInflated",
            "BayesianRoystonParmar",
            "BayesianFrailty",
            "BayesianDegradation",
        )
    ) and (spec.method == "cri")


# A percentile bootstrap interval need not contain the estimate (its ends
# are quantiles of the refits, which a biased estimator shifts), so the
# bootstraps are left out of containment and closure.
@pytest.mark.parametrize(
    "case, spec",
    _bound_params(
        "cb_contains",
        where=lambda c, s: not _percentile(s)
        and not _of_a_skewed_mean(c, s)
        and not _beyond_an_extreme(c, s),
    ),
)
def test_bounds_contain_the_estimate(case, spec):
    skip_without_finite_maximum(case)
    for label, fname, event in _sweep(case, spec):
        p = estimate(case, spec, fname, event)
        lo_ok, hi_ok = value_range(case, spec, fname)
        # An estimate outside the function's range (an additive hazards
        # survival above 1, documented) cannot be inside a bound that
        # respects the range.
        check = np.isfinite(p) & (p >= lo_ok - 1e-12) & (p <= hi_ok + 1e-12)
        # (one at an end of its range, a frailty's theta of 0, has no Wald
        # bound: nan, with a warning)
        ends = getattr(shared_fit(case), "_at_edge", None) or {}
        if spec.kwargs.get("method", "wald") == "wald":
            check &= ~np.isin(p, list(ends.values()))
        tol = _tol(spec, p)
        for alpha in ALPHAS:
            sides = SIDES if spec.sides else ("two-sided",)
            for side in sides:
                b = bounds(case, spec, side, alpha, fname, event)
                lo = b[..., 0] if side == "two-sided" else b
                hi = b[..., 1] if side == "two-sided" else b
                if side != "upper":
                    _assert_side(spec, label, alpha, side, p, lo, check, tol)
                    assert np.all((lo <= p + tol)[check & ~np.isnan(lo)]), (
                        f"{label} {side} alpha={alpha}: lower {lo} above "
                        f"the estimate {p}"
                    )
                if side != "lower":
                    _assert_side(spec, label, alpha, side, p, hi, check, tol)
                    assert np.all((hi >= p - tol)[check & ~np.isnan(hi)]), (
                        f"{label} {side} alpha={alpha}: upper {hi} below "
                        f"the estimate {p}"
                    )


def _assert_side(spec, label, alpha, side, p, b, check, tol):
    # A finite estimate has a bound, except where one is documented as
    # NaN (outside the range of the data).
    if not spec.nan_ok:
        missing = check & np.isnan(b)
        assert not missing.any(), (
            f"{label} {side} alpha={alpha}: NaN bound where the estimate "
            f"is {p[missing]}"
        )


@pytest.mark.parametrize("case, spec", _bound_params("cb_range"))
def test_bounds_are_ordered_and_in_range(case, spec):
    for label, fname, event in _sweep(case, spec):
        lower, upper = value_range(case, spec, fname)
        for alpha in ALPHAS:
            b = bounds(case, spec, "two-sided", alpha, fname, event)
            lo, hi = b[..., 0], b[..., 1]
            both = ~np.isnan(lo) & ~np.isnan(hi)
            assert np.all(
                lo[both] <= hi[both] + _tol(spec, hi[both])
            ), f"{label} alpha={alpha}: lower {lo} above upper {hi}"
            if not spec.in_range:
                continue
            ends = [lo, hi]
            if spec.sides:
                ends += [
                    bounds(case, spec, s, alpha, fname, event)
                    for s in ("lower", "upper")
                ]
            for v in ends:
                ok = np.isnan(v) | (
                    (v >= lower - 1e-12) & (v <= upper + 1e-12)
                )
                assert ok.all(), (
                    f"{label} alpha={alpha}: bound {v} outside "
                    f"[{lower}, {upper}]"
                )


@pytest.mark.parametrize(
    "case, spec",
    _bound_params(
        "cb_sides", where=lambda c, s: s.sides and not s.simultaneous
    ),
)
def test_one_sided_is_an_end_of_two_sided(case, spec):
    for label, fname, event in _sweep(case, spec):
        for alpha in ALPHAS:
            two = bounds(case, spec, "two-sided", 2 * alpha, fname, event)
            for k, side in enumerate(("lower", "upper")):
                one = bounds(case, spec, side, alpha, fname, event)
                np.testing.assert_allclose(
                    one,
                    two[..., k],
                    rtol=spec.rtol,
                    atol=1e-12,
                    err_msg=f"{label}: {side} at {alpha} vs two-sided at "
                    f"{2 * alpha}",
                )


@pytest.mark.parametrize(
    "case, spec",
    _bound_params("cb_band_sides", where=lambda c, s: s.simultaneous),
)
def test_one_sided_band_lies_between_two_sided_bands(case, spec):
    # P(sup |B| > c) is between P(sup B > c) and twice it, so the one-sided
    # band at alpha lies inside the two-sided band at alpha and outside
    # (or on) the two-sided band at 2 alpha. Near the latter it differs
    # only by the chance of crossing both sides, which can be below the
    # critical values' own accuracy (about 1e-8 of c). An end moves with c
    # by its distance from the estimate over c: hence 1e-6 of that
    # distance. The second half rests on the bridge's symmetry, so a band
    # whose value is a bootstrap's (``symmetric=False``) is held to the
    # first alone, which holds exactly: sup D <= sup |D| on every resample.
    for label, fname, event in _sweep(case, spec):
        p = estimate(case, spec, fname, event)
        for alpha in ALPHAS:
            wide = bounds(case, spec, "two-sided", alpha, fname, event)
            narrow = bounds(case, spec, "two-sided", 2 * alpha, fname, event)
            for k, side, sign in ((0, "lower", 1), (1, "upper", -1)):
                one = bounds(case, spec, side, alpha, fname, event)
                w, n = wide[..., k], narrow[..., k]
                both = ~np.isnan(one) & ~np.isnan(w)
                with np.errstate(invalid="ignore"):
                    reach = np.nan_to_num(np.abs(one - p), posinf=0.0)
                    tol = _tol(spec, one) + 1e-6 * reach
                    out = (one == w) | (sign * (one - w) >= -tol)
                    inn = (one == n) | (sign * (n - one) >= -tol)
                assert out[both].all(), (
                    f"{label} {side} at {alpha}: {one} outside the "
                    f"two-sided band {w}"
                )
                assert inn[both].all() or not spec.symmetric, (
                    f"{label} {side} at {alpha}: {one} inside the "
                    f"two-sided band at {2 * alpha}, {n}"
                )


@pytest.mark.parametrize("case, spec", _bound_params("cb_nested"))
def test_smaller_alpha_is_wider(case, spec):
    for label, fname, event in _sweep(case, spec):
        levels = sorted(ALPHAS)
        for wide_a, narrow_a in zip(levels[:-1], levels[1:]):
            wide = bounds(case, spec, "two-sided", wide_a, fname, event)
            narrow = bounds(case, spec, "two-sided", narrow_a, fname, event)
            tol = _tol(spec, narrow)
            for k, sign in ((0, 1), (1, -1)):
                w, n = wide[..., k], narrow[..., k]
                both = ~np.isnan(w) & ~np.isnan(n)
                with np.errstate(invalid="ignore"):
                    ok = (w == n) | (sign * (n - w) >= -tol[..., k])
                assert ok[both].all(), (
                    f"{label}: the {1 - wide_a:.0%} interval "
                    f"{wide} does not contain the {1 - narrow_a:.0%} one "
                    f"{narrow}"
                )


@pytest.mark.parametrize(
    "case, spec", _bound_params("cb_centre", where=lambda c, s: s.wald)
)
def test_interval_closes_onto_the_estimate(case, spec):
    # At alpha_ci = 1 - 1e-6 a Wald interval is the estimate +- z
    # standard errors on its transformed scale, z = Phi^-1(1/2 + 5e-7) =
    # 1.25e-6: on the value's scale each end is z * se' from the
    # estimate (se' the delta method's), to first order, as the
    # transform is linear over so short a reach. A purely relative
    # tolerance cannot hold that for an estimate near 0 (within some
    # 0.1 se' of it), so the tolerance adds the interval's own reach: the
    # half-width at alpha_ci = 0.05 (1.96 se' to first order; its longer
    # side is at least that, as a monotone transform stretches one side
    # and shrinks the other) scaled by z / 1.96. The check allows twice
    # that reach (the first-order reach, doubled), not a value fitted to
    # any case: an interval whose centre is off the estimate by more than
    # its own half-width at this level fails, as before.
    from scipy.stats import norm

    reach = norm.ppf(0.5 + 0.5e-6) / norm.ppf(1 - 0.025)
    for label, fname, event in _sweep(case, spec):
        p = estimate(case, spec, fname, event)
        b = bounds(case, spec, "two-sided", 1 - 1e-6, fname, event)
        b95 = bounds(case, spec, "two-sided", 0.05, fname, event)
        with np.errstate(invalid="ignore"):
            half = np.fmax(np.abs(b95[..., 0] - p), np.abs(b95[..., 1] - p))
        # An end that is not finite (an interval reaching a support's
        # edge) gives no scale: the relative tolerance alone applies.
        half = np.where(np.isfinite(half), half, 0.0)
        lo, hi = value_range(case, spec, fname)
        # As for containment, an estimate outside the function's range
        # (an additive-hazards sf above 1) is left out; and an estimate on
        # the edge of a parameter's support has no Wald interval around
        # it (documented for a frailty's theta -> 0: [0, inf]).
        keep = np.isfinite(p) & (p >= lo - 1e-12) & (p <= hi + 1e-12)
        if spec.kind == "param" or spec.method == "kendall_tau_cb":
            keep &= (p - lo > 1e-8 * np.abs(p) + 1e-12) & (hi - p > 1e-8)
        rtol = max(spec.rtol, 1e-5)
        for k in (0, 1):
            keep = keep & ~np.isnan(b[..., k])
            end, at = b[..., k][keep], p[keep]
            gap = np.abs(end - at)
            allowed = rtol * np.abs(at) + 1e-10 + 2 * reach * half[keep]
            assert np.all(gap <= allowed), (
                f"{label}: the interval at alpha_ci -> 1 is not centred on "
                f"the estimate: ends {end[gap > allowed]}, estimates "
                f"{at[gap > allowed]}"
            )


def _transforms(case, spec):
    return (
        spec.kind == "function"
        and "sf" in spec.on
        and ("ff" in spec.on or "Hf" in spec.on)
    )


@pytest.mark.parametrize(
    "case, spec", _bound_params("cb_transform", where=_transforms)
)
def test_ff_and_Hf_bounds_are_the_sf_bounds_transformed(case, spec):
    percentile = _percentile(spec)
    targets = {"ff": lambda s: 1.0 - s}
    if not percentile:
        # A percentile of -log(sf) interpolates between the draws on the
        # Hf scale, so it equals -log of the sf percentile only at a draw.
        targets["Hf"] = lambda s: -np.log(s)
    with np.errstate(all="ignore"):
        for fname, g in targets.items():
            if fname not in spec.on:
                continue
            for alpha in ALPHAS:
                sf = bounds(case, spec, "two-sided", alpha, "sf")
                got = bounds(case, spec, "two-sided", alpha, fname)
                np.testing.assert_allclose(
                    _underflow(got, g(sf[..., ::-1])),
                    g(sf[..., ::-1]),
                    rtol=max(spec.rtol, 1e-10),
                    atol=1e-12,
                    err_msg=f"{fname} two-sided at {alpha}",
                )
                if not spec.sides:
                    continue
                for side, other in (("lower", "upper"), ("upper", "lower")):
                    want = g(bounds(case, spec, other, alpha, "sf"))
                    np.testing.assert_allclose(
                        _underflow(
                            bounds(case, spec, side, alpha, fname), want
                        ),
                        want,
                        rtol=max(spec.rtol, 1e-10),
                        atol=1e-12,
                        err_msg=f"{fname} {side} at {alpha}",
                    )


def _underflow(got, want):
    """``got`` with inf where ``want`` is -log of an sf bound that
    underflowed to 0: an Hf bound computed on its own scale is finite
    there (#418), and must be past -log of the smallest double."""
    under = np.isposinf(want) & np.isfinite(got)
    assert np.all(got[under] > 744.0), got[under]
    return np.where(under, np.inf, got)


def _function_bound(case, spec):
    return spec.kind == "function"


def _points(case, spec):
    x = _query(case, spec)
    # A copula's points are (x1, x2) rows
    return len(x) if case.interface == BIVARIATE else x.size


def _shape_point(case, spec):
    """The point test_bound_shapes queries alone."""
    return _points(case, spec) // 2


@pytest.mark.parametrize(
    "case, spec", _bound_params("cb_shape", where=_function_bound)
)
def test_bound_shapes(case, spec):
    points = _points(case, spec)
    for label, fname, event in _sweep(case, spec):
        sides = SIDES if spec.sides else ("two-sided",)
        for side in sides:
            b = bounds(case, spec, side, 0.05, fname, event)
            want = (points, 2) if side == "two-sided" else (points,)
            assert b.shape == want, (label, side, b.shape)
            # A scalar query keeps its shape (principle 7): the pair
            # [lower, upper] two-sided, one number one-sided (one point,
            # a pair (x1, x2), for a copula).
            k = _shape_point(case, spec)
            one = bounds(case, spec, side, 0.05, fname, event, k)
            assert one.shape == want[1:], (label, side, one.shape)
            # (A search warm-starts from the previous time, so it agrees
            # to its own tolerance.)
            np.testing.assert_allclose(
                one,
                b[k],
                rtol=max(spec.rtol, 1e-10),
                atol=1e-12,
                err_msg=label,
            )


@pytest.mark.parametrize(
    "case, spec",
    _bound_params("cb_api", where=lambda c, s: s.sides or bool(s.on)),
)
def test_bound_and_on_values(case, spec):
    model = shared_fit(case)
    if spec.kind == "param" and not _parameters(model)[0]:
        pytest.skip(f"{case.name} has no parameter to bound")
    fname, event = (
        _functions(case, spec)[0]
        if spec.kind == "function"
        else (
            None,
            None,
        )
    )
    if spec.sides:
        with pytest.raises(ValueError):
            _raw(case, spec, model, "both", 0.05, fname, event)
    for alias, fname in (("R", "sf"), ("F", "ff")):
        if fname not in spec.on:
            continue
        for side in SIDES:
            np.testing.assert_array_equal(
                bounds(case, spec, side, 0.05, alias, event),
                bounds(case, spec, side, 0.05, fname, event),
                err_msg=f"on={alias!r} {side}",
            )


# ---------------------------------------------------------------------------
# interp=
# ---------------------------------------------------------------------------
def _interp_functions(case, model):
    """(function, cause) pairs of the case that take ``interp=``."""
    out = []
    for fname, event in [(f, None) for f in case.functions] + [
        (f, e) for f in case.event_functions for e in case.events
    ]:
        params = inspect.signature(getattr(model, fname)).parameters
        if "interp" in params:
            out.append((fname, event))
    return out


def _step_times(case, model, event):
    own = model.models[event] if event is not None else model
    return np.unique(np.asarray(own.x, float))


def _interp_params():
    params = []
    for param in cases_for("interp"):
        case = param.values[0]
        for value in case.interp:
            marks = list(param.marks)
            reason = case.xfail.get(f"interp[{value}]")
            if reason:
                marks.append(pytest.mark.xfail(strict=True, reason=reason))
            params.append(
                pytest.param(
                    case, value, id=f"{case.name}-{value}", marks=marks
                )
            )
    return params


@pytest.mark.parametrize("case, value", _interp_params())
def test_interp_gives_a_valid_curve(case, value):
    model = shared_fit(case)
    rules = COUNTING_RULES if case.interface.startswith("counting") else RULES
    functions = _interp_functions(case, model)
    assert functions, case.name
    for fname, event in functions:
        c = replace(case, call_kwargs={**case.call_kwargs, "interp": value})
        values = np.asarray(call(c, model, fname, case.x, event=event), float)
        # Documented: an interpolated curve is NaN outside the range of
        # the data, and the jumps are NaN before the first failure.
        check_valid(fname, values[~np.isnan(values)], rules[fname])
        if fname in case.jump_functions:
            continue
        # At its own step times every curve is the step estimate.
        knots = _step_times(case, model, event)
        Z = None
        if case.interface in WITH_COVARIATES:
            Z = case.Z[0]
        step = replace(
            case, call_kwargs={**case.call_kwargs, "interp": "step"}
        )
        np.testing.assert_allclose(
            np.asarray(call(c, model, fname, knots, Z, event), float),
            np.asarray(call(step, model, fname, knots, Z, event), float),
            rtol=1e-10,
            atol=1e-12,
            err_msg=f"{fname}(interp={value!r}) at the step times",
        )


@pytest.mark.parametrize("case", cases_for("interp_refused"))
def test_unknown_interp_is_refused(case):
    model = shared_fit(case)
    for fname, event in _interp_functions(case, model):
        c = replace(case, call_kwargs={**case.call_kwargs, "interp": "bogus"})
        with pytest.raises(ValueError):
            call(c, model, fname, case.x, event=event)


# ---------------------------------------------------------------------------
# The covariance option, robust=
# ---------------------------------------------------------------------------
def _takes_robust(dotted):
    method = getattr(_resolve(dotted), "covariance", None)
    if not callable(method):
        return False
    try:
        return "robust" in inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False


def test_every_model_with_a_robust_covariance_is_swept():
    takes = {c.model_class for c in CASES if _takes_robust(c.model_class)}
    assert takes == set(ROBUST_COVARIANCE), takes ^ set(ROBUST_COVARIANCE)


@pytest.mark.parametrize("robust", [True, False], ids=["robust", "model"])
@pytest.mark.parametrize("case", cases_for("covariance_robust"))
def test_robust_option_gives_a_consistent_covariance(case, robust):
    skip_without_finite_maximum(case)
    model = shared_fit(case)
    cov = np.asarray(model.covariance(robust=robust), float)
    kept = ~np.isnan(np.diag(cov))
    cov = cov[np.ix_(kept, kept)]
    assert np.all(np.isfinite(cov))
    np.testing.assert_allclose(cov, cov.T, rtol=0, atol=1e-12)
    assert np.linalg.eigvalsh(cov).min() >= -1e-10 * max(
        1.0, np.abs(cov).max()
    )
    se = np.asarray(model.standard_errors(robust=robust), float)
    np.testing.assert_allclose(se[kept], np.sqrt(np.diag(cov)), rtol=1e-12)
    table = model.summary(robust=robust)
    np.testing.assert_allclose(
        np.asarray(table["se(coef)"], float)[kept], se[kept], rtol=1e-12
    )
    # The default is one of the two, the same in all three methods
    default = inspect.signature(model.covariance).parameters["robust"]
    for name in ("standard_errors", "summary"):
        param = inspect.signature(getattr(model, name)).parameters["robust"]
        assert param.default == default.default, name


# ---------------------------------------------------------------------------
# Estimation options
# ---------------------------------------------------------------------------
def _estimator_params():
    params = []
    for param in cases_for("estimators"):
        case = param.values[0]
        for option, values in case.estimators.items():
            for value in values:
                marks = list(param.marks)
                key = f"estimators[{option}={value}]"
                if key in case.xfail:
                    marks.append(
                        pytest.mark.xfail(strict=True, reason=case.xfail[key])
                    )
                params.append(
                    pytest.param(
                        case,
                        option,
                        value,
                        id=f"{case.name}-{option}={value}",
                        marks=marks,
                    )
                )
    return params


def _check_model(case, model):
    """test_bounds' checks: valid values, monotone in time, at each
    covariate row (as one vector for every time)."""
    if case.interface == "bivariate" and "cdf" not in case.functions:
        # (a vine has no joint CDF or sf: its density)
        values = np.asarray(model.pdf(case.x), float)
        check_valid("pdf", values, (0.0, np.inf, 0))
        return
    if case.interface == "bivariate":
        X = case.x[:5]  # each coordinate rises along these
        at = case.call_kwargs
        cdf = np.asarray(model.cdf(X, **at), float)
        check_valid("cdf", cdf, (0.0, 1.0, 1))
        sf = np.asarray(model.sf(X, **at), float)
        check_valid("sf", sf, (0.0, 1.0, -1))
        return
    rules = COUNTING_RULES if case.interface.startswith("counting") else RULES
    rows = [None] if case.Z is None else list(case.Z)
    for z in rows:
        for fname, event in [(f, None) for f in case.functions] + [
            (f, e) for f in case.event_functions for e in case.events
        ]:
            x = Q_PROBS if fname == "qf" else case.x
            values = np.asarray(call(case, model, fname, x, z, event), float)
            if fname in case.jump_functions:
                values = values[~np.isnan(values)]
            check_valid(fname, values, rules[fname])


@pytest.mark.parametrize("case, option, value", _estimator_params())
def test_estimation_option_gives_a_valid_model(case, option, value):
    model = refit(case, {**case.data(), option: value})
    _check_model(case, model)


def _agreement_params():
    params = []
    for param in cases_for("estimators_agree"):
        case = param.values[0]
        for option in case.estimators:
            marks = list(param.marks)
            key = f"estimators_agree[{option}]"
            if key in case.xfail:
                marks.append(
                    pytest.mark.xfail(strict=True, reason=case.xfail[key])
                )
            params.append(
                pytest.param(
                    case, option, id=f"{case.name}-{option}", marks=marks
                )
            )
    return params


def _summary(case, model):
    """The functions the estimators are compared on: probabilities
    absolutely, a cumulative intensity relatively."""
    if case.interface == "bivariate" and "cdf" in case.functions:
        return {"cdf": np.asarray(model.cdf(case.x), float)}, False
    if case.interface == "bivariate":
        # (a vine has no joint CDF: its density, relatively)
        return {"pdf": np.asarray(model.pdf(case.x), float)}, True
    if "sf" in case.functions:
        return {
            "sf": np.asarray(call(case, model, "sf", case.x), float)
        }, False
    out = {}
    for fname, event in [(f, None) for f in case.functions] + [
        (f, e) for f in case.event_functions for e in case.events
    ]:
        if fname in ("cif", "mcf"):
            out[f"{fname}[{event}]"] = np.asarray(
                call(case, model, fname, case.x, event=event), float
            )
    return out, case.interface.startswith("counting")


@pytest.mark.parametrize("case, option", _agreement_params())
def test_estimation_options_agree_on_a_large_sample(case, option):
    data = case.large(shared_fit(case))
    values = case.estimators[option] + case.estimators_large.get(option, ())
    fits = {v: refit(case, {**data, option: v}) for v in values}
    ref_value = values[0]
    ref, relative = _summary(case, fits[ref_value])
    for value, model in fits.items():
        got, _ = _summary(case, model)
        for key in ref:
            if relative:
                np.testing.assert_allclose(
                    got[key],
                    ref[key],
                    rtol=0.05,
                    atol=0.05,
                    err_msg=f"{option}={value!r} vs {ref_value!r}: {key}",
                )
            else:
                np.testing.assert_allclose(
                    got[key],
                    ref[key],
                    rtol=0,
                    atol=case.estimators_atol,
                    err_msg=f"{option}={value!r} vs {ref_value!r}: {key}",
                )


# ---------------------------------------------------------------------------
# One name, meaning and default per option (principle 21)
# ---------------------------------------------------------------------------
def _resolve(dotted):
    module, _, name = dotted.rpartition(".")
    return getattr(importlib.import_module(module), name)


def _signatures(models_only=False):
    """(owner, method, parameters) for every public method of every
    registered model class and (unless ``models_only``) fitter; read
    from the classes, without fitting anything."""
    owners = {}
    for case in CASES:
        dotted = (case.model_class,)
        if not models_only:
            dotted += case.fitters
        for obj in map(_resolve, dotted):
            cls = obj if isinstance(obj, type) else type(obj)
            owners.setdefault(cls.__name__.rstrip("_"), obj)
    out = []
    for owner, obj in sorted(owners.items()):
        for name in dir(obj):
            if name.startswith("_"):
                continue
            method = getattr(obj, name, None)
            if not callable(method) or isinstance(method, type):
                continue
            try:
                params = list(inspect.signature(method).parameters.values())
            except (TypeError, ValueError):
                continue
            if params and params[0].name == "self":
                params = params[1:]  # a method read from its class
            out.append((owner, name, params))
    return out


_TIME_FUNCTIONS: tuple[str, ...] = (
    "sf",
    "ff",
    "df",
    "hf",
    "Hf",
    "cif",
    "iif",
    "mcf",
    "cb",
)
_TIME_FUNCTIONS += ("cif_cb", "mcf_cb", "band")
_TIME_FUNCTIONS += ("iif_cb", "mtbf", "mtbf_cb")


def _default_is(name, value, own=None, methods=None):
    # ``own``: documented exceptions, {class name suffix: its default};
    # ``methods``: those of one method on every class, {method: default}.
    own = own or {}
    methods = methods or {}

    def check(sigs):
        return [
            f"{o}.{m}({name}={p.default!r})"
            for o, m, ps in sigs
            for p in ps
            if p.name == name
            and p.default != value
            and not (m in methods and p.default == methods[m])
            and not any(
                o.endswith(k) and p.default == v for k, v in own.items()
            )
        ]

    return check


def _spelled(*names):
    """Offenders when more than one of ``names`` is used: every use of
    the less common spellings."""

    def check(sigs):
        uses = {n: [] for n in names}
        for o, m, ps in sigs:
            for p in ps:
                if p.name in uses:
                    uses[p.name].append(f"{o}.{m}")
        used = [n for n in names if uses[n]]
        if len(used) < 2:
            return []
        return [f"{n}: {sorted(set(uses[n]))}" for n in used]

    return check


def _level_name(sigs):
    # The level of an interval is alpha_ci (0.05), never a confidence.
    out = [
        f"{o}.{m}(confidence=...)"
        for o, m, ps in sigs
        for p in ps
        if p.name in ("confidence", "confidence_level", "conf_level", "level")
    ]
    return out + _default_is("alpha_ci", 0.05)(sigs)


def _first_argument(methods, name, own=()):
    # ``own``: documented exceptions, "Class.method" with no such argument.
    def check(sigs):
        return [
            f"{o}.{m}({ps[0].name}, ...)"
            for o, m, ps in sigs
            if m in methods
            and ps
            and ps[0].name not in (name, "args")
            and f"{o}.{m}" not in own
        ]

    return check


def _covariates_second(sigs):
    # Covariates are Z, right after the times (or the size of a draw). The
    # two-clock fits took covariates after their methods had arguments by
    # position (on= of cb, rate= of random), so there Z is by name only.
    by_name = ("EquivalenceModel",)
    out = []
    for o, m, ps in sigs:
        names = [p.name for p in ps]
        if o in by_name and all(
            p.kind is p.KEYWORD_ONLY for p in ps if p.name == "Z"
        ):
            continue
        if m in _TIME_FUNCTIONS + ("random", "qf") and "Z" in names:
            if names.index("Z") != 1:
                out.append(f"{o}.{m}({', '.join(names[:3])}, ...)")
    return out


def _how(sigs):
    # how= is the estimation method, defaulting to maximum likelihood. A
    # copula's default is the two-stage inference-functions-for-margins
    # estimate (documented; MLE is the joint alternative), and the
    # non-parametric competing risks' is its Kaplan-Meier survival (its
    # how= names an estimator). The panel-count models choose between the
    # likelihood and the pseudo-likelihood ("MLE" / "pseudo"); the
    # regression's default is the pseudo-likelihood, whose profile is
    # concave with an exact baseline (recorded in DECISIONS.md).
    own = {
        "Copula": "IFM",
        # (a vine of pair-copulas, likewise)
        "VineFitter": "IFM",
        "CompetingRisks": "Kaplan-Meier",
        "PanelCountRegression": "pseudo",
        "CauseSpecificPanelCountRegression": "pseudo",
    }
    return [
        f"{o}.{m}(how={p.default!r})"
        for o, m, ps in sigs
        for p in ps
        if p.name == "how"
        and p.default != "MLE"
        and not any(o.endswith(k) and p.default == v for k, v in own.items())
    ]


CONVENTIONS = {
    # The Cox summary's level defaults to None: 0.05, or a Firth fit's own
    # level, whose profile-likelihood intervals were found at fit time (and
    # so on the models of sampled cohorts, which have it from that class).
    "alpha_ci": (
        "the level of an interval is alpha_ci=0.05",
        lambda sigs: [
            o
            for o in _level_name(sigs)
            if o
            not in (
                "SemiParametricRegressionModel.summary(alpha_ci=None)",
                "CaseCohortModel.summary(alpha_ci=None)",
                "NestedCaseControlModel.summary(alpha_ci=None)",
            )
        ],
    ),
    "bound": (
        "bound= defaults to 'two-sided'",
        _default_is("bound", "two-sided"),
    ),
    # The non-parametric competing risks' cb bounds one cause's cumulative
    # incidence by default, its natural quantity (documented, #728).
    "on": (
        "on= defaults to 'sf'",
        _default_is(
            "on",
            "sf",
            own={
                "CompetingRisks": "cif",
                # its regression counterpart, likewise
                "ParametricCompetingRisksRegression": "cif",
                "CompetingRisksProportionalHazards": "cif",
                "DiscreteTimeCompetingRisksModel": "cif",
                "CompetingRisksFrailty": "cif",
                # and the Fine-Gray model, a regression on one cause's
                # cumulative incidence
                "FineGrayModel": "cif",
                # Counts of repeat events have no survival function: the
                # bounds along a schedule are on the expected count.
                "ProportionalIntensityModel": "cif",
                "CauseSpecificProportionalIntensity": "cif",
                # The Bayesian fits of the same models, for the same
                # reasons: a process's cri takes 'cif', 'iif' or 'mtbf'
                # only, and a competing-risks regression's natural
                # quantity is the incidence.
                "BayesianRecurrence": "cif",
                "BayesianProportionalIntensity": "cif",
                "BayesianCauseSpecific": "cif",
                "BayesianCompetingRisksRegression": "cif",
                # and one campaign's, on the next failure
                "BayesianJelinskiMoranda": "next_failure_sf",
                "BayesianLittlewoodVerrall": "next_failure_sf",
            },
            # bound_check checks a bound on a parameter unless it is asked
            # for a function's (#2004)
            methods={"bound_check": "param"},
        ),
    ),
    "interp": ("interp= defaults to 'step'", _default_is("interp", "step")),
    "seed": (
        "the random-number argument has one spelling",
        _spelled("random_state", "seed"),
    ),
    "resamples": (
        "the number of bootstrap resamples has one spelling",
        _spelled("n_boot", "B"),
    ),
    "ties": (
        "Cox's tie-handling option has one spelling",
        _spelled("method", "tie_method"),
    ),
    "time": (
        "the times are the first argument, x",
        # (the Jelinski-Moranda and the Littlewood-Verrall model's MTBF is
        # the one at the end of testing, mtbf(): it takes no times)
        _first_argument(
            _TIME_FUNCTIONS,
            "x",
            own=(
                "JelinskiMorandaModel.mtbf_cb",
                "LittlewoodVerrallModel.mtbf_cb",
            ),
        ),
    ),
    "quantile": (
        "the probabilities of qf are the first argument, p",
        _first_argument(("qf", "quantile_cb"), "p"),
    ),
    "cause": (
        "the cause of a per-cause prediction is event=",
        _spelled("event", "cause"),
    ),
    "Z": ("covariates are Z, the second argument", _covariates_second),
    "how": (
        "how= is the estimation method, default 'MLE' where there is a "
        "likelihood",
        _how,
    ),
    # The choice between the robust (sandwich) and the model-based
    # covariance is robust=, off by default; the Fine-Gray model's is on,
    # as R's cmprsk::crr reports it (documented, 0.27).
    "robust": (
        "robust= chooses the robust covariance, default False",
        # (and a landmark supermodel's, whose stacked rows repeat units)
        _default_is(
            "robust", False, own={"FineGrayModel": True, "LandmarkCox": True}
        ),
    ),
    "id column": (
        "the item-id column of a data frame has one spelling",
        _spelled("i_col", "id_col"),
    ),
}


def _convention_params():
    params = []
    for key in CONVENTIONS:
        marks = []
        if key in KNOWN_INCONSISTENCIES:
            marks.append(
                pytest.mark.xfail(
                    strict=True, reason=KNOWN_INCONSISTENCIES[key]
                )
            )
        params.append(pytest.param(key, id=key, marks=marks))
    return params


# Conventions of the prediction API, read on the fitted models only: a
# fitter's own distribution functions take the parameters as arguments
# (Weibull.qf(u, alpha, beta)), a layer of its own.
_MODEL_API = ("time", "quantile", "Z")


@functools.cache
def _all_signatures(models_only):
    return _signatures(models_only)


@pytest.mark.parametrize("key", _convention_params())
def test_option_convention(key):
    what, check = CONVENTIONS[key]
    sigs = _all_signatures(key in _MODEL_API)
    if key == "ties":
        # "method" means other things elsewhere (a bound's or an
        # estimator's method); the tie option is Cox's.
        sigs = [
            s
            for s in sigs
            if s[0] in ("CoxPH", "CompetingRisksProportionalHazards")
        ]
        # A Cox entry point that takes tie_method as well uses "method"
        # for something else: CoxPH.fit_case_cohort's estimator
        # (method="prentice", "self-prentice" or "barlow", as R's cch).
        sigs = [
            (
                (o, m, [p for p in ps if p.name != "method"])
                if any(p.name == "tie_method" for p in ps)
                else (o, m, ps)
            )
            for o, m, ps in sigs
        ]
        # CoxPH.fit_bayes's (and fit_bayes_from_df's) "method" chooses
        # the engine ("auto", "grid" or "laplace"), not the ties, which
        # are its tie_method.
        sigs = [
            (
                (o, m, [p for p in ps if p.name != "method"])
                if m in ("fit_bayes", "fit_bayes_from_df")
                else (o, m, ps)
            )
            for o, m, ps in sigs
        ]
        # The "method" of a bound (this class is its own model) is how it
        # is found.
        sigs = [s for s in sigs if s[1] not in ("cb", "param_cb")]
    if key == "cause":
        sigs = [s for s in sigs if s[1] in _TIME_FUNCTIONS + ("mcf_cb",)]
    offenders = check(sigs)
    assert not offenders, f"{what}; not so in: {offenders}"


# ---------------------------------------------------------------------------
# Refusals name the fitter called, and a model without its data offers only
# the bounds it can run (#1693)
# ---------------------------------------------------------------------------
def _refusal(call):
    with pytest.raises(ValueError) as error:
        call()
    return str(error.value)


def _regression_data():
    import surpyval as sp

    rng = np.random.default_rng(1)
    x = sp.Weibull.random(60, 10, 2, random_state=rng)
    Z = rng.standard_normal((60, 1))
    return x, Z, np.repeat(np.arange(12), 5)


@pytest.mark.parametrize(
    "fitter",
    [
        "WeibullFrailty",
        "CoxFrailty",
        "BuckleyJames",
        "RankAFT",
        "QuantileRegression",
        "ProportionalOdds",
        "IntervalCoxPH",
    ],
)
def test_issue_1693_a_regression_refusal_names_the_fitter(fitter):
    import pickle

    import surpyval as sp

    x, Z, groups = _regression_data()
    kwargs = {"groups": groups} if "Frailty" in fitter else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = getattr(sp, fitter).fit(x=x, Z=Z, **kwargs)
    for each in (model, pickle.loads(pickle.dumps(model))):
        assert each._bound_label == fitter
        if fitter == "QuantileRegression":
            call = lambda: each.cb(5.0, Z[:1], method="exact")  # noqa: E731
            name = "cb"
        else:
            first = (
                list(each.parameter_names)[0]
                if hasattr(each, "parameter_names")
                else 0
            )
            call = lambda: each.param_cb(first, method="exact")  # noqa: E731
            name = "param_cb"
        message = _refusal(call)
        assert f"{fitter}.{name} has no exact bound" in message
        assert "Model." not in message


def _no_data_models():
    import surpyval as sp

    X = np.array([30.0, 49, 82, 90, 96, 125, 151, 172, 199, 236])
    return {
        "restored MLE": sp.Parametric.from_dict(sp.Weibull.fit(X).to_dict()),
        "restored MPP": sp.Parametric.from_dict(
            sp.Weibull.fit(X, how="MPP").to_dict()
        ),
        "from_params": sp.Weibull.from_params([100.0, 2.0]),
    }


def test_issue_1693_a_parametric_model_without_data_offers_what_it_runs():
    models = _no_data_models()
    restored = models["restored MLE"]
    # The Wald bound, from the stored covariance, is the one it runs ...
    for name, args in (
        ("param_cb", ("beta",)),
        ("cb", (100.0,)),
        ("quantile_cb", (0.1,)),
    ):
        method = getattr(restored, name)
        assert np.all(np.isfinite(method(*args, method="wald")))
        assert _refusal(lambda: method(*args, method="nonsense")).endswith(
            f"Weibull.{name} offers 'wald'."
        )
        # ... and every bound computed from the data is refused, saying so
        for kind in ("lr", "bootstrap", "bca", "exact"):
            message = _refusal(lambda: method(*args, method=kind))
            assert message.startswith(
                f"'method' must be 'wald'; got {kind!r}."
            )
            assert "restored from a dict saved without its data" in message
            assert message.endswith(
                "Use method='wald' (the default), from the stored covariance."
            )
    # With no covariance either, no method runs, and each call says so
    # and what to do (fit to the data, or save with the data).
    for label in ("restored MPP", "from_params"):
        model = models[label]
        for method in (None, "wald", "lr", "bootstrap", "nonsense"):
            message = _refusal(lambda: model.param_cb("beta", method=method))
            assert "has no bound here" in message
            assert "Weibull.fit(x)" in message
            # (saving the data gives a probability-plotting fit its
            # bounds; a model built from parameters has no data to save)
            assert ("to_dict(with_data=True)" in message) == (
                label == "restored MPP"
            )
        for name, args in (("cb", (100.0,)), ("quantile_cb", (0.1,))):
            message = _refusal(lambda: getattr(model, name)(*args))
            assert "Weibull.fit(x)" in message
            assert "pivotal" not in message


def test_issue_1693_a_regression_without_data_offers_what_it_runs():
    import surpyval as sp

    x, Z, _ = _regression_data()
    # (some units still running: a cure fit to failures alone has no
    # maximum, and is refused)
    end = 12.0
    c = (x > end).astype(int)
    x = np.minimum(x, end)
    for fitter in (sp.WeibullPH, sp.WeibullMixtureCure):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = fitter.fit(x=x, c=c, Z=Z)
        name = list(model.parameter_names)[-1]
        label = model._bound_label
        # with_params: no likelihood or covariance, so every method is
        # refused by one message naming the fix (it was an AttributeError
        # for the mixture cure's Wald bound).
        bare = model.with_params(model.params)
        for method in ("wald", "lr", "bootstrap", "bca", "nonsense"):
            message = _refusal(lambda: bare.param_cb(name, method=method))
            assert "built from parameters" in message
            assert f"{label}.fit(...)" in message
        # restored from a dict: the Wald bound from the stored covariance
        restored = type(model).from_dict(model.to_dict())
        wald_problem = getattr(restored, "_wald_problem", lambda: None)()
        for kind in ("lr", "bootstrap", "bca", "nonsense"):
            message = _refusal(lambda: restored.param_cb(name, method=kind))
            if wald_problem is not None:
                # (here the mixture's share that can fail is at its limit:
                # no bound runs, and it says so, not "use the Wald")
                assert "has no bound here: its Wald bound is refused" in (
                    message
                )
                assert "refit the model to its data" in message
            elif kind == "nonsense":
                assert message.endswith(f"{label}.param_cb offers 'wald'.")
            else:
                assert "a model restored from a dict does not keep" in message


def test_issue_1693_fitted_models_still_offer_their_bounds():
    # The data check must not take a fitted model for one without data:
    # the recurrent frailty models have no ``res``, and keep 'lr'.
    import surpyval as sp
    from surpyval.recurrent import JointFrailty

    truth = JointFrailty.from_params((10.0, 1.2), (20.0, 1.5), 0.5, 1.0)
    joint = JointFrailty.fit(**truth.random(150, end=15.0, random_state=3))
    assert np.all(np.isfinite(joint.param_cb("alpha", method="lr")))
    x, Z, _ = _regression_data()
    model = sp.WeibullPH.fit(x=x, Z=Z)
    name = list(model.parameter_names)[-1]
    for kwargs in (
        dict(method="lr"),
        dict(method="bootstrap", n_boot=5, random_state=0),
    ):
        assert np.all(np.isfinite(model.param_cb(name, **kwargs)))


def test_issue_1693_refusals_without_data_name_a_fix_that_works():
    import surpyval as sp

    X = np.array([30.0, 49, 82, 90, 96, 125, 151, 172, 199, 236])
    # A weibayes model is itself the bound: it says so, not "refit".
    weibayes = sp.weibayes([30.0, 49, 82], [1, 1, 1], beta=2)
    message = _refusal(lambda: weibayes.param_cb("alpha"))
    assert "weibayes model is itself the bound" in message
    # A least-squares fit restored without its data: its case bootstrap
    # (#1699) needs them, so saving them is a fix, as fitting by maximum
    # likelihood is; a model built from parameters has no data to save.
    mse = sp.Parametric.from_dict(sp.Weibull.fit(X, how="MSE").to_dict())
    for refused in (lambda: mse.param_cb("alpha"), lambda: mse.cb(100.0)):
        message = _refusal(refused)
        assert "by maximum likelihood, Weibull.fit(x)" in message
        assert "to_dict(with_data=True)" in message
    saved = sp.Parametric.from_dict(
        sp.Weibull.fit(X, how="MSE").to_dict(with_data=True)
    )
    assert np.all(
        np.isfinite(
            saved.param_cb(
                "alpha", method="bootstrap", n_boot=5, random_state=0
            )
        )
    )
    built = sp.Weibull.from_params([100.0, 2.0])
    assert "to_dict(with_data=True)" not in _refusal(
        lambda: built.param_cb("alpha")
    )


def test_issue_1693_frailty_label_is_the_fitter_called():
    import surpyval as sp

    x, Z, groups = _regression_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.Frailty(sp.Weibull, family="lognormal").fit(
            x=x, Z=Z, groups=groups
        )
    assert model._bound_label == "Frailty(Weibull, family='lognormal')"
    message = _refusal(lambda: model.param_cb("alpha", method="exact"))
    assert "Frailty(Weibull, family='lognormal').param_cb" in message


@pytest.mark.parametrize(
    "fitter", ["IntervalCoxPH", "ProportionalOdds", "WeibullFrailty"]
)
def test_issue_1693_followup_a_restored_model_lists_what_it_runs(fitter):
    # Follow-up to #1693: a model restored from a dict runs the Wald bound
    # alone (from its stored covariance), and lists that alone; the
    # bounds computed from the data are refused for want of them. A
    # bound it has not even when fitted keeps its own reason.
    import surpyval as sp

    x, Z, groups = _regression_data()
    kwargs = {"groups": groups} if "Frailty" in fitter else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = getattr(sp, fitter).fit(x=x, Z=Z, **kwargs)
    name = list(model.parameter_names)[-1]
    import pickle

    restored = type(model).from_dict(model.to_dict())
    # (a pickled restored model is the same)
    restored = pickle.loads(pickle.dumps(restored))
    # (it runs; a frailty variance at 0 has the Wald interval nan)
    assert np.shape(restored.param_cb(name, method="wald")) == (2,)
    assert _refusal(
        lambda: restored.param_cb(name, method="nonsense")
    ).endswith(f"{fitter}.param_cb offers 'wald'.")
    message = _refusal(lambda: restored.param_cb(name, method="lr"))
    assert "computed from the data" in message
    assert message.endswith("from the stored covariance.")
    message = _refusal(lambda: restored.param_cb(name, method="bootstrap"))
    # (each has a bootstrap since #1633: computed from the data)
    assert "computed from the data" in message
    assert "'method' must be 'wald'" in _refusal(
        lambda: restored.param_cb(name, method="bca")
    )
    # With no covariance either (built with with_params, or restored from
    # a fit that had none), nothing runs: every call says so, naming only
    # the bounds the model has.
    bare = []
    if hasattr(model, "with_params"):
        bare.append(model.with_params(model.params))
    if fitter == "WeibullFrailty":
        # (a frailty fit restored from a dict that had no covariance)
        # (nor the record of which of its entries are nan)
        saved = model.to_dict()
        saved.pop("covariance")
        saved.pop("non_finite", None)
        bare.append(type(model).from_dict(saved))
    for each in bare:
        for method in ("wald", "lr", "nonsense"):
            message = _refusal(lambda: each.param_cb(name, method=method))
            assert f"{fitter}.param_cb has no bound here." in message
            assert "refit the model to its data" in message
            assert "bootstrap" in message


def test_issue_1693_followup_restored_rmst_cb_lr_says_it_needs_data():
    import surpyval as sp

    x, Z, _ = _regression_data()
    model = sp.WeibullPH.fit(x=x, Z=Z)
    assert np.all(np.isfinite(model.rmst_cb(5.0, Z[:1], method="lr")))
    restored = type(model).from_dict(model.to_dict())
    message = _refusal(lambda: restored.rmst_cb(5.0, Z[:1], method="lr"))
    assert "computed from the data" in message
    assert np.all(np.isfinite(restored.rmst_cb(5.0, Z[:1], method="wald")))


def _open_now():
    """This thread's open warning blocks, as :func:`_open_blocks` gives
    them, without the filters that have none open; and the other warning
    filters (a block's thread-local filter, once added, stays in the list
    for good, switched off)."""
    from surpyval.utils.warnings import _open_blocks, _ThreadSwitch

    logs, switches = _open_blocks()
    on = {switch: blocks for switch, blocks in switches.items() if blocks}
    others = [
        f for f in warnings.filters if not isinstance(f[1], _ThreadSwitch)
    ]
    return logs, on, others


def _alarm_now():
    """Deliver the time limit's alarm here and now: Python runs the
    handler as the call that sent it returns, in this frame."""
    import signal

    signal.raise_signal(signal.SIGALRM)
    raise AssertionError("the alarm did not stop the call where it was sent")


def _stop_inside(monkeypatch, name, method):
    """Make the warnings module's ``name`` (one of its functions, or a
    builtin it calls) deliver the alarm the first time it is called from
    ``method``, a warning block's ``__enter__`` or ``__exit__`` (directly,
    or through the helpers it calls)."""
    import builtins

    from surpyval.utils import warnings as module

    original = module.__dict__.get(name, getattr(builtins, name, None))
    stopped = []

    def stopping(*args, **kwargs):
        frame = sys._getframe(1)
        while frame is not None and not stopped:
            if frame.f_code is method.__code__:
                stopped.append(True)
                _alarm_now()
            frame = frame.f_back
        return original(*args, **kwargs)

    monkeypatch.setattr(module, name, stopping, raising=False)


def _blocks_left_open(where, monkeypatch):
    """The call the alarm stops: it opens the package's warning blocks
    and numpy's errstate, as the bound methods do, and is stopped at
    ``where``, a place that leaves something open."""
    from surpyval.utils.warnings import (
        _thread_filter,
        collecting_warnings,
        ignoring_warnings,
    )

    places = {
        # a collecting block's list registered, its filter not yet on
        "collecting enter, list registered": (
            "_switch_for",
            collecting_warnings.__enter__,
        ),
        # its list registered and its "always" filter on, the interpreter
        # not yet told
        "collecting enter, filter on": (
            "_filters_changed",
            collecting_warnings.__enter__,
        ),
        # an inner ignoring block's "ignore" filter on
        "ignoring enter, filter on": (
            "_filters_changed",
            _thread_filter.__enter__,
        ),
        # an ignoring block's exit, before it switched its filter off
        "ignoring exit, filter still on": ("range", _thread_filter.__exit__),
        # a collecting block's exit, before it took its list out
        "collecting exit, list still registered": (
            "len",
            collecting_warnings.__exit__,
        ),
    }
    if where in places:
        _stop_inside(monkeypatch, *places[where])
        with collecting_warnings(), np.errstate(all="ignore"):
            with ignoring_warnings():
                pass
    elif where == "catch_warnings enter, hooks swapped":
        # the standard block, its __enter__ done and its __exit__ not run
        warnings.catch_warnings(record=True).__enter__()
        warnings.simplefilter("ignore")
        _alarm_now()
    elif where == "errstate enter, numpy's state set":
        np.errstate(all="ignore").__enter__()
        _alarm_now()
    raise AssertionError(f"the call ended without the alarm ({where})")


@pytest.mark.skipif(
    not hasattr(__import__("signal"), "SIGALRM"), reason="needs SIGALRM"
)
@pytest.mark.parametrize(
    "where",
    [
        "collecting enter, list registered",
        "collecting enter, filter on",
        "ignoring enter, filter on",
        "ignoring exit, filter still on",
        "collecting exit, list still registered",
        "catch_warnings enter, hooks swapped",
        "errstate enter, numpy's state set",
    ],
)
def test_time_limit_puts_back_what_the_stopped_call_left_open(
    where, monkeypatch
):
    """The probes' time limit stops a call at whatever line it has
    reached, often inside a warning block's ``__enter__`` or ``__exit__``:
    whatever the alarm left open is put back, so the warnings raised
    after it are seen (the 0.33 release run's part 7 on Python 3.12).
    The alarm is delivered at each such place in turn (a timer can land
    anywhere, so it is not one here), through the handler the limit
    installs."""
    import signal

    blocks = _open_now()
    errors = np.geterr()
    shown = (warnings.showwarning, warnings._showwarnmsg_impl)
    handler = signal.getsignal(signal.SIGALRM)
    with pytest.raises(_StillComputing):
        with _time_limit(60):
            _blocks_left_open(where, monkeypatch)
    monkeypatch.undo()
    assert _open_now() == blocks
    assert np.geterr() == errors
    assert (warnings.showwarning, warnings._showwarnmsg_impl) == shown
    assert signal.getsignal(signal.SIGALRM) == handler
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
    with pytest.warns(UserWarning, match="still seen"):
        warnings.warn("still seen", UserWarning)


@pytest.mark.skipif(
    not hasattr(__import__("signal"), "SIGALRM"), reason="needs SIGALRM"
)
def test_time_limit_alarm_at_its_own_edges(monkeypatch):
    """The limit's alarm landing on the limit's own edges: in
    ``__exit__``, once the block has finished, it is too late and does
    nothing (a finished call is not reported as still running, and the
    block's result or error stands); in ``__enter__``, just after the
    timer is set, it stops the block before it starts, and the limit
    puts its handler back."""
    import signal

    handler = signal.getsignal(signal.SIGALRM)

    # the handler run as __exit__ begins (where Python first checks for
    # a signal on entering it), before the limit is told the block ended
    def tracer(frame, event, arg):
        if event == "call" and frame.f_code is _time_limit.__exit__.__code__:
            frame.f_locals["self"]._stop(signal.SIGALRM, frame)

    limit = _time_limit(60)
    before = sys.gettrace()
    sys.settrace(tracer)
    try:
        with limit:
            pass
    finally:
        sys.settrace(before)
    assert not limit._fired

    # ... and as the timer is cancelled, the block having raised
    cancel = signal.setitimer

    def late(which, seconds, *interval):
        if seconds == 0:
            signal.raise_signal(signal.SIGALRM)
        return cancel(which, seconds, *interval)

    monkeypatch.setattr(signal, "setitimer", late)
    with pytest.raises(ValueError, match="refused"):
        with _time_limit(60):
            raise ValueError("refused")
    monkeypatch.undo()

    # the alarm as the timer is set: the block does not run
    ran = []

    def early(which, seconds, *interval):
        cancel(which, seconds, *interval)
        if seconds:
            _alarm_now()

    monkeypatch.setattr(signal, "setitimer", early)
    with pytest.raises(_StillComputing):
        with _time_limit(60):
            ran.append(True)
    monkeypatch.undo()
    assert not ran
    assert signal.getsignal(signal.SIGALRM) == handler
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)


def _region_made_anew(times, shape=1.5, held=()):
    from surpyval.univariate.regression._likelihood_ratio import (
        LikelihoodRegion,
    )

    def neg_ll(theta):
        return float(np.sum((times / theta[0]) ** shape))

    return LikelihoodRegion(
        neg_ll, [2.0], ["alpha"], [(0, None)], set(held), np.eye(1)
    )


def test_a_likelihood_made_anew_is_the_same_question_only_if_it_is():
    """The probes of the spellings read one search's answer for a region that
    each call makes anew (``kept.MADE_ANEW``): only where it is one of the
    same likelihood, to the last bit of what that reads."""
    held = Kept().held
    times = np.array([1.0, 2.0, 4.0])
    first = token(_region_made_anew(times), held)
    assert first == token(_region_made_anew(times.copy()), held)
    last_bit = times.copy()
    last_bit[1] = np.nextafter(2.0, 3.0)
    for other in (
        _region_made_anew(last_bit),
        _region_made_anew(times, shape=1.25),
        _region_made_anew(times, held=(0,)),
    ):
        assert first != token(other, held)
    # what the searches keep is no part of it, but a function given to them is
    searched, given = _region_made_anew(times), _region_made_anew(times)
    searched._lr_kept = {"found": 1.0}
    assert first == token(searched, held)
    given._lr_edge_scale = lambda *edge: 1.0
    assert first != token(given, held)
    # one seen before is itself, whatever its searches left on it since
    region = _region_made_anew(times)
    before = token(region, held)
    region.found = 1.0
    assert token(region, held) == before
    assert token(region, Kept().held) != before
