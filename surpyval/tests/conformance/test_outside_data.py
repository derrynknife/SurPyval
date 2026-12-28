"""Behaviour outside the data (principle 11, #379).

A parametric model is defined everywhere by its formula. An estimate with
no formula for its shape -- a step estimate, a semi-parametric baseline --
has nothing to say outside the observed times, so what it gives there is a
convention, documented and the same for all of the model's functions:

- before the first time it is at its start: ``sf`` 1, and ``ff``, ``Hf``,
  a cumulative incidence ``cif`` and a mean cumulative function ``mcf`` 0
  (at time 0 for an estimate whose hazard acts from time 0,
  ``STARTS_AT_ZERO``);
- after the last time it either holds its value at the last time (the
  single-event estimates, ``"hold"``) or is NaN (the recurrent mean
  cumulative functions, ``"nan"``; see "Recurrent Event Analysis");
- a step-baseline Cox model's ``hf`` (``HF_ZERO_AFTER``), the baseline's
  increment, is 0 strictly after the last time, where ``Hf`` is flat
  (#1623).

``RULES`` gives each data-bounded case its convention. A case that behaves
as data-bounded -- its curve changes within the data but is exactly flat,
or NaN, from the last time on -- but is not listed fails
``test_data_bounded_cases_are_listed``, so a new step estimator is not
skipped silently.

A non-parametric estimate can also be given an explicit support with
``set_support(lower, upper)``: every function is then at its start from
``lower`` to its first time, carries its value at the last time to
``upper``, and is NaN outside ``[lower, upper]``, and so are its
confidence bounds. Every case in ``RULES`` has it, except the
semi-parametric ones in ``WITHOUT_SET_SUPPORT``.
"""

import copy
import warnings
from dataclasses import replace

import numpy as np
import pytest

from surpyval.tests.conformance.registry import (
    BIVARIATE,
    CASES,
    call,
    calls,
    cases_for,
    fitted,
)

RULES = {
    "KaplanMeier": "hold",
    "NelsonAalen": "hold",
    "FlemingHarrington": "hold",
    "Turnbull": "hold",
    "CoxPH": "hold",
    "CoxPH[strata]": "hold",
    "CoxPH[case-cohort]": "hold",
    "CoxPH[nested case-control]": "hold",
    "CoxPH[bayes]": "hold",
    # The full-likelihood route (NPMLE baselines), held after its last
    # innermost interval as CompetingRisks[interval] is.
    "CoxPH[interval, causes]": "hold",
    # Its NPMLE baseline without causes, whose survival is all but 0
    # after its last time (below test_data_bounded_cases_are_listed's
    # 1e-12, so not found by it).
    "CoxPH[interval]": "hold",
    "CoxFrailty": "hold",
    # The same Breslow-type baseline under the other frailty families
    "CoxFrailty[inverse_gaussian]": "hold",
    "CoxFrailty[positive_stable]": "hold",
    "CoxMixedEffects": "hold",
    # The NPMLE baseline of interval data, which falls to 0 at the last
    # time when the data end with a failure (sf 0, Hf inf, held).
    "IntervalCoxPH": "hold",
    "AdditiveHazards": "hold",
    "AalenAdditive": "hold",
    "CoxAalen": "hold",
    "ProportionalOdds": "hold",
    "BuckleyJames": "hold",
    "RankAFT": "hold",
    "RankAFT[logrank]": "hold",
    "SurvivalTree[non-parametric]": "hold",
    "SurvivalTree[causes, non-parametric]": "hold",
    "CompetingRisks[Nelson-Aalen]": "hold",
    "CompetingRisks[Kaplan-Meier]": "hold",
    "CompetingRisks[tl]": "hold",
    "CompetingRisks[interval]": "hold",
    "CompetingRisksProportionalHazards[Cox]": "hold",
    "CompetingRisksProportionalHazards[Fine-Gray]": "hold",
    "FineGray": "hold",
    "FineGray[strata]": "hold",
    "FineGray[cluster]": "hold",
    "FineGray[tl]": "hold",
    "NonParametricCounting": "nan",
    "CauseSpecificMCF": "nan",
    "TerminalMCF": "nan",
    "GhoshLin": "nan",
    "PanelCountMCF": "nan",
    "PanelCountRegression": "nan",
    "CauseSpecificPanelCountMCF": "nan",
    "CauseSpecificPanelCountRegression": "nan",
    # A dynamic prediction from its landmark s: 1 (sf) before s, NaN past
    # the horizon s + w it was fitted to.
    "LandmarkCox": "nan",
    "RelativeSurvival": "hold",
}
# Parametric cases that look data-bounded on their fixture but are not,
# each with the reason: defined by a formula everywhere, they are flat
# past the data only because the curve has reached its limit to the
# last bit of a float.
NOT_DATA_BOUNDED = {
    "QuantileRegression[portnoy]": "a quantile regression: each row's "
    "quantiles at the fitted levels are given by the linear model, inside "
    "or beyond the data, and its ff holds tau_max past the largest of "
    "them; on this row the largest (14.3) is before the last time (17.0), "
    "and for others (the Peng-Huang case's first row) it is after it",
    "DiscreteTimeCompetingRisks": "every unit still at risk at the last "
    "count (6) fails there, so sf is 0 from then on and each cause's cif has "
    "its final value: nothing is left to fail, and no estimate stops",
    "WeibullMixtureCure": "parametric: the latency's survival at the last "
    "censoring time (60) is 5e-27, so the population's sf is on its "
    "plateau, 1 - lfp_p(z), to the last bit there and beyond; within the "
    "data (20, 30, 40) it still moves",
}
# The step-baseline models (Cox, and the semi-parametric proportional
# odds), whose hf is the baseline's jump: 0 strictly after the last time,
# where Hf is flat (the fit adds no hazard where it has no data, #1623,
# #1628), whatever the last observation was.
HF_ZERO_AFTER = frozenset(
    {
        "CoxPH",
        "CoxPH[strata]",
        "CoxPH[case-cohort]",
        "CoxPH[nested case-control]",
        "CoxFrailty",
        "CoxFrailty[inverse_gaussian]",
        "CoxFrailty[positive_stable]",
        "CoxMixedEffects",
        "CompetingRisksProportionalHazards[Cox]",
        "IntervalCoxPH",
        "CoxPH[interval]",
        "CoxPH[interval, causes]",
        "ProportionalOdds",
    }
)
START = {"sf": 1.0, "ff": 0.0, "Hf": 0.0, "cif": 0.0, "mcf": 0.0}
# Estimates whose hazard acts from time 0, not only at the event times: an
# additive hazards model's covariate effect is a constant added hazard, so
# before the first observed time it is already the fitted model, and it
# starts at time 0; so does net survival, whose expected part accrues from
# time 0.
STARTS_AT_ZERO = frozenset({"AdditiveHazards", "RelativeSurvival"})
# The data-bounded cases without ``set_support``, each with the reason.
_SEMI = "semi-parametric: the explicit support is for the non-parametric "
_SEMI += "estimates only"
WITHOUT_SET_SUPPORT = {
    "CoxPH": _SEMI,
    "CoxPH[strata]": _SEMI,
    "CoxPH[case-cohort]": _SEMI,
    "CoxPH[nested case-control]": _SEMI,
    "CoxPH[bayes]": _SEMI,
    "CoxPH[interval, causes]": _SEMI,
    "CoxPH[interval]": _SEMI,
    "CoxFrailty": _SEMI,
    "CoxFrailty[inverse_gaussian]": _SEMI,
    "CoxFrailty[positive_stable]": _SEMI,
    "CoxMixedEffects": _SEMI,
    "IntervalCoxPH": _SEMI,
    "AdditiveHazards": _SEMI,
    "AalenAdditive": "non-parametric regression: the explicit support is "
    "for the univariate non-parametric estimates only",
    "ProportionalOdds": _SEMI,
    "CoxAalen": _SEMI,
    "BuckleyJames": _SEMI,
    "RankAFT": _SEMI,
    "RankAFT[logrank]": _SEMI,
    "CompetingRisksProportionalHazards[Cox]": _SEMI,
    "CompetingRisksProportionalHazards[Fine-Gray]": _SEMI,
    "FineGray": _SEMI,
    "FineGray[strata]": _SEMI,
    "FineGray[cluster]": _SEMI,
    "FineGray[tl]": _SEMI,
    "GhoshLin": _SEMI,
    "LandmarkCox": "a Cox supermodel: its horizon s + w bounds it, not the "
    "data",
    "SurvivalTree[non-parametric]": "a tree of Kaplan-Meier leaves "
    "(surpyval.ml), not a single estimate; not given set_support yet",
    "SurvivalTree[causes, non-parametric]": "a tree of Aalen-Johansen "
    "leaves (surpyval.ml), not a single estimate; not given set_support yet",
    "RelativeSurvival": "net survival's expected part accrues from time 0, "
    "not from the first follow-up time: not given set_support yet",
    "PanelCountMCF": "a mean function known only at the inspection times "
    "(interval-counted data): not given set_support yet",
    "PanelCountRegression": "semi-parametric: a baseline mean function known "
    "only at the inspection times; not given set_support yet",
    "CauseSpecificPanelCountMCF": "each cause's PanelCountMCF, which is not "
    "given set_support yet",
    "CauseSpecificPanelCountRegression": "each cause's PanelCountRegression, "
    "which is not given set_support yet",
    "CompetingRisks[interval]": "the NPMLE route refuses set_support, saying "
    "why (DECISIONS.md): its estimate is held between its innermost "
    "intervals' ends, which say where it is defined",
}


def _span(case, data):
    """The first and last finite times in the fixture."""
    times = [np.asarray(data[k], float).ravel() for k in case.times]
    t = np.concatenate(times)
    t = t[np.isfinite(t)]
    return t.min(), t.max()


def _values(case, model, fname, x, event):
    z = None if case.Z is None else case.Z[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(call(case, model, fname, x, z, event=event), float)


def _curves(case):
    """(label, function, cause) for each cumulative function of the case."""
    return [
        (fname if e is None else f"{fname}[{e}]", fname, e)
        for fname, e in calls(case)
        if fname in START
    ]


@pytest.mark.parametrize(
    "case", cases_for("outside_data", where=lambda c: c.name in RULES)
)
def test_outside_the_data(case):
    model = fitted(case)
    first, last = _span(case, case.data())
    before = np.array([first / 10 if first > 0 else first - 1.0])
    if case.name in STARTS_AT_ZERO:
        before = np.zeros(1)
    after = last * np.array([1.0, 2.0, 10.0, 100.0])
    if not case.continuous:
        before, after = np.floor(before), np.ceil(after)
    for label, fname, event in _curves(case):
        start = _values(case, model, fname, before, event)
        np.testing.assert_allclose(
            start, START[fname], atol=1e-12, err_msg=f"{label} before"
        )
        v = _values(case, model, fname, after, event)
        # inf is a value here (Hf once a Kaplan-Meier estimate reaches 0).
        assert not np.isnan(v[0]), f"{label} at the last time: {v[0]}"
        if RULES[case.name] == "hold":
            assert np.all(v[1:] == v[0]), f"{label} after the data: {v}"
        else:
            assert np.all(np.isnan(v[1:])), f"{label} after the data: {v}"
    if case.name in HF_ZERO_AFTER:
        for event in (None, *(case.events or ())):
            h = _values(case, model, "hf", after, event)
            label = "hf" if event is None else f"hf[{event}]"
            assert not np.isnan(h[0]), f"{label} at the last time: {h[0]}"
            assert np.all(h[1:] == 0), f"{label} after the data: {h}"


def _looks_data_bounded(case):
    """Whether the curve behaves as an estimate that stops at the data:
    NaN far past the last time, or exactly flat from the last time on,
    strictly inside (0, 1), while it changed within the data. A
    parametric curve that levels off (a limited failure population, a
    cause's share of the failures) only approaches its limit, so it still
    moves between the last time and far past it."""
    try:
        model = fitted(case)
        first, last = _span(case, case.data())
    except Exception:
        return False
    if not last > 0:
        return False
    x = np.array([first, last, 10 * last, 100 * last, 1000 * last])
    for label, fname, event in _curves(case):
        try:
            near = _values(case, model, fname, x[:3], event)
            if not (np.isnan(near[2]) or near[2] == near[1]):
                # It moves past the data, so it does not stop there: the
                # times further on, to which a simulated count takes minutes,
                # could not say otherwise
                continue
            v = _values(case, model, fname, x, event)
        except ValueError:  # outside the support, refused (Bernoulli)
            continue
        if np.all(np.isnan(v[2:])):
            return True
        if fname == "Hf":
            continue  # its ceiling is a saturation of sf, below
        # A curve that has reached 0 or 1 (a bounded support, a
        # saturated distribution) is flat for another reason.
        inside = 1e-12 < v[1] < 1 - 1e-12 if fname != "mcf" else v[1] > 0
        if inside and np.all(v[2:] == v[1]) and v[0] != v[1]:
            return True
    return False


def test_data_bounded_cases_are_listed():
    unlisted = [
        case.name
        for case in CASES
        if case.interface != BIVARIATE
        and case.name not in RULES
        and case.name not in NOT_DATA_BOUNDED
        and _looks_data_bounded(case)
    ]
    assert not unlisted, (
        "these behave as data-bounded estimates: give each its rule in "
        f"RULES: {unlisted}"
    )


def test_hf_zero_after_entries_are_held():
    stale = HF_ZERO_AFTER - {k for k, v in RULES.items() if v == "hold"}
    assert not stale, f"not held cases in RULES (remove them): {stale}"


def test_not_data_bounded_entries_are_cases():
    stale = set(NOT_DATA_BOUNDED) - {case.name for case in CASES}
    assert not stale, f"not registry cases (remove them): {stale}"


# ---------------------------------------------------------------------------
# set_support: an explicit support
# ---------------------------------------------------------------------------
def _with_bounds(case):
    return case.name in RULES and case.name not in WITHOUT_SET_SUPPORT


def _support(case):
    """Bounds a little outside the fixture (and its time 0, where a
    recurrent MCF's observation begins)."""
    first, last = _span(case, case.data())
    margin = 0.1 * (last - first)
    return min(first, 0.0) - margin, last + margin, last


def _plain(case, model, fname, x, event, **kw):
    """``fname`` at ``x`` with keyword arguments, no warning silenced (the
    leak check applies)."""
    c = replace(case, call_kwargs={**case.call_kwargs, **kw})
    return np.asarray(call(c, model, fname, x, event=event), float)


def _bound_calls(case):
    """(label, method, kwargs, function, cause) for each confidence bound
    of the case evaluated at query times. A band is left out: it is
    defined only between the first and last events, and is NaN outside
    them with or without bounds (it is checked for that below)."""
    out = []
    for spec in case.bounds:
        if spec.kind != "function" or spec.point == "qf" or spec.slow:
            continue
        if spec.method == "band":
            continue
        names = spec.on or (spec.point,)
        causes = case.events if spec.per_cause else (None,)
        for fname in names:
            for event in causes:
                kw = dict(spec.kwargs)
                if spec.on:
                    kw["on"] = fname
                label = f"{spec.name}[{fname}]"
                if event is not None:
                    label += f"[{event}]"
                out.append((label, spec.method, kw, fname, event))
    return out


def _bound(model, method, x, event, kw):
    args = [x] if event is None else [x, event]
    return np.asarray(getattr(model, method)(*args, **kw), float)


@pytest.mark.parametrize("case", cases_for("outside_data", where=_with_bounds))
def test_set_support(case):
    fit = fitted(case)
    lower, upper, last = _support(case)
    # A copy: the fitted model is cached and shared by every test.
    model = copy.deepcopy(fit)
    assert model.set_support(lower, upper) is model
    assert fit.support is None, "set_support changed the cached model"
    x = np.array([lower - 1.0, lower, last, upper, upper + 1.0])
    x = np.append(x, [-np.inf, np.inf, np.nan])
    interps = case.interp or ("step",)
    for fname, event in calls(case):
        if fname == "qf":
            continue
        label = fname if event is None else f"{fname}[{event}]"
        for interp in interps:
            kw = {} if interp == "step" else {"interp": interp}
            where = f"{label}(interp={interp!r})"
            v = _plain(case, model, fname, x, event, **kw)
            assert np.isnan(v[[0, 4, 5, 6, 7]]).all(), f"{where}: {v}"
            start = START.get(fname, 0.0)
            assert v[1] == start and not np.signbit(v[1]), f"{where}: {v}"
            same = np.array_equal(v[3], v[2], equal_nan=True)
            assert same, f"{where} after the last time: {v}"
    for label, method, kw, fname, event in _bound_calls(case):
        b = _bound(model, method, x, event, kw)
        assert np.isnan(b[[0, 4, 5, 6, 7]]).all(), f"{label}: {b}"
        start = START.get(fname, 0.0)
        assert np.all(b[1] == start), f"{label} at the start: {b}"
        # (A plain normal bound on Hf can be NaN at the last time.)
        same = np.array_equal(b[3], b[2], equal_nan=True)
        assert same, f"{label} after the last time: {b}"
    if any(spec.method == "band" for spec in case.bounds):
        # (A Turnbull estimate of interval-censored rows declares none: it
        # refuses every band, #1682.)
        assert np.isnan(model.band(x[[0, 1, 3, 4]])).all()

    # Infinite bounds take infinite queries.
    model.set_support(-np.inf, np.inf)
    for fname, event in calls(case):
        if fname in START:
            v = _plain(case, model, fname, [-np.inf, last, np.inf], event)
            assert v[0] == START[fname], f"{fname} at -inf: {v}"
            same = np.array_equal(v[2], v[1], equal_nan=True)
            assert same, f"{fname} at inf: {v}"


def _offers_set_support(name):
    """Whether the case's fitted model takes ``set_support``: it has the
    method and does not refuse it (a route of a class may refuse what the
    class offers, saying why)."""
    case = _case(name)
    model = fitted(case)
    if not hasattr(model, "set_support"):
        return False
    lower, upper, _ = _support(case)
    try:
        copy.deepcopy(model).set_support(lower, upper)
    except ValueError:
        return False
    return True


def test_non_parametric_estimates_have_set_support():
    """So a new non-parametric estimator gets an explicit support too."""
    missing = [
        name
        for name in RULES
        if name not in WITHOUT_SET_SUPPORT and not _offers_set_support(name)
    ]
    assert not missing, f"no set_support (principle 11): {missing}"
    stale = [
        name
        for name in WITHOUT_SET_SUPPORT
        if name not in RULES or _offers_set_support(name)
    ]
    assert not stale, f"remove from WITHOUT_SET_SUPPORT: {stale}"


def _case(name):
    return next(case for case in CASES if case.name == name)


@pytest.mark.parametrize("case", cases_for("outside_data", where=_with_bounds))
def test_bounds_are_nan_outside_the_data_without_a_support(case):
    """Without a support every confidence bound of the case -- the
    pointwise ones and the bootstrap alike -- is NaN above the last time,
    where the estimate says nothing (principle 11). ``bootstrap_cb`` used
    to carry its step convention there instead (the last bounds; #452).
    Below the first time a step estimate (single-event, or the competing
    risks one, #728) is exactly at its start (``sf`` 1), and so are its
    bounds (#665); past the last they warn, as ``sf`` holds a value there.
    (A missing time is ``test_missing``'s.)"""
    from surpyval.univariate.competing_risks import CompetingRisks
    from surpyval.univariate.nonparametric.nonparametric import (
        NonParametric,
    )

    model = fitted(case)
    assert model.support is None
    lower, upper, _ = _support(case)
    for label, method, kw, fname, event in _bound_calls(case):
        b = _bound(model, method, np.array([lower]), event, kw)
        # (An interpolated estimate is NaN outside the data, as its sf.)
        step = kw.get("interp") in (None, "step")
        if isinstance(model, (NonParametric, CompetingRisks)) and step:
            assert np.all(b == START.get(fname, 0.0)), f"{label}: {b}"
            with pytest.warns(UserWarning, match="past the last observed"):
                b = _bound(model, method, np.array([upper]), event, kw)
        else:
            b = np.append(
                b, _bound(model, method, np.array([upper]), event, kw)
            )
        assert np.isnan(b).all(), f"{label}: {b}"
