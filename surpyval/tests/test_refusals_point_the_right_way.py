"""A refusal does not send its reader to another refusal, or to an argument
that is not there (principle 2). Each of these did."""

from inspect import signature

import numpy as np
import pandas as pd
import pytest

import surpyval as sp
import surpyval.multistate as ms
import surpyval.recurrent as rc
from surpyval.ml import RandomSurvivalForest, SurvivalTree
from surpyval.univariate.joint.dynamic import DynamicPrediction
from surpyval.univariate.parametric.parametric_fitter import ParametricFitter

RNG = np.random.default_rng(1)
X = 10 * RNG.weibull(1.5, 60)
Z = RNG.normal(size=(60, 2))
C = (RNG.random(60) < 0.3).astype(int)


def _says(call, *args, **kwargs):
    with pytest.raises(ValueError) as said:
        call(*args, **kwargs)
    return str(said.value)


@pytest.mark.parametrize(
    "fitter",
    [
        sp.Weibull,
        sp.WeibullPH,
        sp.LogNormalAFT,
        sp.WeibullPO,
        sp.WeibullAH,
        sp.WeibullDistributional,
        sp.RoystonParmarPO,
    ],
)
def test_a_weighted_fit_is_not_diagnosed(fitter):
    # A proportional odds or additive hazards fit was compared with refits
    # without its weights, and every p value was 0; the others spoke of
    # aic(), which nobody had asked for
    given = {} if fitter is sp.Weibull else {"Z": np.abs(Z)}
    model = fitter.fit(X, c=C, w=np.full(60, 3.0), **given)
    said = _says(model.diagnose)
    assert said.startswith("diagnose() is not available for a fit with weigh")
    # What it says to use
    name = model.parameter_names[-1]
    assert np.all(np.isfinite(model.param_cb(name)))
    assert "param_cb(name)" in said
    assert ("covariates' form" in said) == bool(given)


@pytest.mark.parametrize(
    "fitter", [rc.CrowAMSAA, rc.HPP, rc.ARA, rc.AndersenGill, rc.GhoshLin]
)
def test_repeated_events_are_not_sent_to_counts(fitter):
    # n of exact events is refused too
    said = _says(fitter.fit, [1.0, 2.0], w=[1.0, 1.0])
    assert "no model of repeated events does" in said
    assert "counts" not in said


def _without_a_plot():
    """The distributions that probability plotting does not fit."""
    held = {}
    for name in dir(sp):
        dist = getattr(sp, name)
        if isinstance(dist, ParametricFitter) and not dist.supports_mpp:
            held[dist.name] = dist
    return held


@pytest.mark.parametrize(
    "name", ["Gamma", "GeneralizedGamma", "Gompertz", "InverseGaussian"]
)
def test_what_fits_a_distribution_without_a_probability_plot(name):
    dist = _without_a_plot()[name]
    said = _says(dist.fit, X, how="MPP")
    for how in ("MLE", "MPS", "MSE", "MOM"):
        assert repr(how) in said
        assert np.all(np.isfinite(dist.fit(X, how=how).params))


def test_a_law_of_counts_is_not_sent_to_spacings():
    for name, dist in _without_a_plot().items():
        if dist.discrete and "how" in signature(dist.fit).parameters:
            said = _says(dist.fit, np.ceil(X), how="MPP")
            assert "'MPS'" not in said, name


def test_the_note_of_a_recurrent_cox_model_is_of_its_own_summary():
    # summary(robust=True, cluster=...), which it does not take
    i = np.repeat(np.arange(15), 4)
    x = np.sort(RNG.uniform(1, 50, (15, 4)), axis=1).ravel()
    c = np.tile([0, 0, 0, 1], 15)
    z = np.repeat(RNG.normal(size=15), 4)[:, None]
    model = rc.AndersenGill.fit(x, z, i, c)
    notes = " ".join(model.diagnose().notes)
    assert "cluster=" not in notes and "summary() gives them" in notes
    assert "se(coef)" in model.summary()


def test_weights_in_data_name_every_fit_that_takes_them():
    held = sp.SurpyvalData(X, c=C, Z=Z, w=np.full(60, 1.5))
    said = _says(sp.WeibullFrailty.fit, held, groups=np.arange(60) % 6)
    for name in ("CompetingRisksProportionalHazards", "FineGray"):
        assert name in said


# An argument that some fits have and another does not was Python's own
# TypeError, "got an unexpected keyword argument". It is said who has it,
# and what is said works.


def _types(c, kinds):
    """The event types ``kinds``, none on a censored row."""
    out = np.array(kinds, dtype=object)
    out[c == 1] = None
    return out


ITEM = np.repeat(np.arange(15), 4)
TIME = np.sort(RNG.uniform(1, 50, (15, 4)), axis=1).ravel()
END = np.tile([0, 0, 0, 1], 15)
RATE = np.repeat(RNG.normal(size=15), 4)[:, None]
KIND = _types(END, np.tile(["a", "b", "a", "b"], 15))
WINDOWS = {k: [(0, 60)] for k in range(15)}
CAUSE = _types(C, np.where(RNG.random(60) < 0.5, "a", "b"))
STATE = np.array(["well"] * 60)


def _stretches(fitter, types=False):
    """A fit of units seen from 0 to 20 and from 30 to 60, with an event
    at 20 and at 60 of some."""
    i = np.repeat(np.arange(30), 2)
    xl, xr = np.tile([0.0, 30.0], 30), np.tile([20.0, 60.0], 30)
    xr = xr - RNG.uniform(0, 9, 60)
    c = (RNG.random(60) < 0.4).astype(int)
    given = {}
    if types:
        given["e"] = _types(c, np.tile(["a", "b", "b", "a"], 15))
    return fitter.fit_tvc(i, xl, xr, c, np.repeat(Z[:30, :1], 2, 0), **given)


@pytest.mark.parametrize(
    "fitter, given, ways",
    [
        (rc.GeneralizedRenewal, {}, ["HPP", "NonParametricCounting", "tl"]),
        (rc.CauseSpecificNHPP, {"e": KIND}, ["one type alone", "tl"]),
        (rc.CauseSpecificMCF, {"e": KIND}, ["one type alone", "tl"]),
        (rc.ProportionalIntensityHPP, {"Z": RATE}, ["fit_tvc"]),
        (rc.AndersenGill, {"Z": RATE}, ["fit_tvc"]),
        (
            rc.CauseSpecificProportionalIntensity,
            {"Z": RATE, "e": KIND},
            ["CauseSpecificAndersenGill", "fit_tvc"],
        ),
    ],
)
def test_windows_where_a_fit_has_none(fitter, given, ways):
    said = _says(fitter.fit, TIME, i=ITEM, c=END, windows=WINDOWS, **given)
    assert "does not take windows (the stretches" in said
    for way in ways:
        assert way in said


def test_who_takes_windows_and_stretches():
    seen = KIND == "a"
    for fitter in (rc.HPP, rc.CrowAMSAA, rc.NonParametricCounting):
        fitter.fit(TIME[seen], ITEM[seen], windows=WINDOWS)
    for fitter in (
        rc.ProportionalIntensityHPP,
        rc.ProportionalIntensityNHPP,
        rc.AndersenGill,
    ):
        _stretches(fitter)
    for fitter in (
        rc.CauseSpecificProportionalIntensity,
        rc.CauseSpecificAndersenGill,
    ):
        _stretches(fitter, types=True)


@pytest.mark.parametrize(
    "fitter, given, who",
    [
        (rc.HPP, {}, "CrowAMSAA.fit(..., frailty='gamma')"),
        (
            rc.ProportionalIntensityHPP,
            {"Z": RATE},
            "ProportionalIntensityNHPP.fit(..., frailty='gamma')",
        ),
        (rc.AndersenGill, {"Z": RATE}, "RecurrentCoxFrailty"),
        (rc.CauseSpecificNHPP, {"e": KIND}, "CauseSpecificFrailty"),
    ],
)
def test_frailty_where_a_fit_has_none(fitter, given, who):
    said = _says(fitter.fit, TIME, i=ITEM, c=END, frailty="gamma", **given)
    assert "does not take frailty" in said and who in said


def test_who_takes_a_frailty():
    for fitter in (rc.CrowAMSAA, rc.Duane, rc.CoxLewis):
        assert "frailty" in signature(fitter.fit).parameters
    assert "frailty" in signature(rc.ProportionalIntensityNHPP.fit).parameters
    assert "WeibullFrailty" in _says(sp.WeibullPH.fit, X, Z, frailty="gamma")


@pytest.mark.parametrize(
    "fitter", [rc.ProportionalIntensityHPP, rc.AndersenGill]
)
def test_a_formula_where_a_recurrent_fit_has_none(fitter):
    frame = pd.DataFrame({"x": TIME, "i": ITEM, "c": END, "z": RATE[:, 0]})
    columns = {"x_col": "x", "i_col": "i", "c_col": "c"}
    said = _says(fitter.fit_from_df, frame, formula="z", **columns)
    assert "fit_from_df does not take formula" in said and "Z_cols" in said
    fitter.fit_from_df(frame, Z_cols=["z"], **columns)


def test_a_formula_where_there_are_no_covariates():
    frame = pd.DataFrame({"x": TIME, "i": ITEM, "c": END})
    said = _says(rc.CrowAMSAA.fit_from_df, frame, x_col="x", formula="z")
    assert "ProportionalIntensityNHPP" in said


@pytest.mark.parametrize(
    "call, args, given, says",
    [
        (rc.laplace, (TIME, ITEM, END), {"tr": TIME}, "is T, one for all"),
        (
            ms.MultiState.fit,
            (X,),
            {"e": CAUSE, "state": STATE, "clock": "reset"},
            "take clock='reset'",
        ),
        (
            ms.MultiStateProportionalHazards.fit,
            (X, Z),
            {"e": CAUSE, "state": STATE, "carry_on": C},
            "take carry_on",
        ),
        (sp.CompetingRisks.fit, (X, CAUSE), {"method": "Wald"}, "by how ("),
        (sp.Bernoulli.fit, ([0, 1, 1],), {"how": "MPS"}, "the proportion"),
        (sp.life_table, (X,), {"w": X}, "KaplanMeier.fit(x, c, w=w)"),
        (
            sp.BinomialRegression.fit,
            ([1, 2], [3, 3], [[1.0], [2.0]]),
            {"tl": [1, 2]},
            "WeibullPH",
        ),
        (
            sp.BinomialRegression.fit,
            ([1, 2], [3, 3], [[1.0], [2.0]]),
            {"penalizer": 1.0},
            "firth=True",
        ),
        (SurvivalTree.fit, (X, Z, C), {"penalizer": 1.0}, "max_depth"),
        (RandomSurvivalForest.fit, (X, Z, C), {"penalizer": 1.0}, "max_dep"),
    ],
)
def test_an_argument_of_another_fit_is_a_sentence(call, args, given, says):
    said = _says(call, *args, **given)
    assert f"does not take {list(given)[-1]}. " in said and says in said


def test_what_those_sentences_name():
    rc.laplace(TIME[END == 0], ITEM[END == 0], T=60.0)
    for how in ("Nelson-Aalen", "Kaplan-Meier"):
        sp.CompetingRisks.fit(X, CAUSE, how=how)
    sp.KaplanMeier.fit(X, C, w=X)
    fit = sp.BinomialRegression.fit
    assert np.all(
        np.isfinite(fit([1, 2], [3, 3], [[1.0], [2.0]], firth=True).params)
    )
    for tree in (SurvivalTree, RandomSurvivalForest):
        names = signature(tree.fit).parameters
        assert {"max_depth", "min_leaf_samples"} <= set(names)
        assert "min_leaf_failures" in names
    clocked = (ms.ParametricMultiState, ms.MultiStateProportionalHazards)
    for model in clocked:
        model.fit(
            X,
            *([Z] if "Z" in signature(model.fit).parameters else []),
            e=CAUSE,
            state=STATE,
            clock="reset",
        )
    for model in (
        ms.ParametricMultiState,
        ms.ParametricMultiStateRegression,
        ms.DiscreteTimeMultiState,
    ):
        assert "carry_on" in signature(model.fit).parameters


def test_the_bounds_of_a_prediction_have_one_method():
    said = _says(DynamicPrediction.cb, None, 5.0, method="bootstrap")
    assert said.startswith("DynamicPrediction.cb does not take method. ")
    for name in ("covariance", "with_params"):
        assert f"{name}(" in said and hasattr(DynamicPrediction, name)


def test_a_cumulative_incidence_asks_for_its_cause():
    model = sp.CompetingRisks.fit(X, CAUSE)
    assert "one cause at a time" in _says(model.cif, 5.0)
    assert np.isfinite(model.cif(5.0, "a"))


@pytest.mark.parametrize(
    "fitter",
    [sp.WeibullPH, sp.WeibullAFT, sp.CoxPH, sp.DiscreteTimeRegression],
)
@pytest.mark.parametrize(
    "letter, way",
    [
        ("tl", "from xl to xr"),
        ("tr", "WeibullPH, WeibullAFT and CoxPH take tr"),
        ("e", "DiscreteTimeCompetingRisks"),
        ("s", "ParametricMultiStateRegression"),
        ("a", "c = 0 for a failure"),
    ],
)
def test_a_letter_that_a_time_varying_fit_does_not_take(fitter, letter, way):
    i = np.repeat(np.arange(30), 2)
    xl, xr = np.tile([0.0, 3.0], 30), np.tile([3.0, 7.0], 30)
    c = np.tile([1, 0], 30)
    said = _says(fitter.fit_tvc, i, xl, xr, c, Z, **{letter: xl})
    assert f"fit_tvc does not take {letter} (" in said and way in said


def test_what_those_letters_are_sent_to():
    for fitter in (sp.WeibullPH, sp.WeibullAFT, sp.CoxPH):
        assert "tr" in signature(fitter.fit).parameters
    for fitter in (
        sp.DiscreteTimeCompetingRisks,
        rc.CauseSpecificProportionalIntensity,
    ):
        assert "e" in signature(fitter.fit_tvc).parameters
    names = signature(ms.ParametricMultiStateRegression.fit).parameters
    assert "time_varying_covariates" in names


# A method that a model's fellows have was a bare AttributeError


def test_a_probability_has_no_density():
    fitter = sp.FixedEventProbability
    model = fitter.fit([0, 1, 1, 0])
    for name, what in (("df", "density"), ("hf", "hazard rate")):
        said = _says(lambda: getattr(model, name)(1.0))
        assert f"FixedEventProbability.{name} is not available: " in said
        assert f"it has no {what}. Use ff(x)" in said
        assert not hasattr(fitter, name) and name not in vars(model)
    assert model.ff(1.0) == 0.5
    sp.Weibull.fit(X, C, lfp=True)


def test_a_recurrent_cox_frailty_model_draws_no_histories():
    given = {"i": ITEM, "c": END}
    model = rc.RecurrentCoxFrailty.fit(TIME, RATE, **given)
    said = _says(lambda: model.random(5))
    assert "RecurrentCoxFrailtyModel.random is not available" in said
    assert "cif(x, Z)" in said and model.cif(20.0, [0.0]) > 0
    draws = rc.AndersenGill.fit(TIME, RATE, **given)
    assert "AndersenGill" in said and "_simulation_data(T, Z)" in said
    draws.time_terminated_simulation_data(20.0, [0.0], random_state=1)


def test_a_window_is_refused_the_same_however_it_is_written():
    # tl was sent to t, and t refused
    x, c = [2.0, 3.0, 4.0], [1, 1, -1]
    said = {
        _says(sp.ExactEventTime.fit, x, c=c, **given).split(". ", 1)[1]
        for given in (
            {"tl": 1.0},
            {"tr": 9.0},
            {"t": [[1.0, 9.0]] * 3},
        )
    }
    assert len(said) == 1 and "It takes no truncation" in said.pop()


@pytest.mark.parametrize(
    "fitter, given, who",
    [
        (rc.NonParametricCounting, {}, "CrowAMSAA"),
        (rc.CauseSpecificNHPP, {"e": ["a", "b", "a"]}, "CrowAMSAA"),
        (sp.DiscreteTimeRegression, {"Z": [1.0, 2.0, 0.5]}, "CoxPH"),
    ],
)
def test_t_is_not_sent_to_a_tr_that_is_refused(fitter, given, who):
    x, t = [2.0, 3.0, 4.0], [[0.0, 9.0]] * 3
    said = _says(fitter.fit, x, t=t, **given)
    assert "Give the left column of t as tl. " in said
    assert "right truncation" in said and who in said
