"""Data a fit was given and did not use, without a word (principle 1).

Found by giving every registered model every letter of the data model
(#1602, item 9); ``conformance/test_data_forms.py`` keeps the rule for the
registered fits. These are the drops themselves, and the ones the registry
does not reach (an option of the fit, another entry point).
"""

import numpy as np
import pandas as pd
import pytest

import surpyval as sp
import surpyval.degradation as dg
import surpyval.ml as ml
import surpyval.multistate as ms
import surpyval.recurrent as rc
from surpyval import life_models, multivariate
from surpyval.bayes import log_likelihood_fn, prior
from surpyval.multivariate import (
    Clayton,
    Dabrowska,
    MultivariateSurpyvalData,
)
from surpyval.pymc.likelihood import as_surpyval_data

# Repeated failures of three units, each row a stretch of its unit's life
REPEATED = dict(
    x=[5.0, 13, 25, 8, 30, 9, 16, 30],
    c=[0, 0, 1, 0, 1, 0, 0, 1],
    tl=[0.0, 5, 13, 0, 8, 0, 9, 16],
)
UNITS = [1, 1, 1, 2, 2, 3, 3, 3]

PRIORS = {
    "alpha": prior.around(15, between=(5, 45)),
    "beta": prior.around(2, between=(1.2, 4)),
}

# Lives at two temperatures and two loads, falling with both
LIVES = np.array([40.0, 55, 31, 70, 22, 35, 18, 41, 12, 19, 9, 25])
STRESS = np.array([[1.0, 1]] * 3 + [[1, 2]] * 3 + [[2, 1]] * 3 + [[2, 2]] * 3)
WEIGHTS = np.array([1, 5, 1] * 4)
ONE_STRESS = ["Power", "InversePower", "Linear"]


@pytest.mark.parametrize(
    "life_model", ["GeneralLinear", "GeneralLogLinear"] + ONE_STRESS
)
def test_whole_weights_are_repeated_rows(life_model):
    # With a parameter for each stress, the fit called itself for the life
    # model of the columns given and left the weights out. The estimate
    # maximises the likelihood, in which a row of weight 5 is five rows.
    Z = STRESS[:, :1] if life_model in ONE_STRESS else STRESS
    fitter = sp.AcceleratedLife(sp.Weibull, getattr(life_models, life_model))
    with pytest.warns(UserWarning, match="effective sample size"):
        weighted = fitter.fit(LIVES, Z, w=WEIGHTS)
    assert weighted.weighted
    rows = np.repeat(np.arange(LIVES.size), WEIGHTS)
    repeated = fitter.fit(LIVES[rows], Z[rows])
    np.testing.assert_allclose(weighted.params, repeated.params, rtol=1e-4)
    counted = fitter.fit(LIVES, Z, n=WEIGHTS)
    np.testing.assert_allclose(weighted.params, counted.params, rtol=1e-4)
    plain = fitter.fit(LIVES, Z)
    assert not np.allclose(weighted.params, plain.params, rtol=1e-2)


@pytest.mark.parametrize("life_model", ["GeneralLinear", "GeneralLogLinear"])
def test_weights_from_arrays_a_frame_and_the_data_object(life_model):
    fitter = sp.AcceleratedLife(sp.Weibull, getattr(life_models, life_model))
    frame = pd.DataFrame(
        dict(x=LIVES, a=STRESS[:, 0], b=STRESS[:, 1], w=WEIGHTS)
    )
    with pytest.warns(UserWarning, match="effective sample size"):
        arrays = fitter.fit(LIVES, STRESS, w=WEIGHTS)
        from_df = fitter.fit_from_df(
            frame, x_col="x", Z_cols=["a", "b"], w_col="w"
        )
        from_data = fitter.fit(sp.SurpyvalData(LIVES, Z=STRESS, w=WEIGHTS))
    np.testing.assert_allclose(from_df.params, arrays.params, rtol=1e-6)
    np.testing.assert_allclose(from_data.params, arrays.params, rtol=1e-4)


def test_the_cut_off_of_a_multi_state_regression_from_a_frame():
    # fit_from_df read tr_col and reached and passed neither on: units kept
    # because they had died by 15, true rate 0.1 and coefficient 0.5.
    rng = np.random.default_rng(1)
    z = np.tile([0.0, 1.0], 200)
    died = rng.exponential(10 * np.exp(-0.5 * z))
    kept = died < 15
    frame = pd.DataFrame(
        dict(x=died, z=z, e="dead", s="well", i=np.arange(400), tr=15.0)
    )[kept]
    options = dict(model=sp.ExponentialPH, reached="dead")
    fitter = ms.ParametricMultiStateRegression
    arrays = fitter.fit(
        frame.x, frame[["z"]], frame.e, frame.s, i=frame.i, tr=frame.tr,
        **options,
    )  # fmt: skip
    got = fitter.fit_from_df(
        frame, "x", ["z"], "e", "s", i_col="i", tr_col="tr", **options
    )
    np.testing.assert_allclose(got.params, arrays.params, rtol=1e-9)
    # ... and not the fit of the units as if none had been left out
    untruncated = fitter.fit_from_df(
        frame, "x", ["z"], "e", "s", i_col="i", model=sp.ExponentialPH
    )
    assert untruncated.params[0] > 1.5 * got.params[0]


@pytest.mark.parametrize("repairs", [False, True])
def test_units_with_several_rows_in_a_bayesian_fit(repairs):
    # fit refused them and fit_bayes read each row as a unit of its own
    rows = dict(x=REPEATED["x"], c=REPEATED["c"]) if repairs else REPEATED
    data = sp.SurpyvalData(**rows, i=UNITS)
    rate = {"failure_rate": sp.Gamma.from_params([2.0, 20.0])}
    one_each = sp.SurpyvalData(**REPEATED, i=list(range(8)))
    posterior = sp.Weibull.fit_bayes(one_each, priors=PRIORS)
    for fit in (
        lambda: sp.Weibull.fit(data),
        lambda: sp.Weibull.fit_bayes(data, priors=PRIORS),
        lambda: sp.Exponential.fit_bayes(data, priors=rate),
        lambda: posterior.update(data),
    ):
        with pytest.raises(ValueError, match="one row per unit"):
            fit()


@pytest.mark.parametrize(
    "what, function",
    [
        ("log_likelihood_fn", lambda d: log_likelihood_fn(sp.Weibull, d)),
        ("life_table", sp.life_table),
        # surpyval.pymc's and surpyval.torch's reading of their data
        (
            "censored_likelihood",
            lambda d: as_surpyval_data("censored_likelihood", d),
        ),
    ],
)
def test_event_types_and_covariates_are_not_left_out(what, function):
    # Read as one kind of failure, and one kind of unit, without a word
    x, c = [1.0, 2, 3, 4], [0, 0, 1, 0]
    causes = sp.SurpyvalData(x, c=c, e=["a", "b", None, "a"])
    with pytest.raises(ValueError, match=f"^{what} takes no event types.*for"):
        function(causes)
    covariates = sp.SurpyvalData(x, c=c, Z=[[1.0], [0], [1], [0]])
    with pytest.raises(ValueError, match=f"^{what} takes no covariates.*with"):
        function(covariates)
    # ... as each refusal says to do it
    function(causes.without("event_types"))
    function(causes.for_event_type("a"))
    function(covariates.without("covariates"))


def test_a_regression_in_pymc_keeps_the_covariates_of_its_data():
    x, Z = [1.0, 2, 3], [[1.0], [0], [1]]
    data = sp.SurpyvalData(x, Z=Z)
    assert as_surpyval_data("likelihood", data, takes_covariates=True) is data
    causes = sp.SurpyvalData(x, Z=Z, e=["a", "b", "a"])
    with pytest.raises(ValueError, match="^likelihood takes no event types"):
        as_surpyval_data("likelihood", causes, takes_covariates=True)


INTENSITIES = [
    rc.CrowAMSAA,
    rc.Duane,
    rc.CoxLewis,
    rc.GoelOkumoto,
    rc.CauseSpecificNHPP,
]


@pytest.mark.parametrize("fitter", INTENSITIES, ids=lambda f: str(f)[:20])
def test_least_squares_does_not_take_right_truncation(fitter):
    x = [3.0, 9, 20, 35, 12, 18, 30, 40]
    i, c = [1] * 4 + [2] * 4, [0, 0, 0, 1] * 2
    data = dict(x=x, i=i, c=c, how="MSE")
    if fitter is rc.CauseSpecificNHPP:
        data["e"] = ["a", "a", "a", None] * 2
    fitter.fit(**data)
    with pytest.raises(ValueError, match="right truncation"):
        fitter.fit(**data, tr=41.0)


def test_least_squares_names_the_method_that_takes_the_data():
    x = [3.0, 9, 20, 35, 12, 18, 30, 40]
    data = dict(x=x, i=[1] * 4 + [2] * 4)
    c = np.array([0, 0, 0, 1] * 2)
    t = np.column_stack([np.zeros(8), np.full(8, 41.0)])
    with pytest.raises(ValueError, match="how='MLE'"):
        rc.CrowAMSAA.fit(**data, c=c, t=t, how="MSE")
    plain = rc.CrowAMSAA.fit(**data, c=c)
    assert not np.allclose(
        rc.CrowAMSAA.fit(**data, c=c, t=t).params, plain.params
    )
    # A count left censored at x was put at x, as an event there is
    left = np.where(np.arange(8) % 4 == 0, -1, c)
    with pytest.raises(ValueError, match="left-censored.*how='MLE'"):
        rc.CrowAMSAA.fit(**data, c=left, how="MSE")
    assert not np.allclose(
        rc.CrowAMSAA.fit(**data, c=left).params, plain.params
    )
    # Late entry is in the MCF, and stays
    rc.CrowAMSAA.fit(**data, c=c, tl=[2.0] * 4 + [11.0] * 4, how="MSE")


def test_an_event_time_with_a_window():
    # Not failed at 2, failed by 4, that unit watched from 3: the event is
    # in (3, 4]. The window was ignored, and the answer 3.
    fit = sp.ExactEventTime.fit
    inf = np.inf
    window = [[-inf, inf], [3.0, inf]]
    with pytest.raises(ValueError, match=r"truncation \(t\).*c=1 at the left"):
        fit([2, 4], c=[1, -1], t=window)
    with pytest.raises(ValueError, match="truncation"):
        fit(sp.SurpyvalData([2, 4], c=[1, -1], tl=[-inf, 3.0]))
    # ... as the message says to write it
    assert fit([2, 4, 3], c=[1, -1, 1]).params == 3.5
    # No bound is no window
    assert fit([2, 4], c=[1, -1], t=[[-inf, inf]] * 2).params == 3
    with pytest.raises(ValueError, match="the two checks it is"):
        fit([[2, 2], [3, 4]], c=[1, 2])


def test_states_in_landmark_data():
    # Stays in different states were pooled as if in one
    x, c = [5.0, 8, 12, 15, 20, 7, 9, 14], [0, 0, 1, 0, 1, 0, 0, 1]
    Z = [[0.0], [1.0]] * 4
    data = sp.SurpyvalData(x, c=c, Z=Z, s=["ill", "well"] * 4)
    for fit in (
        lambda: sp.landmark(data, at=4.0, horizon=10.0),
        lambda: sp.LandmarkCox.fit(data, at=4.0, horizon=10.0),
    ):
        with pytest.raises(ValueError, match="in one state.*MultiState"):
            fit()
    one = sp.SurpyvalData(x, c=c, Z=Z, s=["well"] * 8)
    assert len(sp.landmark(one, at=4.0, horizon=10.0)) == 8
    # A unit's stretches are still taken
    stretches = sp.SurpyvalData(
        x=[3.0, 9, 8], c=[1, 0, 0], tl=[0.0, 3, 0], i=[1, 1, 2],
        Z=[[0.0], [1.0], [0.0]],
    )  # fmt: skip
    assert len(sp.landmark(stretches, at=4.0, horizon=10.0)) == 2


@pytest.mark.parametrize(
    "fit",
    [
        lambda data: sp.Binomial.fit(data, n_trials=5),
        sp.Bernoulli.fit,
        sp.FixedEventProbability.fit,
        ml.SurvivalTree.fit,
        ml.RandomSurvivalForest.fit,
        Dabrowska.fit,
        lambda data: dg.DestructiveDegradation.fit(data, [1.0], threshold=1),
        ms.ParametricPanelMultiState.fit,
        ms.ParametricPanelMultiState.fit_bayes,
        ms.ParametricPanelMultiStateRegression.fit,
        ms.ParametricPanelMultiStateRegression.fit_bayes,
    ],
)
def test_a_fit_of_arrays_says_so(fit):
    # numpy's "setting an array element with a sequence", or "Z is
    # required" of data that held it
    data = sp.SurpyvalData([1.0, 2, 3], c=[0, 0, 1], Z=[[0.0], [1.0], [2.0]])
    with pytest.raises(TypeError, match="not a SurpyvalData"):
        fit(data)


def test_pairs_where_one_time_is_read():
    # Two trials' counts, or an interval: read as four counts
    with pytest.raises(ValueError, match="one per row.*Turnbull"):
        sp.Binomial.fit([[1, 2], [2, 2]], n_trials=5)
    pairs = np.ones((4, 2, 2)) * np.arange(1.0, 5)[:, None, None]
    with pytest.raises(ValueError, match="by its ends, xl and xr"):
        Clayton.fit(pairs)
    with pytest.raises(ValueError, match="by its ends, xl and xr"):
        Clayton.fit(pairs.tolist())
    with pytest.raises(ValueError):
        Clayton.fit([])
    x, Z = [[3.0, 5.0], [6.0, 6.0]], [[0.0], [0.0]]
    with pytest.raises(ValueError, match="ProportionalIntensityNHPP"):
        rc.AndersenGill.fit(x, Z, [1, 1])


@pytest.mark.parametrize(
    "letter, instead",
    [
        ("tl", "take truncation as t, of shape"),
        ("tr", "take truncation as t, of shape"),
        ("e", "CompetingRisks"),
        ("i", "one row"),
        ("s", "MultiState"),
        ("a", "JointFrailty"),
        ("Z", "CoxFrailty"),
        ("w", "Weibull.fit"),
    ],
)
def test_letters_that_rows_of_two_lives_do_not_have(letter, instead):
    # Python's TypeError, which offered 't' for 'tl'
    with pytest.raises(ValueError, match=rf"\b{letter}\b.*{instead}"):
        MultivariateSurpyvalData(np.ones((3, 2)), **{letter: [1, 2, 3]})
    with pytest.raises(TypeError, match="colour"):
        MultivariateSurpyvalData(np.ones((3, 2)), colour=[1, 2, 3])


def test_columns_of_a_frame_a_fit_does_not_take():
    log = pd.DataFrame(
        {"x": [3.0, 9.0, 4.0, 8.0], "lo": [2.0, 9.0, 3.0, 8.0], "w": 1.0}
    )
    log = log.assign(i=[1, 1, 2, 2], c=[0, 1, 0, 1], died=[0, 1, 0, 0])
    rows = dict(i_col="i", c_col="c", terminal_col="died")
    fit = rc.JointFrailty.fit_from_df
    # "unhashable type: 'list'"
    with pytest.raises(ValueError, match="ProportionalIntensityNHPP"):
        fit(log, None, xl_col="lo", xr_col="x", **rows)
    # Python's TypeError; and the fit has no counts to offer
    with pytest.raises(ValueError, match="w_col.*KaplanMeier") as said:
        fit(log, "x", w_col="w", **rows)
    assert "counts" not in str(said.value)
    with pytest.raises(ValueError, match="w_col.*counts, n.*KaplanMeier"):
        Dabrowska.fit_from_df(log, ["x", "lo"], w_col="w")


@pytest.mark.parametrize("name", ["ARA", "GeneralizedRenewal"])
def test_a_bayesian_repair_fit_takes_late_entry(name):
    # It hands tl to the model's fit, among its options
    log = pd.DataFrame(
        {
            "x": [3.0, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60],
            "i": [1] * 6 + [2] * 5,
            "c": [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
            "tl": [2.4] * 6 + [3.2] * 5,
        }
    )
    fitter = getattr(rc, name)
    x, i, c, tl = (log[k].to_numpy() for k in ("x", "i", "c", "tl"))
    late = fitter.fit_bayes(x, i, c=c, tl=tl)
    named = fitter.fit_bayes_from_df(log, "x", "i", c_col="c", tl_col="tl")
    np.testing.assert_allclose(named.params, late.params)
    plain = fitter.fit_bayes(x, i, c=c)
    assert np.max(np.abs(late.params / plain.params - 1.0)) > 0.1
    with pytest.raises(ValueError, match="does not take tr"):
        fitter.fit_bayes(x, i, c=c, tr=np.full(11, 70.0))


def _says(fit, *args, **kwargs):
    with pytest.raises(ValueError) as said:
        fit(*args, **kwargs)
    return str(said.value)


def test_a_bayesian_fit_names_its_own_model_by_its_fit():
    # "This fit takes no left truncation ... WeibullFrailty takes it", of
    # WeibullFrailty.fit_bayes
    x, g = np.arange(1.0, 13), np.arange(12) % 3
    frame = pd.DataFrame({"x": x, "g": g, "tl": x - 0.5})
    data = sp.SurpyvalData(x, tl=x - 0.5)
    fit = sp.WeibullFrailty.fit_bayes
    said = _says(fit, data, groups=g)
    assert said.startswith("This Bayesian fit (fit_bayes) takes no left")
    own = "By maximum likelihood, WeibullFrailty.fit{} takes left truncation"
    assert own.format("(data)") in said
    sides = np.column_stack([x - 0.5, x + 9])
    said = _says(fit, x, groups=g, t=sides)
    assert own.format("") in said and "WeibullPH" in said
    fit = sp.WeibullFrailty.fit_bayes_from_df
    said = _says(fit, frame, "x", "g", tl_col="tl")
    assert own.format("_from_df") in said
    # ... which is so
    by_fit = sp.WeibullFrailty.fit(data, groups=g)
    named = sp.WeibullFrailty.fit_from_df(frame, "x", "g", tl_col="tl")
    np.testing.assert_allclose(named.params, by_fit.params, rtol=1e-6)


def test_a_bayesian_multi_state_fit_names_its_own_model_by_its_fit():
    stays = dict(
        x=[2.0, 5, 3, 4, 6, 1, 7],
        e=["ill", "dead", "dead", None, "ill", "dead", None],
    )
    state = ["well", "ill", "well", "well", "well", "ill", "ill"]
    fit = ms.ParametricMultiState.fit_bayes
    own = "ParametricMultiState.fit, by maximum likelihood, takes "
    flags, late = np.zeros(7), np.full(7, 30.0)
    assert own + "right" in _says(fit, **stays, state=state, tr=late)
    assert own + "a move" in _says(fit, **stays, state=state, c=flags)
    pairs = dict(stays, x=np.column_stack([np.zeros(7), stays["x"]]))
    both = "ParametricMultiState.fit and ParametricMultiStateRegression.fit"
    assert both in _says(fit, **pairs, state=state)
    data = sp.SurpyvalData(**stays, s=state, i=range(7), tr=late)
    assert "By maximum likelihood, " + both in _says(fit, data)


@pytest.mark.parametrize(
    "fitter, held, needed",
    [
        (sp.Weibull, "Z", ""),
        (sp.Weibull, "e", ""),
        (sp.Weibull, "m", "i"),
        (sp.RoystonParmar, "Z", ""),
        (sp.RoystonParmar, "w", ""),
        (sp.WeibullPH, "e", "Z"),
        (sp.WeibullPH, "m", "iZ"),
        (sp.WeibullFrailty, "tr", ""),
        (rc.ProportionalIntensityHPP, "e", "iZ"),
        (rc.JelinskiMoranda, "Z", "i"),
        (rc.JelinskiMoranda, "w", "i"),
        (rc.LittlewoodVerrall, "tr", "i"),
    ],
)
def test_a_bayesian_fit_of_data_says_that_it_is_one(fitter, held, needed):
    # The checks it shares with ``fit`` spoke of "This fit"
    x = np.arange(1.0, 13)
    letters = {
        "Z": np.zeros((12, 1)),
        "e": ["worn", "burst"] * 6,
        "tr": x + 9,
        "w": np.full(12, 1.5),
        "i": np.arange(12) if held == "m" else np.ones(12, dtype=int),
        "m": sp.Measurements({0: {0.5: 1.0}}),
    }
    data = sp.SurpyvalData(x, **{k: letters[k] for k in (held, *needed)})
    said = _says(fitter.fit_bayes, data)
    assert said.startswith("This Bayesian fit (fit_bayes) takes no ")
    names_others = " take" in said.partition(". ")[2]
    assert names_others == said.endswith(
        "(By their fit: a fit_bayes may not.)"
    )


def test_a_case_cohort_fit_reads_no_late_entry():
    # -inf is "not left truncated" in every fit; this one refused it
    x = np.array([2.0, 3.0, 5.0, 7.0, 8.0, 9.0, 11.0, 12.0])
    Z = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0])
    c = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    subcohort = np.array([0, 1, 1, 1, 0, 1, 1, 1], bool)
    given = dict(c=c, subcohort=subcohort, cohort_size=20)
    plain = sp.CoxPH.fit_case_cohort(x, Z, **given)
    tl = np.full(8, -np.inf)
    same = sp.CoxPH.fit_case_cohort(x, Z, tl=tl, **given)
    np.testing.assert_allclose(same.params, plain.params)
    tl[0] = 1.0
    late = sp.CoxPH.fit_case_cohort(x, Z, tl=tl, **given)
    np.testing.assert_allclose(late.params, plain.params)


@pytest.mark.parametrize(
    "letter, way",
    [
        ("w", "use CoxPH.fit"),
        ("n", "its own row"),
        ("tr", "With the whole cohort"),
        ("e", "FineGray"),
    ],
)
def test_a_fit_to_a_sampled_cohort_refuses_a_letter(letter, way):
    # Python's TypeError: "unexpected keyword argument"
    ones = np.ones(4)
    with pytest.raises(ValueError, match=way):
        sp.CoxPH.fit_case_cohort(
            [1.0, 2, 3, 4], ones, ones, 9, **{letter: ones}
        )
    with pytest.raises(ValueError, match=way):
        sp.CoxPH.fit_nested_case_control(ones, ones, ones, **{letter: ones})


def _pairs_of_lives():
    """Two series: each value seen between looks half apart, or running at
    the last look, or gone by the first."""
    rng = np.random.default_rng(1)
    z = rng.normal(size=60)
    x = np.exp(np.column_stack([z, z + 0.5 * rng.normal(size=60)]))
    lower = np.floor(2 * x) / 2
    c = np.where(x > 3, 1, np.where(x < 0.5, -1, 2))
    xl = np.where(c == -1, -np.inf, lower)
    xr = np.where(c == 1, np.inf, lower + 0.5)
    return xl, xr, c, np.where(c == 1, lower, lower + 0.5)


COPULA = dict(margins=[sp.Weibull, sp.Weibull])


@pytest.mark.parametrize("family", ["Clayton", "Gaussian", "Vine"])
def test_a_copulas_values_by_their_ranges_alone(family):
    # "tuple index out of range"
    fitter = getattr(multivariate, family)
    xl, xr, c, x = _pairs_of_lives()
    by_flags = fitter.fit(x, c=c, xl=xl, xr=xr, **COPULA)
    got = fitter.fit(xl=xl, xr=xr, **COPULA)
    np.testing.assert_allclose(got.params, by_flags.params, rtol=1e-9)
    assert np.array_equal(got.data.c, c)
    df = pd.DataFrame(np.hstack([xl, xr]), columns=["a", "b", "A", "B"])
    ends = dict(xl_cols=["a", "b"], xr_cols=["A", "B"])
    named = fitter.fit_from_df(df, None, **ends, **COPULA)
    np.testing.assert_allclose(named.params, got.params, rtol=1e-9)


def test_two_series_with_covariates_by_their_ranges_alone():
    xl, xr, c, x = _pairs_of_lives()
    Z = [(np.arange(60) % 2)[:, None] * 1.0] * 2
    both = dict(copula=Clayton, margins=[sp.WeibullPH, sp.WeibullPH])
    fit = multivariate.CopulaRegression.fit
    got = fit(xl=xl, xr=xr, Z=Z, **both)
    flags = fit(x, Z=Z, c=c, xl=xl, xr=xr, **both)
    np.testing.assert_allclose(got.params, flags.params, rtol=1e-9)
    curve = multivariate.BivariateTurnbull.fit(xl=xl, xr=xr)
    flags = multivariate.BivariateTurnbull.fit(x, c=c, xl=xl, xr=xr)
    at = [[0.75, 1.0], [2.0, 1.5]]
    np.testing.assert_allclose(curve.sf(at), flags.sf(at), rtol=1e-9)


def test_ranges_beside_times_of_two_series():
    # Without c the ranges were left out, and x taken as exact
    xl, xr, _, x = _pairs_of_lives()
    with pytest.raises(ValueError, match="both an exact time.*and a range"):
        Clayton.fit(x, xl=xl, xr=xr, **COPULA)
    with pytest.raises(ValueError, match="give both"):
        Clayton.fit(x, xl=xl, **COPULA)
    for given in ({}, {"xl": xl}):
        for fitter in (Clayton, multivariate.Gaussian, multivariate.Vine):
            with pytest.raises(ValueError, match="as xl and xr"):
                fitter.fit(**given, **COPULA)
    # Each value in x or by its range, the other blank
    first = np.arange(60)[:, None] < 20
    mixed = MultivariateSurpyvalData(
        np.where(first, x, np.nan),
        xl=np.where(first, np.nan, xl),
        xr=np.where(first, np.nan, xr),
    )
    assert np.all(mixed.c[:20] == 0)
    read = mixed.c != 2  # (an interval is read by its ends)
    assert np.array_equal(mixed.x[read], x[read])
    assert np.array_equal(mixed.c[20:], _pairs_of_lives()[2][20:])
    same = MultivariateSurpyvalData(x, xl=x, xr=x)
    assert not same.c.any() and np.array_equal(same.x, x)


# -- a distribution, and what else was given for one ------------------------

_X = np.arange(1.0, 13)
_CAUSES = np.array(["worn", "burst"] * 6, dtype=object)
_GAPS = dict(x=np.tile([1.0, 3, 6, 10], 3), i=np.repeat([1, 2, 3], 4))
_READINGS = dict(x=np.tile([1.0, 2, 3], 4), i=np.repeat([1, 2, 3, 4], 3))
TAKES_A_DISTRIBUTION = {
    "AFT": sp.AFT,
    "AH": sp.AH,
    "PH": sp.PH,
    "PO": sp.PO,
    "Frailty": sp.Frailty,
    "AcceleratedLife": lambda d: sp.AcceleratedLife(d, life_models.Power),
    "Discretize": sp.Discretize,
    "Distributional": sp.Distributional,
    "MixtureCure": sp.MixtureCure,
    "ZeroInflated": sp.ZeroInflated,
    "PromotionTimeCure": sp.PromotionTimeCure,
    "PromotionTime": sp.PromotionTime,
    "Equivalence": sp.Equivalence,
    "ServiceAgeing": sp.ServiceAgeing,
    "JointPH": lambda d: sp.JointPH(d, dg.LinearPath),
    "JointAFT": lambda d: sp.JointAFT(d, dg.LinearPath),
    "MixtureModel": sp.MixtureModel,
    "ARA": lambda d: rc.ARA.fit(**_GAPS, dist=d),
    "GeneralizedRenewal": lambda d: rc.GeneralizedRenewal.fit(**_GAPS, dist=d),
    "ParametricCompetingRisks": lambda d: sp.ParametricCompetingRisks.fit(
        _X, _CAUSES, dist=d
    ),
    "ParametricCompetingRisks, bayes": (
        lambda d: sp.ParametricCompetingRisks.fit_bayes(_X, _CAUSES, dist=d)
    ),
    "ParametricMultiState": lambda d: ms.ParametricMultiState.fit(
        _X, _CAUSES, ["new"] * 12, dist=d
    ),
    "DegradationAnalysis": lambda d: dg.DegradationAnalysis.fit(
        **_READINGS, y=_READINGS["x"], threshold=9, distribution=d
    ),
    "DestructiveDegradation": lambda d: dg.DestructiveDegradation.fit(
        _X, _X + np.sin(_X), threshold=20, distribution=d
    ),
    "Clayton": lambda d: Clayton.fit(
        np.column_stack([_X, _X + np.sin(_X)]), margins=[d, sp.Weibull]
    ),
}
#: What is no distribution, and the one it is of
NOT_ONE = {
    "a regression fitter": (sp.WeibullPH, "Weibull"),
    "a fitter without one": (sp.CoxPH, None),
    "the class": (type(sp.Weibull), "Weibull"),
    "a fitted regression": (
        sp.WeibullPH.fit([1.0, 2, 3, 4], [0, 1, 0, 1]),
        "Weibull",
    ),
    "a name": ("weibull", "Weibull"),
    "a number": (3, None),
}


@pytest.mark.parametrize("given", NOT_ONE)
@pytest.mark.parametrize("takes", TAKES_A_DISTRIBUTION)
def test_what_is_no_distribution_is_refused_where_it_is_given(takes, given):
    # Python's AttributeError, of a private name, once the fit was asked for
    wrong, _ = NOT_ONE[given]
    if takes == "DestructiveDegradation" and given == "a name":
        TAKES_A_DISTRIBUTION[takes]("Weibull")  # (it takes a name)
        return
    with pytest.raises(ValueError) as said:
        TAKES_A_DISTRIBUTION[takes](wrong)
    assert "Weibull" in str(said.value) or "distribution" in str(said.value)
    assert "Finite" not in type(said.value).__name__


@pytest.mark.parametrize("given", NOT_ONE)
def test_the_distribution_that_was_meant_is_named(given):
    wrong, meant = NOT_ONE[given]
    for takes in ("Frailty", "PH", "Discretize"):
        said = _says(TAKES_A_DISTRIBUTION[takes], wrong)
        assert (f"Use {takes}({meant})." in said) == (meant is not None), said
