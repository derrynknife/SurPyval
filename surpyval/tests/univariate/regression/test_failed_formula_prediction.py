"""A prediction that fails leaves a model fitted with a formula as it was,
and columns of dtype ``object`` that hold numbers are read as numbers
(#1920)."""

import contextlib
import warnings

import numpy as np
import pandas as pd
import pytest

import surpyval as sp
from surpyval.ml import SurvivalTree

N = 160
GOOD = {"load": 1.5, "group": "c"}


def _frame():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {"group": np.tile(list("abcd"), N // 4), "load": rng.uniform(1, 3, N)}
    )
    df["t"] = rng.weibull(2, N) * 10 * np.exp(-0.2 * df.load)
    df["k"] = np.ceil(df.t / 3)
    df["c"] = (rng.random(N) < 0.2).astype(int)
    df["cause"] = np.where(df.c == 1, None, rng.choice(["p", "q"], N))
    df["site"] = np.repeat(np.arange(N // 8), 8)
    return df


def _plain(fitter, x="t", **kwargs):
    def fit(df, formula):
        return fitter.fit_from_df(
            df, x_col=x, c_col="c", formula=formula, **kwargs
        )

    return fit


def _causes(fitter):
    def fit(df, formula):
        return fitter.fit_from_df(
            df, x_col="t", e_col="cause", formula=formula
        )

    return fit


FAMILIES = {
    "WeibullPH": _plain(sp.WeibullPH),
    "WeibullAFT": _plain(sp.WeibullAFT),
    "WeibullPO": _plain(sp.WeibullPO),
    "WeibullAH": _plain(sp.WeibullAH),
    "RoystonParmarPH": _plain(sp.RoystonParmarPH),
    "CoxPH": _plain(sp.CoxPH),
    "ProportionalOdds": _plain(sp.ProportionalOdds),
    "BuckleyJames": _plain(sp.BuckleyJames),
    "RankAFT": _plain(sp.RankAFT),
    "AdditiveHazards": _plain(sp.AdditiveHazards),
    "AalenAdditive": _plain(sp.AalenAdditive),
    "CoxAalen": _plain(sp.CoxAalen),
    "QuantileRegression": _plain(sp.QuantileRegression),
    "DiscreteTimeRegression": _plain(sp.DiscreteTimeRegression, x="k"),
    "WeibullDistributional": _plain(sp.WeibullDistributional),
    "WeibullMixtureCure": _plain(sp.WeibullMixtureCure),
    "WeibullPromotionTimeCure": _plain(sp.WeibullPromotionTimeCure),
    "WeibullFrailty": _plain(sp.WeibullFrailty, group_col="site"),
    "CoxFrailty": _plain(sp.CoxFrailty, group_col="site"),
    "CoxMixedEffects": _plain(sp.CoxMixedEffects, group_col="site"),
    "CompetingRisksProportionalHazards": _causes(
        sp.CompetingRisksProportionalHazards
    ),
    "ParametricCompetingRisksRegression": _causes(
        sp.ParametricCompetingRisksRegression
    ),
    "SurvivalTree": _plain(SurvivalTree, random_state=0),
}


def _fitted(name, formula="C(group) + load"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return FAMILIES[name](_frame(), formula)


def _predict(name, model, Z):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name == "QuantileRegression":
            out = model.qf(0.5, Z)
        elif "CompetingRisks" in name:
            out = model.cif([5.0], Z, "p")
        else:
            out = model.sf([5.0], Z)
    return np.asarray(out, dtype=float)


@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_every_family_predicts_after_a_failed_prediction(name):
    model = _fitted(name)
    typed = pd.DataFrame([GOOD])
    want = _predict(name, model, typed)
    assert np.isfinite(want).all()
    # a row of a frame of mixed columns: numbers of dtype object
    row = pd.Series(GOOD).to_frame().T
    assert (row.dtypes == object).all()
    np.testing.assert_array_equal(_predict(name, model, row), want)
    text = pd.DataFrame([{**GOOD, "load": "heavy"}])
    with pytest.raises(ValueError, match="Column 'load' of Z.*'heavy'"):
        _predict(name, model, text)
    np.testing.assert_array_equal(_predict(name, model, typed), want)
    with pytest.raises(Exception, match="load"):
        _predict(name, model, row[["group"]])
    np.testing.assert_array_equal(_predict(name, model, typed), want)


def _state(model):
    spec = model._model_spec
    return repr((spec.encoder_state, spec.transform_state))


BAD = {
    "a number as text": {**GOOD, "load": "1.5"},
    "an object": {**GOOD, "load": object()},
    "an unknown level": {**GOOD, "group": "z"},
    "a column short": {"group": "c"},
}
WAYS_IN = {
    "sf": lambda m, Z: m.sf([5.0], Z),
    "ff": lambda m, Z: m.ff([5.0], Z),
    "hf": lambda m, Z: m.hf([5.0], Z),
    "qf": lambda m, Z: m.qf([0.5], Z),
    "cb": lambda m, Z: m.cb([5.0], Z),
    "mean": lambda m, Z: m.mean(Z),
    "random": lambda m, Z: m.random(3, Z, random_state=1),
    "rmst": lambda m, Z: m.rmst(5.0, Z),
    "bound_check": lambda m, Z: m.bound_check("sf", x=5.0, Z=Z),
}


@pytest.mark.parametrize(
    "formula",
    [
        "C(group) + load",
        "group + np.log(load)",
        "C(group) * load + center(load)",
        "poly(load, 2) + group",
    ],
)
def test_no_way_in_changes_the_fitted_formula(formula):
    model = _fitted("WeibullPH", formula)
    want, state = model.sf([5.0], GOOD), _state(model)
    for ask in WAYS_IN.values():
        for Z in BAD.values():
            # (poly reads the text "1.5" as the number; the rest fail)
            with contextlib.suppress(Exception):
                ask(model, pd.DataFrame([Z]))
            assert _state(model) == state
    np.testing.assert_array_equal(model.sf([5.0], GOOD), want)


def test_the_value_is_the_formulas_own():
    # A Weibull proportional hazards survival, from the coefficients
    model = _fitted("WeibullPH", "group + np.log(load)")
    alpha, beta, *coefs = model.params
    levels = {"b": coefs[0], "c": coefs[1], "d": coefs[2]}
    eta = levels["c"] + coefs[3] * np.log(1.5)
    want = np.exp(-((5.0 / alpha) ** beta) * np.exp(eta))
    row = pd.Series(GOOD).to_frame().T
    np.testing.assert_allclose(model.sf([5.0], row), want, rtol=1e-12)


def test_missing_numbers_are_nan_and_change_nothing():
    model = _fitted("WeibullPH")
    want = model.sf([5.0], GOOD)
    for missing in (None, np.nan, pd.NA):
        out = model.sf(
            [5.0, 5.0], pd.DataFrame([{**GOOD, "load": missing}, GOOD])
        )
        assert np.isnan(out[0]) and out[1] == want[0]


@pytest.mark.parametrize("dtype", ["category", "Float64", object])
def test_other_dtypes_that_hold_numbers(dtype):
    model = _fitted("WeibullPH")
    Z = pd.DataFrame([GOOD, {**GOOD, "load": 2.0}])
    np.testing.assert_array_equal(
        model.sf([5.0, 5.0], Z.astype({"load": dtype})),
        model.sf([5.0, 5.0], Z),
    )


def test_text_that_a_formula_computes_a_number_from_is_read():
    model = _fitted("WeibullPH", "I(group == 'a') + load")
    row = pd.Series({**GOOD, "group": "a"}).to_frame().T
    np.testing.assert_array_equal(
        model.sf([5.0], row),
        model.sf([5.0], pd.DataFrame(row.to_dict("list"))),
    )


def test_a_computed_term_names_the_column_of_text():
    model = _fitted("WeibullPH", "group + np.log(load)")
    with pytest.raises(ValueError, match="Column 'load' of Z.*'heavy'"):
        model.sf([5.0], {**GOOD, "load": "heavy"})


def test_a_loaded_model_too():
    model = sp.from_dict(_fitted("WeibullPH").to_dict())
    want = model.sf([5.0], GOOD)
    with pytest.raises(ValueError, match="Column 'load' of Z"):
        model.sf([5.0], {**GOOD, "load": "heavy"})
    np.testing.assert_array_equal(model.sf([5.0], GOOD), want)
