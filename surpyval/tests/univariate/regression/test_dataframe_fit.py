"""
Tests for fitting and predicting parametric regression models directly from
pandas DataFrames, retaining covariate names and supporting formulas.
"""

import json
import warnings

import numpy as np
import pandas as pd
import pytest

import surpyval
from surpyval import AFT, PO, AcceleratedLife, Weibull, WeibullPH
from surpyval.life_models import Power
from surpyval.univariate.regression import CoxPH
from surpyval.univariate.regression.regression_data import (
    design_matrix_from_df,
    prepare_Z,
)


def _make_df(seed=0, n=200):
    rng = np.random.default_rng(seed)
    age = rng.normal(50, 10, n)
    sex = rng.choice(["M", "F"], n)
    beta = 0.03 * (age - 50) + np.where(sex == "M", 0.4, 0.0)
    # Draw the baseline Weibull(10, 2) from the seeded generator rather than
    # ``Weibull.random`` (which uses the global RNG) so the fixture is fully
    # deterministic and does not depend on test-execution order.
    x = 10.0 * (-np.log(rng.uniform(size=n))) ** (1 / 2.0) * np.exp(-beta / 2)
    c = np.zeros(n)
    return pd.DataFrame({"time": x, "age": age, "sex": sex, "censored": c})


PARAMETRIC_FITTERS = [
    WeibullPH,
    AFT(Weibull),
    PO(Weibull),
]


@pytest.mark.parametrize("fitter", PARAMETRIC_FITTERS)
def test_fit_from_df_keeps_feature_names(fitter):
    df = _make_df()
    model = fitter.fit_from_df(
        df, x_col="time", Z_cols=["age"], c_col="censored"
    )
    assert model.feature_names == ["age"]
    assert model.formula is None


@pytest.mark.parametrize("fitter", PARAMETRIC_FITTERS)
def test_predict_from_df_matches_array(fitter):
    df = _make_df()
    model = fitter.fit_from_df(
        df, x_col="time", Z_cols=["age"], c_col="censored"
    )
    sub = df[["age"]].head(3)
    from_df = model.sf([5, 10, 15], sub)
    from_arr = model.sf([5, 10, 15], sub.values)
    assert np.allclose(from_df, from_arr)


@pytest.mark.parametrize("fitter", PARAMETRIC_FITTERS)
def test_predict_from_df_selects_correct_columns(fitter):
    # The predict DataFrame has extra columns and a different order: the
    # model must still select the column it was trained on.
    df = _make_df()
    model = fitter.fit_from_df(
        df, x_col="time", Z_cols=["age"], c_col="censored"
    )
    reordered = df[["age"]].head(3)
    scrambled = pd.DataFrame(
        {
            "junk": [1, 2, 3],
            "age": reordered["age"].values,
            "sex": ["M", "F", "M"],
        }
    )
    assert np.allclose(model.sf([7], reordered), model.sf([7], scrambled))


def test_formula_with_categorical():
    df = _make_df()
    model = WeibullPH.fit_from_df(
        df, x_col="time", formula="age + sex", c_col="censored"
    )
    assert model.formula == "age + sex"
    # Categorical 'sex' should be expanded into dummy columns.
    assert "age" in model.feature_names
    assert any(name.startswith("sex") for name in model.feature_names)

    # Prediction on a fresh DataFrame uses the same encoding.
    new_df = pd.DataFrame({"age": [60.0, 40.0], "sex": ["M", "F"]})
    sf = model.sf([5, 10], new_df)
    assert sf.shape == (2,)
    assert np.all((sf >= 0) & (sf <= 1))


def test_formula_and_z_cols_are_mutually_exclusive():
    df = _make_df()
    with pytest.raises(ValueError):
        WeibullPH.fit_from_df(df, x_col="time", Z_cols=["age"], formula="age")


def test_requires_z_cols_or_formula():
    df = _make_df()
    with pytest.raises(ValueError):
        WeibullPH.fit_from_df(df, x_col="time")


def test_unknown_column_raises():
    df = _make_df()
    with pytest.raises(ValueError):
        WeibullPH.fit_from_df(
            df, x_col="time", Z_cols=["not_a_column"], c_col="censored"
        )


def test_predicting_df_on_array_fit_model_raises():
    df = _make_df()
    model = WeibullPH.fit(
        x=df["time"].values,
        Z=df[["age"]].values,
        c=df["censored"].values,
    )
    with pytest.raises(ValueError):
        model.sf([5], df[["age"]].head(2))


def test_single_string_z_col():
    df = _make_df()
    model = WeibullPH.fit_from_df(
        df, x_col="time", Z_cols="age", c_col="censored"
    )
    assert model.feature_names == ["age"]
    assert np.isfinite(model.sf([5], df[["age"]].head(1))).all()


def test_accelerated_life_fit_from_df():
    rng = np.random.default_rng(0)
    stresses = np.repeat([1.0, 2.0, 3.0, 4.0], 40)
    # Seeded Weibull(100/stress, 3) draw (not the global-RNG Weibull.random).
    x = (100 / stresses) * (-np.log(rng.uniform(size=len(stresses)))) ** (
        1 / 3.0
    )
    df = pd.DataFrame(
        {"time": x, "stress": stresses, "censored": np.zeros_like(x)}
    )
    model = AcceleratedLife(Weibull, Power).fit_from_df(
        df, x_col="time", Z_cols=["stress"], c_col="censored"
    )
    assert model.feature_names == ["stress"]
    sub = df[["stress"]].head(2)
    assert np.allclose(model.sf([50], sub), model.sf([50], sub.values))


def test_coxph_formula_predict_from_df():
    df = _make_df()
    model = CoxPH.fit_from_df(
        df, x_col="time", formula="age + sex", c_col="censored"
    )
    assert "age" in model.feature_names
    new_df = pd.DataFrame({"age": [60.0, 40.0], "sex": ["M", "F"]})
    sf = model.sf([5, 10], new_df)
    assert sf.shape == (2,)
    assert np.all((sf >= 0) & (sf <= 1))


def test_formula_is_the_str_given_for_every_fitter():
    # Cox, Buckley-James and the competing-risks PH model kept a parsed
    # formulaic.Formula, every other model the str it was given; a Cox
    # model's formula also turned into a str on a save/load round trip
    # (sweep decision 2, principle 21).
    import surpyval
    from surpyval import BuckleyJames, CompetingRisksProportionalHazards

    df = _make_df()
    rng = np.random.default_rng(1)
    df["cause"] = rng.choice(["a", "b"], len(df))
    df["id"] = np.arange(len(df))
    df["start"] = 0.0
    models = [
        CoxPH.fit_from_df(df, "time", formula="age + sex", c_col="censored"),
        CoxPH.fit_tvc_from_df(
            df, "id", "start", "time", "censored", formula="age + sex"
        ),
        BuckleyJames.fit_from_df(
            df, "time", formula="age + sex", c_col="censored"
        ),
        CompetingRisksProportionalHazards.fit_from_df(
            df, "time", "cause", formula="age + sex", c_col="censored"
        ),
        WeibullPH.fit_from_df(df, "time", formula="age + sex"),
    ]
    for model in models:
        assert type(model.formula) is str
        assert model.formula == "age + sex"
        restored = surpyval.from_dict(model.to_dict())
        assert restored.formula == model.formula


@pytest.mark.parametrize("fitter", PARAMETRIC_FITTERS)
def test_571_fit_from_df_reads_interval_columns(fitter):
    # Interval-censored rows (a failure found at an inspection) were
    # expressible in fit, as a two-column x, but not in fit_from_df, which
    # had no xl_col / xr_col (#571). Both now give the same model.
    df = _make_df()
    df["lo"] = np.floor(df["time"])
    df["hi"] = df["lo"] + 1.0
    df["c"] = 2
    # Still running at the last inspection: (lo, inf), right censored.
    df.loc[:19, "hi"] = np.inf
    from_df = fitter.fit_from_df(
        df, xl_col="lo", xr_col="hi", c_col="c", Z_cols=["age"]
    )
    x = df[["lo", "hi"]].to_numpy()
    direct = fitter.fit(x, df[["age"]].to_numpy(), c=df["c"].to_numpy())
    np.testing.assert_allclose(from_df.params, direct.params, rtol=1e-10)
    assert from_df.feature_names == ["age"]


def test_571_fit_from_df_takes_the_times_once():
    df = _make_df()
    df["lo"] = np.floor(df["time"])
    for kwargs in (
        {"x_col": "time", "xl_col": "lo", "xr_col": "time"},
        {"xl_col": "lo"},
        {},
    ):
        with pytest.raises(
            ValueError, match="Give the times exactly once|both an exact time"
        ):
            WeibullPH.fit_from_df(df, Z_cols=["age"], **kwargs)


def _semi_parametric_fits():
    from surpyval import (
        AdditiveHazards,
        BuckleyJames,
        CoxFrailty,
        ProportionalOdds,
        WeibullFrailty,
    )

    grouped = {"group_col": "g"}
    return [
        (CoxPH, {}),
        (ProportionalOdds, {}),
        (AdditiveHazards, {}),
        (BuckleyJames, {}),
        (CoxFrailty, grouped),
        (WeibullFrailty, grouped),
        (WeibullPH, {}),
    ]


@pytest.mark.parametrize("fitter, extra", _semi_parametric_fits())
def test_663_fit_from_df_names_a_missing_column(fitter, extra):
    # A missing x_col was a bare KeyError, a missing Z_cols entry "['zz']
    # not in dataframe columns", without the columns there are (#663);
    # the parametric families' message (#571).
    df = _make_df(n=40)
    df["g"] = np.arange(40) % 4
    columns = str(list(df.columns))
    with pytest.raises(ValueError) as info:
        fitter.fit_from_df(df, x_col="tme", Z_cols=["age"], **extra)
    assert str(info.value) == (
        "x_col='tme' is not a column of the DataFrame; its columns are "
        + columns
    )
    with pytest.raises(ValueError) as info:
        fitter.fit_from_df(df, x_col="time", Z_cols=["age", "zz"], **extra)
    assert str(info.value) == (
        "Z_cols entry 'zz' is not a column of the DataFrame; its columns "
        "are " + columns
    )
    with pytest.raises(ValueError, match="c_col='cens' is not a column"):
        fitter.fit_from_df(
            df, x_col="time", Z_cols=["age"], c_col="cens", **extra
        )


def _text_frame(dtype):
    rng = np.random.default_rng(11)
    n = 24
    return pd.DataFrame(
        {
            "t": 10 * rng.weibull(2.0, n),
            "g": ["x", "y"] * (n // 2),
            "load": rng.uniform(1, 3, n),
            "dose": pd.Series(["1", "2", "4"] * (n // 3), dtype=dtype),
        }
    )


@pytest.mark.parametrize(
    "formula, term",
    [
        ("np.log(dose)", "np.log(dose)"),
        ("I(dose ** 2)", "I(dose ** 2)"),
        ("g + center(dose)", "center(dose)"),
        ("bs(dose, df=4)", "bs(dose, df=4)"),
        ("I(g == 'x') + I(load + dose)", "I(load + dose)"),
        ("I(np.abs(dose))", "I(np.abs(dose))"),
    ],
)
@pytest.mark.parametrize("dtype", ["string", "object", "category"])
@pytest.mark.parametrize("fitter", [WeibullPH, CoxPH])
def test_fit_names_the_text_column_a_formula_computes_from(
    fitter, dtype, formula, term
):
    # It was formulaic's FactorEvaluationError, quoting pandas or numpy,
    # with no word on the column.
    with pytest.raises(ValueError) as refusal:
        fitter.fit_from_df(_text_frame(dtype), x_col="t", formula=formula)
    said = str(refusal.value)
    assert f"The formula term {term!r} cannot be computed" in said
    assert "'dose' (it has '1')" in said
    assert "df['dose'] = pandas.to_numeric(df['dose'])" in said
    assert "C(dose)" in said
    assert "'g'" not in said.split(", which hold text")[0].split("from")[1]


def test_fit_names_a_string_column_that_fails_after_it_is_read():
    # A pandas ``string`` column is read as numbers, and failed as a bare
    # TypeError where it is multiplied, or a bare ValueError at the end.
    df = _text_frame("string")
    with pytest.raises(ValueError, match="'g:dose:load'.*'dose' \\(it has"):
        WeibullPH.fit_from_df(df, x_col="t", formula="g:dose:load")
    df["dose"] = pd.Series(["1", "2", "n/a"] * 8, dtype="string")
    with pytest.raises(ValueError, match="'dose' \\(it has 'n/a'\\)"):
        WeibullPH.fit_from_df(df, x_col="t", formula="load + dose")
    # What the message says to do
    WeibullPH.fit_from_df(df, x_col="t", formula="load + C(dose)")


def test_a_formula_that_fails_on_something_else_says_so():
    # Text columns are there, but are not the cause
    df = _text_frame("string")
    with pytest.raises(Exception, match="'zz' is not defined"):
        WeibullPH.fit_from_df(df, x_col="t", formula="C(dose) + np.log(zz)")
    model = WeibullPH.fit_from_df(
        df, x_col="t", formula="I(g == 'x') + np.log(load)"
    )
    with pytest.raises(Exception, match="'load' is not defined"):
        model.sf(5.0, df.drop(columns="load"))


@pytest.mark.parametrize(
    "formula", ["I(dose.astype(float))", "I(dose + dose)"]
)
def test_prediction_names_the_text_column_a_formula_computes_from(formula):
    df = _text_frame("string")
    # (fitted to numbers: a fit to text that joins it is refused)
    df["dose"] = pd.to_numeric(df["dose"])
    model = WeibullPH.fit_from_df(df, x_col="t", formula=formula)
    rows = df.head(2).assign(dose=pd.Series(["2", "low"], dtype="string"))
    with pytest.raises(ValueError, match="Column 'dose' of Z .* has 'low'"):
        model.sf(5.0, rows)


@pytest.mark.parametrize(
    "formula, said",
    [
        ("C(g, contr.treatment('zz'))", "not among the provided levels"),
        ("C(g, contr.treatment(1))", "not among the provided levels"),
        ("C(g, contr.treatment(2))", "not among the provided levels"),
        ("I((g == 'x') * when)", "."),
        ("I((g == 'x') * (when - when.min()) + when)", "."),
        ("I(load[g == 'x'])", "."),
        ("I(np.dot(load, [1, 2]) * (g == 'x'))", "."),
        ("I(g.str.len() / None)", "NoneType"),
    ],
)
def test_a_text_column_read_correctly_is_not_blamed(formula, said):
    # The factor fails with numbers in place of ``g`` too.
    df = _text_frame("string")
    df["when"] = pd.date_range("2026-01-01", periods=len(df))
    with pytest.raises(Exception, match=said) as failure:
        WeibullPH.fit_from_df(df, x_col="t", formula=formula)
    assert "holds text" not in str(failure.value)
    assert "hold text" not in str(failure.value)


def test_only_the_text_columns_that_fail_are_named():
    df = _text_frame("string").assign(size=["1", "2", "3"] * 8)
    formula = "I((g == 'x') + np.log(dose) + np.log(size))"
    with pytest.raises(ValueError, match="hold text") as refusal:
        WeibullPH.fit_from_df(df, x_col="t", formula=formula)
    assert "column(s) 'dose' (it has '1'), 'size' (it has '1')" in str(
        refusal.value
    )
    formula = "C(g, contr.treatment('x')) + np.log(dose)"
    with pytest.raises(ValueError, match="term 'np.log\\(dose\\)'"):
        WeibullPH.fit_from_df(df, x_col="t", formula=formula)


@pytest.mark.parametrize("name", ["max", "str", "type"])
def test_a_text_column_named_as_a_builtin(name):
    df = _text_frame("string")
    df[name] = ["1", "n/a", "3"] * 8
    with pytest.raises(ValueError, match=f"'{name}' \\(it has 'n/a'\\)"):
        WeibullPH.fit_from_df(df, x_col="t", formula=f"I({name}.astype(int))")


def test_prediction_blames_the_text_that_fails():
    df = _text_frame("string")
    model = WeibullPH.fit_from_df(
        df, x_col="t", formula="C(g, contr.treatment('x')) + np.log(load)"
    )
    row = df.iloc[1:2]  # (without the reference level)
    with pytest.raises(Exception, match="'load' is not defined"):
        model.sf(5.0, row.drop(columns="load"))
    with pytest.raises(ValueError, match="Column 'load' .* has 'low'"):
        model.sf(5.0, row.assign(load="low"))
    model = WeibullPH.fit_from_df(df, x_col="t", formula="I(load)")
    for dtype in ("object", "category"):
        load = pd.Series(["2", "low", "3"], dtype=dtype)
        with pytest.raises(ValueError, match="Column 'load' of Z"):
            model.sf(5.0, df.head(3).assign(load=load))


# -- text that spells numbers -----------------------------------------------


def _spelt_frame():
    """Lives, and a dose as a pandas ``string`` column of numbers."""
    rng = np.random.default_rng(2)
    n = 60
    dead = rng.uniform(size=n) >= 0.2
    t = np.round(8 * rng.weibull(1.6, n) + 0.2, 2)
    return pd.DataFrame(
        {
            "t": t,
            "count": np.ceil(t).astype(int),
            "c": (~dead).astype(int),
            "e": np.where(dead, np.where(np.arange(n) % 2, "a", "b"), None),
            "dose": pd.Series(["1", "2", "4"] * 20, dtype="string"),
            "load": rng.uniform(1, 2, n),
            "group": np.repeat(np.arange(12), 5),
            "id": np.arange(n),
            "start": 0.0,
        }
    )


_LIVES = {"x_col": "t", "c_col": "c"}
_ROWS = {"i_col": "id", "xl_col": "start", "xr_col": "t", "c_col": "c"}
# Each fit from a DataFrame that takes a formula (one name a definition)
FITS = {
    **{
        name: ("fit_from_df", _LIVES)
        for name in (
            "WeibullPH",
            "WeibullAFT",
            "WeibullPO",
            "WeibullAH",
            "RoystonParmarPH",
            "WeibullDistributional",
            "WeibullMixtureCure",
            "CoxPH",
            "IntervalCoxPH",
            "ProportionalOdds",
            "BuckleyJames",
            "RankAFT",
            "QuantileRegression",
            "AalenAdditive",
            "AdditiveHazards",
            "CoxAalen",
        )
    },
    "DiscreteTimeRegression": (
        "fit_from_df",
        {"x_col": "count", "c_col": "c"},
    ),
    **{
        name: ("fit_from_df", {**_LIVES, "group_col": "group"})
        for name in ("WeibullFrailty", "CoxFrailty", "CoxMixedEffects")
    },
    **{
        name: ("fit_from_df", {**_LIVES, "e_col": "e"})
        for name in (
            "CompetingRisksProportionalHazards",
            "ParametricCompetingRisksRegression",
        )
    },
    "WeibullPH[tvc]": ("fit_tvc_from_df", _ROWS),
    "WeibullAFT[tvc]": ("fit_tvc_from_df", _ROWS),
    "CoxPH[tvc]": ("fit_tvc_from_df", _ROWS),
}


@pytest.mark.parametrize("name", FITS)
def test_issue_2043_every_fit_reads_text_that_spells_numbers_one_way(name):
    # ``dose * 2`` of "2" was 22, with no word, and a model fitted to the
    # column alone refused the very rows it was fitted to.
    method, columns = FITS[name]
    fit = getattr(getattr(surpyval, name.split("[")[0]), method)
    df = _spelt_frame()
    numbers = df.assign(dose=pd.to_numeric(df["dose"]).astype(float))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(
            ValueError, match="'dose' \\(it has '1'\\)"
        ) as said:
            fit(df, formula="load + I(dose * 2)", **columns)
        assert "it joins text, so that '1' gives '11'" in str(said.value)
        assert "pandas.to_numeric(df['dose'])" in str(said.value)
        spelt = fit(df, formula="load + dose", **columns)
        plain = fit(numbers, formula="load + dose", **columns)
        x = [2.0, 3.0, 6.0]
        np.testing.assert_array_equal(
            spelt.sf(x, df.head(3)), plain.sf(x, numbers.head(3))
        )


@pytest.mark.parametrize(
    "formula, kept",
    [
        # the text as such, whatever it spells
        ("C(dose)", [0, 1, 0]),
        ("I(dose == '2')", [0, 1, 0]),
        ("I(dose.str.len())", [1, 1, 1]),
        ("I(dose.str.replace('4', '3'))", [1, 2, 3]),
        ("I('1' + dose)", [11, 12, 14]),
        # recodes, which with numbers would match nothing
        ("dose.replace('4', '3')", [1, 2, 3]),
        ("dose.replace({'1': '10', '2': '20', '4': '40'})", [10, 20, 40]),
        ("dose.replace('^4$', '3', regex=True)", [1, 2, 3]),
        ("dose.where(dose != '4', '3')", [1, 2, 3]),
        ('I(dose.mask(dose == "4", "3"))', [1, 2, 3]),
        ("I(dose.mask((load * 2 > 0) & (dose == '4'), '3'))", [1, 2, 3]),
        ("dose.case_when([(dose == '4', '3')])", [1, 2, 3]),
        ("dose.mask(dose == '4')", [1, 2, np.nan]),
        ("dose.where(dose != '4')", [1, 2, np.nan]),
        ("I(dose.shift(1).fillna('1'))", [1, 1, 2]),
        # and the numbers it spells
        ("dose", [1, 2, 4]),
        ("I(dose)", [1, 2, 4]),
        ("I(dose.astype(float) * 2)", [2, 4, 8]),
        ("dose + I(dose == '2')", [1, 2, 4]),
    ],
)
def test_issue_2043_what_a_string_column_gave_it_gives(formula, kept):
    df = _spelt_frame()
    Z, names, spec = design_matrix_from_df(df, None, formula)
    np.testing.assert_array_equal(Z[:3, 0], kept)
    np.testing.assert_array_equal(prepare_Z(df.head(3), names, spec), Z[:3])


@pytest.mark.parametrize(
    "formula, why",
    [
        (
            "I(dose.replace('4', '3') * 2)",
            "joins text, so that '1' gives '11'",
        ),
        (
            "I(dose.where(dose != '4', dose + dose))",
            "joins text, so that '4' gives '44'",
        ),
        ("I(dose.fillna('0') + dose)", "joins text, so that '1' gives '11'"),
        # (pandas before 2.3 refuses the sum of text itself)
        ("I(dose.sum())", ("joins text", "reduction 'sum'")),
        # no text of the formula's own: the numbers were meant
        (
            "I(dose.replace(4, 3))",
            "compares text, so that '4' gives '4', where the number gives 3",
        ),
        (
            "I(dose.mask(dose == 4))",
            "'4' gives '4', where the number gives nan",
        ),
        ("I((dose + load).max())", "TypeError"),
    ],
)
def test_issue_2043_a_term_that_misreads_text_says_how(formula, why):
    with pytest.raises(ValueError, match="'dose' \\(it has") as said:
        design_matrix_from_df(_spelt_frame(), None, formula)
    either = (why,) if isinstance(why, str) else why
    assert any(w in str(said.value) for w in either)


def test_issue_2043_the_greatest_of_text_is_not_that_of_numbers():
    df = _spelt_frame().assign(
        dose=pd.Series(["9", "10"] * 30, dtype="string")
    )
    with pytest.raises(
        ValueError, match="gives '9', where the number gives 10"
    ):
        design_matrix_from_df(df, None, "I(dose.max())")


def test_issue_2043_a_recode_of_text_fits_in_rows_of_a_path_too():
    df = _spelt_frame()
    formula = "dose.replace('4', '3')"
    recoded = df.assign(dose=df["dose"].replace("4", "3").astype(float))
    model, plain = (
        WeibullPH.fit_tvc_from_df(d, formula=f, **_ROWS)
        for d, f in ((df, formula), (recoded, "dose"))
    )
    np.testing.assert_array_equal(model.params, plain.params)


@pytest.mark.parametrize("dtype", ["string", "object", "str", "category"])
@pytest.mark.parametrize(
    "formula",
    ["I(load * 2)", "I(load + load)", "I(load.sum())", "I(np.round(load))"],
)
def test_issue_2043_a_prediction_joins_no_text(dtype, formula):
    # Fitted to numbers: text of digits gave 22 for 2 * 2, or a number
    # that was never rounded
    df = _spelt_frame()
    _, names, spec = design_matrix_from_df(df, None, formula)
    rows = df.head(3).assign(load=pd.Series(["2", "2.5", "3"], dtype=dtype))
    with pytest.raises(ValueError, match="Column 'load' of Z does not hold"):
        prepare_Z(rows, names, spec)


def test_issue_2043_a_string_column_is_named_only_for_what_it_did():
    df = _spelt_frame()
    _, names, spec = design_matrix_from_df(df, None, "dose + np.log(load)")
    words = pd.Series(["2", "low", None], dtype="string")
    with pytest.raises(ValueError, match="Column 'dose' .* has 'low'"):
        prepare_Z(df.head(3).assign(dose=words), names, spec)
    when = pd.Series(pd.date_range("2026-01-01", periods=3))
    with pytest.raises(Exception) as said:
        prepare_Z(df.head(3).assign(load=when), names, spec)
    assert "'dose'" not in str(said.value)
    # a missing value is a missing prediction
    missing = pd.Series(["2", None, "4"], dtype="string")
    got = prepare_Z(df.head(3).assign(dose=missing), names, spec)
    assert np.isnan(got[1]).all() and np.array_equal(got[[0, 2], 0], [2, 4])


@pytest.mark.parametrize("dtype", ["object", "str", "category"])
@pytest.mark.parametrize("value", [2.0, 0.0])
def test_issue_2043_numbers_are_not_taken_for_categories(dtype, value):
    # Text of these types is coded as categories; a number then went into
    # the column of every level (0: the first level).
    df = _spelt_frame()
    df["dose"] = df["dose"].astype(object).astype(dtype)
    Z, names, spec = design_matrix_from_df(df, None, "I(dose)")
    assert names == ["I(dose)[T.2]", "I(dose)[T.4]"]
    np.testing.assert_array_equal(prepare_Z(df.head(3), names, spec), Z[:3])
    with pytest.raises(ValueError, match="'I\\(dose\\)' was .* 'dose' of Z"):
        prepare_Z(df.head(3).assign(dose=value), names, spec)
    rows = df.head(2).assign(dose=np.nan)
    assert np.isnan(prepare_Z(rows, names, spec)).all()


@pytest.mark.parametrize("dtype", ["Int64", "Float64", "int64"])
def test_issue_2043_nullable_numbers_are_numbers(dtype):
    df = _spelt_frame()
    df["dose"] = pd.to_numeric(df["dose"]).astype(dtype)
    Z, names, spec = design_matrix_from_df(df, None, "dose + I(dose * 2)")
    np.testing.assert_array_equal(Z[:3], [[1, 2], [2, 4], [4, 8]])
    np.testing.assert_array_equal(prepare_Z(df.head(3), names, spec), Z[:3])


@pytest.mark.parametrize("dtype", ["string", "object", "category"])
@pytest.mark.parametrize(
    "term, read",
    [
        ("I(dose == 4)", False),
        ("I(dose != 4)", False),
        ("I(dose.isin([4]))", False),
        ("dose.map({1: 10, 2: 3, 4: 5})", False),
        ("I(dose == '4')", True),
        ("I(dose != '4')", True),
        ("I(dose.isin(['9', '4']))", True),
        ("I(dose == 9)", True),  # (0 at every row either way)
    ],
)
def test_text_compared_with_a_number_is_refused(dtype, term, read):
    # "4" == 4 is false: the term was 0 at every row, and nothing failed.
    df = _text_frame(dtype)
    formula = f"load + {term}"
    if read:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # (I(dose == 9) is constant)
            WeibullPH.fit_from_df(df, x_col="t", formula=formula)
        return
    with pytest.raises(ValueError, match="compares text with a number"):
        WeibullPH.fit_from_df(df, x_col="t", formula=formula)


def test_prediction_refuses_text_compared_with_a_number():
    # Fitted with numbers and asked with text, sf was that of the other
    # doses, with no word.
    text = _text_frame("string")
    numbers = text.assign(dose=text["dose"].astype(float))
    model = WeibullPH.fit_from_df(numbers, x_col="t", formula="I(dose == 4)")
    with pytest.raises(ValueError, match="Column 'dose' of Z .* has '4'"):
        model.sf(5.0, text.head(3))
    # (a row that is no 4 is 0 either way)
    assert model.sf(5.0, text.head(1)) == model.sf(5.0, numbers.head(1))


def test_a_name_in_backticks_is_not_a_part_of_it():
    df = _text_frame("string").rename(columns={"g": "my dose"})
    df["my dose"] = pd.Series(["1", "2"] * (len(df) // 2), dtype="string")
    with pytest.raises(ValueError, match="joins text") as said:
        WeibullPH.fit_from_df(df, x_col="t", formula="I(`my dose` * 2)")
    named = str(said.value).split(", which hold text")[0]
    assert "'my dose'" in named and "'dose'" not in named


# -- a recode of text, on every pandas ---------------------------------------

_RECODE = "dose.case_when([(dose == '4', '3')])"


@pytest.mark.parametrize(
    "formula, kept",
    [
        ("gap.case_when([(gap.isin(['4']), '3')])", [1, np.nan, 3]),
        ("dose.case_when([(dose == '4', lambda s: '3')])", [1, 2, 3]),
        (
            "dose.case_when([(dose == '4', '3'), (dose == '1', '7')])",
            [7, 2, 3],
        ),
        ("I(dose.case_when([(dose == '4', '3')]).str.zfill(2))", [1, 2, 3]),
        ("I(dose.str.strip().case_when([(dose == '4', '3')]))", [1, 2, 3]),
        ("dose.map(lambda v: '3' if v == '4' else v)", [1, 2, 3]),
        ("dose.apply(lambda v: '3' if v == '4' else v)", [1, 2, 3]),
        ("dose.transform(lambda v: '3' if v == '4' else v)", [1, 2, 3]),
        ("I(dose.map(float) * 2)", [2, 4, 8]),
        # a DataFrame made in the formula has such columns too
        ("I(dose.to_frame()['dose'].map(lambda v: v))", [1, 2, 4]),
        ("I(dose.to_frame().map(lambda v: v)['dose'])", [1, 2, 4]),
    ],
)
def test_issue_2446_a_recode_of_a_string_column_is_read_as_it_is(
    formula, kept
):
    # Before pandas 3.1 these gave text of another type: categories
    df = _spelt_frame().assign(
        gap=pd.Series(["1", None, "4"] * 20, dtype="string")
    )
    Z, names, spec = design_matrix_from_df(df, None, formula)
    assert Z.shape[1] == 1
    np.testing.assert_array_equal(Z[:3, 0], kept)
    np.testing.assert_array_equal(prepare_Z(df.head(3), names, spec), Z[:3])


@pytest.mark.parametrize(
    "formula",
    [
        # the user's own objects, or what every pandas gives
        "own",
        "own.case_when([(own == '4', '3')])",
        "own.map(lambda v: v)",
        "dose.astype(object)",
        "dose.astype(str)",
        "dose.apply(lambda s: s.astype(object), by_row=False)",
        "dose.map({'1': '1', '2': '2', '4': '4'})",
        "dose.case_when([(dose == '4', own)])",
        "C(dose.case_when([(dose == '9', '3')]))",
    ],
)
def test_issue_2446_what_is_no_string_column_is_still_categories(formula):
    df = _spelt_frame().assign(
        own=pd.Series(["1", "2", "4"] * 20, dtype=object)
    )
    Z, names, spec = design_matrix_from_df(df, None, formula)
    np.testing.assert_array_equal(Z[:3], [[0, 0], [1, 0], [0, 1]])
    np.testing.assert_array_equal(prepare_Z(df.head(3), names, spec), Z[:3])


@pytest.mark.parametrize("storage", ["python", "pyarrow"])
@pytest.mark.parametrize(
    "formula, kept",
    [
        ("gap.map(float, na_action='ignore')", [1, np.nan, 4]),
        ("gap.map(int, na_action='ignore')", [1, np.nan, 4]),
        ("gap.map(len, na_action='ignore')", [1, np.nan, 1]),
        ("gap.map(lambda v: v == '4', na_action='ignore')", [0, np.nan, 1]),
        (
            "gap.map(lambda v: 2.5 if v == '4' else 1, na_action='ignore')",
            [1, np.nan, 2.5],
        ),
        (
            "gap.map(lambda v: 2**70 if v == '4' else 1, na_action='ignore')",
            [1, np.nan, 2.0**70],
        ),
        ("I(gap.to_frame().map(float, na_action='ignore')['gap'])", None),
        ("dose.map(lambda v: '3' if v == '4' else v)", [1, 2, 3]),
        (_RECODE, [1, 2, 3]),
    ],
)
def test_issue_2446_a_recode_to_numbers_past_a_gap_gives_numbers(
    formula, kept, storage
):
    # Numbers with a missing value were ``object``: categories. (Also on
    # pandas 3.1, where the text is stored as Python strings.)
    if storage == "pyarrow":
        pytest.importorskip("pyarrow")
    dtype = pd.StringDtype(storage)
    df = _spelt_frame().assign(
        gap=pd.Series(["1", None, "4"] * 20, dtype=dtype)
    )
    df["dose"] = df["dose"].astype(dtype)
    Z, names, spec = design_matrix_from_df(df, None, formula)
    assert Z.shape[1] == 1
    np.testing.assert_array_equal(Z[:3, 0], kept or [1, np.nan, 4])
    np.testing.assert_array_equal(prepare_Z(df.head(3), names, spec), Z[:3])


@pytest.mark.parametrize("name", FITS)
def test_issue_2446_every_fit_takes_the_recodes_alike(name):
    method, columns = FITS[name]
    fit = getattr(getattr(surpyval, name.split("[")[0]), method)
    df = _spelt_frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        case, where = (
            fit(df, formula=f"load + {recode}", **columns)
            for recode in (_RECODE, "dose.where(dose != '4', '3')")
        )
        x = [2.0, 3.0, 6.0]
        np.testing.assert_array_equal(
            case.sf(x, df.head(3)), where.sf(x, df.head(3))
        )


def test_issue_2446_a_recode_is_saved_and_loaded():
    df = _spelt_frame()
    model = WeibullPH.fit_from_df(df, formula=f"load + {_RECODE}", **_LIVES)
    assert len(model.params) == 4
    again = surpyval.from_dict(json.loads(json.dumps(model.to_dict())))
    np.testing.assert_array_equal(
        again.sf(5.0, df.head(3)), model.sf(5.0, df.head(3))
    )


@pytest.mark.parametrize("saved", [False, True])
def test_issue_2446_a_recode_fitted_as_categories_stays_so(saved):
    # As an earlier version fitted it on pandas 2, here from ``object``. The
    # number was written into the column of every level.
    df = _spelt_frame()
    own = df.assign(dose=df["dose"].astype(object))
    model = WeibullPH.fit_from_df(own, formula=f"load + {_RECODE}", **_LIVES)
    assert len(model.params) == 5
    if saved:
        model = surpyval.from_dict(json.loads(json.dumps(model.to_dict())))
    np.testing.assert_array_equal(
        model.sf(5.0, df.head(3)), model.sf(5.0, own.head(3))
    )
    with pytest.raises(ValueError, match="level"):
        model.sf(
            5.0, df.head(3).assign(dose=pd.Series(["8"] * 3, dtype="string"))
        )


def test_issue_2446_words_recoded_where_a_number_says_so_stay_categories():
    # (the number, ``load``, was taken for what the term gives)
    recode = "site.case_when([((site == 'a') & (load > 1.5), 'b')])"
    df = _spelt_frame().assign(site=["a", "b", "c"] * 20)
    df["site"] = df["site"].astype(object)
    model = WeibullPH.fit_from_df(df, formula=recode, **_LIVES)
    rows = df.head(6)
    np.testing.assert_array_equal(
        model.sf(5.0, rows.assign(site=rows["site"].astype("string"))),
        model.sf(5.0, rows),
    )


def test_issue_2446_a_recode_of_words_says_how_to_enter_it():
    df = _spelt_frame().assign(
        site=pd.Series(["a", "b", "c"] * 20, dtype="string")
    )
    recode = "site.case_when([(site == 'c', 'b')])"
    with pytest.raises(ValueError, match="'site' \\(it has 'a'\\)") as said:
        design_matrix_from_df(df, None, recode)
    assert f"as C({recode})." in str(said.value)
    Z, _, _ = design_matrix_from_df(df, None, f"C({recode})")
    np.testing.assert_array_equal(Z[:3, 0], [0, 1, 1])


def test_issue_2446_text_made_of_numbers_too_is_refused():
    with pytest.raises(ValueError, match="'dose' \\(it has") as said:
        design_matrix_from_df(_spelt_frame(), None, "dose.map(str)")
    assert "cannot be told" in str(said.value)


def test_issue_2446_the_users_frame_is_left_as_it_is():
    df = _spelt_frame()
    before = df.copy()
    design_matrix_from_df(df, None, _RECODE)
    assert type(df) is pd.DataFrame and type(df["dose"]) is pd.Series
    pd.testing.assert_frame_equal(df, before)
