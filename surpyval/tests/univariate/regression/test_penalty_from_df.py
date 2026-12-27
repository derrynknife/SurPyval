"""``fit_from_df`` takes the penalty of its ``fit``: the same model as
``fit`` given the same columns, and groups by column name or by the terms
of a formula."""

import numpy as np
import pandas as pd
import pytest

import surpyval as sp
from surpyval import CoxPH, penalty_path

SITES = ["site_b", "site_c"]
LASSO = {"penalizer": 0.05, "l1_ratio": 0.5}


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(7)
    n = 160
    age, dose = rng.normal(size=(2, n))
    site = rng.choice(list("abc"), size=n)
    life = 10 * np.exp(0.5 * age - 0.6 * (site == "c")) * rng.weibull(1.5, n)
    end = rng.uniform(5, 25, n)
    return pd.DataFrame(
        {
            "t": np.minimum(life, end),
            "c": (life > end).astype(int),
            "age": age,
            "dose": dose,
            "site": site,
            "site_b": (site == "b").astype(float),
            "site_c": (site == "c").astype(float),
            "cause": np.where(life > end, None, rng.choice(["x", "y"], n)),
            "group": np.arange(n) % 20,
            "weight": 1.0 + np.arange(n) % 3,
            "entry": np.minimum(life, end) * rng.uniform(0, 0.4, n),
        }
    )


COLUMNS = ["age", "dose", *SITES]


def _coefs(model):
    return np.asarray(model._penalised_coefficients()[1], dtype=float)


# {name: (fitter, extra columns of fit_from_df, the same for fit)}
FITS = {
    "CoxPH": (CoxPH, {}, []),
    "CoxPH options": (
        CoxPH,
        {
            "w_col": "weight",
            "tl_col": "entry",
            "tie_method": "breslow",
        },
        ["w", "tl"],
    ),
    "CoxPH strata": (CoxPH, {"strata_col": "group"}, ["strata"]),
    "WeibullPH": (sp.WeibullPH, {}, []),
    "WeibullPH weights": (sp.WeibullPH, {"w_col": "weight"}, ["w"]),
    "WeibullAFT": (sp.WeibullAFT, {}, []),
    "WeibullPO": (sp.WeibullPO, {}, []),
    "RoystonParmarPH": (sp.RoystonParmarPH, {}, []),
    "WeibullDistributional": (sp.WeibullDistributional, {}, []),
    "AdditiveHazards": (sp.AdditiveHazards, {}, []),
    "ProportionalOdds": (sp.ProportionalOdds, {}, []),
    "WeibullFrailty": (sp.WeibullFrailty, {"group_col": "group"}, ["groups"]),
    "CompetingRisksProportionalHazards": (
        sp.CompetingRisksProportionalHazards,
        {"e_col": "cause"},
        ["e"],
    ),
    "FineGray": (
        sp.FineGray,
        {"e_col": "cause", "event": "x"},
        ["e"],
    ),
}


@pytest.mark.parametrize("name", FITS)
def test_the_fit_is_that_of_fit(df, name):
    fitter, options, arguments = FITS[name]
    columns = [v for k, v in options.items() if k.endswith("_col")]
    direct = {
        a: df[v].to_numpy() for a, v in zip(arguments, columns, strict=True)
    }
    direct.update({k: v for k, v in options.items() if not k.endswith("_col")})
    ours = fitter.fit_from_df(
        df, x_col="t", Z_cols=COLUMNS, c_col="c", **options, **LASSO
    )
    theirs = fitter.fit(
        df["t"].to_numpy(),
        df[COLUMNS],
        c=df["c"].to_numpy(),
        **direct,
        **LASSO,
    )
    np.testing.assert_array_equal(_coefs(ours), _coefs(theirs))
    assert ours.penalty.l1_ratio == 0.5
    assert ours.feature_names == COLUMNS


GROUPED = [CoxPH, sp.WeibullPH, sp.WeibullAFT, sp.WeibullPO]
GROUPED += [sp.RoystonParmarPH]


@pytest.mark.parametrize("fitter", GROUPED, ids=repr)
def test_groups_by_name_and_by_term(fitter, df):
    kw = {"x_col": "t", "c_col": "c", "penalizer": 0.03}
    by_hand = fitter.fit(
        df["t"].to_numpy(),
        df[COLUMNS].to_numpy(),
        c=df["c"].to_numpy(),
        penalizer=0.03,
        penalty_groups=[0, 1, 2, 2],
    )
    named = fitter.fit_from_df(
        df, Z_cols=COLUMNS, penalty_groups={"site": SITES}, **kw
    )
    np.testing.assert_array_equal(_coefs(named), _coefs(by_hand))
    # (the formula's columns are the same numbers in the same order)
    for groups in ("terms", {}, {"where": ["site"]}, {"where": "site"}):
        terms = fitter.fit_from_df(
            df, formula="age + dose + site", penalty_groups=groups, **kw
        )
        np.testing.assert_array_equal(_coefs(terms), _coefs(by_hand))
        labels = terms.penalty.groups
        assert labels[:2] == (None, None) and labels[2] == labels[3]
        assert labels[2] is not None


def test_a_group_of_several_terms(df):
    model = CoxPH.fit_from_df(
        df,
        x_col="t",
        c_col="c",
        formula="age + dose + C(site)",
        penalizer=0.03,
        penalty_groups={"both": ["age", "C(site)"]},
    )
    a, d, b, c = model.penalty.groups
    assert a == b == c == "both" and d is None


def test_the_other_columns_of_a_term_stay_together(df):
    # a column named takes it out of its term's group, and only it
    model = CoxPH.fit_from_df(
        df,
        x_col="t",
        c_col="c",
        formula="age + dose + age:site + site",
        penalizer=0.03,
        penalty_groups={"mine": ["age", "dose"]},
    )
    names = model.feature_names
    labels = dict(zip(names, model.penalty.groups, strict=True))
    assert labels["age"] == labels["dose"]
    assert labels["site[T.b]"] == labels["site[T.c]"]
    crossed = [v for k, v in labels.items() if ":" in k]
    assert len(crossed) == 2 and len(set(crossed)) == 1
    assert len(set(labels.values())) == 3


def test_a_ridge_part_beside_the_groups(df):
    kw = {"penalizer": 0.05, "l1_ratio": 0.5}
    ours = CoxPH.fit_from_df(
        df,
        x_col="t",
        c_col="c",
        formula="age + dose + site",
        penalty_groups="terms",
        **kw,
    )
    theirs = CoxPH.fit(
        df["t"], df[COLUMNS], c=df["c"], penalty_groups={"s": SITES}, **kw
    )
    np.testing.assert_array_equal(_coefs(ours), _coefs(theirs))
    assert ours.penalty.l1_ratio == 0.5


def test_the_adaptive_path_of_a_formula(df):
    kw = {"x_col": "t", "c_col": "c", "formula": "age + dose + site"}
    direct = penalty_path(
        CoxPH.fit,
        df["t"],
        df[COLUMNS],
        c=df["c"],
        penalty_groups={"s": SITES},
        adaptive=True,
        n_penalties=5,
    )
    start = CoxPH.fit_from_df(df, penalizer=0, penalty_groups="terms", **kw)
    for adaptive in (True, start):
        path = penalty_path(
            CoxPH.fit_from_df,
            df,
            penalty_groups="terms",
            adaptive=adaptive,
            n_penalties=5,
            **kw,
        )
        np.testing.assert_array_equal(path.coefficients, direct.coefficients)


def test_a_path(df):
    kw = {"x_col": "t", "c_col": "c"}
    grouped = penalty_path(
        CoxPH.fit_from_df,
        df,
        formula="age + dose + site",
        penalty_groups="terms",
        n_penalties=6,
        **kw,
    )
    direct = penalty_path(
        CoxPH.fit,
        df["t"],
        df[COLUMNS],
        c=df["c"],
        penalty_groups=[0, 1, 2, 2],
        n_penalties=6,
    )
    np.testing.assert_array_equal(grouped.coefficients, direct.coefficients)
    adaptive = penalty_path(
        CoxPH.fit_from_df,
        df,
        Z_cols=COLUMNS,
        l1_ratio=1,
        adaptive=True,
        n_penalties=6,
        **kw,
    )
    direct = penalty_path(
        CoxPH.fit,
        df["t"],
        df[COLUMNS],
        c=df["c"],
        l1_ratio=1,
        adaptive=True,
        n_penalties=6,
    )
    np.testing.assert_array_equal(adaptive.coefficients, direct.coefficients)


@pytest.mark.parametrize(
    "fitter", [CoxPH, sp.WeibullPH, sp.WeibullAFT], ids=repr
)
def test_time_varying_rows_take_the_penalty(fitter, df):
    half = df["t"] / 2
    rows = pd.concat(
        [
            df.assign(id=df.index, a=0.0, b=half, c=1),
            df.assign(id=df.index, a=half, b=df["t"]),
        ]
    )
    line = pd.concat(
        [
            df.assign(id=df.index, x=0.0, c=1),
            df.assign(id=df.index, x=half, c=1),
            df.assign(id=df.index, x=df["t"]),
        ]
    )
    kw = {"penalizer": 0.03, "formula": "age + dose + site"}
    model = fitter.fit_tvc_from_df(
        rows, "id", "a", "b", "c", penalty_groups="terms", **kw
    )
    direct = fitter.fit_tvc(
        *(rows[k].to_numpy() for k in ("id", "a", "b", "c")),
        rows[COLUMNS].to_numpy(),
        penalizer=0.03,
        penalty_groups=[0, 1, 2, 2],
    )
    np.testing.assert_array_equal(_coefs(model), _coefs(direct))
    timeline = fitter.fit_tvc_timeline_from_df(
        line, "id", "x", None, "c", penalty_groups="terms", **kw
    )
    # (its rows come in another order, and are summed in it)
    np.testing.assert_allclose(_coefs(timeline), _coefs(direct), atol=1e-7)


def test_a_default_penalty_changes_nothing(df):
    kw = {"x_col": "t", "Z_cols": COLUMNS, "c_col": "c"}
    plain = CoxPH.fit_from_df(df, **kw)
    same = CoxPH.fit_from_df(
        df,
        penalizer=None,
        l1_ratio=0,
        standardise=True,
        penalty_groups=None,
        **kw,
    )
    np.testing.assert_array_equal(plain.params, same.params)
    # and a penalised fit leaves nothing behind for the next
    CoxPH.fit_from_df(df, penalizer=0.1, **kw)
    assert getattr(CoxPH.fit_from_df(df, **kw), "penalty", None) is None


def test_it_refuses_what_fit_refuses(df):
    kw = {"x_col": "t", "Z_cols": COLUMNS, "c_col": "c"}
    groups = {"site": SITES}
    with pytest.raises(ValueError, match="needs a penalizer"):
        CoxPH.fit_from_df(df, penalty_groups=groups, **kw)
    with pytest.raises(ValueError, match="needs a penalizer"):
        CoxPH.fit_from_df(df, l1_ratio=1, **kw)
    with pytest.raises(ValueError, match="no effect with l1_ratio=0"):
        CoxPH.fit_from_df(
            df, penalty_groups=groups, penalizer=0.1, l1_ratio=0, **kw
        )
    with pytest.raises(ValueError, match="needs? .*formula|this fit has none"):
        CoxPH.fit_from_df(df, penalty_groups="terms", penalizer=0.1, **kw)
    with pytest.raises(ValueError, match="nor a term of the formula"):
        CoxPH.fit_from_df(
            df,
            x_col="t",
            formula="age + site",
            penalizer=0.1,
            penalty_groups={"g": ["sites"]},
        )
    for other, options in (
        (sp.AdditiveHazards, {}),
        (sp.WeibullFrailty, {"group_col": "group"}),
        (sp.WeibullDistributional, {}),
    ):
        with pytest.raises(ValueError, match="does not take penalty_groups"):
            other.fit_from_df(
                df, penalizer=0.1, penalty_groups=groups, **options, **kw
            )
    with pytest.raises(ValueError, match="no penalised fit of this model"):
        sp.WeibullAH.fit_from_df(df, penalizer=0.1, **kw)
