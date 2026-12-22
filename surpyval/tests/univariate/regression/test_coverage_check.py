"""``ParametricRegressionModel.coverage_check``: the coverage of a
parametric regression's bound, by simulation from the fit with the
data's covariates held at their rows (DECISIONS.md, 19 Dec 2026).

The known answer: an exponential AFT model of two groups of ten,
complete data. The Wald interval on the coefficient is ``b_hat +/- z
sqrt(1/n0 + 1/n1)``, and ``exp(b_hat - b)`` is the ratio of the groups'
mean lifetimes over their true ratio, an ``F(2 n1, 2 n0)`` variable, so
the interval's coverage is exactly ``F.cdf(e^h) - F.cdf(e^-h)``, ``h = z
sqrt(1/n0 + 1/n1)``: 0.94339 at 95%, whatever the parameters. The seed
and replicate count were fixed before the first run.
"""

import copy
import math
import pickle
import warnings

import numpy as np
import pytest
from scipy import stats

import surpyval as surv
from surpyval.univariate.parametric import _coverage_check as engine
from surpyval.univariate.regression import _coverage_check
from surpyval.utils._coverage import rate_se

#: Fixed before the first run (19 December 2026).
SEED = 20261220

TWO_GROUPS = np.repeat([[0.0], [1.0]], 10, axis=0)


@pytest.fixture(scope="module")
def aft():
    x = surv.Exponential.random(20, 0.1, random_state=3)
    return surv.ExponentialAFT.fit(
        x * np.exp(0.7 * TWO_GROUPS[:, 0]), Z=TWO_GROUPS
    )


def exact_wald_coverage(n0, n1, level=0.95):
    h = stats.norm.ppf(0.5 + level / 2) * np.sqrt(1 / n0 + 1 / n1)
    F = stats.f(2 * n1, 2 * n0)
    return float(F.cdf(np.exp(h)) - F.cdf(np.exp(-h)))


def test_the_wald_coefficient_interval_has_its_exact_coverage(
    aft, monkeypatch
):
    exact = exact_wald_coverage(10, 10)
    assert round(exact, 5) == 0.94339
    n_sim = 1000
    # Every warning is an error, but the notice of a long run is off: it
    # is read from the clock, so with it on, the result would depend on
    # the machine's speed (#1943).
    monkeypatch.setattr(engine, "LONG_RUN", math.inf)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check = aft.coverage_check(
            "coef_0", on="param", n_sim=n_sim, random_state=SEED
        )
    se = rate_se(exact, n_sim)
    print(f"coefficient coverage {check.coverage[0]:.4f} (exact {exact})")
    assert check.design == "complete" and check.n == 20
    assert check.failed == 0 and check.bound_failed == 0
    assert abs(check.coverage[0] - exact) <= 3 * se


def test_functions_quantiles_and_the_mean_at_a_covariate_row(aft):
    row = [[1.0]]
    check = aft.coverage_check([5.0, 10.0], Z=row, n_sim=20, random_state=1)
    assert np.allclose(check.truth, aft.sf([5.0, 10.0], row))
    q = aft.coverage_check(
        [0.1, 0.5], Z=row, on="quantile", n_sim=20, random_state=1
    )
    assert np.allclose(q.truth, aft.qf([0.1, 0.5], row))
    mean = aft.coverage_check(Z=row, on="mean", n_sim=20, random_state=1)
    assert np.allclose(mean.truth, aft.mean(row))
    lower = aft.coverage_check(
        [5.0], Z=row, bound="lower", n_sim=20, random_state=1
    )
    assert lower.below.tolist() == [0]


def test_the_covariates_are_held_at_their_rows():
    # counts: the rows' units each keep their covariates
    model = surv.WeibullPH.fit(
        [3.0, 5.0, 8.0, 12.0, 4.0, 9.0],
        Z=[[0.0], [0.0], [1.0], [1.0], [1.0], [0.0]],
        n=[2, 1, 3, 1, 1, 2],
    )
    design = engine._design(model, None)
    assert design.name == "complete" and design.n == 10
    x, c, n, Z = _coverage_check.simulate(
        model, design, np.random.default_rng(0)
    )
    rows = np.repeat(
        np.asarray(model.data.Z, dtype=float), model.data.n, axis=0
    )
    assert Z.shape == (10, 1) and np.array_equal(Z, rows)
    assert x.size == 10 and not c.any() and n.tolist() == [1.0] * 10


def test_censoring_designs_with_covariates():
    Z = [[0.0], [1.0]] * 5
    # type I at 30
    model = surv.WeibullAFT.fit(
        [4, 7, 9, 12, 15, 21, 25, 30, 30, 30],
        Z=Z,
        c=[0] * 7 + [1] * 3,
    )
    design = engine._design(model, None)
    assert (design.name, design.censor_time) == ("type1", 30.0)
    x, c, _n, _Z = _coverage_check.simulate(
        model, design, np.random.default_rng(1)
    )
    assert (x <= 30).all() and (x[c == 1] == 30).all()
    # type II: the 7 first failures, the rest censored at the 7th
    with pytest.warns(UserWarning, match="ambiguous"):
        model2 = surv.WeibullAFT.fit(
            [4, 7, 9, 12, 15, 21, 25, 25, 25, 25],
            Z=Z,
            c=[0] * 7 + [1] * 3,
        )
        design2 = engine._design(model2, None)
    assert (design2.name, design2.failures) == ("type2", 7)
    x2, c2, _n, _Z = _coverage_check.simulate(
        model2, design2, np.random.default_rng(2)
    )
    assert (c2 == 0).sum() == 7
    assert (x2[c2 == 1] == x2[c2 == 0].max()).all()
    # random censoring: the result says what it assumes
    model3 = surv.WeibullAFT.fit(
        [4, 7, 9, 12, 15, 21, 25, 28, 31, 40],
        Z=Z,
        c=[0, 1, 0, 0, 1, 0, 1, 0, 0, 0],
    )
    check = model3.coverage_check([10.0], Z=[[0.0]], n_sim=10, random_state=1)
    assert check.design == "random"
    assert "independent of the covariates" in check.note
    assert "independent of the covariates" in repr(check)
    assert (
        model.coverage_check([10.0], Z=[[0.0]], n_sim=5, random_state=1).note
        is None
    )


def test_one_censoring_time_per_unit_is_in_the_order_given():
    """The fit sorts its rows by time; the times given are matched to the
    rows they were given with."""
    x = np.array([9.0, 2.0, 7.0, 4.0, 12.0, 5.0])
    Z = [[0.0], [1.0], [0.0], [1.0], [0.0], [1.0]]
    model = surv.WeibullAFT.fit(x, Z=Z)
    given = np.array([90.0, 20.0, 70.0, 40.0, 120.0, 50.0])
    design = engine._design(model, given)
    assert design.name == "fixed"
    # each fitted row's censoring time is ten times its own time
    assert np.allclose(design.times, 10 * np.asarray(model.data.x))
    # with counts there is no order to give them in
    counted = surv.WeibullAFT.fit(x, Z=Z, n=[2, 1, 1, 1, 1, 1])
    with pytest.raises(ValueError, match="one row a unit"):
        engine._design(counted, np.full(7, 50.0))


def test_refits_keep_fixed_parameters_and_a_fixed_one_is_refused():
    rng = np.random.default_rng(4)
    Z = rng.binomial(1, 0.5, 30).reshape(-1, 1).astype(float)
    x = surv.Weibull.random(30, 10, 2, random_state=5) * np.exp(0.4 * Z[:, 0])
    model = surv.WeibullAFT.fit(x, Z=Z, fixed={"beta": 2.0})
    design = engine._design(model, None)
    sample = _coverage_check.simulate(model, design, np.random.default_rng(6))
    refit = _coverage_check.refit(model, sample)
    names = list(refit.parameter_names)
    assert refit.params[names.index("beta")] == 2.0
    with pytest.raises(ValueError, match="'beta' is fixed"):
        model.coverage_check("beta", on="param", n_sim=5)


def _with(model, **attributes):
    out = copy.copy(model)
    for name, value in attributes.items():
        setattr(out, name, value)
    return out


@pytest.mark.parametrize(
    "change, words",
    [
        (lambda m: _with(m, is_tvc=True), "fit_tvc"),
        (lambda m: _with(m, weighted=True), "bootstrap"),
        (lambda m: _with(m, penalty=object()), "Refit without the penalty"),
        (lambda m: _with(m, data=None), "Fit it to the data"),
        (lambda m: _with(m, lfp_p=0.9), "limited-failure"),
    ],
)
def test_a_design_it_cannot_reproduce_is_refused(aft, change, words):
    model = change(aft)
    reason = engine.refusal(model)
    assert reason is not None and words in reason
    with pytest.raises(ValueError, match=words):
        model.coverage_check("coef_0", on="param", n_sim=5)


def test_other_families_and_kinds_are_refused():
    Z = [[0.0], [1.0]] * 6
    x = [3.0, 5.0, 8.0, 12.0, 4.0, 9.0, 6.0, 11.0, 2.0, 7.0, 10.0, 13.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        po = surv.WeibullPO.fit(x, Z=Z)
    with pytest.raises(ValueError, match="Proportional Odds regression"):
        po.coverage_check([5.0], Z=[[0.0]], n_sim=5)
    from surpyval.univariate.regression.parametric_regression_model import (
        ParametricRegressionModel,
    )

    class Cure(ParametricRegressionModel):
        pass

    ph = surv.WeibullPH.fit(x, Z=Z)
    cure = copy.copy(ph)
    cure.__class__ = Cure
    with pytest.raises(ValueError, match="mixture-cure"):
        cure.coverage_check([5.0], Z=[[0.0]], n_sim=5)
    # truncated and interval-censored data
    truncated = surv.WeibullPH.fit(x, Z=Z, tl=np.full(12, 1.0))
    with pytest.raises(ValueError, match="truncated"):
        truncated.coverage_check([5.0], Z=[[0.0]], n_sim=5)
    xi = [[a, a + 2.0] for a in x]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        interval = surv.WeibullPH.fit(xi, Z=Z, c=[2] * 12)
    with pytest.raises(ValueError, match="interval-censored"):
        interval.coverage_check([5.0], Z=[[0.0]], n_sim=5)


@pytest.mark.parametrize(
    "kwargs, words",
    [
        ({"x": [5.0]}, "Z: give the covariate row"),
        ({"x": [5.0], "Z": [[0.0], [1.0]]}, "one covariate row"),
        ({"x": [5.0], "Z": [[0.0, 1.0]]}, "Z"),
        ({"x": "coef_0", "on": "param", "Z": [[0.0]]}, "takes no covariate"),
        ({"x": "shape", "on": "param"}, "unknown parameter"),
        ({"x": [5.0], "on": "mean", "Z": [[0.0]]}, "takes no x"),
        (
            {"x": [5.0], "Z": [[0.0]], "bound_options": {"cluster": [1]}},
            "bound_options: cluster cannot be passed on",
        ),
        (
            {"x": [5.0], "Z": [[0.0]], "bound_options": {"Z": [[1.0]]}},
            "bound_options: Z is what the check bounds",
        ),
    ],
)
def test_an_argument_it_does_not_take_is_refused(aft, kwargs, words):
    with pytest.raises(ValueError, match=words):
        aft.coverage_check(n_sim=5, **kwargs)


def test_a_bound_option_is_passed_on(aft):
    check = aft.coverage_check(
        [5.0],
        Z=[[1.0]],
        n_sim=5,
        random_state=1,
        bound_options={"robust": True},
    )
    assert check.n_sim == 5 and check.failed == 0


# -- review of #1915 (19 Dec 2026) --------------------------------------------

#: Fixed before the first run of the tests below (19 December 2026).
SEED_REVIEW = 20261221


@pytest.fixture(scope="module")
def frame():
    import pandas as pd

    rng = np.random.default_rng(8)
    df = pd.DataFrame(
        {"grp": rng.choice(["a", "b", "c"], 40), "load": rng.normal(2, 1, 40)}
    )
    effect = df.grp.map({"a": 0.0, "b": 0.5, "c": -0.4}).to_numpy()
    df["t"] = surv.Weibull.random(40, 10, 1.5, random_state=9) * np.exp(
        effect + 0.3 * df.load.to_numpy()
    )
    df["c"] = 0
    return df


def test_named_covariates_from_a_data_frame(frame):
    """Z_cols: a coefficient by its column name, and one fixed by it; the
    refits are fitted to the numeric matrix, whose coefficients are named
    by position."""
    import pandas as pd

    model = surv.WeibullAFT.fit_from_df(
        frame, x_col="t", Z_cols=["load"], c_col="c"
    )
    check = model.coverage_check(
        "load", on="param", n_sim=10, random_state=SEED_REVIEW
    )
    assert check.failed == 0 and check.bound_failed == 0
    sf = model.coverage_check(
        [10.0],
        Z=pd.DataFrame({"load": [3.0]}),
        n_sim=10,
        random_state=SEED_REVIEW,
    )
    assert sf.failed == 0 and sf.bound_failed == 0
    series = model.coverage_check(
        [10.0], Z=pd.Series({"load": 3.0}), n_sim=10, random_state=SEED_REVIEW
    )
    assert series.covered.tolist() == sf.covered.tolist()
    fixed = surv.WeibullAFT.fit_from_df(
        frame, x_col="t", Z_cols=["load"], c_col="c", fixed={"load": 0.3}
    )
    sample = _coverage_check.simulate(
        fixed, engine._design(fixed, None), np.random.default_rng(1)
    )
    refit = _coverage_check.refit(fixed, sample)
    assert refit.params[list(refit.parameter_names).index("coef_0")] == 0.3
    for kwargs in (
        {"x": "alpha", "on": "param"},
        {"x": [10.0], "Z": [[3.0]]},
    ):
        check = fixed.coverage_check(n_sim=10, random_state=1, **kwargs)
        assert check.failed == 0 and check.bound_failed == 0
    with pytest.raises(ValueError, match="'load' is fixed"):
        fixed.coverage_check("load", on="param", n_sim=5)


def test_named_covariates_from_a_formula(frame):
    import pandas as pd

    model = surv.WeibullAFT.fit_from_df(
        frame, x_col="t", formula="C(grp) + load", c_col="c"
    )
    for name in ("C(grp)[T.b]", "load"):
        check = model.coverage_check(
            name, on="param", n_sim=10, random_state=SEED_REVIEW
        )
        assert check.failed == 0 and check.bound_failed == 0
        names = list(model.parameter_names)
        assert check.truth[0] == model.params[names.index(name)]
    row = pd.DataFrame({"grp": ["b"], "load": [3.0]})
    sf = model.coverage_check([10.0], Z=row, n_sim=10, random_state=1)
    assert sf.failed == 0 and sf.bound_failed == 0
    assert np.allclose(sf.truth, model.sf([10.0], row))


def _two_covariates(center=False, seed=5):
    rng = np.random.default_rng(seed)
    g = rng.binomial(1, 0.5, 30).astype(float)
    a = rng.normal(50, 5, 30)
    x = surv.Weibull.random(30, 10, 1.5, random_state=seed + 1) * np.exp(
        -(0.5 * g + 0.05 * (a - 50)) / 1.5
    )
    return surv.WeibullPH.fit(x, Z=np.c_[g, a], center=center)


@pytest.mark.parametrize("center", [False, True])
def test_each_bound_is_the_refits_at_the_row_asked(center):
    """A few replicates replayed by hand on the check's own seeds: each
    refit's ``cb`` and ``quantile_cb`` at the off-centre row asked give
    the check's counts exactly."""
    from surpyval.utils._coverage import coverage_counts
    from surpyval.utils.rng import as_generator

    model = _two_covariates(center)
    row = np.array([[1.0, 62.0]])
    n_sim = 30
    sf = model.coverage_check(
        [3.0], Z=row, n_sim=n_sim, random_state=SEED_REVIEW
    )
    q = model.coverage_check(
        0.3, Z=row, on="quantile", n_sim=n_sim, random_state=SEED_REVIEW
    )
    assert np.array_equal(sf.Z, row) and np.array_equal(q.Z, row)
    plan = engine._design(model, None)
    root = np.random.SeedSequence(
        as_generator(SEED_REVIEW).integers(2**63 - 1, size=4)
    )
    sf_ends, q_ends = [], []
    for seed in root.spawn(n_sim):
        g = np.random.default_rng(seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            refit = _coverage_check.refit(
                model, _coverage_check.simulate(model, plan, g)
            )
            sf_ends.append(np.ravel(refit.cb([3.0], row, on="sf")))
            q_ends.append(np.ravel(refit.quantile_cb([0.3], row)))
    for check, ends in ((sf, sf_ends), (q, q_ends)):
        ends = np.array(ends)
        hand = coverage_counts(ends[:, 0], ends[:, 1], check.truth)
        assert hand.hits.tolist() == check.covered.tolist()
        assert hand.below.tolist() == check.below.tolist()
        assert hand.above.tolist() == check.above.tolist()


def test_a_centred_fits_baseline_parameter_keeps_its_coverage():
    """With ``center=True`` the baseline is at the covariates' means, and
    the refits must be centred as the fit was: the Wald bound on
    ``alpha`` then covers about 91.5% for this design (30 units, two
    covariates; an independent review measured 0.918 and 0.911 at 2000
    replicates, the usual small-sample shortfall of a Wald bound), which
    is inside the test's margin, 4 Monte Carlo standard errors at the
    nominal 95% (fixed beforehand); a refit at the origin drops it to
    about 0.5."""
    model = _two_covariates(center=True)
    n_sim = 100
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check = model.coverage_check(
            "alpha", on="param", n_sim=n_sim, random_state=SEED_REVIEW + 1
        )
    print(f"centred alpha coverage {check.coverage[0]:.3f}")
    assert check.failed == 0 and check.bound_failed == 0
    assert abs(check.coverage[0] - 0.95) <= 4 * rate_se(0.95, n_sim)


def test_the_covariate_row_in_the_forms_the_bound_takes(aft):
    import pandas as pd

    expected = aft.coverage_check(
        [5.0], Z=[[1.0]], n_sim=5, random_state=1
    ).covered
    for form in (1.0, [1.0], np.array([1.0]), pd.Series({"coef_0": 1.0})):
        check = aft.coverage_check([5.0], Z=form, n_sim=5, random_state=1)
        assert check.covered.tolist() == expected.tolist(), form
        assert check.Z.tolist() == [[1.0]]
    two = _two_covariates()
    check = two.coverage_check([3.0], Z=[1.0, 55.0], n_sim=5, random_state=1)
    assert check.Z.tolist() == [[1.0, 55.0]]
    with pytest.raises(ValueError, match="1-D row of its 2 values") as e:
        two.coverage_check([3.0], Z=[[1.0, 55.0], [0.0, 45.0]], n_sim=5)
    assert "got 2 rows" in str(e.value)
    text = repr(check)
    assert "Covariate row    : coef_0=1, coef_1=55" in text
    assert "and the observed covariates" in text


def test_a_custom_baseline_is_refused():
    D = surv.CustomDistribution(
        "MyWeib",
        lambda x, a, b: (x / a) ** b,
        ["a", "b"],
        ((0, None), (0, None)),
        (0, np.inf),
    )
    x = surv.Weibull.random(20, 10, 1.5, random_state=9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surv.PH(D).fit(x, TWO_GROUPS)
    with pytest.raises(ValueError, match="custom baseline") as e:
        model.coverage_check([5.0], Z=[[0.0]], n_sim=5)
    assert "bootstrap" in str(e.value)


def test_royston_parmar_knots_are_placed_again_or_kept_as_given():
    from surpyval.univariate.regression.royston_parmar_regression import (
        regression_knots,
    )

    rng = np.random.default_rng(8)
    Z = np.c_[rng.normal(0, 1, 40)]
    x = surv.Weibull.random(40, 10, 1.5, random_state=9) * np.exp(
        0.3 * Z[:, 0]
    )
    model = surv.RoystonParmarPH.fit(x, Z)
    design = engine._design(model, None)
    sample = _coverage_check.simulate(model, design, np.random.default_rng(2))
    refit = _coverage_check.refit(model, sample)
    knots = regression_knots(
        sample[0], sample[3], sample[1], sample[2], None, 3
    )
    assert np.allclose(refit.distribution.knots, knots)
    assert not np.allclose(refit.distribution.knots, model.distribution.knots)
    check = model.coverage_check([8.0], Z=0.5, n_sim=5, random_state=1)
    assert "knots placed again" in check.note
    given = surv.RoystonParmarRegression(
        knots=model.distribution.knots + np.array([0.0, 0.1, 0.0, 0.0])
    ).fit(x, Z)
    refit = _coverage_check.refit(given, sample)
    assert np.allclose(refit.distribution.knots, given.distribution.knots)
    check = given.coverage_check([8.0], Z=0.5, n_sim=5, random_state=1)
    assert "knots held at the fit's" in check.note


def test_per_unit_times_after_a_dropped_row_say_so():
    x = [3.0, 5.0, 8.0, 12.0, 4.0, 9.0]
    Z = [[0.0], [np.nan], [1.0], [1.0], [1.0], [0.0]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surv.WeibullAFT.fit(x, Z=Z)
    with pytest.raises(ValueError, match="1 of its 6 rows were dropped"):
        engine._design(model, np.full(5, 50.0))


def test_the_family_named_with_its_article():
    x = [3.0, 5.0, 8.0, 12.0, 4.0, 9.0, 6.0, 11.0, 2.0, 7.0, 10.0, 13.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ah = surv.WeibullAH.fit(x, Z=[[0.0], [1.0]] * 6)
    assert "simulate an Additive Hazard regression" in engine.refusal(ah)


# -- second review of #1915 (19 Dec 2026) -------------------------------------


@pytest.fixture(scope="module")
def two_named():
    """Two named covariates, given to the fit in an order different from
    the frame's columns, the second one fixed."""
    import pandas as pd

    rng = np.random.default_rng(11)
    df = pd.DataFrame(
        {"load": rng.normal(2, 1, 40), "temp": rng.normal(45, 5, 40)}
    )
    df["t"] = surv.Weibull.random(40, 10, 1.5, random_state=12) * np.exp(
        0.3 * df.load.to_numpy() - 0.02 * (df.temp.to_numpy() - 45)
    )
    df["c"] = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surv.WeibullAFT.fit_from_df(
            df,
            x_col="t",
            Z_cols=["temp", "load"],
            c_col="c",
            fixed={"load": 0.3},
        )
    return model


def test_a_fixed_named_coefficient_is_the_refits_same_one(two_named):
    model = two_named
    assert list(model.parameter_names)[-2:] == ["temp", "load"]
    sample = _coverage_check.simulate(
        model, engine._design(model, None), np.random.default_rng(3)
    )
    refit = _coverage_check.refit(model, sample)
    names = list(refit.parameter_names)
    # load is the second covariate: coef_1, held at 0.3; temp is free
    assert refit.params[names.index("coef_1")] == 0.3
    assert refit.params[names.index("coef_0")] != 0.3


def test_a_named_row_is_read_by_name_whatever_its_order(two_named):
    import pandas as pd

    model = two_named
    frame_row = pd.DataFrame({"temp": [47.0], "load": [3.5]})
    expected = model.sf([5.0, 10.0], frame_row)
    for row in (
        pd.Series({"load": 3.5, "temp": 47.0}),
        {"load": 3.5, "temp": 47.0},
        pd.DataFrame({"load": [3.5], "temp": [47.0]}),
    ):
        check = model.coverage_check(
            [5.0, 10.0], Z=row, n_sim=5, random_state=1
        )
        assert check.Z.tolist() == [[47.0, 3.5]], row
        assert np.allclose(check.truth, expected), row
    assert "temp=47, load=3.5" in repr(check)


def test_a_mixed_series_on_a_categorical_formula_leaves_the_model_working():
    import pandas as pd

    rng = np.random.default_rng(3)
    df = pd.DataFrame(
        {
            "grp": rng.choice(["a", "b", "c"], 40),
            "load": rng.normal(2, 1, 40),
            "temp": rng.normal(40, 5, 40),
        }
    )
    df["t"] = surv.Weibull.random(40, 10, 1.5, random_state=4) * np.exp(
        0.3 * df.load.to_numpy()
    )
    df["c"] = 0
    model = surv.WeibullAFT.fit_from_df(
        df, x_col="t", formula="C(grp) + load + temp", c_col="c"
    )
    as_dict = {"temp": 35.0, "load": 1.0, "grp": "c"}
    expected = model.sf([5.0], pd.DataFrame([as_dict]))
    check = model.coverage_check(
        [5.0], Z=pd.Series(as_dict), n_sim=5, random_state=1
    )
    assert np.allclose(check.truth, expected)
    # the model's own predictions are unchanged afterwards
    assert np.allclose(model.sf([5.0], as_dict), expected)
    assert np.allclose(model.sf([5.0], pd.DataFrame([as_dict])), expected)
    with pytest.raises(
        ValueError, match=r"Z: the row has no \['grp', 'temp'\]"
    ):
        model.coverage_check([5.0], Z={"load": 1.0}, n_sim=5)
    assert np.allclose(model.sf([5.0], as_dict), expected)


def test_a_named_row_it_cannot_read_is_refused_naming_z(frame, aft):
    import pandas as pd

    model = surv.WeibullAFT.fit_from_df(
        frame, x_col="t", Z_cols=["load"], c_col="c"
    )
    # a dict on a one-covariate named fit is taken, as sf takes it
    check = model.coverage_check(
        [10.0], Z={"load": 3.0}, n_sim=5, random_state=1
    )
    assert check.Z.tolist() == [[3.0]]
    for bad, words in (
        (pd.Series({"weight": 3.0}), "Z: the row has no \\['load'\\]"),
        (pd.Series([3.0]), "Z: a Series for this model's named covariates"),
    ):
        with pytest.raises(ValueError, match=words):
            model.coverage_check([10.0], Z=bad, n_sim=5)
    with pytest.raises(ValueError, match="Z: a dict names the covariates"):
        aft.coverage_check([10.0], Z={"coef_0": 1.0}, n_sim=5)


def test_royston_parmar_given_knots_equal_to_the_rules_are_kept():
    """Knots given to the fitter are kept even where they equal the ones
    its rule would place: the fit records that they were given."""
    rng = np.random.default_rng(8)
    Z = np.c_[rng.normal(0, 1, 40)]
    x = surv.Weibull.random(40, 10, 1.5, random_state=9) * np.exp(
        0.3 * Z[:, 0]
    )
    placed = surv.RoystonParmarPH.fit(x, Z)
    assert placed.distribution.knots_given is False
    given = surv.RoystonParmarRegression(knots=placed.distribution.knots).fit(
        x, Z
    )
    assert given.distribution.knots_given is True
    sample = _coverage_check.simulate(
        given, engine._design(given, None), np.random.default_rng(2)
    )
    refit = _coverage_check.refit(given, sample)
    assert np.allclose(refit.distribution.knots, given.distribution.knots)
    note = _coverage_check.note(given, engine._design(given, None))
    assert "knots held at the fit's" in note and "equality" not in note
    # a baseline that did not record it: read from the knots, and said
    unknown = copy.copy(placed)
    unknown.distribution = copy.copy(placed.distribution)
    unknown.distribution.knots_given = None
    note = _coverage_check.note(unknown, engine._design(unknown, None))
    assert "placed again" in note and "equality" in note


# -- what the last review of #1915 left (#1925) -------------------------------


def _refused(model, Z):
    with pytest.raises(ValueError) as e:
        model.coverage_check([5.0], Z=Z, n_sim=5)
    text = str(e.value)
    # one instruction, not the inner refusal's and then the check's own
    assert text.count("Give ") <= 1, text
    return text


def test_issue_1925_a_formula_fits_refusal_names_its_variables(frame):
    """The forms offered by name are the names the row is read by: a
    formula's variables, not the design columns it makes of them."""
    model = surv.WeibullAFT.fit_from_df(
        frame, x_col="t", formula="C(grp) + load", c_col="c"
    )
    by_name = (
        "Give a Series, dict or one-row DataFrame by the formula's variables "
        "['grp', 'load'], or a 1-D row of its 3 values in the order of the "
        "design's columns ['C(grp)[T.b]', 'C(grp)[T.c]', 'load']."
    )
    for bad in ({"load": 1.0}, [1.0], {"grp": None, "load": 1.0}):
        assert _refused(model, bad).endswith(by_name)
    # a dict keyed by the variables named is taken
    check = model.coverage_check(
        [5.0], Z={"grp": "b", "load": 1.0}, n_sim=5, random_state=1
    )
    assert check.Z.tolist() == [[1.0, 0.0, 1.0]]


def test_issue_1925_a_refusal_offers_only_what_the_fit_takes(aft, two_named):
    rows = _refused(aft, [[0.0], [1.0]])
    assert "DataFrame" not in rows and "got 2 rows" in rows
    assert "a number, a 1-D row of its 1 value or [[...]]" in rows
    two = _two_covariates()
    width = _refused(two, [1.0, 2.0, 3.0])
    assert "Z gives 3 per row. Give a 1-D row of its 2 values" in width
    missing = _refused(two, [1.0, np.nan])
    assert "finite numbers, with no missing value" in missing
    assert missing.endswith("Give a 1-D row of its 2 values or [[...]].")
    named = _refused(two_named, [[45.0, 1.0], [46.0, 2.0]])
    assert named.count("one-row DataFrame") == 1
    assert "by the covariates' names ['temp', 'load']" in named


def test_issue_1925_a_series_labelled_out_of_order_is_refused():
    """A fit on arrays reads a row in order and never by name, so a Series
    whose labels are its coefficients' names in another order is refused,
    as a dict is: it was read by order and printed under the other
    names."""
    import pandas as pd

    model = _two_covariates()
    for labels in (["coef_1", "coef_0"], ["coef_1", "coef_2"]):
        text = _refused(model, pd.Series([55.0, 1.0], index=labels))
        assert f"the Series is labelled {labels}" in text
        assert "['coef_0', 'coef_1']" in text
    for index in (["coef_0", "coef_1"], ["g", "a"], None):
        check = model.coverage_check(
            [3.0],
            Z=pd.Series([1.0, 55.0], index=index),
            n_sim=5,
            random_state=1,
        )
        assert check.Z.tolist() == [[1.0, 55.0]]


def test_issue_1925_a_parameter_check_has_no_row_and_no_row_names(aft):
    param = aft.coverage_check("coef_0", on="param", n_sim=5, random_state=1)
    assert param.Z is None and param.Z_names is None
    row = aft.coverage_check([5.0], Z=1.0, n_sim=5, random_state=1)
    assert row.Z_names == ["coef_0"]


def test_issue_1925_knots_given_is_kept_by_a_pickle_and_a_penalised_fit():
    rng = np.random.default_rng(8)
    Z = np.c_[rng.normal(0, 1, 40)]
    x = surv.Weibull.random(40, 10, 1.5, random_state=9) * np.exp(
        0.3 * Z[:, 0]
    )
    placed = surv.RoystonParmarPH.fit(x, Z)
    given = surv.RoystonParmarRegression(knots=placed.distribution.knots)
    for fitter, expected in ((surv.RoystonParmarPH, False), (given, True)):
        model = fitter.fit(x, Z)
        copied = pickle.loads(pickle.dumps(model))
        assert copied.distribution.knots_given is expected
        penalised = fitter.fit(x, Z, penalizer=0.05)
        assert penalised.distribution.knots_given is expected
