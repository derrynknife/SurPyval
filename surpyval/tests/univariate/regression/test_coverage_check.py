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


def test_the_wald_coefficient_interval_has_its_exact_coverage(aft):
    exact = exact_wald_coverage(10, 10)
    assert round(exact, 5) == 0.94339
    n_sim = 1000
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
