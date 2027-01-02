"""``how="MOM"`` and ``how="MPS"`` of the Weibull regressions (#2423), by
``docs/proofs/regressions_by_moments.rst``."""

import pickle
import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest
from scipy.special import gamma

import surpyval as sp
from surpyval.univariate.regression import _direct_moments as direct
from surpyval.univariate.regression._bootstrap import resampling
from surpyval.univariate.regression.accelerated_life import (
    AcceleratedLife,
    Power,
)
from surpyval.utils.no_maximum import BootstrapRefitWarning

HOWS = ["MOM", "MPS"]
FITTERS = {"AFT": sp.WeibullAFT, "PH": sp.WeibullPH}


def _sample(seed=1, n=40, p=2, shape=2.0):
    rng = np.random.default_rng([2423, seed])
    Z = rng.normal(size=(n, p)) + 1.0
    c = np.array([0.5, -0.3, 0.2])[:p]
    x = 10.0 * rng.weibull(shape, n) * np.exp(-Z @ c)
    return x, Z


def _residuals(model, x, Z):
    """The ages over their means in the model."""
    return x / np.array([float(model.mean(z)) for z in Z])


@pytest.mark.parametrize("n", [None, "counts"])
@pytest.mark.parametrize("name", FITTERS)
def test_the_moments_of_the_model_are_those_of_the_data(name, n):
    x, Z = _sample()
    k = np.ones(len(x)) if n is None else np.arange(len(x)) % 3 + 1
    fit = FITTERS[name].fit(x, Z, n=None if n is None else k, how="MOM")
    r = _residuals(fit, x, Z)
    assert np.dot(k, r) / k.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.allclose((k * (r - 1)) @ Z / k.sum(), 0.0, atol=1e-12)
    beta = fit.params[1]
    ratio = gamma(1 + 2 / beta) / gamma(1 + 1 / beta) ** 2 - 1
    assert np.dot(k, (r - 1) ** 2) / k.sum() == pytest.approx(ratio, rel=1e-12)


def test_the_coefficients_are_those_of_an_exponential_regression():
    x, Z = _sample()
    fit = sp.WeibullAFT.fit(x, Z, how="MOM")
    other = sp.ExponentialAFT.fit(x, Z)
    assert np.allclose(fit.phi_params, other.phi_params, atol=1e-5)


@pytest.mark.parametrize("name", FITTERS)
def test_the_baseline_by_spacings_is_that_of_the_ages_at_zero(name):
    x, Z = _sample()
    aft = sp.WeibullAFT.fit(x, Z, how="MPS")
    ages = x * np.exp(Z @ aft.phi_params)
    one = sp.Weibull.fit(ages, how="MPS")
    fit = FITTERS[name].fit(x, Z, how="MPS")
    assert np.allclose(fit.dist_params, one.params, rtol=1e-6)
    by_moments = sp.WeibullAFT.fit(x, Z, how="MOM")
    assert np.array_equal(aft.phi_params, by_moments.phi_params)


@pytest.mark.parametrize("how", HOWS)
def test_two_groups_have_the_means_of_the_groups(how):
    x = np.array([1.0, 3.0, 6.0, 10.0, 2.0])
    Z = np.array([0.0, 0.0, 1.0, 1.0, 0.0])
    fit = sp.WeibullAFT.fit(x, Z, how=how)
    assert np.exp(-fit.phi_params[0]) == pytest.approx(4.0, rel=1e-13)


@pytest.mark.parametrize("how", HOWS)
def test_proportional_hazards_are_the_same_model(how):
    x, Z = _sample()
    aft = sp.WeibullAFT.fit(x, Z, how=how)
    ph = sp.WeibullPH.fit(x, Z, how=how)
    beta = aft.params[1]
    assert np.allclose(ph.dist_params, aft.dist_params, rtol=1e-13)
    assert np.allclose(ph.phi_params, beta * aft.phi_params, rtol=1e-13)
    assert np.allclose(ph.Hf(x, Z), aft.Hf(x, Z), rtol=1e-11)
    assert ph.neg_ll() == pytest.approx(aft.neg_ll(), rel=1e-12)


@pytest.mark.parametrize("how", HOWS)
def test_other_units(how):
    x, Z = _sample()
    fit = sp.WeibullAFT.fit(x, Z, how=how)
    longer = sp.WeibullAFT.fit(1e6 * x, Z, how=how)
    assert np.allclose(longer.params[1:], fit.params[1:], rtol=1e-10)
    assert longer.params[0] == pytest.approx(1e6 * fit.params[0], rel=1e-10)
    moved = sp.WeibullAFT.fit(x, 100.0 * Z - 7.0, how=how)
    assert np.allclose(moved.phi_params, fit.phi_params / 100, rtol=1e-10)
    assert moved.params[1] == pytest.approx(fit.params[1], rel=1e-10)
    assert np.allclose(moved.sf(x, 100.0 * Z - 7.0), fit.sf(x, Z), rtol=1e-9)


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("name", FITTERS)
def test_the_order_of_the_rows_and_counts_do_not_matter(name, how):
    x, Z = _sample()
    fitter = FITTERS[name]
    order = np.random.default_rng(3).permutation(len(x))
    fit = fitter.fit(x, Z, how=how)
    assert np.array_equal(
        fitter.fit(x[order], Z[order], how=how).params, fit.params
    )
    twice = fitter.fit(np.r_[x, x[:5]], np.r_[Z, Z[:5]], how=how)
    counts = np.r_[np.full(5, 2), np.ones(35, dtype=int)]
    counted = fitter.fit(x, Z, n=counts, how=how)
    assert np.allclose(twice.params, counted.params, rtol=1e-10)


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("name", FITTERS)
def test_a_baseline_at_the_means(name, how):
    x, Z = _sample()
    fit = FITTERS[name].fit(x, Z, how=how)
    at = FITTERS[name].fit(x, Z, how=how, center=True)
    assert np.allclose(at.center, Z.mean(axis=0))
    assert np.allclose(at.phi_params, fit.phi_params, rtol=1e-12)
    assert np.allclose(at.sf(x, Z), fit.sf(x, Z), rtol=1e-11)
    far = Z * 30 + [2e6, 0]
    with pytest.raises(ValueError, match="center=True"):
        FITTERS[name].fit(x, far, how=how)
    away = FITTERS[name].fit(x, far, how=how, center=True)
    assert np.allclose(away.sf(x, far), fit.sf(x, Z), rtol=1e-6)


@pytest.mark.parametrize("how", HOWS)
def test_ages_that_the_covariates_explain_are_refused(how):
    _, Z = _sample()
    for x in (np.exp(1 + Z @ [1.0, 2.0]), np.exp(20 - 0.01 * (Z[:, 0] * 900))):
        with pytest.raises(ValueError, match="explain the ages"):
            sp.WeibullAFT.fit(x, Z, how=how)
    with pytest.raises(ValueError, match="explain the ages"):
        sp.WeibullPH.fit([1.0, 2.0], [[0.0], [1.0]], how=how)
    # and one unit that is off by little is enough
    x = np.exp(1 + Z @ [1.0, 2.0])
    x[3] *= 1 + 1e-4
    assert sp.WeibullAFT.fit(x, Z, how=how).params[1] > 1e3


@pytest.mark.parametrize("how", HOWS)
def test_a_covariate_that_repeats_the_others(how):
    x, Z = _sample()
    fit = sp.WeibullAFT.fit(x, Z, how=how)
    with pytest.warns(UserWarning, match="cannot be estimated"):
        more = sp.WeibullAFT.fit(x, np.c_[Z, Z.sum(axis=1)], how=how)
    assert np.isnan(more.params[-1])
    assert np.allclose(more.params[:-1], fit.params, rtol=1e-10)


def test_ages_that_agree_but_for_rounding_are_one():
    # Three groups that are each other's multiples: every ratio three times
    base = np.array([1.0, 2.0, 5.0, 7.0])
    x = np.r_[base, base / 3, base * 7.7]
    Z = np.repeat(np.eye(3)[:, 1:], 4, axis=0)
    found = direct.moment_coefficients(x, Z, np.ones(12))
    ratios, counts = direct.tied_ratios(found, np.ones(12))
    assert np.allclose(ratios, base / base.mean(), rtol=1e-13)
    assert np.array_equal(counts, [3, 3, 3, 3])
    fit = sp.WeibullAFT.fit(x, Z, how="MPS")
    one = sp.Weibull.fit(base, n=[3, 3, 3, 3], how="MPS")
    assert np.allclose(fit.dist_params, one.params, rtol=1e-6)


@pytest.mark.parametrize("seed", range(20))
def test_how_far_off_a_look_can_be(seed):
    """Theorem 2."""
    x, Z = _sample(seed, n=30)
    found = direct.moment_coefficients(x, Z, np.ones(30))
    U = np.c_[np.ones(30), Z]
    rng = np.random.default_rng([2423, 7, seed])
    for size in (0.3, 0.03, 0.003):
        theta = found.theta + size * rng.normal(size=3)
        r = x * np.exp(-U @ theta)
        A = np.linalg.inv((U * r[:, None]).T @ U)
        g = U.T @ (1 - r)
        s = np.sqrt(np.max(np.sum((U @ A) * U, axis=1)) * (g @ A @ g))
        if s < 1:
            off = np.max(np.abs(U @ (theta - found.theta)))
            assert off <= -np.log1p(-s) + 1e-12


def test_hard_data_take_few_steps():
    rng = np.random.default_rng([2423, 11])
    for _ in range(50):
        x = np.exp(rng.normal(size=30) * 40)
        Z = rng.normal(size=(30, 2)) * [1e6, 1e-6]
        found = direct.moment_coefficients(x, Z, np.ones(30))
        assert found is not None and found.steps <= 100
        r = np.exp(found.log_ratio)
        assert r.mean() == pytest.approx(1.0, abs=1e-9)


REFUSED = {
    "censored": (dict(c=np.r_[1, np.zeros(39)]), "1 of the 40 units"),
    "window": (dict(tl=np.full(40, 1e-9)), "window"),
    "window after": (dict(tr=np.full(40, 1e9)), "window"),
    "fixed": (dict(fixed={"beta": 2.0}), "holds no parameter"),
    "init": (dict(init=[1.0, 1.0, 0.0, 0.0]), "takes no init"),
    "weights": (dict(w=np.ones(40)), "takes no weights"),
    "penalty": (dict(penalizer=0.1), "how cannot be given with a penalizer"),
}


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("name", FITTERS)
@pytest.mark.parametrize("what", REFUSED)
def test_refusals(name, how, what):
    x, Z = _sample()
    given, said = REFUSED[what]
    with pytest.raises(ValueError, match=said):
        FITTERS[name].fit(x, Z, how=how, **given)


def test_a_window_from_zero_says_nothing():
    x, Z = _sample()
    fit = sp.WeibullAFT.fit(x, Z, how="MOM")
    seen = sp.WeibullAFT.fit(x, Z, tl=np.zeros(40), how="MOM")
    assert np.array_equal(fit.params, seen.params)


@pytest.mark.parametrize("how", HOWS)
def test_other_regressions_have_neither(how):
    x, Z = _sample()
    for fitter in (
        sp.ExponentialAFT,
        sp.LogNormalPH,
        sp.AFT(sp.Gumbel),
        sp.ExponentialPH,
        sp.WeibullPO,
        sp.WeibullAH,
        sp.CoxPH,
        sp.ProportionalOdds,
        AcceleratedLife(sp.Weibull, Power),
    ):
        with pytest.raises(ValueError, match="WeibullAFT.fit, WeibullPH.fit"):
            fitter.fit(x, Z, how=how)
    for fitter in (sp.WeibullPH, sp.WeibullAFT):
        with pytest.raises((ValueError, TypeError), match="how"):
            fitter.fit_tvc([1], [0], [1], [0], [[1.0]], how=how)
    with pytest.raises(ValueError, match="how must be 'MLE'"):
        sp.WeibullAFT.fit(x, Z, how="MSE")


@pytest.mark.parametrize("name", FITTERS)
def test_maximum_likelihood_is_the_default(name):
    x, Z = _sample()
    fit = FITTERS[name].fit(x, Z)
    named = FITTERS[name].fit(x, Z, how="MLE")
    assert np.array_equal(fit.params, named.params)
    assert fit.how == "MLE" and "how" not in fit.to_dict()
    assert "Fitted by           : MLE" in repr(fit)


@pytest.mark.parametrize("how", HOWS)
def test_from_a_frame(how):
    x, Z = _sample()
    df = pd.DataFrame({"x": x, "a": Z[:, 0], "b": Z[:, 1]})
    fit = sp.WeibullPH.fit(x, Z, how=how)
    named = sp.WeibullPH.fit_from_df(df, "x", ["a", "b"], how=how)
    assert np.array_equal(named.params, fit.params)
    assert named.parameter_names == ["alpha", "beta", "a", "b"]
    formula = sp.WeibullPH.fit_from_df(df, "x", formula="a + b", how=how)
    assert np.allclose(formula.params, fit.params, rtol=1e-12)
    assert formula.how == how
    with pytest.raises(ValueError, match="WeibullAFT.fit, WeibullPH.fit"):
        sp.WeibullPO.fit_from_df(df, "x", ["a"], how=how)


@pytest.mark.parametrize("how", HOWS)
def test_what_the_model_says(how):
    x, Z = _sample()
    fit = sp.WeibullAFT.fit(x, Z, how=how)
    said = repr(fit)
    assert f"Fitted by           : {how}" in said
    assert ("Coefficients by     : moments" in said) == (how == "MPS")
    assert "Wald" not in said and "method='bootstrap'" in said
    assert fit.maximum == "not applicable" and fit.maximum_gap is None
    assert np.all(np.isnan(fit.p_values))
    # The likelihood of the data at its parameters, as of any model
    with_likelihood = sp.WeibullAFT.fit(x, Z)
    assert fit.neg_ll() == pytest.approx(
        float(sp.WeibullAFT.neg_ll(fit.data, *fit.params)), rel=1e-12
    )
    assert fit.neg_ll() > with_likelihood.neg_ll()
    assert fit.aic() == pytest.approx(2 * fit.neg_ll() + 8)


ANSWERS = {
    "cb": lambda m: m.cb([5.0], [[0.0, 1.0]]),
    "wald": lambda m: m.param_cb("coef_0", method="wald"),
    "lr": lambda m: m.param_cb("coef_0", method="lr"),
    "quantile": lambda m: m.quantile_cb(0.5, [[0.0, 1.0]]),
    "mean": lambda m: m.mean_cb([[0.0, 1.0]]),
    "covariance": lambda m: m.covariance(),
    "errors": lambda m: m.standard_errors(),
    "robust": lambda m: m.robust_covariance(),
    "robust errors": lambda m: m.robust_standard_errors(),
    "robust bound": lambda m: m.param_cb("coef_0", robust=True),
    "table": lambda m: m.summary(robust=True),
    "test": lambda m: m.likelihood_ratio_test(),
    "check": lambda m: m.bound_check("coef_0"),
    "diagnose": lambda m: m.diagnose(),
}


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("what", ANSWERS)
def test_nothing_is_answered_from_a_likelihood(how, what):
    x, Z = _sample()
    fit = sp.WeibullAFT.fit(x, Z, how=how)
    with pytest.raises(ValueError, match="how=|method='bootstrap'"):
        ANSWERS[what](fit)


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("name", FITTERS)
def test_the_bootstrap_refits_by_the_same_method(name, how, monkeypatch):
    x, Z = _sample()
    fitter = FITTERS[name]
    fit = fitter.fit(x, Z, how=how, center=True)
    counts = np.random.default_rng(5).multinomial(40, np.full(40, 1 / 40))
    keep = counts > 0
    # (the model's rows, in its own order)
    ages, rows = fit.data.x[keep], np.asarray(fit.data.Z)[keep]

    class Draw:
        pass

    Draw.counts = counts
    refit = resampling(fit).refit(Draw)
    direct_fit = fitter.fit(
        ages, rows, n=counts[keep], how=how, center=True
    ).params
    assert np.array_equal(refit.params, direct_fit)
    other = fitter.fit(ages, rows, n=counts[keep], center=True).params
    assert np.max(np.abs(refit.params - other)) > 1e-3
    # and no refit of a bound looks for a highest likelihood
    from surpyval.univariate.regression import _regression_fitter as base

    def none(*args, **kwargs):
        raise AssertionError("a fit by maximum likelihood")

    monkeypatch.setattr(base, "fit_log_linear", none)
    asked = dict(n_boot=200, random_state=1)
    for method in ("bootstrap", "bca"):
        low, high = fit.param_cb("coef_0", method=method, **asked)
        assert low < fit.params[2] < high
    low, high = fit.cb([5.0], Z[0], method="bootstrap", **asked)[0]
    assert low < fit.sf(5.0, Z[0]) < high


def test_coverage_check_refits_by_the_same_method(monkeypatch):
    x, Z = _sample()
    fit = sp.WeibullAFT.fit(x, Z, how="MOM")
    from surpyval.univariate.regression import _regression_fitter as base

    monkeypatch.setattr(base, "fit_log_linear", None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check = fit.coverage_check(
            "coef_0",
            on="param",
            method="bootstrap",
            n_sim=3,
            n_boot=200,
            random_state=1,
        )
    assert check.unverified == 0 and "0 refits and 0 bounds" in repr(check)


@pytest.mark.parametrize("how", HOWS)
def test_saved_and_restored(how):
    x, Z = _sample()
    fit = sp.WeibullPH.fit(x, Z, how=how)
    assert pickle.loads(pickle.dumps(fit)).how == how
    saved = fit.to_dict()
    assert saved["how"] == how and "covariance" not in saved
    back = type(fit).from_dict(saved)
    # (all but the line that names the bootstrap, which needs the data)
    said = [line for line in repr(fit).split("\n") if "Bounds" not in line]
    assert back.how == how and repr(back) == "\n".join(said)
    assert np.array_equal(back.sf(x, Z), fit.sf(x, Z))
    for method in (None, "bootstrap", "lr"):
        with pytest.raises(ValueError, match="does not keep its data"):
            back.cb([5.0], Z[0], method=method)
    given = fit.with_params(fit.params)
    assert given.how == "MLE" and "given parameters" in repr(given)


def test_a_plot_has_no_band():
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x, Z = _sample()
    ax = sp.WeibullAFT.fit(x, Z, how="MOM").plot(ax=plt.figure().gca())
    assert len(ax.collections) == 0
    ax = sp.WeibullAFT.fit(x, Z).plot(ax=plt.figure().gca())
    assert len(ax.collections) > 0
    plt.close("all")


@pytest.mark.parametrize("apart", [1e-13, 1e-11, 1e-6, 0.999e-3, 1.001e-3])
@pytest.mark.parametrize("name", ["Weibull", "LogNormal", "LogLogistic"])
def test_ages_that_the_covariates_all_but_explain(name, apart):
    """The shape is as good as the digits of the ages allow: for logs of the
    ratios ``apart`` times as far from each other, one over ``apart`` times
    as large."""
    rng = np.random.default_rng([2423, 13])
    logs = rng.normal(size=12)
    logs -= logs.mean()
    logs /= logs.std()
    dist = getattr(sp, name)

    def fitted(k):
        found = direct.Coefficients(
            np.zeros(1), np.zeros(0), 0.0, k * logs, np.full(12, 1e-18), 1
        )
        return direct.by_spacings(found, np.ones(12), dist).params[1]

    power = 1.0 if name == "LogNormal" else -1.0
    assert fitted(apart) == pytest.approx(fitted(1.0) * apart**power, rel=1e-6)


def test_the_shape_of_ages_that_agree_to_many_digits():
    mp = pytest.importorskip("mpmath")
    rng = np.random.default_rng([2423, 14])
    x = 20.0 * (1 + 1e-12 * rng.normal(size=12))
    Z = np.repeat([0.0, 1.0], 6)
    x[6:] *= 3
    with mp.workdps(50):
        square = mp.mpf(0)
        for group in (x[:6], x[6:]):
            ages = [mp.mpf(float(v)) for v in group]
            mean = sum(ages) / 6
            square += sum((v / mean - 1) ** 2 for v in ages)
        shape = float(mp.pi / mp.sqrt(6 * square / 12))
    fit = sp.WeibullAFT.fit(x, Z, how="MOM", center=True)
    assert fit.params[1] == pytest.approx(shape, rel=1e-3)
    near = sp.WeibullAFT.fit(x, Z, how="MPS", center=True).params[1]
    assert 0.5 < near / shape < 1.5


def test_the_warning_of_the_refits_speaks_of_no_likelihood():
    x, Z = _sample(n=4, p=1)
    fit = sp.WeibullAFT.fit(x, Z, how="MOM")
    with pytest.warns(BootstrapRefitWarning, match="left out") as said:
        fit.param_cb("coef_0", method="bootstrap", n_boot=200, random_state=1)
    text = " ".join(str(w.message) for w in said)
    assert "likelihood" not in text.replace("maximum likelihood has no", "")
    assert "verified maximum" not in text
