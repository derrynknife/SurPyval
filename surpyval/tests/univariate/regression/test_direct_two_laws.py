"""``how="MOM"`` and ``how="MPS"`` of the LogNormal and the LogLogistic
accelerated failure time models (#2423;
``docs/proofs/regressions_by_moments_two_laws.rst``)."""

import warnings

import numpy as np
import pandas as pd
import pytest

import surpyval as sp

LAWS = {"LogNormal": sp.LogNormalAFT, "LogLogistic": sp.AFT(sp.LogLogistic)}
HOWS = ["MOM", "MPS"]


def _sample(seed=0, size=40, spread=0.5):
    rng = np.random.default_rng([2423, seed])
    Z = np.c_[np.arange(size) % 2, rng.normal(size=size)]
    x = np.exp(1 + Z @ [0.7, -0.4] + spread * rng.normal(size=size))
    return x, Z, rng.integers(1, 4, size)


@pytest.mark.parametrize("spread", [0.01, 0.5, 2.0])
def test_a_loglogistic_by_moments_has_those_of_the_ages(spread):
    x, Z, n = _sample(1, spread=spread)
    model = LAWS["LogLogistic"].fit(x, Z, n=n, how="MOM")
    params, slopes = model.params[:2], model.params[2:]
    mean = sp.LogLogistic.mean(*params)
    ratio = x * np.exp(Z @ slopes) / mean
    assert np.average(ratio, weights=n) == pytest.approx(1, rel=1e-10)
    np.testing.assert_allclose((n * (ratio - 1)) @ Z, 0, atol=1e-8)
    V = np.average((ratio - 1) ** 2, weights=n)
    square = float(sp.LogLogistic._var(*params)) / mean**2
    assert square == pytest.approx(V, rel=1e-9)


@pytest.mark.parametrize("spread", [0.01, 0.5, 2.0])
def test_a_lognormal_by_moments_is_that_of_the_highest_likelihood(spread):
    """Its moments are those of the logs, as in ``LogNormal.fit``."""
    x, Z, n = _sample(2, spread=spread)
    model = sp.LogNormalAFT.fit(x, Z, n=n, how="MOM")
    best = sp.LogNormalAFT.fit(x, Z, n=n)
    np.testing.assert_allclose(model.params, best.params, rtol=1e-5)
    assert model.neg_ll() <= best.neg_ll() + 1e-9 * abs(best.neg_ll())


@pytest.mark.parametrize("count", [2, 5, 20])
def test_what_a_loglogistic_by_moments_can_never_return(count):
    """One age far above all others is the most spread there can be."""
    x = np.r_[np.full(count, 1e-9), 1.0, np.full(count, 1e-9), 2.0]
    Z = np.repeat([0.0, 1.0], count + 1)[:, None]
    model = LAWS["LogLogistic"].fit(x, Z, how="MOM")
    assert 2 + 8 / (np.pi**2 * x.size) < model.params[1] < 2.6


@pytest.mark.parametrize("name", LAWS)
def test_by_spacings_is_one_sample_brought_to_one_place(name):
    x, Z, n = _sample(3)
    model = LAWS[name].fit(x, Z, n=n, how="MPS")
    # The coefficients: least squares on the logs
    root = np.sqrt(n)
    U = np.c_[np.ones(len(x)), Z]
    least = np.linalg.lstsq(root[:, None] * U, root * np.log(x), rcond=None)
    np.testing.assert_allclose(model.params[2:], -least[0][1:], rtol=1e-9)
    brought = x * np.exp(Z @ model.params[2:])
    alone = getattr(sp, name).fit(brought, n=n, how="MPS")
    np.testing.assert_allclose(model.params[:2], alone.params, rtol=1e-6)


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("name", ["Weibull", *LAWS])
def test_without_an_effect_it_is_the_fit_of_one_sample(name, how):
    """Two groups with the same ages."""
    x = np.array([1.3, 2.0, 3.1, 4.7, 5.2, 8.8, 13.0])
    fitter = {"Weibull": sp.WeibullAFT, **LAWS}[name]
    Z = np.repeat([0.0, 1.0], len(x))[:, None]
    model = fitter.fit(np.r_[x, x], Z, how=how)
    one = getattr(sp, name).fit(np.r_[x, x], how=how)
    np.testing.assert_allclose(model.params[2:], 0, atol=1e-9)
    np.testing.assert_allclose(model.params[:2], one.params, rtol=1e-5)


@pytest.mark.parametrize("name", LAWS)
@pytest.mark.parametrize("how", HOWS)
def test_other_units_give_each_unit_the_same_law(name, how):
    x, Z, n = _sample(4)
    other = Z @ np.array([[2.0, 0.1], [-1.0, 30.0]]) + [5.0, -7.0]
    plain = LAWS[name].fit(x, Z, n=n, how=how)
    scaled = LAWS[name].fit(1e3 * x, other, n=n, how=how)
    centred = LAWS[name].fit(x, other, n=n, how=how, center=True)
    np.testing.assert_allclose(
        plain.sf(x, Z), scaled.sf(1e3 * x, other), rtol=1e-7
    )
    np.testing.assert_allclose(plain.sf(x, Z), centred.sf(x, other), rtol=1e-7)


@pytest.mark.parametrize("name", LAWS)
@pytest.mark.parametrize("how", HOWS)
def test_ages_that_the_covariates_explain_are_refused(name, how):
    Z = np.array([[0.1], [0.7], [1.3], [2.9]])
    x = np.exp(0.3 + 1.7 * Z[:, 0])
    with pytest.raises(ValueError, match="covariates explain the ages"):
        LAWS[name].fit(x, Z, how=how)


@pytest.mark.parametrize("name", LAWS)
def test_the_model_says_how_its_coefficients_were_found(name):
    x, Z, _ = _sample(5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        said = repr(LAWS[name].fit(x, Z, how="MPS"))
        plain = repr(LAWS[name].fit(x, Z, how="MOM"))
    assert "least squares on the log ages" in said
    assert "MOM" in plain and "Coefficients by" not in plain


@pytest.mark.parametrize("name", LAWS)
@pytest.mark.parametrize("how", HOWS)
def test_the_bootstrap_holds_the_estimate(name, how):
    x, Z, _ = _sample(6)
    model = LAWS[name].fit(x, Z, how=how)
    low, high = model.param_cb(
        "coef_1", method="bootstrap", n_boot=50, random_state=1
    )
    assert low < model.params[3] < high
    with pytest.raises(ValueError, match="method='bootstrap'"):
        model.param_cb("coef_1", method="wald")


@pytest.mark.parametrize("name", LAWS)
def test_saved_and_restored(name):
    x, Z, _ = _sample(7)
    model = LAWS[name].fit(x, Z, how="MPS")
    again = sp.from_dict(model.to_dict())
    np.testing.assert_array_equal(model.params, again.params)
    assert again.how == "MPS"
    assert "least squares on the log ages" in repr(again)


def test_a_count_far_above_the_others():
    """A million units at one age leave a spread in which another age has a
    chance of 0 to the digits: the refusal spoke of an optimiser."""
    x, Z, _ = _sample(8, size=12)
    n = np.ones(12, dtype=int)
    n[3] = 10**6
    with pytest.raises(ValueError, match="one count far above the others"):
        sp.LogNormalAFT.fit(x, Z, n=n, how="MOM")


def test_a_difference_of_restricted_means_has_a_way_out():
    x, Z, _ = _sample(9)
    model = sp.LogNormalAFT.fit(x, Z, how="MPS")
    with pytest.raises(ValueError, match="ask param_cb, rmst_cb"):
        model.rmst_diff(3.0, [0, 0], [1, 0])
    low, high = np.ravel(
        model.rmst_cb(3.0, [0, 0], method="bootstrap", random_state=1)
    )
    assert 0 < low < high < 3


@pytest.mark.parametrize("name", LAWS)
@pytest.mark.parametrize("how", HOWS)
def test_from_a_frame(name, how):
    x, Z, _ = _sample(10)
    df = pd.DataFrame({"x": x, "a": Z[:, 0], "b": Z[:, 1]})
    model = LAWS[name].fit_from_df(df, "x", Z_cols=["a", "b"], how=how)
    fit = LAWS[name].fit(x, Z, how=how)
    np.testing.assert_array_equal(model.params, fit.params)
    assert model.how == how
