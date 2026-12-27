"""LogNormal and LogLogistic accelerated lives by moments and by spacings,
without a search (``docs/proofs/regressions_by_moments_two_laws.rst``)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.regression import _direct_two_laws as two
from surpyval.univariate.regression._direct_moments import (
    moment_coefficients,
)

LAWS = ["LogNormal", "LogLogistic"]


def _sample(seed, size=40, spread=0.5):
    rng = np.random.default_rng([2423, seed])
    Z = np.c_[np.arange(size) % 2, rng.normal(size=size)]
    x = np.exp(1 + Z @ [0.7, -0.4] + spread * rng.normal(size=size))
    return x, Z, rng.integers(1, 4, size)


@pytest.mark.parametrize("name", LAWS)
@pytest.mark.parametrize("spread", [0.01, 0.5, 2.0])
def test_the_law_by_moments_has_the_mean_and_the_spread(name, spread):
    x, Z, n = _sample(1, spread=spread)
    found = moment_coefficients(x, Z, n)
    params = two.by_moments(found, n, name)
    dist = getattr(sp, name)
    mean = dist.mean(*params)
    ratio = x * np.exp(-Z @ found.theta[1:]) / mean
    assert np.average(ratio, weights=n) == pytest.approx(1, rel=1e-10)
    V = np.average((ratio - 1) ** 2, weights=n)
    square = float(dist._var(*params)) / mean**2
    assert square == pytest.approx(V, rel=1e-9)


@pytest.mark.parametrize("count", [2, 5, 20])
def test_what_moments_can_never_return(count):
    """One age far above all others is the most spread there can be."""
    x = np.r_[np.full(count - 1, 1e-12), 1.0]
    found = moment_coefficients(x, np.zeros((count, 0)), np.ones(count))
    sigma = two.by_moments(found, np.ones(count), "LogNormal")[1]
    assert sigma == pytest.approx(np.sqrt(np.log(count)), rel=1e-9)
    shape = two.by_moments(found, np.ones(count), "LogLogistic")[1]
    assert shape >= 2 + 8 / (np.pi**2 * count) - 1e-12


def test_the_logs_are_the_lognormal_by_maximum_likelihood():
    x, Z, n = _sample(2)
    found = two.log_coefficients(x, Z, n)
    model = sp.LogNormalAFT.fit(x, Z=Z, n=n)
    np.testing.assert_allclose(-found.theta[1:], model.params[2:], atol=1e-6)
    assert found.theta[0] == pytest.approx(model.params[0], abs=1e-6)


@pytest.mark.parametrize("name", LAWS)
def test_by_spacings_is_one_sample_brought_to_one_place(name):
    x, Z, n = _sample(3)
    dist = getattr(sp, name)
    found = two.log_coefficients(x, Z, n)
    params, _ = two.by_spacings(found, n, dist)
    alone = dist.fit(x * np.exp(-Z @ found.theta[1:]), n=n, how="MPS")
    np.testing.assert_allclose(params, alone.params, rtol=1e-6)


@pytest.mark.parametrize("name", LAWS)
@pytest.mark.parametrize("how", ["MOM", "MPS"])
def test_other_units_give_each_unit_the_same_law(name, how):
    x, Z, n = _sample(4)
    dist = getattr(sp, name)

    def chances(ages, given, at):
        if how == "MOM":
            found = moment_coefficients(ages, given, n)
            params = two.by_moments(found, n, name)
        else:
            found = two.log_coefficients(ages, given, n)
            params = two.by_spacings(found, n, dist)[0]
        return dist.sf(at * np.exp(-given @ found.theta[1:]), *params)

    other = Z @ np.array([[2.0, 0.1], [-1.0, 30.0]]) + [5.0, -7.0]
    np.testing.assert_allclose(
        chances(x, Z, x), chances(1e3 * x, other, 1e3 * x), rtol=1e-7
    )


@pytest.mark.parametrize("name", LAWS)
def test_ages_that_the_covariates_explain_leave_no_spread(name):
    Z = np.array([[0.1], [0.7], [1.3], [2.9]])
    x = np.exp(0.3 + 1.7 * Z[:, 0])
    n = np.ones(4)
    assert two.by_moments(moment_coefficients(x, Z, n), n, name) is None
    found = two.log_coefficients(x, Z, n)
    assert two.by_spacings(found, n, getattr(sp, name)) is None


def test_a_sigma_near_its_ceiling_is_warned_of():
    with pytest.warns(UserWarning, match=r"1.73 = sqrt\(log 20\)"):
        two.warn_near_the_ceiling(1.35, 20)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # (what 20 units with sigma = 1 give on average, and one spread more)
        two.warn_near_the_ceiling(0.75, 20)
        two.warn_near_the_ceiling(0.75 + 0.13, 20)
