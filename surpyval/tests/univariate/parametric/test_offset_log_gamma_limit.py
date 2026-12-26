"""An offset GeneralizedGamma (or GeneralizedF) against what it tends to as
its offset runs to -inf: the log-gamma law of the times themselves, at any
``Q``. It was compared with the Normal alone, the one of them at ``Q = 0``,
and a fit below the best of them could say it was verified."""

import warnings

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.special import gammaln

import surpyval as sp
from surpyval.univariate.parametric.distributions.generalized_gamma import (
    _LogGamma,
)
from surpyval.utils.no_maximum import PASSED_CHECKS, estimates_only

LIVES = np.array(
    [92.5, 89.7, 88.75, 88.53, 106.57, 94.48, 103.67, 93.38, 93.12, 111.53]
    + [86.65, 101.94, 92.99, 97.69, 95.76, 89.42, 111.29, 88.73, 100.31]
    + [91.62, 88.77, 95.64, 87.66, 95.99, 108.66, 100.42, 95.88, 86.68]
    + [83.69, 100.76, 96.41, 94.63, 101.01, 104.21, 84.94, 125.27, 79.73]
    + [106.59]
)


def fitted(dist, x, **options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = dist.fit(x, **options)
    return model, [str(w.message) for w in caught]


def log_gamma_ll(theta, x):
    """The log-likelihood by hand: mu, log sigma, Q."""
    mu, sigma, Q = theta[0], np.exp(theta[1]), theta[2]
    w, q = (x - mu) / sigma, Q**-2
    return np.sum(
        np.log(abs(Q) / sigma)
        + q * np.log(q)
        - gammaln(q)
        + q * (Q * w - np.exp(Q * w))
    )


def far_member(data, limit, far):
    """The log-likelihood of the GeneralizedGamma next to the log-gamma law
    ``limit`` with an offset of ``-far``."""
    mu, sigma, Q = limit
    return -sp.GeneralizedGamma._neg_ll_func(
        data,
        np.log(far + mu),
        sigma / (far + mu),
        Q,
        -far,
        0.0,
        1.0,
    )


def test_a_verified_offset_fit_below_the_limit_says_so():
    model, said = fitted(sp.GeneralizedGamma, LIVES, offset=True)
    # (the estimates are what they were: the search is the same)
    assert model.gamma == pytest.approx(59.137, abs=1e-2)
    assert -model.neg_ll() == pytest.approx(-135.23532, abs=1e-5)
    assert model.maximum == "local maximum"
    assert len(said) == 1 and said[0].startswith("A local maximum")
    assert "log-gamma" in said[0] and "Q = -0.84" in said[0]
    assert "-135.2297 against -135.2353" in said[0]
    assert "GeneralizedGamma.fit(np.exp((x - m) / s))" in said[0]
    # The law, by hand, is above the fit, and the fit above the Normal
    best = minimize(
        lambda t: -log_gamma_ll(t, LIVES),
        [96, 2, -0.5],
        method="Nelder-Mead",
        options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 5000},
    )
    assert -best.fun == pytest.approx(-135.22972, abs=1e-5)
    assert -sp.Normal.fit(LIVES).neg_ll() < -model.neg_ll() < -best.fun
    # and members of the family next to it are above the fit too
    mu, log_sigma, Q = best.x
    limit = mu, np.exp(log_sigma), Q
    assert far_member(model.surv_data, limit, 1e5) > -model.neg_ll() + 0.004


def test_the_advice_works():
    """The law is the GeneralizedGamma of ``exp((x - m) / s)``."""
    m, s = LIVES.mean(), LIVES.std()
    model = sp.GeneralizedGamma.fit(np.exp((LIVES - m) / s))
    law = _LogGamma.fit(LIVES)
    mu, sigma, Q = model.params
    np.testing.assert_allclose(
        [m + s * mu, s * sigma, Q], law.params, rtol=1e-4
    )
    # (the density of a time over that of what it is mapped to)
    jacobian = np.sum((LIVES - m) / s) - len(LIVES) * np.log(s)
    assert -model.neg_ll() + jacobian == pytest.approx(-law.neg_ll(), abs=1e-7)


def test_a_bootstraps_refits_are_not_compared():
    with estimates_only():
        model, said = fitted(sp.GeneralizedGamma, LIVES, offset=True)
    assert model.maximum == "local maximum" and said == []


def sample(k):
    rng = np.random.default_rng([78, k])
    n = int(rng.integers(8, 60))
    x = (
        rng.normal(100, 8, n),
        60 + rng.weibull(2.5, n) * 40,
        80 + 8 * rng.gumbel(size=n),
        30 + rng.gamma(3, 12, n),
    )[k % 4]
    return np.round(x, 2)


@pytest.mark.parametrize("k", [32, 8, 13])
def test_an_offset_that_runs_off_to_the_law_says_so(k):
    """Verified (the first) or unverified, short of the law, at offsets of
    25, -50 and -74: further out the likelihood is higher."""
    x = sample(k)
    model, said = fitted(sp.GeneralizedGamma, x, offset=True)
    assert model.maximum == "no finite maximum"
    assert len(said) == 1 and said[0].startswith("No finite maximum")
    assert "approaches a log-gamma distribution of the times" in said[0]
    limit = _LogGamma.fit(x)
    out = [far_member(model.surv_data, limit.params, g) for g in (1e4, 1e5)]
    assert -model.neg_ll() < out[0] - 1e-4
    assert out[1] == pytest.approx(-limit.neg_ll(), abs=2e-4)


def test_a_member_better_than_the_law_is_not_passed_over():
    """Sample 56 stopped at an offset of -91, worse than the law, and was
    said to run off to it. At -819 there is a member better than the law by
    0.0007, and further out the law's likelihood is approached from above:
    there is a maximum."""
    x = sample(56)
    model, said = fitted(sp.GeneralizedGamma, x, offset=True)
    limit = _LogGamma.fit(x).neg_ll()
    assert model.neg_ll() < limit - 5e-4
    assert model.maximum != "no finite maximum"
    assert not any(text.startswith("No finite maximum") for text in said)


@pytest.mark.parametrize("runaway", [["gamma"], ["Q"], ["gamma", "Q"]])
@pytest.mark.parametrize("Q", [-0.19, 0.19])
def test_the_law_is_named_whatever_else_runs_off(runaway, Q):
    """On some processors the search of sample 56 finds ``Q`` running off with
    ``gamma``. The warning then told an offset fit to try an offset."""
    values = {"mu": 5.2, "sigma": 0.04, "Q": Q, "gamma": -90.3}
    said = sp.GeneralizedGamma._runaway_advice(runaway, values, True)
    assert "approaches a log-gamma distribution of the times" in said
    if "Q" in runaway:  # where that law does not fit the data as well
        other = sp.GeneralizedGamma._runaway_advice(runaway, values, False)
        assert "offset=True" not in other
        plain = {**values, "Q": -9.0, "gamma": 0.0}
        said = sp.GeneralizedGamma._runaway_advice(["Q"], plain, False)
        assert "compare an offset fit (offset=True)" in said


def test_an_offset_fit_above_the_law_is_verified():
    for k in (0, 3):
        x = sample(k)
        model, said = fitted(sp.GeneralizedGamma, x, offset=True)
        assert model.maximum == "local maximum" and said == []
        assert model.neg_ll() < _LogGamma.fit(x).neg_ll()


def test_a_generalized_f_is_compared_with_it_too():
    """The law is the GeneralizedF's limit as well, as P falls to 0."""
    x = sample(32)
    model, said = fitted(sp.GeneralizedF, x, offset=True)
    assert model.maximum not in PASSED_CHECKS and len(said) == 1
    dist = sp.GeneralizedF
    assert dist._offset_limit_family() is _LogGamma
    # Its check, on a fit that stopped short of the law and on one above it
    data = sp.SurpyvalData(LIVES)
    law = _LogGamma.fit(LIVES)
    for more, below in ((0.01, True), (-0.01, False)):
        found = {"gamma": 59.1, "_neg_ll": law.neg_ll() + more}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert dist._warn_if_below_a_limit(data, found) is below
        assert len(caught) == int(below)
    # Without an offset it is not one of the limits
    found = {"gamma": 0.0, "_neg_ll": law.neg_ll() + 0.01}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not dist._warn_if_below_a_limit(data, found)


def test_mps_says_how_to_fit_the_law():
    """Maximum product of spacings runs its offset off the same way."""
    x = np.array([-1, 9, 10, 11.5, 12, 13, 14, 15.5, 16, 18, 19.5, 22])
    model, said = fitted(sp.GeneralizedGamma, x, how="MPS", offset=True)
    assert len(said) == 1 and "gamma (-" in said[0]
    assert "towards a log-gamma distribution" in said[0]
    assert "GeneralizedGamma.fit(np.exp((x - m) / s))" in said[0]


@pytest.mark.parametrize("Q", [-0.85, -1.0, 0.0, 1e-4, 5e-3, 1.0, 2.5])
def test_the_laws_functions(Q):
    params = (96.0, 8.0, Q)
    x = np.array([70.0, 90.0, 96.0, 110.0])
    # A GeneralizedGamma of the exponential
    at = 0.0, 8.0 / 50, Q
    y = np.exp((x - 96.0) / 50)
    of = sp.GeneralizedGamma
    np.testing.assert_allclose(_LogGamma.sf(x, *params), of.sf(y, *at))
    np.testing.assert_allclose(_LogGamma.ff(x, *params), of.ff(y, *at))
    np.testing.assert_allclose(
        _LogGamma.df(x, *params), of.df(y, *at) * y / 50, rtol=1e-12
    )
    np.testing.assert_allclose(
        _LogGamma.hf(x, *params), of.hf(y, *at) * y / 50, rtol=1e-12
    )
    q = np.array([0.01, 0.5, 0.99])
    np.testing.assert_allclose(
        _LogGamma.ff(_LogGamma.qf(q, *params), *params), q
    )
    np.testing.assert_allclose(
        _LogGamma.isf(q, *params), _LogGamma.qf(1 - q, *params), rtol=1e-12
    )
    known = {0.0: sp.Normal, 1.0: sp.Gumbel, -1.0: sp.GumbelLEV}
    if Q in known:
        np.testing.assert_allclose(
            _LogGamma.sf(x, *params), known[Q].sf(x, 96.0, 8.0), rtol=1e-12
        )
    # Its ends, and its moments by quadrature
    ends = np.array([-np.inf, np.inf])
    np.testing.assert_array_equal(_LogGamma.sf(ends, *params), [1, 0])
    np.testing.assert_array_equal(_LogGamma.log_df(ends, *params), -np.inf)
    rate = 1 / (-Q * 8) if Q < 0 else np.inf
    np.testing.assert_allclose(_LogGamma.hf(ends, *params), [0, rate])
    low, high = _LogGamma.qf(1e-14, *params), _LogGamma.isf(1e-14, *params)
    for m in (1, 2, 3):
        by_hand = quad(
            lambda v: v**m * _LogGamma.df(v, *params),
            low,
            high,
            points=[96.0],
            epsabs=0,
            epsrel=1e-11,
            limit=400,
        )[0]
        assert _LogGamma.moment(m, *params) == pytest.approx(by_hand, rel=1e-9)
