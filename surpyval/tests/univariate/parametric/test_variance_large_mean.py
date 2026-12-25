"""The variance of a life whose spread is small beside its mean (#2043).

It was the second moment less the squared mean, which share their digits:
a Normal of mean 1e8 and spread 1 had a variance of 0, a Uniform one unit
wide there one of -2, and a Beta of shapes 1e16 one of 6e27. The expected
values are closed forms, worked out in 80 digits with mpmath."""

import re
import warnings

import autograd.numpy as anp
import numpy as np
import pytest
from scipy import stats

import surpyval as sp

PI2 = np.pi**2


@pytest.mark.parametrize(
    "name, params, expected",
    [
        ("Normal", [1e8, 1.0], 1.0),
        ("Logistic", [1e8, 1.0], PI2 / 3),
        ("Gumbel", [1e8, 1.0], PI2 / 6),
        ("GumbelLEV", [-1e12, 1.0], PI2 / 6),
        ("Uniform", [1e8, 1e8 + 1], 1 / 12),
        ("Beta4", [2.0, 3.0, 1e8, 1e8 + 1], 0.04),
        ("Beta", [1e16, 1e16], 1.25e-17),
        ("Gamma", [1e16, 1e8], 1.0),
        ("InverseGaussian", [1.0, 1e16], 1e-16),
        ("BirnbaumSaunders", [1e-8, 1.0], 1e-16),
        ("LogNormal", [0.0, 1e-8], 1e-16),
        ("Weibull", [10.0, 1e8], 1.6449340238174553e-14),
        ("Weibull", [10.0, 1e4], 1.6445038762822376e-6),
        ("LogLogistic", [10.0, 1e8], 3.2898681336964553e-14),
        ("LogLogistic", [10.0, 1e4], 3.2898683718075759e-6),
        ("GeneralizedGamma", [0.0, 1e-8, 0.5], 1.1352918106337417e-16),
        ("Binomial", [1e16, 0.5], 2.5e15),
        ("Poisson", [1e16], 1e16),
        ("NegativeBinomial", [1e16, 0.5], 2e16),
        ("Geometric", [1 - 1e-12], 9.9997787828187841e-13),
        # no closed form
        ("ExpoWeibull", [10.0, 1e4, 1.0], 1.6445038762822376e-6),
        ("GeneralizedF", [0.0, 1e-5, 0.5, 0.3], 1.3278649242452015e-10),
        ("Gompertz", [1.0, 1e-200], PI2 / 6),
        ("DiscreteWeibull", [0.5, 30.0], 0.25),
    ],
)
def test_a_small_spread_beside_a_large_mean(name, params, expected):
    model = getattr(sp, name).from_params(params)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert model.var() == pytest.approx(expected, rel=1e-11, abs=0.0)


# (at ordinary parameters, and at narrow ones)
CLOSED = {
    "Weibull": ([10.0, 2.0], [10.0, 3e3]),
    "Normal": ([3.0, 2.0], [3.0, 1e-4]),
    "LogNormal": ([1.0, 0.5], [1.0, 1e-4]),
    "Gamma": ([3.0, 0.5], [1e8, 0.5]),
    "Rayleigh": ([3.0],),
    "Logistic": ([3.0, 2.0], [3.0, 1e-4]),
    "LogLogistic": ([10.0, 3.0], [10.0, 3e3]),
    "Gumbel": ([3.0, 2.0], [3.0, 1e-4]),
    "GumbelLEV": ([3.0, 2.0], [3.0, 1e-4]),
    "Exponential": ([0.3],),
    "Uniform": ([1.0, 4.0], [1.0, 1.0001]),
    "InverseGaussian": ([3.0, 5.0], [3.0, 5e7]),
    "BirnbaumSaunders": ([0.5, 3.0], [1e-4, 3.0]),
    "Beta": ([2.0, 3.0], [2e8, 3e8]),
    "Beta4": ([2.0, 3.0, 1.0, 4.0], [2.0, 3.0, 1.0, 1.0001]),
    "GeneralizedGamma": ([1.0, 0.5, 0.7], [1.0, 1e-4, -0.7]),
    "Hypoexponential": ([0.5, 1.0, 2.0],),
    "Poisson": ([4.0], [1e5]),
    "Binomial": ([10.0, 0.3], [1e5, 0.3]),
    "Geometric": ([0.3],),
    "NegativeBinomial": ([3.0, 0.4], [1e5, 0.4]),
    "BetaGeometric": ([5.0, 3.0],),
}


@pytest.mark.parametrize(
    "name, params",
    [(name, params) for name, sets in CLOSED.items() for params in sets],
)
def test_the_closed_form_is_the_variance_of_the_distribution(name, params):
    # ... of its survival function, integrated about its median where the
    # moments' difference would lose digits
    from surpyval.univariate.parametric._moments import central_variance

    dist = getattr(sp, name).from_params(params).dist
    assert dist._var(*params) == pytest.approx(
        central_variance(dist, tuple(params)), rel=1e-7
    )


@pytest.mark.parametrize(
    "name, params",
    [
        ("LogLogistic", [10.0, 2.0]),
        ("LogLogistic", [10.0, 0.5]),
        ("BetaGeometric", [2.0, 3.0]),
        ("GeneralizedGamma", [0.0, 1.0, -0.6]),
    ],
)
def test_an_infinite_variance(name, params):
    assert getattr(sp, name).from_params(params).var() == np.inf


def test_an_event_at_a_known_time_has_no_variance():
    assert sp.ExactEventTime.from_params(3.3).var() == 0.0


def test_an_offset_and_a_share_at_0():
    # q var(X) + q (1 - q) (gamma + E[X])^2
    model = sp.Weibull.from_params([10.0, 1e8], gamma=5.0)
    assert model.var() == pytest.approx(1.6449340238174553e-14, rel=1e-11)
    model = sp.Gamma.from_params([1e16, 1e8], f0=1e-20)
    assert model.var() == pytest.approx(1.0, rel=1e-3)
    model = sp.Gamma.from_params([1e16, 1e8], f0=0.25)
    assert model.var() == pytest.approx(0.75 * 0.25 * 1e16, rel=1e-9)


@pytest.mark.parametrize("mean", [0.0, 1e4, 1e8])
def test_with_a_hazard_ratio(mean):
    # With a ratio of 2, the least of two normals: 1 - 1 / pi
    model = sp.Normal.from_params([mean, 1.0], hr=2.0)
    assert model.var() == pytest.approx(0.68169011381620933, rel=1e-8)


@pytest.mark.parametrize("mean", [0.0, 1e4, 1e8])
def test_of_a_custom_distribution(mean):
    gumbel = sp.CustomDistribution(
        "Own",
        lambda x, mu, sigma: anp.exp((x - mu) / sigma),
        ["mu", "sigma"],
        ((None, None), (0, None)),
        (-np.inf, np.inf),
    )
    model = gumbel.from_params([mean, 1.0])
    assert model.var() == pytest.approx(PI2 / 6, rel=1e-8)


@pytest.mark.parametrize("name, mean", [("Normal", 1e8), ("Logistic", 1e4)])
def test_the_predictive_variance_does_not_depend_on_the_mean(name, mean):
    # 4 for 0.786 for the Normal
    x = np.random.default_rng(1).normal(size=30)
    fit = getattr(sp, name).fit_bayes
    assert fit(mean + x).var() == pytest.approx(fit(x).var(), rel=1e-7)


@pytest.mark.parametrize("mean", [1e4, 1e6, 1e8])
@pytest.mark.parametrize("name", ["Normal", "Uniform", "GumbelLEV"])
def test_the_method_of_moments_far_from_0(name, mean):
    # A Uniform's ends came out at -2 and 3 for 0 and 1 (from 1e8), and
    # the others' search did not end
    rng = np.random.default_rng(5)
    x = mean + (rng.random(300) if name == "Uniform" else rng.gumbel(size=300))
    model = getattr(sp, name).fit(x, how="MOM")
    sd = x.std()
    assert model.mean() - mean == pytest.approx(x.mean() - mean, abs=1e-3 * sd)
    assert model.var() == pytest.approx(sd**2, rel=1e-3)


@pytest.mark.parametrize("start", [0.0, 1e3, 1e8])
def test_a_beta4_matches_its_four_moments_far_from_0(start):
    # From 1000 on the third and fourth lost their digits, and the search
    # stopped short, or did not end
    x = start + 3.0 * np.random.default_rng(8).beta(2, 5, 300)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        alpha, beta, a, b = sp.Beta4.fit(x, how="MOM").params
    mean, var, skew, excess = stats.beta.stats(
        alpha, beta, loc=a - start, scale=b - a, moments="mvsk"
    )
    x = x - start
    assert mean == pytest.approx(x.mean(), abs=1e-4)
    assert var == pytest.approx(x.var(), rel=1e-4)
    assert skew == pytest.approx(stats.skew(x), abs=1e-3)
    assert excess == pytest.approx(stats.kurtosis(x), abs=1e-3)


def test_an_unmatched_mean_far_from_0_is_told_from_the_samples():
    # "mean 1e+08 (the sample's is 1e+08)", in four digits
    x = 1e8 + np.random.default_rng(8).normal(size=300)
    with pytest.warns(UserWarning, match="did not match") as caught:
        model = sp.Exponential.fit(x, how="MOM", offset=True)
    found = re.search(r"mean (\S+) \(the sample's is (\S+)\)", str(caught[0]))
    ours, samples = map(float, found.groups())
    assert ours - 1e8 == pytest.approx(model.mean() - 1e8, abs=0.5)
    assert samples - 1e8 == pytest.approx(x.mean() - 1e8, abs=0.5)
    assert ours != samples


def test_moments_that_run_off_are_reported_without_numpys_warnings():
    x = 1e8 - np.abs(np.random.default_rng(8).normal(size=300)) ** 1.5
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sp.Weibull.fit(x, how="MOM", offset=True)
    assert [w.category for w in caught] == [UserWarning]
