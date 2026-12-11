"""The empirical-likelihood bounds of a Kaplan-Meier fit's restricted mean
and mean, ``rmst(..., method='lr')`` and ``mean_cb(..., method='lr')``
(#1649).

The statistic is the censored-data empirical likelihood ratio of the mean
``int g dF`` (Zhou, "A Wilks theorem for the censored empirical
likelihood of several means", University of Kentucky technical note,
undated, Theorem 1), ``g(t) = min(t, tau)`` for the
restricted mean and ``g(t) = t`` for the mean. Reference values from R's
emplik (``el.cen.EM2``, ``el.test``), by
``scripts/reference/reference_r_empirical_likelihood_mean.R`` (R 4.3.3,
survival 3.5.8, emplik 1.3.3), recorded below with their source.
"""

import warnings
from unittest import mock

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import brentq
from scipy.stats import chi2

import surpyval as sp
from surpyval.univariate.nonparametric import _empirical_likelihood as el

Q95 = chi2.isf(0.05, 1)

# survival::aml, all 23 units (status 1 an event).
AML_T = [9, 13, 13, 18, 23, 28, 31, 34, 45, 48, 161]
AML_T += [5, 5, 8, 8, 12, 16, 23, 27, 30, 33, 43, 45]
AML_S = [1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0]
AML_S += [1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1]

# el.cen.EM2(aml$time, aml$status, fun = function(t) pmin(t, 40), mu,
# maxit = 20000)$`-2LLR` (unchanged at maxit = 10000).
AML_LLR = {
    15: 15.118117779535822,
    20: 3.7024151202918603,
    25: 0.0078553666431986358,
    30: 3.4124091414971502,
    35: 17.988594320126822,
}
# summary(survfit(...), rmean = 40)$table[["rmean"]]
AML_RMST40 = 25.239475500345065
# The values with -2LLR = qchisq(0.95, 1), by uniroot to 1e-10.
AML_LOWER, AML_UPPER = 19.903734816880931, 30.270530411881808

# Twelve units, the last an event (the Kaplan-Meier reaches 0): the mean.
TWELVE_X = [2, 3, 5, 6, 8, 9, 11, 13, 14, 17, 19, 22]
TWELVE_D = [1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1]
# el.cen.EM2(x, d, fun = function(t) t, mu, maxit = 20000)$`-2LLR`.
TWELVE_LLR = {
    8: 6.6429586075823508,
    10: 2.2763164928630317,
    12: 0.2690484658871668,
    14: 0.18124160834859282,
    16: 1.8818632861989713,
}
# sum(WKM(x, d)$times * WKM(x, d)$jump)
TWELVE_MEAN = 13.091666666666667
# The values with -2LLR = qchisq(0.95, 1), by uniroot to 1e-10.
TWELVE_LOWER, TWELVE_UPPER = 9.1337013376036058, 17.174420493327979


def _aml():
    return sp.KaplanMeier.fit(AML_T, c=1 - np.array(AML_S))


def _twelve():
    return sp.KaplanMeier.fit(TWELVE_X, c=1 - np.array(TWELVE_D))


@pytest.mark.parametrize("mu, expected", sorted(AML_LLR.items()))
def test_restricted_mean_statistic_is_emplik_el_cen_em2(mu, expected):
    g, d, after = _aml()._mean_blocks(40.0)
    assert_allclose(el.mean_llr(g, d, after, mu), expected, rtol=1e-10)


def test_restricted_mean_interval_is_emplik_el_cen_em2():
    res = _aml().rmst(tau=40, method="lr")
    assert_allclose(res["rmst"], AML_RMST40, rtol=1e-14)
    # (uniroot's tolerance on the reference, 1e-10)
    assert_allclose(
        [res["lower"], res["upper"]], [AML_LOWER, AML_UPPER], atol=1e-9
    )
    assert_allclose(
        _aml().mean_cb(tau=40, method="lr"),
        [AML_LOWER, AML_UPPER],
        atol=1e-9,
    )


@pytest.mark.parametrize("mu, expected", sorted(TWELVE_LLR.items()))
def test_mean_statistic_is_emplik_el_cen_em2(mu, expected):
    model = _twelve()
    assert_allclose(model.mean(), TWELVE_MEAN, rtol=1e-14)
    g, d, after = model._mean_blocks(22.0)
    assert_allclose(el.mean_llr(g, d, after, mu), expected, rtol=1e-10)


def test_mean_interval_is_emplik_el_cen_em2():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # (the estimate reaches 0)
        lower, upper = _twelve().mean_cb(method="lr")
    assert_allclose([lower, upper], [TWELVE_LOWER, TWELVE_UPPER], atol=1e-9)


def test_far_from_the_estimate_it_is_the_constrained_maximum():
    # The root of sum w (g - theta) alone (emplik's el.cen.kmc1d) is not
    # the maximum here: its masses sum to 0.83. el.cen.EM2(x = 1:8, d =
    # c(1,0,1,1,0,1,1,0), fun = function(t) pmin(t, 6), mu = 1.5, maxit =
    # 5000)$`-2LLR` is 23.00897.
    model = sp.KaplanMeier.fit(
        [1, 2, 3, 4, 5, 6, 7, 8], c=[0, 1, 0, 0, 1, 0, 0, 1]
    )
    g, d, after = model._mean_blocks(6.0)
    assert_allclose(el.mean_llr(g, d, after, 1.5), 23.00897, atol=5e-6)
    lam = el._mean_multiplier(g, d, after, 1.5)
    mass, _ = el._mean_fit(g, d, after, lam, 1.5)
    assert_allclose([mass.sum(), mass @ g], [1.0, 1.5], rtol=1e-12)


def _owen(y, mu):
    """Owen's (1988) empirical likelihood ratio of a mean, complete data:
    2 sum log(1 + lam (y - mu)), lam the root of sum (y - mu) / (1 + lam
    (y - mu))."""
    z = np.asarray(y, float) - mu
    lo, hi = -1.0 / z.max(), -1.0 / z.min()
    span = hi - lo
    lam = brentq(
        lambda t: np.sum(z / (1 + t * z)),
        lo + 1e-12 * span,
        hi - 1e-12 * span,
        xtol=1e-15,
    )
    return 2.0 * np.sum(np.log1p(lam * z))


OWEN_Y = [1.2, 3.4, 2.2, 5.1, 0.7, 4.4, 2.9, 3.3]
# el.test(OWEN_Y, mu)$`-2LLR` (emplik 1.3.3).
OWEN_LLR = {
    2.0: 3.3298674229607323,
    2.5: 0.64487085066500172,
    3.5: 1.5025002725616776,
    4.0: 5.2892938742487452,
}


@pytest.mark.parametrize("mu", [2.0, 2.5, 3.5, 4.0])
def test_with_no_censoring_it_is_owens_empirical_likelihood(mu):
    model = sp.KaplanMeier.fit(OWEN_Y)
    g, d, after = model._mean_blocks(max(OWEN_Y))
    value = el.mean_llr(g, d, after, mu)
    assert_allclose(value, _owen(OWEN_Y, mu), rtol=1e-10)
    assert_allclose(value, OWEN_LLR[mu], rtol=1e-10)


def test_zero_at_the_estimate_and_one_value_when_g_is_constant():
    model = _aml()
    g, d, after = model._mean_blocks(40.0)
    assert el.mean_llr(g, d, after, model.mean(tau=40)) < 1e-20
    # A tau before the first event: every unit's min(t, tau) is tau, an
    # interval of one value, without a warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = model.rmst(tau=4.0, method="lr")
    assert res["lower"] == res["upper"] == res["rmst"] == 4.0


def test_an_end_reached_is_the_bound_with_a_warning():
    g, d, after = _aml()._mean_blocks(40.0)
    lower, upper, edges = el.mean_bounds(g, d, after, np.inf)
    assert (lower, upper, edges) == (g.min(), g.max(), ["lower", "upper"])
    with mock.patch.object(
        el, "mean_bounds", return_value=(5.0, 30.0, ["lower"])
    ):
        with pytest.warns(UserWarning, match="reached the lower end"):
            assert _aml().rmst(tau=40, method="lr")["lower"] == 5.0


def test_tau_as_the_wald():
    model = _aml()
    # tau left out: the largest time, with the warning mean_cb gives
    with pytest.warns(UserWarning, match="mean_cb"):
        cb = model.mean_cb(method="lr")
    res = model.rmst(tau=161.0, method="lr")
    np.testing.assert_array_equal(cb, [res["lower"], res["upper"]])
    with pytest.raises(ValueError, match="past the largest observed time"):
        model.rmst(tau=200.0, method="lr")


@pytest.mark.parametrize(
    "make, match",
    [
        (lambda: sp.NelsonAalen.fit(AML_T), "not the Nelson-Aalen"),
        (
            lambda: sp.FlemingHarrington.fit(AML_T),
            "not the Fleming-Harrington",
        ),
        (
            lambda: sp.KaplanMeier.fit([2, 3, 4, 5, 6], tl=[1, 0, 2, 0, 0]),
            "these data are truncated",
        ),
        (
            lambda: sp.KaplanMeier.fit(AML_T, w=np.linspace(1, 2, 23)),
            "weighted",
        ),
        (
            lambda: sp.NonParametric.from_dict(_aml().to_dict()),
            "does not carry",
        ),
    ],
)
def test_refusals_say_why_and_what_to_use(make, match):
    model = make()
    for call in (
        lambda: model.mean_cb(tau=20, method="lr"),
        lambda: model.rmst(tau=20, method="lr"),
    ):
        with pytest.raises(ValueError, match=match) as error:
            call()
        assert "Use method='wald'" in str(error.value)


def test_counts_are_the_same_as_their_rows():
    # A unit with n = 3 is three rows: the blocks, and so the statistic,
    # are the same (checked against an independent maximiser by review).
    x = [2.0, 3.0, 5.0, 6.0, 8.0, 9.0]
    c = [0, 1, 0, 0, 1, 1]
    n = [3, 1, 2, 1, 2, 2]
    counted = sp.KaplanMeier.fit(x, c=c, n=n)
    rows = sp.KaplanMeier.fit(np.repeat(x, n), c=np.repeat(c, n))
    for a, b in zip(counted._mean_blocks(7.0), rows._mean_blocks(7.0)):
        np.testing.assert_array_equal(a, b)
    assert_allclose(
        [counted.rmst(tau=7.0, method="lr")[k] for k in ("lower", "upper")],
        [rows.rmst(tau=7.0, method="lr")[k] for k in ("lower", "upper")],
        rtol=1e-14,
    )


def test_no_event_is_the_one_value_tau():
    # Every unit outlives tau in every distribution the data allow (the
    # Wald interval is [tau, tau] too).
    model = sp.KaplanMeier.fit([1.0, 2.0, 3.0], c=[1, 1, 1])
    res = model.rmst(tau=2.5, method="lr")
    assert res["lower"] == res["upper"] == 2.5


def test_refusals_name_the_bound_called_and_a_fit_that_takes_it():
    na = sp.NelsonAalen.fit(AML_T, c=1 - np.array(AML_S))
    with pytest.raises(
        ValueError,
        match=r"fit a KaplanMeier to the same data and use its rmst\(",
    ):
        na.rmst(tau=20, method="lr")
    turnbull = sp.Turnbull.fit(
        [1, 2, 3, 4, 5, 6, 7, 8], c=[-1, 1, -1, 1, -1, -1, 1, -1]
    )
    with pytest.raises(ValueError) as error:
        turnbull.rmst(tau=5, method="lr")
    assert "KaplanMeier" not in str(error.value)
    assert "Use method='wald'" in str(error.value)
