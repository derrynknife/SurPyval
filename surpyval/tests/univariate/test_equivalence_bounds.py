"""The likelihood-ratio and bootstrap bounds of an EquivalenceModel
(#1633), each checked against its definition.

- With an Exponential life on the combined clock the profile
  log-likelihood is closed form in each parameter's direction: at fixed
  ``k``, ``lambda(k) = d / sum T(k)``, so ``l_p(k) = d log lambda(k) - d +
  sum log(1 + k rho)`` over the failures; at fixed ``lambda`` it is a
  concave function of ``k`` alone. The likelihood-ratio bound is the root
  of ``2 (l_hat - l_p) = chi2_1(0.95)`` (Cox & Hinkley 1974, section 9.3),
  solved here on its own.
- The bound on ``sf(x) = exp(-lambda x)`` is that on ``lambda`` mapped
  (the likelihood-ratio interval is invariant to a monotone function:
  Pawitan 2001, section 2.3), as is the life ``-log(1 - p) / lambda``.
- The profile bound on ``k`` is the one the model gave before it moved
  onto the one front door (values recorded from ``origin/dev`` at
  c15e0f4, by root finding on the exact profile, the distribution's own
  fit at fixed ``k``).
- The bootstrap refits are the model refitted to the case resamples the
  engine draws.
"""

import types
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import chi2

import surpyval as sp
from surpyval._bootstrap import percentile_interval
from surpyval.univariate._equivalence_bounds import _params, _resampling
from surpyval.univariate.equivalence import _Data
from surpyval.utils.rng import as_generator

CRIT = chi2.ppf(0.95, 1)


@pytest.fixture(scope="module")
def exponential():
    rng = np.random.default_rng(7)
    n = 120
    rate = rng.choice([0.05, 0.2, 1.0], n)
    h = rng.exponential(500.0, n) / (1 + 4.0 * rate)
    s = rate * h
    c = (rng.uniform(size=n) < 0.2).astype(int)
    return sp.ExponentialEquivalence.fit(h, s, c=c), h, s, c


def _closed_form(h, s, c):
    """The profile bounds on ``k`` and ``lambda``, by root finding on the
    closed-form profiles."""
    d = int(np.sum(c == 0))
    rho = (s / h)[c == 0]

    def at(lam, k):
        return (
            d * np.log(lam) - lam * np.sum(h + k * s) + np.log1p(k * rho).sum()
        )

    def in_k(k):
        return at(d / np.sum(h + k * s), k)

    def in_lam(lam):
        res = minimize_scalar(
            lambda k: -at(lam, k),
            bounds=(0.0, 1e3),
            method="bounded",
            options=dict(xatol=1e-12),
        )
        return -res.fun

    k_hat = minimize_scalar(
        lambda k: -in_k(k),
        bounds=(1e-9, 100.0),
        method="bounded",
        options=dict(xatol=1e-12),
    ).x
    l_hat = in_k(k_hat)
    lam_hat = d / np.sum(h + k_hat * s)

    def root(f, a, b, xtol):
        return brentq(lambda v: 2 * (l_hat - f(v)) - CRIT, a, b, xtol=xtol)

    k = [root(in_k, 1e-9, k_hat, 1e-14), root(in_k, k_hat, 1e4, 1e-14)]
    lam = [
        root(in_lam, 0.3 * lam_hat, lam_hat, 1e-16),
        root(in_lam, lam_hat, 3 * lam_hat, 1e-16),
    ]
    return np.array(k), np.array(lam)


def test_lr_is_the_closed_form_profile(exponential):
    model, h, s, c = exponential
    k, lam = _closed_form(h, s, c)
    np.testing.assert_allclose(model.param_cb("k", method="lr"), k, rtol=1e-6)
    np.testing.assert_allclose(
        model.param_cb("failure_rate", method="lr"), lam, rtol=1e-6
    )
    x = np.array([100.0, 300.0])
    np.testing.assert_allclose(
        model.cb(x, method="lr"), np.exp(-np.outer(x, lam[::-1])), rtol=1e-6
    )
    np.testing.assert_allclose(
        model.cb(x, on="Hf", method="lr"), np.outer(x, lam), rtol=1e-6
    )
    np.testing.assert_allclose(
        model.cb_at_usage(x, 0.0, method="lr"), model.cb(x, method="lr")
    )
    p = np.array([0.1, 0.3])
    life = -np.log1p(-p)[:, None] / lam[::-1]
    np.testing.assert_allclose(
        model.quantile_cb_at_usage(p, 0.0, method="lr"), life, rtol=1e-6
    )
    # one side at alpha is the two-sided bound at 2 alpha
    assert model.param_cb("k", method="lr", bound="upper") == pytest.approx(
        model.param_cb("k", method="lr", alpha_ci=0.1)[1], rel=1e-8
    )


def _fleet():
    rng = np.random.default_rng(1)
    rate = rng.choice([0.02, 0.1, 0.5], 300)
    hours = 2000 * rng.weibull(2.0, 300) / (1 + 10 * rate)
    return hours, rate * hours


def test_k_is_as_before_it_moved_onto_the_front_door():
    # origin/dev c15e0f4, EquivalenceModel._k_lr_bound
    h, s = _fleet()
    model = sp.WeibullEquivalence.fit(h, s)
    np.testing.assert_allclose(
        model.param_cb("k", method="lr"), [7.98898199, 12.11594134], rtol=1e-7
    )
    assert model.param_cb("k", method="lr", bound="lower") == pytest.approx(
        8.263799971353084, rel=1e-7
    )
    assert model.param_cb("k", method="lr", bound="upper") == pytest.approx(
        11.71215489088732, rel=1e-7
    )
    rng = np.random.default_rng(1)
    rng.choice([0.02, 0.1, 0.5], 300)
    rng.weibull(2.0, 300)
    rate = s / h
    other = 2000 * rng.weibull(2.0, 300)
    near_zero = sp.WeibullEquivalence.fit(other, rate * other)
    np.testing.assert_allclose(
        near_zero.param_cb("k", method="lr"), [0.0, 0.37460791], atol=1e-8
    )
    assert near_zero.param_cb(
        "k", method="lr", bound="upper"
    ) == pytest.approx(0.3261178755482376, rel=1e-7)


def test_k_cannot_be_zero_where_a_failure_has_no_main_clock_age():
    # A unit failed at 0 hours: k = 0 is impossible (its likelihood is 0
    # there), so the lower bound is where the profile reaches the
    # critical value, above 0.
    h, s = _fleet()
    h, s = np.r_[0.0, h], np.r_[3.0, s]
    model = sp.WeibullEquivalence.fit(h, s)
    lo, hi = model.param_cb("k", method="lr")
    assert 0 < lo < model.k < hi


def test_bootstrap_refits_are_the_case_resamples_refitted():
    h, s = _fleet()
    model = sp.WeibullEquivalence.fit(h[:60], s[:60])
    rs = _resampling(model)
    rng = as_generator(4)
    ks = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(25):
            ks.append(rs.refit(rs.draw(rng)).k)
        ours = model.param_cb(
            "k", method="bootstrap", n_boot=25, random_state=4
        )
    np.testing.assert_allclose(
        ours, percentile_interval(np.array(ks)[:, None], 0.05)[0]
    )


def test_a_refit_whose_k_runs_off_is_at_its_limit():
    fit = types.SimpleNamespace(
        params=np.array([10.0, 2.0, 3e10]), maximum="no finite maximum"
    )
    np.testing.assert_array_equal(_params(fit), [10.0, 2.0, np.inf])
    fit.maximum = "verified"
    np.testing.assert_array_equal(_params(fit), [10.0, 2.0, 3e10])


def test_a_resample_that_cannot_identify_k_is_refused():
    d = _Data(
        np.array([10.0, 20.0, 30.0, 40.0]),
        np.array([1.0, 2.0, 6.0, 8.0]),
        np.zeros(4),
    )
    # rows 0 and 1 have the one rate 0.1
    with pytest.raises(ValueError, match="same rate"):
        d.resample(np.array([2, 2, 0, 0]))
    sub = d.resample(np.array([1, 0, 3, 0]))
    np.testing.assert_array_equal(sub.n, [1.0, 3.0])
    np.testing.assert_array_equal(sub.h, [10.0, 30.0])


def test_refusals_say_why_and_what_to_do():
    model = sp.WeibullEquivalence.from_params([2000.0, 2.0, 10.0])
    for method in ("lr", "bootstrap", "bca"):
        with pytest.raises(ValueError, match="need the data.*method='wald'"):
            model.cb_at_usage(500.0, 0.1, method=method)
    with pytest.raises(ValueError, match="no exact bound"):
        model.quantile_cb_at_usage(0.1, 0.1, method="exact")


def test_a_fit_with_no_finite_maximum_has_no_lr_or_bootstrap_bound():
    h, s = _fleet()
    model = sp.WeibullEquivalence.fit(h, s)
    model.maximum = "no finite maximum"
    for method in ("lr", "bootstrap", "bca"):
        with pytest.raises(ValueError, match="finite maximum.*alone"):
            model.param_cb("k", method=method)


def test_a_one_sided_bootstrap_sf_bound_is_the_hf_bound_mapped():
    h, s = _fleet()
    model = sp.WeibullEquivalence.fit(h[:80], s[:80])
    kw = dict(n_boot=30, random_state=2)
    x = [1000.0, 2000.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for kind in ("bootstrap", "bca"):
            lower = model.cb_at_usage(x, 0.1, bound="lower", method=kind, **kw)
            upper_h = model.cb_at_usage(
                x, 0.1, on="Hf", bound="upper", method=kind, **kw
            )
            np.testing.assert_allclose(lower, np.exp(-upper_h))
            both = model.cb_at_usage(x, 0.1, alpha_ci=0.1, method=kind, **kw)
            np.testing.assert_allclose(lower, both[..., 0])
