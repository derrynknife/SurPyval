"""The likelihood-ratio and bootstrap bounds of ExcessHazard (#1633),
checked against their definitions.

With no population hazard (a rate table of zeros), one interval and a
binary covariate, the excess hazard model is two exponential groups,
rates ``r`` and ``r e^beta``, and every profile likelihood is closed
form: at fixed ``beta``, ``r(beta) = d / (T0 + e^beta T1)``; at fixed
``r``, ``e^beta = d1 / (r T1)``; group 1's rate ``r e^beta`` has the
profile ``d1 log l - l T1`` (group 0's part is maximised apart). The
likelihood-ratio bound is the root of ``2 (l_hat - l_p) = chi2_1(0.95)``
(Cox & Hinkley 1974, section 9.3), solved here on its own.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.stats import chi2

import surpyval as sp
from surpyval._bootstrap import percentile_interval
from surpyval.univariate.relative._excess_bounds import _resampling
from surpyval.utils.rng import as_generator

CRIT = chi2.ppf(0.95, 1)


@pytest.fixture(scope="module")
def two_groups():
    rng = np.random.default_rng(3)
    n = 80
    Z = rng.binomial(1, 0.5, n)
    t = rng.exponential(1 / (0.2 * np.exp(0.6 * Z)))
    x = np.minimum(t, 6.0)
    c = (t > 6.0).astype(int)
    table = sp.RateTable([0.0], ages=[0])
    model = sp.ExcessHazard.fit(
        x, Z, c=c, rate_table=table, age=np.full(n, 50.0)
    )
    return model, x, c, Z


def _roots(profile, hat, lo, hi):
    return np.array(
        [
            brentq(lambda v: 2 * (profile(hat) - profile(v)) - CRIT, lo, hat),
            brentq(lambda v: 2 * (profile(hat) - profile(v)) - CRIT, hat, hi),
        ]
    )


def test_lr_is_the_closed_form_profile(two_groups):
    model, x, c, Z = two_groups
    d0 = np.sum((c == 0) & (Z == 0))
    d1 = np.sum((c == 0) & (Z == 1))
    T0, T1 = x[Z == 0].sum(), x[Z == 1].sum()
    d = d0 + d1

    def in_beta(b):
        r = d / (T0 + np.exp(b) * T1)
        return d * np.log(r) + d1 * b - d

    def in_rate(r):
        eb = d1 / (r * T1)
        return d * np.log(r) + d1 * np.log(eb) - r * (T0 + eb * T1)

    def group_one(lam):
        return d1 * np.log(lam) - lam * T1

    b_hat = np.log((d1 / T1) / (d0 / T0))
    r_hat = d0 / T0
    beta = _roots(in_beta, b_hat, b_hat - 5, b_hat + 5)
    rate = _roots(in_rate, r_hat, r_hat / 5, r_hat * 5)
    one = _roots(group_one, d1 / T1, d1 / T1 / 5, d1 / T1 * 5)
    np.testing.assert_allclose(model.params, [r_hat, b_hat], rtol=1e-6)
    np.testing.assert_allclose(
        model.param_cb("coef_0", method="lr"), beta, rtol=1e-6
    )
    np.testing.assert_allclose(
        model.param_cb("rate_0", method="lr"), rate, rtol=1e-6
    )
    t = np.array([1.0, 4.0])
    np.testing.assert_allclose(
        model.cb(t, [0], on="Hf", method="lr"), np.outer(t, rate), rtol=1e-6
    )
    np.testing.assert_allclose(
        model.cb(t, [1], on="Hf", method="lr"), np.outer(t, one), rtol=1e-6
    )
    np.testing.assert_allclose(
        model.cb(t, [1], method="lr"),
        np.exp(-np.outer(t, one[::-1])),
        rtol=1e-6,
    )
    # one side at alpha is the two-sided end at 2 alpha; sf's lower is
    # Hf's upper
    lower = model.cb(t, [1], bound="lower", method="lr")
    np.testing.assert_allclose(
        lower, model.cb(t, [1], alpha_ci=0.1, method="lr")[:, 0], rtol=1e-8
    )


def test_bootstrap_refits_are_the_case_resamples_refitted(two_groups):
    model = two_groups[0]
    data = model._data
    rs = _resampling(model)
    rng = as_generator(5)
    betas = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(25):
            counts = rs.draw(rng).counts
            keep = counts > 0
            refit = sp.ExcessHazard.fit(
                data.x[keep],
                data.Z[keep],
                c=data.c[keep],
                n=counts[keep],
                rate_table=model.rate_table,
                age=data.age[keep],
                breaks=model.breaks,
            )
            betas.append(refit.params[1])
        ours = model.param_cb(
            "coef_0", method="bootstrap", n_boot=25, random_state=5
        )
    np.testing.assert_allclose(
        ours, percentile_interval(np.array(betas)[:, None], 0.05)[0]
    )


def test_one_sided_bootstrap_sf_is_the_hf_bound_mapped(two_groups):
    model = two_groups[0]
    kw = dict(n_boot=30, random_state=2)
    t = [1.0, 4.0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for kind in ("bootstrap", "bca"):
            lower = model.cb(t, [1], bound="lower", method=kind, **kw)
            upper_h = model.cb(
                t, [1], on="Hf", bound="upper", method=kind, **kw
            )
            np.testing.assert_allclose(lower, np.exp(-upper_h))
            both = model.cb(t, [1], alpha_ci=0.1, method=kind, **kw)
            np.testing.assert_allclose(lower, both[:, 0])


def test_refusals_say_why_and_what_to_do(two_groups):
    model = two_groups[0]
    restored = sp.ExcessHazard.from_dict(model.to_dict())
    for method in ("lr", "bootstrap", "bca"):
        with pytest.raises(ValueError, match="need the data.*method='wald'"):
            restored.param_cb("coef_0", method=method)
    with pytest.raises(ValueError, match="no exact bound"):
        model.cb([1.0], [0], method="exact")
    runaway = sp.ExcessHazard.from_dict(model.to_dict())
    runaway._data = model._data
    runaway.maximum = "no finite maximum"
    with pytest.raises(ValueError, match="finite maximum.*refit"):
        runaway.cb([1.0], [0], method="lr")


def test_a_resample_that_cannot_estimate_a_coefficient_is_left_out():
    # Two units with z = 1: in a resample that draws neither, z is
    # constant and coef_0 has no estimate. Such a resample is left out
    # and counted, not read as coef_0 = 0 (its curves at z = 1 would be
    # the baseline's).
    rng = np.random.default_rng(4)
    n = 60
    z = np.zeros(n)
    z[:2] = 1
    Z = np.column_stack([z, rng.normal(size=n)])
    t = rng.exponential(5, n)
    x = np.minimum(t, 6.0)
    c = (t > 6.0).astype(int)
    c[:2] = 0
    table = sp.RateTable([0.01, 0.03], ages=[0, 70])
    model = sp.ExcessHazard.fit(
        x, Z, c=c, rate_table=table, age=np.full(n, 50.0), breaks=4
    )
    with pytest.warns(UserWarning, match=r"of the 100 bootstrap refits"):
        lo, hi = model.param_cb(
            "coef_0", method="bootstrap", n_boot=100, random_state=1
        )
    assert lo < model.params[4] < hi
    fits = model._refit_bounds.refits(100, 1)
    assert fits.failed > 0
    assert all(np.all(np.isfinite(f.coef)) for f in fits.fits)
