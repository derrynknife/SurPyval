"""Proportional odds with covariates measured far from 0 (#2532): the odds
multiplier ``e^(beta'Z)`` passes the largest double, or falls below the
smallest, where the baseline makes up for it. The likelihood was ``nan``
there, and a search for a bound stopped short with no word."""

import autograd
import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.regression._likelihood import regression_neg_ll

X = [23.82777204150177, 31.38799777707429, 25.89165423069104,
     22.91845875265214, 22.078573702241574, 27.205631045162775,
     40.04893007876649, 26.10650432812986]  # fmt: skip
C = [0, 0, 0, 1, 0, 1, -1, 0]
Z = np.array([29.874002273686553, 30.094039536663022, 30.033839380013923,
              29.91502232157165, 29.97457425203685, 30.058637364421692,
              30.181250567766167, 30.071625047182508])  # fmt: skip


@pytest.mark.parametrize("middle", [0.0, 30.0, 60.0])
def test_a_bound_does_not_depend_on_where_the_covariate_is_measured(middle):
    """The upper bound was 23.517 for the covariate as given, and infinite
    in 0.36 with 60 taken from it, where the multiplier underflows."""
    model = sp.LogisticPO.fit(X, Z=(Z - middle)[:, None], c=C)
    np.testing.assert_allclose(
        model.param_cb("coef_0", method="lr"),
        [-0.55414507, 43.14679663],
        rtol=1e-6,
    )


# Every kind of row: failures, running, found failed, ranges, late entries,
# exits and windows
ROWS = dict(
    x=[25.0, 27.0, 29.0, 31.0, 26.0, 28.0, 30.0, [24.0, 26.5], [27.0, 27.5],
       26.0, 28.5, 27.0, 29.5],
    c=[0, 0, 0, 1, 1, -1, -1, 2, 2, 0, 0, 1, 0],
    tl=[-np.inf] * 9 + [22.0, 25.0, 24.0, -np.inf],
    tr=[np.inf] * 11 + [32.0, 31.0],
)  # fmt: skip
NEAR = np.linspace(-0.4, 0.5, 13)[[3, 7, 1, 9, 5, 11, 0, 2, 12, 8, 4, 10, 6]]


@pytest.mark.parametrize("coef", [0.8, 3.0, 24.0, -24.0, -3.0])
@pytest.mark.parametrize("middle", [30.0, 300.0, -300.0])
def test_likelihood_and_slopes_at_a_multiplier_of_any_size(coef, middle):
    """A Logistic baseline with its place moved by ``sigma beta m`` is the
    same model with ``m`` taken from the covariate: so are the log-likelihood
    and, by the chain rule, its slopes. ``beta m`` is up to 7200."""
    near = sp.LogisticPO.fit(Z=NEAR[:, None], **ROWS)
    far = sp.LogisticPO.fit(Z=(NEAR + 1e-9 * middle)[:, None], **ROWS)
    data = far.data
    for name in ("Z", "Z_o", "Z_r", "Z_l", "Z_i", "Z_t"):
        there = np.asarray(getattr(near.data, name))
        setattr(data, name, there + middle)

    def neg_ll(of):
        return lambda p: regression_neg_ll(sp.LogisticPO, of, *p)

    mu, sigma = 27.5, 1.3
    at = np.array([mu, sigma, coef])
    moved = np.array([mu - sigma * coef * middle, sigma, coef])
    value = neg_ll(near.data)(at)
    assert np.isfinite(value)
    np.testing.assert_allclose(neg_ll(data)(moved), value, rtol=1e-9)
    d_mu, d_sigma, d_coef = autograd.grad(neg_ll(data))(moved)
    found = [
        d_mu,
        d_sigma - coef * middle * d_mu,
        d_coef - sigma * middle * d_mu,
    ]
    wanted = autograd.grad(neg_ll(near.data))(at)
    np.testing.assert_allclose(
        found, wanted, rtol=1e-7, atol=1e-9 * abs(coef * middle)
    )


@pytest.mark.parametrize("name", ["Poisson", "Geometric"])
def test_counts_at_a_multiplier_of_any_size(name):
    """On a discrete baseline the chances of all counts add up to 1, and the
    log of each is that of ``df``."""
    fitter = sp.PO(getattr(sp, name))
    params = [40.0] if name == "Poisson" else [0.05]
    k = np.arange(1.0, 400.0)
    for coef in (0.5, 24.0, -24.0):
        # (a multiplier of e^(+-745) and further is 0 or infinite)
        z = np.full((k.size, 1), 31.5)
        log_p = fitter.log_df(k, z, *params, coef)
        log_s = fitter.log_sf(k, z, *params, coef)
        log_f = fitter.log_ff(k, z, *params, coef)
        assert not np.isnan(np.r_[log_p, log_s, log_f]).any()
        first = np.logaddexp(log_s[0], log_f[0])
        np.testing.assert_allclose(first, 0.0, atol=1e-12)
        total = np.logaddexp.reduce(np.r_[log_p[1:], log_s[-1], log_f[0]])
        np.testing.assert_allclose(total, 0.0, atol=1e-9)
