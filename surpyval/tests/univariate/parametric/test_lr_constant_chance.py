"""Likelihood-ratio bounds on the quantiles of go/no-go data that are
infinite. They were 1e300, 5e34 or -3.7e30: where a search gave up."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scipy.special import log_expit
from scipy.stats import chi2, norm

import surpyval as sp
from surpyval.test_planning import sensitivity_fit

X = np.arange(1.0, 9.0)
#: Responses in no clear order, in a clearer one, and in a clear one.
RESPONSES = {
    "none": [0, 1, 0, 1, 0, 1, 0, 1],
    "some": [0, 0, 1, 0, 1, 0, 1, 1],
    "clear": [0, 0, 0, 1, 0, 1, 1, 1],
}
LOG_F = {"Normal": norm.logcdf, "Logistic": log_expit}
Z_P = {"Normal": norm.ppf, "Logistic": lambda p: np.log(p / (1 - p))}


def _deviance(family, x, y, n, p, quantile):
    """By how much twice the log-likelihood falls from its best where the
    quantile at ``p`` is held at ``quantile``, over the slope ``b >= 0`` of
    ``F(z_p + b (x - quantile))``."""

    def neg_ll(b, a):
        z = a + b * x
        return -np.sum(
            n * np.where(y == 1, LOG_F[family](z), LOG_F[family](-z))
        )

    def least(f, high):
        grid = np.r_[0.0, np.geomspace(1e-9, 1.0, 400)] * high
        k = int(np.argmin([f(b) for b in grid]))
        ends = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
        found = minimize_scalar(
            f, bounds=ends, method="bounded", options={"xatol": 1e-14 * high}
        )
        return min(found.fun, f(grid[k]))

    z_p = Z_P[family](p)
    far = max(1.0, abs(quantile))
    held = least(lambda b: neg_ll(b, z_p - b * quantile), 60.0 / far)
    fit = getattr(sp, family).fit(x, c=np.where(y == 1, -1, 1), n=n)
    return 2.0 * (held - fit.neg_ll())


@pytest.mark.parametrize("n", [1, 2, 4])
@pytest.mark.parametrize("which", RESPONSES)
@pytest.mark.parametrize("family", ["Normal", "Logistic"])
def test_an_end_is_infinite_where_the_region_has_none(family, which, n):
    y, n = np.array(RESPONSES[which]), np.full(8, n)
    model = sensitivity_fit(X, y, n=n, distribution=getattr(sp, family))
    crit = chi2.ppf(0.95, 1)
    probs = [0.1, 0.3, 0.5, 0.9]
    bounds = model.quantile_cb(probs, method="lr")
    for p, ends in zip(probs, bounds):
        for end, sign in zip(ends, (-1, 1)):
            if np.isinf(end):
                assert end == sign * np.inf
                # the region goes on, however far out
                assert _deviance(family, X, y, n, p, sign * 1e9) < crit
            else:
                assert abs(end) < 1e6
                at = _deviance(family, X, y, n, p, end)
                assert at == pytest.approx(crit, abs=1e-3)
                assert _deviance(family, X, y, n, p, sign * 1e9) > crit


@pytest.mark.parametrize("family", ["Normal", "Logistic"])
def test_the_median_the_mean_and_mu_have_the_same_ends(family):
    y = np.array(RESPONSES["some"])
    model = sensitivity_fit(X, y, distribution=getattr(sp, family))
    mu = model.param_cb("mu", method="lr")
    np.testing.assert_array_equal(mu, [-np.inf, np.inf])
    np.testing.assert_array_equal(model.quantile_cb(0.5, method="lr"), mu)
    np.testing.assert_array_equal(model.mean_cb(method="lr"), mu)
    with warnings.catch_warnings():
        # (what is known needs no check of the search's)
        warnings.simplefilter("error")
        model.quantile_cb([0.1, 0.5, 0.9], method="lr")
    # one side at a time, at the level at which it is the two-sided one's
    for bound, end in (("lower", -np.inf), ("upper", np.inf)):
        one = model.quantile_cb(0.5, 0.025, bound, method="lr")
        assert one == end


@pytest.mark.parametrize("family", ["LogNormal", "LogLogistic", "Weibull"])
def test_a_life_is_bounded_by_0_and_infinity(family):
    c = np.where(np.array(RESPONSES["none"]) == 1, -1, 1)
    model = getattr(sp, family).fit(X, c=c)
    low, middle, high = model.quantile_cb([0.01, 0.5, 0.99], method="lr")
    np.testing.assert_array_equal(middle, [0.0, np.inf])
    assert low[0] == 0.0 and 0 < low[1] < 8
    assert high[1] == np.inf and 1 < high[0] < np.inf


def test_other_data_and_a_sigma_that_is_held_are_as_they_were():
    # (with a failure age, or sigma known, the chance is not constant)
    seen = sp.Normal.fit([1.0, 2.0, 3.0, 4.0], c=[0, 1, -1, 0])
    c = np.where(np.array(RESPONSES["none"]) == 1, -1, 1)
    held = sp.Normal.fit(X, c=c, fixed={"sigma": 2.0})
    for model in (seen, held):
        assert np.all(np.abs(model.quantile_cb(0.5, method="lr")) < 100)
