"""Likelihood-ratio bounds of an offset model whose region is a long ridge.

As the offset runs off below the data the scale and the shape follow it, and
the likelihood is nearly level. The searches stopped short of the region's
end there, by up to 2e-5 of the bound, and warned. Each end is held here to
an independent calculation: with the function held at the bound, the least
deviance over the other two parameters is the critical value.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import norm

import surpyval as surv
from surpyval._likelihood_ratio.search import critical_value

# 15 units each, 11 failed and the last four censored together
QUANTILE_80 = (
    "33.34 33.46 34.09 35.83 36.46 36.8 37.14 37.93 38.1 38.98 38.99 "
    "39.18 39.18 39.18 39.18"
)
SURVIVAL_99 = (
    "33.91 40.06 41.15 43.69 44.31 46.31 46.87 47.78 47.99 51.72 53.47 "
    "53.7 53.7 53.7 53.7"
)


def _held_deviance(model, x, c, t, p):
    """The least deviance of a LogNormal[offset] with ``F(t) = p``, over the
    log of the offset's gap to the first failure and the log of sigma."""
    first = x[c == 0].min()

    def nll(v):
        gap, sigma = np.exp(v)
        offset = first - gap
        if not t > offset or not np.all(x > offset):
            return 1e9
        mu = np.log(t - offset) - sigma * norm.ppf(p)
        y = np.log(x - offset)
        z = (y - mu) / sigma
        return -np.where(
            c == 0, norm.logpdf(z) - np.log(sigma) - y, norm.logsf(z)
        ).sum()

    spread = np.ptp(x)
    found = []
    for gap in (0.1, 1.0, 10.0, 100.0):
        start = np.log([gap * spread, 0.3 / (0.5 + gap)])
        for _ in range(3):
            best = minimize(
                nll,
                start,
                method="Nelder-Mead",
                options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 4000},
            )
            start = best.x
        found.append(best.fun)
    return 2.0 * (min(found) - model.neg_ll())


def _fit(data):
    x = np.array(data.split(), dtype=float)
    c = np.array([0] * 11 + [1] * 4)
    return x, c, surv.LogNormal.fit(x, c=c, offset=True)


def _quiet(call):
    """The one bound ``call`` returns, which must be confirmed."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        end = float(np.ravel(call())[0])
    assert not [w for w in caught if "not confirmed" in str(w.message)]
    return end


def test_a_quantile_whose_end_is_far_along_the_ridge():
    x, c, model = _fit(QUANTILE_80)
    kwds = {"alpha_ci": 0.1, "bound": "upper"}
    end = _quiet(lambda: model.quantile_cb(0.05, method="lr", **kwds))
    deviance = _held_deviance(model, x, c, end, 0.05)
    assert deviance == pytest.approx(critical_value(**kwds), abs=2e-6)


def test_a_survival_whose_end_is_far_along_the_ridge():
    x, c, model = _fit(SURVIVAL_99)
    kwds = {"alpha_ci": 0.005, "bound": "upper"}
    end = _quiet(lambda: model.cb([40.494541], method="lr", **kwds))
    deviance = _held_deviance(model, x, c, 40.494541, 1.0 - end)
    assert deviance == pytest.approx(critical_value(**kwds), abs=2e-6)
