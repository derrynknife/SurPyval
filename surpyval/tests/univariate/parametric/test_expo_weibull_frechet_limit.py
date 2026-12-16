"""The ExpoWeibull's limit as ``mu`` grows, the Frechet, is a ``LimitFit``.

As ``mu`` grows with ``alpha`` and ``beta`` falling, the ExpoWeibull tends
to a Frechet (``log(x)`` largest extreme value). Its members come as near
it as any, so where its deviance is below the critical value a band takes
its bound where that is more extreme (``_lr_widen``), as the
NegativeBinomial's shifted Poisson is taken.
"""

import math
import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import chi2

from surpyval.tests.conformance.registry import CASE_BY_NAME
from surpyval.univariate.parametric.distributions.expo_weibull import (
    _Frechet,
)

MU, SIGMA = 1.3, 0.4
X = np.array([0.05, 0.5, 2.0, 7.0, 60.0])


def _closed(x):
    # F(x) = exp(-(x / a)^-k), scale a = e^mu, shape k = 1 / sigma
    a, k = math.exp(MU), 1.0 / SIGMA
    z = (x / a) ** -k
    F = math.exp(-z)
    f = k / x * z * F
    return {
        "ff": F,
        "sf": 1.0 - F,
        "df": f,
        "hf": f / (1.0 - F),
        "Hf": -math.log1p(-F),
    }


@pytest.mark.parametrize("name", ["ff", "sf", "df", "hf", "Hf"])
def test_frechet_functions_are_the_closed_forms(name):
    got = getattr(_Frechet, name)(X, MU, SIGMA)
    want = [_closed(float(x))[name] for x in X]
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_frechet_quantile_and_moments_are_the_closed_forms():
    a, k = math.exp(MU), 1.0 / SIGMA
    u = np.array([0.1, 0.5, 0.9])
    want = a * (-np.log(u)) ** (-1.0 / k)
    np.testing.assert_allclose(_Frechet.qf(u, MU, SIGMA), want, rtol=1e-14)
    assert _Frechet.mean(MU, SIGMA) == pytest.approx(
        a * math.gamma(1.0 - SIGMA), rel=1e-14
    )
    assert _Frechet.moment(2, MU, SIGMA) == pytest.approx(
        a**2 * math.gamma(1.0 - 2.0 * SIGMA), rel=1e-14
    )
    assert _Frechet.moment(3, MU, SIGMA) == np.inf


def test_frechet_at_zero_and_its_entropy():
    # At the support's lower end the density and hazard are 0
    zero = np.array([0.0])
    assert _Frechet.df(zero, MU, SIGMA)[0] == 0.0
    assert _Frechet.hf(zero, MU, SIGMA)[0] == 0.0
    assert _Frechet.log_df(zero, MU, SIGMA)[0] == -np.inf
    # Entropy: log(a / k) + 1 + gamma (1 + 1 / k), scale a, shape k
    a, k = math.exp(MU), 1.0 / SIGMA
    want = math.log(a / k) + 1.0 + np.euler_gamma * (1.0 + 1.0 / k)
    assert _Frechet.entropy(MU, SIGMA) == pytest.approx(want, rel=1e-14)


@pytest.fixture(scope="module")
def ew():
    case = CASE_BY_NAME["ExpoWeibull"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return case.fit(case.data())


def _frechet(model):
    fits = model._lr_searches()._lr_limit_fits()
    found = [f for f in fits if f.path == (2, 1.0)]
    assert len(found) == 1
    return found[0]


def test_the_frechet_limit_is_declared_at_its_deviance(ew):
    fit = _frechet(ew)
    assert fit.sides == ((0, -1.0), (1, -1.0))
    searches = ew._lr_searches()
    d = 2.0 * (
        fit.model._lr_searches()._lr_reference_nll()
        - searches._lr_reference_nll()
    )
    # the Frechet's deviance on the registry's data (#1687)
    assert d == pytest.approx(4.2166, abs=1e-4)


def test_a_band_reaches_the_frechet_members(ew):
    """At 99% two-sided (critical value 6.63, above the limit's 4.22) the
    upper bound on sf(1000), far beyond the data, is the most extreme
    sf(1000) of the Frechet's members in the region, found by SLSQP over
    the Frechet's two parameters from a grid of starts (apart from the
    searches): 0.002820791061. Without the Frechet as a limit fitted as a
    model the band was 0 there."""
    searches = ew._lr_searches()
    limit = _frechet(ew).model
    ref = searches._lr_reference_nll()
    crit = float(chi2.ppf(0.99, 1))
    raw = limit._lr_searches()._lr_raw_neg_ll
    mu_hat, s_hat = limit.params

    def outside(p):
        return 2.0 * (raw(np.asarray(p, float)) - ref) - crit

    best = -np.inf
    for mu0 in np.linspace(mu_hat - 1.0, mu_hat + 3.0, 9):
        for s0 in np.linspace(0.5 * s_hat, 2.0 * s_hat, 7):
            if not outside([mu0, s0]) <= 0.0:
                continue
            res = minimize(
                lambda p: -float(_Frechet.sf(1000.0, p[0], p[1])),
                [mu0, s0],
                method="SLSQP",
                constraints=[{"type": "ineq", "fun": lambda p: -outside(p)}],
                bounds=[(None, None), (1e-6, None)],
                options={"ftol": 1e-15, "maxiter": 500},
            )
            if outside(res.x) <= 1e-9:
                best = max(best, float(_Frechet.sf(1000.0, *res.x)))
    assert best == pytest.approx(0.002820791061, rel=1e-8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        upper = float(
            np.ravel(ew.cb([1000.0], method="lr", alpha_ci=0.01, on="sf"))[1]
        )
    assert upper == pytest.approx(best, rel=1e-8)


@pytest.mark.slow
def test_tiny_level_quantile_bands_reach_the_frechet_members(ew):
    """The bounds of the issue: at 1e-10 the qf upper bounds fell short of
    the Frechet's members (19.724 and 21.037 for qf(0.2), 176.608 for
    qf(0.5), computed from its closed form); each now reaches them."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        one = ew.quantile_cb(
            [0.2, 0.5], method="lr", alpha_ci=1e-10, bound="upper"
        )
        two = ew.quantile_cb([0.2], method="lr", alpha_ci=1e-10)
    np.testing.assert_allclose(np.ravel(one), [19.723994, 176.6079], rtol=1e-6)
    assert float(np.ravel(two)[1]) == pytest.approx(21.037135, rel=1e-6)
