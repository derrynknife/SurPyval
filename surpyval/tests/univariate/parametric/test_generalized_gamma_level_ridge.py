"""A GeneralizedGamma whose parameters the data do not determine (#2043).

On intervals of data close to a power law the likelihood is level, to 1e-5
and less, along a line on which Q runs off with sigma Q held. A search
stops somewhere on it and verifies a maximum there. The standard errors
were then hundreds of times the estimates, and up to 43% off, in silence:
it had stopped short of the top, where the curvature is another."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval as sp
from surpyval.utils.no_maximum import PASSED_CHECKS, quiet_maximum_warnings

SAYS = "The data do not determine the parameters of this GeneralizedGamma"


def _power_law(seed):
    """Intervals of draws from a Pareto, or a power law up to 10."""
    rng = np.random.default_rng([114, seed])
    n = int(rng.choice([40, 80, 200]))
    a = float(rng.uniform(0.5, 3))
    kind = int(rng.integers(3))
    u = rng.uniform(size=n)
    if kind == 0:
        width = float(rng.choice([1, 2, 5]))
        low = np.floor(u ** (-1 / a) * 10 / width) * width
        return low, low + width
    if kind == 1:
        width = float(rng.choice([0.5, 1, 2]))
        low = np.floor(u ** (1 / a) * 10 / width) * width
        return low, low + width
    ends = 10 * np.exp(np.linspace(-3, 6, int(rng.choice([15, 30]))))
    i = np.searchsorted(ends, u ** (-1 / a) * 10)
    i = np.clip(i, 1, len(ends) - 1)
    return ends[i - 1], ends[i]


def _fitted(low, high):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = sp.GeneralizedGamma.fit(xl=low, xr=high)
    return model, [str(w.message) for w in caught]


@pytest.mark.parametrize("seed", [5, 9, 125, 159])
def test_a_fit_on_a_level_ridge_says_so(seed):
    low, high = _power_law(seed)
    model, said = _fitted(low, high)
    # (where the search stops on the line, and so whether it is found
    # running off, is up to the last digits: it says one or the other)
    assert len(said) == 1
    if model.maximum in PASSED_CHECKS:
        assert SAYS in said[0]
        assert "standard error of" in said[0] and "cb, quantile_cb" in said[0]
        assert model.standard_errors()[2] > 10 * abs(model.params[2])
    else:
        assert "maximum" in said[0]

    # A Q 30 times as large is as likely, to 1e-6
    mu, sigma, Q = model.params

    def neg_ll(v):
        with np.errstate(all="ignore"):
            return sp.GeneralizedGamma._neg_ll_func(
                model.surv_data, v[0], np.exp(v[1]), 30 * Q, 0.0, 0.0, 1.0
            )

    far = minimize(
        neg_ll,
        [mu, np.log(sigma / 30)],
        method="Nelder-Mead",
        options={"xatol": 1e-9, "fatol": 1e-10, "maxiter": 3000},
    )
    assert abs(far.fun - model.neg_ll()) < 1e-6


@pytest.mark.parametrize("seed", [3, 8, 13])
def test_a_fit_that_the_data_determine_says_nothing(seed):
    # 50-digit derivatives give these standard errors of Q too
    right = {3: 4.5616, 8: 2.5181, 13: 6.1078}
    model, said = _fitted(*_power_law(seed))
    assert model.maximum in PASSED_CHECKS and said == []
    np.testing.assert_allclose(
        model.standard_errors()[2], right[seed], rtol=2e-3
    )


@pytest.mark.parametrize(
    "ends, n, params, error, says",
    [
        # Newton's method at 50 digits. The search alone stopped at a Q of
        # 7.7340 with a standard error of 75.2, and at 7.9484 with 72.8, and
        # said nothing
        (
            [0.002, 0.047, 0.366, 1.692, 5.731],
            [916, 627, 623, 624, 623, 297],
            [1.89604846, 0.77862127, 7.77165252],
            99.745796,
            True,
        ),
        (
            [0.001, 0.019, 0.109, 0.407, 1.177, 2.86, 6.139],
            [837, 598, 541, 539, 539, 539, 539, 359],
            [1.96234483, 0.68352634, 7.99259026],
            97.088552,
            True,
        ),
        (  # (9.1 times Q: below the ten that is told)
            [
                11.586,
                64.044,
                496.968,
                6408.31,
                192488.874,
                31596647.61,
                1121962439797.072,
            ],
            [229, 402, 402, 402, 402, 402, 402, 229],
            [2.22219908, 1.37104712, -7.54809729],
            68.769034,
            False,
        ),
    ],
)
def test_a_fit_on_a_level_ridge_ends_at_the_top(ends, n, params, error, says):
    low, high = [0.0, *ends], [*ends, np.inf]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = sp.GeneralizedGamma.fit(xl=low, xr=high, n=n)
    np.testing.assert_allclose(model.params, params, rtol=1e-6)
    np.testing.assert_allclose(model.standard_errors()[2], error, rtol=1e-4)
    assert [SAYS in str(w.message) for w in caught] == [True] * says


@pytest.mark.parametrize(
    "Q, variance, says",
    [
        (16.8, 160.0**2, False),
        (16.8, 176.0**2, True),
        (-16.8, 176.0**2, True),
        (0.1, 9.0**2, False),
        (0.1, 11.0**2, True),
        (0.1, -1.0, True),
        (0.1, np.nan, True),
    ],
)
def test_what_is_said_goes_by_the_standard_error_of_q(Q, variance, says):
    data = sp.SurpyvalData(x=[1.0, 2.0, 3.0])
    cov = np.diag([1.0, 1.0, variance])
    results = {"params": np.array([1.0, 0.5, Q]), "_covariance": cov}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # (the fit is a maximum all the same)
        assert not sp.GeneralizedGamma._warn_if_below_a_limit(data, results)
    assert [SAYS in str(w.message) for w in caught] == [True] * says


def test_a_comparison_of_families_is_not_told():
    # As with every warning about what a fit reached
    low, high = _power_law(5)
    with quiet_maximum_warnings(), warnings.catch_warnings():
        warnings.simplefilter("error")
        sp.GeneralizedGamma.fit(xl=low, xr=high)
