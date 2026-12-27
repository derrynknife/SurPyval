"""The likelihood of units censored where next to none are alive: a limited
share next to 1, and times that nearly all who can fail have failed by.

``1 - p F(x)`` was taken in doubles, and at ``1 - p = 3e-15`` no digit was left
of it: the likelihood of 37 units was 0.11 too high, and a fit was taken for
better than one that is. The references are of a LogLogistic with ``beta`` 2,
whose survival ``1 / (1 + (x / alpha) ** 2)`` is a fraction."""

from fractions import Fraction
from math import log

import numpy as np
import pytest
from autograd import grad

import surpyval as surv
from surpyval.univariate.parametric._likelihood_ratio_extended import (
    _QuickLikelihood,
)
from surpyval.utils.surpyval_data import SurpyvalData

LL = surv.LogLogistic

#: Censored times by the scale: a survival of 1/5, 1e-10, 1e-14 and 1e-18
X = np.array([2.0, 1e5, 1e7, 1e9])
N = np.array([1, 2, 3, 4])

#: ``1 - p``, each a power of 2, so that ``p`` holds it to the last digit
IMMUNE = [2.0**-53, 2.0**-48, 2.0**-40, 2.0**-30, 2.0**-20, 0.25]


def _alive(x, p, f0=0.0, early=False):
    """The share alive at ``x``, exact: those the mass at 0 has not reached
    yet where ``early``, those who never fail, and those yet to."""
    sf = 1 / (1 + Fraction(x) ** 2)
    p, f0 = Fraction(p), Fraction(f0)
    return (1 - p) + (f0 if early else 0) + (p - f0) * sf


def _log(fraction):
    return log(fraction.numerator) - log(fraction.denominator)


@pytest.mark.parametrize("f0", [0.0, 0.125])
@pytest.mark.parametrize("immune", IMMUNE)
def test_units_censored_where_next_to_none_are_alive(immune, f0):
    p = 1.0 - immune
    for x, n in zip(X, N):
        exact = int(n) * _log(_alive(x, p, f0))
        found = LL.ll_right_censored(
            np.array([x]), np.array([n]), 1.0, 2.0, 0.0, f0, p
        )
        # (from 1e-7 on the difference has half its digits, and is kept)
        assert found == pytest.approx(exact, rel=1e-9)
    together = LL.ll_right_censored(X, N, 1.0, 2.0, 0.0, f0, p)
    exact = sum(int(n) * _log(_alive(x, p, f0)) for x, n in zip(X, N))
    assert together == pytest.approx(exact, rel=1e-9)


def test_units_censored_before_the_mass_at_0():
    # An offset of -1e8: at -1 all but 1e-16 of those who can fail have, and
    # the mass at 0, 1e-12, is still to come
    p, f0, gamma = 1.0 - 2.0**-45, 1e-12, -1e8
    found = LL.ll_right_censored(
        np.array([-1.0, 1.0]), np.array([1, 1]), 1.0, 2.0, gamma, f0, p
    )
    exact = _log(_alive(1e8 - 1, p, f0, early=True))
    exact += _log(_alive(1e8 + 1, p, f0))
    assert found == pytest.approx(exact, rel=1e-9)


@pytest.mark.parametrize("immune", IMMUNE)
def test_with_a_hazard_ratio(immune):
    p, hr = 1.0 - immune, 1.5
    data = SurpyvalData(X, np.ones(4, int), N)
    found = LL._log_likelihood(data, 1.0, 2.0, 0.0, 0.0, p, hr=hr)
    exact = hr * sum(int(n) * _log(_alive(x, p)) for x, n in zip(X, N))
    assert found == pytest.approx(exact, rel=1e-9)


@pytest.mark.parametrize("immune", IMMUNE)
def test_the_searches_likelihood_is_the_same_to_the_last_bit(immune):
    p = 1.0 - immune
    data = SurpyvalData(X, np.ones(4, int), N)
    quick = _QuickLikelihood(LL, data)
    own = LL._log_likelihood(data, 1.0, 2.0, 0.0, 0.0, p)
    assert quick(np.array([1.0, 2.0]), 0.0, p) == own


@pytest.mark.parametrize("immune", IMMUNE)
def test_its_slope_in_the_share(immune):
    p = 1.0 - immune

    def ll(p):
        return LL.ll_right_censored(X, N, 1.0, 2.0, 0.0, 0.0, p)

    # d/dp of log(1 - p + p S) = -(1 - S) / alive
    exact = sum(
        -int(n) * (1 - 1 / (1 + Fraction(x) ** 2)) / _alive(x, p)
        for x, n in zip(X, N)
    )
    assert grad(ll)(p) == pytest.approx(float(exact), rel=1e-7)


def test_the_likelihood_of_a_fit_out_there():
    # 37 of 110 units are censored, all seen from 5 on: the likelihood given
    # at this point was 322.6874, and is 322.7556
    rng = np.random.default_rng(41047)
    n = int(rng.integers(25, 120))
    x = 5.0 * (1 - rng.uniform(size=n)) ** (-1 / rng.uniform(0.6, 3))
    share, x = rng.uniform(0.4, 1), np.round(x, 4)
    x = np.where(rng.uniform(size=n) < share, x, 1e9)
    end = min(round(float(np.quantile(x, rng.uniform(0.3, 0.9))), 3), 60.0)
    c = (x > end).astype(int)
    x = np.minimum(x, end)
    x, c = x[x > 5.0], c[x > 5.0]
    alpha, beta, immune = 2.0**-92, 0.46, 14 * 2.0**-52
    data = SurpyvalData(x, c, tl=5.0)
    given = -LL._log_likelihood(data, alpha, beta, 0.0, 0.0, 1.0 - immune)
    # S(x) = 1 / (1 + (x / alpha) ** beta) is 1e-12.5 or less here
    log_odds = beta * (np.log(x) - np.log(alpha))
    at_entry = beta * (np.log(5.0) - np.log(alpha))
    p = 1.0 - immune
    failed = np.log(p * beta / x) - log_odds - 2 * np.log1p(np.exp(-log_odds))
    alive = np.log(immune + p / (1.0 + np.exp(log_odds)))
    entry = np.log(immune + p / (1.0 + np.exp(at_entry)))
    exact = -np.sum(np.where(c == 0, failed, alive) - entry)
    assert (len(x), int(c.sum())) == (110, 37)
    assert given == pytest.approx(exact, abs=1e-6)
