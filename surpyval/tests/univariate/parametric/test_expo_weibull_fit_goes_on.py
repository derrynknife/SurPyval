"""An ExpoWeibull fit that stopped on the ridge to its Frechet limit goes
on to the maximum ahead of it (#2043).

The likelihood is so nearly level in ``log(mu)`` there that Newton's test
read a parameter running off, and the fit said "No finite maximum" of data
that have one.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric.distributions.expo_weibull import (
    ExpoWeibull_,
)
from surpyval.utils.no_maximum import fit_anyway


@pytest.fixture(autouse=True)
def made_anyway():
    """Many of these data are proven to have no maximum and a plain fit
    refuses them (``test_expo_weibull_maximum.py``): what is looked at here is
    the fit that a bootstrap, say, makes all the same."""
    with fit_anyway():
        yield


#: 28 units, 8 of them censored: the fit stopped at a ``mu`` of 8e5
X = [5.433, 3.741, 5.373, 7.872, 1.207, 2.5, 2.719, 5.211, 4.334, 7.925]
X += [5.057, 3.33, 5.541, 4.794, 4.659, 1.42, 1.99, 4.827, 3.566, 2.019]
X += [2.9, 1.292, 4.139, 4.449, 9.469, 2.92, 2.488, 2.887]
C = [0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
C += [1, 1, 0, 0, 0]


def _log_likelihood(alpha, beta, mu):
    x, c = np.array(X), np.array(C)
    z = (x / alpha) ** beta
    log_g = np.log1p(-np.exp(-z))
    log_f = mu * log_g
    density = np.log(mu * beta / x) + np.log(z) - z + (mu - 1) * log_g
    return np.where(c == 0, density, np.log(-np.expm1(log_f))).sum()


def test_a_fit_goes_on_to_the_maximum_on_the_ridge():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.ExpoWeibull.fit(X, c=C)
    assert model.maximum == "not proven"
    stopped = _log_likelihood(
        1.85770005399546e-10, 0.11090943738715918, 797922.0865444905
    )
    assert -model.neg_ll() - stopped == pytest.approx(0.00184095, abs=1e-6)
    assert -model.neg_ll() == pytest.approx(
        _log_likelihood(*model.params), rel=1e-9
    )
    # A maximum: lower at every step along the ridge, the others refitted
    for step in (0.5, 2.0):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            held = sp.ExpoWeibull.fit(
                X,
                c=C,
                fixed={"beta": model.params[1] * step},
                init=[model.params[0] ** (1 / step), model.params[2]],
            )
        assert held.neg_ll() > model.neg_ll()


def test_a_fit_that_verified_a_maximum_is_not_searched_again(monkeypatch):
    def never(*args):
        raise AssertionError("searched the ridge")

    monkeypatch.setattr(ExpoWeibull_, "_best_on_the_ridge", never)
    rng = np.random.default_rng(1)
    x = np.round(10 * rng.weibull(1.5, 60), 3)
    assert sp.ExpoWeibull.fit(x).maximum == "not proven"
    # nor one that ran off to the power law, the other limit
    x = [14.58, 9.25, 6.87, 9.03, 8.61, 12.1, 13.78, 4.29]
    with pytest.warns(UserWarning, match="No finite maximum"):
        model = sp.ExpoWeibull.fit(x)
    assert model.params[2] < 1


def test_data_with_no_maximum_still_say_so():
    # The best member anywhere on the ridge, by a likelihood written apart,
    # is not as good as the Frechet
    x = [
        4.09,
        4.1,
        4.299,
        17.6,
        5.178,
        9.013,
        14.609,
        9.772,
        5.415,
        3.182,
        10.336,
        10.773,
        14.569,
        4.733,
        3.2,
        16.485,
        9.598,
        10.967,
        3.285,
        19.151,
        12.245,
        4.971,
    ]
    c = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0]
    with pytest.warns(UserWarning, match="No finite maximum"):
        model = sp.ExpoWeibull.fit(x, c=c)
    assert model.maximum == "no finite maximum"
    assert model.params[2] > 1
