"""``mean()`` and ``mean_tvc()`` at one row where the lives are close
together. The panels of their integral end at powers of 2, and where nearly
every life ends next to one no node fell inside the survival's fall: the
mean was the panel's end, with no warning."""

import warnings

import numpy as np
import pytest
from scipy.integrate import quad

import surpyval as sp
from surpyval.tests._helpers import no_warnings
from surpyval.univariate.regression import _prediction


def _lives(centre, spread=0.5):
    rng = np.random.default_rng(5)
    Z = rng.normal(size=(20, 1))
    scatter = rng.weibull(3, 20) * 2 - 1.8 + 0.1 * Z[:, 0]
    return centre + spread * scatter, Z


@pytest.mark.parametrize("centre", [1024.0, 777.0])
def test_the_mean_is_the_closed_form(centre):
    # 1024 was given for 1023.9233
    model = sp.LogNormalAFT.fit(*_lives(centre))
    mu, sigma, beta = model.params
    want = np.exp(mu + sigma**2 / 2 - 0.3 * beta)
    assert abs(want - centre) > 0.05
    got = no_warnings(model.mean, [0.3])
    np.testing.assert_allclose(got, want, rtol=1e-12)
    # and the mean residual life, at an age before the first failure
    row = sp.StepSchedule.constant([0.3])
    left = no_warnings(model.mean_tvc, row, given=centre - 24.0)
    np.testing.assert_allclose(left, want - centre + 24.0, rtol=1e-10)


@pytest.mark.parametrize("centre", [1024.0, -1024.0, 777.0, -777.0])
def test_the_mean_on_the_whole_line(centre):
    # (the area under F before 0 has the same fault)
    model = sp.NormalPH.fit(*_lives(centre))
    np.testing.assert_allclose(
        no_warnings(model.mean, [0.0]), model.params[0], rtol=1e-12
    )


def test_a_wide_fall_and_a_path_are_as_they_were(monkeypatch):
    # to the last bit; a steep fall that was right moves in its last digit
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(40, 1))
    wide = sp.WeibullPH.fit(10 * rng.weibull(1.5, 40), Z=Z)
    steep = sp.WeibullPH.fit(*_lives(10.0, 3.0))
    rows = [[-1.0], [0.0], [2.0]]
    path = sp.StepSchedule.from_changepoints([0.0, 9.0], [0.3, 1.0])
    means, along = wide.mean(rows), wide.mean_tvc(path)
    others, other = steep.mean(rows), steep.mean_tvc(path)
    monkeypatch.setattr(_prediction, "_knots_of_a_fall", lambda *a: None)
    np.testing.assert_array_equal(means, wide.mean(rows))
    assert along == wide.mean_tvc(path)
    np.testing.assert_allclose(others, steep.mean(rows), rtol=1e-14)
    assert other == steep.mean_tvc(path)


@pytest.mark.parametrize("near", [-2.0, 0.0, 1.0])
def test_a_cliff_in_a_wider_fall_is_seen(near):
    # a constant hazard of 1 / 900 besides a Weibull life of shape 900,
    # next to 1024: up to 4e-4 off
    x, Z = _lives(10.0, 3.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.WeibullAH.fit(x, Z=Z)
    alpha, shape = 1024.0 * np.exp(near / 900), 900.0

    def sf(t):
        return np.exp(-((t / alpha) ** shape) - t / 900)

    ends = alpha * np.exp(np.array([-40.0, -6, -2, 0, 1, 2, 4]) / shape)
    want = sum(
        quad(sf, a, b, epsabs=0, epsrel=1e-13)[0]
        for a, b in zip([0.0, *ends], ends)
    )
    got = model._mean_at(
        np.array([[1.0]]), np.array([alpha, shape, 1.0 / 900])
    )
    np.testing.assert_allclose(got, want, rtol=1e-9)
