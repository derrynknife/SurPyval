"""``mean()`` and ``mean_tvc()`` at one row where the lives are close
together. The panels of their integral end at powers of 2, and where nearly
every life ends next to one no node fell inside the survival's fall: the
mean was the panel's end, with no warning."""

import numpy as np
import pytest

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


def test_a_wider_fall_and_a_path_are_as_they_were(monkeypatch):
    model = sp.WeibullPH.fit(*_lives(10.0, 3.0))
    rows = [[-1.0], [0.0], [2.0]]
    path = sp.StepSchedule.from_changepoints([0.0, 9.0], [0.3, 1.0])
    means = model.mean(rows)
    along = model.mean_tvc(path)
    monkeypatch.setattr(_prediction, "_knots_of_a_fall", lambda *a: None)
    np.testing.assert_array_equal(means, model.mean(rows))
    assert along == model.mean_tvc(path)
