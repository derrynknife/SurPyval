"""The mean life of a regression at one covariate row, which its bounds ask
for hundreds of times: ``_mean_at`` integrates a row alone by asking for
``sf`` at many times a call (``_mean_to_infinity``), where the quadrature
that serves several rows at once asks for one."""

import warnings

import numpy as np
import pytest
from scipy.special import gamma

import surpyval as sp

ROW = np.array([[0.3]])


def _lives(n=20, seed=1):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, 1))
    return np.exp(1 - 0.5 * Z[:, 0] + 0.6 * rng.logistic(size=n)), Z


def _calls_of_sf(model, monkeypatch):
    """The sizes of the queries of the model's ``sf`` from here on."""
    asked = []
    sf = type(model.model).sf

    def counted(self, x, *args):
        asked.append(np.size(x))
        return sf(self, x, *args)

    monkeypatch.setattr(type(model.model), "sf", counted)
    return asked


@pytest.mark.parametrize("shape", [0.3, 0.6, 2.0, 100.0, 1000.0])
def test_the_mean_is_its_closed_form(shape):
    # At a shape of 1000 the quadrature for several rows is 3.8e-4 off:
    # its nodes step over the time at which nearly every unit fails
    model = sp.WeibullPH.fit(*_lives())
    got = model._mean_at(ROW, np.array([7.0, shape, 0.5]))
    want = 7.0 * np.exp(-0.5 * 0.3 / shape) * gamma(1 + 1 / shape)
    np.testing.assert_allclose(got, want, rtol=1e-10)


@pytest.mark.parametrize(
    "fitter, most",
    [("WeibullPH", 20), ("LogNormalAFT", 20), ("RoystonParmarPH", 40)],
)
def test_a_row_alone_takes_a_few_calls(monkeypatch, fitter, most):
    # (the quadrature for several rows makes 100 to 900 calls)
    model = getattr(sp, fitter).fit(*_lives())
    rows = np.array([[0.3], [-0.5]])
    both = model._mean_at(rows, model.params)
    asked = _calls_of_sf(model, monkeypatch)
    alone = model._mean_at(rows[:1], model.params)
    np.testing.assert_allclose(alone, both[:1], rtol=1e-9)
    assert 0 < len(asked) < most


def test_parameters_with_no_survival_have_no_mean():
    # not an infinite one: the integral alone reads nan as a survival that
    # never falls to 0
    model = sp.WeibullPH.fit(*_lives())
    for params in ([np.nan, 2.0, 0.5], [7.0, 2.0, np.nan], [-1.0, 0.9, 0.5]):
        assert np.isnan(model._mean_at(ROW, np.array(params))).all()


def test_an_additive_model_on_the_whole_line_has_none_at_a_row():
    x, Z = _lives()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.NormalAH.fit(x + 5, Z=Z)
    assert np.isnan(model._mean_at(ROW, np.array([7.0, 1.0, 0.05]))).all()
