"""A life model of the user's own, on data that want a parameter past the
bound that it gives (``phi_bounds``).

Searched as the log of its distance from the bound, the parameter ran off, and
the fit said "No finite maximum: the likelihood keeps increasing as
coefficient(s) [1] grow without bound", of a ``b`` that was 0 (#1602). It is
the best of the values allowed, and the fit says that.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval as sp
from surpyval.univariate.regression import AcceleratedLife
from surpyval.univariate.regression.accelerated_life import LifeModel

# Lives that fall as the stress rises: they want a b of about -0.74
LIVES = np.array([5.0, 9, 14, 22, 3, 6, 11, 15, 2, 4, 9])
STRESS = np.repeat([1.0, 2.0, 3.0], [4, 4, 3])


class _Power(LifeModel):
    """``life = a * Z**b``, with a bound on each."""

    def __init__(self, bounds, start):
        super().__init__("MyPowerLaw", {"a": 0, "b": 1}, bounds)
        self._start = list(start)

    def phi(self, Z, *params):
        return params[0] * Z ** params[1]

    def phi_init(self, life, Z):
        return self._start


def _fit(bounds, start, x=LIVES):
    fitter = AcceleratedLife(sp.Weibull, _Power(bounds, start))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = fitter.fit(x, Z=STRESS.reshape(-1, 1))
    return model, [str(w.message) for w in caught]


def _best_at(b):
    """The greatest log-likelihood with ``b`` given, written out."""

    def neg_ll(p):
        shape, life = np.exp(p[0]), np.exp(p[1]) * STRESS**b
        z = np.log(LIVES / life) * shape
        return -np.sum(np.log(shape / LIVES) + z - np.exp(z))

    how = {"xatol": 1e-10, "fatol": 1e-12, "maxiter": 4000}
    return -minimize(neg_ll, [0.5, 2.0], method="Nelder-Mead", options=how).fun


@pytest.mark.parametrize(
    "bound, start, said",
    [
        ((0, None), 1.0, "b >= 0"),
        ((None, -1.5), -2.0, "b <= -1.5"),
        ((-0.2, 0.5), 0.1, "b >= -0.2"),
    ],
)
def test_a_parameter_on_the_bound_that_was_given_says_so(bound, start, said):
    model, messages = _fit(((0, None), bound), (10.0, start))
    (message,) = messages
    assert f"ends on a bound you gave: {said} (phi_bounds" in message
    assert "method='lr'" in message
    assert model.maximum == "not proven"
    # it is the best of the values allowed
    edge = float(said.split()[-1])
    assert model.params[3] == pytest.approx(edge, abs=1e-6)
    assert -model.neg_ll() == pytest.approx(_best_at(edge), abs=1e-6)
    inward = 0.05 if ">=" in said else -0.05
    assert _best_at(edge + inward) < _best_at(edge) < _best_at(edge - inward)
    # what it says to use, and what it says there is not
    low, high = model.param_cb("b", method="lr")
    assert edge in (
        pytest.approx(low, abs=1e-6),
        pytest.approx(high, abs=1e-6),
    )
    assert low < high
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.all(np.isnan(model.param_cb("b")))


def test_a_bound_that_the_data_do_not_reach_says_nothing():
    model, messages = _fit(((0, None), (None, 0)), (10.0, -0.5))
    assert not messages and model.maximum == "not proven"
    assert model.params[3] == pytest.approx(-0.7394, abs=1e-3)


def test_a_life_that_runs_off_is_still_no_maximum():
    # No failure at the highest stress, and lives that rise with it before:
    # b is not on its bound, and has none above it
    fitter = AcceleratedLife(sp.Weibull, _Power(((0, None),) * 2, (5.0, 1.0)))
    x = np.array([5.0, 9, 6, 7, 50, 50, 50, 50])
    Z = np.repeat([1.0, 2.0], 4).reshape(-1, 1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model = fitter.fit(x, Z=Z, c=[0] * 4 + [1] * 4)
        except ValueError as err:
            assert "maximum" in str(err)
            return
    assert model.maximum == "no finite maximum"
    assert not any("bound you gave" in str(w.message) for w in caught)
