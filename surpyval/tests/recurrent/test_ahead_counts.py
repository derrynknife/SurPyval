"""The expected number of further failures of a unit part-way through its
life, calculated from its state (``_ahead_counts``), and the forecasts built
on it."""

import numpy as np
import pytest

import surpyval as sp
from surpyval.recurrent import (
    ARA,
    ARI,
    GeneralizedOneRenewal,
    GeneralizedRenewal,
)
from surpyval.recurrent.renewal import _ahead_counts
from surpyval.recurrent.renewal._ahead_counts import expected_ahead, refusal
from surpyval.recurrent.renewal._repair_counts import NotResolved

MODELS = {
    "Kijima I": (GeneralizedRenewal, 0.4, {}),
    "Kijima II": (GeneralizedRenewal, 0.4, {"kijima": "ii"}),
    "ARA m=1": (ARA, 0.4, {"m": 1}),
    "ARA m=inf": (ARA, 0.4, {"m": np.inf}),
    "ARI m=1": (ARI, 0.4, {"m": 1}),
    "ARI m=inf": (ARI, 0.4, {"m": np.inf}),
    "G1": (GeneralizedOneRenewal, 0.15, {}),
}
#: No failure yet; a few; and a unit on the point of its last one.
FAILURES = [[], [3.0, 7.0, 8.0], [2.0, 2.5, 9.0, 11.0, 12.0]]
NOW = [4.0, 10.0, 12.0]


def _model(name, shape):
    fitter, restoration, options = MODELS[name]
    return fitter.from_params([10.0, shape], restoration, **options)


@pytest.mark.parametrize("shape", [0.7, 2.0])
@pytest.mark.parametrize("name", list(MODELS))
def test_the_expected_number_is_that_of_simulated_futures(name, shape):
    model = _model(name, shape)
    states = model.states(failures=FAILURES, now=NOW)
    span = np.array([[1.0, 15.0], [1.0, 15.0], [0.0, 15.0]])
    found = expected_ahead(model, states, span)
    items = 4000
    unit, future, ahead = model._simulate_from_states(states, 15.0, items, 5)
    for j in range(2):
        near = ahead <= span[unit, j]
        cell = unit[near] * items + future[near]
        counts = np.bincount(cell, minlength=3 * items).reshape(3, items)
        # (a count that is almost always 0 has no spread to speak of)
        se = np.sqrt(np.maximum(counts.var(axis=1), found[:, j]) / items)
        assert np.all(np.abs(counts.mean(axis=1) - found[:, j]) <= 4.5 * se)


@pytest.mark.parametrize("name", list(MODELS))
def test_a_new_unit_has_the_mcf_ahead_of_it(name):
    model = _model(name, 1.6)
    x = np.array([2.0, 10.0, 25.0])
    found = expected_ahead(model, model.states(age=[0.0]), x[None, :])
    np.testing.assert_allclose(found[0], model.mcf(x), rtol=3e-5)


@pytest.mark.parametrize("name", list(MODELS))
def test_a_unit_that_has_not_failed_has_what_is_left_of_the_mcf(name):
    """The count from new to 14 is that of the units that fail before 4 and
    of those that do not: with the first kind's from their first failure
    on, the second's is what ``expected_ahead`` gives at 4."""
    model = _model(name, 1.6)
    nodes, weights = np.polynomial.legendre.leggauss(24)
    u = 0.5 * (nodes + 1.0)
    first = 1.0 - model.next_failure_sf(4.0, age=[0.0])[0]
    # the first failure's time at equal steps of its chance
    left = 1.0 - first * u
    times = 10.0 * (-np.log(left)) ** (1 / 1.6)
    states = model.states(failures=[[t] for t in times], now=times)
    after = expected_ahead(model, states, (14.0 - times)[:, None])[:, 0]
    early = first * (1.0 + 0.5 * weights @ after)
    still = expected_ahead(model, model.states(age=[4.0]), np.array([[10.0]]))
    np.testing.assert_allclose(
        early + (1.0 - first) * still[0, 0], model.mcf(14.0), rtol=1e-4
    )


def test_what_is_left_to_simulation():
    assert refusal(ARA.from_params([10.0, 2.0], 0.4, m=2)) == ""
    assert "infinite" in refusal(
        GeneralizedOneRenewal.from_params([10.0, 2.0], -0.1)
    )
    bounded = GeneralizedRenewal.from_params([0.0, 10.0], 0.5, dist=sp.Uniform)
    assert "infinite" in refusal(bounded)
    assert refusal(GeneralizedRenewal.from_params([10.0, 2.0], 0.4)) == ""


def test_a_forecast_does_not_depend_on_the_seed():
    """Its expected numbers were averages over 1000 simulated futures."""
    model = GeneralizedRenewal.from_params([10.0, 1.8], 0.4)
    ask = {"age": [0.0, 4.0, 4.0, 30.0], "horizon": [5.0, 20.0]}
    one = sp.forecast(model, **ask, random_state=1)
    two = sp.forecast(model, **ask, items=50, random_state=2)
    np.testing.assert_array_equal(one.per_unit, two.per_unit)
    np.testing.assert_array_equal(one.period_expected, two.period_expected)
    np.testing.assert_allclose(one.period_expected.sum(), one.expected[-1])
    assert not one.expected_simulated
    assert "intervals from 10000 simulated futures" in repr(one)
    assert np.all((one.lower <= one.expected) & (one.expected <= one.upper))


def test_a_forecast_left_to_simulation_says_so():
    model = GeneralizedOneRenewal.from_params([10.0, 1.8], -0.1)
    result = sp.forecast(model, age=[5.0], horizon=20.0, random_state=1)
    assert result.expected_simulated
    assert "(10000 simulated futures per unit)" in repr(result)


def test_a_calculation_that_does_not_settle_warns(monkeypatch):
    def unsettled(*args):
        raise NotResolved

    monkeypatch.setattr(_ahead_counts, "expected_ahead", unsettled)
    model = GeneralizedRenewal.from_params([10.0, 1.8], 0.4)
    with pytest.warns(UserWarning, match="did not settle"):
        result = sp.forecast(model, age=[5.0], horizon=20.0, random_state=1)
    assert result.expected_simulated and result.expected[0] > 0
