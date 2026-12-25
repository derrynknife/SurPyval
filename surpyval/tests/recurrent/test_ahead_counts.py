"""The expected number of further failures of a unit part-way through its
life, calculated from its state (``_ahead_counts``), and the forecasts built
on it."""

import numpy as np
import pytest
from scipy.stats import poisson

import surpyval as sp
from surpyval.recurrent import (
    ARA,
    ARI,
    GeneralizedOneRenewal,
    GeneralizedRenewal,
)
from surpyval.recurrent.renewal import _ahead_counts
from surpyval.recurrent.renewal._ahead_counts import (
    chances_ahead,
    expected_ahead,
    refusal,
)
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


# -- the chance of each number ----------------------------------------------

MANY = {
    **MODELS,
    "ARA m=3": (ARA, 0.4, {"m": 3}),
    "ARI m=2": (ARI, 0.4, {"m": 2}),
    "as new": (GeneralizedRenewal, 0.0, {}),
    "as old": (GeneralizedRenewal, 1.0, {}),
}


@pytest.mark.parametrize("shape", [0.7, 2.0])
@pytest.mark.parametrize("name", list(MANY))
def test_the_chances_are_those_of_simulated_futures(name, shape):
    fitter, restoration, options = MANY[name]
    model = fitter.from_params([10.0, shape], restoration, **options)
    states = model.states(failures=FAILURES, now=NOW)
    span = np.array([[3.0, 10.0], [3.0, 3.0], [0.0, 10.0]])
    total, each = chances_ahead(model, states, span)
    expected = expected_ahead(model, states, span)
    items = 20_000
    unit, future, ahead = model._simulate_from_states(states, 10.0, items, 6)
    for i in range(3):
        for k in range(2):
            start = span[i, 0] if k else 0.0
            for chance, after in ((total[i][k], 0.0), (each[i][k], start)):
                n = np.arange(chance.size)
                mean = expected[i, k] - (expected[i, 0] if after else 0.0)
                if start == span[i, k] and after == start:
                    mean = 0.0
                assert abs(chance @ n - mean) < 1e-3 * max(mean, 1.0)
                here = (unit == i) & (ahead > after) & (ahead <= span[i, k])
                counts = np.bincount(future[here], minlength=items)
                seen = np.bincount(counts, minlength=chance.size) / items
                assert seen.size == chance.size
                # (at each number or fewer)
                below = np.cumsum(chance)
                se = np.sqrt(np.maximum(below * (1 - below), 1e-4) / items)
                assert np.all(np.abs(np.cumsum(seen) - below) < 4.5 * se)


@pytest.mark.parametrize("name", list(MANY))
def test_a_new_unit_has_the_chances_of_count(name):
    fitter, restoration, options = MANY[name]
    model = fitter.from_params([10.0, 1.6], restoration, **options)
    total, _ = chances_ahead(
        model, model.states(age=[0.0]), np.array([[8.0, 25.0]])
    )
    for chance, x in zip(total[0], (8.0, 25.0)):
        n = np.arange(chance.size)
        np.testing.assert_allclose(chance, model.count(x).pmf(n), atol=3e-4)


def test_a_fleet_of_exponential_lives_is_poisson():
    """Whose repairs make no difference."""
    model = ARA.from_params([0.3], 0.4, m=2, dist=sp.Exponential)
    result = sp.forecast(
        model, age=np.arange(12.0), horizon=[2.0, 7.0], uncertainty=None
    )
    mean = 12 * 0.3 * np.array([2.0, 7.0])
    np.testing.assert_allclose(result.expected, mean, rtol=1e-4)
    np.testing.assert_allclose(result.variance, mean, rtol=1e-3)
    np.testing.assert_array_equal(result.lower, poisson.ppf(0.025, mean))
    np.testing.assert_array_equal(result.upper, poisson.ppf(0.975, mean))
    period = 12 * 0.3 * np.array([2.0, 5.0])
    np.testing.assert_array_equal(
        result.period_lower, poisson.ppf(0.025, period)
    )
    np.testing.assert_array_equal(
        result.period_upper, poisson.ppf(0.975, period)
    )


def test_a_forecast_is_that_of_many_simulated_futures():
    model = ARA.from_params([10.0, 2.0], 0.4, m=2)
    ask = {
        "age": np.linspace(0, 12, 9),
        "horizon": [5.0, 10.0, 20.0],
        "uncertainty": None,
    }
    found = sp.forecast(model, **ask, limit=25.0)
    items = 50_000
    drawn = sp.forecast(model, **ask, limit=25.0, items=items, random_state=7)
    assert found.simulations is None and drawn.simulations == items
    # (the standard error of a variance is about sqrt(2 / items) of it)
    close = 4 * np.sqrt(2 / items)
    np.testing.assert_allclose(found.variance, drawn.variance, rtol=close)
    for end in ("lower", "upper", "period_lower", "period_upper"):
        gap = getattr(found, end) - getattr(drawn, end)
        assert np.all(np.abs(gap) <= 1) and np.mean(gap != 0) <= 1 / 3


def test_a_forecast_does_not_depend_on_the_seed():
    """Its numbers were those of 1000 simulated futures."""
    model = GeneralizedRenewal.from_params([10.0, 1.8], 0.4)
    ask = {
        "age": [0.0, 4.0, 4.0, 30.0],
        "horizon": [5.0, 20.0],
        "uncertainty": None,
    }
    one = sp.forecast(model, **ask, random_state=1)
    two = sp.forecast(model, **ask, random_state=2)
    assert one.to_dict() == two.to_dict()
    assert one.simulations is None and not one.expected_simulated
    assert "simulated" not in repr(one)
    assert np.all((one.lower <= one.expected) & (one.expected <= one.upper))
    np.testing.assert_allclose(one.period_expected.sum(), one.expected[-1])
    few = sp.forecast(model, **ask, items=50, random_state=2)
    assert "intervals from 50 simulated futures" in repr(few)
    np.testing.assert_array_equal(one.per_unit, few.per_unit)
    np.testing.assert_array_equal(one.period_expected, few.period_expected)


def test_a_forecast_left_to_simulation_says_so():
    model = GeneralizedOneRenewal.from_params([10.0, 1.8], -0.1)
    result = sp.forecast(
        model, age=[5.0], horizon=20.0, random_state=1, uncertainty=None
    )
    assert result.expected_simulated
    assert "(10000 simulated futures per unit)" in repr(result)


def test_a_calculation_that_does_not_settle_warns(monkeypatch):
    def unsettled(*args):
        raise NotResolved

    monkeypatch.setattr(_ahead_counts, "expected_ahead", unsettled)
    model = GeneralizedRenewal.from_params([10.0, 1.8], 0.4)
    with pytest.warns(UserWarning, match="did not settle"):
        result = sp.forecast(
            model, age=[5.0], horizon=20.0, random_state=1, uncertainty=None
        )
    assert result.expected_simulated and result.expected[0] > 0


def test_a_unit_with_very_many_failures_ahead_is_simulated():
    model = ARI.from_params([1.0, 1.0], 0.0, m=1)
    ask = {"age": [3.0], "random_state": 1, "uncertainty": None}
    few = sp.forecast(model, **ask, horizon=49.0)
    many = sp.forecast(model, **ask, horizon=51.0)
    assert few.simulations is None and many.simulations == 10_000
    assert not many.expected_simulated
    np.testing.assert_allclose(
        [few.variance, many.variance], [[49], [51]], 0.05
    )


def test_chances_that_do_not_settle_are_simulated(monkeypatch):
    def unsettled(*args):
        raise NotResolved

    monkeypatch.setattr(_ahead_counts, "chances_ahead", unsettled)
    model = GeneralizedRenewal.from_params([10.0, 1.8], 0.4)
    with pytest.warns(UserWarning, match="variance and the intervals did not"):
        result = sp.forecast(
            model, age=[5.0], horizon=20.0, random_state=1, uncertainty=None
        )
    assert result.simulations == 10_000 and not result.expected_simulated
