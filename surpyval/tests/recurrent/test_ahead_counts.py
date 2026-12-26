"""The expected number of further failures of a unit part-way through its
life, calculated from its state (``_ahead_counts``), and the forecasts built
on it."""

import warnings
from fractions import Fraction

import numpy as np
import pytest
from scipy.stats import poisson

import surpyval as sp
from surpyval import forecasting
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
    is_infinite,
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
    model = GeneralizedOneRenewal.from_params([0.2], 0.1, dist=sp.Geometric)
    result = sp.forecast(
        model, age=[5.0], horizon=20.0, random_state=1, uncertainty=None
    )
    assert result.expected_simulated and np.isfinite(result.expected[0])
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


# -- infinitely many failures ----------------------------------------------


def test_what_is_calculated():
    assert refusal(ARA.from_params([10.0, 2.0], 0.4, m=2)) == ""
    assert refusal(GeneralizedRenewal.from_params([10.0, 2.0], 0.4)) == ""
    assert refusal(GeneralizedOneRenewal.from_params([10.0, 2.0], -0.1)) == ""
    assert "discrete" in refusal(
        GeneralizedOneRenewal.from_params([0.2], 0.1, dist=sp.Geometric)
    )


def test_where_the_expected_number_is_infinite():
    span = np.array([[0.0, 1.0, 6.0, 30.0]])

    def found(model, **state):
        states = model.states(**state)
        ahead = expected_ahead(model, states, span)
        assert np.array_equal(
            np.isinf(ahead), is_infinite(model, states, span)
        )
        return np.isinf(ahead)[0].tolist()

    G1 = GeneralizedOneRenewal.from_params
    past = {"failures": [[3.0, 8.0]], "now": [9.0]}
    at_once, never = [False, True, True, True], [False] * 4
    assert found(G1([10.0, 2.0], -0.1), age=[5.0]) == at_once
    assert found(G1([10.0, 2.0], 0.1), age=[5.0]) == never
    # Gaps of at least 1, 0.8, 0.64, ... pile up after 5 at the earliest. A
    # unit 0.1 into its second has 0.7 of it left, and 3.2 after that
    lives = G1([1.0, 3.0], -0.2, dist=sp.Uniform)
    assert found(lives, age=[0.0]) == [False, False, True, True]
    two = {"failures": [[1.5]], "now": [1.6]}
    assert found(lives, **two) == [False, False, True, True]
    assert is_infinite(lives, lives.states(**two), np.array([[3.8, 4.0]]))[
        0
    ].tolist() == [False, True]
    kijima = GeneralizedRenewal.from_params
    assert found(kijima([10.0, 2.0], 1.1, "ii"), **past) == at_once
    assert found(kijima([10.0, 0.9], 1.1, "ii"), **past) == never
    assert found(kijima([10.0, 2.0], 1.1), **past) == never
    # Kijima I with q = 1/2 reaches the longest life, 10, by 20
    bounded = kijima([0.0, 10.0], 0.5, dist=sp.Uniform)
    assert found(bounded, **past) == [False, False, False, True]


def drawn_ahead(gap, restart, units, ends, draws, seed):
    """The failures of all the ``units`` together (each a state) in each of
    ``draws`` futures by each of the ``ends``, ``inf`` where one has run
    away: ``gap(state, rng)`` draws the next gaps, and ``restart(state,
    gap)`` is the state after the repair."""
    rng = np.random.default_rng(seed)
    total = np.zeros((draws, len(ends)))
    for unit in units:
        state = np.tile(np.asarray(unit, dtype=float), (draws, 1))
        now = np.zeros(draws)
        for _ in range(500):
            wait = gap(state, rng)
            now += wait
            by = now[:, None] <= ends
            if not by.any():
                break
            total += by
            state = restart(state, wait)
        total[now[:, None] <= ends] = np.inf
    return total


def weibull_after(age, beta, rng):
    """The time to the failure of a unit of ``age`` with a Weibull(10,
    ``beta``) life, however old it is."""
    spent = rng.exponential(size=age.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        more = np.log1p(spent * (10.0 / age) ** beta) / beta
        return np.where(
            age > 0, age * np.expm1(more), 10.0 * spent ** (1 / beta)
        )


@pytest.mark.parametrize("name", ["G1", "Kijima II"])
def test_a_forecast_where_failures_can_pile_up(name):
    ends, draws = np.array([4.0, 9.0, 14.0]), 100_000
    if name == "G1":
        # A state is the time since the last failure and the gap's stretch
        model = GeneralizedOneRenewal.from_params([10.0, 1.5], -0.25)
        failures, now = [[3.0, 8.0], [6.0]], [9.0, 7.0]
        units = [(1.0, 0.75**2), (1.0, 0.75)]

        def gap(state, rng):
            since, stretch = state.T
            return stretch * weibull_after(since / stretch, 1.5, rng)

        def restart(state, wait):
            return np.column_stack([0.0 * wait, 0.75 * state[:, 1]])

    else:
        model = GeneralizedRenewal.from_params([10.0, 1.8], 1.3, "ii")
        failures, now, ends = [[3.0, 8.0]], [9.0], ends[1:]
        # (the age now)
        units = [(1.3 * (1.3 * 3.0 + 5.0) + 1.0,)]

        def gap(state, rng):
            return weibull_after(state[:, 0], 1.8, rng)

        def restart(state, wait):
            return np.minimum(1.3 * (state + wait[:, None]), 1e100)

    states = model.states(failures=failures, now=now)
    total = drawn_ahead(gap, restart, units, ends, draws, 1)
    with np.errstate(invalid="ignore"):
        period = np.diff(total, axis=1, prepend=0.0)
    period[np.isinf(total)] = np.inf
    totals, periods = chances_ahead(
        model, states, np.tile(ends, (len(units), 1))
    )
    k = np.arange(25)
    for units_chances, counts in ((totals, total), (periods, period)):
        for j in range(len(ends)):
            both = np.ones(1)
            for chances in units_chances:
                both = np.convolve(both, chances[j])
            cdf = np.cumsum(np.r_[both, np.zeros(25)])[:25]
            share = (counts[:, j][:, None] <= k).mean(axis=0)
            error = np.sqrt(np.maximum(cdf * (1 - cdf), 1e-5) / draws)
            assert np.all(np.abs(share - cdf) <= 4 * error + 3e-4)
            away, seen = 1.0 - both.sum(), np.isinf(counts[:, j]).mean()
            error = np.sqrt(max(away * (1 - away), 1e-5) / draws)
            assert abs(away - seen) <= 4 * error + 3e-4


def test_the_forecast_says_that_it_is_infinite():
    model = GeneralizedOneRenewal.from_params([10.0, 2.0], -0.2)
    with pytest.warns(UserWarning, match="is infinite: q = -0.2") as caught:
        result = sp.forecast(
            model, age=[0.0, 5.0], horizon=[10.0, 30.0], uncertainty=None
        )
    assert result.simulations is None and not result.expected_simulated
    for name in ("expected", "variance", "period_expected"):
        assert np.all(getattr(result, name) == np.inf)
    assert np.all(np.isinf(result.unit_expected))
    # (an end of the interval is infinite where that has the chance for it)
    assert 0 < result.infinite[0] < 0.025 < result.infinite[1]
    assert np.isfinite(result.upper[0]) and result.upper[1] == np.inf
    assert np.all(np.isfinite(result.lower))
    said = str(caught[0].message)
    assert f"probability {result.infinite[1]:.3g}" in said
    assert f"{result.finite_expected[1]:.4g} are expected" in said
    assert "P(infinitely many)" in repr(result)
    # Two new units: the chances of one, twice
    one = model.count(30.0)
    known: dict = {"uncertainty": None}
    pair = {"age": [0.0, 0.0], "horizon": 30.0, **known}
    with pytest.warns(UserWarning, match="infinite"):
        result = sp.forecast(model, **pair)
    assert result.infinite[0] == pytest.approx(
        1 - (1 - one.infinite) ** 2, abs=1e-5
    )
    assert result.finite_expected[0] == pytest.approx(
        2 * one.finite_mean, abs=1e-3
    )
    # A limit reached first leaves nothing to come
    with pytest.warns(UserWarning, match="infinite"):
        result = sp.forecast(
            model, age=[0.0], horizon=[5.0, 9.0], limit=5.0, **known
        )
    assert result.infinite[0] == result.infinite[1]
    assert result.period_upper[1] == 0
    usual = GeneralizedOneRenewal.from_params([10.0, 2.0], 0.2)
    result = sp.forecast(usual, age=[0.0], horizon=30.0, **known)
    assert np.all(result.infinite == 0) and "infinitely" not in repr(result)
    assert np.array_equal(result.finite_expected, result.expected)


def test_a_forecast_past_a_bounded_lifetime():
    # Kijima I with q = 1/2 is sure to reach the longest life, 10, by 20
    model = GeneralizedRenewal.from_params([0.0, 10.0], 0.5, dist=sp.Uniform)
    with pytest.warns(UserWarning, match="longest possible.*probability 1"):
        result = sp.forecast(
            model, age=[4.0], horizon=[8.0, 17.0], uncertainty=None
        )
    assert np.isfinite(result.expected[0]) and result.infinite[0] == 0
    assert result.finite_expected[0] == result.expected[0]
    for name in ("expected", "lower", "upper", "period_lower"):
        assert getattr(result, name)[1] == np.inf
    assert result.infinite[1] == 1 and np.isnan(result.finite_expected[1])


def _forecast(model, uncertainty=None, **ask):
    """A forecast that says that the expected number is infinite, and
    nothing else."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = sp.forecast(model, uncertainty=uncertainty, **ask)
    assert [m.category for m in caught] == [UserWarning]
    assert "is infinite" in str(caught[0].message)
    assert "nan" not in str(caught[0].message)
    return found


@pytest.mark.parametrize(
    "fitter, params, horizon",
    [
        (GeneralizedOneRenewal, ([10.0, 2.0], -0.5), 200.0),
        (GeneralizedRenewal, ([10.0, 3.0], 1.5, "ii"), 300.0),
    ],
)
def test_a_pile_up_that_is_certain_is_not_no_failures(fitter, params, horizon):
    model = fitter.from_params(*params)
    # (the chances of every finite number are 0 there)
    result = _forecast(model, age=[0.0], horizon=[5.0, horizon / 2, horizon])
    assert result.infinite[0] < 0.01
    np.testing.assert_allclose(result.infinite[1:], 1.0, atol=1e-4)
    assert np.all(np.isnan(result.finite_expected[1:]))
    for name in ("lower", "upper", "period_lower", "period_upper"):
        assert np.isfinite(getattr(result, name)[0])
        assert np.all(getattr(result, name)[1:] == np.inf)


@pytest.mark.parametrize("name", ["G1", "Kijima II", "Kijima I"])
def test_simulated_futures_that_pile_up_count_as_infinite(name):
    model, ask = {
        "G1": (
            GeneralizedOneRenewal.from_params([10.0, 2.0], -0.3),
            {"age": [0.0, 5.0], "horizon": [10.0, 20.0, 25.0, 30.0]},
        ),
        "Kijima II": (
            GeneralizedRenewal.from_params([10.0, 2.0], 1.5, "ii"),
            {"age": [0.0, 5.0], "horizon": [10.0, 14.0, 16.0, 30.0]},
        ),
        # (sure to have piled up by 20)
        "Kijima I": (
            GeneralizedRenewal.from_params([0.0, 10.0], 0.5, dist=sp.Uniform),
            {"age": [0.0, 4.0], "horizon": [5.0, 12.0, 20.0, 22.0]},
        ),
    }[name]
    # The second unit is watched to 18 only
    ask["limit"] = [100.0, 18.0]
    items = 20_000
    found = _forecast(model, **ask)
    drawn = _forecast(model, **ask, items=items, random_state=1)
    assert found.simulations is None and drawn.simulations == items
    p = found.infinite
    assert np.all(
        np.abs(drawn.infinite - p) <= 4 * np.sqrt(p * (1 - p) / items) + 1e-4
    )
    # (over the futures that are finite; a count here spreads less than a
    # Poisson one)
    mean, left = found.finite_expected, np.maximum(items * (1 - p), 1)
    some = np.isfinite(mean)
    assert some[:3].all() or name == "Kijima I"
    off = np.abs(drawn.finite_expected - mean)[some]
    assert np.all(off <= 4 * np.sqrt(mean / left)[some])
    for name in ("expected", "period_expected"):
        np.testing.assert_array_equal(
            getattr(drawn, name), getattr(found, name)
        )
    for name in ("lower", "upper", "period_lower", "period_upper"):
        ours, theirs = getattr(drawn, name), getattr(found, name)
        np.testing.assert_array_equal(np.isinf(ours), np.isinf(theirs))
        some = np.isfinite(ours)
        assert np.all(np.abs(ours[some] - theirs[some]) <= 1)


def test_no_failures_are_expected_after_every_unit_is_past_its_limit():
    model = GeneralizedOneRenewal.from_params([10.0, 2.0], -0.3)
    ask = {"age": [0.0, 5.0], "horizon": [20.0, 25.0, 30.0], "limit": 22.0}
    for more in ({}, {"items": 2000, "random_state": 1}):
        result = _forecast(model, **ask, **more)
        assert np.all(np.isinf(result.period_expected[:2]))
        for name in ("period_expected", "period_lower", "period_upper"):
            assert getattr(result, name)[2] == 0


def _failures_of_a_geometric(p, q, left, age=Fraction(0)):
    """The expected failures in the time ``left`` of a unit of a virtual
    ``age`` whose life is Geometric, under Kijima II: it fails with
    probability ``p`` at each whole age it reaches, which a repair
    multiplies by ``q``. Every path, in exact times."""
    total, still = 0.0, 1.0
    whole = age.numerator // age.denominator + 1
    while whole - age <= left:
        after = _failures_of_a_geometric(p, q, left - (whole - age), q * whole)
        total += still * p * (1.0 + after)
        still *= 1.0 - p
        whole += 1
    return total


def test_forecasts_that_can_only_be_simulated():
    # A discrete lifetime: no hazard rate for the calculation
    steps = {"dist": sp.Geometric}
    kijima = GeneralizedRenewal.from_params([0.2], 1.5, "ii", **steps)
    ask = {"age": [0.0], "horizon": 10.0, "random_state": 1}
    result = sp.forecast(kijima, **ask, uncertainty=None)
    assert result.expected_simulated and result.infinite[0] == 0
    # (four standard errors at 10,000 futures)
    expected = _failures_of_a_geometric(0.2, Fraction(3, 2), Fraction(10))
    assert result.expected[0] == pytest.approx(
        expected, abs=0.04 * np.sqrt(result.variance[0])
    )
    g1 = GeneralizedOneRenewal.from_params([0.2], -0.5, **steps)
    result = _forecast(g1, **ask)
    count = g1.count(10.0)
    assert result.expected[0] == np.inf == result.upper[0]
    # (four standard errors at 10,000 futures)
    assert result.infinite[0] == pytest.approx(count.infinite, abs=0.02)
    assert result.finite_expected[0] == pytest.approx(
        count.finite_mean, abs=0.06
    )


def test_a_q_just_below_0_is_forecast_as_0_is():
    # The gaps to come are too many to add up: the counts are simulated
    ask: dict = {"age": [3.0], "horizon": [5.0, 30.0], "random_state": 1}
    ask["uncertainty"] = None
    model = GeneralizedOneRenewal.from_params([10.0, 2.0], -1e-9)
    with pytest.warns(UserWarning, match="did not settle"):
        near = sp.forecast(model, **ask)
    model = GeneralizedOneRenewal.from_params([10.0, 2.0], 0.0)
    even = sp.forecast(model, **ask)
    assert np.all(near.infinite == 0) and near.simulations == 10_000
    np.testing.assert_allclose(near.finite_expected, even.expected, rtol=0.03)
    np.testing.assert_array_equal(near.upper, even.upper)


# (with the fit's uncertainty)


def _fitted(q, seed):
    """A G1 process fitted to 12 systems' first four failures from a true
    ``q``."""
    rng = np.random.default_rng(seed)
    gaps = 10.0 * rng.weibull(2.0, (12, 4)) * (1.0 + q) ** np.arange(4)
    items = np.repeat(np.arange(12), 4)
    return GeneralizedOneRenewal.fit(np.cumsum(gaps, axis=1).ravel(), items)


@pytest.mark.parametrize("q, last", [(-0.15, 60.0), (0.05, 240.0)])
def test_a_pile_up_under_some_drawn_parameters(q, last):
    """``infinite`` is the share of the futures, at the parameters drawn
    from the fit, in which failures pile up, and ``finite_expected`` the
    mean of the rest: as in futures drawn here one gap after another. The
    expected number is that at the estimate, so whether it is infinite,
    and what the forecast says of it, is the same as with the parameters
    taken as known."""
    model = _fitted(q, 1)
    assert np.sign(model.q) == np.sign(q)
    draws, items, horizon = 200, 20_000, last * np.arange(1, 4) / 3
    ask = {"age": [0.0], "horizon": horizon, "random_state": 5}
    said = "is infinite" if q < 0 else "piled up within the horizon"
    with pytest.warns(UserWarning, match=said) as caught:
        result = sp.forecast(model, **ask, items=items, draws=draws)
    assert len(caught) == 1 and result.uncertainty == "fit"
    # (the same draws: the futures are drawn after them)
    drawn = forecasting._renewal_parameter_draws(
        model, draws, np.random.default_rng(5)
    )
    rng, each = np.random.default_rng(6), 1000
    counts = np.empty((draws, each, 3))
    for row, (power, alpha, beta) in enumerate(drawn):
        gaps = alpha * rng.weibull(beta, (each, 300))
        times = np.cumsum(gaps * (1.0 + power) ** np.arange(300), axis=1)
        by = (times[:, :, None] <= horizon).sum(axis=1)
        counts[row] = np.where(by == 300, np.inf, by)
    away = np.isinf(counts).mean(axis=(0, 1))
    assert away[2] > 0.025  # (enough for an infinite upper end)
    error = np.sqrt(away * (1 - away) * (1 / items + 1 / (draws * each)))
    assert np.all(np.abs(result.infinite - away) <= 4 * error + 1e-4)
    for j in range(3):
        rest = counts[..., j][np.isfinite(counts[..., j])]
        error = rest.std() * np.sqrt(1 / rest.size + 1 / (items * 0.5))
        given = result.finite_expected[j]
        if result.infinite[j] > 0:
            assert abs(given - rest.mean()) < 4 * error
            assert result.variance[j] == np.inf
        assert (result.upper[j] == np.inf) == (result.infinite[j] >= 0.025)
    # The expected number, as with the parameters taken as known
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        known = sp.forecast(model, **ask, uncertainty=None)
    for name in ("expected", "period_expected"):
        np.testing.assert_array_equal(
            getattr(result, name), getattr(known, name)
        )
    assert np.all(np.isinf(result.expected)) == (q < 0)
    if q < 0:
        assert "with the fit's uncertainty" in str(caught[0].message)


def test_a_certain_pile_up_with_the_fits_uncertainty():
    model = _fitted(-0.5, 2)
    result = _forecast(
        model,
        "fit",
        age=[0.0, 3.0],
        horizon=[2.0, 100.0, 200.0],
        items=2000,
        draws=100,
        random_state=1,
    )
    assert np.all(result.infinite[1:] == 1.0) and result.infinite[0] < 0.1
    assert np.all(np.isnan(result.finite_expected[1:]))
    for name in ("lower", "upper", "period_lower", "period_upper"):
        assert np.isfinite(getattr(result, name)[0])
        assert np.all(getattr(result, name)[1:] == np.inf)
